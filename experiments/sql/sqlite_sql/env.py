from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from sqlite_sql.column_alignment import SCORING_VERSION, column_alignment


ACTION_EXEC = "action_exec"
AGENT_OBS = "agent_observation"
EVAL_OBS = "evaluation_observation"
REWARD = "reward"


def _strip_terminal_semicolon(sql: str) -> str:
    sql = (sql or "").strip()
    return sql[:-1].strip() if sql.endswith(";") else sql


_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2212"


def _mysql_text_key(value: Any) -> Any:
    """Approximate case-insensitive MySQL text equality for imported cells."""
    if value is None:
        return None
    text = str(value).rstrip()
    # Some converted WikiSQL cells retained presentation quote marks that were
    # delimiters in the source table rather than part of the semantic value.
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return text.casefold()


def _wikisql_dash_key(value: Any) -> Any:
    text = _mysql_text_key(value)
    if text is None:
        return None
    return text.translate(str.maketrans("", "", _DASHES))


def _row_key(row: Sequence[Any]) -> str:
    """Match InterCode's value-based row comparison without type-order issues."""
    return repr(tuple(row))


def _occurrence_tokens(items: Iterable[str]) -> List[Tuple[str, int]]:
    counts: Counter[str] = Counter()
    tokens: List[Tuple[str, int]] = []
    for item in items:
        tokens.append((item, counts[item]))
        counts[item] += 1
    return tokens


def _kendall_for_common_order(agent: List[str], gold: List[str], common: Counter[str]) -> float:
    """Kendall tau for the relative order of common row occurrences."""
    if not common:
        return 0.0

    def keep_common(values: List[str]) -> List[Tuple[str, int]]:
        kept: Counter[str] = Counter()
        result: List[Tuple[str, int]] = []
        for item, occurrence in _occurrence_tokens(values):
            if kept[item] < common[item]:
                result.append((item, occurrence))
                kept[item] += 1
        return result

    gold_tokens = keep_common(gold)
    agent_tokens = keep_common(agent)
    n = len(gold_tokens)
    if n < 2:
        return 1.0

    gold_position = {token: index for index, token in enumerate(gold_tokens)}
    permutation = [gold_position[token] for token in agent_tokens]
    inversions = sum(
        1
        for left in range(n)
        for right in range(left + 1, n)
        if permutation[left] > permutation[right]
    )
    total_pairs = n * (n - 1) / 2
    return 1.0 - 2.0 * inversions / total_pairs


def _positional_score(agent_rows: Sequence[Sequence[Any]], gold_rows: Sequence[Sequence[Any]]) -> Dict[str, float]:
    """Score rows as documented: multiset IoU times normalized Kendall tau."""
    agent = [_row_key(row) for row in agent_rows]
    gold = [_row_key(row) for row in gold_rows]
    agent_counts = Counter(agent)
    gold_counts = Counter(gold)
    intersection = agent_counts & gold_counts
    union = agent_counts | gold_counts
    union_size = sum(union.values())
    if union_size == 0:
        return {"iou": 1.0, "kendall_tau": 1.0, "order_score": 1.0, "reward": 1.0}

    iou = sum(intersection.values()) / union_size
    tau = _kendall_for_common_order(agent, gold, intersection)
    order_score = (tau + 1.0) / 2.0
    reward = min(1.0, max(0.0, iou * order_score))
    return {
        "iou": iou,
        "kendall_tau": tau,
        "order_score": order_score,
        "reward": reward,
    }


def score_results(agent_rows, gold_rows, *, agent_sql=None, gold_sql=None, question='',
                  schemas=None, non_null_columns=(), agent_columns=None, gold_columns=None,
                  strict_column_order=None) -> Dict[str, Any]:
    """Align proven output meanings, then retain the original row/multiset score.

    Calls without SQL context keep the historical positional API. SQL context is
    provided only by the evaluator after submission, never by the answer guard.
    """
    original = _positional_score(agent_rows, gold_rows)
    if agent_sql is None and gold_sql is None:
        return original
    alignment = column_alignment(agent_sql, gold_sql, question=question, schemas=schemas,
                                 non_null_columns=non_null_columns, strict=strict_column_order)
    aw = len(agent_columns) if agent_columns is not None else (len(agent_rows[0]) if agent_rows else alignment.get('agent_width'))
    gw = len(gold_columns) if gold_columns is not None else (len(gold_rows[0]) if gold_rows else alignment.get('gold_width'))
    if aw is not None and gw is not None and aw != gw:
        alignment.update(reject=True, applied=False, reason='different_column_count')
    indices = alignment['agent_indices_in_gold_order']
    if indices is not None and (aw != len(indices) or any(len(row) != len(indices) for row in agent_rows)):
        alignment.update(reject=True, applied=False, reason='lineage_result_width_mismatch')
    if alignment['reject']:
        metrics = {'iou': 0.0, 'kendall_tau': 0.0, 'order_score': 0.5, 'reward': 0.0}
    elif alignment['applied']:
        metrics = _positional_score([tuple(row[i] for i in indices) for row in agent_rows], gold_rows)
    else:
        metrics = original
    return {**metrics, 'scoring_version': SCORING_VERSION, 'positional_reward': original['reward'],
            'column_alignment': alignment}


class SQLiteSqlEnv:
    """A no-Docker InterCode-SQL environment backed by per-episode DB copies."""

    name = "ic_sql_sqlite"

    def __init__(
        self,
        *,
        data_path: Path,
        sqlite_root: Path,
        work_root: Optional[Path] = None,
    ) -> None:
        self.data_path = Path(data_path).resolve()
        self.sqlite_root = Path(sqlite_root).resolve()
        self.work_root = Path(work_root).resolve() if work_root else None
        self.records = json.loads(self.data_path.read_text(encoding="utf-8"))
        if not isinstance(self.records, list) or not self.records:
            raise ValueError(f"Dataset must be a non-empty JSON list: {self.data_path}")

        self.cnx: Optional[sqlite3.Connection] = None
        self._episode_db: Optional[Path] = None
        self.query = ""
        self.gold = ""
        self.current_db = ""
        self.observation: Any = None
        self.reward = 0.0
        self.info: Dict[str, Any] = {}
        self._last_sql: Optional[str] = None
        self._result_columns = None
        self._strict_column_order = None

    def _database_path(self, database: str) -> Path:
        if self.sqlite_root.is_file():
            return self.sqlite_root
        candidates = [
            self.sqlite_root / f"{database}.sqlite",
            self.sqlite_root / f"{database}.db",
            self.sqlite_root / database / f"{database}.sqlite",
            self.sqlite_root / database / f"{database}.db",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        choices = ", ".join(str(item) for item in candidates)
        raise FileNotFoundError(f"No SQLite database for {database!r}; checked: {choices}")

    def reset(self, task_index: int) -> Any:
        if not 0 <= task_index < len(self.records):
            raise IndexError(f"Task index {task_index} is outside 0..{len(self.records) - 1}")
        self.close()
        record = self.records[task_index]
        self.query = str(record["query"])
        self.gold = str(record["gold"])
        self.current_db = str(record["db"])
        self._last_sql = None
        self._result_columns = None
        self._strict_column_order = record.get('strict_column_order')
        if self._strict_column_order is not None and not isinstance(self._strict_column_order, bool):
            raise ValueError('strict_column_order must be a boolean when provided')

        base_db = self._database_path(self.current_db)
        work_dir = self.work_root
        if work_dir is not None:
            work_dir.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=f"intercode_{task_index}_{self.current_db}_",
            suffix=".sqlite",
            dir=str(work_dir) if work_dir else None,
            delete=False,
        )
        handle.close()
        self._episode_db = Path(handle.name)
        shutil.copy2(base_db, self._episode_db)
        self.cnx = sqlite3.connect(self._episode_db)
        self.cnx.create_function("MYSQL_TEXT_KEY", 1, _mysql_text_key)
        self.cnx.create_function("WIKISQL_DASH_KEY", 1, _wikisql_dash_key)
        self.observation = self.query
        self.reward = 0.0
        self.info = {ACTION_EXEC: True}
        return self.observation

    def _tables(self) -> List[Tuple[str]]:
        assert self.cnx is not None
        rows = self.cnx.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [(str(row[0]),) for row in rows]

    def _describe(self, table_name: str) -> List[Tuple[Any, ...]]:
        assert self.cnx is not None
        clean = table_name.strip().strip("`\"[]")
        escaped = clean.replace('"', '""')
        rows = self.cnx.execute(f'PRAGMA table_info("{escaped}")').fetchall()
        if not rows:
            raise sqlite3.OperationalError(f"no such table: {clean}")
        return [
            (
                row[1],
                (row[2] or "text").lower(),
                "NO" if row[3] else "YES",
                "PRI" if row[5] else "",
                row[4],
                "",
            )
            for row in rows
        ]

    def _execute(self, action: str) -> Any:
        assert self.cnx is not None
        self._result_columns = None
        sql = _strip_terminal_semicolon(action)
        if re.fullmatch(r"(?is)SHOW\s+TABLES", sql):
            return self._tables()
        describe = re.fullmatch(r"(?is)(?:DESC|DESCRIBE)\s+(.+)", sql)
        if describe:
            return self._describe(describe.group(1))
        show_columns = re.fullmatch(r"(?is)SHOW\s+COLUMNS\s+FROM\s+(.+)", sql)
        if show_columns:
            return self._describe(show_columns.group(1))
        if re.fullmatch(r"(?is)SELECT\s+DATABASE\s*\(\s*\)", sql):
            return [(self.current_db,)]
        if re.fullmatch(r"(?is)USE\s+.+", sql):
            return []

        cursor = self.cnx.execute(self._mysql_compatible_sql(sql))
        if cursor.description is not None:
            self._result_columns = [str(column[0]) for column in cursor.description]
            return cursor.fetchall()
        self.cnx.commit()
        return []

    def _table_columns(self, table_name: str) -> List[str]:
        assert self.cnx is not None
        escaped = table_name.replace('"', '""')
        return [str(row[1]) for row in self.cnx.execute(f'PRAGMA table_info("{escaped}")')]

    def _table_column_types(self, table_name: str) -> Dict[str, str]:
        assert self.cnx is not None
        escaped = table_name.replace('"', '""')
        return {
            str(row[1]): str(row[2] or "TEXT").upper()
            for row in self.cnx.execute(f'PRAGMA table_info("{escaped}")')
        }

    def _mysql_compatible_sql(self, sql: str) -> str:
        """Emulate the MySQL comparison behavior used by the source benchmark.

        WikiSQL tables frequently store numeric-looking cells in TEXT columns.
        MySQL coerces those cells for an unquoted numeric comparison, while
        SQLite does not.  Typical MySQL collations are also case-insensitive for
        text equality.  This narrow rewrite is applied equally to agent and gold
        SQL and leaves numeric columns and non-comparison expressions untouched.
        """
        table_match = re.search(
            r"(?is)\bFROM\s+(?:`([^`]+)`|\"([^\"]+)\"|\[([^\]]+)\]|([^\s,]+))",
            sql or "",
        )
        if not table_match:
            return sql
        table_name = next(value for value in table_match.groups() if value is not None)
        try:
            column_types = self._table_column_types(table_name)
        except sqlite3.Error:
            return sql

        compatible = sql
        for column, declared_type in sorted(
            column_types.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if not any(marker in declared_type for marker in ("CHAR", "CLOB", "TEXT")):
                continue
            escaped = re.escape(column)
            identifier = (
                rf"(?:`{re.escape(column)}`|\"{re.escape(column)}\"|"
                rf"\[{re.escape(column)}\]|(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_]))"
            )
            comparison = re.compile(
                rf"(?P<lhs>{identifier})\s*(?P<op>=|<>|!=)\s*"
                rf"(?P<rhs>'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|[+-]?\d+(?:\.\d+)?)",
                re.IGNORECASE,
            )

            def rewrite(match: re.Match[str]) -> str:
                lhs = match.group("lhs")
                operator = match.group("op")
                rhs = match.group("rhs")
                if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", rhs):
                    return f"CAST({lhs} AS NUMERIC) {operator} {rhs}"
                literal = rhs[1:-1].replace(rhs[0] * 2, rhs[0])
                key_function = (
                    "WIKISQL_DASH_KEY"
                    if any(dash in literal for dash in _DASHES)
                    else "MYSQL_TEXT_KEY"
                )
                return f"{key_function}({lhs}) {operator} {key_function}({rhs})"

            compatible = comparison.sub(rewrite, compatible)
        return compatible

    @staticmethod
    def _replace_outside_quotes(text: str, pattern: re.Pattern[str], replacement: str) -> str:
        result: List[str] = []
        chunk: List[str] = []
        quote: Optional[str] = None
        index = 0
        while index < len(text):
            char = text[index]
            if quote is None and char in "'\"`":
                if chunk:
                    result.append(pattern.sub(replacement, "".join(chunk)))
                    chunk = []
                quote = char
                quoted = [char]
                index += 1
                while index < len(text):
                    current = text[index]
                    quoted.append(current)
                    if current == "\\" and index + 1 < len(text):
                        index += 1
                        quoted.append(text[index])
                    elif current == quote:
                        if index + 1 < len(text) and text[index + 1] == quote:
                            index += 1
                            quoted.append(text[index])
                        else:
                            break
                    index += 1
                result.append("".join(quoted))
                quote = None
            else:
                chunk.append(char)
            index += 1
        if chunk:
            result.append(pattern.sub(replacement, "".join(chunk)))
        return "".join(result)

    def _normalize_gold(self, sql: str) -> str:
        """Repair the legacy WikiSQL gold syntax into executable SQLite SQL."""
        normalized = _strip_terminal_semicolon(sql)
        table_match = re.search(r"(?is)\bFROM\s+([^\s,]+)", normalized)
        if not table_match:
            return normalized
        table_name = table_match.group(1).strip("`\"[]")
        columns = self._table_columns(table_name)

        comparison = re.compile(
            r"(=|<>|!=|<=|>=|<|>|\bLIKE\b)\s*(.+?)"
            r"(?=\s+(?:AND|OR)\s+|\s+(?:GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT)\b|$)",
            re.DOTALL,
        )

        def quote_value(match: re.Match[str]) -> str:
            operator, raw_value = match.group(1), match.group(2).strip()
            if (
                not raw_value
                or raw_value[0] in "'\"(`"
                or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", raw_value)
                or raw_value.upper() in {"NULL", "TRUE", "FALSE"}
            ):
                return f"{operator} {raw_value}"
            escaped_value = raw_value.replace("'", "''")
            return f"{operator} '{escaped_value}'"

        # Quote legacy bare values before quoting identifiers, so a value such as
        # "Division Semifinals" is not mistaken for a column named "Division".
        normalized = comparison.sub(quote_value, normalized)

        identifiers = sorted([table_name, *columns], key=len, reverse=True)
        for identifier in identifiers:
            escaped_identifier = identifier.replace("`", "``")
            pattern = re.compile(
                rf"(?i)(?<![\w`]){re.escape(identifier)}(?![\w`])"
            )
            normalized = self._replace_outside_quotes(
                normalized, pattern, f"`{escaped_identifier}`"
            )

        normalized = re.sub(
            r"(?is)\b(COUNT|MIN|MAX|SUM|AVG)\s+(`[^`]+`|\*)",
            r"\1(\2)",
            normalized,
        )
        return normalized

    def _evaluate(self) -> Tuple[float, Dict[str, Any]]:
        agent_rows = self.observation if isinstance(self.observation, list) else None
        agent_sql, agent_columns = self._last_sql, self._result_columns
        normalized_gold = self._normalize_gold(self.gold)
        gold_rows: Optional[List[Tuple[Any, ...]]] = None
        gold_columns = None
        gold_error: Optional[str] = None
        try:
            candidate = self._execute(normalized_gold)
            gold_columns = self._result_columns
            if isinstance(candidate, list):
                gold_rows = candidate
        except Exception as exc:  # preserve evaluator diagnostics in the log
            gold_error = str(exc)
        finally:
            self._result_columns = agent_columns

        if agent_rows is None or gold_rows is None:
            metrics = {"iou": 0.0, "kendall_tau": 0.0, "order_score": 0.5, "reward": 0.0}
        else:
            assert self.cnx is not None
            schemas, non_null_columns = {}, set()
            for (table,) in self._tables():
                escaped = table.replace('"', '""')
                columns = self.cnx.execute(f'PRAGMA table_info("{escaped}")').fetchall()
                schemas[table] = [c[1] for c in columns]
                non_null_columns.update((table, c[1]) for c in columns if c[3])
            metrics = score_results(agent_rows, gold_rows, agent_sql=agent_sql, gold_sql=normalized_gold,
                                    question=self.query, schemas=schemas, non_null_columns=non_null_columns,
                                    agent_columns=agent_columns, gold_columns=gold_columns,
                                    strict_column_order=self._strict_column_order)

        self.reward = float(metrics["reward"])
        info: Dict[str, Any] = {
            ACTION_EXEC: True,
            AGENT_OBS: repr(agent_rows),
            EVAL_OBS: repr(gold_rows),
            "gold_sql_original": self.gold,
            "gold_sql_executed": normalized_gold,
            "agent_sql_executed": agent_sql,
            "agent_result_columns": agent_columns,
            "gold_result_columns": gold_columns,
            "scoring_version": SCORING_VERSION,
            **metrics,
        }
        if gold_error:
            info["gold_error"] = gold_error
        self.info = info
        return self.reward, info

    def step(self, action: str) -> Tuple[Any, float, bool, Dict[str, Any]]:
        if self.cnx is None:
            raise RuntimeError("Call reset(task_index) before step(action)")
        if _strip_terminal_semicolon(action).lower() == "submit":
            reward, info = self._evaluate()
            return self.observation, reward, True, info

        try:
            self.observation = self._execute(action)
            self._last_sql = action if self._result_columns is not None else None
            self.info = {ACTION_EXEC: True}
            if self._result_columns is not None:
                self.info["result_columns"] = list(self._result_columns)
        except Exception as exc:
            self._last_sql = None
            self.observation = f"Error executing query: {exc}"
            self.info = {ACTION_EXEC: False}
        self.reward = 0.0
        return self.observation, self.reward, False, dict(self.info)

    def close(self) -> None:
        if self.cnx is not None:
            self.cnx.close()
            self.cnx = None
        if self._episode_db is not None:
            try:
                self._episode_db.unlink(missing_ok=True)
            finally:
                self._episode_db = None
