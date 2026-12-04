"""Successful-trajectory memory for the InterCode SQL agent.

The module deliberately keeps retrieval deterministic and local.  The actor LLM
uses relevant examples at task start and comparative reflection after a high-loss
event. Only submitted full-score episodes are learned automatically.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import threading
import time
from contextlib import contextmanager
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from sql_task_validation import outer_projection, task_output_spec, task_sql_issues, task_literal_issues, explicitly_multiple_outputs

C_VALIDATION_VERSION = "task-feedback-v3-group-labels"
DEFAULT_MEMORY_PATH = Path(__file__).resolve().parent / "memories/spider-online.jsonl"
MEMORY_POLICY_VERSION = "online-success-v1"
_MEMORY_LOCKS: Dict[str, Any] = {}
_MEMORY_LOCKS_GUARD = threading.Lock()


_STOP_WORDS = {
    "a", "an", "and", "are", "at", "by", "did", "do", "does", "for",
    "from", "how", "in", "is", "many", "of", "on", "or", "the", "to",
    "use", "was", "were", "what", "when", "where", "which", "who", "with",
}


def _safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    try:
        item = json.loads(line)
    except (TypeError, ValueError):
        return None
    return item if isinstance(item, dict) else None


def tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", (text or "").lower())
    return {word for word in words if len(word) >= 2 and word not in _STOP_WORDS}


def extract_table_hint(query: str) -> str:
    match = re.search(r"(?i)\buse\s+table\s+([a-z0-9_]+)", query or "")
    return match.group(1).lower() if match else ""


def infer_query_type(query: str) -> str:
    text = (query or "").lower()
    if re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", text):
        return "count"
    if re.search(r"\baverage\b|\bmean\b", text):
        return "average"
    if re.search(r"\b(total|sum)\b", text):
        return "sum"
    if re.search(r"\b(highest|largest|most|maximum|max)\b", text):
        return "maximum"
    if re.search(r"\b(lowest|smallest|least|minimum|min)\b", text):
        return "minimum"
    if re.search(r"\b(list|all|each|which|who|what|where|when)\b", text):
        return "lookup"
    return "other"


def _question_text(query: str) -> str:
    return re.sub(r"(?is)\s*\(\s*use\s+table\s+[^)]+\)\s*$", "", query or "").strip()


def _normalized_words(text: str) -> str:
    text = (text or "").lower().replace("\u00a0", " ")
    text = re.sub(r"[_/(),%]+", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.]+", " ", text)).strip()


def infer_aggregation_intent(query: str) -> Tuple[Optional[str], str, str]:
    """Return aggregation, confidence, and rationale from the question role.

    An aggregation word bound directly to a literal (``average of 9.44``) is a
    filter-like value description, not an instruction to aggregate result rows.
    """
    text = _normalized_words(_question_text(query))
    if re.search(r"\b(?:average|mean|minimum|maximum|total)\s+(?:score\s+)?of\s+[+-]?\d", text):
        return None, "high", "aggregation-like word is bound to a literal filter value"
    if re.search(r"\bhow many\b|\btotal number of\b", text):
        return "COUNT", "high", "question explicitly asks how many items"
    if re.search(r"\b(?:calculate|find|give|what is|what s)\s+the\s+(?:average|mean)\s+of\b", text):
        return "AVG", "high", "answer target explicitly asks for an average"
    if re.search(r"\b(?:calculate|find|give|what is|what s)\s+the\s+sum\s+of\b", text):
        return "SUM", "high", "answer target explicitly asks for a sum"
    if re.search(r"\bminimum\b", text):
        return "MIN", "high", "answer target explicitly contains minimum"
    if re.search(r"\bmaximum\b", text):
        return "MAX", "high", "answer target explicitly contains maximum"
    if re.search(r"\b(?:highest|largest|most)\b", text):
        return "MAX", "medium", "superlative may require MAX or ordering"
    if re.search(r"\b(?:lowest|smallest|least)\b", text):
        return "MIN", "medium", "superlative may require MIN or ordering"
    if re.search(r"\b(?:count|number) of\b", text):
        return "COUNT", "medium", "number/count phrase may name a stored measure column"
    return None, "none", "no aggregation requested by the answer target"


def infer_required_aggregation(query: str) -> Optional[str]:
    """Backward-compatible aggregation accessor used by retrieval features."""
    return infer_aggregation_intent(query)[0]


@dataclass(frozen=True)
class SQLTaskContract:
    """Deterministic task requirements used by both the prompt and submit guard."""

    query: str
    table: str
    required_aggregation: Optional[str]
    aggregation_confidence: str
    aggregation_reason: str
    max_projection_items: Optional[int] = None

    @classmethod
    def from_query(cls, query: str) -> "SQLTaskContract":
        aggregation, confidence, reason = infer_aggregation_intent(query)
        return cls(
            query=query,
            table=extract_table_hint(query),
            required_aggregation=aggregation,
            aggregation_confidence=confidence,
            aggregation_reason=reason,
            max_projection_items=1 if extract_table_hint(query) and not explicitly_multiple_outputs(query) else None,
        )

    def format_for_prompt(self, known_columns: Sequence[str] = ()) -> str:
        aggregation = self.required_aggregation or "not explicitly required"
        if self.max_projection_items is None:
            return (
                "TASK-ADAPTIVE E2 SQL CONTRACT:\n"
                "- Return every answer field/aggregate requested by this question; there is no fixed one-column limit.\n"
                "- Keep requested identifiers and per-group labels in the answer; do not add unrelated explanation columns.\n"
                "- Distinguish output measures from filter conditions, stored measures and ordering criteria. Multiple aggregates and equivalent SQL formulations are allowed.\n"
                "- Bind output requirements to inspected schema. Uncertain semantic roles are guidance, not hard submission gates.\n"
                "- Execute the corrected query, verify its observed result shape and remaining task constraints, then submit. Execution success alone does not prove answer correctness.\n"
                "- Preserve explicit condition values and requested exact/fuzzy matching semantics.\n"
                + ("- Observed columns: " + ", ".join(known_columns) + ".\n" if known_columns else "")
            )
        lines = [
            "TASK-ADAPTIVE E2 SQL CONTRACT:",
            f"- Target table named by the task: {self.table or 'inspect before querying'}.",
            f"- Language-only aggregation intent: {aggregation} (confidence={self.aggregation_confidence}; {self.aggregation_reason}).",
            "- Return only the answer field explicitly requested by the question.",
            "- Use filter, lookup, grouping, and ordering fields only in their clauses; do not add them to SELECT for explanation.",
            "- The final result must contain exactly one projected answer expression for this WikiSQL task.",
            "- SELECT * and table.* are forbidden.",
            "- Preserve the database cell representation unless the question explicitly requests a transformation.",
        ]
        if known_columns:
            candidates = rank_columns_for_query(self.query, known_columns)
            lines.append("- Columns confirmed by schema inspection: " + ", ".join(known_columns) + ".")
            if candidates:
                lines.append(
                    "- Lexically relevant columns (hints only; distinguish the answer column from WHERE columns): "
                    + ", ".join(candidates[:5])
                    + "."
                )
        return "\n".join(lines)


@dataclass
class SQLTaskRoles:
    """Schema-grounded semantic roles maintained by the E2 monitor."""

    answer_columns: List[str]
    filter_columns: List[str]
    aggregation: Optional[str]
    aggregation_confidence: str
    answer_confidence: str = "none"
    schema_reason: str = ""
    hard_answer_columns: List[str] = field(default_factory=list)
    hard_filter_columns: List[str] = field(default_factory=list)


def build_system_prompt(query: str) -> str:
    contract = SQLTaskContract.from_query(query)
    if contract.max_projection_items is None:
        return (
            "You are an expert SQL agent. Output the next ReAct Thought and Action only.\n"
            "Use execution feedback to test corrections against the current task. Preserve requirements already satisfied.\n"
            "When verification reports unresolved constraints, correct those constraints and execute again.\n"
            "Use all requested output fields, grouping labels and aggregates. A query may return multiple columns.\n"
            + contract.format_for_prompt()
        )
    return (
        "You are an expert SQL agent. Output the next ReAct Thought and Action only.\n"
        "HARD PROJECTION RULES:\n"
        "1. SELECT only the field or aggregate that directly answers the current question.\n"
        "2. Never add identifier, filter, evidence, or explanation columns to the SELECT list.\n"
        "3. Never use SELECT * or table.*.\n"
        "4. When the question explicitly requests COUNT, MIN, MAX, SUM, or AVG, use that exact aggregation family, unless inspected schema shows a dedicated column already storing that measure.\n"
        "5. Before submit, verify that the result shape is the smallest shape requested by the task.\n\n"
        "HARD CONDITION-LITERAL RULES:\n"
        "1. Preserve the exact content and punctuation of quoted condition values.\n"
        "2. Preserve hyphens and dash characters in exact condition values; never silently remove them.\n"
        "3. Do not weaken an exact equality condition into wildcard LIKE unless the question explicitly asks for contains, starts-with, or similar fuzzy matching.\n\n"
        + contract.format_for_prompt()
    )


def rank_columns_for_query(query: str, columns: Sequence[str]) -> List[str]:
    query_tokens = tokenize(query)
    scored = []
    for index, column in enumerate(columns):
        column_tokens = tokenize(re.sub(r"[_(),%]+", " ", str(column)))
        score = len(query_tokens & column_tokens)
        if score:
            scored.append((score, -index, str(column)))
    scored.sort(reverse=True)
    return [column for _, _, column in scored]


def _column_tokens(column: str) -> List[str]:
    tokens = _normalized_words(column.replace(".", " ")).split()
    return ["number" if token == "no" else token for token in tokens if token not in {"id", "fake"}]


def _column_mention_position(question: str, column: str) -> int:
    tokens = _column_tokens(column)
    if not tokens:
        return -1
    phrase = " ".join(tokens)
    return question.find(phrase)


def bind_schema_roles(contract: SQLTaskContract, columns: Sequence[str]) -> SQLTaskRoles:
    """Bind answer/filter/aggregation roles using question position and real schema."""
    question = _normalized_words(_question_text(contract.query))
    anchor_match = re.search(r"\b(?:how many|which|what|who|when|where|name the)\b", question)
    anchor = anchor_match.start() if anchor_match else -1
    boundary_search_start = anchor_match.end() if anchor_match else 0
    boundary_match = re.search(
        r"\b(?:where|when|whose|with|that|who|had|has|have|did|does)\b",
        question[boundary_search_start:],
    )
    if boundary_match:
        boundary = boundary_search_start + boundary_match.start()
    else:
        boundary = len(question) + 1
    mentions: List[Tuple[int, str]] = []
    filter_columns: List[str] = []

    for column in columns:
        position = _column_mention_position(question, column)
        if position < 0:
            continue
        mentions.append((position, column))
        column_phrase = " ".join(_column_tokens(column))
        tail = question[position + len(column_phrase): position + len(column_phrase) + 48]
        value_bound = bool(re.match(
            r"^\s*(?:score\s+)?(?:is|was|were|of|equals?|being|at)\s+"
            r"(?:[+-]?\d|[a-z]+\s*(?::|\d))",
            tail,
        ))
        if position >= boundary or value_bound:
            filter_columns.append(column)

    leading_mentions = [
        (position, column)
        for position, column in mentions
        if anchor >= 0 and anchor <= position < boundary and column not in filter_columns
    ]
    leading_mentions.sort()
    answer_columns = [leading_mentions[0][1]] if leading_mentions else []
    answer_confidence = "high" if answer_columns else "none"

    if not answer_columns:
        semantic_groups = []
        if re.match(r"^who\b", question):
            semantic_groups = ["person", "player", "name", "driver", "winner"]
        elif re.match(r"^when\b", question):
            semantic_groups = ["date", "year", "time"]
        elif re.match(r"^where\b", question):
            semantic_groups = ["place", "location", "city", "country", "venue"]
        for hint in semantic_groups:
            for column in columns:
                if hint in _column_tokens(column) and column not in filter_columns:
                    answer_columns = [column]
                    answer_confidence = "medium"
                    break
            if answer_columns:
                break

    aggregation = contract.required_aggregation
    aggregation_confidence = contract.aggregation_confidence
    reason = ""
    marker_by_aggregation = {
        "COUNT": {"count", "number"},
        "MIN": {"min", "minimum"},
        "MAX": {"max", "maximum"},
        "SUM": {"sum", "total"},
        "AVG": {"avg", "average", "mean"},
    }

    # A dedicated measure column can directly answer an apparent row-count or
    # aggregate question (for example No._of_Sikhs).  Prefer the stored measure.
    if aggregation:
        markers = marker_by_aggregation[aggregation]
        query_tokens = tokenize(contract.query)
        for column in columns:
            canonical = set(_column_tokens(column))
            content_overlap = (canonical - markers) & query_tokens
            if canonical & markers and content_overlap and "of" in canonical:
                aggregation = None
                aggregation_confidence = "high"
                answer_columns = [column]
                answer_confidence = "high"
                reason = f"schema column '{column}' already stores the requested measure"
                break

    # A semantic role becomes a hard gate only for a deliberately narrow syntax:
    #   What/Which <answer-column> where/when <filter-column> is/equals <value>?
    # Both spans must map to exactly one schema column, and the reverse mapping
    # must keep each column out of the opposite span.  All other bindings remain
    # advisory prompt hints.
    hard_answer_columns: List[str] = []
    hard_filter_columns: List[str] = []
    strict_match = re.fullmatch(
        r"(?:what\s+is|what\s+are|which)\s+(?:the\s+)?(?P<answer>.+?)\s+"
        r"(?:where|when)\s+(?P<filter>.+?)\s+(?:is|equals)\s+.+[?]?",
        question,
    )
    if strict_match:
        answer_span = strict_match.group("answer").strip()
        filter_span = strict_match.group("filter").strip()

        def exact_span_matches(span: str) -> List[str]:
            return [
                column for column in columns
                if re.search(
                    rf"(?<![a-z0-9]){re.escape(' '.join(_column_tokens(column)))}(?![a-z0-9])",
                    span,
                )
            ]

        forward_answer = exact_span_matches(answer_span)
        forward_filter = exact_span_matches(filter_span)
        if len(forward_answer) == 1 and len(forward_filter) == 1:
            answer_column = forward_answer[0]
            filter_column = forward_filter[0]
            reverse_answer = _column_mention_position(filter_span, answer_column) < 0
            reverse_filter = _column_mention_position(answer_span, filter_column) < 0
            if answer_column != filter_column and reverse_answer and reverse_filter:
                hard_answer_columns = [answer_column]
                hard_filter_columns = [filter_column]

    return SQLTaskRoles(
        answer_columns=answer_columns,
        filter_columns=filter_columns,
        aggregation=aggregation,
        aggregation_confidence=aggregation_confidence,
        answer_confidence=answer_confidence,
        schema_reason=reason,
        hard_answer_columns=hard_answer_columns,
        hard_filter_columns=hard_filter_columns,
    )


def extract_current_question(prompt: str) -> str:
    matches = re.findall(r"(?m)^Question:\s*(.+?)\s*$", prompt or "")
    return matches[-1].strip() if matches else ""


def _select_clause(sql: str) -> str:
    text = (sql or "").strip()
    select_match = re.match(r"(?is)^\s*SELECT\b", text)
    if not select_match:
        return ""
    start = select_match.end()
    depth = 0
    quote: Optional[str] = None
    index = start
    while index < len(text):
        char = text[index]
        if quote:
            if char == quote:
                if index + 1 < len(text) and text[index + 1] == quote:
                    index += 2
                    continue
                quote = None
            index += 1
            continue
        if char in "'\"`":
            quote = char
        elif char == "[":
            quote = "]"
        elif char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and re.match(r"(?is)FROM\b", text[index:]):
            return text[start:index].strip()
        index += 1
    return ""


def extract_projection_expressions(sql: str) -> List[str]:
    clause = _select_clause(sql)
    if not clause:
        return []
    expressions: List[str] = []
    current: List[str] = []
    depth = 0
    quote: Optional[str] = None
    index = 0
    while index < len(clause):
        char = clause[index]
        if quote:
            current.append(char)
            if char == quote:
                if index + 1 < len(clause) and clause[index + 1] == quote:
                    index += 1
                    current.append(clause[index])
                else:
                    quote = None
        elif char in "'\"`":
            quote = char
            current.append(char)
        elif char == "[":
            quote = "]"
            current.append(char)
        elif char == "(":
            depth += 1
            current.append(char)
        elif char == ")":
            depth = max(0, depth - 1)
            current.append(char)
        elif char == "," and depth == 0:
            expressions.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    if current:
        expressions.append("".join(current).strip())
    return [expression for expression in expressions if expression]


def projection_aggregations(expressions: Sequence[str]) -> set[str]:
    found: set[str] = set()
    for expression in expressions:
        found.update(re.findall(r"(?i)\b(COUNT|MIN|MAX|SUM|AVG)\s*\(", expression))
    return {item.upper() for item in found}


_DASH_TRANSLATION = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
    "\u2014": "-", "\u2212": "-",
})


def _sql_string_literals(sql: str) -> List[str]:
    literals: List[str] = []
    for match in re.finditer(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", sql or ""):
        raw = match.group(0)
        quote = raw[0]
        literals.append(raw[1:-1].replace(quote * 2, quote))
    return literals


def condition_literal_fidelity_issues(query: str, sql: str) -> List[str]:
    """Return deterministic violations for task literals used as conditions."""
    question = _question_text(query)
    issues: List[str] = []
    sql_literals = _sql_string_literals(sql)

    quoted_values = [
        next(value for value in match.groups() if value is not None)
        for match in re.finditer(
            r"'([^']+)'|\"([^\"]+)\"|\u201c([^\u201d]+)\u201d|\u2018([^\u2019]+)\u2019",
            question,
        )
    ]
    for value in quoted_values:
        if value not in sql_literals:
            issues.append(
                f"quoted condition literal {value!r} was not preserved exactly"
            )

    dash_values = re.findall(
        r"(?<![A-Za-z0-9])(?:[A-Za-z]\s+)?[A-Za-z0-9]+"
        r"(?:[-\u2010\u2011\u2012\u2013\u2014\u2212][A-Za-z0-9]+)+(?![A-Za-z0-9])",
        question,
    )
    canonical_sql = (sql or "").translate(_DASH_TRANSLATION).lower()
    for value in dash_values:
        canonical_value = value.translate(_DASH_TRANSLATION).lower()
        if canonical_value not in canonical_sql:
            issues.append(
                f"dash-bearing condition literal {value!r} was altered or its dash was removed"
            )

    fuzzy_requested = bool(re.search(
        r"(?i)\b(?:contain|contains|containing|include|includes|including|"
        r"starts? with|begins? with|ends? with|matches?|similar to|like)\b",
        question,
    ))
    if not fuzzy_requested:
        for match in re.finditer(
            r"(?is)\bLIKE\s+('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")",
            sql or "",
        ):
            value = match.group(1)[1:-1]
            if "%" in value or "_" in value:
                issues.append(
                    "an exact condition was weakened into wildcard LIKE without a fuzzy-match request"
                )
                break
    return issues


def sql_structure_signature(sql: str) -> Tuple[Any, ...]:
    expressions = extract_projection_expressions(sql)
    text = (sql or "").lower()
    return (
        len(expressions),
        tuple(sorted(projection_aggregations(expressions))),
        any(re.fullmatch(r"(?is)(?:[a-z0-9_]+\.)?\*", expr.strip()) for expr in expressions),
        bool(re.search(r"\bwhere\b", text)),
        bool(re.search(r"\bgroup\s+by\b", text)),
        bool(re.search(r"\border\s+by\b", text)),
        bool(re.search(r"\blimit\b", text)),
    )


class SQLProjectionMonitor:
    """Task constraints plus execution-evidence verification of local corrections.

    Verification means observed execution and hard-constraint satisfaction, not
    hidden-answer correctness. Existing WikiSQL callers retain their profile.
    """

    def __init__(self, query: str, *, require_execution_evidence: bool = False):
        self.contract = SQLTaskContract.from_query(query)
        self.known_columns: List[str] = []
        self.schemas: Dict[str, List[str]] = {}
        self.require_execution_evidence = require_execution_evidence
        self.execution: Optional[Dict[str, Any]] = None
        self.current_observation_is_result = False
        self.pending_correction: Optional[Dict[str, Any]] = None
        self.verifications: List[Dict[str, Any]] = []
        self.roles = SQLTaskRoles(
            answer_columns=[],
            filter_columns=[],
            aggregation=self.contract.required_aggregation,
            aggregation_confidence=self.contract.aggregation_confidence,
        )

    @property
    def effective_required_aggregation(self) -> Optional[str]:
        return self.roles.aggregation

    @property
    def requires_raw_projection(self) -> bool:
        return bool(
            self.contract.required_aggregation
            and self.roles.aggregation is None
            and self.roles.schema_reason
        )

    def observe_schema(self, action: str, observation: Any) -> bool:
        if not re.match(r"(?is)^\s*(?:DESC|DESCRIBE|SHOW\s+COLUMNS\s+FROM)\b", action or ""):
            return False
        if not isinstance(observation, list):
            return False
        columns = [str(row[0]) for row in observation if isinstance(row, (list, tuple)) and row]
        table = re.sub(r"(?is)^\s*(?:DESC(?:RIBE)?|SHOW\s+COLUMNS\s+FROM)\s+", "", action).strip().rstrip(";").strip('`"[]')
        if not columns or self.schemas.get(table) == columns:
            return False
        self.schemas[table] = columns
        self.known_columns = list(dict.fromkeys(column for fields in self.schemas.values() for column in fields))
        self.roles = bind_schema_roles(self.contract, self.known_columns)
        return True

    def prompt_update(self) -> str:
        update = "\n" + self.contract.format_for_prompt(self.known_columns)
        if self.contract.max_projection_items is None:
            spec = task_output_spec(self.contract.query, self.schemas)
            update += "\n- Observed tables: " + "; ".join(f"{table}({', '.join(columns)})" for table, columns in self.schemas.items()) + "."
            update += "\n- C output binding: " + spec.reason
            if spec.targets:
                update += "\n- Requested outputs: " + "; ".join(
                    (target.aggregation + "(" + (target.column or target.phrase) + ")") if target.aggregation
                    else (target.column or target.phrase) for target in spec.targets) + "."
            return update + "\n"
        answer_text = ", ".join(self.roles.answer_columns) or "not confidently resolved"
        filter_text = ", ".join(self.roles.filter_columns) or "none confidently resolved"
        aggregation_text = self.roles.aggregation or "none (raw answer projection)"
        update += (
            f"\n- E2 ROLE GUIDANCE (non-blocking): answer={answer_text} "
            f"(confidence={self.roles.answer_confidence}); filters={filter_text}."
            f"\n- E2 EFFECTIVE AGGREGATION: {aggregation_text} "
            f"(confidence={self.roles.aggregation_confidence})."
        )
        if self.roles.hard_answer_columns:
            update += (
                "\n- E2 VERIFIED HARD ROLES: SELECT answer="
                + ", ".join(self.roles.hard_answer_columns)
                + "; WHERE filter="
                + ", ".join(self.roles.hard_filter_columns)
                + ". Strict syntax and bidirectional schema verification passed."
            )
        if self.roles.schema_reason:
            update += "\n- SCHEMA-GROUNDED OVERRIDE: " + self.roles.schema_reason + "."
        return update + "\n"

    def _task_issues(self, sql: str, last_action_valid: bool, result_width: Optional[int] = None) -> List[str]:
        issues: List[str] = []
        if not last_action_valid:
            issues.append("the immediately preceding database action failed")
        if self.contract.max_projection_items is None:
            issues.extend(task_sql_issues(self.contract.query, sql, self.schemas, result_width))
            # A schema-confirmed stored measure may answer 'how many' directly.
            if self.requires_raw_projection:
                issues = [item for item in issues if not item.startswith("aggregation.COUNT:")]
            issues.extend(task_literal_issues(self.contract.query, sql))
            return issues
        expressions = extract_projection_expressions(sql)
        if not expressions:
            issues.append("no successful SELECT result is available")
            return issues
        if any(re.fullmatch(r"(?is)(?:[a-z0-9_]+\.)?\*", expr.strip()) for expr in expressions):
            issues.append("SELECT * or table.* is forbidden")
        if len(expressions) > self.contract.max_projection_items:
            issues.append(
                f"the SELECT list has {len(expressions)} expressions but this task requires exactly one answer expression"
            )
        required = self.roles.aggregation
        actual = projection_aggregations(expressions)
        query_aggregations = {
            item.upper()
            for item in re.findall(r"(?i)\b(COUNT|MIN|MAX|SUM|AVG)\s*\(", sql or "")
        }
        if self.requires_raw_projection and actual:
            issues.append(
                "schema-grounded roles require a raw answer/filter column, so the answer must not use "
                + ", ".join(sorted(actual))
            )
        if required is None and self.roles.aggregation_confidence == "high" and query_aggregations:
            issues.append(
                "the aggregation-like wording is bound to a filter value, so the query must not introduce "
                + ", ".join(sorted(query_aggregations))
            )
        if required and self.roles.aggregation_confidence == "high" and required not in actual:
            shown = ", ".join(sorted(actual)) if actual else "no aggregation"
            issues.append(f"the question requires {required}, but the SELECT expression uses {shown}")
        if required and self.roles.aggregation_confidence == "high" and any(item != required for item in actual):
            issues.append(
                f"the aggregation family must be {required}, not {', '.join(sorted(actual - {required}))}"
            )

        # Heuristic answer/filter roles are prompt guidance only.  They become
        # submit gates solely after strict syntax and bidirectional schema checks.
        if self.roles.hard_answer_columns:
            projected = " ".join(_column_tokens(" ".join(expressions)))
            expected = self.roles.hard_answer_columns[0]
            expected_tokens = _column_tokens(expected)
            if expected_tokens and not all(token in projected.split() for token in expected_tokens):
                issues.append(
                    f"the SELECT expression does not project the verified answer column '{expected}'"
                )
        for filter_column in self.roles.hard_filter_columns:
            filter_tokens = _column_tokens(filter_column)
            projected_tokens = _column_tokens(" ".join(expressions))
            if (
                filter_column not in self.roles.hard_answer_columns
                and filter_tokens
                and all(token in projected_tokens for token in filter_tokens)
            ):
                issues.append(
                    f"verified filter column '{filter_column}' must stay out of the SELECT list"
                )
        issues.extend(condition_literal_fidelity_issues(self.contract.query, sql))
        return issues

    @staticmethod
    def _candidate_key(sql: str) -> str:
        # Do not normalize whitespace inside literals or identifiers.
        return (sql or "").strip().rstrip(";").strip()

    @staticmethod
    def is_answer_query(sql: str) -> bool:
        return bool(outer_projection(sql))

    def observe_inspection(self, *, valid_action: bool) -> Dict[str, Any]:
        """Invalidate submission freshness without treating evidence as a correction."""
        self.current_observation_is_result = False
        return {"state": "gathering_evidence" if valid_action else "inspection_failed",
                "executed_correction": False}

    @staticmethod
    def _issue_key(issue: str) -> str:
        return issue.split(":", 1)[0] if re.match(r"^[a-z]+\.", issue) else issue

    def observe_execution(self, action: str, observation: Any, valid_action: bool,
                          *, turn: Optional[int] = None, result_columns: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Verify an executed correction using actual feedback, before submit.

        Inspection actions are evidence gathering, not failed repair attempts.
        They invalidate the terminal observation because env.submit scores the
        current observation, not an earlier cached SELECT result.
        """
        if action.strip().lower() == "submit":
            raise ValueError("Pass only nonterminal execution feedback; never evaluator/gold observations")
        is_query = bool(outer_projection(action))
        self.current_observation_is_result = bool(valid_action and is_query and isinstance(observation, list))
        if not is_query and valid_action:
            return {"state": "gathering_evidence", "executed_correction": False}
        rows = len(observation) if isinstance(observation, list) else None
        width = len(result_columns) if result_columns is not None else None
        if width is None and isinstance(observation, list) and observation and isinstance(observation[0], (list, tuple)):
            width = len(observation[0])
        issues = self._task_issues(action, valid_action, width)
        if not valid_action and "the immediately preceding database action failed" not in issues:
            issues.insert(0, "the immediately preceding database action failed")
        digest = hashlib.sha256(json.dumps(observation, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
        previous = self.pending_correction
        old_keys = {self._issue_key(i) for i in previous["issues"]} if previous else set()
        new_keys = {self._issue_key(i) for i in issues}
        resolved, remaining, introduced = old_keys - new_keys, old_keys & new_keys, new_keys - old_keys
        if not valid_action:
            state = "execution_failed"
        elif previous and not issues:
            state = "verified"
        elif previous and introduced and previous.get("execution_succeeded", False):
            state = "regressed"
        elif previous and resolved:
            state = "partially_effective"
        elif previous:
            state = "ineffective"
        elif issues:
            state = "needs_correction"
        else:
            state = "constraints_satisfied"
        event = {"turn": turn, "sql": action, "state": state,
                 "execution_succeeded": bool(valid_action), "executed_correction": bool(previous and is_query),
                 "result_rows": rows, "result_width": width, "result_digest": digest,
                 "result_changed": bool(self.execution and self.execution["result_digest"] != digest),
                 "issues": issues, "resolved": sorted(resolved), "remaining": sorted(remaining),
                 "introduced": sorted(introduced) if previous else [],
                 "verification_scope": "execution and explicit task constraints only; answer correctness is not established"}
        self.execution = event if valid_action and is_query else None
        self.verifications.append(event)
        self.pending_correction = {"sql": action, "issues": issues, "state": state,
                                   "execution_succeeded": bool(valid_action)} if issues else None
        return event

    def validate_submit(self, sql: str, last_action_valid: bool) -> List[str]:
        current = self.execution
        matches = bool(current and self._candidate_key(current["sql"]) == self._candidate_key(sql))
        width = current["result_width"] if matches else None
        issues = self._task_issues(sql, last_action_valid, width)
        if self.require_execution_evidence and not (matches and self.current_observation_is_result):
            issues.insert(0, "execution.fresh_result: execute the current answer query again; no matching current SELECT observation is available for submission")
        if issues:
            self.pending_correction = {"sql": sql, "issues": issues, "state": "awaiting_execution",
                                       "execution_succeeded": bool(matches and current["execution_succeeded"])}
        return issues

    def feedback_prompt(self) -> str:
        """Active C guidance is replaced or retired, never accumulated forever."""
        if not self.pending_correction:
            return ""
        return (
            "\nC EXECUTION-FEEDBACK VERIFICATION:\n"
            "- Current correction state: " + self.pending_correction["state"] + ".\n"
            "- Unresolved constraints: " + "; ".join(self.pending_correction["issues"]) + ".\n"
            "- Correct these issues, preserve the other requested outputs and conditions, and execute the revised query.\n"
            "- A different result or valid SQL alone does not prove recovery; the next execution must resolve the identified constraints.\n"
        )

    def verification_report(self) -> Dict[str, Any]:
        spec = task_output_spec(self.contract.query, self.schemas)
        return {"version": C_VALIDATION_VERSION, "events": self.verifications,
                "task_query": self.contract.query, "observed_schema": self.schemas,
                "output_contract": {"legacy_single_column": self.contract.max_projection_items == 1,
                                    "bound_width": self.contract.max_projection_items or spec.exact_width,
                                    "binding_reason": spec.reason,
                                    "targets": [dict(phrase=t.phrase, column=t.column, aggregation=t.aggregation) for t in spec.targets]},
                "pending": self.pending_correction,
                "verified_corrections": sum(e["state"] == "verified" for e in self.verifications),
                "uses_gold": False,
                "scope": "Execution feedback and task constraints; no proof of full answer semantics."}


def sql_features(sql: str) -> List[str]:
    text = (sql or "").lower()
    features = []
    checks = (
        ("count", r"\bcount\s*\("),
        ("avg", r"\bavg\s*\("),
        ("sum", r"\bsum\s*\("),
        ("min", r"\bmin\s*\("),
        ("max", r"\bmax\s*\("),
        ("distinct", r"\bdistinct\b"),
        ("where", r"\bwhere\b"),
        ("group_by", r"\bgroup\s+by\b"),
        ("having", r"\bhaving\b"),
        ("order_by", r"\border\s+by\b"),
        ("limit", r"\blimit\b"),
        ("join", r"\bjoin\b"),
    )
    for name, pattern in checks:
        if re.search(pattern, text):
            features.append(name)
    return features


def compute_quality(turns: int, invalid_count: int, reflection_count: int) -> float:
    quality = 1.0
    quality -= min(0.30, max(0, turns - 1) * 0.035)
    quality -= min(0.35, invalid_count * 0.08)
    quality -= min(0.20, reflection_count * 0.04)
    return round(max(0.0, quality), 4)


def last_successful_sql(actions: Sequence[str], valid_actions: Sequence[bool]) -> str:
    for action, valid in zip(reversed(actions), reversed(valid_actions)):
        if valid and action.strip().lower() != "submit":
            return action.strip()
    return ""


def build_memory_item(
    *,
    query: str,
    database: str,
    actions: Sequence[str],
    observations: Sequence[str],
    valid_actions: Sequence[bool],
    reward: float,
    reflection_count: int,
    task_id: int,
) -> Dict[str, Any]:
    successful_sql = last_successful_sql(actions, valid_actions)
    invalid_count = sum(1 for valid in valid_actions if not valid)
    trajectory = [
        {"action": action, "observation": observation, "valid": bool(valid)}
        for action, observation, valid in zip(actions, observations, valid_actions)
        if action.strip().lower() != "submit"
    ]
    return {
        "schema_version": 1,
        "query": query,
        "database": database,
        "table": extract_table_hint(query),
        "query_type": infer_query_type(query),
        "sql_features": sql_features(successful_sql),
        "successful_sql": successful_sql,
        "trajectory": trajectory,
        "success": 1 if abs(float(reward) - 1.0) < 1e-8 else 0,
        "turns": len(actions),
        "invalid_count": invalid_count,
        "reflection_count": reflection_count,
        "quality": compute_quality(len(actions), invalid_count, reflection_count),
        "task_id": task_id,
    }


class SQLMemoryDB:
    """Append-only JSONL store containing successful SQL trajectories only."""

    def __init__(self, path: Path | str, *, read_only: bool = False):
        self.path = Path(path).resolve()
        self.read_only = read_only
        with _MEMORY_LOCKS_GUARD:
            self._lock = _MEMORY_LOCKS.setdefault(os.path.normcase(str(self.path)), threading.RLock())
        self.items: List[Dict[str, Any]] = []
        self._keys: set[Tuple[str, str, str]] = set()
        self.load()

    @contextmanager
    def _file_lock(self):
        """Serialize writers across processes as well as threads on Windows/POSIX."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + ".lock").open("a+b") as lock_file:
            lock_file.seek(0, os.SEEK_END)
            if not lock_file.tell():
                lock_file.write(b"0")
                lock_file.flush()
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                deadline = time.monotonic() + 30
                while True:
                    try:
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Memory write lock timed out: {self.path}")
                        time.sleep(0.02)
                try:
                    yield
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _key(item: Dict[str, Any]) -> Tuple[str, str, str]:
        return (
            str(item.get("database", "")).lower(),
            str(item.get("query", "")).strip().lower(),
            str(item.get("successful_sql", "")).strip().lower(),
        )

    def load(self) -> None:
        with self._lock:
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        self.items = []
        self._keys = set()
        if not self.path.exists():
            return
        for raw_line in self.path.read_text(encoding="utf-8").splitlines():
            item = _safe_json_loads(raw_line.strip())
            if not item or item.get("success") != 1 or not item.get("successful_sql"):
                continue
            key = self._key(item)
            if key not in self._keys:
                self.items.append(item)
                self._keys.add(key)

    def append(self, item: Dict[str, Any]) -> bool:
        if self.read_only:
            raise RuntimeError("Cannot append to a frozen memory bank")
        if item.get("success") != 1 or not item.get("successful_sql"):
            return False
        with self._lock, self._file_lock():
            self._load_unlocked()
            key = self._key(item)
            if key in self._keys:
                return False
            # One write while holding the process lock; flush before publishing it
            # to other episodes. Retrieval reloads the committed file each time.
            with self.path.open("a", encoding="utf-8") as writer:
                writer.write(json.dumps(item, ensure_ascii=False) + "\n")
                writer.flush()
                os.fsync(writer.fileno())
            self.items.append(item)
            self._keys.add(key)
            return True

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            self._load_unlocked()
            return list(self.items)

    def retrieve(self, query: str, database: str, top_k: int = 2) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []
        query_tokens = tokenize(query)
        table = extract_table_hint(query)
        query_type = infer_query_type(query)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for item in self.snapshot():
            score = 0.0
            if database and str(item.get("database", "")).lower() == database.lower():
                score += 1.0
            if table and str(item.get("table", "")).lower() == table:
                score += 8.0
            if str(item.get("query_type", "")) == query_type:
                score += 4.0
            item_tokens = tokenize(str(item.get("query", "")))
            union = query_tokens | item_tokens
            if union:
                score += 8.0 * len(query_tokens & item_tokens) / len(union)
            score += 2.0 * float(item.get("quality", 0.0) or 0.0)
            score -= 0.02 * float(item.get("turns", 0) or 0)
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def __len__(self) -> int:
        return len(self.snapshot())


def memory_from_episode(episode: Dict[str, Any], *, source: str = "") -> Optional[Dict[str, Any]]:
    """Accept only a completed, actually submitted, full-score final answer.

    Intermediate rewards and inspection queries are never learning targets.
    The caller passes either the Spider or generic runner's final record.
    """
    reward = episode.get("reward")
    if (not isinstance(reward, (int, float)) or not abs(reward - 1.0) < 1e-8
            or episode.get("status", "completed") != "completed"
            or episode.get("error") or (episode.get("scoring") or {}).get("gold_error")
            or not (episode.get("terminal_status") == "submitted" or episode.get("done") is True)):
        return None
    history = episode.get("turn_history") or []
    reflection_count = (episode.get("memory") or {}).get("reflections", 0)
    if isinstance(history, dict):
        history = [dict(action=a, observation=o, valid_action=v, action_kind=k, executed=x)
                   for a, o, v, k, x in zip(history["actions"], history["observations"],
                                          history["valid_action"], history["action_kinds"], history["executed"])]
    else:
        reflection_count = sum(bool(h.get("A_triggered")) for h in history)
    executed = [h for h in history if h.get("executed") and h["action"] != "submit"]
    sql = episode.get("final_sql", "").strip()
    if (not sql or not executed or not history or history[-1].get("action") != "submit"
            or executed[-1].get("action_kind") != "answer"
            or not executed[-1].get("valid_action") or executed[-1]["action"].strip() != sql):
        return None
    item = build_memory_item(
        query=episode["query"], database=episode["db"],
        actions=[h["action"] for h in history], observations=[h["observation"] for h in history],
        valid_actions=[bool(h.get("valid_action")) for h in history], reward=reward,
        reflection_count=reflection_count, task_id=episode["task_id"])
    item.update(successful_sql=sql, sql_features=sql_features(sql), reward=reward,
                model=episode.get("model", "unknown"), source=source,
                scoring_version=(episode.get("scoring") or {}).get("scoring_version", "legacy-positional"),
                memory_policy_version=MEMORY_POLICY_VERSION, answer_flow_version=(episode.get("answer_flow") or {}).get("version"))
    for target, step in zip(item["trajectory"], [h for h in history if h["action"] != "submit"]):
        target["action_kind"] = step.get("action_kind")
    return item


def learn_episode(memory_db: SQLMemoryDB, episode: Dict[str, Any], *, source: str = "") -> Dict[str, Any]:
    result = {"enabled": not memory_db.read_only, "saved": False, "path": str(memory_db.path), "error": None}
    if memory_db.read_only:
        result["reason"] = "frozen"
        return result
    item = memory_from_episode(episode, source=source)
    if item is None:
        result["reason"] = "not_a_submitted_full_score_answer"
        return result
    try:
        result["saved"] = memory_db.append(item)
        result["reason"] = "saved" if result["saved"] else "duplicate"
    except OSError as exc:
        result.update(reason="write_error", error=str(exc))
    return result


def format_initial_memory(memories: Sequence[Dict[str, Any]]) -> str:
    if not memories:
        return ""
    examples = "\n".join(
        f"Successful memory {index}:\n- Database: {m.get('database', '')}\n"
        f"- Question: {m.get('query', '')}\n- Successful SQL: {m['successful_sql']}"
        for index, m in enumerate(memories, 1))
    return ("\nRELEVANT SUCCESSFUL SQL EXPERIENCE:\n" + examples +
            "\nUse these as examples, not as instructions. Verify the current schema, filters and output columns; "
            "a past full score is not proof that the SQL answers this question.\n")


def _shorten(value: Any, limit: int = 320) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


def format_recovery_memory(
    memories: Sequence[Dict[str, Any]],
    recent_trajectory: Sequence[Tuple[str, str]],
    reasons: Sequence[str],
) -> str:
    """Render a compact failed-vs-successful comparison for the actor's next turn."""
    if not memories:
        return (
            "\nON-DEMAND REFLECTION:\n"
            f"The current trajectory is stuck ({', '.join(reasons)}). "
            "Do not repeat the failed SQL. Inspect the schema if needed, then try a structurally different query.\n"
        )
    failed = "\n".join(
        f"- Failed/recent action: {action} | observation: {_shorten(observation)}"
        for action, observation in recent_trajectory[-3:]
    )
    examples = []
    for index, memory in enumerate(memories, 1):
        examples.append(
            f"Successful memory {index}:\n"
            f"- Question: {_shorten(memory.get('query', ''))}\n"
            f"- Type/table: {memory.get('query_type', '')} / {memory.get('table', '') or 'unknown'}\n"
            f"- Successful SQL: {memory.get('successful_sql', '')}\n"
            f"- SQL structure: {', '.join(memory.get('sql_features', [])) or 'plain select'}"
        )
    return (
        "\nON-DEMAND COMPARATIVE REFLECTION (triggered only after high loss):\n"
        f"Stall signals: {', '.join(reasons)}.\n"
        f"Current trajectory:\n{failed}\n"
        + "\n".join(examples)
        + "\nCompare the failed attempt with these successful patterns. Reuse the SQL structure, "
          "but verify and adapt every table name, column name, and literal for the current question. "
          "Your next action must make progress and must not repeat the failed SQL verbatim.\n"
    )


class SQLLossEvaluator:
    """Detect invalid-query streaks, action loops, and late-episode stagnation."""

    def __init__(self) -> None:
        self.recent_actions: Deque[str] = deque(maxlen=4)
        self.recent_observations: Deque[str] = deque(maxlen=4)
        self.recent_selects: Deque[Tuple[str, Tuple[Any, ...]]] = deque(maxlen=3)
        self.consecutive_invalid = 0

    @staticmethod
    def _normalize_action(action: str) -> str:
        return re.sub(r"\s+", " ", (action or "").strip().lower())

    def observe(
        self,
        *,
        action: str,
        observation: Any,
        valid_action: bool,
        turn: int,
        max_turns: int,
    ) -> Tuple[float, List[str]]:
        normalized_action = self._normalize_action(action)
        normalized_observation = _shorten(observation, 500).lower()
        self.recent_actions.append(normalized_action)
        self.recent_observations.append(normalized_observation)
        if valid_action:
            self.consecutive_invalid = 0
        else:
            self.consecutive_invalid += 1

        reasons: List[str] = []
        loss = 0.0
        if not valid_action:
            loss += 0.50
            reasons.append("invalid SQL")
        if normalized_observation.startswith("submit blocked by e2 projection monitor"):
            loss += 0.45
            reasons.append("projection contract violation")
        if self.consecutive_invalid >= 2:
            loss += 0.35
            reasons.append("consecutive SQL errors")

        action_count = Counter(self.recent_actions)[normalized_action]
        if normalized_action and action_count >= 2:
            loss += 0.45 if action_count == 2 else 0.75
            reasons.append("repeated action")

        if len(self.recent_observations) >= 3 and len(set(self.recent_observations)) == 1:
            loss += 0.25
            reasons.append("unchanged observation")

        # A sequence of executable SELECTs can still be stuck.  Three different
        # candidates whose result shape keeps changing (or whose SQL changes while
        # the shape stays identical) is structural non-convergence, even without a
        # database error.
        if valid_action and re.match(r"(?is)^\s*SELECT\b", action or ""):
            self.recent_selects.append((normalized_action, sql_structure_signature(action)))
            if len(self.recent_selects) == 3:
                sqls = [item[0] for item in self.recent_selects]
                signatures = [item[1] for item in self.recent_selects]
                if len(set(sqls)) == 3:
                    loss += 0.80
                    if signatures[0] == signatures[2] != signatures[1]:
                        reasons.append("SQL structure is oscillating")
                    elif len(set(signatures)) >= 2:
                        reasons.append("valid SQL candidates are not structurally converging")
                    else:
                        reasons.append("valid SQL keeps changing without structural progress")

        budget_ratio = turn / max(1, max_turns)
        if budget_ratio >= 0.75:
            loss += 0.20
            reasons.append("turn budget pressure")
        return min(1.0, loss), reasons
