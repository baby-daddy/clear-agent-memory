"""Conservative, question/schema-only SQL output constraints for C.

No evaluator, gold SQL, task ID, memory, or model call is used here. Unsupported
language/SQL forms remain advisory instead of manufacturing a hard constraint.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping, Sequence


_LEX = re.compile(r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\]|[A-Za-z_][\w$]*|\d+(?:\.\d+)?|[^\s]", re.UNICODE)
_AGG = {"COUNT", "MIN", "MAX", "SUM", "AVG"}
_GROUP_CUE = re.compile(r"(?i)\b(?:(?:for\s+)?(?:each|every)|for\s+(?:different|distinct)|per|grouped\s+by)\b")
_ROLE_BOUNDARY = re.compile(r"(?i)\b(?:where|when|whose|with|that|which|who|having|ordered|sorted)\b")


@dataclass(frozen=True)
class Token:
    text: str
    depth: int
    start: int
    end: int

    @property
    def upper(self):
        return self.text.upper()


def sql_tokens(sql: str) -> list[Token]:
    tokens, depth = [], 0
    for match in _LEX.finditer(sql):
        text = match.group()
        if text.startswith(("--", "/*")):
            continue
        if text == ")":
            depth = max(0, depth - 1)
        tokens.append(Token(text, depth, match.start(), match.end()))
        if text == "(":
            depth += 1
    return tokens


def outer_projection(sql: str) -> list[str]:
    tokens = sql_tokens(sql)
    start = next((i + 1 for i, t in enumerate(tokens) if t.depth == 0 and t.upper == "SELECT"), None)
    if start is None or start == len(tokens):
        return []
    if tokens[start].upper in {"DISTINCT", "ALL"}:
        start += 1
    end = next((i for i in range(start, len(tokens)) if tokens[i].depth == 0 and tokens[i].upper in
                {"FROM", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "UNION", "INTERSECT", "EXCEPT", ";"}), len(tokens))
    parts, current = [], []
    for token in tokens[start:end]:
        if token.text == "," and token.depth == 0:
            if not current:
                return []
            parts.append(sql[current[0].start:current[-1].end].strip())
            current = []
        else:
            current.append(token)
    if current:
        parts.append(sql[current[0].start:current[-1].end].strip())
    return parts


def _without_alias(expr: str) -> list[Token]:
    tokens = sql_tokens(expr)
    alias = next((i for i, t in enumerate(tokens) if t.depth == 0 and t.upper == "AS"), None)
    if alias is not None:
        return tokens[:alias]
    # Bare aliases on simple columns and aggregate calls; do not guess for CASE.
    if len(tokens) > 1 and tokens[-1].depth == 0 and _identifier(tokens[-1].text):
        if (len(tokens) == 2 and _identifier(tokens[0].text)) or tokens[-2].text == ")":
            return tokens[:-1]
    return tokens


def _identifier(text: str) -> bool:
    return bool(re.fullmatch(r'[A-Za-z_][\w$]*|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]', text))


def words(text: str) -> tuple[str, ...]:
    # Small morphology normalization, not synonym-based semantic guessing.
    words_ = re.findall(r"[a-z0-9]+", text.lower())
    return tuple(w[:-3] + "y" if w.endswith("ies") else w[:-1] if w.endswith("s") and not w.endswith(("ss", "us")) else w for w in words_)


def _binding_words(text: str) -> tuple[str, ...]:
    # PetType/petType and pet_type must bind to the same phrase "pet type".
    # SQL identifier equality still uses words(), so case-insensitive column
    # references such as pettype and PetType remain interchangeable.
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return words(text)


def projected_target(expr: str) -> tuple[str | None, str | None]:
    """(aggregation, column) for supported direct outputs, else (None, None)."""
    tokens = _without_alias(expr)
    aggregation = None
    if len(tokens) >= 3 and tokens[0].upper in _AGG and tokens[1].text == "(" and tokens[-1].text == ")":
        aggregation = tokens[0].upper
        tokens = tokens[2:-1]
        if tokens and tokens[0].upper == "DISTINCT":
            tokens = tokens[1:]
    if len(tokens) == 1 and tokens[0].text == "*":
        return aggregation, "*"
    if len(tokens) == 1 and _identifier(tokens[0].text):
        return aggregation, tokens[0].text.strip('`"[]')
    if len(tokens) == 3 and tokens[1].text == "." and _identifier(tokens[0].text):
        if _identifier(tokens[2].text) or tokens[2].text == "*":
            return aggregation, tokens[2].text.strip('`"[]')
    return None, None


@dataclass(frozen=True)
class OutputTarget:
    phrase: str
    column: str | None = None
    aggregation: str | None = None


@dataclass(frozen=True)
class TaskOutputSpec:
    targets: tuple[OutputTarget, ...] = ()
    exact_width: int | None = None
    group_key: str | None = None
    all_columns: bool = False
    reason: str = "Output roles are ambiguous; no fixed result width is imposed."


def _group_cues(question: str):
    # Quoted condition values are not grouping instructions. Keep offsets so
    # extraction still uses the original question (including quoted fields).
    masked = re.sub(r'''(?<!\w)'(?:''|[^'])*'|"(?:""|[^"])*"''',
                    lambda m: ' ' * len(m[0]), question)
    return list(_GROUP_CUE.finditer(masked))


def _group_request(question: str) -> tuple[str, list[str], bool]:
    """Extract explicit leading/trailing group labels, or flag uncertainty.

    Never infer requested output fields from a candidate's GROUP BY clause.
    A grouping cue we cannot resolve must not become a one-column hard gate.
    """
    cues = _group_cues(question)
    if not cues:
        return question, [], False
    if len(cues) != 1:
        return question, [], True
    cue = cues[0]
    if cue.start() == 0:
        parts = question[cue.end():].split(',', 1)
        if len(parts) != 2:
            return question, [], True
        labels, body = parts[0], parts[1].strip()
    else:
        body = question[:cue.start()].strip().rstrip(',')
        if _ROLE_BOUNDARY.search(body):
            return question, [], True
        labels = _ROLE_BOUNDARY.split(question[cue.end():], maxsplit=1)[0]
    phrases = [p.strip() for p in re.split(r"\s*,\s*|\s+and\s+", labels, flags=re.I) if p.strip()]
    return body, phrases, True


def explicitly_multiple_outputs(query: str) -> bool:
    """An explicit multi-output request overrides a legacy table-hint profile."""
    question = re.sub(r"(?is)\s*\(\s*use\s+table\s+[^)]+\)\s*$", "", query).strip()
    if _group_cues(question) or re.search(r"(?i)\b(?:all|every)\s+(?:columns?|fields?|attributes?|details?|information)\b", question):
        return True
    match = re.match(r"(?is)^(?:what\s+(?:is|are)|which|give(?:\s+me)?|list|show(?:\s+me)?|find|return|report|provide)\s+(.+)", question)
    if not match:
        return False
    answer = re.split(r"(?i)\b(?:where|when|whose|with|that|who|from|having|had|has|have|is|are|was|were)\b", match[1], maxsplit=1)[0]
    return bool(re.search(r",|\band\b", answer))


def _bind_column(phrase: str, schemas: Mapping[str, Sequence[str]]) -> str | None:
    phrase_words = set(_binding_words(phrase)) - {"the", "of", "all", "their", "its", "a", "an"}
    # An entity/table name is not proof that a same-named foreign-key column
    # supplies the requested answer (e.g. TV Channel versus series.Channel).
    if any(phrase_words in (set(_binding_words(table)), set(words(table))) for table in schemas):
        return None
    if phrase_words in ({"id"}, {"name"}, {"title"}):
        candidates = [column for columns in schemas.values() for column in columns
                      if phrase_words <= set(_binding_words(column))]
        if len(candidates) > 1:
            return None
    matches = []
    for table, columns in schemas.items():
        table_words = set(_binding_words(table))
        for column in columns:
            if any(phrase_words == column_words or phrase_words - table_words == column_words
                   for column_words in (set(_binding_words(column)), set(words(column)))):
                matches.append(column)
    # Equal names across tables remain ambiguous until SQL resolution/execution.
    return matches[0] if len(matches) == 1 else None


def task_output_spec(query: str, schemas: Mapping[str, Sequence[str]] | None = None) -> TaskOutputSpec:
    schemas = schemas or {}
    question = re.sub(r"(?is)\s*\(\s*use\s+table\s+[^)]+\)\s*$", "", query).strip().rstrip("?.")
    if re.search(r"(?i)\?\s*\S|\band\s+(?:what|which|how|who|list|show|give|find)\b", question):
        return TaskOutputSpec(reason="Multiple answer clauses require semantic interpretation; no partial clause is promoted to a complete output contract.")
    if re.search(r"(?i)\b(?:maximum|minimum|average)\s+(?:number|count|sum|average)\b", question):
        return TaskOutputSpec(reason="Nested/grouped aggregate intent has multiple valid formulations; a single aggregate-family gate is not justified.")
    if re.search(r"(?i)\b(?:all|every)\s+(?:columns?|fields?|attributes?|details?|information)\b", question):
        return TaskOutputSpec(all_columns=True, reason="The question explicitly requests all fields/details; a wildcard is permitted.")
    body_question, group_phrases, grouped = _group_request(question)
    group_targets = []
    for phrase in group_phrases:
        column = _bind_column(phrase, schemas)
        if column is None and re.search(r"(?i)\bfor\s+(?:different|distinct)\b", question):
            # "different number of cylinders" names a stored grouping measure;
            # bind only when its literal field name is unique in observed schema.
            column = _bind_column(re.sub(r"(?i)^number\s+of\s+", "", phrase), schemas)
        if column is None:
            return TaskOutputSpec(reason="A requested group label is not unambiguously bound to observed schema; preserve per-group labels and keep output width advisory.")
        if not any(words(t.column) == words(column) for t in group_targets):
            group_targets.append(OutputTarget(phrase, column))
    if grouped and not group_targets:
        return TaskOutputSpec(reason="Grouping intent could not be fully resolved; preserve per-group labels and do not impose a fixed output width.")
    group_column = group_targets[0].column if group_targets else None
    request = re.match(r"(?is)^(?:what\s+(?:is|are)|give(?:\s+me)?|list|show(?:\s+me)?|find|return|report|provide)\s+(?:the\s+)?(.+)$", body_question)
    if not request:
        # Row counts are enforceable only when they are the leading answer goal.
        if re.match(r"(?i)^how many\b", body_question):
            if group_targets:
                targets = (*group_targets, OutputTarget("row count", aggregation="COUNT"))
                return TaskOutputSpec(targets, len(targets), group_column,
                                      reason="Explicit per-group count: preserve both the requested group labels and the count.")
            return TaskOutputSpec(targets=(OutputTarget("row count", aggregation="COUNT"),), reason="The leading question requests a count; a stored measure may still resolve this intent.")
        return TaskOutputSpec()
    body = re.split(r"(?i)\b(?:where|when|whose|with|that|which|who|having|ordered|sorted)\b", request[1], maxsplit=1)[0].strip()
    # Shared aggregate object: 'minimum and maximum age' contains two outputs.
    body = re.sub(r"(?i)\b(minimum|min|maximum|max|average|mean|sum)\s+and\s+(minimum|min|maximum|max|average|mean|sum)\s+(?:of\s+)?(.+)",
                  lambda m: f"{m[1]} {m[3]} and {m[2]} {m[3]}", body)
    phrases = [p.strip() for p in re.split(r"\s*,\s*|\s+and\s+", body) if p.strip()]
    targets = []
    for phrase in phrases:
        phrase = re.sub(r"(?i)^the\s+", "", phrase)
        aggregate = re.match(r"(?i)^(minimum|min|maximum|max|average|mean|sum|count|number)\s+(?:of\s+)?(.+)$", phrase)
        if aggregate:
            family = {"minimum": "MIN", "min": "MIN", "maximum": "MAX", "max": "MAX", "average": "AVG", "mean": "AVG", "sum": "SUM", "count": "COUNT", "number": "COUNT"}[aggregate[1].lower()]
            column = _bind_column(aggregate[2], schemas)
            # A numeric literal or trailing relation makes the role uncertain.
            if re.search(r"\d|\b(?:is|are|has|have|than|between)\b", aggregate[2], re.I):
                return TaskOutputSpec()
            targets.append(OutputTarget(phrase, column, family))
        else:
            # Drop only an explicit source-table suffix, never arbitrary nouns.
            source = re.split(r"(?i)\s+from\s+", phrase, maxsplit=1)[0]
            column = _bind_column(source, schemas)
            if column is None:
                return TaskOutputSpec(reason="At least one requested output could not be bound unambiguously to observed schema; output width remains advisory.")
            targets.append(OutputTarget(phrase, column))
    if not targets:
        return TaskOutputSpec()
    for target in reversed(group_targets):
        if not any(t.aggregation is None and words(t.column or "") == words(target.column) for t in targets):
            targets.insert(0, target)
    fully_bound = all(t.column is not None or t.aggregation == "COUNT" for t in targets)
    return TaskOutputSpec(tuple(targets), len(targets) if fully_bound else None, group_column, False,
                          "Explicit answer targets grounded in the question and observed schema; include each requested output and group label."
                          if fully_bound else
                          "Some output measures are not unambiguously bound; preserve known targets and group labels without imposing a fixed output width.")


def _ordered_extremum(sql: str, aggregation: str, column: str | None = None) -> bool:
    outer = [t.upper for t in sql_tokens(sql) if t.depth == 0]
    direction = "DESC" if aggregation == "MAX" else "ASC"
    if not ("GROUP" not in outer and "ORDER" in outer and "LIMIT" in outer
            and outer[outer.index("LIMIT") + 1:] in (["1"], ["1", ";"])
            and (direction in outer or (aggregation == "MIN" and "DESC" not in outer))):
        return False
    if column:
        order_tokens = [t for t in sql_tokens(sql) if t.depth == 0]
        begin, end = outer.index("ORDER") + 2, outer.index("LIMIT")
        ordered = order_tokens[begin:end]
        if ordered and ordered[-1].upper in {"ASC", "DESC"}:
            ordered = ordered[:-1]
        _, ordered_column = projected_target(" ".join(t.text for t in ordered))
        if words(ordered_column or "") != words(column):
            return False
    return True


def task_sql_issues(query: str, sql: str, schemas: Mapping[str, Sequence[str]],
                    result_width: int | None = None) -> list[str]:
    spec = task_output_spec(query, schemas)
    expressions = outer_projection(sql)
    if not expressions:
        return ["execution.query: no SELECT result is available; execute an answer query first"]
    actual = [projected_target(e) for e in expressions]
    wildcard = any(column == "*" and aggregation is None for aggregation, column in actual)
    width = result_width if result_width is not None else (None if wildcard else len(expressions))
    issues = []
    if spec.exact_width is not None:
        if wildcard:
            issues.append("projection.explicit: spell out the requested answer fields so their result shape can be verified")
        elif width != spec.exact_width:
            issues.append(f"projection.width: task requests {spec.exact_width} answer expressions, but the candidate returns {width}")
    if spec.group_key and any(aggregation for aggregation, _ in actual):
        outer_words = [t.upper for t in sql_tokens(sql) if t.depth == 0]
        if "GROUP" not in outer_words and not any(re.search(r"(?i)\bOVER\s*\(", expr) for expr in expressions):
            issues.append(f"grouping.partition: the requested per-{spec.group_key} aggregate needs grouping or partitioning, not a whole-table aggregate")
    for target in spec.targets:
        if target.aggregation:
            families = {a for a, _ in actual if a}
            if target.aggregation not in families:
                if not (target.aggregation in {"MIN", "MAX"} and not spec.group_key and _ordered_extremum(sql, target.aggregation, target.column)):
                    # If any projection is structurally complex, abstain from
                    # asserting that its equivalent aggregate is absent.
                    if all(column is not None for _, column in actual):
                        issues.append(f"aggregation.{target.aggregation}: requested output needs {target.aggregation}; recheck the aggregate or an equivalent formulation")
        if target.column and not wildcard and all(column is not None for _, column in actual):
            found = any(words(column or "") == words(target.column) and
                        (a == target.aggregation or (target.aggregation in {"MIN", "MAX"} and a is None and _ordered_extremum(sql, target.aggregation, target.column)))
                        for a, column in actual)
            if not found:
                issues.append(f"projection.target.{target.column}.{target.aggregation or 'raw'}: required answer {target.aggregation or 'raw'}({target.column}) is missing; preserve the other requested outputs")
    return issues


def task_literal_issues(query: str, sql: str) -> list[str]:
    """Protect only quoted values explicitly used as conditions in general SQL.

    Quoted output aliases, schema names, or ambiguous phrases are not conditions.
    Fuzzy requests can legitimately encode a quoted value inside a LIKE pattern.
    """
    literals = [t.text[1:-1].replace(t.text[0] * 2, t.text[0]) for t in sql_tokens(sql) if t.text.startswith(("'", '"'))]
    issues = []
    for match in re.finditer(r"\"([^\"]+)\"|(?<!\w)'([^']+)'", query):
        prefix = query[max(0, match.start() - 65):match.start()]
        if not re.search(r"(?i)\b(?:is|equals?|named|called|contains?|containing|starts? with|ends? with)\s*$", prefix):
            continue
        value = next(v for v in match.groups() if v is not None)
        fuzzy = bool(re.search(r"(?i)\b(?:contains?|containing|starts? with|ends? with)\s*$", prefix))
        if value not in literals and not (fuzzy and any(value in v for v in literals)):
            issues.append(f"condition.literal.{value}: preserve the explicit condition value {value!r}")
        if not fuzzy and any(value in v and ("%" in v or "_" in v) and v != value for v in literals):
            issues.append(f"condition.exact.{value}: an exact quoted condition must not be broadened to a wildcard pattern")
    return issues
