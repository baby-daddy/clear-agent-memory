"""Separate evidence queries from answer candidates; never consult evaluation data."""
from __future__ import annotations

from dataclasses import dataclass
import re

from sql_memory import SQLProjectionMonitor, SQLTaskContract
from sql_task_validation import outer_projection, sql_tokens
from sqlite_sql.env import ACTION_EXEC

ANSWER_FLOW_VERSION = "answer-flow-v1"
ANSWER_FLOW_PROTOCOL = {
    "answer_flow_version": ANSWER_FLOW_VERSION,
    "action_protocol": "inspect[SQL], answer[SQL], submit; exactly one action per reply",
    "few_shot": "One inspect/answer/submit demonstration including a legitimate empty answer",
    "turn_counting": "Every action attempt counts; reserve the last turn for submit and the penultimate turn for executing the selected answer when one exists",
    "empty_result_inspections": 2,
    "answer_selection": "Explicit answer intent, actual execution, known task constraints; no gold or reward access",
}

ACTION_GUIDANCE = """
ACTION PROTOCOL:
- Return exactly one Thought and one Action for the current turn. Never invent an Observation or future turns.
- inspect[SQL] gathers evidence (SHOW TABLES, DESC, samples, value checks, diagnostic counts). It never replaces the answer.
- answer[SQL] executes a proposed answer. Use it only for SQL that directly answers the question, including a COUNT when the question asks for a count.
- submit submits the selected answer. After inspection the runner re-executes that answer in a counted turn before submitting.
- Use SQLite query syntax; SHOW TABLES and DESC table are also supported inspection commands.
- Empty rows, zero, and NULL are valid results, not evidence of an error. If uncertain, use at most two targeted inspections after an empty/zero/NULL answer, then finalize unless actual evidence establishes a defect.
- Do not broaden filters, alter joins, or add/remove DISTINCT just to obtain a nonempty or more pleasing result. Explain the observed defect before replacing an answer.
- A passed constraint check is not proof of semantic correctness. Preserve the requested fields, conditions, grouping and duplicate semantics.
"""

CLEAR_EXAMPLE = (
    "\nExample:\nQuestion: List the names of players.\n"
    "Thought 1: Inspect the player columns.\nAction 1: inspect[DESC players]\n"
    "Observation 1: [('id', 'integer'), ('name', 'text')]\n"
    "Thought 2: Return the requested names.\nAction 2: answer[SELECT name FROM players]\n"
    "Observation 2: []\nThought 3: No players match; the empty answer is valid.\nAction 3: submit\n"
)


def initial_answer_prompt(query: str, demonstrations: str = CLEAR_EXAMPLE) -> str:
    return (
        "Use SQL to answer the question through real database execution.\n" + ACTION_GUIDANCE
        + demonstrations
        + f"\nQuestion: {query}\n" + SQLTaskContract.from_query(query).format_for_prompt() + "\n"
    )

@dataclass(frozen=True)
class SQLAction:
    kind: str
    sql: str = ""

    def render(self) -> str:
        return "submit" if self.kind == "submit" else f"{self.kind}[{self.sql}]"


def parse_sql_action(response: str) -> SQLAction:
    """Strict framing, balanced SQL brackets and no model-produced observations."""
    text = response.strip()
    labels = list(re.finditer(r"(?im)^\s*Action\s+\d+\s*:\s*", text))
    if len(labels) > 1 or re.search(r"(?im)^\s*Observation(?:\s+\d+)?\s*:", text):
        raise ValueError("Return one action only; observations must come from the database.")
    body = text[labels[0].end():].strip() if labels else text
    if body.lower() == "submit":
        return SQLAction("submit")
    match = re.match(r"(?i)^(inspect|answer|execute)\[", body)
    if not match:
        raise ValueError("Use inspect[SQL], answer[SQL], or submit.")
    # The lexer consumes complete quoted values/comments before brackets are counted.
    start = match.end()
    depth = 1
    end = None
    for token in sql_tokens(body[start:]):
        if token.text == "[":
            depth += 1
        elif token.text == "]":
            depth -= 1
            if depth == 0:
                end = start + token.start
                break
    if end is None or body[end + 1:].strip():
        raise ValueError("Close the SQL action bracket and emit no additional actions or observations.")
    sql = body[start:end].strip().rstrip(";").strip()
    if not sql:
        raise ValueError("SQL cannot be empty.")
    kind = match[1].lower()
    if kind == "execute":
        if outer_projection(sql):
            raise ValueError("SELECT purpose is ambiguous: use inspect[SQL] for evidence or answer[SQL] for an answer.")
        kind = "inspect"  # Legacy schema commands remain unambiguous.
    tokens = sql_tokens(sql)
    first = tokens[0].upper if tokens else ""
    query = first in {"SELECT", "WITH"} and bool(outer_projection(sql))
    schema = bool(re.fullmatch(r"(?is)SHOW\s+TABLES|(?:DESC|DESCRIBE|SHOW\s+COLUMNS\s+FROM)\s+.+", sql))
    if not query and not (kind == "inspect" and schema):
        raise ValueError("Answers require SELECT/WITH; inspections require a query or SHOW TABLES/DESC.")
    return SQLAction(kind, sql)


@dataclass(frozen=True)
class AnswerCandidate:
    sql: str
    turn: int
    empty_like: bool


class SQLAnswerFlow:
    """One step performs at most one environment action, within a strict budget."""

    def __init__(self, env, *, max_turns: int, max_empty_inspections: int = 2):
        if max_turns < 2:
            raise ValueError("max_turns must allow an answer execution and submit (at least 2).")
        self.env = env
        self.max_turns = max_turns
        self.max_empty_inspections = max_empty_inspections
        self.monitor = SQLProjectionMonitor(env.query, require_execution_evidence=True)
        self.candidate: AnswerCandidate | None = None
        self.inspections = 0
        self.finalizing = False
        self.candidate_history: list[dict] = []

    @property
    def candidate_sql(self) -> str:
        return self.candidate.sql if self.candidate else ""

    def _fresh(self) -> bool:
        event = self.monitor.execution
        return bool(self.candidate and event and self.monitor.current_observation_is_result
                    and event["sql"] == self.candidate.sql and not event["issues"])

    def forced_action(self, turn: int) -> tuple[SQLAction | None, str | None]:
        if turn == self.max_turns:
            return SQLAction("submit"), "budget_submit"
        if self.candidate:
            if turn == self.max_turns - 1:
                return SQLAction("answer", self.candidate.sql), "budget_answer_restore"
            if self.finalizing:
                if self._fresh():
                    return SQLAction("submit"), "finalize_selected_answer"
                return SQLAction("answer", self.candidate.sql), "restore_selected_answer"
        return None, None

    def feedback_prompt(self, turn: int) -> str:
        selected = self.candidate_sql or "none; execute answer[SQL] first"
        inspection_note = ""
        if self.candidate and self.candidate.empty_like:
            inspection_note = (f"Empty/zero/NULL answer checks used: {self.inspections}/{self.max_empty_inspections}. "
                               "If evidence proves a defect, execute a corrected answer; otherwise submit. "
                               "Further inspections beyond the limit restore the selected answer instead.\n")
        return (f"\nSelected answer SQL: {selected}\n"
                f"Turns left including this turn: {self.max_turns - turn + 1}. "
                "The final turn is reserved for submit. Inspections cannot replace the selected answer.\n"
                + inspection_note + self.monitor.feedback_prompt())

    def step(self, response: str, turn: int, *, automatic_reason: str | None = None) -> dict:
        if not 1 <= turn <= self.max_turns:
            raise ValueError("Turn outside the episode budget.")
        result = dict(response=response, reward=0.0, done=False, valid_action=False,
                      validation_issues=[], schema_update=False, C_event=None,
                      result_columns=None, candidate_updated=False, executed=False,
                      automatic_reason=automatic_reason, info={})
        try:
            requested = parse_sql_action(response)
        except ValueError as exc:
            result.update(action="invalid_action", action_kind="invalid", requested_action_kind="invalid",
                          observation=f"Action protocol error: {exc}", forced_submit=False, forced_answer=False)
            return result
        action = requested
        # Let the model use the second inspection's evidence to revise its answer.
        # Only a request for another inspection triggers the limit, not the next turn itself.
        if (action.kind == "inspect" and self.candidate and self.candidate.empty_like
                and self.inspections >= self.max_empty_inspections and turn < self.max_turns):
            action = SQLAction("answer", self.candidate.sql)
            automatic_reason = "empty_inspection_limit"
            self.finalizing = True
        # A submit after inspection restores the saved SQL as THIS turn's only action.
        if action.kind == "submit" and self.candidate and not self._fresh() and turn < self.max_turns:
            action = SQLAction("answer", self.candidate.sql)
            automatic_reason = "restore_before_submit"
            self.finalizing = True
        result.update(action=action.sql if action.kind != "submit" else "submit",
                      action_kind=action.kind, requested_action_kind=requested.kind,
                      automatic_reason=automatic_reason,
                      forced_submit=bool(automatic_reason and action.kind == "submit"),
                      forced_answer=bool(automatic_reason and action.kind == "answer"))
        if action.kind == "submit":
            issues = self.monitor.validate_submit(self.candidate_sql, self._fresh())
            if not self.candidate:
                issues.insert(0, "answer.missing: no executed, constraint-checked answer is selected")
            if issues:
                result.update(validation_issues=issues, observation=(
                    "SUBMIT BLOCKED BY E2 PROJECTION MONITOR: " + "; ".join(issues)
                    + ". Execute answer[SQL] satisfying the task, then submit."))
                result["info"] = {ACTION_EXEC: False, "submit_blocked": True, "validation_issues": issues}
                return result
        observation, reward, done, info = self.env.step(result["action"])
        valid = bool(info.get(ACTION_EXEC, True))
        result.update(observation=observation, reward=reward, done=done, valid_action=valid,
                      info=info, result_columns=info.get("result_columns"), executed=True)
        if action.kind == "submit":
            return result
        result["schema_update"] = valid and self.monitor.observe_schema(action.sql, observation)
        if action.kind == "inspect":
            result["C_event"] = self.monitor.observe_inspection(valid_action=valid)
            if self.candidate:
                self.inspections += 1
            return result
        event = self.monitor.observe_execution(action.sql, observation, valid, turn=turn,
                                               result_columns=info.get("result_columns"))
        result["C_event"] = event
        if valid and not event["issues"]:
            changed = action.sql != self.candidate_sql
            empty_like = observation == [] or (len(observation) == 1 and
                all(value is None or value == 0 for value in observation[0]))
            self.candidate = AnswerCandidate(action.sql, turn, empty_like)
            if changed:
                self.inspections = 0
                self.candidate_history.append({"turn": turn, "sql": action.sql, "empty_like": empty_like})
            result["candidate_updated"] = changed
            if automatic_reason:
                self.finalizing = True
        else:
            # Keep the saved answer, but do not loop forever if fresh schema disproves it.
            self.finalizing = False
            if automatic_reason:
                self.inspections = 0
        return result

    def report(self) -> dict:
        return {"version": ANSWER_FLOW_VERSION, "selected_sql": self.candidate_sql,
                "candidate_history": self.candidate_history,
                "inspections_after_candidate": self.inspections, "uses_gold": False}


def observe_answer_loss(evaluator, step: dict, *, turn: int, max_turns: int):
    """Evidence collection does not count as answer oscillation or an attempted repair."""
    if step["action_kind"] == "inspect" and step["valid_action"]:
        return 0.0, []
    if step["forced_answer"] and step["valid_action"] and not step["C_event"]["issues"]:
        return 0.0, []
    return evaluator.observe(action=step["action"], observation=step["observation"],
                             valid_action=step["valid_action"], turn=turn, max_turns=max_turns)
