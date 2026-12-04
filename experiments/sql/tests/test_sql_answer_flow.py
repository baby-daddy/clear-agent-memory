import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from sql_answer_flow import SQLAnswerFlow, parse_sql_action, observe_answer_loss
from sql_memory import SQLLossEvaluator
from tools.spider_sqlite_env import SpiderSQLiteEnv


class CountedEnv(SpiderSQLiteEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        return super().step(action)


class ActionParsingTests(unittest.TestCase):
    def test_one_action_with_quoted_brackets_and_bracket_identifiers(self):
        sql = "SELECT [name], 'a]b', 'it''s [fine]' FROM people"
        action = parse_sql_action(f"Thought 2: return the fields\nAction 2: answer[{sql}]")
        self.assertEqual((action.kind, action.sql), ("answer", sql))
        self.assertEqual(parse_sql_action("inspect[DESC people]").kind, "inspect")
        self.assertEqual(parse_sql_action("answer[WITH p AS (SELECT name FROM people) SELECT name FROM p]").kind, "answer")

    def test_multi_action_and_fabricated_observations_are_rejected(self):
        for text in [
            "Action 1: answer[SELECT name FROM people]\nAction 2: submit",
            "Action 1: inspect[DESC people]\nObservation 1: [('invented',)]",
            "answer[SELECT name FROM people] submit",
            "answer[SELECT name FROM people",
            "answer[]", "submit\nThought 2: continue",
            "answer[DELETE FROM people]", "inspect[DROP TABLE people]",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_sql_action(text)

    def test_legacy_select_requires_explicit_purpose(self):
        with self.assertRaisesRegex(ValueError, "purpose is ambiguous"):
            parse_sql_action("execute[SELECT COUNT(*) FROM people]")
        self.assertEqual(parse_sql_action("execute[SHOW TABLES]").kind, "inspect")


class AnswerFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        db = sqlite3.connect(self.root / 'dev.sqlite')
        db.execute('CREATE TABLE people(name TEXT, age INTEGER)')
        db.executemany('INSERT INTO people VALUES (?, ?)', [('Ada', 20), ('Grace', 30)])
        db.execute('CREATE TABLE empty_people(name TEXT, age INTEGER)')
        db.commit()
        db.close()

    def environment(self, question='List name from people.', gold='SELECT name FROM people'):
        data = self.root / 'tasks.json'
        data.write_text(json.dumps([{'db': 'dev', 'query': question, 'gold': gold}]), encoding='utf-8')
        env = CountedEnv(data_path=data, sqlite_root=self.root, work_root=self.root / 'work')
        env.reset(0)
        self.addCleanup(env.close)
        return env

    def test_inspection_does_not_replace_answer_and_submit_restores_in_counted_turn(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=10)
        flow.step('inspect[DESC people]', 1)
        flow.step('answer[SELECT name FROM people]', 2)
        step = flow.step('inspect[SELECT COUNT(*) FROM people]', 3)
        self.assertEqual(flow.candidate_sql, 'SELECT name FROM people')
        self.assertEqual(step['C_event']['state'], 'gathering_evidence')
        self.assertIsNone(flow.monitor.pending_correction)
        restored = flow.step('submit', 4)
        self.assertEqual(restored['action_kind'], 'answer')
        self.assertEqual(restored['requested_action_kind'], 'submit')
        self.assertEqual(len(env.actions), 4)
        self.assertFalse(restored['done'])
        action, reason = flow.forced_action(5)
        self.assertEqual(action.kind, 'submit')
        end = flow.step(action.render(), 5, automatic_reason=reason)
        self.assertEqual(end['reward'], 1)
        self.assertEqual(env.actions[-2:], ['SELECT name FROM people', 'submit'])

    def test_failed_query_and_constraint_violation_keep_saved_answer(self):
        for revised in ['SELECT missing FROM people', 'SELECT name, age FROM people']:
            with self.subTest(revised=revised):
                env = self.environment()
                flow = SQLAnswerFlow(env, max_turns=6)
                flow.step('inspect[DESC people]', 1)
                flow.step('answer[SELECT name FROM people]', 2)
                failed = flow.step(f'answer[{revised}]', 3)
                self.assertTrue(failed['C_event']['issues'])
                self.assertEqual(flow.candidate_sql, 'SELECT name FROM people')
                flow.step('submit', 4)
                final = flow.step('submit', 5)
                self.assertEqual(final['reward'], 1)

    def test_actual_improved_answer_can_replace_candidate(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=8)
        flow.step('answer[SELECT name FROM people WHERE age = 20]', 1)
        flow.step('inspect[SELECT DISTINCT age FROM people]', 2)
        revised = flow.step('answer[SELECT name FROM people]', 3)
        self.assertTrue(revised['candidate_updated'])
        self.assertEqual(len(flow.candidate_history), 2)
        self.assertEqual(flow.step('submit', 4)['reward'], 1)

    def test_empty_zero_and_null_answers_survive_two_inspections(self):
        cases = [
            ('List name from empty_people.', 'SELECT name FROM empty_people'),
            ('How many people are in empty_people?', 'SELECT COUNT(*) FROM empty_people'),
            ('What is the average age from empty_people?', 'SELECT AVG(age) FROM empty_people'),
        ]
        for question, sql in cases:
            with self.subTest(sql=sql):
                env = self.environment(question, sql)
                flow = SQLAnswerFlow(env, max_turns=10)
                flow.step(f'answer[{sql}]', 1)
                self.assertTrue(flow.candidate.empty_like)
                flow.step('inspect[SELECT COUNT(*) FROM empty_people]', 2)
                flow.step('inspect[DESC empty_people]', 3)
                self.assertEqual(flow.forced_action(4), (None, None))
                restored = flow.step('inspect[SELECT age FROM empty_people]', 4)
                self.assertEqual(restored['action'], sql)
                self.assertEqual(restored['automatic_reason'], 'empty_inspection_limit')
                action, reason = flow.forced_action(5)
                final = flow.step(action.render(), 5, automatic_reason=reason)
                self.assertEqual(final['reward'], 1)
                self.assertEqual(len(env.actions), 5)

    def test_second_empty_result_inspection_can_still_lead_to_a_real_correction(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=10)
        flow.step('answer[SELECT name FROM people WHERE age > 100]', 1)
        flow.step('inspect[SELECT COUNT(*) FROM people]', 2)
        flow.step('inspect[SELECT MIN(age), MAX(age) FROM people]', 3)
        self.assertEqual(flow.forced_action(4), (None, None))
        step = flow.step('answer[SELECT name FROM people]', 4)
        self.assertTrue(step['candidate_updated'])
        self.assertEqual(flow.step('submit', 5)['reward'], 1)

    def test_final_turn_cannot_score_a_stale_probe_or_an_unselected_result(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=4)
        flow.step('answer[SELECT name FROM people]', 1)
        flow.step('inspect[SELECT COUNT(*) FROM people]', 2)
        final = flow.step('submit', 4, automatic_reason='budget_submit')
        self.assertFalse(final['done'])
        self.assertTrue(final['validation_issues'])
        self.assertEqual(len(env.actions), 2)
        other = SQLAnswerFlow(env, max_turns=2)
        other.step('inspect[SELECT name FROM people]', 1)
        self.assertFalse(other.step('submit', 2)['done'])

    def test_final_two_turns_restore_and_submit_without_extra_execution(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=10)
        flow.step('answer[SELECT name FROM people]', 1)
        for turn in range(2, 9):
            flow.step('inspect[SELECT COUNT(*) FROM people]', turn)
        for turn in [9, 10]:
            action, reason = flow.forced_action(turn)
            result = flow.step(action.render(), turn, automatic_reason=reason)
        self.assertEqual(result['reward'], 1)
        self.assertEqual(len(env.actions), 10)
        self.assertEqual(env.actions[-2:], ['SELECT name FROM people', 'submit'])

    def test_protocol_error_executes_nothing_and_preserves_candidate(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=5)
        flow.step('answer[SELECT name FROM people]', 1)
        invalid = flow.step('Action 2: inspect[SELECT COUNT(*) FROM people]\nAction 3: submit', 2)
        self.assertFalse(invalid['executed'])
        self.assertEqual(env.actions, ['SELECT name FROM people'])
        self.assertEqual(flow.step('submit', 3)['reward'], 1)

    def test_successful_inspections_are_not_answer_oscillation(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=10)
        loss = SQLLossEvaluator()
        for turn, sql in enumerate(['SELECT name FROM people', 'SELECT age FROM people', 'SELECT COUNT(*) FROM people'], 1):
            step = flow.step(f'inspect[{sql}]', turn)
            self.assertEqual(observe_answer_loss(loss, step, turn=turn, max_turns=10), (0.0, []))
        self.assertEqual(len(loss.recent_selects), 0)

    def test_answer_selection_never_reads_gold_or_intermediate_rewards(self):
        env = self.environment()
        class ExecutionOnly:
            query = env.query
            def step(self, action):
                if action == 'submit':
                    raise AssertionError('No evaluation is allowed during candidate selection')
                rows, _, _, info = env.step(action)
                return rows, 12345, False, info
            def __getattr__(self, name):
                raise AssertionError(f'Forbidden environment access: {name}')
        flow = SQLAnswerFlow(ExecutionOnly(), max_turns=5)
        flow.step('answer[SELECT name FROM people]', 1)
        flow.step('inspect[SELECT COUNT(*) FROM people]', 2)
        self.assertEqual(flow.candidate_sql, 'SELECT name FROM people')
        self.assertFalse(flow.report()['uses_gold'])

    def test_new_schema_can_reject_old_candidate_without_forced_retry_loop(self):
        env = self.environment('List name and age from people.', 'SELECT name, age FROM people')
        flow = SQLAnswerFlow(env, max_turns=10)
        # Before observing schema C cannot bind the two output roles reliably.
        flow.step('answer[SELECT name FROM people]', 1)
        flow.step('inspect[DESC people]', 2)
        restored = flow.step('submit', 3)
        self.assertTrue(restored['C_event']['issues'])
        self.assertFalse(restored['done'])
        self.assertEqual(flow.forced_action(4), (None, None))
        flow.step('answer[SELECT name, age FROM people]', 4)
        self.assertEqual(flow.step('submit', 5)['reward'], 1)

    def test_inspection_failure_does_not_destroy_answer_or_masquerade_as_correction(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=8)
        flow.step('answer[SELECT name FROM people]', 1)
        step = flow.step('inspect[SELECT unknown FROM missing]', 2)
        self.assertFalse(step['valid_action'])
        self.assertEqual(step['C_event']['state'], 'inspection_failed')
        self.assertEqual(flow.candidate_sql, 'SELECT name FROM people')
        self.assertIsNone(flow.monitor.pending_correction)
        flow.step('submit', 3)
        self.assertEqual(flow.step('submit', 4)['reward'], 1)

    def test_bad_inspection_counts_as_error_but_restoration_is_not_stagnation(self):
        env = self.environment()
        flow = SQLAnswerFlow(env, max_turns=8)
        loss = SQLLossEvaluator()
        for turn in [1, 2]:
            step = flow.step('inspect[SELECT bad FROM missing]', turn)
            value, _ = observe_answer_loss(loss, step, turn=turn, max_turns=8)
        self.assertGreater(value, 0.75)
        flow.step('answer[SELECT name FROM people]', 3)
        flow.step('inspect[SELECT COUNT(*) FROM people]', 4)
        restored = flow.step('submit', 5)
        self.assertEqual(observe_answer_loss(loss, restored, turn=5, max_turns=8), (0.0, []))


if __name__ == '__main__':
    unittest.main()
