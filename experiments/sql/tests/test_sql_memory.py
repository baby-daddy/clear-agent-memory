import tempfile
import unittest
from pathlib import Path

from sql_memory import (
    SQLLossEvaluator,
    SQLMemoryDB,
    SQLProjectionMonitor,
    build_memory_item,
    build_system_prompt,
    extract_table_hint,
    infer_aggregation_intent,
    infer_query_type,
)


class MemoryFeatureTests(unittest.TestCase):
    def test_extracts_sql_task_features(self):
        query = "How many schools are listed? (Use table table_1_42)"
        self.assertEqual(extract_table_hint(query), "table_1_42")
        self.assertEqual(infer_query_type(query), "count")

    def test_adaptive_system_prompt_contains_projection_contract(self):
        prompt = build_system_prompt("How many players are listed? (Use table roster)")
        self.assertIn("Never use SELECT *", prompt)
        self.assertIn("Language-only aggregation intent: COUNT", prompt)

    def test_only_success_is_saved_and_duplicates_are_ignored(self):
        with tempfile.TemporaryDirectory() as temp:
            db = SQLMemoryDB(Path(temp) / "memory.jsonl")
            item = build_memory_item(
                query="Who won? (Use table winners)",
                database="dev",
                actions=["SELECT name FROM winners", "submit"],
                observations=["[('Ada',)]", "[('Ada',)]"],
                valid_actions=[True, True],
                reward=1.0,
                reflection_count=0,
                task_id=1,
            )
            self.assertTrue(db.append(item))
            self.assertFalse(db.append(item))
            self.assertEqual(len(SQLMemoryDB(db.path)), 1)

            failed = dict(item, query="failed", success=0)
            self.assertFalse(db.append(failed))
            self.assertEqual(len(db), 1)

    def test_retrieval_prefers_same_table_and_query_type(self):
        with tempfile.TemporaryDirectory() as temp:
            db = SQLMemoryDB(Path(temp) / "memory.jsonl")
            for task_id, query, sql in [
                (1, "How many players? (Use table roster)", "SELECT COUNT(*) FROM roster"),
                (2, "Which city hosted? (Use table events)", "SELECT city FROM events"),
            ]:
                db.append(build_memory_item(
                    query=query,
                    database="dev",
                    actions=[sql, "submit"],
                    observations=["[]", "[]"],
                    valid_actions=[True, True],
                    reward=1.0,
                    reflection_count=0,
                    task_id=task_id,
                ))
            found = db.retrieve("How many schools? (Use table roster)", "dev", top_k=1)
            self.assertEqual(found[0]["table"], "roster")


class LossEvaluatorTests(unittest.TestCase):
    def test_repeated_invalid_sql_crosses_reflection_threshold(self):
        evaluator = SQLLossEvaluator()
        first, _ = evaluator.observe(
            action="SELECT bad FROM missing", observation="Error", valid_action=False,
            turn=1, max_turns=8,
        )
        second, reasons = evaluator.observe(
            action="SELECT bad FROM missing", observation="Error", valid_action=False,
            turn=2, max_turns=8,
        )
        self.assertLessEqual(first, 0.75)
        self.assertGreater(second, 0.75)
        self.assertIn("repeated action", reasons)

    def test_valid_but_drifting_selects_trigger_loss(self):
        evaluator = SQLLossEvaluator()
        actions = [
            "SELECT name FROM roster WHERE id = 1",
            "SELECT name, id FROM roster WHERE id = 1",
            "SELECT COUNT(name) FROM roster WHERE id = 1",
        ]
        loss = 0.0
        reasons = []
        for turn, action in enumerate(actions, 1):
            loss, reasons = evaluator.observe(
                action=action, observation=[("Ada",)], valid_action=True,
                turn=turn, max_turns=8,
            )
        self.assertGreater(loss, 0.75)
        self.assertIn("valid SQL candidates are not structurally converging", reasons)


class ProjectionMonitorTests(unittest.TestCase):
    def test_blocks_star_extra_columns_and_wrong_aggregation(self):
        lookup = SQLProjectionMonitor("Who is listed? (Use table roster)")
        self.assertTrue(lookup.validate_submit("SELECT * FROM roster", True))
        self.assertTrue(lookup.validate_submit("SELECT name, id FROM roster", True))
        self.assertEqual(lookup.validate_submit("SELECT name FROM roster", True), [])

        count = SQLProjectionMonitor("How many players are listed? (Use table roster)")
        issues = count.validate_submit("SELECT name FROM roster", True)
        self.assertTrue(any("requires COUNT" in issue for issue in issues))
        self.assertEqual(count.validate_submit("SELECT COUNT(name) FROM roster", True), [])

    def test_schema_named_measure_overrides_language_only_aggregation(self):
        monitor = SQLProjectionMonitor("How many Sikhs are in Japan? (Use table demographics)")
        changed = monitor.observe_schema(
            "DESC demographics",
            [("Country", "text"), ("No._of_Sikhs", "integer")],
        )
        self.assertTrue(changed)
        self.assertIsNone(monitor.effective_required_aggregation)
        self.assertIn("SCHEMA-GROUNDED OVERRIDE", monitor.prompt_update())
        self.assertEqual(
            monitor.validate_submit("SELECT `No._of_Sikhs` FROM demographics WHERE Country = 'Japan'", True),
            [],
        )
        self.assertTrue(
            monitor.validate_submit("SELECT COUNT(`No._of_Sikhs`) FROM demographics", True)
        )

    def test_filter_bound_average_is_not_an_avg_requirement(self):
        query = (
            "Which country had an interview score of 9.40 and average of 9.44? "
            "(Use table table_1_11884814_3)"
        )
        aggregation, confidence, _ = infer_aggregation_intent(query)
        self.assertIsNone(aggregation)
        self.assertEqual(confidence, "high")

        monitor = SQLProjectionMonitor(query)
        monitor.observe_schema(
            "DESC table_1_11884814_3",
            [
                ("Country", "text"),
                ("Interview", "real"),
                ("Swimsuit", "real"),
                ("Evening_Gown", "real"),
                ("Average", "real"),
            ],
        )
        self.assertEqual(monitor.roles.answer_columns, ["Country"])
        self.assertEqual(monitor.roles.filter_columns, ["Interview", "Average"])
        self.assertIsNone(monitor.roles.aggregation)
        self.assertEqual(
            monitor.validate_submit(
                "SELECT Country FROM table_1_11884814_3 "
                "WHERE Interview = 9.40 AND Average = 9.44",
                True,
            ),
            [],
        )
        self.assertTrue(
            monitor.validate_submit(
                "SELECT Country FROM table_1_11884814_3 GROUP BY Country "
                "HAVING AVG(Interview) = 9.40 AND AVG(Average) = 9.44",
                True,
            )
        )

    def test_true_average_target_requires_avg(self):
        monitor = SQLProjectionMonitor(
            "What is the average of Score? (Use table results)"
        )
        monitor.observe_schema(
            "DESC results",
            [("Player", "text"), ("Score", "real")],
        )
        self.assertEqual(monitor.roles.answer_columns, ["Score"])
        self.assertEqual(monitor.roles.aggregation, "AVG")
        self.assertEqual(
            monitor.validate_submit("SELECT AVG(Score) FROM results", True), []
        )
        self.assertTrue(monitor.validate_submit("SELECT Score FROM results", True))

    def test_medium_confidence_superlative_does_not_hard_block(self):
        monitor = SQLProjectionMonitor(
            "Which episode has the highest number? (Use table episodes)"
        )
        monitor.observe_schema(
            "DESC episodes",
            [("Episode", "text"), ("Number", "integer")],
        )
        self.assertEqual(monitor.roles.aggregation_confidence, "medium")
        self.assertEqual(
            monitor.validate_submit("SELECT Episode FROM episodes ORDER BY Number DESC LIMIT 1", True),
            [],
        )

    def test_heuristic_answer_and_filter_roles_are_prompt_only(self):
        monitor = SQLProjectionMonitor(
            "Which Player has a Height in Ft of 6.7? (Use table roster)"
        )
        monitor.observe_schema(
            "DESC roster",
            [("Player", "text"), ("Height_in_Ft", "text")],
        )
        self.assertEqual(monitor.roles.answer_columns, ["Player"])
        self.assertEqual(monitor.roles.filter_columns, ["Height_in_Ft"])
        self.assertEqual(monitor.roles.hard_answer_columns, [])
        self.assertIn("ROLE GUIDANCE (non-blocking)", monitor.prompt_update())
        # A possibly wrong role interpretation must not manufacture a terminal
        # failure; the evaluator, not the heuristic, decides answer correctness.
        self.assertEqual(
            monitor.validate_submit(
                "SELECT Height_in_Ft FROM roster WHERE Player = 'Ada'", True
            ),
            [],
        )

    def test_strict_bidirectional_role_binding_can_become_a_hard_rule(self):
        monitor = SQLProjectionMonitor(
            "What is the Attendance where Score is L 92-101? (Use table results)"
        )
        monitor.observe_schema(
            "DESC results",
            [("Attendance", "integer"), ("Score", "text")],
        )
        self.assertEqual(monitor.roles.hard_answer_columns, ["Attendance"])
        self.assertEqual(monitor.roles.hard_filter_columns, ["Score"])
        self.assertIn("VERIFIED HARD ROLES", monitor.prompt_update())
        self.assertEqual(
            monitor.validate_submit(
                "SELECT Attendance FROM results WHERE Score = 'L 92-101'", True
            ),
            [],
        )
        issues = monitor.validate_submit(
            "SELECT Score FROM results WHERE Score = 'L 92-101'", True
        )
        self.assertTrue(any("verified answer column" in issue for issue in issues))

    def test_condition_literals_preserve_quotes_dashes_and_exactness(self):
        monitor = SQLProjectionMonitor(
            'What is the Attendance where Score is "L 92-101"? (Use table results)'
        )
        monitor.observe_schema(
            "DESC results",
            [("Attendance", "integer"), ("Score", "text")],
        )
        self.assertEqual(
            monitor.validate_submit(
                "SELECT Attendance FROM results WHERE Score = 'L 92-101'", True
            ),
            [],
        )
        altered = monitor.validate_submit(
            "SELECT Attendance FROM results WHERE Score = 'L 92101'", True
        )
        self.assertTrue(any("quoted condition literal" in issue for issue in altered))
        self.assertTrue(any("dash-bearing condition literal" in issue for issue in altered))
        broad = monitor.validate_submit(
            "SELECT Attendance FROM results WHERE Score LIKE '%L 92-101%'", True
        )
        self.assertTrue(any("wildcard LIKE" in issue for issue in broad))

    def test_explicit_fuzzy_request_allows_wildcard_like(self):
        monitor = SQLProjectionMonitor(
            "Which title contains Great Expectations? (Use table books)"
        )
        self.assertEqual(
            monitor.validate_submit(
                "SELECT title FROM books WHERE title LIKE '%Great Expectations%'", True
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
