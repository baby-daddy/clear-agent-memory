import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from sqlite_sql.env import ACTION_EXEC, SQLiteSqlEnv, score_results


class RewardTests(unittest.TestCase):
    def test_exact_match(self):
        metrics = score_results([(1,), (2,)], [(1,), (2,)])
        self.assertEqual(metrics["reward"], 1.0)

    def test_reversed_order(self):
        metrics = score_results([(2,), (1,)], [(1,), (2,)])
        self.assertEqual(metrics["iou"], 1.0)
        self.assertEqual(metrics["kendall_tau"], -1.0)
        self.assertEqual(metrics["reward"], 0.0)


class EnvironmentTests(unittest.TestCase):
    def test_mysql_inspection_and_submit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = sqlite3.connect(root / "dev.sqlite")
            db.execute('CREATE TABLE "players" ("id" INTEGER PRIMARY KEY, "name" TEXT)')
            db.execute('INSERT INTO "players" VALUES (1, "Ada"), (2, "Grace")')
            db.commit()
            db.close()
            data = root / "tasks.json"
            data.write_text(json.dumps([
                {"db": "dev", "query": "Who is first?", "gold": "SELECT name FROM players WHERE id = 1"}
            ]), encoding="utf-8")

            env = SQLiteSqlEnv(data_path=data, sqlite_root=root, work_root=root / "runs")
            try:
                env.reset(0)
                tables, _, _, info = env.step("SHOW TABLES")
                self.assertIn(("players",), tables)
                self.assertTrue(info[ACTION_EXEC])
                description, _, _, _ = env.step("DESC players")
                self.assertEqual(description[1][0], "name")
                rows, _, _, _ = env.step('SELECT "name" FROM "players" WHERE "id" = 1')
                self.assertEqual(rows, [("Ada",)])
                _, reward, done, _ = env.step("submit")
                self.assertTrue(done)
                self.assertEqual(reward, 1.0)
            finally:
                env.close()

    def test_result_column_feedback_includes_empty_results_without_stale_inspection_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = sqlite3.connect(root / 'dev.sqlite')
            db.execute('CREATE TABLE people(name TEXT, age INTEGER)')
            db.commit()
            db.close()
            data = root / 'tasks.json'
            data.write_text(json.dumps([{'db': 'dev', 'query': 'List name and age.',
                                         'gold': 'SELECT name, age FROM people'}]), encoding='utf-8')
            env = SQLiteSqlEnv(data_path=data, sqlite_root=root, work_root=root / 'work')
            try:
                env.reset(0)
                rows, _, _, info = env.step('SELECT name, age FROM people')
                self.assertEqual(rows, [])
                self.assertEqual(info['result_columns'], ['name', 'age'])
                self.assertNotIn('gold_sql_original', info)
                _, _, _, info = env.step('DESC people')
                self.assertNotIn('result_columns', info)
            finally:
                env.close()

    def test_mysql_compat_for_text_numeric_and_case_insensitive_comparisons(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = sqlite3.connect(root / "dev.sqlite")
            db.execute(
                'CREATE TABLE "scores" ("Country" TEXT, "Interview" TEXT, "Average" TEXT)'
            )
            db.execute('INSERT INTO "scores" VALUES ("Japan", "9.40", "9.44")')
            db.commit()
            db.close()
            data = root / "tasks.json"
            data.write_text(json.dumps([{
                "db": "dev",
                "query": "Which country had interview 9.40 and average 9.44?",
                "gold": (
                    "SELECT Country FROM scores "
                    "WHERE Interview = 9.40 AND Average = 9.44"
                ),
            }]), encoding="utf-8")

            env = SQLiteSqlEnv(data_path=data, sqlite_root=root, work_root=root / "runs")
            try:
                env.reset(0)
                rows, _, _, info = env.step(
                    "SELECT Country FROM scores "
                    "WHERE Interview = '9.40' AND Average = '9.44' "
                    "AND Country = 'japan'"
                )
                self.assertTrue(info[ACTION_EXEC])
                self.assertEqual(rows, [("Japan",)])
                _, reward, done, _ = env.step("submit")
                self.assertTrue(done)
                self.assertEqual(reward, 1.0)
            finally:
                env.close()

    def test_imported_wrapper_quotes_and_lost_dashes_are_normalized_in_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = sqlite3.connect(root / "dev.sqlite")
            db.execute('CREATE TABLE "games" ("Title" TEXT, "Score" TEXT, "Answer" TEXT)')
            db.execute(
                'INSERT INTO "games" VALUES (?, ?, ?)',
                ('"Don\'t Stop Believin\'"', "L 92101", "found"),
            )
            db.commit()
            db.close()
            data = root / "tasks.json"
            data.write_text(json.dumps([{
                "db": "dev",
                "query": "Find the answer.",
                "gold": "SELECT Answer FROM games WHERE Score = 'L 92101'",
            }]), encoding="utf-8")

            env = SQLiteSqlEnv(data_path=data, sqlite_root=root, work_root=root / "runs")
            try:
                env.reset(0)
                title_rows, _, _, _ = env.step(
                    "SELECT Answer FROM games WHERE Title = 'don''t stop believin'''"
                )
                self.assertEqual(title_rows, [("found",)])
                dash_rows, _, _, _ = env.step(
                    "SELECT Answer FROM games WHERE Score = 'l 92-101'"
                )
                self.assertEqual(dash_rows, [("found",)])
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
