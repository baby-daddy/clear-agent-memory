import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from sqlite_sql.column_alignment import explicit_column_order
from sqlite_sql.env import SQLiteSqlEnv, score_results

SCHEMA = {'country': ['Continent', 'Population', 'LifeExpectancy'],
          'people': ['id', 'name', 'age'], 'other': ['id', 'name']}


class ColumnAlignmentTests(unittest.TestCase):
    def score(self, a, g, agent_sql, gold_sql, **kwargs):
        return score_results(a, g, agent_sql=agent_sql, gold_sql=gold_sql, schemas=SCHEMA, **kwargs)

    def test_aggregate_fields_are_aligned_by_expression_not_alias(self):
        result = self.score([('Africa', 100, 50)], [(100, 50, 'Africa')],
            'SELECT c.Continent AS average, SUM(c.Population) AS continent, AVG(c.LifeExpectancy) AS population FROM country c GROUP BY c.Continent',
            'SELECT SUM(Population), AVG(LifeExpectancy), Continent FROM country GROUP BY Continent')
        self.assertEqual(result['reward'], 1)
        self.assertEqual(result['positional_reward'], 0)
        self.assertEqual(result['column_alignment']['agent_indices_in_gold_order'], [1, 2, 0])

    def test_bare_and_quoted_aliases_and_comments(self):
        r = self.score([('Ada', 30)], [(30, 'Ada')],
            'SELECT p."name" label, MAX(p.`age`) max_age /* comment */ FROM "people" AS p',
            'SELECT MAX([age]) AS "maximum", [name] FROM people')
        self.assertEqual(r['reward'], 1)

    def test_parenthesized_operands_and_nested_case_keep_expression_meanings(self):
        r = self.score([(30, 'Ada')], [('Ada', 30)],
            'SELECT MAX((age)), name FROM people', 'SELECT name, MAX(age) FROM people')
        self.assertEqual(r['reward'], 1)
        expression = "CASE WHEN age > 0 THEN CASE WHEN id > 0 THEN age ELSE 0 END ELSE 0 END"
        r = self.score([(30, 'Ada')], [('Ada', 30)], f'SELECT {expression}, name FROM people',
                       f'SELECT name, {expression} AS a FROM people')
        self.assertEqual(r['reward'], 1)

    def test_wrong_aggregate_cannot_be_relabelled_even_with_same_values(self):
        r = self.score([(0, 0)], [(0, 0)],
            'SELECT MIN(Population) AS total, AVG(LifeExpectancy) FROM country',
            'SELECT SUM(Population), AVG(LifeExpectancy) FROM country')
        self.assertEqual(r['reward'], 0)
        self.assertEqual(r['column_alignment']['reason'], 'different_column_meanings')

    def test_distinct_count_is_not_row_count(self):
        r = self.score([(1, 'Ada')], [('Ada', 1)],
            'SELECT COUNT(DISTINCT id), name FROM people', 'SELECT name, COUNT(*) FROM people')
        self.assertEqual(r['reward'], 0)

    def test_count_of_nonnull_column_matches_rows_only_when_proven(self):
        args = ([(2, 'Ada')], [('Ada', 2)], 'SELECT COUNT(id), name FROM people',
                'SELECT name, COUNT(*) FROM people')
        self.assertEqual(self.score(*args)['reward'], 0)
        self.assertEqual(self.score(*args, non_null_columns={('people', 'id')})['reward'], 1)
        r = self.score([(2, 'Ada')], [('Ada', 2)],
            'SELECT COUNT(o.id), p.name FROM people p LEFT JOIN other o ON p.id=o.id',
            'SELECT p.name, COUNT(*) FROM people p LEFT JOIN other o ON p.id=o.id',
            non_null_columns={('other', 'id')})
        self.assertEqual(r['reward'], 0)

    def test_nullable_count_uncertainty_preserves_positional_comparison(self):
        r = self.score([('Ada', 2)], [('Ada', 2)],
                       'SELECT name, COUNT(id) FROM people', 'SELECT name, COUNT(*) FROM people')
        self.assertEqual(r['reward'], 1)
        self.assertFalse(r['column_alignment']['applied'])
        self.assertEqual(r['column_alignment']['reason'], 'unproven_count_equivalence')
        r = self.score([(0, 0)], [(0, 0)], 'SELECT COUNT(id), name FROM people',
                       'SELECT name, COUNT(*) FROM people', question='Return name then count.')
        self.assertEqual(r['reward'], 0)

    def test_different_source_tables_are_not_confused(self):
        r = self.score([('Bob', 'Ada')], [('Ada', 'Bob')],
            'SELECT o.name, p.name FROM people p JOIN other o ON p.id=o.id',
            'SELECT o.name, p.name FROM people p JOIN other o ON p.id=o.id')
        self.assertEqual(r['reward'], 0)
        self.assertFalse(r['column_alignment']['applied'])

    def test_no_per_row_permutation_or_dropping_extra_columns(self):
        a = 'SELECT name, age FROM people'
        g = 'SELECT age, name FROM people'
        self.assertLess(self.score([('Ada', 30), (40, 'Bob')], [(30, 'Ada'), (40, 'Bob')], a, g)['reward'], 1)
        self.assertEqual(self.score([], [], 'SELECT id, name, age FROM people', g)['reward'], 0)

    def test_row_order_and_duplicate_multiplicity_still_matter(self):
        a = 'SELECT name, age FROM people ORDER BY age DESC'
        g = 'SELECT age, name FROM people ORDER BY age ASC'
        r = self.score([('Bob', 40), ('Ada', 30)], [(30, 'Ada'), (40, 'Bob')], a, g)
        self.assertEqual(r['iou'], 1)
        self.assertEqual(r['reward'], 0)
        r = self.score([('Ada', 30), ('Ada', 30)], [(30, 'Ada')], a, g)
        self.assertEqual(r['reward'], 0.5)

    def test_explicit_order_is_strict_even_when_values_coincide(self):
        a = 'SELECT AVG(LifeExpectancy), SUM(Population) FROM country'
        g = 'SELECT SUM(Population), AVG(LifeExpectancy) FROM country'
        r = self.score([(0, 0)], [(0, 0)], a, g,
                       question='Return total population and average life expectancy, in this order.')
        self.assertEqual(r['reward'], 0)
        self.assertEqual(r['column_alignment']['reason'], 'explicit_column_order_violation')
        self.assertEqual(self.score([(0, 0)], [(0, 0)], g, g,
                                   question='First column is population; second column is life expectancy.')['reward'], 1)

    def test_order_language_detection_distinguishes_columns_from_rows(self):
        strict = ['Return name and age, in this order.', 'Return name then age.',
                  'The first column is name and the second column is age.',
                  'Output column order: name, age.',
                  'Sort rows by age. Return name and age in this order.',
                  'Sort rows by age, output name and age in this order.', '依次输出姓名和年龄。',
                  '第一列是姓名，第二列是年龄。', '按姓名、年龄的顺序输出。',
                  '先输出姓名，再输出年龄。']
        flexible = ['Return name and age.', 'Show first and last names.',
                    'List name and age ordered by age.',
                    'List name and age sorted first by age then by name.',
                    'Return name and age and sort the results by age then name.',
                    '按年龄排序，输出姓名和年龄。']
        for query in strict:
            with self.subTest(query=query): self.assertTrue(explicit_column_order(query))
        for query in flexible:
            with self.subTest(query=query): self.assertFalse(explicit_column_order(query))

    def test_structured_order_flag_can_tighten_but_not_override_explicit_question(self):
        args = ([('Ada', 30)], [(30, 'Ada')], 'SELECT name, age FROM people', 'SELECT age, name FROM people')
        self.assertEqual(self.score(*args, strict_column_order=True)['reward'], 0)
        self.assertEqual(self.score(*args, question='Return age then name.', strict_column_order=False)['reward'], 0)

    def test_cte_subquery_and_explicit_cte_column_names_preserve_lineage(self):
        gold = 'SELECT SUM(Population), AVG(LifeExpectancy), Continent FROM country GROUP BY Continent'
        agents = [
            'WITH c AS (SELECT Continent c, SUM(Population) p, AVG(LifeExpectancy) a FROM country GROUP BY Continent) SELECT c.c, c.a, c.p FROM c',
            'WITH c(x,y,z) AS (SELECT Continent, SUM(Population), AVG(LifeExpectancy) FROM country GROUP BY Continent) SELECT x,z,y FROM c',
            'SELECT q.c, q.a, q.p FROM (SELECT Continent c, SUM(Population) p, AVG(LifeExpectancy) a FROM country GROUP BY Continent) q',
        ]
        for agent in agents:
            with self.subTest(agent=agent):
                self.assertEqual(self.score([('Africa', 50, 100)], [(100, 50, 'Africa')], agent, gold)['reward'], 1)

    def test_unsupported_self_join_does_not_guess_roles_or_search_values(self):
        a = 'SELECT child.name, parent.name FROM people child JOIN people parent ON child.id=parent.id'
        g = 'SELECT parent.name, child.name FROM people child JOIN people parent ON child.id=parent.id'
        r = self.score([('Ada', 'Bob')], [('Bob', 'Ada')], a, g)
        self.assertEqual(r['reward'], 0)
        self.assertEqual(r['column_alignment']['reason'], 'unresolved_lineage')

    def test_star_expansion_and_same_meaning_duplicate_outputs(self):
        self.assertEqual(self.score([(1, 'Ada', 30)], [('Ada', 30, 1)], 'SELECT * FROM people',
                                   'SELECT name, age, id FROM people')['reward'], 1)
        r = self.score([('Ada', 30, 'Ada')], [(30, 'Ada', 'Ada')],
                       'SELECT name, age, name FROM people', 'SELECT age, name, name FROM people')
        self.assertEqual(r['reward'], 1)


class EvaluatorIntegrationTests(unittest.TestCase):

    def test_real_environment_strict_order_reset_and_failed_action_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cn = sqlite3.connect(root / 'dev.sqlite')
            cn.execute('CREATE TABLE people(name TEXT, age INTEGER)')
            cn.execute("INSERT INTO people VALUES ('Ada', 30)")
            cn.commit()
            cn.close()
            data = root / 'tasks.json'
            data.write_text(json.dumps([
                {'db': 'dev', 'query': 'List age and name.', 'gold': 'SELECT age,name FROM people'},
                {'db': 'dev', 'query': 'Return age then name.', 'gold': 'SELECT age,name FROM people'},
                {'db': 'dev', 'query': 'List age and name.', 'gold': 'SELECT age,name FROM people', 'strict_column_order': True}
            ]), encoding='utf-8')
            env = SQLiteSqlEnv(data_path=data, sqlite_root=root, work_root=root / 'work')
            try:
                for task, expected in [(0, 1), (1, 0), (2, 0)]:
                    env.reset(task)
                    env.step('SELECT name,age FROM people')
                    self.assertEqual(env.step('submit')[1], expected)
                env.reset(0)
                env.step('SELECT name,age FROM people')
                env.step('SELECT missing FROM absent')
                _, reward, _, info = env.step('submit')
                self.assertEqual(reward, 0)
                self.assertIsNone(info['agent_sql_executed'])
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
