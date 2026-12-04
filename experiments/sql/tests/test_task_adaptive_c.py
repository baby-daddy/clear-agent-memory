import unittest

from sql_memory import SQLProjectionMonitor, build_system_prompt
from sql_task_validation import outer_projection


def monitor(query, *, evidence=False):
    m = SQLProjectionMonitor(query, require_execution_evidence=evidence)
    m.observe_schema('DESC people', [('name', 'TEXT'), ('age', 'INTEGER'), ('salary', 'REAL')])
    return m


class TaskConstraintTests(unittest.TestCase):
    def test_requested_multiple_fields_are_required_and_extra_fields_rejected(self):
        m = monitor('List name and age from people.')
        self.assertEqual(m.validate_submit('SELECT name, age FROM people', True), [])
        self.assertTrue(m.validate_submit('SELECT name FROM people', True))
        self.assertTrue(m.validate_submit('SELECT name, age, salary FROM people', True))
        self.assertTrue(m.validate_submit('SELECT name, salary AS age FROM people', True))
        explicit = monitor('List name and age. (Use table people)')
        self.assertEqual(explicit.validate_submit('SELECT name, age FROM people', True), [])
        self.assertIn('no fixed one-column limit', build_system_prompt(explicit.contract.query))

    def test_multiple_aggregations_and_equivalent_extrema(self):
        m = monitor('What are the minimum and maximum age of people?')
        self.assertEqual(m.validate_submit('SELECT MIN(age), MAX(age) FROM people', True), [])
        self.assertTrue(m.validate_submit('SELECT MIN(age), SUM(age) FROM people', True))
        self.assertEqual(monitor('What is the maximum age of people?').validate_submit(
            'SELECT age FROM people ORDER BY age DESC LIMIT 1', True), [])
        self.assertTrue(monitor('What is the maximum age of people?').validate_submit(
            'SELECT age FROM people ORDER BY salary DESC LIMIT 1', True))
        self.assertTrue(monitor('What is the maximum age of people?').validate_submit(
            'SELECT age FROM people ORDER BY age DESC LIMIT 1 OFFSET 2', True))

    def test_group_labels_and_aggregation_are_both_preserved(self):
        m = SQLProjectionMonitor('For each citizenship, what is the maximum net worth?')
        m.observe_schema('DESC singer', [('Citizenship', 'TEXT'), ('Net_Worth_Millions', 'REAL')])
        good = 'SELECT Citizenship, MAX(Net_Worth_Millions) FROM singer GROUP BY Citizenship'
        self.assertEqual(m.validate_submit(good, True), [])
        self.assertTrue(m.validate_submit('SELECT MAX(Net_Worth_Millions) FROM singer', True))
        self.assertTrue(m.validate_submit('SELECT Citizenship, MAX(Net_Worth_Millions) FROM singer', True))

    def test_schemas_are_accumulated_across_joined_tables(self):
        m = SQLProjectionMonitor('Show titles of songs and names of singers.')
        m.observe_schema('DESC song', [('Title', 'TEXT'), ('Singer_ID', 'INTEGER')])
        m.observe_schema('DESC singer', [('Name', 'TEXT'), ('Singer_ID', 'INTEGER')])
        self.assertEqual(set(m.schemas), {'song', 'singer'})
        self.assertIn('Title', m.known_columns)
        self.assertEqual(m.validate_submit('SELECT song.Title, singer.Name FROM song JOIN singer USING (Singer_ID)', True), [])
        self.assertTrue(m.validate_submit('SELECT song.Title FROM song JOIN singer USING (Singer_ID)', True))
        self.assertFalse(m.observe_schema('DESC song', [('Title', 'TEXT'), ('Singer_ID', 'INTEGER')]))

    def test_outer_cte_subquery_comments_and_constant_projections(self):
        sql = 'WITH x AS (SELECT salary FROM people) SELECT name, age FROM people'
        self.assertEqual(outer_projection(sql), ['name', 'age'])
        m = monitor('List name and age from people.')
        self.assertEqual(m.validate_submit(sql, True), [])
        self.assertEqual(m.validate_submit('SELECT name, age FROM people WHERE salary > (SELECT AVG(salary) FROM people)', True), [])
        self.assertEqual(outer_projection("SELECT 'FROM, SELECT' AS label, 1 /* FROM fake */"), ["'FROM, SELECT' AS label", '1'])
        self.assertEqual(outer_projection('SELECT , name FROM people'), [])

    def test_explicit_all_fields_and_ambiguous_roles_are_not_single_column_gates(self):
        self.assertEqual(monitor('Show all columns from people.').validate_submit('SELECT * FROM people', True), [])
        m = monitor('Which entries best match the requested characteristics?')
        self.assertEqual(m.validate_submit('SELECT name, age FROM people', True), [])
        self.assertIn('no fixed one-column limit', build_system_prompt(m.contract.query))
        # Explicitly requested single field still has a real constraint.
        self.assertTrue(monitor('List name from people.').validate_submit('SELECT name, age FROM people', True))

    def test_compound_questions_and_entity_names_do_not_create_false_hard_roles(self):
        m = monitor('What is the name of the person who earns the most, and how old is this person?')
        self.assertEqual(m.validate_submit('SELECT name, age FROM people ORDER BY salary DESC LIMIT 1', True), [])
        m = SQLProjectionMonitor('For each language, list the number of channels that use it.')
        m.observe_schema('DESC channels', [('id', 'INTEGER'), ('language', 'TEXT')])
        m.observe_schema('DESC shows', [('id', 'INTEGER'), ('channel', 'INTEGER')])
        self.assertEqual(m.validate_submit('SELECT language, COUNT(*) FROM channels GROUP BY language', True), [])
        m = monitor('What is the maximum number of appearances?')
        self.assertEqual(m.validate_submit('SELECT COUNT(*) FROM people GROUP BY name ORDER BY COUNT(*) DESC LIMIT 1', True), [])

    def test_condition_values_and_fuzzy_matching_have_distinct_roles(self):
        exact = monitor('List name from people where name is "Ada".')
        self.assertEqual(exact.validate_submit("SELECT name FROM people WHERE name='Ada'", True), [])
        self.assertTrue(exact.validate_submit("SELECT name FROM people WHERE name LIKE '%Ada%'", True))
        self.assertTrue(exact.validate_submit("SELECT name FROM people WHERE name='Grace'", True))
        fuzzy = monitor('List name from people where name contains "Ada".')
        self.assertEqual(fuzzy.validate_submit("SELECT name FROM people WHERE name LIKE '%Ada%'", True), [])
        mixed = monitor('List name from people where name is "Ada" and address contains "Road".')
        self.assertTrue(mixed.validate_submit("SELECT name FROM people WHERE name LIKE '%Ada%' AND address LIKE '%Road%'", True))
        # A quoted label is not automatically a condition value.
        label = monitor('List name from people using the output label "person".')
        self.assertEqual(label.validate_submit('SELECT name AS person FROM people', True), [])


class ClosedLoopTests(unittest.TestCase):
    def test_correction_is_verified_from_execution_and_constraints(self):
        m = monitor('List name and age from people.', evidence=True)
        bad = 'SELECT name FROM people'
        good = 'SELECT name, age FROM people'
        first = m.observe_execution(bad, [('Ada',)], True, turn=1)
        self.assertEqual(first['state'], 'needs_correction')
        self.assertTrue(m.feedback_prompt())
        unchanged = m.observe_execution(bad, [('Grace',)], True, turn=2)
        self.assertTrue(unchanged['result_changed'])
        self.assertEqual(unchanged['state'], 'ineffective')
        m.observe_execution('DESC people', [('name',), ('age',)], True, turn=3)
        self.assertIsNotNone(m.pending_correction)
        self.assertEqual(len(m.verifications), 2)
        verified = m.observe_execution(good, [('Ada', 20)], True, turn=4)
        self.assertEqual(verified['state'], 'verified')
        self.assertTrue(verified['resolved'])
        self.assertEqual(m.feedback_prompt(), '')
        self.assertEqual(m.validate_submit(good, True), [])
        self.assertEqual(m.verification_report()['verified_corrections'], 1)
        self.assertFalse(m.verification_report()['uses_gold'])

    def test_stale_or_unexecuted_query_cannot_be_submitted(self):
        m = monitor('List name and age from people.', evidence=True)
        good = 'SELECT name, age FROM people'
        self.assertTrue(m.validate_submit(good, True))
        m.observe_execution(good, [('Ada', 20)], True)
        self.assertTrue(m.validate_submit(good + ' WHERE age=20', True))
        m.observe_execution('SHOW TABLES', [('people',)], True)
        self.assertTrue(m.validate_submit(good, True))
        m.observe_execution(good, [], True, result_columns=['name', 'age'])
        self.assertEqual(m.validate_submit(good, True), [])
        with self.assertRaises(ValueError):
            m.observe_execution('submit', [], True)

    def test_actual_output_shape_is_verified_and_wildcard_cannot_hide_missing_fields(self):
        m = monitor('List name and age from people.', evidence=True)
        wrong_shape = m.observe_execution('SELECT name, age FROM people', [('Ada',)], True)
        self.assertEqual(wrong_shape['state'], 'needs_correction')
        self.assertTrue(m.validate_submit('SELECT name, age FROM people', True))
        m.observe_execution('SELECT * FROM people', [('Ada', 20)], True)
        self.assertTrue(m.validate_submit('SELECT * FROM people', True))

    def test_failed_correction_and_new_constraint_regression(self):
        m = monitor('List name and age from people where name is "Ada".', evidence=True)
        m.observe_execution("SELECT name, age FROM people WHERE name='Grace'", [('Grace', 21)], True)
        regression = m.observe_execution("SELECT name FROM people WHERE name='Ada'", [('Ada',)], True)
        self.assertEqual(regression['state'], 'regressed')
        self.assertTrue(regression['resolved'])
        self.assertTrue(regression['introduced'])
        failed = m.observe_execution('SELECT bad FROM missing', 'no such table', False)
        self.assertEqual(failed['state'], 'execution_failed')
        self.assertTrue(m.validate_submit('SELECT name, age FROM people', False))


if __name__ == '__main__':
    unittest.main()
