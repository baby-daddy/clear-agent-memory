from pathlib import Path
import unittest

from sql_memory import SQLProjectionMonitor
from sql_task_validation import task_output_spec


QUESTION = 'Find the average weight for each pet type.'
SCHEMA = {'pets': ['PetID', 'PetType', 'pet_age', 'weight']}
GOOD = 'SELECT PetType, AVG(weight) AS average_weight FROM pets GROUP BY PetType'
MISSING = 'SELECT AVG(weight) FROM pets GROUP BY PetType'


def pet_monitor(question=QUESTION):
    monitor = SQLProjectionMonitor(question)
    monitor.observe_schema('DESC pets', [(name, 'TEXT') for name in SCHEMA['pets']])
    return monitor


class GroupLabelConstraintTests(unittest.TestCase):
    def test_leading_trailing_and_per_group_phrases_keep_both_outputs(self):
        for question in [QUESTION, 'For each pet type, find the average weight.',
                         'Find the average weight for every pet type.',
                         'Find the average weight per pet type.',
                         'Find the average weight grouped by pet type.',
                         'Find the average weight of pets each pet type.']:
            with self.subTest(question=question):
                spec = task_output_spec(question, SCHEMA)
                self.assertEqual(spec.exact_width, 2)
                self.assertEqual(spec.group_key, 'PetType')
                monitor = pet_monitor(question)
                self.assertEqual(monitor.validate_submit(GOOD, True), [])
                self.assertTrue(any('PetType' in issue for issue in monitor.validate_submit(MISSING, True)))

    def test_camel_case_binding_does_not_break_case_insensitive_sql_identifiers(self):
        for name in ('PetType', 'petType', 'pet_type'):
            with self.subTest(name=name):
                monitor = SQLProjectionMonitor(QUESTION)
                monitor.observe_schema('DESC pets', [(name, 'TEXT'), ('weight', 'REAL')])
                self.assertEqual(task_output_spec(QUESTION, monitor.schemas).exact_width, 2)
                self.assertEqual(monitor.validate_submit(
                    f'SELECT "{name.lower()}", AVG(weight) FROM pets GROUP BY "{name.lower()}"', True), [])

    def test_schema_is_required_before_enforcing_group_width(self):
        monitor = SQLProjectionMonitor(QUESTION)
        self.assertIsNone(task_output_spec(QUESTION).exact_width)
        self.assertEqual(monitor.validate_submit(GOOD, True), [])
        monitor.observe_schema('DESC pets', [(c, 'TEXT') for c in SCHEMA['pets']])
        self.assertEqual(task_output_spec(QUESTION, monitor.schemas).exact_width, 2)
        self.assertIn('PetType', monitor.prompt_update())
        self.assertIn('AVG(weight)', monitor.prompt_update())

    def test_group_labels_are_not_duplicate_targets_and_multiple_keys_are_preserved(self):
        monitor = pet_monitor('Find pet type and average weight for each pet type.')
        self.assertEqual(task_output_spec(monitor.contract.query, monitor.schemas).exact_width, 2)
        self.assertEqual(monitor.validate_submit(GOOD, True), [])
        monitor = pet_monitor('Find average weight for each pet type and pet age.')
        self.assertEqual(task_output_spec(monitor.contract.query, monitor.schemas).exact_width, 3)
        self.assertEqual(monitor.validate_submit(
            'SELECT PetType, pet_age, AVG(weight) FROM pets GROUP BY PetType, pet_age', True), [])
        self.assertTrue(monitor.validate_submit(GOOD, True))

    def test_missing_label_wrong_aggregate_extra_column_and_no_group_are_rejected(self):
        monitor = pet_monitor()
        for sql in [MISSING,
                    'SELECT PetType, SUM(weight) FROM pets GROUP BY PetType',
                    'SELECT PetType, pet_age, AVG(weight) FROM pets GROUP BY PetType',
                    'SELECT PetType, AVG(weight) FROM pets']:
            with self.subTest(sql=sql):
                self.assertTrue(monitor.validate_submit(sql, True))
        self.assertEqual(monitor.validate_submit(
            'SELECT AVG(weight), PetType FROM pets GROUP BY PetType', True), [])

    def test_unresolved_groups_or_measures_do_not_manufacture_a_width_limit(self):
        cases = [('Find average weight for each animal category.', SCHEMA),
                 (QUESTION, {**SCHEMA, 'other': ['PetType']}),
                 ('Find average body mass for each pet type.', SCHEMA),
                 ('Find average weight by pet type.', SCHEMA),
                 ('Find average body mass.', SCHEMA)]
        for question, schema in cases:
            with self.subTest(question=question, schema=schema):
                self.assertIsNone(task_output_spec(question, schema).exact_width)
                monitor = SQLProjectionMonitor(question)
                for table, columns in schema.items():
                    monitor.observe_schema(f'DESC {table}', [(c, 'TEXT') for c in columns])
                self.assertFalse(any('projection.width' in issue for issue in monitor.validate_submit(GOOD, True)))

    def test_group_cue_in_quoted_condition_is_not_a_group_request(self):
        question = 'Find average weight where PetType is "each year".'
        self.assertIsNone(task_output_spec(question, SCHEMA).group_key)
        self.assertEqual(task_output_spec(question, SCHEMA).exact_width, 1)
        self.assertEqual(task_output_spec('Find average weight ordered by weight.', SCHEMA).exact_width, 1)

    def test_table_hint_does_not_reintroduce_one_column_limit_for_groups(self):
        monitor = pet_monitor(QUESTION + ' (Use table pets)')
        self.assertIsNone(monitor.contract.max_projection_items)
        self.assertEqual(monitor.validate_submit(GOOD, True), [])
        self.assertTrue(monitor.validate_submit(MISSING, True))
        single = pet_monitor('What is the average weight? (Use table pets)')
        self.assertEqual(single.contract.max_projection_items, 1)
        self.assertTrue(single.validate_submit(GOOD, True))

    def test_grouped_counts_include_the_requested_label(self):
        monitor = pet_monitor('How many pets are there for each pet type?')
        self.assertEqual(monitor.validate_submit('SELECT PetType,COUNT(*) FROM pets GROUP BY PetType', True), [])
        self.assertTrue(monitor.validate_submit('SELECT COUNT(*) FROM pets GROUP BY PetType', True))


if __name__ == '__main__':
    unittest.main()
