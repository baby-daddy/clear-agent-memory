import copy
import json
import tempfile
from pathlib import Path

from experience_recovery import make_repair, validate_repair
from offline_demo import ScriptedClient, demo_components, demo_memory, demo_repair
from react_webshop_eval_runner import run_episode
from test_recovery_system import Fixture


class SuccessStepTests(Fixture):
    def memories(self):
        memories = copy.deepcopy(demo_memory().records)
        for step, source_step in zip(memories[0]['segment'], [8, 9]):
            step['source_step'] = source_step
        return memories

    def validate(self, data, memories):
        return validate_repair(data, self.task, self.progress, self.state, memories, 0,
                               self.env.allowed_actions('fixed_0'))

    def source_repair(self):
        data = demo_repair()
        for row, value in zip(data['alignment'], [8, 9]):
            row['success_step'] = value
        return data

    def test_unique_source_steps_become_local_indices_without_mutation(self):
        data, memories = self.source_repair(), self.memories()
        original = copy.deepcopy((data, memories))
        result = self.validate(data, memories)
        self.assertEqual([r['success_step'] for r in result.alignment], [0, 1])
        self.assertEqual([r['original_success_step'] for r in result.alignment], [8, 9])
        self.assertEqual((data, memories), original)

    def test_valid_local_index_takes_precedence_over_source_number(self):
        memories = self.memories()
        memories[0]['segment'][1]['source_step'] = 0
        result = self.validate(demo_repair(), memories)
        self.assertEqual([r['success_step'] for r in result.alignment], [0, 1])
        self.assertTrue(all('original_success_step' not in r for r in result.alignment))

    def test_invalid_types_and_negative_numbers_are_rejected(self):
        for value in [True, False, 8.0, '8', -1, None]:
            with self.subTest(value=value):
                data = demo_repair()
                data['alignment'][0]['success_step'] = value
                with self.assertRaisesRegex(ValueError, 'nonnegative integer'):
                    self.validate(data, self.memories())

    def test_unknown_source_step_is_not_guessed(self):
        data = self.source_repair()
        data['alignment'][0]['success_step'] = 99
        with self.assertRaisesRegex(ValueError, 'outside retrieved segment'):
            self.validate(data, self.memories())

    def test_duplicate_source_step_is_not_guessed(self):
        memories = self.memories()
        memories[0]['segment'][1]['source_step'] = 8
        with self.assertRaisesRegex(ValueError, 'ambiguously'):
            self.validate(self.source_repair(), memories)

    def test_source_step_is_resolved_only_in_cited_memory(self):
        memories = self.memories()
        extra = copy.deepcopy(memories[0])
        extra['id'] = 'other_memory'
        memories[0]['segment'][0]['source_step'] = 17
        with self.assertRaisesRegex(ValueError, 'outside retrieved segment'):
            self.validate(self.source_repair(), memories + [extra])

    def test_mapped_reference_still_requires_source_evidence(self):
        memories = self.memories()
        memories[0]['segment'][0]['facts'] = {}
        with self.assertRaisesRegex(ValueError, 'provides no evidence'):
            self.validate(self.source_repair(), memories)

    def test_mapped_reference_still_requires_matching_constraint_roles(self):
        memories = self.memories()
        next(c for c in memories[0]['constraints'] if c['id'] == 'color')['group'] = 'size'
        with self.assertRaisesRegex(ValueError, 'roles do not align'):
            self.validate(self.source_repair(), memories)

    def test_attribute_and_option_can_share_the_same_observed_role(self):
        memories = self.memories()
        next(c for c in memories[0]['constraints'] if c['id'] == 'color')['kind'] = 'attribute'
        self.assertTrue(self.validate(self.source_repair(), memories).alignment)

    def test_mapped_reference_still_requires_resolved_condition(self):
        memories = self.memories()
        memories[0]['resolved_constraints'] = ['size']
        with self.assertRaisesRegex(ValueError, 'condition resolved'):
            self.validate(self.source_repair(), memories)

    def test_mapped_reference_does_not_bypass_executable_action_guard(self):
        data = self.source_repair()
        data['actions'][0]['action'] = 'click[invented]'
        with self.assertRaisesRegex(ValueError, 'not currently executable'):
            self.validate(data, self.memories())

    def test_prompt_uses_local_indices_and_preserves_stored_provenance(self):
        client, memories = ScriptedClient(), self.memories()
        before = copy.deepcopy(memories)
        result = make_repair(client, self.task, self.progress, self.state,
                             {'subgoal': self.progress.subgoal}, memories, 0,
                             self.env.allowed_actions('fixed_0'))
        payload = json.loads(client.prompts[-1][1].splitlines()[-1])
        segment = payload['successful_segments'][0]['segment']
        self.assertEqual([s['segment_index'] for s in segment], [0, 1])
        self.assertTrue(all('source_step' not in s for s in segment))
        self.assertEqual(memories, before)
        self.assertEqual([r['success_step'] for r in result.alignment], [0, 1])

    def test_source_reference_reaches_execution_and_feedback_verification(self):
        parts = demo_components()
        for step, source_step in zip(parts['memory'].records[0]['segment'], [8, 9]):
            step['source_step'] = source_step
        parts['client'] = ScriptedClient(
            ['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
             'click[red]', 'click[small]', 'click[Buy Now]'], self.source_repair())
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', Path(directory), max_steps=12, quiet=True, **parts)
            self.assertTrue(result['full_success'])
            self.assertEqual([result['metrics'][k] for k in ['generated', 'executed', 'effective']], [1, 1, 1])
            self.assertGreater(result['metrics']['success_reference_steps'], 0)
