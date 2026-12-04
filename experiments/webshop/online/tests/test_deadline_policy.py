"""Purchase deadline, repeated-verification blocking, and recovery caps."""
import tempfile
import unittest
from pathlib import Path

from offline_demo import ScriptedClient, demo_components
from react_webshop_eval_runner import run_episode
from semantic_progress import Constraint, SemanticTracker, TaskSpec


class DeadlineFixture(unittest.TestCase):
    def run_with(self, *, actions=None, max_steps=16, **extra):
        components = demo_components()
        if actions is not None:
            components['client'] = ScriptedClient(actions=actions)
        with tempfile.TemporaryDirectory() as directory:
            return run_episode('fixed_0', Path(directory), max_steps=max_steps,
                               quiet=True, **components, **extra)


class PurchaseDeadlineTests(DeadlineFixture):
    def test_token_deadline_buys_best_candidate_without_model_calls(self):
        result = self.run_with(deadline_token_fraction=0.001)
        self.assertTrue(result['full_success'], result['termination'])
        self.assertTrue(result['metrics']['deadline_triggered'])
        self.assertEqual(result['metrics']['deadline_reason'], 'token_reserve')
        # Only the task-spec call remains; every post-deadline action is deterministic.
        self.assertEqual(result['budget']['calls'], 1)
        actions = [s['action'] for s in result['steps']]
        self.assertIn('click[red]', actions)
        self.assertIn('click[small]', actions)
        self.assertIn('click[Buy Now]', actions)

    def test_stall_deadline_corrects_an_already_selected_option(self):
        actions = ['search[cotton shirt]', 'click[DEMO01]',
                   'click[blue]', 'click[blue]', 'click[blue]', 'click[blue]']
        result = self.run_with(actions=actions, deadline_stall_steps=2, deadline_token_fraction=0)
        self.assertTrue(result['full_success'], result['termination'])
        self.assertEqual(result['metrics']['deadline_reason'], 'stall_limit')
        # The deadline replaced the wrong selected color before buying.
        actions = [s['action'] for s in result['steps']]
        self.assertIn('click[red]', actions)
        self.assertIn('click[Buy Now]', actions)

    def test_disabled_deadline_leaves_normal_flow(self):
        result = self.run_with(deadline_token_fraction=0, deadline_stall_steps=0)
        self.assertTrue(result['full_success'], result['termination'])
        self.assertFalse(result['metrics']['deadline_triggered'])


class RepeatedVerificationTests(DeadlineFixture):
    def test_same_tab_is_read_only_once(self):
        actions = ['search[cotton shirt]', 'click[DEMO01]', 'click[Description]', 'click[< Prev]',
                   'click[Description]', 'click[red]', 'click[small]', 'click[Buy Now]']
        result = self.run_with(actions=actions)
        self.assertTrue(result['full_success'], result['termination'])
        self.assertEqual(result['budget']['calls'], 3)  # search, open, first tab only
        self.assertEqual(sum(s['action'] == 'click[Description]' for s in result['steps']), 1)
        self.assertEqual(result['metrics']['invalid_actions'], 0)
        self.assertEqual(result['metrics']['verification_actions_without_model'], 4)

    def test_tab_is_not_reread_after_a_variant_change(self):
        tracker = SemanticTracker(TaskSpec('shirt', [Constraint('p', 'product', 'shirt', 'shirt')]))
        state = {'asin': 'A', 'page_type': 'item_sub', 'subpage': 'Description',
                 'options': {'color': 'red'}, 'content_text': 'shirt'}
        tracker.observe(state, 0)
        state['options'] = {'color': 'blue'}
        self.assertEqual(tracker.observed_tabs(state), {'Description'})
        state['asin'] = 'B'
        self.assertEqual(tracker.observed_tabs(state), set())


class RecoveryCapTests(DeadlineFixture):
    def test_generated_repairs_stay_under_the_cap(self):
        actions = (['search[cotton shirt]', 'click[DEMO01]'] + ['click[blue]'] * 8
                   + ['click[red]', 'click[small]', 'click[Buy Now]'])
        result = self.run_with(actions=actions, max_steps=24, recovery_cap=1)
        self.assertLessEqual(result['metrics']['generated'], 1)
        self.assertTrue(result['full_success'], result['termination'])


class UnverifiableAttributeTests(unittest.TestCase):
    def test_attribute_absent_from_all_tabs_becomes_unverifiable(self):
        task = TaskSpec('i want a cotton shirt', [
            Constraint('p', 'product', 'shirt', 'shirt'),
            Constraint('a', 'attribute', 'cotton', 'cotton'),
            Constraint('u', 'attribute', 'hypoallergenic', 'hypoallergenic')])
        tracker = SemanticTracker(task)
        base = {'session': 'fixed_0', 'asin': 'DEMO01', 'options': {}, 'option_types': {},
                'clickables': ['Description', 'Features', 'Reviews', 'Attributes', 'Buy Now'],
                'products': {}, 'page_num': 1, 'subpage': ''}
        item = {**base, 'page_type': 'item', 'content_text': 'Cotton shirt\nPrice: $20.00'}
        progress = tracker.observe(item, 1)
        self.assertEqual(progress.current['u'], 'unknown')
        for step, tab in enumerate(['Description', 'Features', 'Reviews', 'Attributes'], start=2):
            sub = {**base, 'page_type': 'item_sub', 'subpage': tab, 'content_text': 'Soft cotton fabric.'}
            progress = tracker.observe(sub, step)
        self.assertEqual(progress.current['u'], 'unverifiable')
        self.assertNotIn('u', progress.unresolved)
        self.assertEqual(progress.subgoal, 'purchase')

    def test_unverifiable_persists_across_variant_changes(self):
        task = TaskSpec('i want a cotton shirt', [
            Constraint('p', 'product', 'shirt', 'shirt'),
            Constraint('u', 'attribute', 'hypoallergenic', 'hypoallergenic')])
        tracker = SemanticTracker(task)
        base = {'session': 'fixed_0', 'asin': 'DEMO01', 'option_types': {},
                'clickables': ['Description', 'Features', 'Reviews', 'Attributes', 'Buy Now'],
                'products': {}, 'page_num': 1}
        tracker.observe({**base, 'page_type': 'item', 'options': {}, 'subpage': '',
                         'content_text': 'Cotton shirt'}, 1)
        for step, tab in enumerate(['Description', 'Features', 'Reviews', 'Attributes'], start=2):
            tracker.observe({**base, 'page_type': 'item_sub', 'options': {}, 'subpage': tab,
                             'content_text': 'detail text'}, step)
        # A new selected variant resets knowledge but not the unverifiable verdict.
        progress = tracker.observe({**base, 'page_type': 'item', 'options': {'color': 'blue'},
                                    'subpage': '', 'content_text': 'Cotton shirt'}, 8)
        self.assertEqual(progress.current['u'], 'unverifiable')


if __name__ == '__main__':
    unittest.main()
