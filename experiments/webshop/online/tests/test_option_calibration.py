"""Semantic normalization of option matching and the purchase-time option check.

Every case below is a real logged instance: the FP set comes from successful
purchases the monitor wrongly flagged, the TP set from genuine mismatches that
must stay violated.
"""
import tempfile
import unittest
from pathlib import Path

from offline_demo import demo_components
from react_webshop_eval_runner import run_episode
from semantic_progress import _option_match, joint_option_plan, Constraint, TaskSpec


class NormalizationTests(unittest.TestCase):
    def match(self, selected, value, family=''):
        return _option_match(selected, value, family)

    # --- logged false positives: must now match (or abstain) ---
    def test_number_word_matches_digit(self):
        self.assertIs(self.match('9', 'nine', 'size'), True)          # fixed_461
        self.assertIs(self.match('pack of 9', 'nine', 'quantity'), True)  # fixed_216

    def test_single_length_inside_dimension_pair(self):
        self.assertIs(self.match('50"x63"', '50 inches', 'size'), True)   # fixed_189
        self.assertIs(self.match('50"x63"', '63 inches', 'size'), True)
        self.assertIs(self.match('45"w x 56"h', 'w45*h56', 'size'), True)  # fixed_114 size

    def test_color_word_contained_in_variant(self):
        self.assertIs(self.match('nomad brown(051)', 'brown', 'color'), True)   # fixed_214
        self.assertIs(self.match('red camellia', 'red', 'color'), True)         # fixed_135
        self.assertIs(self.match('rose golde', 'rose gold', 'color'), True)     # fixed_490
        self.assertIs(self.match('mystic sand', 'mystic sand colored', 'color'), True)  # fixed_379

    def test_apparel_qualifiers_normalize(self):
        self.assertIs(self.match('x-large plus', 'xlarge plus', 'size'), True)  # fixed_135

    def test_singular_plural_piece(self):
        self.assertIs(self.match('3pcs', '3pc', 'color'), True)  # fixed_464

    def test_audience_words_abstain(self):
        self.assertIsNone(self.match('8', 'womens', 'age'))  # fixed_377

    # --- logged true positives: must stay violations ---
    def test_distinct_hues_stay_distinct(self):
        self.assertIs(self.match('blue haze', 'pastel blue', 'color'), False)  # fixed_114
        self.assertIs(self.match('duck egg blue', 'pastel blue', 'color'), False)

    def test_unrelated_color_words_stay_distinct(self):
        self.assertIs(self.match('coffee', 'deep brown', 'color'), False)  # fixed_486
        self.assertIs(self.match('blue', 'red', 'color'), False)

    def test_wrong_plain_size_stays_distinct(self):
        self.assertIs(self.match('10', '9', 'size'), False)
        self.assertIs(self.match('60"x80"', '50 inches', 'size'), False)

    def test_measurement_incomparable_pair_stays_distinct(self):
        # 36x46 does not contain a 24-inch side.
        self.assertIs(self.match('36" x 46"', '24 inches', 'size'), False)


class PurchaseOptionCheckTests(unittest.TestCase):
    def task(self):
        return TaskSpec('red size small cotton shirt', [
            Constraint('p', 'product', 'shirt', 'shirt'),
            Constraint('c', 'option', 'red', 'red', group='color'),
            Constraint('s', 'option', 'small', 'size small', group='size')])

    def state(self, options=None):
        return {'page_type': 'item', 'asin': 'X1',
                'options': options or {},
                'option_types': {'red': 'color', 'blue': 'color',
                                 'small': 'size', 'large': 'size'},
                'clickables': ['red', 'blue', 'small', 'large', 'Buy Now'],
                'observation': ''}

    def allowed(self, state):
        return [f'click[{x}]' for x in state['clickables']]

    def test_missing_selection_is_completed(self):
        action = joint_option_plan(self.task(), self.state(), self.allowed(self.state()))['action']
        self.assertEqual(action, 'click[red]')  # first unresolved constraint first

    def test_wrong_selection_switches_to_better_option(self):
        state = self.state({'color': 'blue'})
        action = joint_option_plan(self.task(), state, self.allowed(state))['action']
        self.assertEqual(action, 'click[red]')

    def test_correct_selection_is_left_alone(self):
        state = self.state({'color': 'red'})
        action = joint_option_plan(self.task(), state, self.allowed(state))['action']
        self.assertEqual(action, 'click[small]')  # moves on to the still-missing size

    def test_no_better_option_means_no_action(self):
        # "pastel blue" wanted, only "blue haze" variants exist: never block, never wander.
        task = TaskSpec('pastel blue shirt', [
            Constraint('p', 'product', 'shirt', 'shirt'),
            Constraint('c', 'option', 'pastel blue', 'pastel blue', group='color')])
        state = {'page_type': 'item', 'asin': 'X1', 'options': {'color': 'blue haze'},
                 'option_types': {'blue haze': 'color', 'navy fog': 'color'},
                 'clickables': ['blue haze', 'navy fog', 'Buy Now'], 'observation': ''}
        self.assertEqual(joint_option_plan(task, state, self.allowed(state))['action'], '')

    def test_no_task_means_no_action(self):
        self.assertEqual(joint_option_plan(None, self.state(), self.allowed(self.state()))['action'], '')


class PurchaseGateEpisodeTests(unittest.TestCase):
    def run_with(self, actions):
        from offline_demo import ScriptedClient
        components = demo_components()
        components['client'] = ScriptedClient(actions=actions)
        with tempfile.TemporaryDirectory() as directory:
            return run_episode('fixed_0', Path(directory), max_steps=16,
                               quiet=True, **components)

    def test_buy_without_selection_is_redirected_until_complete(self):
        result = self.run_with(['search[cotton shirt]', 'click[DEMO01]',
                                'click[Buy Now]', 'click[Buy Now]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'], result['termination'])
        self.assertEqual(result['metrics']['purchase_option_fixes'], 2)
        actions = [s['action'] for s in result['steps']]
        self.assertIn('click[red]', actions)
        self.assertIn('click[small]', actions)
        self.assertIn('click[Buy Now]', actions)

    def test_buy_with_wrong_option_is_switched_to_the_better_one(self):
        result = self.run_with(['search[cotton shirt]', 'click[DEMO01]', 'click[blue]',
                                'click[Buy Now]', 'click[Buy Now]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'], result['termination'])
        self.assertEqual(result['metrics']['purchase_option_fixes'], 2)  # blue->red, then size
        actions = [s['action'] for s in result['steps']]
        self.assertIn('click[red]', actions)
        self.assertIn('click[small]', actions)


if __name__ == '__main__':
    unittest.main()
