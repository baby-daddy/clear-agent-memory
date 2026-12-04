"""Purchase decisions must not turn uncertain semantic signals into vetoes."""
import json
from pathlib import Path
import tempfile
import unittest

from offline_demo import ScriptedClient, demo_components
from react_webshop_eval_runner import _purchase_decision, run_episode
from semantic_progress import (Constraint, PURCHASE_GUIDANCE, RecoveryScheduler, SemanticTracker,
                               TaskSpec)


def task():
    return TaskSpec('shirt brown nine under 30', [
        Constraint('p', 'product', 'shirt', 'shirt'),
        Constraint('c', 'option', 'brown', 'brown', group='color'),
        Constraint('s', 'option', 'nine', 'nine', group='size'),
        Constraint('price', 'price', '30', 'under 30', operator='<')])


def state(price='20', options=None):
    return {'page_type': 'item', 'asin': 'A', 'options': options or {},
            'content_text': 'Shirt\nPrice: $' + price,
            'option_types': {'nomad brown(051)': 'color', '9': 'size'},
            'clickables': ['nomad brown(051)', '9', 'Buy Now', '< Prev', 'Back to Search']}


def decide(spec, page, **kwargs):
    return _purchase_decision(spec, page, [f'click[{label}]' for label in page['clickables']], **kwargs)


class PurchasePolicyTests(unittest.TestCase):
    def test_normalized_existing_selections_are_not_toggled_again(self):
        page = state(options={'color': 'nomad brown(051)', 'size': '9'})
        self.assertEqual(decide(task(), page)['action'], 'click[Buy Now]')

    def test_trusted_missing_labels_are_selected_once_in_their_own_fields(self):
        page = state()
        actions = []
        for _ in range(4):
            action = decide(task(), page)['action']
            actions.append(action)
            if action == 'click[Buy Now]':
                break
            label = action[6:-1]
            page['options'][page['option_types'][label]] = label
        self.assertEqual(actions, ['click[nomad brown(051)]', 'click[9]', 'click[Buy Now]'])

    def test_only_explicit_upper_bound_violations_block(self):
        page = state(options={'color': 'nomad brown(051)', 'size': '9'})
        for price, blocked in [('30', True), ('31', True), ('31 to 40', True),
                               ('10 to 40', False), ('29.99', False), ('unknown', False),
                               ('40 to 10', False)]:
            with self.subTest(price=price):
                page['content_text'] = 'Shirt\nPrice: $' + price
                decision = decide(task(), page)
                self.assertEqual(bool(decision['blockers']), blocked)
                self.assertEqual(decision['action'], '' if blocked else 'click[Buy Now]')
        spec = task()
        spec.constraints[-1].operator = '<='
        self.assertFalse(decide(spec, state('30'))['blockers'])

    def test_lower_bound_violation_is_advisory_not_overpricing(self):
        spec = TaskSpec('shirt over 30', [Constraint('p', 'product', 'shirt', 'shirt'),
                        Constraint('price', 'price', '30', 'over 30', operator='>')])
        self.assertEqual(SemanticTracker(spec).observe(state('20'), 1).current['price'], 'violated')
        self.assertEqual(decide(spec, state('20'))['action'], 'click[Buy Now]')

    def test_overpriced_product_is_blocked_before_any_trusted_option_click(self):
        decision = decide(task(), state('195'))
        self.assertTrue(decision['option_plan']['action'])  # A normalized match exists.
        self.assertEqual(decision['action'], '')
        self.assertEqual(decision['blockers'], ['price:price_violated'])

    def test_force_checkout_never_bypasses_the_price_gate(self):
        self.assertEqual(decide(task(), state('195'), complete_options=False)['action'], '')

    def test_no_positive_match_does_not_select_an_arbitrary_option_or_veto_checkout(self):
        spec = TaskSpec('shirt pastel blue', [Constraint('p', 'product', 'shirt', 'shirt'),
                        Constraint('c', 'option', 'pastel blue', 'pastel blue', group='color')])
        decision = decide(spec, state())
        self.assertFalse(decision['option_plan']['complete'])
        self.assertEqual(decision['action'], 'click[Buy Now]')
        self.assertFalse(decision['blockers'])

    def test_option_attribute_uses_same_normalization_when_bound_to_a_visible_field(self):
        spec = TaskSpec('shirt brown', [Constraint('p', 'product', 'shirt', 'shirt'),
                        Constraint('c', 'attribute', 'brown', 'brown')])
        self.assertEqual(decide(spec, state())['action'], 'click[nomad brown(051)]')

    def test_negative_requirement_without_positive_target_does_not_invent_a_selection(self):
        spec = TaskSpec('shirt not brown', [Constraint('p', 'product', 'shirt', 'shirt'),
                        Constraint('c', 'option', 'brown', 'not brown', group='color', polarity='negative')])
        page = state(options={'color': 'nomad brown(051)'})
        self.assertEqual(SemanticTracker(spec).observe(page, 1).current['c'], 'violated')
        self.assertEqual(decide(spec, page)['action'], 'click[Buy Now]')

    def test_violated_fact_alone_does_not_classify_the_product_as_wrong(self):
        spec = TaskSpec('cotton shirt', [Constraint('p', 'product', 'shirt', 'shirt'),
                        Constraint('a', 'attribute', 'cotton', 'cotton')])
        progress = SemanticTracker(spec).observe({**state(), 'content_text': 'Shirt not cotton'}, 1)
        scheduler = RecoveryScheduler()
        scheduler.update(progress)
        decision = scheduler.decide(progress, 10, 20, 1.0)
        self.assertFalse(decision.trigger)
        self.assertEqual(decision.diagnosis['known_state']['a'], 'violated')
        self.assertNotEqual(decision.diagnosis['mechanism'], 'wrong_object')


class PurchaseFlowTests(unittest.TestCase):
    def run_case(self, replacement=(), actions=None, **kwargs):
        components = demo_components()
        original_get = components['env'].http.get
        def get(*args, **kw):
            response = original_get(*args, **kw)
            for old, new in replacement:
                response.text = response.text.replace(old, new)
            return response
        components['env'].http.get = get
        components['client'] = ScriptedClient(actions or ['search[shirt]', 'click[DEMO01]']
                                              + ['click[Buy Now]'] * 5)
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', directory, quiet=True, **components, **kwargs)
            events = [json.loads(line) for line in Path(result['steps_path']).read_text(encoding='utf-8').splitlines()]
        return result, events, components['client']

    def test_normal_purchase_rejects_overpricing_before_option_completion(self):
        result, events, _ = self.run_case([('Price: $20.00', 'Price: $195.00')], max_steps=3)
        self.assertFalse(result['done'])
        self.assertEqual(result['steps'][-1]['state']['options'], {})
        self.assertEqual(result['metrics']['purchase_option_fixes'], 0)
        self.assertEqual(result['metrics']['purchase_price_blocks'], 1)
        self.assertTrue(any(e['event'] == 'purchase_price_blocked' for e in events))

    def test_unknown_or_violated_facts_keep_actor_checkout_and_current_product(self):
        cases = [([('Cotton shirt', 'Cotton jacket')], 'product', 'unknown'),
                 ([('Cotton shirt', 'Shirt not cotton')], 'material', 'violated'),
                 ([('Price: $20.00', 'No readable price')], 'price', 'unknown'),
                 ([('Price: $20.00', 'Price: $10 to $40')], 'price', 'unknown')]
        for replacements, cid, status in cases:
            with self.subTest(constraint=cid, status=status):
                result, events, client = self.run_case(replacements)
                self.assertTrue(result['done'], result['error'])
                self.assertEqual(result['steps'][-2]['progress']['current'][cid], status)
                self.assertEqual(result['metrics']['purchase_price_blocks'], 0)
                self.assertTrue(any(e['event'] == 'purchase_advisory' and e['facts'].get(cid) == status for e in events))
                self.assertFalse(any(s['action'] in {'click[< Prev]', 'click[Back to Search]'}
                                     for s in result['steps']))
                self.assertTrue(all(PURCHASE_GUIDANCE in prompt for purpose, prompt in client.prompts
                                    if purpose in {'action', 'self_replan'}))

    def test_missing_matching_label_does_not_reject_checkout_or_switch_product(self):
        red = '<input id="red" name="color"><label for="red">red</label>'
        result, events, _ = self.run_case([(red, '')])
        self.assertTrue(result['done'], result['error'])
        actions = [s['action'] for s in result['steps']]
        self.assertNotIn('click[blue]', actions)
        self.assertNotIn('click[< Prev]', actions)
        self.assertEqual(result['metrics']['invalid_actions'], 0)
        self.assertEqual(result['steps'][-2]['state']['asin'], 'DEMO01')

    def test_automatic_verification_checkout_uses_the_same_purchase_decision(self):
        result, events, _ = self.run_case(actions=['search[shirt]', 'click[DEMO01]', 'click[Description]'])
        self.assertTrue(result['full_success'])
        decisions = [e for e in events if e['event'] == 'purchase_decision' and e['action_source'] == 'verification']
        self.assertEqual([e['action'] for e in decisions], ['click[red]', 'click[small]', 'click[Buy Now]'])
        self.assertEqual(result['budget']['calls'], 3)

    def test_recovery_prompt_treats_semantic_statuses_as_advisory(self):
        result, events, client = self.run_case(actions=['search[shirt]', 'click[DEMO01]', 'click[missing]',
                                                      'click[red]', 'click[small]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'])
        recovery_prompts = [prompt for purpose, prompt in client.prompts if purpose.startswith('recovery_')]
        self.assertTrue(recovery_prompts)
        self.assertTrue(all(PURCHASE_GUIDANCE in prompt for prompt in recovery_prompts))


if __name__ == '__main__':
    unittest.main()
