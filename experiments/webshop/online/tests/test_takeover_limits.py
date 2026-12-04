"""Takeover invariants and request caps, using public states and fake HTTP only."""
import copy
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from llm_client import ChatClient, PurposeLimitExhausted, RetryPolicy
from offline_demo import ScriptedClient, TASK, demo_components
from react_webshop_api_run import webshopEnv
from react_webshop_eval_runner import _deadline_next_action, run_episode
from semantic_progress import Constraint, SemanticTracker, TaskSpec


class Response:
    def __init__(self, content='', status=200):
        self.content, self.status_code = content, status

    def json(self):
        return {'choices': [{'message': {'content': self.content}}], 'usage': {'total_tokens': 20}}

    def close(self):
        pass


class Transport:
    def __init__(self, *responses):
        self.responses, self.calls = iter(responses), 0

    def post(self, *args, **kwargs):
        self.calls += 1
        return next(self.responses)


class RequestCapTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'OPENAI_API_KEY': 'offline-test'})
        env.start()
        self.addCleanup(env.stop)
        sleeper = patch('llm_client.time.sleep')
        self.sleep = sleeper.start()
        self.addCleanup(sleeper.stop)

    def test_http_retries_share_cap_across_recovery_levels_and_completions(self):
        transport = Transport(Response(status=503), Response('{}'), Response('{}'), Response('buy'))
        client = ChatClient(transport=transport)
        client.set_purpose_limits(recovery=3, self_replan=3)
        client.complete('x', 'recovery_local', 10)
        client.complete('y', 'recovery_strategy', 10)
        with self.assertRaises(PurposeLimitExhausted):
            client.complete('z', 'recovery_global', 10)
        self.assertEqual(transport.calls, 3)
        self.assertEqual(client.complete('z', 'action', 10), 'buy')
        self.assertEqual(transport.calls, 4)

    def test_both_auxiliary_caps_stop_before_fourth_http_attempt_and_sleep(self):
        for purpose in ['recovery_local', 'self_replan']:
            with self.subTest(purpose=purpose):
                self.sleep.reset_mock()
                transport = Transport(*(Response(status=503) for _ in range(8)))
                client = ChatClient(transport=transport)
                client.set_purpose_limits(recovery=3, self_replan=3)
                with self.assertRaises(PurposeLimitExhausted):
                    client.complete('x', purpose, 10)
                self.assertEqual((transport.calls, client.budget.calls), (3, 3))
                self.assertEqual(client.budget.estimated_calls, 3)
                self.assertEqual(self.sleep.call_count, 2)

    def test_zero_cap_keeps_explicit_unlimited_configuration(self):
        transport = Transport(*(Response('{}') for _ in range(5)))
        client = ChatClient(transport=transport)
        client.set_purpose_limits(recovery=0)
        for _ in range(5):
            client.complete('x', 'recovery_local', 10)
        self.assertEqual(transport.calls, 5)

    def test_exhausted_auxiliary_http_caps_do_not_abort_purchase(self):
        responses = [Response(x) for x in ['search[shirt]', 'click[DEMO01]', 'click[missing]']]
        responses += [Response(status=503) for _ in range(6)]  # recovery then self_replan
        responses += [Response(x) for x in ['click[red]', 'click[small]', 'click[Buy Now]']]
        components = demo_components()
        transport = Transport(*responses)
        components['client'] = ChatClient(transport=transport, retry_policy=RetryPolicy(initial_delay=0))
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', directory, quiet=True, max_steps=12,
                                 deadline_stall_steps=0, deadline_token_fraction=0, **components)
        self.assertTrue(result['full_success'], result['error'])
        self.assertEqual(result['metrics']['recovery_calls'], 3)
        self.assertEqual(result['metrics']['self_replan_calls'], 3)
        self.assertEqual(result['metrics']['model_failed_attempts'], 6)
        self.assertEqual(result['budget']['calls'], transport.calls)

    def test_malformed_repairs_count_toward_cap_even_when_none_is_installed(self):
        components = demo_components()
        components['client'] = ScriptedClient(['search[shirt]', 'click[DEMO01]'] + ['click[blue]'] * 40,
                                              {'malformed': True})
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', directory, quiet=True, max_steps=32,
                                 deadline_stall_steps=0, deadline_token_fraction=0, **components)
        self.assertEqual(result['metrics']['generated'], 0)
        self.assertEqual(result['metrics']['recovery_calls'], 3)
        self.assertEqual(result['metrics']['self_replan_calls'], 3)

    def test_self_replan_thought_followup_cannot_escape_to_action_resume_budget(self):
        components = demo_components()
        components['client'] = ScriptedClient(['search[shirt]', 'click[DEMO01]', 'click[missing]']
                                              + ['think[verify again]'] * 15, {'malformed': True})
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', directory, quiet=True, max_steps=12,
                                 deadline_stall_steps=0, deadline_token_fraction=0, **components)
        self.assertEqual(result['metrics']['self_replan_calls'], 3)
        purposes = [p for p, _ in components['client'].prompts]
        first = purposes.index('self_replan')
        last = len(purposes) - 1 - purposes[::-1].index('self_replan')
        self.assertEqual([p for p in purposes[first:last + 1] if not p.startswith('recovery_')],
                         ['self_replan'] * 3)


class StateEnv:
    allowed_actions = webshopEnv.allowed_actions

    def __init__(self, state):
        self.sessions = {'fixed_0': copy.deepcopy(state)}


class CommitPolicyTests(unittest.TestCase):
    def test_search_chooses_best_visible_observed_candidate_without_chasing_absent_best(self):
        task = TaskSpec('shirt', [Constraint('p', 'product', 'shirt', 'shirt')])
        state = {'page_type': 'search', 'asins': ['A', 'B'],
                 'clickables': ['A', 'B', 'Next >', '< Prev', 'Back to Search']}
        records = [{'state': {'page_type': 'item', 'asin': asin}, 'step': score,
                    'progress': {'current': {str(i): 'satisfied' for i in range(score)}}}
                   for asin, score in [('A', 1), ('B', 2), ('OFF_PAGE', 3)]]
        self.assertEqual(_deadline_next_action(StateEnv(state), 'fixed_0', task, None, records), 'click[B]')

    def test_empty_search_page_never_turns_page_or_returns_to_search(self):
        state = {'page_type': 'search', 'asins': [], 'page_num': 2,
                 'clickables': ['Next >', '< Prev', 'Back to Search']}
        policy = {}
        self.assertEqual(_deadline_next_action(StateEnv(state), 'fixed_0', None, None, [], policy=policy), '')
        self.assertEqual(policy['stop_reason'], 'no_reachable_candidate_without_navigation')

    def test_subpage_can_only_return_to_its_own_item(self):
        state = {'page_type': 'item_sub', 'asin': 'A', 'subpage': 'Description',
                 'clickables': ['< Prev', 'Back to Search']}
        self.assertEqual(_deadline_next_action(StateEnv(state), 'fixed_0', None, None, []), 'click[< Prev]')

    def test_semantic_violations_and_unknown_options_do_not_block_purchase(self):
        task = TaskSpec('cotton shirt under 10 units', [Constraint('p', 'product', 'shirt', 'shirt'),
                        Constraint('a', 'attribute', 'cotton', 'cotton'),
                        Constraint('o', 'option', 'under 10 units', 'under 10 units', group='quantity')])
        state = {'page_type': 'item', 'asin': 'A', 'content_text': 'shirt not cotton',
                 'options': {}, 'option_types': {'20 units': 'quantity'},
                 'clickables': ['20 units', 'Buy Now', '< Prev', 'Back to Search']}
        self.assertEqual(_deadline_next_action(StateEnv(state), 'fixed_0', task, None, []), 'click[Buy Now]')

    def test_normal_actor_cannot_buy_known_overpriced_item(self):
        components = demo_components()
        components['client'] = ScriptedClient(['search[shirt]', 'click[DEMO01]'] + ['click[Buy Now]'] * 8)
        original_get = components['env'].http.get
        def get(*args, **kwargs):
            response = original_get(*args, **kwargs)
            response.text = response.text.replace('Price: $20.00', 'Price: $195.00')
            return response
        components['env'].http.get = get
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', directory, quiet=True, max_steps=7,
                                 deadline_token_fraction=0, deadline_stall_steps=0, **components)
        self.assertFalse(result['done'])
        self.assertNotEqual(result['termination'], 'error', result['error'])
        self.assertGreater(result['metrics']['purchase_price_blocks'], 0)


class VerificationCacheTests(unittest.TestCase):
    def setUp(self):
        self.task = TaskSpec('shirt cotton keto gluten free red under 30', [
            Constraint('p', 'product', 'shirt', 'shirt'),
            Constraint('material', 'attribute', 'cotton', 'cotton'),
            Constraint('u', 'attribute', 'keto gluten free', 'keto gluten free'),
            Constraint('c', 'option', 'red', 'red', group='color'),
            Constraint('price', 'price', '30', 'under 30', operator='<')])
        self.tracker = SemanticTracker(self.task)
        self.state = {'page_type': 'item', 'asin': 'A', 'content_text': 'shirt\nPrice: $20',
                      'options': {}, 'option_types': {'red': 'color', 'blue': 'color'},
                      'clickables': ['Description', 'Features', 'Reviews', 'Buy Now']}

    def test_specification_tabs_suffice_without_reviews_or_same_variant(self):
        self.tracker.observe(self.state, 0)
        self.tracker.observe({**self.state, 'page_type': 'item_sub', 'subpage': 'Description',
                              'content_text': 'cotton fabric'}, 1)
        progress = self.tracker.observe({**self.state, 'page_type': 'item_sub', 'subpage': 'Features',
                                         'options': {'color': 'blue'}, 'content_text': 'soft fabric'}, 2)
        self.assertEqual(progress.current['u'], 'unverifiable')
        self.assertEqual(progress.current['material'], 'satisfied')
        self.assertEqual(progress.current['c'], 'violated')
        self.assertEqual(progress.current['price'], 'unknown')  # Never reuse old variant prices.
        self.assertNotIn('Reviews', self.tracker.observed_tabs(self.state))

    def test_explicit_contradictions_override_cached_unverifiable_verdict(self):
        state = {**self.state, 'clickables': ['Buy Now']}
        self.assertEqual(self.tracker.observe(state, 0).current['material'], 'unverifiable')
        progress = self.tracker.observe({**state, 'content_text': 'shirt not cotton'}, 1)
        self.assertEqual(progress.current['material'], 'violated')

    def test_missing_inventory_is_not_proof_that_no_tabs_exist(self):
        state = dict(self.state)
        del state['clickables']
        self.assertEqual(self.tracker.observe(state, 0).current['u'], 'unknown')

    def test_no_spec_tabs_marks_absent_attributes_but_never_options_unverifiable(self):
        state = {**self.state, 'clickables': ['Reviews', 'Buy Now']}
        progress = self.tracker.observe(state, 0)
        self.assertEqual(progress.current['u'], 'unverifiable')
        self.assertEqual(progress.current['c'], 'unknown')
        self.assertEqual(progress.current['price'], 'satisfied')

    def test_unknown_attribute_verification_finishes_without_extra_actor_calls(self):
        components = demo_components()
        # Keep the instruction and grounded specification unchanged; only remove
        # the attribute from public product text.
        original_get = components['env'].http.get
        def get(*args, **kwargs):
            response = original_get(*args, **kwargs)
            response.text = response.text.replace('Cotton shirt', 'Shirt').replace('Soft cotton fabric.', 'Soft fabric.')
            return response
        components['env'].http.get = get
        components['client'] = ScriptedClient(['search[shirt]', 'click[DEMO01]', 'click[Description]'])
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', directory, quiet=True, **components)
        self.assertTrue(result['full_success'], result['error'])
        self.assertEqual(result['budget']['calls'], 3)
        self.assertEqual(result['steps'][-2]['progress']['current']['material'], 'unverifiable')
        self.assertEqual(sum(s['action'] == 'click[Features]' for s in result['steps']), 1)

    def test_already_read_tabs_are_removed_from_actor_available_actions(self):
        components = demo_components()
        original_get = components['env'].http.get
        def get(*args, **kwargs):
            response = original_get(*args, **kwargs)
            response.text = response.text.replace('Cotton shirt', 'Mouse').replace('Soft cotton fabric.', 'Plastic casing.')
            return response
        components['env'].http.get = get
        client = components['client'] = ScriptedClient(['search[shirt]', 'click[DEMO01]', 'click[Description]',
                                                       'click[Features]', 'click[Buy Now]'])
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', directory, quiet=True, max_steps=9, **components)
        later_prompts = [p for _, p in client.prompts if 'Action: click[Description]' in p
                         and '\nAvailable actions: ' in p]
        self.assertTrue(later_prompts)
        for prompt in later_prompts:
            allowed = json.loads(prompt.split('\nAvailable actions: ', 1)[1].split('\n', 1)[0])
            self.assertNotIn('click[Description]', allowed)


if __name__ == '__main__':
    unittest.main()
