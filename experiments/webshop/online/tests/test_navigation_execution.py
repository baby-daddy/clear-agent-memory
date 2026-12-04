import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

from offline_demo import DemoTransport, FakeResponse, INSTRUCTION, ScriptedClient, TASK, demo_components
from react_webshop_api_run import InvalidAction, parse_page, webshopEnv
from react_webshop_eval_runner import MODES, run_episode
from semantic_progress import SemanticTracker, TaskSpec


class PaginatedTransport(DemoTransport):
    """Uneven pages; the service deliberately leaves Next visible on the final page."""
    def get(self, url, timeout=60):
        parts = [unquote(x) for x in urlsplit(url).path.strip('/').split('/')]
        if parts[0] != 'search_results':
            return super().get(url, timeout)
        self.calls.append(url)
        page = int(parts[-1])
        products = {1: ['FIRST', 'OTHER'], 2: ['DEMO01']}[page]
        body = (f'<h4>Instruction:</h4><p>{INSTRUCTION}</p>'
                f'<button>Back to Search</button><h3>Page {page} (Total results: 3)</h3>'
                '<button>&lt; Prev</button><button>Next &gt;</button>')
        body += ''.join(f'<a class="product-link">{asin}</a><p>Cotton shirt</p>' for asin in products)
        return FakeResponse(body)


class PaginationTests(unittest.TestCase):
    def setUp(self):
        self.env = webshopEnv(transport=PaginatedTransport())
        self.env.step('fixed_0', 'reset')
        self.env.step('fixed_0', 'search[cotton & shirt]')

    @property
    def state(self):
        return self.env.sessions['fixed_0']

    def test_next_previous_boundaries_and_products(self):
        self.assertIn('click[Next >]', self.env.allowed_actions('fixed_0'))
        self.assertNotIn('click[< Prev]', self.env.allowed_actions('fixed_0'))
        self.env.step('fixed_0', 'click[Next >]')
        self.assertEqual(self.state['page_type'], 'search')
        self.assertEqual(self.state['page_num'], 2)
        self.assertEqual(self.state['asins'], ['DEMO01'])
        self.assertTrue(self.env.http.calls[-1].endswith('/cotton%20%26%20shirt/2'))
        self.assertNotIn('click[FIRST]', self.env.allowed_actions('fixed_0'))
        self.assertNotIn('click[Next >]', self.env.allowed_actions('fixed_0'))
        with self.assertRaises(InvalidAction):
            self.env.step('fixed_0', 'click[Next >]')
        self.env.step('fixed_0', 'click[< Prev]')
        self.assertEqual(self.state['page_num'], 1)
        self.assertEqual(self.state['asins'], ['FIRST', 'OTHER'])
        with self.assertRaises(InvalidAction):
            self.env.step('fixed_0', 'click[< Prev]')

    def test_item_and_subpage_return_preserve_page_then_search_resets(self):
        for action in ['click[Next >]', 'click[DEMO01]', 'click[red]', 'click[Description]', 'click[< Prev]']:
            self.env.step('fixed_0', action)
        self.assertEqual(self.state['page_type'], 'item')
        self.assertEqual(self.state['options'], {'color': 'red'})
        self.assertEqual(self.state['page_num'], 2)
        self.env.step('fixed_0', 'click[< Prev]')
        self.assertEqual(self.state['page_type'], 'search')
        self.assertEqual(self.state['page_num'], 2)
        self.assertEqual(self.state['options'], {})
        self.assertNotIn('asin', self.state)
        self.env.step('fixed_0', 'click[Back to Search]')
        self.env.step('fixed_0', 'search[new query]')
        self.assertEqual(self.state['page_num'], 1)
        self.assertEqual(self.state['query_string'], 'new query')

    def test_failed_page_request_leaves_all_state_unchanged(self):
        before = copy.deepcopy(self.state)
        with patch.object(self.env.http, 'get', side_effect=ConnectionError):
            with self.assertRaises(ConnectionError):
                self.env.step('fixed_0', 'click[Next >]')
        self.assertEqual(self.state, before)

    def test_only_observed_enabled_buttons_are_available(self):
        for attribute in ['disabled', 'disabled="disabled"', 'aria-disabled="true"']:
            html = (f'<button {attribute}>Next &gt;</button>'
                    '<a class="product-link">A</a><p>Cotton shirt</p>')
            observation, info = parse_page(html, self.state)
            self.state.update(info)
            self.assertNotIn('click[Next >]', self.env.allowed_actions('fixed_0'))
            self.assertNotIn('[Next >]', observation)
        self.state.update(parse_page('<a class="product-link">A</a><p>Cotton shirt</p>', self.state)[1])
        self.assertNotIn('click[Next >]', self.env.allowed_actions('fixed_0'))

    def test_empty_results_cannot_page_forward(self):
        self.state.update(parse_page('<h3>Page 1 (Total results: 0)</h3><button>Next &gt;</button>', self.state)[1])
        self.assertNotIn('click[Next >]', self.env.allowed_actions('fixed_0'))

    def test_missing_count_still_allows_observed_next(self):
        self.state.update(parse_page('<button>Next &gt;</button><a class="product-link">A</a><p>Shirt</p>', self.state)[1])
        self.assertIn('click[Next >]', self.env.allowed_actions('fixed_0'))

    def test_distinct_pages_are_not_same_signature_or_automatic_progress(self):
        tracker = SemanticTracker(TaskSpec.from_dict(TASK, INSTRUCTION))
        state = {'page_type': 'search', 'page_num': 1, 'products': {'A': 'Gaming mouse'}}
        first = tracker.observe(state, 1)
        second = tracker.observe({**state, 'page_num': 2}, 2)
        self.assertNotEqual(first.signature, second.signature)
        self.assertFalse(second.useful)
        returned = tracker.observe(state, 3)
        self.assertEqual(first.signature, returned.signature)


class ThoughtExecutionTests(unittest.TestCase):
    def run_script(self, actions, mode='baseline', max_calls=80, max_steps=20, env=None):
        with tempfile.TemporaryDirectory() as directory:
            parts = demo_components()
            parts['client'] = ScriptedClient(actions)
            parts['client'].budget.max_calls = max_calls
            if env:
                parts['env'] = env
            result = run_episode('fixed_0', directory, mode=mode, max_steps=max_steps, quiet=True, **parts)
            events = [json.loads(s) for s in Path(result['steps_path']).read_text(encoding='utf-8').splitlines()]
            persisted = json.loads((Path(directory) / 'fixed_0.json').read_text(encoding='utf-8'))
            self.assertEqual(persisted['termination'], result['termination'])
            self.assertEqual(result['budget']['calls'], len([e for e in events if e['event'] == 'model_call']))
            return result, parts, events

    def test_repeated_thought_resumes_original_action_without_extra_step_all_modes(self):
        actions = ['search[cotton shirt]', 'click[DEMO01]', 'think[Select red then small]',
                   'think[Consider red again]', 'click[red]', 'click[small]', 'click[Buy Now]']
        for mode in MODES:
            with self.subTest(mode=mode):
                result, parts, events = self.run_script(actions, mode=mode, max_steps=6)
                self.assertTrue(result['full_success'])
                self.assertEqual(result['num_actions'], 6)
                self.assertEqual(result['metrics']['suppressed_thoughts'], 1)
                self.assertEqual(result['metrics']['action_resume_calls'], 1)
                self.assertEqual(result['metrics']['actions_resumed'], 1)
                self.assertFalse(any(s['action'] == actions[3] for s in result['steps']))
                self.assertEqual(len(parts['env'].http.calls), 6)  # reset + five real actions
                resume_prompt = next(p for purpose, p in parts['client'].prompts if purpose == 'action_resume')
                self.assertIn('Select red then small', resume_prompt)
                available = next(s for s in resume_prompt.splitlines() if s.startswith('Available actions:'))
                self.assertNotIn('think[', available)
                self.assertFalse(any(e['event'] == 'memory_retrieval' and e['step'] == 4 for e in events))

    def test_continued_thinking_is_rejected_then_self_replanning_resumes(self):
        result, parts, _ = self.run_script(['think[Search cotton shirt]', 'think[Again]', 'think[Still again]',
                                          'Plan: Search now.\nAction: search[cotton shirt]'], max_steps=3)
        self.assertEqual(result['termination'], 'step_budget')
        self.assertEqual(result['error_kind'], '')
        self.assertEqual(result['num_actions'], 3)
        self.assertEqual(result['budget']['calls'], 4)
        self.assertEqual(len(parts['env'].http.calls), 2)
        self.assertEqual(result['metrics']['suppressed_thoughts'], 2)
        self.assertEqual(result['metrics']['invalid_actions'], 1)
        self.assertEqual(result['metrics']['self_replan_calls'], 1)

    def test_resume_uses_shared_model_budget(self):
        result, parts, _ = self.run_script(['think[Search now]', 'think[Again]', 'search[cotton shirt]'], max_calls=2)
        self.assertEqual(result['termination'], 'model_budget')
        self.assertEqual(result['num_actions'], 1)
        self.assertEqual(result['budget']['calls'], 2)
        self.assertEqual(len(parts['env'].http.calls), 1)

    def test_fresh_search_can_follow_thought_and_page_change_allows_thinking(self):
        result, _, _ = self.run_script(['think[Search cotton shirt]', 'search[cotton shirt]',
                                        'think[Choose the shirt]', 'click[DEMO01]'], max_steps=4)
        self.assertEqual(result['num_actions'], 4)
        self.assertEqual(result['metrics']['suppressed_thoughts'], 0)
        self.assertEqual(result['metrics']['actions_resumed'], 2)

    def test_unchanged_option_does_not_reenable_thinking(self):
        result, _, _ = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[red]',
                                        'think[Select small]', 'click[red]', 'think[Again]',
                                        'click[small]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'])
        self.assertEqual(result['metrics']['suppressed_thoughts'], 1)
        self.assertEqual(result['metrics']['actions_resumed'], 1)

    def test_unavailable_action_reaches_monitoring_then_self_replanning(self):
        result, parts, events = self.run_script(['think[Search cotton shirt]', 'click[Buy Now]',
                                                'search[cotton shirt]'], max_steps=3)
        self.assertEqual(result['num_actions'], 3)
        self.assertEqual(result['metrics']['invalid_actions'], 1)
        self.assertEqual(result['metrics']['self_replan_calls'], 1)
        self.assertEqual(len(parts['env'].http.calls), 2)
        self.assertTrue(any(e['event'] == 'action_rejected' for e in events))

    def test_stalled_clicks_after_thought_can_still_trigger_recovery(self):
        result, _, _ = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[blue]',
                                        'think[Select red]', 'click[blue]', 'click[blue]',
                                        'click[red]', 'click[small]', 'click[Buy Now]'], mode='full')
        self.assertTrue(result['full_success'])
        self.assertEqual(result['metrics']['generated'], 1)
        self.assertEqual(result['metrics']['effective'], 1)
        self.assertEqual(result['metrics']['actions_resumed'], 1)

    def test_second_page_purchase_after_interrupted_thought(self):
        result, _, _ = self.run_script(['search[cotton shirt]', 'think[Look on next page]',
                                        'think[Look again]', 'click[Next >]', 'click[DEMO01]',
                                        'click[red]', 'click[small]', 'click[Buy Now]'],
                                       max_steps=7, env=webshopEnv(transport=PaginatedTransport()))
        self.assertTrue(result['full_success'])
        self.assertEqual(result['steps'][3]['state']['page_num'], 2)
        self.assertEqual(result['num_actions'], 7)


if __name__ == '__main__':
    unittest.main()
