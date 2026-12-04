import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_success_memory import compile_episode
from experience_recovery import MemoryStore, validate_repair
from llm_client import Budget, ChatClient, ModelRequestError
from offline_demo import (DemoTransport, FakeResponse, INSTRUCTION, ScriptedClient,
                          TASK, demo_components, demo_memory, demo_repair)
from react_webshop_api_run import InvalidAction, parse_page, webshopEnv
from react_webshop_eval_runner import run_episode
from reflection_lifecycle import ReflectionLifecycle
from semantic_progress import RecoveryScheduler, SemanticTracker, TaskSpec
from summarize_eval import summarize


class Fixture(unittest.TestCase):
    def setUp(self):
        self.env = webshopEnv(transport=DemoTransport())
        self.task = TaskSpec.from_dict(TASK, INSTRUCTION)
        self.tracker = SemanticTracker(self.task)
        self.index = -1
        self.progress = None
        for action in ['reset', 'search[cotton shirt]', 'click[DEMO01]']:
            self.step(action)

    @property
    def state(self):
        return self.env.sessions['fixed_0']

    def step(self, action):
        self.index += 1
        observation, _, _ = self.env.step('fixed_0', action)
        if not action.startswith('think['):
            self.env.sessions['fixed_0']['observation'] = observation
        self.progress = self.tracker.observe(self.env.sessions['fixed_0'], self.index)
        return self.progress

    def repair(self, data=None):
        repair = validate_repair(data or demo_repair(), self.task, self.progress, self.state,
                                 demo_memory().records, 0, self.env.allowed_actions('fixed_0'))
        repair.diagnosis = {'subgoal': self.progress.subgoal}
        return repair


class EnvironmentTests(Fixture):
    def test_unknown_click_does_not_mutate(self):
        before = copy.deepcopy(self.state)
        with self.assertRaises(InvalidAction):
            self.env.step('fixed_0', 'click[NOT_A_LABEL]')
        self.assertEqual(before, self.state)

    def test_thought_has_no_http_side_effect(self):
        before = len(self.env.http.calls)
        self.step('think[hello]')
        self.assertEqual(before, len(self.env.http.calls))

    def test_http_failure_does_not_commit_navigation(self):
        before = copy.deepcopy(self.state)
        with patch.object(self.env.http, 'get', side_effect=ConnectionError()):
            with self.assertRaises(ConnectionError):
                self.env.step('fixed_0', 'click[Description]')
        self.assertEqual(before, self.state)

    def test_unicode_and_encoded_query(self):
        self.step('click[Back to Search]')
        self.step('search[cotton & 丝绸 ?]')
        self.assertIn('%26', self.env.http.calls[-1])
        self.assertIn('%3F', self.env.http.calls[-1])

    def test_option_selected_by_group_not_url_substring(self):
        self.step('click[red]')
        self.assertEqual(self.state['options'], {'color': 'red'})
        self.assertIn('[[red]]', self.state['observation'])

    def test_terminal_requires_score(self):
        before = copy.deepcopy(self.state)
        with patch.object(self.env.http, 'get', return_value=FakeResponse('<p>server unavailable</p>')):
            with self.assertRaises(RuntimeError):
                self.env.step('fixed_0', 'click[Buy Now]')
        self.assertEqual(before, self.state)


class SemanticTests(Fixture):
    def test_relevant_search_discovery_counts_once_without_satisfying_goal(self):
        tracker = SemanticTracker(self.task)
        state = {'page_type': 'search', 'products': {'NEW': 'Cotton shirt', 'OTHER': 'Gaming mouse'}}
        first = tracker.observe(state, 1)
        self.assertTrue(first.useful)
        self.assertEqual(first.current['product'], 'unknown')
        self.assertEqual(len(first.new_evidence), 1)
        second = tracker.observe(state, 2)
        self.assertFalse(second.useful)

    def test_available_option_is_not_satisfied(self):
        self.assertEqual(self.progress.current['color'], 'unknown')
        self.assertEqual(self.progress.current['size'], 'unknown')
        self.assertEqual(self.progress.current['price'], 'satisfied')

    def test_selection_can_be_lost_without_erasing_history(self):
        self.step('click[red]')
        red_evidence = len(self.progress.evidence)
        self.step('click[blue]')
        self.assertEqual(self.progress.current['color'], 'violated')
        self.assertIn('color', self.progress.lost)
        self.assertGreaterEqual(len(self.progress.evidence), red_evidence)
        self.assertTrue(any(e['constraint'] == 'color' and e['status'] == 'satisfied' for e in self.progress.evidence))

    def test_subpage_preserves_selected_options(self):
        self.step('click[red]')
        self.step('click[Description]')
        self.assertEqual(self.progress.current['color'], 'satisfied')
        self.assertEqual(self.progress.current['product'], 'satisfied')

    def test_navigation_is_not_evidence(self):
        previous_evidence = len(self.progress.evidence)
        self.step('click[Description]')
        self.assertFalse(self.progress.useful)
        self.assertEqual(len(self.progress.evidence), previous_evidence)

    def test_repeated_restoration_is_not_unbounded_progress(self):
        for _ in range(3):
            self.step('click[red]')
            self.step('click[blue]')
        self.assertFalse(self.progress.useful)
        self.step('click[red]')
        self.assertFalse(self.progress.useful)

    def test_candidate_switch_loses_current_completion(self):
        self.step('click[red]')
        self.step('click[< Prev]')
        self.assertEqual(self.progress.current['color'], 'unknown')
        self.assertIn('color', self.progress.lost)
        self.assertTrue(self.progress.evidence)

    def test_unrelated_product_does_not_gain_price_evidence(self):
        state = copy.deepcopy(self.state)
        state.update(asin='OTHER', content_text='Gaming mouse\nPrice: $20.00')
        p = self.tracker.observe(state, 10)
        self.assertFalse(p.new_evidence)
        # A price fact alone does not advance a task about shirts.
        self.assertFalse(p.useful)

    def test_instruction_text_cannot_prove_product_attributes(self):
        html = '<p>' + INSTRUCTION + '</p><p>Gaming mouse</p><p>Price: $20.00</p>'
        _, info = parse_page(html, self.state, INSTRUCTION)
        self.assertNotIn(INSTRUCTION, info['content_text'])
        state = {**self.state, **info, 'asin': 'MOUSE'}
        p = self.tracker.observe(state, 20)
        # No specification tabs exist on this fixture: accept absence without
        # pretending that the instruction is product evidence.
        self.assertEqual(p.current['material'], 'unverifiable')
        self.assertFalse(p.useful)

    def test_markup_split_instruction_is_excluded_from_product_evidence(self):
        html = ('<h4>Instruction:</h4><p>I want a <b>cotton</b> shirt, red, size small, '
                'and price lower than 30 dollars.</p><button>Back to Search</button>'
                '<p>Gaming mouse</p><p>Price: $20.00</p>')
        _, info = parse_page(html, self.state, INSTRUCTION)
        self.assertNotIn('cotton', info['content_text'])
        self.assertIn('Gaming mouse', info['content_text'])

    def test_strict_price_boundary(self):
        state = copy.deepcopy(self.state)
        state['content_text'] = 'Cotton shirt\nPrice: $30.00'
        p = self.tracker.observe(state, 10)
        self.assertEqual(p.current['price'], 'violated')

    def test_negated_attribute_is_not_positive_evidence(self):
        state = copy.deepcopy(self.state)
        state['content_text'] = 'Shirt\nNot cotton\nPrice: $20.00'
        p = self.tracker.observe(state, 10)
        self.assertEqual(p.current['material'], 'violated')

    def test_task_parser_rejects_invented_constraint(self):
        data = copy.deepcopy(TASK)
        data['constraints'][1]['value'] = 'silk'
        with self.assertRaises(ValueError):
            TaskSpec.from_dict(data, INSTRUCTION)

    def test_task_parser_rejects_relaxed_price_operator(self):
        data = copy.deepcopy(TASK)
        data['constraints'][-1]['operator'] = '<='
        with self.assertRaises(ValueError):
            TaskSpec.from_dict(data, INSTRUCTION)

    def test_numeric_price_equivalent_to_source_decimal(self):
        for value in [30, 30.0, '30.00']:
            data = copy.deepcopy(TASK)
            data['constraints'][-1]['value'] = value
            spec = TaskSpec.from_dict(data, INSTRUCTION)
            self.assertEqual(spec.constraints[-1].value, '30')

    def test_numeric_price_mismatch_still_rejected(self):
        data = copy.deepcopy(TASK)
        data['constraints'][-1]['value'] = 300.0
        with self.assertRaises(ValueError):
            TaskSpec.from_dict(data, INSTRUCTION)

    def test_use_and_audience_enum_aliases_preserve_constraint(self):
        for alias in ['use', 'audience']:
            data = copy.deepcopy(TASK)
            data['constraints'][1]['kind'] = alias
            spec = TaskSpec.from_dict(data, INSTRUCTION)
            self.assertEqual(spec.constraints[1].kind, 'attribute')
            self.assertEqual(spec.constraints[1].value, 'cotton')

    def test_source_quotes_can_split_concatenated_units_and_material(self):
        data = {'constraints': [
            {'id': 'p', 'kind': 'product', 'value': 'background', 'source_quote': 'background'},
            {'id': 's', 'kind': 'size', 'value': '9x6ft', 'source_quote': '9x6ft'},
            {'id': 'm', 'kind': 'material', 'value': 'polyester', 'source_quote': '9x6ftpolyester'}]}
        spec = TaskSpec.from_dict(data, 'background 9x6ftpolyester')
        self.assertEqual(spec.constraints[1].kind, 'option')
        self.assertEqual(spec.constraints[2].value, 'polyester')

    def test_semantic_stall_triggers_but_new_evidence_does_not(self):
        scheduler = RecoveryScheduler(3)
        scheduler.update(self.progress)
        self.assertFalse(scheduler.decide(self.progress, 10, 10, 1).trigger)
        for _ in range(3):
            scheduler.update(self.step('think[different words]'))
        self.assertTrue(scheduler.decide(self.progress, 10, 10, 1).trigger)
        self.assertFalse(scheduler.decide(self.progress, 1, 10, 1).trigger)
        self.assertFalse(scheduler.decide(self.progress, 10, 1, 1).trigger)
        scheduler.update(self.step('click[red]'))
        self.assertFalse(scheduler.decide(self.progress, 10, 10, 1).trigger)


class RepairTests(Fixture):
    def test_retrieval_prioritizes_failure_over_words(self):
        record = demo_memory().records[0]
        good = copy.deepcopy(record)
        good.update(id='mechanism_match', instruction='Unrelated words')
        bad = copy.deepcopy(record)
        bad.update(id='lexical_only', subgoal='search', mechanisms=[], resolved_kinds=[])
        memory = MemoryStore([good, bad], allow_synthetic=True)
        hits = memory.retrieve(self.task, self.progress, {'mechanism': 'missing_precondition'})
        self.assertEqual(hits[0]['id'], 'mechanism_match')

    def test_retrieval_excludes_failed_memory_and_same_session(self):
        memory = demo_memory()
        self.assertFalse(memory.retrieve(self.task, self.progress, {'mechanism': 'missing_precondition'}, ['synthetic_success_1']))
        self.assertFalse(memory.retrieve(self.task, self.progress, {'mechanism': 'missing_precondition'}, session='fixed_999999'))

    def test_memory_rejects_failed_or_unlabelled_source(self):
        for field, value in [('reward', 0.9), ('split', ''), ('terminal_verified', False)]:
            row = copy.deepcopy(demo_memory().records[0])
            row[field] = value
            with self.assertRaises(ValueError):
                MemoryStore([row], allow_synthetic=True)

    def test_synthetic_memory_rejected_by_default(self):
        with self.assertRaises(ValueError):
            MemoryStore(demo_memory().records)

    def test_repair_is_bounded_and_grounded(self):
        repair = self.repair()
        self.assertEqual(repair.horizon, 2)
        self.assertEqual(repair.memory_id, 'synthetic_success_1')
        self.assertEqual(len(repair.actions), 2)

    def test_bad_repair_schemas_are_rejected(self):
        changes = [
            ('actions', 'not a list'),
            ('actions', [None]),
            ('applicability', 'not an object'),
            ('actions', [{'action': 'click[OLD_ASIN]', 'when': {'page': 'item'}}]),
            ('actions', demo_repair()['actions'] * 2),
            ('memory_id', 'invented_memory'),
            ('preserve', []),
            ('expected_effects', [{'kind': 'page', 'page': 'item'}]),
            ('evidence_basis', ['The environment says silk']),
            ('alignment', [{'difference': 'missing_precondition', 'success_step': 99, 'current_constraint': 'color'}]),
        ]
        for key, value in changes:
            with self.subTest(key=key):
                data = demo_repair()
                data[key] = value
                with self.assertRaises(ValueError):
                    self.repair(data)


class LifecycleTests(Fixture):
    def install(self, data=None):
        lifecycle = ReflectionLifecycle()
        lifecycle.install(self.repair(data), self.progress)
        return lifecycle

    def apply(self, lifecycle, action):
        before = self.progress
        after = self.step(action)
        lifecycle.observe(action, before, after)
        return after

    def test_success_requires_execution_effect_and_usefulness(self):
        lifecycle = self.install()
        self.apply(lifecycle, 'click[red]')
        self.assertEqual(lifecycle.active.status, 'verifying')
        self.assertTrue(lifecycle.active.environment_changed)
        self.assertFalse(lifecycle.active.effect_seen)
        self.apply(lifecycle, 'click[small]')
        self.assertEqual(lifecycle.active.status, 'effective')
        self.assertTrue(lifecycle.active.useful_seen)
        self.assertEqual(lifecycle.metrics()['effective'], 1)

    def test_non_adoption_is_not_ineffective(self):
        lifecycle = self.install()
        self.apply(lifecycle, 'think[I have not followed it]')
        self.assertEqual(lifecycle.active.status, 'pending')
        self.apply(lifecycle, 'think[Still not following]')
        self.assertIsNone(lifecycle.active)
        self.assertEqual(lifecycle.history[0].reason, 'not_executed')
        self.assertEqual(lifecycle.failed, 0)

    def test_wrong_repair_is_revoked_and_escalates(self):
        lifecycle = self.install(demo_repair(wrong=True))
        self.apply(lifecycle, 'click[blue]')
        self.apply(lifecycle, 'click[small]')
        self.assertIsNone(lifecycle.active)
        self.assertEqual(lifecycle.history[0].status, 'ineffective')
        self.assertEqual(lifecycle.level, 1)
        self.assertIn('synthetic_success_1', lifecycle.excluded_memory)
        self.assertEqual(lifecycle.prompt_context(self.progress, self.state, self.env.allowed_actions('fixed_0')), '')
        lifecycle.no_candidate(self.index)
        self.assertEqual(lifecycle.level, 2)
        self.assertIsNone(lifecycle.choose_level(2, 10))

    def test_invalid_executed_action_is_direct_negative_feedback(self):
        lifecycle = self.install()
        before = self.progress
        after = copy.deepcopy(before)
        after.step += 1
        lifecycle.observe('click[red]', before, after, invalid=True)
        self.assertTrue(lifecycle.history[0].execution_observed)
        self.assertEqual(lifecycle.history[0].status, 'ineffective')

    def test_unrelated_actor_action_does_not_validate_hypothesis(self):
        lifecycle = self.install()
        self.apply(lifecycle, 'click[small]')
        self.assertFalse(lifecycle.active.execution_observed)
        self.assertFalse(lifecycle.active.ever_effective)

    def test_state_change_without_task_gain_is_not_effective(self):
        self.step('click[red]')
        data = demo_repair()
        data['actions'] = [data['actions'][0]]
        data['alignment'] = [data['alignment'][1]]
        data['preserve'].append('color')
        data['expected_effects'] = [{'kind': 'selected', 'group': 'color', 'value': 'red'}]
        lifecycle = self.install(data)
        self.apply(lifecycle, 'click[red]')
        self.assertFalse(lifecycle.history[0].ever_effective)
        self.assertTrue(lifecycle.history[0].effect_seen)
        self.assertFalse(lifecycle.history[0].useful_seen)
        self.assertEqual(lifecycle.history[0].status, 'ineffective')

    def test_information_effect_has_longer_verification_window(self):
        data = demo_repair()
        data['expected_effects'] = [{'kind': 'new_evidence', 'constraint': 'size'}]
        repair = self.repair(data)
        self.assertEqual(repair.horizon, 4)

    def test_permanent_ablation_retains_hypothesis(self):
        lifecycle = ReflectionLifecycle('no_verification')
        lifecycle.install(self.repair(demo_repair(wrong=True)), self.progress)
        self.apply(lifecycle, 'click[blue]')
        self.apply(lifecycle, 'click[small]')
        self.assertIsNotNone(lifecycle.active)
        self.assertIn('Temporary recovery', lifecycle.prompt_context(self.progress, self.state, []))
        self.assertIsNone(lifecycle.metrics()['effective'])


class EndToEndTests(unittest.TestCase):
    def test_failed_repair_is_removed_then_subplan_recovers(self):
        class EscalatingClient(ScriptedClient):
            def __init__(self):
                super().__init__(actions=['search[cotton shirt]', 'click[DEMO01]',
                                          'click[blue]', 'click[blue]', 'click[blue]', 'click[blue]',
                                          'click[blue]', 'click[small]'] + ['click[small]'] * 8,
                                 repair=demo_repair(wrong=True))
                self.subplan_ready = False

            def complete(self, prompt, purpose='action', output_tokens=1800):
                if purpose == 'recovery_subplan':
                    self.subplan_ready = True
                    self.repair = demo_repair()
                    self.repair['actions'] = self.repair['actions'][:1]
                    self.repair['alignment'] = self.repair['alignment'][:1]
                    self.repair['expected_effects'] = self.repair['expected_effects'][:1]
                    self.repair['preserve'].append('size')
                    self.actions = iter(['click[red]', 'click[Buy Now]'])
                return super().complete(prompt, purpose, output_tokens)

        with tempfile.TemporaryDirectory() as directory:
            parts = demo_components()
            parts['client'] = EscalatingClient()
            result = run_episode('fixed_0', directory, max_steps=24, quiet=True, **parts)
            self.assertTrue(result['full_success'])
            self.assertEqual(result['metrics']['ineffective'], 1)
            self.assertEqual(result['metrics']['effective'], 1)
            self.assertTrue(parts['client'].subplan_ready)
            self.assertEqual(result['reflections'][1]['repair']['level'], 'subplan')
            events = [json.loads(line) for line in Path(result['steps_path']).read_text().splitlines()]
            self.assertTrue(any(e['event'] == 'recovery_escalation' for e in events))

    def test_full_episode_and_reflection_prompt_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            components = demo_components()
            result = run_episode('fixed_0', directory, max_steps=12, quiet=True, **components)
            self.assertTrue(result['full_success'])
            self.assertEqual(result['num_actions'], 9)
            self.assertEqual(result['metrics']['generated'], 1)
            self.assertEqual(result['metrics']['effective'], 1)
            self.assertEqual(result['metrics']['goal_regressions'], 0)
            actor_prompts = [p for purpose, p in components['client'].prompts if purpose == 'action']
            self.assertIn('Temporary recovery hypothesis', actor_prompts[6])
            self.assertNotIn('Temporary recovery hypothesis', actor_prompts[-1])
            self.assertEqual(json.loads((Path(directory) / 'fixed_0.json').read_text())['memory_sha256'], 'synthetic-demo')

    def test_all_ablation_modes_execute(self):
        for mode in ['baseline', 'no_progress', 'no_contrast', 'no_verification']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                result = run_episode('fixed_0', directory, max_steps=12, quiet=True, mode=mode, **demo_components())
                self.assertEqual(result['termination'], 'completed')
                if mode == 'baseline':
                    self.assertEqual(result['metrics']['recovery_calls'], 0)
                    self.assertIsNone(result['task_spec'])

    def test_no_unused_final_action_call(self):
        with tempfile.TemporaryDirectory() as directory:
            parts = demo_components()
            result = run_episode('fixed_0', directory, max_steps=2, mode='baseline', quiet=True, **parts)
            self.assertEqual(result['num_actions'], 2)
            self.assertEqual(len(parts['client'].prompts), 2)
            self.assertEqual(result['termination'], 'step_budget')

    def test_budget_exhaustion_still_writes_result(self):
        with tempfile.TemporaryDirectory() as directory:
            parts = demo_components()
            parts['client'].budget.max_calls = 1
            result = run_episode('fixed_0', directory, quiet=True, mode='baseline', **parts)
            self.assertEqual(result['termination'], 'model_budget')
            self.assertTrue((Path(directory) / 'fixed_0.json').is_file())

    def test_full_mode_requires_success_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                run_episode('fixed_0', directory, memory=MemoryStore())

    def test_known_session_can_run_without_retrieving_itself(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_999999', directory, quiet=True, **demo_components())
            self.assertEqual(result['termination'], 'completed')
            events = [json.loads(line) for line in (Path(directory) / 'fixed_999999.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertFalse(any(e.get('candidates') for e in events if e['event'] == 'memory_retrieval'))

    def test_existing_results_are_not_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            run_episode('fixed_0', directory, quiet=True, **demo_components())
            with self.assertRaises(FileExistsError):
                run_episode('fixed_0', directory, quiet=True, **demo_components())

    def test_success_memory_builder_produces_bounded_evidenced_segments(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_1', directory, quiet=True, split='train', **demo_components())
            segments = compile_episode(result, json.dumps(result).encode(), TaskSpec.from_dict(TASK, INSTRUCTION))
            self.assertTrue(segments)
            self.assertTrue(all(len(s['segment']) <= 3 for s in segments))
            self.assertTrue(any('option' in s['resolved_kinds'] for s in segments))
            bad = {**result, 'reward': 0.5}
            with self.assertRaises(ValueError):
                compile_episode(bad, b'invalid', TaskSpec.from_dict(TASK, INSTRUCTION))

    def test_summary_uses_requested_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            run_episode('fixed_0', directory, quiet=True, **demo_components())
            result = summarize(Path(directory), 0, 2)
            self.assertEqual(result['full_success_rate'], 0.5)
            self.assertEqual(result['errors_or_missing'], 1)


class BudgetTests(unittest.TestCase):
    def test_budget_reserves_prompt_and_output_before_call(self):
        budget = Budget(max_calls=2, max_tokens=100)
        self.assertFalse(budget.can_call('a' * 50, 50))
        self.assertTrue(budget.can_call('a', 1))

    def test_api_failure_is_charged_and_credentials_not_logged(self):
        events = []
        class Transport:
            def post(self, *args, **kwargs):
                response = FakeResponse('SECRET_API_KEY')
                response.status_code = 401
                return response
        client = ChatClient(Budget(1, 10000), events.append, Transport())
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'SECRET_API_KEY'}), patch('llm_client.time.sleep'):
            with self.assertRaises(ModelRequestError):
                client.complete('hi', output_tokens=10)
        self.assertEqual(client.budget.calls, 1)
        self.assertGreater(client.budget.charged_tokens, 0)
        self.assertNotIn('SECRET_API_KEY', json.dumps(events))


if __name__ == '__main__':
    unittest.main()
