import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experience_recovery import MemoryStore
from llm_client import BudgetExhausted
from offline_demo import ScriptedClient, demo_components, demo_repair
from react_webshop_eval_runner import MODES, run_episode
from semantic_progress import RecoveryScheduler


class InvalidRecoveryTests(unittest.TestCase):
    def run_script(self, actions, repair=None, mode='full', max_steps=16, max_calls=80, client=None):
        parts = demo_components()
        parts['client'] = client or ScriptedClient(actions, repair)
        parts['client'].budget.max_calls = max_calls
        with tempfile.TemporaryDirectory() as directory:
            result = run_episode('fixed_0', directory, mode=mode, max_steps=max_steps, quiet=True, **parts)
            events = [json.loads(s) for s in Path(result['steps_path']).read_text(encoding='utf-8').splitlines()]
            persisted = json.loads((Path(directory) / 'fixed_0.json').read_text(encoding='utf-8'))
            self.assertEqual(persisted['termination'], result['termination'])
            self.assertEqual(result['budget']['calls'], sum(e['event'] == 'model_call' for e in events))
            self.assertEqual(result['budget']['charged_tokens'], sum(e['charged_tokens'] for e in events if e['event'] == 'model_call'))
            self.assertNotEqual(result['error_kind'], 'action_selection_failed')
            return result, parts, events

    def test_single_invalid_after_thought_triggers_all_three_innovations(self):
        result, parts, events = self.run_script([
            'search[cotton shirt]', 'click[DEMO01]', 'think[Choose required options]',
            'click[NOT_AVAILABLE]', 'click[red]', 'click[small]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'])
        self.assertEqual(result['metrics']['invalid_actions'], 1)
        bad = result['steps'][4]
        self.assertTrue(bad['progress']['invalid'])
        self.assertFalse(bad['progress']['useful'])
        self.assertEqual(bad['state'], result['steps'][3]['state'])
        decision = next(e for e in events if e['event'] == 'recovery_schedule' and e['step'] == 5)
        self.assertTrue(decision['trigger'])
        self.assertEqual(decision['diagnosis']['mechanism'], 'invalid_action')
        retrieved = next(e for e in events if e['event'] == 'memory_retrieval' and e['step'] == 5)
        self.assertEqual(retrieved['candidates'][0]['source_session'], 'fixed_999999')
        self.assertTrue(retrieved['candidates'][0]['segment'])
        actor_prompt = next(p for purpose, p in parts['client'].prompts
                        if purpose == 'action' and 'Cited successful episode record' in p)
        self.assertIn('fixed_999999', actor_prompt)
        self.assertIn('synthetic-fixture', actor_prompt)
        self.assertEqual(result['metrics']['generated'], 1)
        self.assertEqual(result['metrics']['executed'], 1)
        self.assertEqual(result['metrics']['effective'], 1)
        statuses = [e['status'] for e in events if e['event'] == 'reflection_status']
        self.assertIn('verifying', statuses)
        self.assertIn('effective', statuses)
        self.assertNotIn('Cited successful training record', parts['client'].prompts[-1][1])

    def test_invalid_ordinary_action_also_triggers_immediate_recovery(self):
        result, _, events = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
                                            'click[red]', 'click[small]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'])
        self.assertTrue(any(e['event'] == 'memory_retrieval' and e['step'] == 4 for e in events))

    def test_missing_experience_falls_back_to_independent_plan(self):
        with patch.object(MemoryStore, 'retrieve', return_value=[]):
            result, parts, events = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
                'Plan: Select the requested red option.\nAction: click[red]', 'click[small]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'])
        self.assertEqual(result['metrics']['self_replan_calls'], 1)
        prompt = next(p for purpose, p in parts['client'].prompts if purpose == 'self_replan')
        self.assertIn('no_applicable_success_segment', prompt)
        self.assertIn('click[missing]', prompt)
        self.assertIn('Current page observation:', prompt)
        self.assertIn('click[red]', prompt)
        self.assertTrue(any(e['event'] == 'memory_retrieval' and e['candidates'] == [] for e in events))

    def test_rejected_experience_does_not_block_self_replanning(self):
        result, parts, events = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
            'Plan: Correct the color.\nAction: click[red]', 'click[small]', 'click[Buy Now]'], repair={'actions': []})
        self.assertTrue(result['full_success'])
        self.assertEqual(result['metrics']['generated'], 0)
        self.assertEqual(result['metrics']['ineffective'], 0)  # Rejected schema was never executed.
        self.assertEqual(result['metrics']['self_replan_calls'], 1)
        self.assertTrue(any(e['event'] == 'repair_rejected' for e in events))
        prompt = next(p for purpose, p in parts['client'].prompts if purpose == 'self_replan')
        self.assertIn('repair_rejected', prompt)
        self.assertNotIn('Temporary recovery hypothesis', prompt)

    def test_executed_wrong_experience_is_revoked_before_independent_plan(self):
        result, parts, events = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
            'click[blue]', 'click[small]', 'Plan: Change blue to red.\nAction: click[red]', 'click[Buy Now]'],
            repair=demo_repair(wrong=True))
        self.assertTrue(result['full_success'])
        self.assertEqual(result['metrics']['executed'], 1)
        self.assertEqual(result['metrics']['ineffective'], 1)
        self.assertEqual(result['metrics']['effective'], 0)
        self.assertEqual(result['metrics']['self_replan_calls'], 1)
        prompt = next(p for purpose, p in parts['client'].prompts if purpose == 'self_replan')
        self.assertIn('execution_complete_without_expected_benefit', prompt)
        self.assertNotIn('Temporary recovery hypothesis', prompt)
        self.assertNotIn('Cited successful training record', prompt)
        revoked = next(i for i, e in enumerate(events) if e['event'] == 'reflection_status' and e['status'] == 'ineffective')
        replanned = next(i for i, e in enumerate(events) if e['event'] == 'model_call' and e['purpose'] == 'self_replan')
        self.assertLess(revoked, replanned)

    def test_unexecuted_experience_does_not_get_success_credit(self):
        result, _, events = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
            'think[Check plan]', 'click[small]', 'Plan: Select red now.\nAction: click[red]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'])
        self.assertEqual(result['metrics']['executed'], 0)
        self.assertEqual(result['metrics']['effective'], 0)
        self.assertTrue(any(e['event'] == 'self_replan_requested' and e['reason'] == 'not_executed' for e in events))

    def test_detail_page_return_does_not_need_recovery_or_replanning(self):
        result, parts, events = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[Description]',
            'click[Buy Now]', 'Plan: Return to the item first.\nAction: click[< Prev]',
            'click[red]', 'click[small]', 'click[Buy Now]'])
        self.assertTrue(result['full_success'])
        self.assertFalse(any(e['event'] == 'memory_retrieval' for e in events))
        self.assertEqual(result['metrics']['self_replan_calls'], 0)
        self.assertEqual(result['budget']['calls'], 3)
        self.assertEqual(result['steps'][4]['action'], 'click[< Prev]')
        self.assertEqual(result['steps'][4]['state']['page_type'], 'item')

    def test_direct_invalid_feedback_bypasses_recovery_cooldown(self):
        result, _, events = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
            'click[still missing]', 'click[red]', 'click[small]', 'click[Buy Now]'], repair={'actions': []})
        self.assertTrue(result['full_success'])
        self.assertEqual([e['step'] for e in events if e['event'] == 'memory_retrieval'], [4, 5])

    def test_recovery_budget_rejection_can_still_allow_smaller_actor_request(self):
        class Client(ScriptedClient):
            def complete(self, prompt, purpose='action', output_tokens=1800):
                if purpose.startswith('recovery_'):
                    raise BudgetExhausted('Synthetic repair prompt cannot fit')
                return super().complete(prompt, purpose, output_tokens)
        actions = ['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
                   'click[red]', 'click[small]', 'click[Buy Now]']
        result, _, events = self.run_script(actions, client=Client(actions))
        self.assertTrue(result['full_success'])
        self.assertEqual(result['metrics']['recovery_calls'], 0)
        self.assertTrue(any(e['event'] == 'self_replan_requested' and e['reason'] == 'recovery_request_does_not_fit_remaining_budget' for e in events))

    def test_last_remaining_call_goes_to_actor_instead_of_unaffordable_repair(self):
        result, _, events = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
                                            'click[red]'], max_calls=4, max_steps=4)
        self.assertEqual(result['termination'], 'step_budget')
        self.assertEqual(result['budget']['calls'], 4)
        self.assertEqual(result['steps'][-1]['state']['options'], {'color': 'red'})
        self.assertEqual(result['metrics']['recovery_calls'], 0)
        self.assertEqual(result['metrics']['self_replan_calls'], 1)
        self.assertTrue(any(e['event'] == 'recovery_schedule' and e['reason'] == 'insufficient_budget' for e in events))

    def test_persistent_invalid_actions_stop_only_at_shared_budget(self):
        for limit, expected in [(5, 'model_budget'), (80, 'step_budget')]:
            with self.subTest(max_calls=limit):
                result, parts, _ = self.run_script(['click[missing]'] * 20, mode='baseline', max_steps=8, max_calls=limit)
                self.assertEqual(result['termination'], expected)
                self.assertEqual(result['num_actions'], min(limit, 8))
                self.assertEqual(len(parts['env'].http.calls), 1)  # reset only
                self.assertEqual(result['metrics']['invalid_actions'], min(limit, 8))

    def test_no_extra_recovery_call_after_final_action_slot(self):
        result, _, _ = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]'], max_steps=3)
        self.assertEqual(result['termination'], 'step_budget')
        self.assertEqual(result['budget']['calls'], 3)
        self.assertEqual(result['metrics']['recovery_calls'], 0)

    def test_modes_preserve_their_experience_and_verification_ablations(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                result, parts, _ = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]',
                    'click[red]', 'click[small]', 'click[Buy Now]'], mode=mode)
                self.assertTrue(result['full_success'])
                if mode == 'baseline':
                    self.assertEqual(result['metrics']['recovery_calls'], 0)
                    self.assertEqual(result['metrics']['self_replan_calls'], 1)
                    self.assertIsNone(result['task_spec'])
                elif mode == 'no_contrast':
                    self.assertEqual(result['metrics']['success_reference_steps'], 0)
                    prompt = next(p for purpose, p in parts['client'].prompts if purpose.startswith('recovery_'))
                    self.assertIn('"successful_segments": []', prompt)
                elif mode == 'no_verification':
                    self.assertIsNone(result['metrics']['effective'])

    def test_urgent_scheduler_still_keeps_budget_and_active_hypothesis_guards(self):
        result, _, _ = self.run_script(['search[cotton shirt]', 'click[DEMO01]', 'click[missing]'], max_steps=3)
        from semantic_progress import ProgressState
        state = copy.deepcopy(result['steps'][-1]['progress'])
        progress = ProgressState(**state)
        scheduler = RecoveryScheduler()
        scheduler.update(progress)
        self.assertTrue(scheduler.decide(progress, 10, 10, 1).trigger)
        self.assertFalse(scheduler.decide(progress, 10, 10, 1, active=True).trigger)
        self.assertFalse(scheduler.decide(progress, 10, 1, 1).trigger)


if __name__ == '__main__':
    unittest.main()
