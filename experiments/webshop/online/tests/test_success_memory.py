"""Persistence checks use temporary banks only; no network or live memory writes."""
import copy
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build_success_memory import append_success, atomic_write, compile_episode
from experience_recovery import MemoryStore
from offline_demo import INSTRUCTION, TASK, ScriptedClient, demo_components
from react_webshop_eval_runner import run_episode
from semantic_progress import SemanticTracker, TaskSpec


def episode(session='fixed_10'):
    """Minimal local fixture, passed only to a temporary test bank."""
    states = [
        {'page_type': 'init', 'instruction': INSTRUCTION, 'content_text': ''},
        {'page_type': 'search', 'instruction': INSTRUCTION, 'content_text': 'Cotton shirt',
         'products': {'A': 'Cotton shirt'}},
        {'page_type': 'item', 'instruction': INSTRUCTION, 'asin': 'A', 'content_text': 'Cotton shirt\nPrice: $20',
         'option_types': {'red': 'color', 'small': 'size'}, 'options': {'color': 'red', 'size': 'small'}},
        {'page_type': 'end', 'instruction': INSTRUCTION, 'content_text': 'Terminal reward: 1.0'},
    ]
    actions = ['reset', 'search[cotton shirt]', 'click[A]', 'click[Buy Now]']
    return {'session': session, 'split': 'eval', 'synthetic': False, 'done': True, 'reward': 1.0,
            'task_spec': copy.deepcopy(TASK), 'steps': [
                {'action': action, 'state': state, 'observation': state['content_text'],
                 'done': i == 3, 'reward': 1.0 if i == 3 else 0.0, 'invalid': False}
                for i, (action, state) in enumerate(zip(actions, states))]}


def append_worker(args):
    path, session = args
    return append_success(path, episode(session))


class SuccessMemoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.bank = Path(self.directory.name) / 'memory.json'

    def read(self):
        return json.loads(self.bank.read_bytes())

    def test_success_is_archived_and_eval_label_is_preserved(self):
        data = episode()
        receipt = append_success(self.bank, data)
        self.assertEqual(receipt['added_episodes'], 1)
        self.assertGreater(receipt['added_segments'], 0)
        store = MemoryStore.load(self.bank)
        self.assertTrue(all(r['split'] == 'eval' for r in store.records))
        source = self.read()['sources'][0]
        raw = (self.bank.parent / source['archive']).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), source['sha256'])
        self.assertEqual(json.loads(raw), data)
        self.assertNotIn('Terminal reward', json.dumps(store.records))

    def test_duplicate_import_ignores_format_and_write_receipt(self):
        data = episode()
        append_success(self.bank, data)
        before = self.bank.read_bytes()
        data.update(memory_write={'status': 'written'}, elapsed_seconds=999)
        receipt = append_success(self.bank, data, json.dumps(data).encode())
        self.assertEqual(receipt['status'], 'duplicate')
        self.assertEqual(self.bank.read_bytes(), before)

    def test_different_trajectory_for_same_task_is_retained(self):
        data = episode()
        append_success(self.bank, data)
        data['steps'][1]['action'] = 'search[red cotton shirt]'
        self.assertEqual(append_success(self.bank, data)['added_episodes'], 1)
        self.assertEqual(len(self.read()['sources']), 2)

    def test_rejects_partial_unfinished_invalid_and_synthetic(self):
        for change in ('partial', 'unfinished', 'terminal_reward', 'terminal_action', 'invalid', 'synthetic'):
            data = episode()
            if change == 'partial':
                data['reward'] = 0.9
            elif change == 'unfinished':
                data['done'] = False
            elif change == 'terminal_reward':
                data['steps'][-1]['reward'] = 0.5
            elif change == 'terminal_action':
                data['steps'][-1]['action'] = 'click[Description]'
            elif change == 'invalid':
                data['steps'][-1]['invalid'] = True
            else:
                data['synthetic'] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                append_success(self.bank, data)
        self.assertFalse(self.bank.exists())

    def test_progress_does_not_require_recognized_product_type(self):
        data = episode()
        data['steps'][1]['state']['products'] = {'A': 'Unrecognized title'}
        data['steps'][2]['state']['content_text'] = 'Cotton fabric\nPrice: $20'
        selected = copy.deepcopy(data['steps'][2])
        selected['action'] = 'click[red]'
        data['steps'][2]['state']['options'] = {'size': 'small'}
        data['steps'].insert(3, selected)
        task = TaskSpec.from_dict(TASK, INSTRUCTION)
        records = compile_episode(data, json.dumps(data).encode(), task)
        self.assertTrue(records)
        self.assertTrue(any('option' in r['resolved_kinds'] for r in records))
        self.assertFalse(any('product' in r['resolved_kinds'] for r in records))

    def test_success_without_parsed_constraints_still_archives_full_episode(self):
        data = episode()
        data['task_spec'] = None
        receipt = append_success(self.bank, data)
        self.assertEqual(receipt['added_episodes'], 1)
        self.assertEqual(receipt['added_segments'], 0)
        self.assertTrue((self.bank.parent / self.read()['sources'][0]['archive']).exists())

    def test_source_bytes_must_match_episode(self):
        with self.assertRaisesRegex(ValueError, 'do not match'):
            append_success(self.bank, episode(), b'{}')

    def test_seeding_does_not_modify_frozen_input(self):
        append_success(self.bank, episode())
        before = self.bank.read_bytes()
        target = self.bank.with_name('live.json')
        append_success(target, episode('fixed_11'), seed_memory=self.bank)
        self.assertEqual(self.bank.read_bytes(), before)
        self.assertEqual(len(json.loads(target.read_bytes())['sources']), 2)

    def test_threads_merge_without_lost_updates_or_duplicates(self):
        jobs = [(self.bank, 'fixed_' + str(i)) for i in range(10, 16)] * 2
        with ThreadPoolExecutor(max_workers=6) as pool:
            receipts = list(pool.map(append_worker, jobs))
        self.assertEqual(sum(r['added_episodes'] for r in receipts), 6)
        self.assertEqual(len(self.read()['sources']), 6)
        MemoryStore.load(self.bank)

    def test_processes_merge_without_lost_updates(self):
        jobs = [(self.bank, 'fixed_' + str(i)) for i in range(20, 24)] * 2
        with ProcessPoolExecutor(max_workers=3) as pool:
            receipts = list(pool.map(append_worker, jobs))
        self.assertEqual(sum(r['added_episodes'] for r in receipts), 4)
        self.assertEqual(len(self.read()['sources']), 4)
        MemoryStore.load(self.bank)

    def test_failed_replace_keeps_valid_bank_and_retry_can_finish(self):
        append_success(self.bank, episode())
        before = self.bank.read_bytes()
        from build_success_memory import os
        replace = os.replace

        def fail_bank(source, target):
            if Path(target).resolve() == self.bank.resolve():
                raise OSError('simulated disk failure')
            return replace(source, target)

        with patch('build_success_memory.os.replace', side_effect=fail_bank):
            with self.assertRaises(OSError):
                append_success(self.bank, episode('fixed_11'))
        self.assertEqual(self.bank.read_bytes(), before)
        self.assertEqual(append_success(self.bank, episode('fixed_11'))['added_episodes'], 1)
        self.assertFalse(list(self.bank.parent.rglob('*.tmp')))

    def test_corrupt_bank_is_not_overwritten(self):
        self.bank.write_bytes(b'broken json')
        with self.assertRaises(ValueError):
            append_success(self.bank, episode())
        self.assertEqual(self.bank.read_bytes(), b'broken json')

    def test_atomic_replace_retries_transient_windows_sharing_error(self):
        from build_success_memory import os
        replace = os.replace
        error = PermissionError('temporary sharing violation')
        error.winerror = 32
        attempts = []

        def initially_busy(source, target):
            attempts.append(target)
            if len(attempts) == 1:
                raise error
            return replace(source, target)

        with patch('build_success_memory.os.replace', side_effect=initially_busy):
            atomic_write(self.bank, b'{}')
        self.assertEqual(self.bank.read_bytes(), b'{}')
        self.assertEqual(len(attempts), 2)

    def run_fixture(self, **overrides):
        parts = demo_components()
        # Exercise the production persistence branch against a temporary bank.
        # These local transport fixtures never enter the actual project memory.
        parts.update(synthetic=False, client=ScriptedClient([
            'search[cotton shirt]', 'click[DEMO01]', 'click[red]', 'click[small]', 'click[Buy Now]']))
        parts.update(overrides)
        return run_episode('fixed_0', self.bank.parent / 'run', memory_output=self.bank,
                           max_steps=10, quiet=True, **parts)

    def test_runner_automatically_writes_full_score_and_records_receipt(self):
        result = self.run_fixture()
        self.assertTrue(result['full_success'])
        self.assertEqual(result['memory_write']['status'], 'written')
        self.assertEqual(len(self.read()['sources']), 1)
        saved = json.loads((self.bank.parent / 'run/fixed_0.json').read_bytes())
        self.assertEqual(saved['memory_write'], result['memory_write'])
        self.assertEqual(result['budget']['calls'], 5)

    def test_runner_skips_synthetic_and_disabled_writes(self):
        result = self.run_fixture(synthetic=True)
        self.assertEqual(result['memory_write']['status'], 'skipped_synthetic')
        self.assertFalse(self.bank.exists())
        result = self.run_fixture(auto_memory=False, overwrite=True)
        self.assertEqual(result['memory_write']['status'], 'disabled')
        self.assertFalse(self.bank.exists())

    def test_runner_skips_partial_scores(self):
        parts = demo_components()
        base_step = parts['env'].step

        def partial_step(session, action):
            observation, reward, done = base_step(session, action)
            return observation, 0.5 if done else reward, done

        parts['env'].step = partial_step
        result = self.run_fixture(env=parts['env'])
        self.assertEqual(result['reward'], 0.5)
        self.assertEqual(result['memory_write']['status'], 'not_full_success')
        self.assertFalse(self.bank.exists())

    def test_persistence_failure_preserves_purchase_result_and_reports_error(self):
        self.bank.write_bytes(b'broken json')
        result = self.run_fixture()
        self.assertTrue(result['done'])
        self.assertEqual(result['termination'], 'completed')
        self.assertEqual(result['memory_write']['status'], 'error')
        self.assertTrue((self.bank.parent / 'run/fixed_0.json').exists())

    def test_runner_loads_live_default_and_refreshes_between_episodes(self):
        append_success(self.bank, episode())
        stale = MemoryStore.load(self.bank)
        append_success(self.bank, episode('fixed_11'))
        current_digest = MemoryStore.load(self.bank).digest
        result = self.run_fixture(memory=stale, synthetic=True)
        self.assertEqual(result['memory_sha256'], current_digest)
        result = self.run_fixture(memory=None, synthetic=True, overwrite=True)
        self.assertEqual(result['memory_sha256'], current_digest)

    def test_eval_memories_are_retrievable_but_same_session_is_excluded(self):
        append_success(self.bank, episode())
        store = MemoryStore.load(self.bank)
        task = TaskSpec.from_dict(TASK, INSTRUCTION)
        progress = SemanticTracker(task).observe(episode()['steps'][0]['state'], 0)
        diagnosis = {'mechanism': 'stagnation'}
        self.assertTrue(store.retrieve(task, progress, diagnosis, session='fixed_11'))
        self.assertFalse(store.retrieve(task, progress, diagnosis, session='fixed_10'))


if __name__ == '__main__':
    unittest.main()
