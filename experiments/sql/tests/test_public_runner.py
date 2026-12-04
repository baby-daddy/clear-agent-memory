"""Offline regression checks for the public execution and model-selection paths."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

import clear
import react
from policy import MeasuredPolicy, ModelMismatch
from run import load_demonstrations
from sql_memory import SQLMemoryDB


class PublicRunnerTests(unittest.TestCase):
    def test_requested_and_reported_model_must_match(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'OPENAI_API_KEY': 'unused'}, clear=True):
            for policy_class in (MeasuredPolicy, clear.FullPolicy):
                for name in ('qwen3-max', 'gpt-5-mini'):
                    policy = policy_class(name, Path(directory) / 'calls.jsonl')
                    body = {'model': name + '-2026-01-23', 'choices': [{'message': {'content': 'submit'}}]}
                    response = Mock(status_code=200)
                    response.json.return_value = body
                    with patch('policy.requests.post', return_value=response) as post:
                        self.assertIn('submit', policy.next('example', 1))
                        self.assertEqual(post.call_args.kwargs['json']['model'], name)
                        self.assertEqual(policy.calls[-1]['response_model'], body['model'])
                    body['model'] = 'different-backbone'
                    with patch('policy.requests.post', return_value=response) as post:
                        with self.assertRaises(ModelMismatch):
                            policy.next('example', 2)
                        self.assertEqual(post.call_count, 1)
            self.assertNotIn('unused', (Path(directory) / 'calls.jsonl').read_text())

    def test_three_examples_replace_the_single_demo_in_both_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = sqlite3.connect(root / 'town.sqlite')
            db.execute('CREATE TABLE residents(name TEXT)')
            db.execute("INSERT INTO residents VALUES ('Ada')")
            db.commit()
            db.close()
            data = root / 'tasks.json'
            data.write_text(json.dumps([{'query': 'List name from residents.', 'db': 'town',
                                         'gold': 'SELECT name FROM residents'}]))
            examples = ['TRAINING-1', 'TRAINING-2', 'TRAINING-3']
            file = root / 'examples.json'
            file.write_text(json.dumps(examples))
            for mode, actor in [('react', react), ('clear', clear)]:
                demos = load_demonstrations(mode, 'paper-settings', file)
                policy = Mock(model='offline', calls=[])
                first = 'execute' if mode == 'react' else 'answer'
                policy.next.side_effect = [f'{first}[SELECT name FROM residents]', 'submit']
                args = (0, 1, root / mode)
                if mode == 'clear':
                    args += (SQLMemoryDB(root / 'empty.jsonl', read_only=True),)
                result = actor.run_episode(*args, policy=policy, data_path=data, sqlite_root=root,
                                           max_turns=15, demonstrations=demos)
                self.assertEqual(result['model'], 'offline')
                self.assertEqual(result['turns'], 2)
                self.assertEqual(result['success'], 1)
                prompt = policy.next.call_args_list[0].args[0]
                for example in examples:
                    self.assertIn(example, prompt)
                self.assertNotIn('What are the names and grades', prompt)
                self.assertNotIn('Question: List the names of players', prompt)

    def test_paper_settings_require_three_fixed_demonstrations(self):
        with self.assertRaisesRegex(ValueError, 'three'):
            load_demonstrations('clear', 'paper-settings', None)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'examples.json'
            file.write_text(json.dumps(['one']))
            with self.assertRaisesRegex(ValueError, 'three'):
                load_demonstrations('react', 'paper-settings', file)
