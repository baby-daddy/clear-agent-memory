"""Run the fixed Spider sample with one SQL agent, model, and prompt protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import clear
import react
from policy import MeasuredPolicy, sampling_temperature
from react_prompt import REACT_SQL_DEMO
from results import summarize, write_json, write_task_csv
from sql_answer_flow import CLEAR_EXAMPLE
from sql_memory import SQLMemoryDB
from sqlite_sql.column_alignment import SCORING_VERSION

BASE = Path(__file__).resolve().parent
MANIFEST = BASE / 'configs' / 'spider_200_seed42.json'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_demonstrations(method, protocol, path):
    if protocol == 'adapter':
        if path is not None:
            raise ValueError('--demonstrations is only used with --protocol paper-settings')
        return REACT_SQL_DEMO if method == 'react' else CLEAR_EXAMPLE
    if path is None:
        raise ValueError('The three fixed training demonstrations must be supplied with --demonstrations')
    examples = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(examples, list) or len(examples) != 3 or any(
        not isinstance(example, str) or not example.strip() for example in examples
    ):
        raise ValueError('Expected a JSON array of three non-empty demonstration strings')
    return '\n' + '\n\n'.join(examples) + '\n'


def evaluate(args):
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if sha256(args.dataset) != manifest['dataset_sha256']:
        raise ValueError('Dataset hash differs from the release used for the fixed row indices')
    selected = manifest['task_indices']
    if args.limit is not None:
        if not 1 <= args.limit <= len(selected):
            raise ValueError(f'--limit must be between 1 and {len(selected)}')
        selected = selected[:args.limit]
    records = json.loads(args.dataset.read_text(encoding='utf-8'))
    database_ids = sorted({records[i]['db'] for i in selected})
    database_hashes = {name: sha256(args.databases / (name + '.sqlite')) for name in database_ids}
    demos = load_demonstrations(args.method, args.protocol, args.demonstrations)
    model = (args.model or os.getenv('OPENAI_MODEL') or '').strip()
    if not model or not os.getenv('OPENAI_API_KEY'):
        raise ValueError('Set OPENAI_API_KEY and set OPENAI_MODEL or pass --model')
    if int(os.getenv('OPENAI_MAX_TOKENS', '8192')) < 1:
        raise ValueError('OPENAI_MAX_TOKENS must be a positive integer')
    memory_content = None
    if args.method == 'clear':
        if args.memory is None:
            raise ValueError('CLEAR requires --memory pointing to a frozen training-only JSONL file')
        memory_content = args.memory.read_bytes()
        items = [json.loads(line) for line in memory_content.decode('utf-8').splitlines() if line.strip()]
        if not items or not all(isinstance(m, dict) and m.get('success') == 1 and m.get('query') and m.get('successful_sql') for m in items):
            raise ValueError('Training memory must contain full-score entries with query and successful_sql')
        eval_queries = {records[i]['query'].strip().casefold() for i in manifest['task_indices']}
        if any(m['query'].strip().casefold() in eval_queries for m in items):
            raise ValueError('Training memory contains a question in the fixed evaluation sample')
    elif args.memory is not None:
        raise ValueError('ReAct does not consume a memory file')

    # Each repeat gets a fresh directory so failed or partial runs cannot mix with a new run.
    args.output.mkdir(parents=True, exist_ok=False)
    episode_dir = args.output / 'episodes'
    episode_dir.mkdir()
    bank = None
    online_learning = args.method == 'clear' and args.protocol == 'paper-settings'
    if memory_content is not None:
        seed_path = args.output / 'memory_initial.jsonl'
        seed_path.write_bytes(memory_content)
        bank_path = seed_path
        if online_learning:
            bank_path = args.output / 'memory_online.jsonl'
            bank_path.write_bytes(memory_content)
        bank = SQLMemoryDB(bank_path, read_only=not online_learning)
    turns = 15 if args.protocol == 'paper-settings' else 10
    policy_type = clear.FullPolicy if args.method == 'clear' else MeasuredPolicy
    protocol = {
        'method': args.method, 'profile': args.protocol, 'model': model, 'task_indices': selected,
        'temperature': sampling_temperature(model), 'max_turns': turns, 'shots': 3 if args.protocol == 'paper-settings' else 1,
        'demonstrations_sha256': hashlib.sha256(demos.encode()).hexdigest(),
        'memory_sha256': hashlib.sha256(memory_content).hexdigest() if bank is not None else None,
        'memory_test_learning': online_learning, 'dataset_sha256': manifest['dataset_sha256'],
        'database_sha256': database_hashes, 'scoring': SCORING_VERSION,
        'max_output_tokens': int(os.getenv('OPENAI_MAX_TOKENS', '8192')),
        'source_sha256': {
            path.relative_to(BASE).as_posix(): sha256(path)
            for pattern in ('*.py', 'tools/*.py', 'sqlite_sql/*.py') for path in sorted(BASE.glob(pattern))
        },
    }
    write_json(args.output / 'protocol.json', protocol)
    results = []
    for order, task_id in enumerate(selected, 1):
        policy = policy_type(model, episode_dir / f'{task_id:04d}.calls.jsonl')
        inputs = dict(policy=policy, data_path=args.dataset, sqlite_root=args.databases,
                      max_turns=turns, demonstrations=demos)
        if bank is None:
            result = react.run_episode(task_id, order, args.output, **inputs)
        else:
            result = clear.run_episode(task_id, order, args.output, bank, learn_memory=online_learning, **inputs)
        if (result.get('memory_learning') or {}).get('error'):
            raise RuntimeError(f'Task {task_id} could not commit its successful episode to the run memory')
        results.append(result)
        summary = summarize(results, len(selected))
        write_json(args.output / 'summary.json', summary)
        if result['status'] != 'completed':
            raise RuntimeError(f'Task {task_id} stopped: {result["error"]}')
    write_task_csv(args.output / 'tasks.csv', results, protocol, args.output.resolve().name)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('react', 'clear'), required=True)
    parser.add_argument('--protocol', choices=('adapter', 'paper-settings'), default='adapter')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--databases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New run directory')
    parser.add_argument('--model', help='Defaults to OPENAI_MODEL')
    parser.add_argument('--limit', type=int, help='Use only the first N fixed task IDs for a smoke run')
    parser.add_argument('--demonstrations', type=Path, help='JSON array with three fixed demonstration strings')
    parser.add_argument('--memory', type=Path, help='Frozen training-only memory for CLEAR')
    args = parser.parse_args()
    try:
        evaluate(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
