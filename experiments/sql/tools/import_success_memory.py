"""Import completed full-score answers; safe to repeat without duplicates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sql_memory import SQLMemoryDB, learn_episode


def import_episodes(destination, episode_dir, bootstrap=None):
    memory = SQLMemoryDB(destination)
    initial_count = len(memory)
    seeded = 0
    if bootstrap:
        for item in SQLMemoryDB(bootstrap, read_only=True).snapshot():
            seeded += int(memory.append(item))
    imported, skipped, errors = [], [], []
    for path in sorted(Path(episode_dir).glob('*.json')):
        episode = json.loads(path.read_text(encoding='utf-8'))
        outcome = learn_episode(memory, episode, source=path.name)
        if outcome['error']:
            errors.append({'task_id': episode.get('task_id'), **outcome})
        elif outcome['saved']:
            imported.append(episode['task_id'])
        else:
            skipped.append({'task_id': episode.get('task_id'), 'reason': outcome['reason']})
    result = dict(path=str(memory.path), before=initial_count, seeded=seeded,
                  imported_task_ids=imported, skipped=skipped, errors=errors, after=len(memory))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory', type=Path, required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--bootstrap', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = import_episodes(args.memory, args.episodes, args.bootstrap)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result['errors']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
