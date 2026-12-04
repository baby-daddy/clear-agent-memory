"""Persist completed full-score episodes and extract bounded, evidenced memories."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from experience_recovery import MemoryStore
from semantic_progress import SemanticTracker, TaskSpec

DEFAULT_MEMORY = Path(__file__).resolve().parents[3] / 'results' / 'webshop' / 'memory' / 'success_memory.json'


def validate_success(data):
    steps = data.get('steps', [])
    if not (data.get('done') is True and data.get('reward') == 1.0 and steps
            and steps[-1].get('done') is True and steps[-1].get('reward') == 1.0
            and not steps[-1].get('invalid')
            and steps[-1].get('action') == 'click[Buy Now]'):
        raise ValueError('Only complete, full-success trajectories can enter memory')


def compile_episode(data, source_bytes, task, max_length=3):
    validate_success(data)
    steps = data.get('steps', [])
    tracker, snapshots, records = SemanticTracker(task), [], []
    for i, step in enumerate(steps):
        state = step.get('state', {})
        if 'content_text' not in state:
            # Old runner logs contain observation but omit parsed product content.
            # Require enriched traces rather than treating all visible option labels as facts.
            raise ValueError('Source needs new runner state.content_text; legacy logs must be re-collected')
        snapshots.append(tracker.observe(state, i, step.get('invalid', False)))
    digest = hashlib.sha256(source_bytes).hexdigest()
    for end in range(1, len(steps) - 1):
        after = snapshots[end]
        # Product-type matching can suppress useful=True even when an option or
        # attribute has real evidence. Resolve individual constraints below.
        if steps[end].get('invalid'):
            continue
        for length in range(1, min(max_length, end) + 1):
            start = end - length + 1
            before = snapshots[start - 1]
            segment = steps[start:end + 1]
            if any(s.get('invalid') or s['action'].startswith('think[') for s in segment):
                continue
            resolved = set(after.gained) | {e['constraint'] for e in after.new_evidence}
            resolved &= set(before.unresolved)
            if not resolved:
                continue
            mechanisms = ['stagnation', 'semantic_cycle']
            if before.page in {'item', 'item_sub'}:
                mechanisms += ['missing_precondition', 'invalid_action']
            if before.asin != after.asin:
                mechanisms.append('wrong_object')
            rid = hashlib.sha256(f'{digest}:{start}:{end}'.encode()).hexdigest()[:20]
            records.append({
                'id': rid, 'source_session': data['session'], 'source_sha256': digest,
                'split': data.get('split', 'eval'), 'synthetic': bool(data.get('synthetic')),
                'reward': 1.0, 'terminal_verified': True,
                'instruction': task.instruction, 'subgoal': before.subgoal,
                'start_page': before.page, 'mechanisms': mechanisms,
                'resolved_kinds': sorted({c.kind for c in task.constraints if c.id in resolved}),
                'resolved_constraints': sorted(resolved),
                'before': {'page': before.page, 'facts': before.current, 'missing': before.unresolved},
                'after': {'page': after.page, 'facts': after.current},
                'constraints': [c.__dict__ for c in task.constraints],
                'segment': [{'source_step': start + j, 'action': s['action'],
                             'observation': s['observation'][:1800],
                             'facts': snapshots[start + j].current,
                             'evidence_constraints': [e['constraint'] for e in snapshots[start + j].new_evidence],
                             'state': {'page': s['state']['page_type'], 'options': s['state'].get('options', {})}}
                            for j, s in enumerate(segment)],
            })
    return records


def atomic_write(path, raw):
    """Publish complete bytes on the same filesystem; readers never see half JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as temp:
            name = temp.name
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
        for attempt in range(5):
            try:
                os.replace(name, path)
                break
            except PermissionError as exc:
                # Windows readers/antivirus may briefly deny replacement.
                if getattr(exc, 'winerror', None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


@contextmanager
def memory_lock(path, timeout=15):
    """OS locks protect read/merge/replace across threads and worker processes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + '.lock').open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if not handle.tell():
                handle.write(b'\0')
                handle.flush()
        else:
            import fcntl
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == 'nt':
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for success memory lock')
                time.sleep(0.05)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def append_success(path, data, source_bytes=None, source_path='', seed_memory=None, task_spec=None):
    """Archive a real success and atomically merge it once, preserving its split.

    The full trajectory is retained even when no grounded recovery segment can
    be extracted (for example baseline runs without parsed constraints).
    """
    validate_success(data)
    if data.get('synthetic') or data.get('split') not in {'train', 'eval'}:
        raise ValueError('Memory requires a real episode with its original train/eval split')
    instruction = data['steps'][0]['state']['instruction']
    spec = data.get('task_spec') or task_spec
    task = TaskSpec.from_dict(spec, instruction) if spec else TaskSpec(instruction, [])
    raw = source_bytes if source_bytes is not None else json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8')
    if json.loads(raw) != data:
        raise ValueError('Source bytes do not match the supplied episode')
    digest = hashlib.sha256(raw).hexdigest()
    # Ignore formatting, elapsed time and write receipts when deduplicating a rerun
    # of the same import. Different successful trajectories remain distinct.
    identity = {key: data.get(key) for key in ('session', 'split', 'synthetic', 'steps')}
    identity['task_spec'] = spec
    episode_id = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    records = compile_episode(data, raw, task) if spec else []
    path = Path(path).resolve()
    with memory_lock(path):
        existing = path if path.exists() else Path(seed_memory) if seed_memory else None
        bank = json.loads(existing.read_bytes()) if existing else {'schema_version': 1, 'records': [], 'sources': []}
        if bank.get('schema_version') != 1:
            raise ValueError('Unsupported memory schema')
        MemoryStore(bank['records'])
        sources = bank.setdefault('sources', [])
        if any(s.get('episode_id') == episode_id or s.get('sha256') == digest for s in sources):
            if not path.exists():
                atomic_write(path, json.dumps(bank, ensure_ascii=False, indent=2).encode('utf-8'))
            return {'status': 'duplicate', 'path': str(path), 'added_episodes': 0,
                    'added_segments': 0, 'total_segments': len(bank['records']), 'episode_id': episode_id}
        archive = path.parent / (path.stem + '_episodes') / (digest + '.json')
        if archive.exists():
            if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                raise ValueError('Archived source hash mismatch')
        else:
            atomic_write(archive, raw)
        known = {r['id'] for r in bank['records']}
        added = [r for r in records if r['id'] not in known]
        bank['records'].extend(added)
        sources.append({'episode_id': episode_id, 'session': data['session'], 'split': data['split'],
                        'reward': 1.0, 'terminal_verified': True, 'sha256': digest,
                        'file': str(source_path), 'archive': archive.relative_to(path.parent).as_posix(),
                        'segments': len(records)})
        MemoryStore(bank['records'])
        atomic_write(path, json.dumps(bank, ensure_ascii=False, indent=2).encode('utf-8'))
        return {'status': 'written', 'path': str(path), 'added_episodes': 1,
                'added_segments': len(added), 'total_segments': len(bank['records']), 'episode_id': episode_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--train-dir', type=Path, help='Import train-only trajectories')
    source.add_argument('--episodes-dir', type=Path, help='Import successful train/eval trajectories with original labels')
    parser.add_argument('--task-specs', type=Path, help='JSON mapping session -> task spec, needed for baseline traces')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed-memory', type=Path, help='Seed a new bank from an existing memory file')
    args = parser.parse_args()
    specs = json.loads(args.task_specs.read_text(encoding='utf-8')) if args.task_specs else {}
    added_episodes, added_segments, duplicates, rejected = 0, 0, 0, []
    for path in sorted((args.train_dir or args.episodes_dir).glob('fixed_*.json')):
        try:
            raw = path.read_bytes()
            data = json.loads(raw)
            if args.train_dir and data.get('split') != 'train':
                raise ValueError('--train-dir requires split=train')
            receipt = append_success(args.out, data, raw, str(path.resolve()), args.seed_memory,
                                     specs.get(data.get('session')))
            added_episodes += receipt['added_episodes']
            added_segments += receipt['added_segments']
            duplicates += receipt['status'] == 'duplicate'
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append({'file': path.name, 'reason': str(exc)})
    print(json.dumps({'added_episodes': added_episodes, 'added_segments': added_segments,
                      'duplicates': duplicates, 'rejected': rejected, 'out': str(args.out)}, ensure_ascii=False))
    if not added_episodes and not duplicates:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
