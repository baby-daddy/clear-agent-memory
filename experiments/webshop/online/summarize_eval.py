"""Summarize exactly the requested sessions, including missing/error episodes."""
import argparse
import json
from pathlib import Path


def summarize(out_dir, start, count):
    rows = []
    for i in range(start, start + count):
        path = out_dir / f'fixed_{i}.json'
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            if data.get('session') != f'fixed_{i}':
                raise ValueError('Session mismatch')
            rows.append({k: data.get(k) for k in ('session', 'mode', 'synthetic', 'model', 'reward', 'full_success',
                                                  'termination', 'num_actions', 'metrics', 'budget', 'memory_sha256')})
        except (OSError, ValueError) as exc:
            rows.append({'session': f'fixed_{i}', 'termination': 'missing_or_corrupt', 'error': str(exc),
                         'reward': 0.0, 'full_success': False})
    result = {'requested_start': start, 'requested_count': count,
              'completed': sum(r['termination'] == 'completed' for r in rows),
              'errors_or_missing': sum(r['termination'] in {'error', 'missing_or_corrupt'} for r in rows),
              'mean_reward': sum(r.get('reward', 0) or 0 for r in rows) / count if count else None,
              'full_success_rate': sum(bool(r.get('full_success')) for r in rows) / count if count else None,
              'synthetic': any(r.get('synthetic') for r in rows), 'episodes': rows,
              'estimated_token_calls': sum((r.get('budget') or {}).get('estimated_calls', 0) for r in rows),
              'total_charged_tokens': sum((r.get('budget') or {}).get('charged_tokens', 0) for r in rows)}
    (out_dir / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 0:
        parser.error('start/count must be nonnegative')
    print(json.dumps(summarize(args.out_dir, args.start, args.count), ensure_ascii=False))
