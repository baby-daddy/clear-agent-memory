"""Per-run success, score and cost accounting."""
import csv
import json
import re
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def summarize(results, population):
    valid = [r for r in results if r['status'] == 'completed']
    n = len(valid)
    return {'planned_tasks': population, 'completed_tasks': n,
            'error_tasks': len(results) - n, 'complete': n == population,
            'successes': sum(r['success'] for r in valid),
            'success_rate': sum(r['success'] for r in valid) / n if n else None,
            'average_reward': sum(r['reward'] for r in valid) / n if n else None,
            'avg_api_calls': sum(r['api_calls'] for r in valid) / n if n else None,
            'avg_input_tokens': sum(r['input_tokens'] for r in valid) / n if n else None,
            'avg_output_tokens': sum(r['output_tokens'] for r in valid) / n if n else None,
            'avg_total_tokens': sum(r['total_tokens'] for r in valid) / n if n else None,
            'avg_seconds': sum(r['elapsed_seconds'] for r in valid) / n if n else None,
            'avg_turns': sum(r['turns'] for r in valid) / n if n else None,
            'responses_missing_usage': sum(r['responses_missing_usage'] for r in valid),
            'api_retry_calls': sum(r['api_retry_calls'] for r in valid)}


def write_task_csv(path, results, protocol, run_id):
    """Write the common task-level schema used by the cross-environment analysis."""
    model = protocol['model']
    for paper_name in ('Qwen3-max', 'GPT-5-mini'):
        if re.fullmatch(re.escape(paper_name) + r'(?:-\d{4}-\d{2}-\d{2})?', model, flags=re.I):
            model = paper_name
            break
    fields = ('environment', 'model', 'method', 'shots', 'run', 'task_id', 'task_type',
              'success', 'reward', 'api_calls', 'tokens', 'elapsed_seconds', 'steps_or_turns')
    with path.open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for task in results:
            writer.writerow({
                'environment': 'InterCodeSQL', 'model': model,
                'method': {'react': 'ReAct', 'clear': 'CLEAR'}[protocol['method']],
                'shots': protocol['shots'], 'run': run_id, 'task_id': task['task_id'],
                'task_type': '', 'success': task['success'], 'reward': task['reward'],
                'api_calls': task['api_calls'],
                'tokens': '' if task['responses_missing_usage'] else task['total_tokens'],
                'elapsed_seconds': task['elapsed_seconds'], 'steps_or_turns': task['turns'],
            })
