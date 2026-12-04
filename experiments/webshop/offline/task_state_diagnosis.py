"""Add a task-state repetition fallback to the previous frozen diagnosis.

The existing first-verification evidence gate is supplied in recorded progress.
Only an otherwise uncertain, no-progress, sufficiently observed window can be
promoted. Identity is product + selected configuration + task fact statuses.
For this key only, unknown and unverifiable both mean no observed fact. Original
states, evidence, facts, credits, configurations and scheduling are not edited.

The last three original interactions must contain at least two valid physical
operations on the same nonempty product; at least two outcomes, including the
last physical operation, must repeat a strictly earlier task-state key. Valid
progress and unresolved execution errors retain the original priority.
"""
from dataclasses import replace
import json

from stall_diagnosis import diagnose as previous_diagnose, _prepare


def _task_key(prepared, original):
    if not prepared['asin'] or not prepared['current']:
        return None
    state = original.get('state', {})
    if state.get('page_type') not in {'item', 'item_sub'}:
        return None
    # Keep the actual selected configuration, not historical selected values.
    options = state.get('options', {})
    statuses = {constraint: ('unobserved' if status in {'unknown', 'unverifiable'} else status)
                for constraint, status in prepared['current'].items()}
    return json.dumps([prepared['asin'], sorted(options.items()), sorted(statuses.items())],
                      ensure_ascii=False, sort_keys=True)


def diagnose(history, window=3):
    baseline = previous_diagnose(history, window=window)
    # Preserve all prior diagnoses. No blanket uncertain-to-stall conversion.
    if baseline.label != 'uncertain' or baseline.reason != 'no_positive_evidence_of_stall_or_progress':
        return baseline
    prepared = _prepare(history)
    originals = {row['step']: row for row in history}
    interactions = [row for row in prepared if not row['reset']]
    tail = interactions[-window:]
    physical = [row for row in tail if row['physical'] and not row['invalid']]
    if (len(tail) != 3 or len(physical) < 2 or any(row['credit'] for row in tail)
            or any(not row['progress_available'] for row in physical)
            or len({row['asin'] for row in physical}) != 1 or not physical[0]['asin']):
        return baseline
    known = {}
    records = {}
    for row in prepared:
        key = _task_key(row, originals[row['step']])
        prior_step = known.get(key) if key is not None else None
        records[row['step']] = {'key': key, 'prior_step': prior_step}
        if key is not None and not row['invalid'] and (row['physical'] or row['reset']):
            known.setdefault(key, row['step'])
    repeated = [row for row in physical if records[row['step']]['prior_step'] is not None]
    if len(repeated) < 2 or records[physical[-1]['step']]['prior_step'] is None:
        return baseline
    evidence = sorted({number for row in repeated
                       for number in (row['step'], records[row['step']]['prior_step'])})
    flags = {**baseline.pattern_flags, 'task_state_repetition': True,
             'task_state_repeated_steps': [row['step'] for row in repeated],
             'task_state_prior_steps': {str(row['step']): records[row['step']]['prior_step'] for row in repeated},
             'unknown_unverifiable_collapsed_for_key_only': True}
    return replace(baseline, label='implicit_stall',
                   reason='repeated_known_task_evidence_states_without_progress',
                   evidence_steps=evidence, pattern_flags=flags)
