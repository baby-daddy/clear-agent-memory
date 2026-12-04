"""Diagnose a visible prefix independently of recovery eligibility and resources.

Only the last three original interactions are the target window.  Earlier
observations establish whether states, operations and violations were already
known.  A window with genuine progress is not overwritten by a shorter suffix
of repeated actions.  This module performs no model or environment calls.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json


@dataclass(frozen=True)
class StallDiagnosis:
    label: str
    reason: str
    evidence_steps: list[int]
    window_steps: list[int]
    endpoint_step: int | None
    pattern_flags: dict
    uses_future: bool = False

    def to_dict(self):
        return asdict(self)


def _get(value, name, default=None):
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _text(value):
    return ' '.join(str(value or '').split())


def _reset(action):
    return action == 'reset' or action.startswith('reset[')


def _think(action):
    return action.startswith('think[')


def _physical(record, progress, action):
    if record.get('step') == 0 or _reset(action) or _think(action):
        return False
    explicit = _get(progress, 'physical_action')
    if explicit is not None:
        return bool(explicit)
    return action.startswith(('search[', 'click[')) or (
        bool(action) and record.get('invalid') is True)


def _progress_credit(progress, invalid):
    if progress is None or invalid:
        return False
    authoritative = _get(progress, 'diagnosis_progress')
    if authoritative is not None:
        return bool(authoritative)
    # In particular, do not recreate useful from new_evidence: the evidence
    # guard may deliberately have retained facts while suppressing progress.
    return any(bool(_get(progress, name, False)) for name in (
        'useful', 'exploration', 'configuration_credit', 'verification_credit'))


def _prepare(history):
    observations = []
    previous_step = -1
    carried_observation = ''
    last_reset_index = -1
    for record in history:
        if not isinstance(record, Mapping):
            raise ValueError('Each history record must be a mapping')
        step, action = record.get('step'), record.get('action')
        if type(step) is not int or step < 0 or step <= previous_step:
            raise ValueError('History steps must be nonnegative, strictly increasing integers')
        if step == 0 and action is None:
            action = ''
        if not isinstance(action, str):
            raise ValueError('Every history record requires its visible action string')
        invalid = record.get('invalid', False)
        if type(invalid) is not bool:
            raise ValueError('Visible invalid flags must be booleans')
        state = record.get('state', {})
        if not isinstance(state, Mapping):
            raise ValueError('Visible state must be a mapping')
        progress = record.get('progress')
        # Also accept flattened exports of the same recorded progress fields.
        if progress is None and any(name in record for name in (
                'diagnosis_progress', 'useful', 'signature', 'current')):
            progress = record
        action = action.strip()
        initialization = step == 0
        if _reset(action) or initialization:
            carried_observation = ''
            last_reset_index = len(observations)
        visible = state.get('observation')
        if not isinstance(visible, str) or not visible:
            visible = (record.get('observation', '')
                       if not _think(action) and not invalid else carried_observation)
        visible = _text(visible)
        if not invalid and not _think(action):
            carried_observation = visible
        options = state.get('options', {})
        if not isinstance(options, Mapping):
            raise ValueError('Visible selected options must be a mapping')
        has_visible_state = bool(visible) or any(name in state for name in (
            'page_type', 'asin', 'query_string', 'options', 'subpage', 'page_num'))
        visible_key = json.dumps([
            state.get('page_type'), state.get('asin'), state.get('query_string'),
            state.get('page_num'), state.get('subpage'), dict(options), visible,
        ], sort_keys=True, ensure_ascii=False) if has_visible_state else None
        signature = _get(progress, 'signature')
        if signature is not None and not isinstance(signature, str):
            signature = json.dumps(signature, sort_keys=True, ensure_ascii=False)
        current = _get(progress, 'current', {})
        current = dict(current) if isinstance(current, Mapping) else {}
        suppressed = _get(progress, 'suppressed_progress_events', []) or []
        events = _get(progress, 'progress_events', []) or []
        has_suppressed = bool(suppressed) or any(
            isinstance(event, Mapping)
            and event.get('kind') == 'self_transition_progress_suppressed'
            for event in events)
        observations.append({
            'step': step, 'action': action, 'invalid': invalid,
            'reset': _reset(action) or initialization,
            'physical': _physical(record, progress, action),
            'credit': _progress_credit(progress, invalid) and not initialization,
            'progress_available': progress is not None,
            'signature': signature, 'visible_key': visible_key,
            'current': current, 'asin': state.get('asin', ''),
            'suppressed_progress': has_suppressed,
        })
        previous_step = step
    # A later reset is an episode boundary.  Keep that initial observation as
    # context, but do not let any reset occupy the target interaction window.
    return observations[last_reset_index:] if last_reset_index >= 0 else observations


def diagnose(history, window=3):
    """Return a four-class diagnosis of this supplied prefix's last 3 actions.

    ``history`` is an ordered sequence of visible step records with corresponding
    ``progress`` objects or dictionaries.  It must already end at the caller's
    frozen evaluation checkpoint; this function cannot infer a hidden target
    time from a longer trajectory.  It ignores reward and any label fields.

    The interface intentionally has no remaining budget, memory availability,
    active-repair, intervention cost, or future-trajectory parameters.
    """
    if type(window) is not int or window != 3:
        raise ValueError('The diagnosis target is fixed to 3 original interactions')
    if not isinstance(history, Sequence) or isinstance(history, (str, bytes)):
        raise ValueError('History must be an ordered sequence, not text or a generator')
    observations = _prepare(history)
    interactions = [row for row in observations if not row['reset']]
    tail = interactions[-window:]
    tail_steps = [row['step'] for row in tail]
    endpoint = observations[-1]['step'] if observations else None
    flags = {
        'window_complete': len(tail) == window,
        'target_is_original_interactions': True,
        'unknown_present': any('unknown' in row['current'].values() for row in tail),
        'has_admissible_progress': any(row['credit'] for row in tail),
        'suppressed_progress_present': any(row['suppressed_progress'] for row in tail),
        'unresolved_execution_error': False,
        'semantic_cycle': False,
        'repeated_known_noop': False,
        'observed_violation_persists': False,
        'physical_actions_in_window': sum(row['physical'] for row in tail),
    }

    def result(label, reason, evidence):
        return StallDiagnosis(label, reason, sorted(set(evidence)), tail_steps,
                              endpoint, dict(flags))

    if len(tail) != window:
        return result('uncertain', 'insufficient_original_interactions', tail_steps)

    pending_error = None
    known_signatures, known_visible, known_operations = set(), set(), set()
    previous_visible = None
    for row in observations:
        if row['invalid']:
            pending_error = row['step']
        elif row['physical']:
            # Valid thoughts do not resolve an execution rejection.  A valid
            # physical operation closes the rejected execution attempt, without
            # claiming that it solved every semantic task requirement.
            pending_error = None
        row['known_signature'] = bool(row['signature']) and row['signature'] in known_signatures
        row['known_visible'] = row['visible_key'] is not None and row['visible_key'] in known_visible
        row['known_noop'] = bool(
            row['physical'] and not row['invalid'] and row['visible_key'] is not None
            and previous_visible == row['visible_key']
            and (previous_visible, row['action']) in known_operations)
        if not row['invalid'] and (row['physical'] or row['reset']):
            if row['signature']:
                known_signatures.add(row['signature'])
            if row['visible_key'] is not None:
                known_visible.add(row['visible_key'])
            if row['physical']:
                known_operations.add((previous_visible, row['action']))
        if row['visible_key'] is not None:
            previous_visible = row['visible_key']

    flags['unresolved_execution_error'] = pending_error is not None
    physical = [row for row in tail if row['physical'] and not row['invalid']]
    last_physical = physical[-1] if physical else None
    repeated_semantic = [row['step'] for row in physical if row['known_signature']]
    repeated_noops = [row['step'] for row in physical if row['known_noop']]
    flags['semantic_cycle'] = bool(
        len(repeated_semantic) >= 2 and last_physical and last_physical['known_signature'])
    flags['repeated_known_noop'] = bool(
        len(repeated_noops) >= 2 and last_physical and last_physical['known_noop'])
    flags['repeated_semantic_steps'] = repeated_semantic
    flags['known_noop_steps'] = repeated_noops
    flags['progress_steps'] = [row['step'] for row in tail if row['credit']]
    flags['physical_progress_context_complete'] = all(
        row['progress_available'] for row in physical)

    before_tail = [row for row in observations if row['step'] < tail[0]['step']]
    baseline = before_tail[-1] if before_tail else None
    persistent = []
    if (baseline and baseline['asin'] and len(physical) >= 2
            and all(row['asin'] == baseline['asin'] and row['known_visible']
                    for row in physical)):
        persistent = [constraint for constraint, status in baseline['current'].items()
                      if status == 'violated' and all(
                          row['current'].get(constraint) == 'violated' for row in physical)]
    flags['observed_violation_persists'] = bool(persistent)
    flags['persistent_violation_ids'] = sorted(persistent)

    # Classification priority is fixed before evaluation.  In particular, a
    # valid first-step gain takes precedence over a repeated last-two suffix.
    if pending_error is not None:
        return result('explicit_failure', 'unresolved_execution_rejection',
                      [pending_error, tail[-1]['step']])
    if flags['has_admissible_progress']:
        return result('productive', 'admissible_progress_in_target_window', flags['progress_steps'])
    if len(physical) < 2:
        return result('uncertain', 'insufficient_physical_evidence_of_persistence', tail_steps)
    if not flags['physical_progress_context_complete']:
        return result('uncertain', 'missing_recorded_progress_context', tail_steps)
    if flags['repeated_known_noop']:
        return result('implicit_stall', 'repeated_known_operations_without_visible_change', repeated_noops)
    if flags['observed_violation_persists']:
        return result('implicit_stall', 'observed_violation_persists_on_known_states',
                      [baseline['step'], *[row['step'] for row in physical]])
    if flags['semantic_cycle']:
        return result('implicit_stall', 'repeated_known_semantic_states_without_progress', repeated_semantic)
    return result('uncertain', 'no_positive_evidence_of_stall_or_progress', tail_steps)
