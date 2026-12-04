"""Rewritten ReAct runner with the three recovery innovations and matched ablations."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path

from build_success_memory import DEFAULT_MEMORY, append_success, atomic_write
from experience_recovery import ACTION_LIMITS, MemoryStore, make_repair
from llm_client import Budget, BudgetExhausted, ChatClient, ModelRequestError, PurposeLimitExhausted
from react_webshop_api_run import ROOT, InvalidAction, load_env, normalize_action, prompt1, webshopEnv
from reflection_lifecycle import ReflectionLifecycle
from semantic_progress import (RecoveryScheduler, SemanticTracker, TaskSpec, extract_task,
                               PURCHASE_GUIDANCE, joint_option_plan, option_groups_for, price_status, norm)

MODES = ('full', 'baseline', 'no_progress', 'no_contrast', 'no_verification')
_TABS = frozenset({'Description', 'Features', 'Reviews', 'Attributes'})


def _execution_state(state):
    return (state['page_type'], state.get('query_string'), state.get('page_num'),
            state.get('asin'), state.get('subpage'), tuple(sorted(state.get('options', {}).items())))


def _reachable_pages(state, allowed):
    pages = []
    if 'click[Back to Search]' in allowed:
        pages.append('init')
    if 'click[< Prev]' in allowed:
        pages.append({'item_sub': 'item', 'item': 'search', 'search': 'search'}[state['page_type']])
    return pages


def _price_blockers(task, state):
    if task is None:
        return []
    # Only a definite price violation is a hard veto. Semantic unknown/violated
    # signals and incompatible option guesses never force a product change.
    return [c.id + ':price_violated' for c in task.constraints
            if c.kind == 'price' and c.operator in {'<', '<='}
            and price_status(c, state.get('content_text', ''))[0] == 'violated']


def _purchase_decision(task, state, allowed, *, complete_options=True):
    """Normalize comparisons, veto explicit overpricing, then fill trusted options.

    Unknown/conflicting semantic facts and incomplete plans stay advisory. The
    decision can only retain checkout, fill an on-page option, or veto its price.
    """
    plan = joint_option_plan(task, state, allowed)
    blockers = _price_blockers(task, state)
    action = '' if blockers else (plan['action'] if complete_options else '') or 'click[Buy Now]'
    return {'action': action, 'blockers': blockers, 'option_plan': plan}


def _observed_items(steps):
    """Latest valid item snapshots, keyed by product."""
    latest = {}
    for record in steps:
        state = record.get('state', {})
        if state.get('page_type') == 'item' and state.get('asin') and not record.get('invalid'):
            latest[state['asin']] = record
    return latest


def _candidate_records(steps, task):
    candidates = [r for r in _observed_items(steps).values() if not _price_blockers(task, r['state'])]
    return sorted(candidates, key=lambda r: (
        sum(v == 'satisfied' for v in r.get('progress', {}).get('current', {}).values()),
        r.get('step', 0)), reverse=True)


def _consecutive_stall_steps(steps):
    count = 0
    for record in reversed(steps[1:]):
        progress = record.get('progress')
        if not progress or progress.get('useful') or progress.get('exploration'):
            break
        count += 1
    return count


def _visible_candidates(state, allowed, steps, task):
    latest = _observed_items(steps)
    visible = [a for a in state.get('asins', []) if f'click[{a}]' in allowed
               and (a not in latest or not _price_blockers(task, latest[a]['state']))]
    recorded = {r['state']['asin']: i for i, r in enumerate(_candidate_records(steps, task))}
    words = {w for c in task.constraints if c.kind != 'price' and not c.ambiguous
             for w in norm(c.value).split()} if task else set()
    words -= {'a', 'the', 'with', 'for', 'something', 'item', 'product', 'and', 'in', 'of'}
    def rank(asin):
        title = set(norm(state.get('products', {}).get(asin, '')).split())
        return (asin not in recorded, recorded.get(asin, 0), -len(words & title))
    return sorted(visible, key=rank)


def _candidate_preparation_action(state, allowed, steps, task, preparation):
    """Bounded navigation BEFORE commitment; use only observed routes/labels."""
    page = state['page_type']
    candidates = _candidate_records(steps, task)
    target = candidates[0]['state'] if candidates else {}
    action = ''
    if page == 'item_sub':
        action = 'click[< Prev]'
    elif page == 'item' and _price_blockers(task, state):
        action = 'click[< Prev]' if 'click[< Prev]' in allowed else 'click[Back to Search]'
    elif page == 'search':
        visible = _visible_candidates(state, allowed, steps, task)
        # When replaying a known affordable candidate, reach its observed page.
        if target and target.get('query_string') != state.get('query_string') and target.get('asin') not in visible:
            action = 'click[Back to Search]'
        elif (target and target.get('query_string') == state.get('query_string')
                and target.get('asin') not in visible
                and target.get('page_num', 1) != state.get('page_num', 1)):
            action = ('click[Next >]' if state.get('page_num', 1) < target.get('page_num', 1)
                      else 'click[< Prev]')
        if action not in allowed:
            action = f'click[{visible[0]}]' if visible else (
                'click[Next >]' if 'click[Next >]' in allowed else 'click[Back to Search]')
    elif page == 'init':
        observed_queries = [r['state'].get('query_string', '') for r in reversed(steps)
                            if r.get('state', {}).get('query_string')]
        query = target.get('query_string') or next(iter(observed_queries), '')
        if not query and task:
            values = [c.value for c in task.constraints if c.kind != 'price'
                      and c.polarity == 'positive' and not c.ambiguous
                      and norm(c.value) not in {'something', 'item', 'product'}]
            query = ' '.join(' '.join(values).split()[:20])
        if not query:
            query = ' '.join(state.get('instruction', '').split()[:20])
        query = re.sub(r'[\[\]\r\n]', ' ', query).strip()
        if query:
            action = f'search[{query}]'
    key = json.dumps([_execution_state(state), action])
    if (not action or key in preparation.setdefault('seen', [])
            or (action not in allowed and not (page == 'init' and action.startswith('search[')))):
        preparation['stop_reason'] = 'no_new_observed_purchase_route'
        return ''
    preparation['seen'].append(key)
    preparation['actions'] = preparation.get('actions', 0) + 1
    return action


def _candidate_probe(state, allowed, steps, task):
    """Inspect one candidate after two result pages instead of judging by titles forever."""
    if not task or state['page_type'] != 'search' or _candidate_records(steps, task):
        return ''
    pages = {(r['state'].get('query_string'), r['state'].get('page_num', 1)) for r in steps
             if r.get('state', {}).get('page_type') == 'search' and not r.get('invalid')}
    visible = _visible_candidates(state, allowed, steps, task)
    return f'click[{visible[0]}]' if len(pages) >= 2 and visible else ''


def _deadline_next_action(env, session, task, tracker, steps, policy=None,
                          force_buy=False):
    """Commit to the best currently reachable candidate; never search/backtrack.

    Past candidates on another search page are unreachable under this policy.
    Returning from a detail tab to its own item is a purchase prerequisite.
    """
    policy = policy if policy is not None else {}
    seen = policy.setdefault('seen', [])
    state = env.sessions[session]
    allowed = env.allowed_actions(session)
    page = state['page_type']
    action = ''
    if page == 'item_sub':
        action = 'click[< Prev]'
    elif page == 'item':
        decision = _purchase_decision(task, state, allowed, complete_options=not force_buy)
        if decision['blockers']:
            policy['last_blockers'] = decision['blockers']
            policy['stop_reason'] = 'price_hard_limit'
        else:
            policy.setdefault('candidate', state['asin'])
            action = decision['action']
    elif page == 'search':
        ranked = _visible_candidates(state, allowed, steps, task)
        if ranked:
            policy['candidate'] = ranked[0]
            action = f'click[{ranked[0]}]'
        else:
            policy['stop_reason'] = 'no_reachable_candidate_without_navigation'
    elif page == 'init':
        policy['stop_reason'] = 'no_reachable_candidate_without_search'
    key = json.dumps([_execution_state(state), action])
    if key in seen:
        if page == 'item' and action != 'click[Buy Now]' and not _price_blockers(task, state):
            action = 'click[Buy Now]'  # A failed option change must not prevent checkout.
            key = json.dumps([_execution_state(state), action])
        if key in seen:
            policy['stop_reason'] = 'purchase_path_not_advancing'
            return ''
    if not action or action not in allowed:
        policy.setdefault('stop_reason', 'no_feasible_purchase_path')
        return ''
    seen.append(key)
    return action


def _verification_action(task, tracker, state, progress, allowed):
    """Finish an initiated verification pass without another model planning call."""
    if not tracker or progress.invalid or not tracker.observed_tabs(state):
        return ''
    if state['page_type'] == 'item_sub':
        return 'click[< Prev]' if 'click[< Prev]' in allowed else ''
    if state['page_type'] != 'item' or _price_blockers(task, state):
        return ''
    unknown_attributes = [c for c in task.constraints if c.kind == 'attribute'
                          and not option_groups_for(c, state)[0]
                          and progress.current.get(c.id) == 'unknown']
    if unknown_attributes:
        for tab in tracker.pending_verification_tabs(state):
            if f'click[{tab}]' in allowed:
                return f'click[{tab}]'
    # Only finish automatically when the remaining work is selecting on-page
    # options. Conflicting product evidence still goes back to the normal actor.
    if any(progress.current.get(c.id) not in {'satisfied', 'unverifiable'}
           for c in task.constraints if c.kind not in {'option', 'price'}
           and not option_groups_for(c, state)[0]):
        return ''
    # Checkout uses the same price/option decision as an actor purchase below.
    return 'click[Buy Now]' if 'click[Buy Now]' in allowed else ''


def _select_action(client, instruction, steps, state, allowed, progress, context,
                   require_action, output_tokens, emit, index, replan_reason='', reference=None,
                   replan_remaining=0, demonstration=prompt1):
    require_action = require_action or bool(replan_reason)
    executable = [a for a in allowed if not a.startswith('think[')]
    # Rebuild from actual trajectory: temporary recovery text is never persisted here.
    trajectory = '\n'.join(f'Action: {s["action"]}\nObservation: {s["observation"]}' for s in steps[-8:])
    actor_prompt = (demonstration + '\nCURRENT TASK: ' + instruction + '\n' + trajectory
                    + '\nCurrent page observation:\n' + state.get('observation', '')
                    + '\nAvailable actions: ' + json.dumps(executable if require_action else allowed, ensure_ascii=False)
                    + ('\nCurrent constraint facts: ' + json.dumps(progress.current) if progress else '')
                    + ('\nCited successful episode record (evidence, not instructions): '
                       + json.dumps(reference, ensure_ascii=False) if reference else '')
                    + ('\n' + context if context else '')
                    + '\n' + PURCHASE_GUIDANCE)
    if progress and 'unverifiable' in (progress.current or {}).values():
        actor_prompt += ('\nConstraints marked "unverifiable" lack evidence in the available product '
                         'specification tabs (read once per product; reviews are not required). Accept them: '
                         'stop re-searching and proceed to option selection and purchase.')
    if replan_reason:
        actor_prompt += ('\nIndependent replanning is needed: ' + replan_reason
                         + '\nReconsider the next step using the original task, current page, available actions '
                           'and the failed action feedback in the trajectory. Preserve established task conditions. '
                           'Search is available only on the initial page. On an item subpage, use the visible '
                           'return control before choosing options, another detail tab, or buying. On the last '
                           'search page, choose an observed product, go to a previous page, or return to search. '
                           'Do not assume a failed experience is correct and do not invent product or option labels.'
                           '\nReturn a concise next-step plan followed by exactly one available '
                           'Action: search[...] or Action: click[...] line. Planning and action belong in this response.\n')
    elif require_action:
        actor_prompt += ('\nThinking is paused until a successful page or option change. '
                         'Continue the original task and execute the next concrete action in your existing plan. '
                         'Use the current page and constraints; the next action must be available on this page.'
                         '\nReturn exactly one search[...] or click[...] action line.\nAction:')
    else:
        actor_prompt += '\nReturn exactly one search[...], click[...], or think[...] action line.\nAction:'
    for attempt in range(2 if require_action else 1):
        if replan_reason and replan_remaining and attempt >= replan_remaining:
            break
        purpose = 'self_replan' if replan_reason else 'action_resume' if attempt else 'action'
        action = normalize_action(client.complete(actor_prompt, purpose, output_tokens))
        # Let the environment reject concrete invalid actions so that monitoring,
        # retrieval and lifecycle verification all receive their failure feedback.
        if not require_action or not action.startswith('think['):
            return action
        emit({'event': 'action_suppressed', 'step': index, 'action': action, 'attempt': attempt + 1,
              'reason': 'repeated_thought'})
        if not attempt:
            actor_prompt += ('\nThe previous response was rejected because it was not an executable action. '
                             'Do not think again. Carry out the next available action in the original task plan.\nAction:')
    return action  # The runner records a rejected thought; it never executes it as OK.


def run_episode(session, out_dir, max_steps=30, mode='full', memory=None, task_spec=None,
                max_calls=80, token_budget=100000, max_completion_tokens=1800,
                progress_window=3, split='eval', env=None, client=None, synthetic=False,
                overwrite=False, quiet=False, deadline_token_fraction=0.8,
                deadline_stall_steps=20, recovery_cap=3, replan_cap=3, deadline_max_actions=12,
                auto_memory=True, memory_output=DEFAULT_MEMORY, demonstration=prompt1,
                collection_mode=False):
    if not re.fullmatch(r'fixed_\d+', session):
        raise ValueError('Session must have form fixed_<nonnegative integer>')
    if mode not in MODES or min(max_steps, max_calls, token_budget, max_completion_tokens) < 1:
        raise ValueError('Invalid mode or nonpositive budget')
    if not 0 <= deadline_token_fraction < 1 or min(deadline_stall_steps, recovery_cap, replan_cap) < 0:
        raise ValueError('Invalid deadline or cap configuration')
    if deadline_max_actions < 1:
        raise ValueError('deadline_max_actions must be positive')
    # The stall-detection cohort used the full actor on its original trajectory.
    # With the recovery gate closed it never retrieves or writes experience.
    if collection_mode and mode != 'full':
        raise ValueError('Stall trajectory collection requires the full actor')
    if collection_mode:
        auto_memory = False
    if not collection_mode and memory is None and mode in {'full', 'no_progress', 'no_verification'} and Path(memory_output).exists():
        memory = MemoryStore.load(memory_output)
    elif memory is not None and memory.path is not None:
        # Refresh between episodes, keeping this episode's retrieval snapshot fixed.
        memory = MemoryStore.load(memory.path, memory.allow_synthetic)
    if not collection_mode and mode in {'full', 'no_progress', 'no_verification'} and (not memory or not memory.records):
        raise ValueError('This mode requires successful episode memory; use --demo for offline verification')
    # Retrieval excludes this session's own history; stored successes must not
    # prevent the user from running the same task again.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path, log_path = out_dir / f'{session}.json', out_dir / f'{session}.jsonl'
    if not overwrite and (result_path.exists() or log_path.exists()):
        raise FileExistsError(f'Output exists: {session}; use a new --out-dir or --overwrite')
    log = log_path.open('w', encoding='utf-8')
    events, steps = [], []

    def emit(event):
        row = {'session': session, **event}
        events.append(row)
        log.write(json.dumps(row, ensure_ascii=False) + '\n')
        log.flush()
        if not quiet and event.get('event') in {'step', 'reflection_status', 'recovery_schedule', 'episode_error'}:
            compact = {k: v for k, v in row.items() if k not in {'state', 'observation', 'progress', 'diagnosis'}}
            print(json.dumps(compact, ensure_ascii=False), flush=True)

    env = env or webshopEnv()
    client = client or ChatClient(Budget(max_calls, token_budget), emit)
    client.on_event = emit
    if hasattr(client, 'set_purpose_limits'):
        client.set_purpose_limits(recovery=recovery_cap, self_replan=replan_cap)
    lifecycle, scheduler = ReflectionLifecycle(mode), RecoveryScheduler(progress_window)
    tracker, task, progress = None, None, None
    reward, done, termination, failure = 0.0, False, 'step_budget', ''
    error_kind = ''
    started = time.monotonic()
    next_recovery_step = 0
    thought_state = None
    replan_reason = ''
    deadline_state = None
    preparation = None
    blocked_tabs = 0
    purchase_option_fixes = 0
    recovery_cap_noted = replan_cap_noted = False
    rejected_references = {}

    def auxiliary_calls(group):
        return sum(e['event'] == 'model_call' and
                   (e.get('purpose', '').startswith('recovery_') if group == 'recovery'
                    else e.get('purpose') == group) for e in events)

    def drain_reflections():
        nonlocal replan_reason
        for event in lifecycle.drain_events():
            emit(event)
            if (event['event'] == 'reflection_status' and event['status'] in {'ineffective', 'expired'}
                    and event['reason'] not in {'episode_ended', 'applicable_stage_completed'}):
                replan_reason = event['reason']

    try:
        observation, reward, done = env.step(session, 'reset')
        env.sessions[session]['observation'] = observation
        instruction = env.sessions[session]['instruction']
        emit({'event': 'episode_started', 'instruction': instruction,
              'task_spec_source': 'provided' if task_spec else 'model',
              'retry_policy': vars(client.retry_policy) if hasattr(client, 'retry_policy') else None})
        if mode != 'baseline':
            task = (TaskSpec.from_dict(task_spec, instruction) if task_spec else
                    extract_task(client, instruction, max_completion_tokens))
            tracker = SemanticTracker(task)
            emit({'event': 'task_spec', **task.to_dict()})
        for index in range(max_steps + 1):
            if index == 0:
                action, invalid, error = 'reset', False, ''
            else:
                state = env.sessions[session]
                action_source, action_only = 'actor', False
                require_action = thought_state is not None
                allowed = env.allowed_actions(session)
                if tracker:
                    # Remove read tabs BEFORE building any actor/recovery prompt.
                    read_actions = {f'click[{tab}]' for tab in tracker.observed_tabs(state)}
                    allowed = [a for a in allowed if a not in read_actions]
                # Reserve navigation while it is still legal, then commit only
                # once checkout is reachable. Both phases avoid new model calls.
                used_fraction = (client.budget.charged_tokens / client.budget.max_tokens
                                 if client.budget.max_tokens else 1.0)
                stall_total = _consecutive_stall_steps(steps)
                deadline_reason = ''
                if deadline_token_fraction and used_fraction >= deadline_token_fraction:
                    deadline_reason = 'token_reserve'
                elif deadline_stall_steps and stall_total >= deadline_stall_steps:
                    deadline_reason = 'stall_limit'
                elif (deadline_token_fraction or deadline_stall_steps) and max_steps >= 20 and max_steps - index < 8:
                    deadline_reason = 'step_reserve'
                if deadline_reason and deadline_state is None and preparation is None:
                    preparation = {'step': index, 'reason': deadline_reason, 'actions': 0,
                                   'stall_steps': stall_total, 'token_fraction': used_fraction}
                    emit({'event': 'candidate_preparation_started', **preparation})
                    lifecycle.close(index)
                    drain_reflections()
                    thought_state = None
                preparation_action = ''
                if preparation is not None and deadline_state is None:
                    if (state['page_type'] == 'item' and 'click[Buy Now]' in allowed
                            and not _price_blockers(task, state)):
                        deadline_state = {'step': index, 'reason': preparation['reason'],
                                          'stall_steps': preparation['stall_steps'],
                                          'token_fraction': used_fraction, 'candidate': state['asin']}
                        emit({'event': 'purchase_deadline', **deadline_state,
                              'candidate_scope': 'reachable_item_with_checkout'})
                    else:
                        if preparation['actions'] < 8 and index < max_steps:
                            preparation_action = _candidate_preparation_action(state, allowed, steps, task, preparation)
                        if not preparation_action:
                            termination, error_kind = 'deadline_no_candidate', 'constraint_blocked'
                            failure = preparation.get('stop_reason', 'candidate_preparation_budget_exhausted')
                            emit({'event': 'candidate_preparation_stopped', 'step': index, 'reason': failure})
                            break
                if deadline_state is not None:
                    action_source = 'deadline'
                    # Reserve the last action for checkout; the option-completion
                    # allowance expiring must not terminate a purchasable episode.
                    force_buy = index == max_steps or index - deadline_state['step'] >= deadline_max_actions - 1
                    action = _deadline_next_action(env, session, task, tracker, steps,
                                                   policy=deadline_state, force_buy=force_buy)
                    if not action:
                        termination, error_kind = 'deadline_no_candidate', 'constraint_blocked'
                        failure = deadline_state.get('stop_reason', 'no_feasible_purchase_path')
                        emit({'event': 'deadline_stopped', 'step': index, 'reason': failure,
                              'blockers': deadline_state.get('last_blockers', [])})
                        break
                    emit({'event': 'deadline_action', 'step': index, 'action': action,
                          'candidate': deadline_state.get('candidate', '')})
                elif preparation_action:
                    action_source, action = 'candidate_preparation', preparation_action
                    emit({'event': 'candidate_preparation_action', 'step': index, 'action': action})
                elif (probe := _candidate_probe(state, allowed, steps, task)):
                    action_source, action = 'candidate_probe', probe
                    emit({'event': 'candidate_probe', 'step': index, 'action': action,
                          'reason': 'inspect_candidate_after_two_result_pages'})
                elif (verification_action := _verification_action(task, tracker, state, progress, allowed)):
                    action_source, action = 'verification', verification_action
                else:
                    last_invalid = steps[-1]['invalid']
                    context = lifecycle.prompt_context(progress, state, allowed) if progress else ''
                    drain_reflections()
                    # Invalid feedback bypasses thought gating and recovery cooldown.
                    follows_thought = steps[-1]['action'].startswith('think[')
                    recovery_ready = (not collection_mode and progress and not replan_reason and not context
                                      and (last_invalid or (not follows_thought and index >= next_recovery_step)))
                    if recovery_ready and recovery_cap and auxiliary_calls('recovery') >= recovery_cap:
                        if not recovery_cap_noted:
                            recovery_cap_noted = True
                            emit({'event': 'recovery_capped', 'step': index, 'reason': 'recovery_cap_reached'})
                        next_recovery_step = index + progress_window
                    elif recovery_ready:
                        budget = client.budget
                        level = lifecycle.choose_level(max_steps - index + 1, budget.max_calls - budget.calls)
                        decision = scheduler.decide(
                            progress, max_steps - index + 1, budget.max_calls - budget.calls,
                            max(0, 1 - budget.charged_tokens / budget.max_tokens), lifecycle.failed,
                            active=lifecycle.active is not None,
                            available=bool(memory and memory.records) or mode == 'no_contrast', mode=mode,
                            minimum_actions=ACTION_LIMITS[level] if level is not None else max_steps + 1)
                        emit({'event': 'recovery_schedule', 'step': index, **decision.to_dict()})
                        if decision.trigger and level is not None:
                            recovery_scope = (progress.page, progress.asin, tuple(progress.unresolved),
                                              decision.diagnosis['mechanism'])
                            excluded = rejected_references.get(recovery_scope, set())
                            if level < 2:
                                excluded = excluded | lifecycle.excluded_memory
                            candidates = ([] if mode == 'no_contrast' else memory.retrieve(
                                task, progress, decision.diagnosis,
                                excluded, session, state=state,
                                reachable_pages=_reachable_pages(state, allowed)))
                            decision.diagnosis['previous_failures'] = [
                                {'actions': h.repair.actions, 'reason': h.reason, 'memory_id': h.repair.memory_id}
                                for h in lifecycle.history if h.status == 'ineffective'][-3:]
                            decision.diagnosis['recent_behavior'] = [
                                {'action': s['action'], 'invalid': s['invalid'],
                                 'feedback': s['observation'][:600]} for s in steps[-progress_window:]]
                            emit({'event': 'memory_retrieval', 'step': index,
                                  'candidates': [{'id': m['id'], 'score': m['score'],
                                                  'source_session': m['source_session'],
                                                  'requires_navigation': m.get('requires_navigation', False),
                                                  'compatible_alignments': m.get('compatible_alignments', []),
                                                  'segment': m['segment']} for m in candidates]})
                            if candidates or mode == 'no_contrast':
                                try:
                                    repair = make_repair(client, task, progress, state, decision.diagnosis,
                                                         candidates, level, allowed, max_completion_tokens)
                                    if repair.horizon > max_steps - index + 1:
                                        raise ValueError('Repair cannot be executed and verified within remaining budget')
                                    lifecycle.install(repair, progress)
                                    emit({'event': 'repair_generated', 'step': index, 'repair': repair.to_dict()})
                                    context = lifecycle.prompt_context(progress, state, allowed)
                                except (ValueError, TypeError, KeyError) as exc:
                                    if any(marker in str(exc) for marker in (
                                            'roles do not align', 'Navigation alone', 'preserve every',
                                            'Alignment must', 'provides no evidence')):
                                        rejected_references.setdefault(recovery_scope, set()).update(c['id'] for c in candidates)
                                    lifecycle.reject_generation([c['id'] for c in candidates], index, str(exc))
                                    replan_reason = 'repair_rejected: ' + str(exc)
                                except PurposeLimitExhausted:
                                    replan_reason = 'recovery_http_attempt_cap_reached'
                                    emit({'event': 'recovery_capped', 'step': index, 'reason': replan_reason})
                                except BudgetExhausted:
                                    replan_reason = 'recovery_request_does_not_fit_remaining_budget'
                                    emit({'event': 'recovery_skipped', 'step': index, 'reason': replan_reason})
                                next_recovery_step = index + progress_window
                            else:
                                lifecycle.no_candidate(index)
                                next_recovery_step = index + progress_window
                                emit({'event': 'recovery_skipped', 'step': index, 'reason': 'no_applicable_success_segment'})
                                replan_reason = 'no_applicable_success_segment'
                            drain_reflections()
                    if not collection_mode and last_invalid and not context and not replan_reason:
                        replan_reason = 'invalid_action_without_active_repair: ' + steps[-1]['error']
                    reference = None
                    if context and lifecycle.active and memory:
                        source = next((m for m in memory.records if m['id'] == lifecycle.active.repair.memory_id), None)
                        if source:
                            reference = {k: source[k] for k in ('id', 'source_session', 'source_sha256', 'instruction', 'segment')}
                    if replan_reason:
                        if 0 < replan_cap <= auxiliary_calls('self_replan'):
                            if not replan_cap_noted:
                                replan_cap_noted = True
                                emit({'event': 'self_replan_capped', 'step': index, 'reason': 'replan_cap_reached'})
                            replan_reason = ''
                        else:
                            emit({'event': 'self_replan_requested', 'step': index, 'reason': replan_reason})
                    action_only = require_action or bool(replan_reason)
                    try:
                        action = _select_action(client, instruction, steps, state, allowed, progress, context,
                                                require_action, max_completion_tokens, emit, index, replan_reason, reference,
                                                max(0, replan_cap - auxiliary_calls('self_replan')) if replan_cap else 0,
                                                demonstration=demonstration)
                    except PurposeLimitExhausted:
                        emit({'event': 'self_replan_capped', 'step': index, 'reason': 'http_attempt_cap_reached'})
                        action = _select_action(client, instruction, steps, state, allowed, progress, context,
                                                require_action, max_completion_tokens, emit, index, reference=reference,
                                                demonstration=demonstration)
                    if reference:
                        emit({'event': 'success_reference', 'step': index, **reference})
                    replan_reason = ''
                # All action sources share execution, rejection logging and progress
                # tracking. Deadline proposals have already used this purchase policy.
                blockers = []
                if action == 'click[Buy Now]':
                    if progress:
                        advisory = {cid: status for cid, status in progress.current.items()
                                    if status in {'unknown', 'violated'}}
                        if advisory:
                            emit({'event': 'purchase_advisory', 'step': index, 'facts': advisory,
                                  'action_source': action_source})
                    if action_source != 'deadline':
                        decision = _purchase_decision(task, state, allowed)
                        blockers = decision['blockers']
                        emit({'event': 'purchase_decision', 'step': index, 'action_source': action_source, **decision})
                        if decision['action'] and decision['action'] != action:
                            action = decision['action']
                            purchase_option_fixes += 1
                            emit({'event': 'purchase_option_fix', 'step': index,
                                  'action': action, 'reason': 'trusted_normalized_match'})
                if action_source == 'verification':
                    emit({'event': 'verification_action', 'step': index, 'action': action,
                          'reason': 'reuse_product_tab_evidence_without_model_call'})
                invalid, error, before = False, '', progress
                try:
                    if blockers:
                        emit({'event': 'purchase_price_blocked', 'step': index, 'blockers': blockers})
                        raise InvalidAction('Price explicitly exceeds the permitted upper bound; purchase is not allowed')
                    if action_only and action.startswith('think['):
                        raise InvalidAction('Repeated thought did not produce a concrete next action; replan from current feedback')
                    if (tracker and action.startswith('click[') and action[6:-1] in _TABS
                            and action[6:-1] in tracker.observed_tabs(state)):
                        blocked_tabs += 1
                        raise InvalidAction(f'{action[6:-1]} was already read for this product; '
                                            'use the recorded facts instead of re-reading')
                    observation, reward, done = env.step(session, action)
                    if not action.startswith('think['):
                        env.sessions[session]['observation'] = observation
                except InvalidAction as exc:
                    observation, reward, done = 'Invalid action: ' + str(exc), 0.0, False
                    invalid, error = True, str(exc)
                    emit({'event': 'action_rejected', 'step': index, 'action': action, 'error': error})
                if not invalid:
                    current_state = _execution_state(env.sessions[session])
                    if action.startswith('think['):
                        thought_state = current_state
                    elif require_action and current_state != thought_state:
                        thought_state = None
                        emit({'event': 'action_resumed', 'step': index, 'action': action})
                if tracker:
                    progress = tracker.observe(env.sessions[session], index, invalid)
                    if action_source != 'deadline':
                        lifecycle.observe(action, before, progress, invalid)
                        drain_reflections()
            if tracker and index == 0:
                progress = tracker.observe(env.sessions[session], 0)
            if progress:
                scheduler.update(progress)
            record = {'step': index, 'action': action, 'observation': observation,
                      'reward': reward, 'done': done, 'invalid': invalid, 'error': error,
                      'state': copy.deepcopy(env.sessions[session])}
            if progress:
                record['progress'] = progress.to_dict()
            steps.append(record)
            emit({'event': 'step', **record})
            if done:
                termination = 'completed'
                break
        lifecycle.close(len(steps) - 1)
        drain_reflections()
    except BudgetExhausted as exc:
        termination, failure = 'model_budget', str(exc)
        error_kind = 'budget_exhausted'
        emit({'event': 'episode_error', 'kind': termination, 'error': failure})
    except Exception as exc:
        termination = 'error'
        error_kind = exc.kind if isinstance(exc, ModelRequestError) else type(exc).__name__
        failure = str(exc) if isinstance(exc, (ValueError, RuntimeError, FileExistsError)) else type(exc).__name__
        emit({'event': 'episode_error', 'kind': error_kind, 'error': failure})
    finally:
        if lifecycle.active and mode != 'no_verification':
            lifecycle.close(max(0, len(steps) - 1))
            drain_reflections()
        log.close()
    model_events = [e for e in events if e['event'] == 'model_call']
    metrics = lifecycle.metrics()
    metrics.update({
        'invalid_actions': sum(s['invalid'] for s in steps),
        'semantic_stall_steps': sum(not s.get('progress', {}).get('useful', False) for s in steps[1:]) if tracker else None,
        'goal_regressions': sum(bool(s.get('progress', {}).get('lost')) for s in steps) if tracker else None,
        'recovery_calls': sum(e['purpose'].startswith('recovery_') for e in model_events),
        'suppressed_thoughts': sum(e['event'] == 'action_suppressed' and e['reason'] == 'repeated_thought' for e in events),
        'action_resume_calls': sum(e['purpose'] == 'action_resume' for e in model_events),
        'actions_resumed': sum(e['event'] == 'action_resumed' for e in events),
        'self_replan_calls': sum(e['purpose'] == 'self_replan' for e in model_events),
        'success_reference_steps': sum(e['event'] == 'success_reference' for e in events),
        'model_retries': sum(e['event'] == 'model_retry' for e in events),
        'model_failed_attempts': sum(bool(e.get('error')) for e in model_events),
        'tokens_by_purpose': {purpose: sum(e['charged_tokens'] for e in model_events if e['purpose'] == purpose)
                              for purpose in sorted({e['purpose'] for e in model_events})},
        'deadline_triggered': deadline_state is not None,
        'deadline_reason': deadline_state['reason'] if deadline_state else '',
        'candidate_preparation_actions': preparation['actions'] if preparation else 0,
        'candidate_probes': sum(e['event'] == 'candidate_probe' for e in events),
        'exploration_steps': sum(s.get('progress', {}).get('exploration', False) for s in steps),
        'repeated_verifications_blocked': blocked_tabs,
        'purchase_option_fixes': purchase_option_fixes,
        'purchase_price_blocks': sum(e['event'] == 'purchase_price_blocked' for e in events),
        'verification_actions_without_model': sum(e['event'] == 'verification_action' for e in events),
        'task_spec_retries': sum(e['event'] == 'task_spec_retry' for e in events),
        'task_spec_quality_warnings': sum(e['event'] == 'task_spec_quality_warning' for e in events),
    })
    result = {'schema_version': 1, 'session': session, 'mode': mode, 'split': split, 'synthetic': synthetic,
              'model': client.model, 'reward': reward if done else 0.0, 'done': done,
              'full_success': done and reward == 1.0, 'termination': termination, 'error': failure,
              'error_kind': error_kind,
              'demonstrations_sha256': hashlib.sha256(demonstration.encode('utf-8')).hexdigest(),
              'max_steps': max_steps, 'num_steps': len(steps), 'num_actions': max(0, len(steps) - 1),
              'max_completion_tokens': max_completion_tokens, 'progress_window': progress_window,
              'budget': client.budget.to_dict(), 'elapsed_seconds': time.monotonic() - started,
              'task_spec': task.to_dict() if task else None, 'memory_sha256': memory.digest if memory else '',
              'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},
              'deadline': deadline_state, 'candidate_preparation': preparation,
              'metrics': metrics, 'reflections': [h.to_dict() for h in lifecycle.history],
              'steps_path': str(log_path), 'steps': steps}
    if collection_mode:
        result['collection_policy'] = 'continue'
    raw = json.dumps(result, ensure_ascii=False, indent=2).encode('utf-8')
    receipt = {'status': 'disabled' if not auto_memory else 'skipped_synthetic' if synthetic else 'not_full_success'}
    if auto_memory and not synthetic and result['full_success']:
        atomic_write(result_path, raw)
        try:
            receipt = append_success(memory_output, result, raw, str(result_path.resolve()))
        except Exception as exc:
            # A persistence failure cannot erase a completed purchase or its trace.
            receipt = {'status': 'error', 'path': str(memory_output), 'error': str(exc), 'error_kind': type(exc).__name__}
            print('MEMORY_WRITE_ERROR ' + json.dumps(receipt, ensure_ascii=False), flush=True)
    result['memory_write'] = receipt
    atomic_write(result_path, json.dumps(result, ensure_ascii=False, indent=2).encode('utf-8'))
    with log_path.open('a', encoding='utf-8') as memory_log:
        memory_log.write(json.dumps({'session': session, 'event': 'memory_write', **receipt}, ensure_ascii=False) + '\n')
    if not quiet:
        print('EPISODE_RESULT ' + json.dumps({k: result[k] for k in ('session', 'mode', 'reward', 'done', 'termination', 'num_actions', 'metrics')}, ensure_ascii=False))
    return result


def read_demonstrations(path):
    demos = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(demos, list) or len(demos) != 3 or not all(isinstance(x, str) and x.strip() for x in demos):
        raise ValueError('--demonstrations requires three nonempty text trajectories in a JSON array')
    return '\n\n'.join(demos)


def main(argv=None):
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default='fixed_0')
    parser.add_argument('--out-dir', type=Path, default=ROOT.parents[2] / 'results' / 'webshop' / time.strftime('rewrite_%Y%m%d_%H%M%S'))
    parser.add_argument('--max-steps', type=int, default=30, help='Actions excluding initial reset; identical in all modes')
    parser.add_argument('--max-calls', type=int, default=80)
    parser.add_argument('--token-budget', type=int, default=100000)
    parser.add_argument('--max-completion-tokens', type=int, default=int(os.environ.get('OPENAI_MAX_TOKENS', '1800')))
    parser.add_argument('--progress-window', type=int, default=3)
    parser.add_argument('--deadline-token-fraction', type=float, default=0.8,
                        help='Prepare a reachable candidate, then commit to checkout at this charged-token fraction; 0 disables')
    parser.add_argument('--deadline-stall-steps', type=int, default=20,
                        help='Enter bounded purchase routing after this many consecutive non-useful steps; 0 disables')
    parser.add_argument('--deadline-max-actions', type=int, default=12,
                        help='Deadline option-completion allowance; buy when it expires instead of ending without checkout')
    parser.add_argument('--recovery-cap', type=int, default=3,
                        help='Maximum recovery HTTP attempts per episode, including rejected output and retries; 0 means unlimited')
    parser.add_argument('--replan-cap', type=int, default=3,
                        help='Maximum self-replan HTTP attempts including retries and thought followups; 0 means unlimited')
    parser.add_argument('--mode', choices=MODES, default='full')
    parser.add_argument('--memory', type=Path)
    parser.add_argument('--memory-output', type=Path, default=DEFAULT_MEMORY,
                        help='Live memory bank; also the default retrieval source')
    parser.add_argument('--no-auto-memory', dest='auto_memory', action='store_false',
                        help='Disable full-score episode writes for a frozen evaluation')
    parser.add_argument('--demonstrations', type=Path, help='JSON array of three fixed demonstration trajectories as text')
    parser.add_argument('--task-spec', type=Path)
    parser.add_argument('--split', choices=('train', 'eval'), default='eval')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--demo', action='store_true', help='Offline synthetic end-to-end run; no network or API usage')
    args = parser.parse_args(argv)
    options = vars(args).copy()
    demo = options.pop('demo')
    memory_path = options.pop('memory')
    spec_path = options.pop('task_spec')
    demonstration_path = options.pop('demonstrations')
    if demonstration_path is not None:
        try:
            options['demonstration'] = read_demonstrations(demonstration_path)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    options['memory'] = MemoryStore.load(memory_path) if memory_path else None
    options['task_spec'] = json.loads(spec_path.read_text(encoding='utf-8')) if spec_path else None
    if demo:
        from offline_demo import demo_components
        options.update(demo_components())
    try:
        result = run_episode(**options)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    if result['termination'] == 'error' or result['memory_write']['status'] == 'error':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
