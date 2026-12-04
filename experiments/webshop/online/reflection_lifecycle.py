"""Innovation 3: execute -> effect -> usefulness, revocation, and budgeted escalation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from experience_recovery import ACTION_LIMITS, LEVELS, condition_holds


@dataclass
class Hypothesis:
    repair: object
    status: str = 'pending'
    reason: str = ''
    executed_actions: int = 0
    attempts: int = 0
    first_execution_step: int | None = None
    effect_seen: bool = False
    environment_changed: bool = False
    useful_seen: bool = False
    execution_observed: bool = False
    ever_effective: bool = False
    baseline_evidence: set = field(default_factory=set)
    baseline_facts: dict = field(default_factory=dict)
    baseline_asin: str = ''
    execution_steps: list = field(default_factory=list)

    def to_dict(self):
        row = asdict(self)
        row['baseline_evidence'] = sorted(self.baseline_evidence)
        return row


class ReflectionLifecycle:
    def __init__(self, mode='full'):
        self.mode = mode
        self.active = None
        self.history = []
        self.failed = 0
        self.level = 0
        self.excluded_memory = set()
        self.events = []

    def install(self, repair, progress):
        if self.active:
            raise ValueError('Only one active recovery hypothesis at a time')
        hypothesis = Hypothesis(repair, baseline_evidence={e['id'] for e in progress.evidence},
                                baseline_facts=dict(progress.current), baseline_asin=progress.asin)
        self.active = hypothesis
        self.history.append(hypothesis)
        self._event(hypothesis, 'pending', 'generated', progress.step)

    def _event(self, h, status, reason, step):
        h.status, h.reason = status, reason
        self.events.append({'event': 'reflection_status', 'repair_id': h.repair.id, 'step': step,
                            'status': status, 'reason': reason, 'executed': h.execution_observed,
                            'executed_actions': h.executed_actions, 'effect': h.effect_seen,
                            'environment_changed': h.environment_changed,
                            'useful': h.useful_seen, 'level': h.repair.level})

    def _finish(self, status, reason, step):
        h = self.active
        self._event(h, status, reason, step)
        if status == 'ineffective':
            self.failed += 1
            if h.repair.memory_id:
                self.excluded_memory.add(h.repair.memory_id)
            self.level = min(3, self.level + 1)
        self.active = None

    def drain_events(self):
        result, self.events = self.events, []
        return result

    def choose_level(self, remaining_steps, remaining_calls):
        # Do not escalate into a plan whose execution plus verification cannot fit.
        if remaining_calls < 2 or remaining_steps < ACTION_LIMITS[self.level] + 1:
            return None
        return self.level

    def reject_generation(self, memory_ids, step, reason):
        # Schema rejection is not empirical evidence that a hypothesis failed in execution.
        self.events.append({'event': 'repair_rejected', 'step': step, 'reason': reason,
                            'level': LEVELS[self.level], 'memory_ids': list(memory_ids)})

    def no_candidate(self, step):
        if 0 < self.level < 3:
            self.level += 1
            self.events.append({'event': 'recovery_escalation', 'step': step,
                                'reason': 'alternate_experiences_exhausted', 'level': LEVELS[self.level]})

    def prompt_context(self, progress, state, allowed_actions):
        h = self.active
        if not h:
            return ''
        if self.mode != 'no_verification':
            if h.status == 'effective':
                if progress.subgoal != h.repair.diagnosis.get('subgoal') or progress.asin != h.baseline_asin:
                    self._finish('expired', 'applicable_stage_completed', progress.step)
                    return ''
                return 'Verified correction: ' + str(h.repair.expected_effects) + '. Preserve: ' + str(h.repair.preserve)
            if h.executed_actions < len(h.repair.actions):
                row = h.repair.actions[h.executed_actions]
                if not condition_holds(row['when'], progress, state):
                    self._finish('expired', 'preconditions_changed', progress.step)
                    return ''
                action = row['action']
                if action not in allowed_actions and not (progress.page == 'init' and action.startswith('search[')):
                    self._finish('expired', 'action_no_longer_available', progress.step)
                    return ''
        return ('Temporary recovery hypothesis (follow only while its guards hold): ' + str(h.repair.to_dict())
                + f'\nAlready completed repair actions: {h.executed_actions}. Verify through environment feedback.')

    def _effects_hold(self, h, progress):
        flags = []
        new = [e for e in progress.evidence if e['id'] not in h.baseline_evidence]
        for effect in h.repair.expected_effects:
            kind = effect['kind']
            if kind == 'constraint':
                flags.append(progress.current.get(effect['constraint']) == effect['status'])
            elif kind == 'new_evidence':
                flags.append(any(e['constraint'] == effect['constraint'] for e in new))
            elif kind == 'selected':
                flags.append(progress.options.get(effect['group']) == effect['value'])
            elif kind == 'page':
                flags.append(progress.page == effect['page'])
            elif kind == 'candidates':
                flags.append(progress.page == 'search' and progress.exploration)
        return all(flags)

    def observe(self, action, before, after, invalid=False):
        h = self.active
        if not h:
            return
        if self.mode == 'no_verification':
            if h.executed_actions < len(h.repair.actions) and action == h.repair.actions[h.executed_actions]['action']:
                h.execution_observed = True
                h.attempts += 1
                if not invalid:
                    h.executed_actions += 1
            return
        if h.status == 'effective':
            if after.asin != h.baseline_asin or after.subgoal != h.repair.diagnosis.get('subgoal'):
                self._finish('expired', 'applicable_stage_completed', after.step)
            elif not self._effects_hold(h, after):
                self._finish('expired', 'verified_effect_no_longer_holds', after.step)
            return
        next_row = h.repair.actions[h.executed_actions] if h.executed_actions < len(h.repair.actions) else None
        adopted = bool(next_row and action == next_row['action'] and condition_holds(next_row['when'], before, {}))
        if adopted:
            h.attempts += 1
            h.execution_observed = True
            h.execution_steps.append(after.step)
            if h.first_execution_step is None:
                h.first_execution_step = after.step
            if invalid:
                self._finish('ineffective', 'executed_action_rejected_by_environment', after.step)
                return
            h.executed_actions += 1
            h.environment_changed = h.environment_changed or before.signature != after.signature
            self._event(h, 'verifying', 'repair_action_executed', after.step)
        if h.first_execution_step is None:
            # Non-adoption never counts as an ineffective repair.
            if after.step - h.repair.created_step >= 2:
                self._finish('expired', 'not_executed', after.step)
            return
        broken = [cid for cid in h.repair.preserve if after.asin != h.baseline_asin or after.current.get(cid) != 'satisfied']
        if broken:
            self._finish('ineffective' if adopted else 'expired', 'preserved_conditions_lost', after.step)
            return
        # An unrelated actor action must not get credit for the repair's effects.
        in_verification = adopted or (next_row is None and action.startswith('think['))
        if in_verification:
            h.effect_seen = self._effects_hold(h, after)
            if (h.effect_seen and h.executed_actions == len(h.repair.actions)
                    and any(e['kind'] == 'candidates' for e in h.repair.expected_effects)
                    and all(e['kind'] in {'candidates', 'page'} for e in h.repair.expected_effects)):
                # Reaching new candidates validates navigation, not task success.
                self._finish('prepared', 'new_candidates_observed', after.step)
                return
            related = {e.get('constraint') for e in h.repair.expected_effects if e.get('constraint')}
            goal_gain = {cid for cid, status in after.current.items() if status == 'satisfied'
                         and (h.baseline_facts.get(cid) != 'satisfied' or h.baseline_asin != after.asin)}
            evidence_gain = {e['constraint'] for e in after.evidence if e['id'] not in h.baseline_evidence}
            h.useful_seen = bool((goal_gain | evidence_gain) & related) if related else bool(goal_gain | evidence_gain)
            if h.effect_seen and h.useful_seen:
                self.level = 0
                h.ever_effective = True
                self._event(h, 'effective', 'expected_effect_and_task_gain', after.step)
                return
        complete = h.executed_actions == len(h.repair.actions)
        age = after.step - h.first_execution_step + 1
        if complete and age >= h.repair.horizon:
            self._finish('ineffective', 'execution_complete_without_expected_benefit', after.step)
        elif not complete and age >= h.repair.horizon:
            self._finish('expired', 'partial_execution_inconclusive', after.step)
        elif not adopted and next_row and not action.startswith('think['):
            self._finish('expired', 'actor_deviated_from_repair', after.step)

    def close(self, step):
        if self.active and self.mode != 'no_verification':
            self._finish('expired', 'episode_ended', step)

    def metrics(self):
        return {
            'generated': len(self.history),
            'prepared': sum(h.status == 'prepared' for h in self.history),
            'executed': sum(h.execution_observed for h in self.history),
            'effective': sum(h.ever_effective for h in self.history) if self.mode != 'no_verification' else None,
            'ineffective': sum(h.status == 'ineffective' for h in self.history),
            'not_executed': sum(h.reason == 'not_executed' for h in self.history),
            'recovery_actions': sum(h.attempts for h in self.history),
            'preservation_failures': sum(h.reason == 'preserved_conditions_lost' for h in self.history),
        }
