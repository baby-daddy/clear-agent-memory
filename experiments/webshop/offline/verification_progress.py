"""First-verification evidence gate, built on the unchanged v1 tracker.

Only a step carrying first_verification_allowance changes diagnostic progress:
the allowance alone, including newly recorded unverifiable/unknown claims, is
not a demonstrated task fact. New satisfied/violated facts with nonempty source
quotes still count. All other steps preserve the exact legacy diagnostic credit.

This does not alter useful, exploration, any allowance, fact caches, TaskSpec,
physical actions, recovery scheduling, or the downstream three-step diagnosis.
No labels, rewards, task identities, future steps, models or networks are used.
"""
from dataclasses import asdict, dataclass, field

from refined_progress import RefinedProgressState, RefinedSemanticTracker


@dataclass
class VerificationEvidenceState(RefinedProgressState):
    diagnosis_progress: bool = False
    verification_gate_applied: bool = False
    legacy_diagnosis_progress: bool = False
    verification_fact_ids: list[str] = field(default_factory=list)
    verification_nonfact_ids: list[str] = field(default_factory=list)
    verification_gate_reason: str = 'unchanged_nonverification_step'


class VerificationEvidenceTracker(RefinedSemanticTracker):
    def observe(self, state, step, invalid=False, action=''):
        progress = super().observe(state, step, invalid=invalid, action=action)
        legacy_credit = bool(not invalid and (
            progress.useful or progress.exploration
            or progress.configuration_credit or progress.verification_credit))
        first_verification = any(event.get('kind') == 'first_verification_allowance'
                                 for event in progress.progress_events)
        task_ids = {constraint.id for constraint in self.task.constraints}
        admissible, nonfacts = [], []
        if first_verification:
            for evidence in progress.new_evidence:
                if (evidence.get('constraint') in task_ids
                        and evidence.get('asin') == progress.asin
                        and evidence.get('step') == step
                        and evidence.get('status') in {'satisfied', 'violated'}
                        and isinstance(evidence.get('quote'), str)
                        and evidence['quote'].strip()):
                    admissible.append(evidence['id'])
                else:
                    nonfacts.append(evidence['id'])
        diagnostic_credit = (bool(admissible) and not invalid) if first_verification else legacy_credit
        result = VerificationEvidenceState(
            **asdict(progress), diagnosis_progress=diagnostic_credit,
            verification_gate_applied=first_verification,
            legacy_diagnosis_progress=legacy_credit,
            verification_fact_ids=admissible, verification_nonfact_ids=nonfacts,
            verification_gate_reason=(
                'new_observed_task_fact' if admissible else 'first_visit_without_new_observed_task_fact'
            ) if first_verification else 'unchanged_nonverification_step',
        )
        # The parent next-step logic sees identical existing fields and caches.
        self.previous = result
        return result
