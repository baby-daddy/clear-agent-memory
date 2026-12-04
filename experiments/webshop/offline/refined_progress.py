"""Grounded progress refinements with separately recorded exploration allowances.

This module leaves the frozen SemanticTracker and the caller's TaskSpec/state
untouched.  It adds three narrow rules, without looking at reference labels:

* A positive flavor/scent requirement may lose only its terminal descriptive
  word (flavored/flavoured/scented).  The shortened value must exactly identify
  one visible label in the corresponding family, and that field must have an
  actual visible selection.  Negation, ambiguity and numbers disable this
  repair.  Source quotes and original constraint values remain unchanged.
* A real option click that first establishes a supported task selection counts
  as goal progress even when a title had already established the same fact.
  A field can receive configuration credit only once per product.  A conflicting
  declared requirement for that field prevents credit.
* Otherwise, the first real selection in an unspecified field may receive a
  bounded configuration allowance: at most two fields per product, only with
  positive non-price task evidence and no visibly violated hard constraint.
  The first actual visit to a visible, unread Description/Features/Attributes
  tab may receive a verification allowance under the same relevance condition.

The latter two allowances do not establish task facts and do not set useful.
They are exposed as configuration_credit/verification_credit for a separate
intervention gate.  Repeated selection, switching back, unrelated navigation,
think/reset and invalid actions cannot earn or consume first-credit counters.
Previously executed valid option changes are remembered so that an unspecified
field cannot obtain a delayed first-selection allowance by switching back.

physical_action describes an explicit search/click attempt at step > 0,
including an attempted invalid action; invalid actions never receive credit.
Initial observations can still establish ordinary facts through the base
tracker.  This module does not implement recovery execution or claim benefit.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace

from semantic_progress import (
    ProgressState,
    SemanticTracker,
    _group,
    _option_groups,
    _option_match,
    _words,
)


# Rejected search/click syntax still consumes an action attempt.  Successful
# configuration credit below uses the stricter click parser and invalid flag.
_PHYSICAL_ACTION = re.compile(r'(?:search|click)\[.*', re.S)
_CLICK = re.compile(r'click\[([^\[\]\n]+)\]')
_SUFFIX = re.compile(r'^(.*?)[\s-]+(flavou?red|scented)\s*$', re.I)
_NEGATION = frozenset({'no', 'not', 'without', 'neither', 'free'})
_SPECIFICATION_TABS = frozenset({'Description', 'Features', 'Attributes'})


@dataclass
class RefinedProgressState(ProgressState):
    physical_action: bool = False
    action: str = ''
    progress_events: list[dict] = field(default_factory=list)
    configuration_credit: bool = False
    verification_credit: bool = False

    def to_dict(self):
        return {**asdict(self), 'new_candidate_count': len(self.new_candidate_ids)}


class RefinedSemanticTracker(SemanticTracker):
    """The base fact tracker plus one-time, action-grounded configuration credit."""

    OPTIONAL_FIELDS_PER_PRODUCT = 2

    def __init__(self, task):
        super().__init__(task)
        self._last_visible = None
        self._configuration_credited = set()
        self._changed_fields = set()
        self._optional_fields = {}
        self._verification_credited = set()
        self._match_repairs = {}

    @staticmethod
    def _suffix_binding(constraint, state):
        """Return a uniquely grounded descriptor repair, never a fuzzy synonym."""
        if (constraint.kind not in {'attribute', 'option'} or constraint.ambiguous
                or constraint.polarity != 'positive'):
            return None
        match = _SUFFIX.fullmatch(str(constraint.value))
        if not match:
            return None
        target = match.group(1).strip(' -\t\r\n')
        family = 'scent' if match.group(2).lower() == 'scented' else 'flavor'
        if constraint.group and _group(constraint.group) != family:
            return None
        words = _words(constraint.value)
        quote_words = _words(constraint.source_quote)
        if (not target or not _words(target)
                or (_NEGATION & set(words + quote_words))
                or any(re.search(r'\d', word) for word in words)):
            return None
        inventory = state.get('option_types', {})
        # Equality retains all target words and order, with only the base lexical
        # normalization (case, punctuation and existing explicit aliases).
        choices = [(group, label) for label, group in inventory.items()
                   if _group(group) == family and _words(label) == _words(target)]
        if len(choices) != 1:
            return None
        group, label = choices[0]
        selected = state.get('options', {}).get(group)
        if selected is None or inventory.get(selected) != group:
            return None
        return {'value': target, 'family': family, 'group': group,
                'matching_label': label, 'selected_label': selected}

    def _status(self, constraint, state):
        original = super()._status(constraint, state)
        binding = self._suffix_binding(constraint, state)
        if binding is None:
            return original
        repaired = replace(constraint, value=binding['value'], group=binding['family'])
        # Once the exact intended label is visibly identified, another label in
        # that exclusive field is not allowed to pass via the base fuzzy matcher.
        status = (super()._status(repaired, state)
                  if binding['selected_label'] == binding['matching_label']
                  else ('violated', 'selected: ' + binding['group'] + '='
                        + binding['selected_label']))
        if status != original:
            self._match_repairs[constraint.id] = {
                'kind': 'grounded_option_match_repair',
                'constraint': constraint.id,
                'original_value': constraint.value,
                'matched_value': binding['value'],
                'source_quote': constraint.source_quote,
                'family': binding['family'],
                'group': binding['group'],
                'matching_label': binding['matching_label'],
                'selected_label': binding['selected_label'],
                'status': status[0],
                'scope': 'grounded_fact_repair',
            }
        return status

    def _effective_constraint(self, constraint, state, normalize_value=False):
        binding = self._suffix_binding(constraint, state)
        if binding is None:
            return constraint
        changes = {'group': binding['family']}
        if normalize_value:
            changes['value'] = binding['value']
        return replace(constraint, **changes)

    def _constraints_for_field(self, group, state):
        bound = []
        for constraint in self.task.constraints:
            if constraint.kind not in {'attribute', 'option'}:
                continue
            effective = self._effective_constraint(constraint, state, normalize_value=True)
            groups, family = _option_groups(effective, state)
            if group in groups:
                bound.append((constraint, effective, family))
        return bound

    def _relevant_without_violation(self, progress):
        hard = [constraint for constraint in self.task.constraints if not constraint.ambiguous]
        positive = any(constraint.kind != 'price' and constraint.polarity == 'positive'
                       and progress.current.get(constraint.id) == 'satisfied'
                       for constraint in hard)
        violated = any(progress.current.get(constraint.id) == 'violated' for constraint in hard)
        return positive and not violated

    @staticmethod
    def _option_change(previous, state, action):
        click = _CLICK.fullmatch(action)
        if (click is None or previous is None
                or previous.get('page_type') != 'item'
                or state.get('page_type') != 'item'
                or not state.get('asin') or previous.get('asin') != state.get('asin')):
            return None
        label = click.group(1)
        group = previous.get('option_types', {}).get(label)
        if (group is None or state.get('option_types', {}).get(label) != group
                or state.get('options', {}).get(group) != label
                or previous.get('options', {}).get(group) == label):
            return None
        return {'group': group, 'from': previous.get('options', {}).get(group), 'to': label}

    def observe(self, state, step, invalid=False, action=''):
        action = str(action or '').strip()
        physical = bool(step > 0 and _PHYSICAL_ACTION.fullmatch(action))
        previous = self._last_visible
        asin = state.get('asin', '')
        # Read the pre-observation tab history; the base tracker adds the current
        # tab while observing it.  Do not mutate the caller's state dictionary.
        prior_tabs = set(self.visited_tabs.get(asin, set()))
        effective_state = state
        if (state.get('page_type') == 'item_sub' and asin
                and not state.get('option_types') and asin in self.option_schemas):
            effective_state = {**state, 'option_types': dict(self.option_schemas[asin])}

        self._match_repairs = {}
        original_task = self.task
        # The base tracker also uses group binding to distinguish variant facts
        # from static attributes.  Use temporary copied constraints so a repaired
        # flavor/scent selection can never leak into the static product cache.
        self.task = replace(original_task, constraints=[
            self._effective_constraint(c, effective_state) for c in original_task.constraints
        ])
        try:
            base = super().observe(effective_state, step, invalid=invalid)
        finally:
            self.task = original_task

        events = [dict(row) for row in self._match_repairs.values()]
        configuration_credit = False
        verification_credit = False
        task_configuration_progress = False

        if physical and not invalid:
            change = self._option_change(previous, effective_state, action)
            if change is not None:
                group, label = change['group'], change['to']
                key = (asin, group)
                first_change = key not in self._changed_fields
                constraints = self._constraints_for_field(group, effective_state)
                matched = [original.id for original, effective, family in constraints
                           if not original.ambiguous and original.polarity == 'positive'
                           and base.current.get(original.id) == 'satisfied'
                           and _option_match(label, effective.value, family) is True]
                opposite = any(base.current.get(c.id) == 'violated' or c.ambiguous
                               for c, _, _ in constraints)
                if key not in self._configuration_credited and matched and not opposite:
                    task_configuration_progress = True
                    configuration_credit = True
                    self._configuration_credited.add(key)
                    events.append({'kind': 'task_configuration_progress', 'asin': asin,
                                   **change, 'constraints': matched,
                                   'scope': 'observed_goal_progress'})
                elif (key not in self._configuration_credited and first_change
                      and not constraints and self._relevant_without_violation(base)
                      and len(self._optional_fields.get(asin, set()))
                      < self.OPTIONAL_FIELDS_PER_PRODUCT):
                    configuration_credit = True
                    self._configuration_credited.add(key)
                    self._optional_fields.setdefault(asin, set()).add(group)
                    events.append({'kind': 'optional_configuration_allowance', 'asin': asin,
                                   **change, 'scope': 'bounded_exploration_allowance',
                                   'limit_per_product': self.OPTIONAL_FIELDS_PER_PRODUCT})
                self._changed_fields.add(key)

            click = _CLICK.fullmatch(action)
            tab = click.group(1) if click else ''
            tab_key = (asin, tab)
            if (tab in _SPECIFICATION_TABS and previous is not None
                    and previous.get('page_type') == 'item'
                    and previous.get('asin') == asin and bool(asin)
                    and tab in previous.get('clickables', [])
                    and effective_state.get('page_type') == 'item_sub'
                    and effective_state.get('subpage') == tab
                    and tab not in prior_tabs and tab_key not in self._verification_credited
                    and self._relevant_without_violation(base)):
                verification_credit = True
                self._verification_credited.add(tab_key)
                events.append({'kind': 'first_verification_allowance', 'asin': asin,
                               'tab': tab, 'scope': 'bounded_exploration_allowance'})

        result = RefinedProgressState(
            **asdict(base), physical_action=physical, action=action,
            progress_events=events,
            configuration_credit=configuration_credit,
            verification_credit=verification_credit,
        )
        result.useful = bool(base.useful or task_configuration_progress) and not invalid
        self.previous = result
        # Snapshot only the visible fields needed to validate the next action;
        # think/invalid observations do not alter the last actual environment.
        if not invalid and (physical or previous is None or action == 'reset'):
            self._last_visible = {
                'page_type': effective_state.get('page_type', 'init'),
                'asin': asin,
                'options': dict(effective_state.get('options', {})),
                'option_types': dict(effective_state.get('option_types', {})),
                'clickables': list(effective_state.get('clickables', [])),
                'subpage': effective_state.get('subpage', ''),
            }
        return result
