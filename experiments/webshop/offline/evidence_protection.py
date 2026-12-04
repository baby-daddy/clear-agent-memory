"""Grounded information and first target-configuration diagnostic protections.

This module reads only the visible prefix and the original instruction-derived
TaskSpec. An observed information claim need not prove that a constraint is met.
Each information event has an exact visible line, task quote, and a canonical
per-product claim key. A changed sentence alone is not new claim evidence.

The two protections affect diagnosis_progress only. Original current statuses,
fact/evidence stores, useful/allowance fields and recovery outputs are retained.
No case identity, human label, reward, hidden goal or future observation is used.
"""
import copy
import json
import re

from semantic_progress import _words, _group, _option_match
from task_state_diagnosis import diagnose as parent_diagnose


_STOP = frozenset('a an the is are be for of with and or to that which it its has have '
                  'should must want looking like get find buy me my please at by '
                  'not no without neither never'.split())
_NEG = frozenset({'not', 'no', 'without', 'neither', 'never'})
_MORPH = {'batteries': 'battery', 'shades': 'shade', 'materials': 'material',
          'dimensions': 'dimension', 'inches': 'inch', 'years': 'year',
          'months': 'month', 'washable': 'wash', 'lasting': 'last'}
_LENGTH = re.compile(r'\d+(?:\.\d+)?\s*(?:inches|inch|in\b|cm\b|mm\b|feet|foot|ft\b|["″])', re.I)
_MATERIALS = frozenset('abs cotton nylon spandex polyester leather rubber steel aluminum wood glass bamboo'.split())
_FIELDS = frozenset({'color', 'size', 'style', 'pattern', 'flavor', 'scent', 'finish', 'quantity', 'age'})


def tokens(text):
    return [_MORPH.get(word, word) for word in _words(text)]


def _source_supported(constraint, instruction):
    quote = tokens(constraint.get('source_quote', ''))
    original = tokens(instruction)
    return bool(quote) and any(original[i:i + len(quote)] == quote for i in range(len(original) - len(quote) + 1))


def _claims(constraint, line):
    """Yield task-related information signatures, without asserting satisfaction."""
    if constraint.get('kind') not in {'attribute', 'option'} or constraint.get('ambiguous'):
        return []
    wanted = [word for word in tokens(constraint.get('value', '')) if word not in _STOP]
    if not wanted:
        return []
    observed = tokens(line)
    words = set(observed)
    target = set(wanted)
    negatives = tuple(sorted(words & _NEG))
    numbers = tuple(re.findall(r'\d+(?:\.\d+)?', line))
    units = tuple(sorted(words & {'inch', 'foot', 'cm', 'mm', 'year', 'month', 'ounce', 'percent'}))
    routes = []
    if target <= words:
        # Lexical target, polarity and quantitative detail define the claim;
        # unrelated paraphrases are not each counted as new evidence.
        routes.append(('literal_task_attribute', tuple(sorted(target)), negatives, numbers, units))
    dimension_task = (_group(constraint.get('group', '')) == 'size'
                      or bool(target & {'height', 'width', 'length', 'depth', 'heel', 'dimension'})
                      or bool(_LENGTH.search(constraint.get('value', ''))))
    dimension_line = bool(words & {'height', 'width', 'length', 'depth', 'heel', 'dimension'})
    if dimension_task and dimension_line and _LENGTH.search(line):
        routes.append(('observed_measurement', negatives, numbers, units))
    if (target & {'durable', 'durability', 'last', 'longlasting'} and 'warranty' in words
            and ('lifetime' in words or (numbers and words & {'year', 'month'}))):
        routes.append(('specific_warranty_information', negatives, numbers, units, 'lifetime' in words))
    if 'quality' in target and 'quality' in words and words & _MATERIALS:
        routes.append(('quality_material_information', tuple(sorted(words & _MATERIALS)), negatives, numbers))
    return routes


def _configuration_support(label, group, constraints, instruction):
    label_words = tokens(label)
    meaningful = [word for word in label_words if word not in _STOP and word not in _FIELDS]
    for c in constraints:
        if (c.get('kind') not in {'attribute', 'option'} or c.get('ambiguous')
                or c.get('polarity', 'positive') != 'positive' or not _source_supported(c, instruction)):
            continue
        family = _group(c.get('group', ''))
        if family and family != group:
            continue
        if c.get('kind') == 'option' and family == group and _option_match(label, c.get('value', ''), family) is True:
            return {'constraint': c['id'], 'task_quote': c['source_quote'], 'match': 'existing_named_option_match'}
        # A partial named graphic/theme can be a useful first selection without
        # asserting every modifier (e.g. a geographic subregion) is satisfied.
        target = tokens(c.get('value', ''))
        phrase = tokens(c.get('source_quote', ''))
        for i in range(len(meaningful) - 1):
            pair = meaningful[i:i + 2]
            if all(word.isalpha() and len(word) >= 3 for word in pair):
                in_target = any(target[j:j + 2] == pair for j in range(len(target) - 1))
                in_quote = any(phrase[j:j + 2] == pair for j in range(len(phrase) - 1))
                if in_target and in_quote:
                    return {'constraint': c['id'], 'task_quote': c['source_quote'],
                            'match': 'literal_two_word_task_theme', 'matched_words': pair,
                            'complete_constraint_satisfaction_asserted': False}
    return None


def protect(history, task_spec, instruction):
    constraints = [c for c in task_spec.get('constraints', []) if _source_supported(c, instruction)]
    seen_claims, seen_selections = {}, set()
    previous_visible = None
    output, all_events = [], []
    for record in history:
        row = copy.deepcopy(record)
        action = row['action'].strip()
        state, progress = row['state'], row['progress']
        invalid = bool(row.get('invalid', False))
        reset = row['step'] == 0 or action == 'reset' or action.startswith('reset[')
        if reset:
            seen_claims, seen_selections, previous_visible = {}, set(), None
        physical = bool(progress.get('physical_action', False)) and not invalid
        asin = state.get('asin', '')
        events = []
        if not invalid and not action.startswith('think[') and asin and state.get('page_type') in {'item', 'item_sub'}:
            text = state.get('content_text', '')
            for line in re.split(r'\n+|(?<=[.!?;])\s+', text):
                if not line.strip():
                    continue
                # Use actual page body, never instruction/think/error text.
                for c in constraints:
                    for claim in _claims(c, line):
                        key = json.dumps([asin, c['id'], claim], ensure_ascii=False, sort_keys=True)
                        if key not in seen_claims:
                            if physical:
                                events.append({'kind': 'new_task_related_information', 'step': row['step'],
                                               'asin': asin, 'constraint': c['id'], 'task_quote': c['source_quote'],
                                               'quote': line, 'claim_key': key,
                                               'constraint_satisfaction_asserted': False})
                            seen_claims[key] = row['step']
            if physical and previous_visible is not None:
                click = re.fullmatch(r'click\[([^\[\]\n]+)\]', action)
                before = previous_visible
                if (click and state.get('page_type') == before.get('page_type') == 'item'
                        and before.get('asin') == asin):
                    label = click.group(1)
                    group = before.get('option_types', {}).get(label)
                    if (group and state.get('option_types', {}).get(label) == group
                            and state.get('options', {}).get(group) == label
                            and before.get('options', {}).get(group) != label
                            and (asin, group, label) not in seen_selections):
                        support = _configuration_support(label, _group(group), constraints, instruction)
                        if support:
                            events.append({'kind': 'first_supported_target_configuration', 'step': row['step'],
                                           'asin': asin, 'group': group,
                                           'from': before.get('options', {}).get(group), 'to': label, **support})
            for group, label in state.get('options', {}).items():
                seen_selections.add((asin, group, label))
        if events:
            progress['diagnosis_progress'] = True
        progress['evidence_protection_events'] = events
        all_events.extend(events)
        output.append(row)
        if not invalid and (physical or reset):
            previous_visible = copy.deepcopy(state)
    return output, all_events


def diagnose(history, task_spec, instruction, window=3):
    protected, events = protect(history, task_spec, instruction)
    diagnosis = parent_diagnose(protected, window=window)
    return diagnosis, events
