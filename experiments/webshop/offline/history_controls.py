"""Task-blind, complete-prefix novelty controls; no model or environment calls.

The functions receive only action, invalid flag and observed environment state.
They never receive reference labels, reward, TaskSpec or LCR progress fields.
"""
import hashlib
import json


def normalize(text):
    return ' '.join(str(text or '').split())


def physical_action(action):
    return action != 'reset' and not action.startswith('think[')


def fingerprint_state(step):
    state = step['state']
    observation = state.get('observation') or step.get('observation', '')
    # Query spelling is excluded: the returned page and selected options identify
    # the observable state. This avoids counting a rewritten query as new evidence
    # when it returns the same page. No goal satisfaction fields are used.
    fields = [state.get('page_type', ''), state.get('asin', ''),
              state.get('subpage', ''), state.get('page_num', 1),
              sorted(state.get('options', {}).items()), normalize(observation)]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False,
                                    sort_keys=True).encode()).hexdigest()


def detect(prefix, windows=(2, 3, 4)):
    """Process every step chronologically; novelty uses strictly earlier steps.

    Action novelty = a successfully executed (source-state, action) pair has
    never appeared. State novelty = its returned observable state has never
    appeared. Think/reset/invalid actions cannot supply positive novelty.
    A control alarms when the endpoint window contains a physical action and
    no step in that window supplies its corresponding kind of novelty.
    """
    seen_actions, seen_states = {}, {}
    previous = None
    records = []
    for step in prefix:
        action = str(step['action']).strip()
        is_physical = physical_action(action)
        invalid = bool(step.get('invalid', False))
        if (action.startswith('think[') or invalid) and previous is not None:
            current = previous
        else:
            current = fingerprint_state(step)
        event = (previous, normalize(action)) if is_physical else None
        valid_physical = is_physical and not invalid
        new_action = valid_physical and event not in seen_actions
        new_state = valid_physical and current not in seen_states
        records.append({'step': step['step'], 'physical_action': is_physical,
                        'invalid': invalid, 'action_novel': new_action,
                        'state_novel': new_state,
                        'action_prior_step': seen_actions.get(event),
                        'state_prior_step': seen_states.get(current)})
        if valid_physical:
            seen_actions.setdefault(event, step['step'])
        if not invalid:
            seen_states.setdefault(current, step['step'])
        previous = current
    output = {}
    for window in windows:
        tail = records[-window:]
        eligible = len(tail) == window and any(x['physical_action'] for x in tail)
        output[str(window)] = {
            'history_action_repeat': eligible and not any(x['action_novel'] for x in tail),
            'history_state_repeat': eligible and not any(x['state_novel'] for x in tail),
        }
    return {'windows': output, 'trace': records}
