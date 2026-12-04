"""Innovation 1: grounded current facts, historical evidence, and cost-aware scheduling."""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from collections import Counter, deque
from dataclasses import asdict, dataclass, field



PURCHASE_GUIDANCE = (
    'Normalize option values before comparison. Only a price explicitly violating an upper bound '
    'can veto checkout. Complete a required option only when a visible label has a trusted positive '
    'normalized match. All other unknown/violated facts are advisory: keep them in the recorded '
    'facts and consider the evidence, but do not infer a wrong product, change products, or refuse '
    'purchase solely from these status labels. An incomplete option plan is not a purchase veto.'
)


def norm(value):
    value = str(value).lower().replace('-', ' ')
    value = re.sub(r'\boz\b', 'ounce', value)
    value = re.sub(r'\binches\b', 'inch', value)
    return ' '.join(re.findall(r'[a-z0-9]+(?:\.[0-9]+)?', value))


# Kept separate from public norm(), which is also used by memory retrieval.
# As in the previous monitor, subjective praise may be ignored; specifications,
# negation, product nouns and meaningful modifiers (e.g. high protein) may not.
_PRAISE = frozenset('perfect ideal great nice excellent amazing lovely beautiful stylish '
                   'premium cute fashionable awesome elegant good quality best superior wonderful'.split())
_BRIDGES = frozenset('a an the to is are be of very'.split())
_ALIASES = {'inches': 'inch', 'in': 'inch', 'ft': 'foot', 'feet': 'foot',
            'centimeters': 'cm', 'centimetres': 'cm', 'millimeters': 'mm',
            'ounces': 'ounce', 'oz': 'ounce', 'grey': 'gray', 'colours': 'color',
            'colour': 'color', 'colors': 'color', 'sized': 'size',
            'packs': 'pack', 'pieces': 'piece', 'pcs': 'piece', 'pc': 'piece',
            'pairs': 'pair',
            'sleeved': 'sleeve', 'sleeves': 'sleeve', 'shirts': 'shirt',
            'sweaters': 'sweater', 'masks': 'mask', 'cases': 'case',
            'women': 'woman', 'womens': 'woman', 'men': 'man', 'mens': 'man',
            'cleaning': 'clean', 'using': 'use', 'includes': 'include',
            'included': 'include', 'including': 'include', 'non': 'not'}
_NUMBER_WORDS = {'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
                 'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9',
                 'ten': '10', 'eleven': '11', 'twelve': '12', 'thirteen': '13',
                 'fourteen': '14', 'fifteen': '15', 'sixteen': '16',
                 'seventeen': '17', 'eighteen': '18', 'nineteen': '19',
                 'twenty': '20', 'thirty': '30', 'forty': '40', 'fifty': '50',
                 'sixty': '60', 'seventy': '70', 'eighty': '80', 'ninety': '90'}
_TENS_UNITS = re.compile(r'\b(' + '|'.join(('twenty', 'thirty', 'forty', 'fifty', 'sixty',
                                            'seventy', 'eighty', 'ninety'))
                         + r')[- ](one|two|three|four|five|six|seven|eight|nine)\b')
# Audience labels name the product line, not a value any option group can hold;
# comparing them against a size or count selector can only misfire.
_AUDIENCE = frozenset('women woman mens man kids boys girls toddler toddlers youth '
                      'unisex adult adults baby babies infant seniors'.split())
_QUALIFIERS = frozenset('plus slim tall husky wide narrow'.split())
_COLORS = frozenset('black white red blue navy green yellow orange pink purple gray brown '
                    'tan beige cream gold silver teal maroon burgundy ivory multi multicolor'.split())
_GROUPS = {'colour': 'color', 'color name': 'color', 'size name': 'size',
           'pack': 'quantity', 'count': 'quantity', 'number of items': 'quantity',
           'item package quantity': 'quantity', 'flavour': 'flavor', 'age range': 'age',
           'flavor name': 'flavor', 'flavour name': 'flavor', 'style name': 'style',
           'scent name': 'scent'}
_EQUIVALENTS = (
    ('easy clean', 'easy cleanup', 'simple clean', 'easy maintenance'),
    ('easy use', 'simple use', 'user friendly', 'simple operation', 'easy operate', 'intuitive controls'),
    ('easy install', 'simple installation', 'simple assembly', 'easy assembly'),
    ('easy carry', 'portable', 'convenient carry'),
    ('light weight', 'lightweight', 'ultralight'),
    ('noise cancelling', 'noise canceling', 'noise cancellation'),
)
_NUMBER = r'\d+(?:\.\d+)?'
_LENGTH = r'inches|inch|in|feet|foot|ft|cm|mm'
_LENGTH_FACTORS = {'inch': Decimal('25.4'), 'foot': Decimal('304.8'),
                   'cm': Decimal('10'), 'mm': Decimal('1')}


def _words(text):
    text = str(text).lower().replace('’', "'")
    text = re.sub(r"\b(?:aren|isn|wasn|weren|doesn|don|can|couldn|shouldn|wouldn)'t\b", 'not', text)
    text = re.sub(r'\b(?:high|top|good)\s+quality\b|\btop\s+notch\b', 'quality', text)
    text = re.sub(r'\bsuper\s+(?=soft\b)', '', text)
    text = re.sub(r'(?<=\d)(?=inch|cm\b|mm\b|oz\b)', ' ', text)
    # Number words denote the same quantity as digits ("size nine" ~ "9"), and
    # glued count suffixes split ("3pc" reads as "3 pc" -> "3 piece").
    text = re.sub(r'(?<=\d)(?=[a-z])', ' ', text)
    text = _TENS_UNITS.sub(lambda m: str(int(_NUMBER_WORDS[m.group(1)]) + int(_NUMBER_WORDS[m.group(2)])), text)
    result = []
    for word in re.findall(r'[a-z0-9]+(?:\.[0-9]+)?', text):
        if word == 'in':
            result.append(word)
            continue
        mapped = _ALIASES.get(word, word)
        result.append(_NUMBER_WORDS.get(mapped, mapped))
    return result


def _near(a, b):
    """Equality with at most one character edit on reasonably long words."""
    if a == b:
        return True
    if max(len(a), len(b)) < 5 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def _contains(target_words, actual_words):
    """Every required word appears in the observed label ("brown" in "nomad brown 051")."""
    if not target_words:
        return False
    return all(any(_near(word, actual) for actual in actual_words) for word in target_words)


def _phrase(text):
    return [w for w in _words(text) if w not in _PRAISE]


def _spans(needle, words):
    """Allow only short grammatical bridges, never bag-of-words similarity."""
    for start, word in enumerate(words):
        if not needle or word != needle[0]:
            continue
        end, index = start + 1, 1
        while index < len(needle) and end < len(words):
            if words[end] == needle[index]:
                index += 1
            elif words[end] not in _BRIDGES or end - start >= len(needle) + 3:
                break
            end += 1
        if index == len(needle):
            yield start, end


def _negated(words, start, end):
    prefix = words[max(0, start - 3):start]
    for boundary in ('but', 'and', 'however'):
        if boundary in prefix:
            prefix = prefix[prefix.index(boundary) + 1:]
    if prefix[-2:] == ['not', 'only']:
        prefix = []
    suffix = words[end:end + 3]
    preceding = (any(w in {'no', 'not', 'without', 'neither'} for w in prefix)
                 or prefix[-2:] in (['free', 'of'], ['free', 'from']))
    following = (suffix[:1] == ['free'] or suffix[:2] in (['not', 'include'], ['sold', 'separately'])
                 or suffix[:3] == ['is', 'not', 'include']
                 or bool(re.match(r'^(?:(?:and|or) [a-z]+ ){1,3}free\b', ' '.join(words[end:end + 10]))))
    return bool(preceding) != bool(following)


def _negative_quote(value, quote, instruction):
    if _shared_free(value, quote):
        return quote
    if any(_negated(_words(quote), a, b) for a, b in _spans(_words(value), _words(quote))):
        return quote
    # A model may quote only the last member of "free from gluten, soy and dairy".
    # Expand within that explicit list; never infer exclusions from mere absence.
    pattern = r'\b(?:without|no|not|free\s+(?:from|of))\s+[^.!?;\n]{0,100}?\b' + re.escape(value) + r'\b'
    matches = [m.group() for m in re.finditer(pattern, instruction, re.I)
               if not re.search(r'\b(?:but|with|has|contains|although|instead)\b', m.group(), re.I)]
    if len(matches) != 1:
        raise ValueError('Exclusion is not grounded in the instruction')
    return matches[0]


def _shared_free(value, quote):
    """A shared suffix in a literal noun list: 'sulfate and paraben free'."""
    # Restrict this repair to single-word list members. Do not infer exclusions
    # from 'sulfate shampoo and paraben free' or from a missing ingredient.
    match = re.fullmatch(r'\s*([a-z]+(?:\s*(?:,\s*(?:and\s+)?|and\s+|or\s+)[a-z]+)+)[ -]+free\s*', quote, re.I)
    return bool(match and norm(value) in re.split(r'\s*(?:,|\band\b|\bor\b)\s*', match[1].lower()))


def _ground_quote(quote, instruction):
    if norm(quote) in norm(instruction):
        return quote
    # Repair explicit ellipsis only when it identifies one bounded source span.
    parts = re.split(r'\s*(?:\.{3}|…)\s*', quote)
    if len(parts) < 2 or any(not p for p in parts):
        return quote
    pattern = r'[^.!?\n]{0,160}?'.join(re.escape(p) for p in parts)
    matches = list(re.finditer(pattern, instruction, re.I))
    return matches[0].group() if len(matches) == 1 else quote


def _group(value):
    key = norm(value)
    return _GROUPS.get(key, key)


def _option_value(value):
    words = _phrase(value)
    while len(words) > 1 and words[0] in {'size', 'color', 'quantity', 'option', 'age', 'ages'}:
        words.pop(0)
        if words[:1] == ['of']:
            words.pop(0)
    while len(words) > 1 and words[-1] in {'size', 'color', 'option'}:
        words.pop()
    return ' '.join(words)


def _apparel(value):
    words = _option_value(value).split()
    qualifiers = sorted(w for w in words if w in _QUALIFIERS)
    core = ' '.join(w for w in words if w not in _QUALIFIERS)
    value = re.sub(r'[\s-]', '', core)
    code = None
    if value in {'xs', 'xsmall', 'extrasmall'}:
        code = 'xs'
    elif value in {'s', 'small', 'm', 'medium', 'l', 'large'}:
        code = {'small': 's', 'medium': 'm', 'large': 'l'}.get(value, value)
    else:
        match = re.fullmatch(r'(x+|[2-9]x|extra)(?:l|large)', value)
        if match:
            prefix = match.group(1)
            code = str(int(prefix[0]) if prefix[0].isdigit() else 1 if prefix == 'extra' else len(prefix)) + 'xl'
    # "x-large plus" and "xlarge plus" denote the same fit; qualifiers ride along.
    return '|'.join([code, *qualifiers]) if code else None


def _measurements(value):
    text = str(value).lower().replace('×', 'x').replace('*', ' x ').replace('"', ' inch ')
    # Strip w/h dimension markers so "w45*h56" reads like "45 x 56 inch".
    text = re.sub(r'\b[wh]\s*(?=\d)', '', text)
    text = re.sub(r'\s*\b[wh]\b\s*', ' ', text)
    text = re.sub(rf'(?<![\w.])(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)(?![\w.]|\s*(?:{_LENGTH})\b)',
                  r'\1 x \2 inch', text)
    dims = []
    pattern = rf'(?<![\w.])({_NUMBER})\s*(?:({_LENGTH})\s*)?(?:x|by)\s*({_NUMBER})\s*(?:(?:x|by)\s*({_NUMBER})\s*)?({_LENGTH})(?!\w)'
    for match in re.finditer(pattern, text):
        a, unit_a, b, third, unit_b = match.groups()
        factor_b = _LENGTH_FACTORS[_ALIASES.get(unit_b, unit_b)]
        factor_a = _LENGTH_FACTORS[_ALIASES.get(unit_a, unit_a)] if unit_a else factor_b
        dims.append(('dimensions', Decimal(a) * factor_a, Decimal(b) * factor_b)
                    + ((Decimal(third) * factor_b,) if third else ()))
    if dims:
        return dims
    return [('length', Decimal(m.group(1)) * _LENGTH_FACTORS[_ALIASES.get(m.group(2), m.group(2))])
            for m in re.finditer(rf'(?<![\w.])({_NUMBER})\s*({_LENGTH})(?!\w)', text)]


def _quantity(value):
    text = ' '.join(_words(value))
    match = re.search(r'\b(\d+)\s+(pack|count|piece|pair)\b|\b(pack|count|piece|pair)\s+of\s+(\d+)\b', text)
    if not match:
        return None
    amount, unit = (match[1], match[2]) if match[1] else (match[4], match[3])
    return int(amount), 'pair' if unit == 'pair' else 'count'


def _age(value):
    match = re.search(r'(?<!\d)(\d+)\s*(?:-|to)\s*(\d+)(?!\d)', str(value).lower())
    return tuple(map(int, match.groups())) if match else None


def _facet(value):
    words = _option_value(value).split()
    if _apparel(value) or _measurements(value):
        return 'size'
    if _quantity(value):
        return 'quantity'
    if re.search(r'\bage[s]?\b|\byears?\b', str(value), re.I) and _age(value):
        return 'age'
    if words and (set(words) <= _COLORS or (words[0] in {'multi', 'multicolor'} and len(words) == 2 and words[1].isdigit())):
        return 'color'
    return ''


def _option_match(selected, value, family=''):
    """Tri-state comparison: absence of a readable specification is not a match."""
    if set(_option_value(value).split()) <= _AUDIENCE:
        return None  # Audience labels are not values any option group can express.
    if re.search(r'\b(?:at least|at most|under|over|more than|less than)\b', str(value), re.I):
        return None  # Unsupported comparative specifications must not become exact equality.
    wanted_size = _apparel(value)
    if wanted_size:
        actual = _apparel(selected)
        return actual == wanted_size if actual else None
    wanted_measure = _measurements(value)
    if wanted_measure:
        actual = _measurements(selected)
        if actual:
            if set(actual) & set(wanted_measure):
                return True
            # A single stated length matches the dimension pair that contains it
            # (a "50 inches" requirement and a 50"x63" variant).
            wanted_numbers = {number for dim in wanted_measure for number in dim[1:]}
            actual_numbers = {number for dim in actual for number in dim[1:]}
            if len(wanted_numbers) == 1 and wanted_numbers <= actual_numbers:
                return True
            return False
        return None
    wanted_quantity = _quantity(value)
    if wanted_quantity:
        actual = _quantity(selected)
        if actual:
            return actual == wanted_quantity
        if family == 'quantity' and str(selected).strip().isdigit():
            return (int(selected), 'count') == wanted_quantity
        return None
    if family == 'age' and _age(value):
        actual = _age(selected)
        return actual == _age(value) if actual else None
    # "X colored" names the color X; drop the trailing descriptor before comparing.
    target = re.sub(r'\s*colou?red$', '', _option_value(value))
    actual = _option_value(selected)
    if family == 'color':
        # Compound colors describe one label, not separate exclusive selections.
        target = ' '.join(w for w in target.split() if w not in {'and', 'to'})
        actual = ' '.join(w for w in actual.split() if w not in {'and', 'to'})
    if family == 'color' and _facet(target) == 'color':
        # Ignore catalogue enumeration prefixes, but retain requested variant IDs.
        actual = _option_value(re.sub(r'^\d+\s*[-_:]\s*', '', str(selected).lower()))
        aliases = {'navy blue': 'navy', 'multi color': 'multicolor'}
        if aliases.get(actual, actual) == aliases.get(target, target):
            return True
        # A plain color word is satisfied by the variant built around it
        # ("brown" ~ "nomad brown(051)"), but distinct hues stay distinct.
        return _contains(target.split(), actual.split())
    if any(True for _ in _spans(target.split(), actual.split())):
        return True
    return _contains(target.split(), actual.split())


def option_groups_for(constraint, state):
    """Option-field groups bound by this constraint on the current page."""
    groups, family = _option_groups(constraint, state)
    return sorted(groups), family


def option_matches(label, value, family=''):
    return _option_match(label, value, family)


def rank_option_labels(labels, value, family=''):
    """Order clickable option labels from best to worst match for a required value."""
    def rank(label):
        if _option_match(label, value, family) is True:
            return (0, 0)
        overlap = len(set(_phrase(value)) & set(_phrase(label)))
        return (1, -overlap)
    return sorted(labels, key=rank)


def joint_option_plan(task, state, allowed):
    """Maximize jointly supported requirements, preserving current matches.

    A label covers constraints, not a single greedily chosen field. Collapsing
    labels with identical coverage keeps large catalog selectors inexpensive.
    """
    requirements, unbound = [], []
    for c in task.constraints if task else []:
        if c.kind == 'option' and c.ambiguous:
            unbound.append(c.id)
        if c.kind in {'option', 'attribute'} and c.polarity == 'positive' and not c.ambiguous:
            groups, family = option_groups_for(c, state)
            if groups:
                requirements.append((c, groups, family))
            elif c.kind == 'option':
                unbound.append(c.id)
    inventory = state.get('option_types', {})
    selected = state.get('options', {})

    def coverage(group, label):
        return sum(1 << i for i, (c, groups, family) in enumerate(requirements)
                   if label is not None and group in groups
                   and option_matches(label, c.value, family) is True)

    groups = list(dict.fromkeys(g for _, gs, _ in requirements for g in gs))
    current = 0
    for group in groups:
        current |= coverage(group, selected.get(group))
    # mask -> (number of changed fields, target selections)
    plans = {0: (0, {})}
    for group in groups:
        old = selected.get(group)
        choices = {coverage(group, old): (0, old)}
        for label, field in inventory.items():
            mask = coverage(group, label)
            if field != group or not mask or f'click[{label}]' not in allowed:
                continue
            cost = int(label != old)
            if mask not in choices or cost < choices[mask][0]:
                choices[mask] = (cost, label)
        combined = {}
        for mask, (cost, labels) in plans.items():
            for extra, (delta, label) in choices.items():
                total = mask | extra
                value = (cost + delta, {**labels, group: label})
                if total not in combined or value[0] < combined[total][0]:
                    combined[total] = value
        # Bound pathological model output without inventing an approximate match.
        if len(combined) > 4096:
            return {'action': '', 'complete': False, 'feasible': False, 'reason': 'option_plan_limit',
                    'required': [c.id for c, _, _ in requirements] + unbound,
                    'unbound': unbound, 'unmatched': [], 'pending': [c.id for c, _, _ in requirements]}
        plans = combined
    feasible = {mask: value for mask, value in plans.items() if mask & current == current}
    best = max(feasible, key=lambda mask: (mask.bit_count(), -feasible[mask][0]))
    action = ''
    if best.bit_count() > current.bit_count():
        for group, label in feasible[best][1].items():
            if label is None or label == selected.get(group):
                continue
            after = coverage(group, label)
            for other in groups:
                if other != group:
                    after |= coverage(other, selected.get(other))
            # Preserve all current matches. An equal-coverage preparation click
            # reduces the minimum number of changes to the better joint plan.
            if after & current == current:
                action = f'click[{label}]'
                break
    unresolved = [c.id for i, (c, _, _) in enumerate(requirements) if not best & (1 << i)]
    pending = [c.id for i, (c, _, _) in enumerate(requirements) if not current & (1 << i)]
    complete = not unbound and not pending
    return {'action': action, 'complete': complete, 'feasible': not unbound and not unresolved,
            'required': [c.id for c, _, _ in requirements] + unbound,
            'unbound': unbound, 'unmatched': unresolved, 'pending': pending,
            'reason': 'incompatible_options' if unresolved else 'unbound_options' if unbound
                      else 'pending_selection' if pending else ''}


def _option_groups(c, state):
    available = set(state.get('option_types', {}).values()) | set(state.get('options', {}))
    family = _group(c.group) or _facet(c.value)
    direct = {g for g in available if _group(g) == family} if family else set()
    if direct:
        return direct, family
    # WebShop frequently places pack counts and age ranges under a Size selector.
    if family in {'quantity', 'age'}:
        typed = {g for label, g in state.get('option_types', {}).items()
                 if _group(g) == 'size' and (_quantity(label) if family == 'quantity' else _age(label))}
        if typed:
            return typed, family
    matching = {g for label, g in state.get('option_types', {}).items()
                if _option_match(label, c.value, family) is True}
    if family:
        # Some catalogs put a count or style under Color. A unique, trusted
        # label match can bind that role; ambiguous cross-field matches cannot.
        return (matching if len(matching) == 1 else set()), family
    return matching, family


def _text_status(c, text):
    if c.kind == 'product' and norm(c.value) in {'something', 'anything', 'item', 'product', 'thing'}:
        return 'unknown', ''
    needle = [w for w in _phrase(c.value) if w not in _BRIDGES]
    negative = c.polarity == 'negative'
    if needle[:1] in (['not'], ['without'], ['no']):
        needle, negative = needle[1:], not negative
    if needle[-1:] == ['free']:
        needle, negative = needle[:-1], not negative
    if not needle:
        return 'unknown', ''
    # Shared-head coordination: "easy clean and use" keeps both requirements.
    if needle[:1] == ['easy'] and 'and' in needle:
        parts = ' '.join(needle[1:]).split(' and ')
        checks = [_text_status(Constraint(c.id, c.kind, 'easy ' + p, c.source_quote,
                                         polarity=c.polarity), text) for p in parts]
        return next((x for x in checks if x[0] == 'violated'),
                    ('satisfied', '; '.join(x[1] for x in checks)) if all(x[0] == 'satisfied' for x in checks)
                    else ('unknown', ''))
    forms = [needle]
    for group in _EQUIVALENTS:
        if ' '.join(needle) in group:
            forms = [p.split() for p in group]
            break
    supported = []
    inclusion = bool(re.search(r'\binclud(?:es?|ed|ing)\b', c.source_quote, re.I)) and c.kind != 'product'
    for line in re.split(r'[\n;.!?](?!\d)', text):
        expanded = re.sub(r'\b(easy|simple)\s+(?:to\s+)?(clean|use|install)\s+and\s+(clean|use|install)\b',
                          r'\1 \2 and \1 \3', line, flags=re.I)
        words = _phrase(expanded)
        for form in forms:
            for start, end in _spans(form, words):
                negated = _negated(words, start, end)
                if negated != negative:
                    return 'violated', line.strip()[:500]
                if inclusion and not negative:
                    prefix = words[max(0, start - 12):start]
                    includes = max([i for i, w in enumerate(prefix) if w in {'include', 'contains', 'with', 'bundle'}] or [-1])
                    compatible = max([i for i, w in enumerate(prefix) if w in {'compatible', 'for', 'requires', 'fits'}] or [-1])
                    if includes < 0 or compatible >= includes or 'compatible' in prefix[max(0, includes - 2):includes]:
                        continue
                supported.append(line.strip()[:500])
    if supported:
        return 'satisfied', supported[0]
    if c.kind == 'product' and c.polarity == 'positive':
        return _product_status(c.value, text)
    return 'unknown', ''


def _product_status(value, text):
    """Title word order/inflection may vary; retain every concrete modifier.

    This is deliberately confined to product identity. Attribute negation and
    numerical/selected-option checks retain their stricter existing rules.
    """
    plurals = {'sneakers': 'sneaker', 'soles': 'sole', 'bottles': 'bottle',
               'candles': 'candle', 'beds': 'bed', 'curtains': 'curtain',
               'shorts': 'short', 'leggings': 'legging', 'jeans': 'jean',
               'extensions': 'extension'}
    ignored = _BRIDGES | {'for', 'with', 'from', 'in', 'and', 'by'}

    def words(s):
        s = re.sub(r"['’]s\b", '', str(s).lower())
        s = re.sub(r'\bbook\s+case\b', 'bookcase', s)
        return [plurals.get(w, w) for w in _phrase(s) if w not in ignored]

    wanted = words(value)
    if not wanted or set(wanted) & {'no', 'not', 'without', 'free'}:
        return 'unknown', ''
    for line in re.split(r'[\n;.!?](?!\d)', text):
        actual = words(line)
        # Short names retain phrase order. Longer titles permit reordered
        # modifiers only inside a bounded span, never anywhere in a paragraph.
        found = (any(_spans(wanted, actual)) if len(wanted) <= 2 else
                 any(set(wanted) <= set(actual[start:start + len(wanted) + 3])
                     for start in range(len(actual))))
        if (found and not set(actual) & {'no', 'not', 'without', 'free'}
                and not re.search(r'\b(?:compatible with|accessor(?:y|ies) for|replacement for)\b', line, re.I)):
            return 'satisfied', line.strip()[:500]
    return 'unknown', ''


def price_status(constraint, text):
    """A range proves a bound only when its entire interval satisfies it."""
    match = re.search(r'Price\s*:\s*\$?\s*([\d,]+(?:\.\d+)?)'
                      r'(?:\s*(?:to|[-–])\s*\$?\s*([\d,]+(?:\.\d+)?))?', text, re.I)
    if not match:
        return 'unknown', ''
    low = Decimal(match[1].replace(',', ''))
    high = Decimal((match[2] or match[1]).replace(',', ''))
    bound = Decimal(constraint.value)
    if low > high:
        return 'unknown', match[0]
    checks = [ {'<': p < bound, '<=': p <= bound, '>': p > bound, '>=': p >= bound}[constraint.operator]
               for p in (low, high)]
    return ('satisfied' if all(checks) else 'violated' if not any(checks) else 'unknown'), match[0]


@dataclass
class Constraint:
    id: str
    kind: str
    value: str
    source_quote: str
    group: str = ''
    polarity: str = 'positive'
    operator: str = '<'
    ambiguous: bool = False


@dataclass
class TaskSpec:
    instruction: str
    constraints: list[Constraint]

    @classmethod
    def from_dict(cls, data, instruction):
        if not isinstance(instruction, str) or not norm(instruction):
            raise ValueError('Task instruction must be nonempty text')
        if not isinstance(data, dict) or not isinstance(data.get('constraints'), list):
            raise ValueError('Task spec constraints must be a JSON array')
        constraints, seen_ids, seen_requirements = [], set(), set()
        for i, row in enumerate(data['constraints']):
            if not isinstance(row, dict):
                raise ValueError(f'Constraint {i} must be a JSON object')
            try:
                c = Constraint(**row)
            except TypeError:
                raise ValueError(f'Constraint {i} has missing or unsupported fields') from None
            for name in ('id', 'kind', 'source_quote', 'group', 'polarity', 'operator'):
                if not isinstance(getattr(c, name), str):
                    raise ValueError(f'Constraint {i} {name} must be text')
            c.kind = c.kind.strip().lower()
            if type(c.ambiguous) is not bool or (c.ambiguous and c.kind in {'product', 'price'}):
                raise ValueError('Ambiguity is only supported for advisory specifications')
            alias_group = c.kind if c.kind in {'color', 'size', 'quantity', 'flavor', 'scent', 'style', 'age'} else ''
            # Some compatible models emit semantically narrower field names instead of
            # the requested enum. Canonicalize the schema without dropping requirements.
            c.kind = {'use': 'attribute', 'audience': 'attribute', 'material': 'attribute',
                      'brand': 'attribute', 'feature': 'attribute', 'color': 'option',
                      'size': 'option', 'quantity': 'option', 'flavor': 'option',
                      'scent': 'option', 'style': 'option', 'age': 'option'}.get(c.kind, c.kind)
            if c.kind == 'price':
                if type(c.value) not in (str, int, float):
                    raise ValueError('Price must be numeric text or a JSON number')
                try:
                    number = Decimal(str(c.value))
                except InvalidOperation as exc:
                    raise ValueError('Invalid numeric price') from exc
                # Restore the exact numeric spelling from its supporting source span.
                # 50, 50.0 and 50.00 denote the same bound; 50 and 500 do not.
                if not number.is_finite() or number < 0:
                    raise ValueError('Price must be finite and nonnegative')
                matches = [value for value in re.findall(r'(?<![\d.,])[-+]?\d+(?:\.\d+)?(?!\d|[.,]\d)', c.source_quote)
                           if Decimal(value) == number]
                if not matches:
                    raise ValueError(f'Constraint {i} price is not grounded in its quote')
                c.value = matches[0]
            elif not isinstance(c.value, str):
                raise ValueError(f'Constraint {i} value must be text')
            if c.kind not in {'product', 'attribute', 'option', 'price'} or c.polarity not in {'positive', 'negative'}:
                raise ValueError(f'Unsupported constraint {i}')
            c.source_quote = _ground_quote(c.source_quote, instruction)
            base = re.sub(r'[\s-]+free$', '', c.value, flags=re.I)
            if c.kind != 'price' and base != c.value and _shared_free(base, c.source_quote):
                c.value, c.polarity = base, 'negative'
            if c.polarity == 'negative':
                # Negative values name the excluded object; contractions remain in the quote.
                c.value = re.sub(r'^(?:not|non|without|no)[\s-]+', '', c.value, flags=re.I)
                c.value = re.sub(r'^free\s+(?:from|of)\s+', '', c.value, flags=re.I)
                c.value = re.sub(r'[\s-]+free$', '', c.value, flags=re.I)
            if not c.id.strip() or not norm(c.value) or not norm(c.source_quote) or norm(c.source_quote) not in norm(instruction):
                raise ValueError(f'Constraint {i} has no instruction-grounded quote')
            if norm(c.value) not in norm(c.source_quote):
                raise ValueError(f'Constraint {i} value is not grounded in its quote')
            if c.kind == 'price':
                if c.operator not in {'<', '<=', '>', '>='} or c.polarity != 'positive':
                    raise ValueError('Invalid price comparator')
                quote = norm(c.source_quote)
                patterns = {'<': r'\b(lower than|less than|under|below)\b',
                            '<=': r'\b(at most|no more than|not more than|up to)\b',
                            '>': r'\b(more than|greater than|above|over)\b',
                            '>=': r'\b(at least|no less than|not less than)\b'}
                if not re.search(patterns[c.operator], quote):
                    raise ValueError('Price operator not supported by its source quote')
            else:
                if c.polarity == 'negative' and not c.ambiguous:
                    c.source_quote = _negative_quote(c.value, c.source_quote, instruction)
                if c.kind != 'product':
                    c.group = _group(c.group or alias_group) or _facet(c.value)
                    if c.group == 'age' and not (_age(c.value) or set(_words(c.value + ' ' + c.source_quote))
                                                & (_AUDIENCE | {'old', 'age', 'aged', 'year', 'years', 'month', 'months'})):
                        c.group, c.kind = '', 'attribute'
                    if c.group:
                        c.kind = 'option'
                    elif re.search(r'\binclud(?:es?|ed|ing)\b', c.source_quote, re.I):
                        c.kind = 'attribute'
            if c.id in seen_ids:
                raise ValueError('Duplicate constraint IDs')
            seen_ids.add(c.id)
            # Remove only validated, purely subjective requirements and exact duplicates.
            # Mixed phrases retain the objective property and their original provenance.
            if c.kind == 'attribute' and c.polarity == 'positive' and not _phrase(c.value):
                continue
            if c.kind != 'product' and c.kind != 'price' and norm(c.value) in {'over', 'for', 'with', 'in', 'color', 'size'}:
                # Retain the original phrase for diagnosis without treating grammar
                # or a field name as a selectable value.
                c.ambiguous = True
            key = (c.kind, norm(c.value), c.group, c.polarity, c.operator if c.kind == 'price' else '')
            if key in seen_requirements:
                continue
            seen_requirements.add(key)
            constraints.append(c)
        if not constraints or not any(c.kind == 'product' and _phrase(c.value) for c in constraints):
            raise ValueError('Task spec needs at least one grounded product constraint')
        return cls(instruction, constraints)

    def to_dict(self):
        return asdict(self)






@dataclass
class ProgressState:
    step: int
    page: str
    asin: str
    options: dict
    current: dict
    evidence: list
    new_evidence: list
    gained: list
    lost: list
    unresolved: list
    signature: str
    subgoal: str
    useful: bool
    invalid: bool
    exploration: bool = False
    # Observation fact, independent of the scheduler's exploration allowance.
    new_candidate_ids: list[str] = field(default_factory=list)

    def to_dict(self):
        return {**asdict(self), 'new_candidate_count': len(self.new_candidate_ids)}


class SemanticTracker:
    def __init__(self, task):
        self.task = task
        self.knowledge = {}  # (product, selected variant, constraint) -> latest observed status
        self.evidence = {}   # immutable historical observations, never used as current options
        self.previous = None
        self.goal_frontier = {}  # maximum number of simultaneously satisfied facts per product
        self.option_schemas = {}  # observed field inventories, never historical selected values
        self.visited_tabs = {}    # asin -> detail tabs already read, across all variants
        self.tab_inventory = {}   # asin -> detail tabs offered by the item page
        self.product_facts = {}   # (asin, constraint) -> non-option attribute evidence
        self.unverifiable = set() # (asin, constraint id) absent from every read page of that product
        self.seen_candidates = set()
        self.exploration_pages = 0

    def observed_tabs(self, state):
        return set(self.visited_tabs.get(state.get('asin', ''), set()))

    def pending_verification_tabs(self, state):
        # Reviews are subjective corroboration, not required product specifications.
        tabs = self.tab_inventory.get(state.get('asin', ''), set())
        return [tab for tab in ('Description', 'Features', 'Attributes')
                if tab in tabs and tab not in self.observed_tabs(state)]

    def _status(self, c, state):
        if c.ambiguous:
            return 'unknown', ''
        text = state.get('content_text', '')
        options = state.get('options', {})
        if c.kind == 'price':
            return price_status(c, text)
        groups, family = _option_groups(c, state) if c.kind != 'product' else (set(), '')
        if groups:
            selected = [(g, options[g]) for g in sorted(groups) if g in options]
            if not selected:
                return 'unknown', ''
            matches = []
            for group, value in selected:
                match = _option_match(value, c.value, family)
                if match is None and any(g == group and _option_match(label, c.value, family) is True
                                         for label, g in state.get('option_types', {}).items()):
                    match = False  # A different option was selected in the same exclusive field.
                matches.append(match)
            match = True if True in matches else None if None in matches else False
            if match is None:
                return 'unknown', ''
            ok = match if c.polarity == 'positive' else not match
            return ('satisfied' if ok else 'violated'), 'selected: ' + ', '.join(f'{g}={v}' for g, v in selected)
        if family in {'size', 'quantity', 'age'}:
            for line in text.splitlines():
                if _option_match(line, c.value, family) is True and not set(_words(line)) & {'not', 'no', 'without'}:
                    return ('satisfied' if c.polarity == 'positive' else 'violated'), line[:500]
            return _text_status(c, text)
        if c.kind == 'option':
            return 'unknown', ''  # Text cannot establish an unbound selection.
        return _text_status(c, text)

    def observe(self, state, step, invalid=False):
        page, asin = state.get('page_type', 'init'), state.get('asin', '')
        if asin and not invalid:
            if page == 'item' or state.get('option_types'):
                self.option_schemas[asin] = dict(state.get('option_types', {}))
            elif page == 'item_sub':
                state = {**state, 'option_types': self.option_schemas.get(asin, {})}
        options = dict(state.get('options', {}))
        variant = json.dumps(options, sort_keys=True)
        current = {c.id: 'unknown' for c in self.task.constraints}
        new, exploration = [], False
        new_candidate_ids = []
        if page == 'search' and not invalid:
            candidates = set(state.get('products', {})) | set(state.get('asins', []))
            new_candidate_ids = sorted(candidates - self.seen_candidates)
            exploration = bool(new_candidate_ids) and self.exploration_pages < 3
            if exploration:
                self.exploration_pages += 1
            self.seen_candidates.update(candidates)
            for candidate, title in state.get('products', {}).items():
                for c in self.task.constraints:
                    if c.kind != 'product' or c.polarity != 'positive' or _text_status(c, title)[0] != 'satisfied':
                        continue
                    # Relevant, newly discovered candidates are useful exploration evidence;
                    # search snippets never prove a purchase constraint is satisfied.
                    eid = hashlib.sha256(json.dumps([candidate, c.id, 'candidate']).encode()).hexdigest()[:20]
                    if eid not in self.evidence:
                        row = {'id': eid, 'asin': candidate, 'options': {}, 'constraint': c.id,
                               'status': 'candidate', 'quote': title, 'step': step, 'page': page}
                        self.evidence[eid] = row
                        new.append(row)
        if page in {'item', 'item_sub'} and asin:
            if not invalid:
                if page == 'item_sub' and state.get('subpage'):
                    self.visited_tabs.setdefault(asin, set()).add(state['subpage'])
                elif page == 'item' and 'clickables' in state:
                    tabs = {'Description', 'Features', 'Reviews', 'Attributes'} & set(state.get('clickables', []))
                    self.tab_inventory.setdefault(asin, set()).update(tabs)
            for c in self.task.constraints:
                status, quote = self._status(c, state)
                key = (asin, variant, c.id)
                static_attribute = c.kind == 'attribute' and not _option_groups(c, state)[0]
                if status != 'unknown' and not invalid:
                    self.knowledge[key] = (status, quote)
                    if static_attribute:
                        self.product_facts[(asin, c.id)] = (status, quote)
                # Actual selection must always be recomputed, not restored from historical evidence.
                if c.kind != 'product' and _option_groups(c, state)[0]:
                    current[c.id] = status
                else:
                    current[c.id] = self.knowledge.get(key, ('unknown', ''))[0]
                    if static_attribute and status == 'unknown':
                        current[c.id] = self.product_facts.get((asin, c.id), ('unknown', ''))[0]
            for c in self.task.constraints:
                if (c.kind == 'attribute' and not c.ambiguous and current[c.id] == 'unknown'
                        and not _option_groups(c, state)[0] and not invalid
                        and (asin, c.id) not in self.unverifiable
                        and asin in self.tab_inventory
                        and not self.pending_verification_tabs(state)):
                    # Read the available specification tabs once per product. No
                    # requirement to re-read after selecting a variant or read reviews.
                    # A page offering no specification tabs is already exhausted.
                    self.unverifiable.add((asin, c.id))
                if current[c.id] == 'unknown' and (asin, c.id) in self.unverifiable:
                    current[c.id] = 'unverifiable'
            relevant = any(current[c.id] in {'satisfied', 'violated'} for c in self.task.constraints
                           if c.kind != 'price' and not c.ambiguous)
            if relevant and not invalid:
                for c in self.task.constraints:
                    status = current[c.id]
                    if status == 'unknown':
                        continue
                    _, quote = self.knowledge.get((asin, variant, c.id),
                               self.product_facts.get((asin, c.id), (status, 'current selection')))
                    if status == 'unverifiable':
                        quote = 'No evidence in available product specification tabs (read once per product)'
                    # Rephrasing/corroborating an already resolved claim does not reduce
                    # uncertainty again. Keep the first supporting quote as provenance.
                    eid = hashlib.sha256(json.dumps([asin, c.id, status], sort_keys=True).encode()).hexdigest()[:20]
                    if eid not in self.evidence:
                        row = {'id': eid, 'asin': asin, 'options': options, 'constraint': c.id,
                               'status': status, 'quote': quote, 'step': step, 'page': page}
                        self.evidence[eid] = row
                        new.append(row)
        prev = self.previous
        if page == 'end' and prev and prev.asin == asin:
            current = dict(prev.current)
        # Goal identity includes object/variant: evidence from a different candidate is not completion.
        comparable = prev is not None and prev.asin == asin and bool(asin)
        gained = [k for k, v in current.items() if v == 'satisfied' and (not comparable or prev.current.get(k) != 'satisfied')]
        lost = [k for k, v in (prev.current.items() if prev else []) if v == 'satisfied' and (not comparable or current.get(k) != 'satisfied')]
        if not comparable:
            # Candidate switching is useful only when it resolves previously unknown task evidence.
            gained = [k for k in gained if any(e['constraint'] == k for e in new)]
        # Unverifiable requirements must not keep the episode in verify loops.
        unresolved = [k for k, v in current.items() if v in {'unknown', 'violated'}]
        subgoal = ('complete' if page == 'end' else 'search' if page == 'init' else 'choose_candidate' if page == 'search'
                   else 'verify_candidate' if unresolved else 'purchase')
        # Ignore wording, thoughts, and query spelling; retain task-relevant state.
        signature = json.dumps([page, asin, sorted(options.items()), sorted(current.items()),
                                state.get('subpage', ''), state.get('page_num', 1),
                                sorted(state.get('asins', [])) if page == 'search' else []], sort_keys=True)
        satisfied_count = sum(v == 'satisfied' for v in current.values())
        relevant = any(current[c.id] == 'satisfied' for c in self.task.constraints
                       if c.kind != 'price' and not c.ambiguous)
        goal_advance = bool(asin) and relevant and satisfied_count > self.goal_frontier.get(asin, 0)
        self.goal_frontier[asin] = max(satisfied_count, self.goal_frontier.get(asin, 0))
        result = ProgressState(step, page, asin, options, current, list(self.evidence.values()), new,
                               gained, lost, unresolved, signature, subgoal,
                               bool(new or goal_advance) and not invalid, invalid, exploration,
                               new_candidate_ids=new_candidate_ids)
        self.previous = result
        return result
