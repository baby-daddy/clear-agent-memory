"""Conservative SQL output lineage for evaluator-only column alignment.

No matching by cell values, output aliases, or best-scoring permutations. Forms
whose lineage cannot be resolved retain positional evaluation.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import re
from typing import Mapping, Sequence

from sql_task_validation import outer_projection, sql_tokens

SCORING_VERSION = 'semantic-column-alignment-v2-inner-join'
SCORING_PROTOCOL = {
    'scoring_version': SCORING_VERSION,
    'scoring': 'Align proven SQL output meanings unless column order is explicit; multiset IoU times normalized Kendall tau; success iff abs(reward - 1) < 1e-8',
    'column_order': 'Strict when explicitly requested or strict_column_order=true; otherwise align by SQL lineage, with positional fallback for unsupported SQL',
    'join_equivalence': 'Direct conjunctive INNER JOIN ON equalities proven in both SQL queries, including transitive equality; no outer-join or cross-scope inference',
    'row_order': 'Unchanged: normalized Kendall tau on matching row occurrences',
}
_END = {'WHERE', 'GROUP', 'HAVING', 'ORDER', 'LIMIT', 'WINDOW', 'UNION', 'EXCEPT', 'INTERSECT', ';'}
_JOIN = {'JOIN', 'LEFT', 'RIGHT', 'FULL', 'INNER', 'OUTER', 'CROSS', 'NATURAL', 'ON', 'USING', 'INDEXED', 'NOT'}
_FUNCTIONS = {'COUNT', 'SUM', 'AVG', 'MIN', 'MAX', 'TOTAL', 'ROUND', 'ABS', 'CAST',
              'COALESCE', 'IFNULL', 'NULLIF', 'LOWER', 'UPPER', 'LENGTH', 'SUBSTR', 'SUBSTRING',
              'TRIM', 'LTRIM', 'RTRIM', 'REPLACE', 'PRINTF'}
_WORDS = {'DISTINCT', 'ALL', 'AS', 'INTEGER', 'INT', 'REAL', 'NUMERIC', 'TEXT', 'BLOB',
          'CASE', 'WHEN', 'THEN', 'ELSE', 'END', 'NULL', 'TRUE', 'FALSE', 'IS', 'NOT',
          'AND', 'OR', 'IN', 'LIKE', 'BETWEEN', 'COLLATE', 'NOCASE', 'BINARY', 'RTRIM'}


def explicit_column_order(question: str) -> bool:
    text = re.sub(r"'[^']*'|\"[^\"]*\"", ' ', question or '')
    # Ordering records by values is independent of the SELECT-list order.
    # Preserve a later sentence/clause that separately orders output columns.
    text = re.sub(
        r'\b(?:order(?:ed)?|sort(?:ed)?)\s+(?:(?:the\s+)?(?:rows|records|results)\s+)?'
        r'(?:first\s+)?by\b.*?(?=[.;?!。？！]|,\s*(?:(?:and|then)\s+)?'
        r'(?:return|output|display|show|list|select|provide)\b|$)',
        ' ', text, flags=re.I)
    patterns = [
        r'\b(?:in\s+(?:this|that|the\s+(?:following|specified|given))\s+order|respectively)\b',
        r'\b(?:columns?|fields?|output)\s+(?:order|sequence)\b',
        r'\b(?:first|second|third|last|1st|2nd|3rd)\s+(?:output\s+)?(?:column|field)\b',
        r'\b(?:column|field)\s*(?:1|2|3|one|two|three)\b',
        r'\b(?:return|output|display|show|list|select|provide)\b[^.?!]*\b(?:then|followed\s+by)\b',
        r'(?:按|按照)(?:以下|如下|指定|给定)?(?:的)?(?:列|字段)?顺序(?:输出|返回|显示|列出)',
        r'(?:输出|返回|显示|列出)[^。？！]*?(?:按|按照)(?:以下|如下|指定|给定)?(?:的)?(?:列|字段)?顺序',
        r'依次(?:输出|返回|显示|列出)|(?:输出|返回|显示|列出)[^。？！]*?依次',
        r'第[一二三四五六七八九十\d]+(?:个)?(?:输出)?(?:列|字段)',
        r'(?:列|字段)(?:的)?(?:顺序|次序)',
        r'先(?:输出|返回|显示|列出)[^。？！]*?(?:再|然后)',
        r'(?:按|按照)[^。？！]{0,100}顺序(?:输出|返回|显示|列出)',
    ]
    return any(re.search(p, text, re.I) for p in patterns)


def _identifier(text):
    return bool(re.fullmatch(r'[A-Za-z_][\w$]*|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]', text))


def _name(text):
    if text[:1] in ('"', '`', "'", '['):
        closing = ']' if text[0] == '[' else text[0]
        return text[1:-1].replace(closing * 2, closing).casefold()
    return text.casefold()


def _closing(tokens, start):
    return next((i for i in range(start + 1, len(tokens))
                 if tokens[i].text == ')' and tokens[i].depth == tokens[start].depth), None)


def _expression_alias(expression):
    tokens = sql_tokens(expression)
    alias = next((i for i, t in enumerate(tokens) if t.depth == 0 and t.upper == 'AS'), None)
    if alias is not None:
        if alias + 2 != len(tokens):
            return [], None
        return tokens[:alias], _name(tokens[-1].text)
    if (len(tokens) > 1 and tokens[-1].depth == 0 and _identifier(tokens[-1].text)
            and tokens[-1].upper not in _WORDS | _END | _JOIN):
        if (len(tokens) == 2 or tokens[-2].text == ')' or tokens[-2].upper == 'END'
                or (len(tokens) == 4 and tokens[1].text == '.')):
            return tokens[:-1], _name(tokens[-1].text)
    return tokens, None


@dataclass(frozen=True)
class Projection:
    outputs: tuple[tuple[str, tuple], ...]
    origins: frozenset[str]
    equalities: frozenset[tuple[tuple, tuple]] = frozenset()


def _unparenthesized(tokens):
    while tokens and tokens[0].text == '(' and _closing(tokens, 0) == len(tokens) - 1:
        tokens = tokens[1:-1]
    return tokens


def _conjunctive_equalities(tokens, resolve):
    """Only direct column = column predicates that hold for every joined row."""
    # Avoid treating AND in BETWEEN/CASE, or equality in a subquery/OR branch,
    # as an unconditional constraint of this query's output rows.
    if any(t.upper in {'OR', 'NOT', 'BETWEEN', 'CASE', 'SELECT'} for t in tokens):
        return set()
    tokens = _unparenthesized(tokens)
    if not tokens:
        return set()
    depth = tokens[0].depth
    splits = [i for i, t in enumerate(tokens) if t.depth == depth and t.upper == 'AND']
    if splits:
        edges, start = set(), 0
        for end in splits + [len(tokens)]:
            edges.update(_conjunctive_equalities(tokens[start:end], resolve))
            start = end + 1
        return edges

    equals = [i for i, t in enumerate(tokens) if t.depth == depth and t.text == '=']
    if not equals or len(equals) > 2 or equals[-1] - equals[0] != len(equals) - 1:
        return set()

    def column(operand):
        operand = _unparenthesized(operand)
        if not operand or len(operand) % 2 == 0:
            return None
        if (any(not _identifier(t.text) for t in operand[::2])
                or any(t.text != '.' for t in operand[1::2])):
            return None
        key = resolve([_name(t.text) for t in operand[::2]])
        return key if key and key[0] == 'column' else None

    left, right = column(tokens[:equals[0]]), column(tokens[equals[-1] + 1:])
    if left and right and left[1] != right[1]:
        return {tuple(sorted((left, right)))}
    return set()


def _inner_join_equalities(tokens, from_index, resolve):
    modifiers = {'LEFT', 'RIGHT', 'FULL', 'OUTER', 'INNER', 'CROSS', 'NATURAL'}
    boundaries = _END | modifiers | {'JOIN', 'USING'}
    edges, inner = set(), False
    i = from_index + 1
    while i < len(tokens):
        t = tokens[i]
        if t.depth != 0:
            i += 1
            continue
        if t.upper in _END:
            break
        if t.upper == 'JOIN':
            j, qualifiers = i - 1, set()
            while j > from_index and tokens[j].depth == 0 and tokens[j].upper in modifiers:
                qualifiers.add(tokens[j].upper)
                j -= 1
            inner = qualifiers <= {'INNER'}
        elif t.text == ',':
            inner = False
        elif t.upper == 'ON':
            end = i + 1
            while end < len(tokens) and not (tokens[end].depth == 0 and
                    (tokens[end].upper in boundaries or tokens[end].text == ',')):
                end += 1
            if inner:
                edges.update(_conjunctive_equalities(tokens[i + 1:end], resolve))
            i = end
            continue
        i += 1
    return frozenset(edges)


def _shared_equivalence_map(agent, gold):
    """Intersect independently proven equivalence classes; never pool proofs."""
    def components(edges):
        graph = defaultdict(set)
        for left, right in edges:
            graph[left].add(right)
            graph[right].add(left)
        result = {}
        for start in graph:
            if start in result:
                continue
            found, pending = set(), [start]
            while pending:
                key = pending.pop()
                if key not in found:
                    found.add(key)
                    pending.extend(graph[key] - found)
            group = frozenset(found)
            result.update((key, group) for key in found)
        return result

    a, g = components(agent.equalities), components(gold.equalities)
    result = {}
    for key in a.keys() & g.keys():
        shared = a[key] & g[key]
        if len(shared) > 1:
            result[key] = min(shared)
    return result


def _normalize_equivalent_columns(key, equivalents):
    if key[0] == 'column':
        return equivalents.get(key, key)
    if key[0] == 'expression':
        return ('expression', tuple(_normalize_equivalent_columns(item, equivalents)
                                    if isinstance(item, tuple) else item for item in key[1]))
    return key


def projection_lineage(sql: str, schemas: Mapping[str, Sequence[str]], non_null_columns=(), *, _ctes=None, _depth=0):
    if _depth > 8:
        return None
    schemas = {_name(t): tuple(_name(c) for c in columns) for t, columns in schemas.items()}
    non_null_columns = {(_name(t), _name(c)) for t, c in non_null_columns}
    tokens = sql_tokens(sql)
    if not tokens or any(t.depth == 0 and t.upper in {'UNION', 'INTERSECT', 'EXCEPT'} for t in tokens):
        return None
    ctes = dict(_ctes or {})
    if tokens[0].upper == 'WITH':
        i = 1
        if i < len(tokens) and tokens[i].upper == 'RECURSIVE':
            return None
        while i < len(tokens):
            if not _identifier(tokens[i].text):
                return None
            name, i = _name(tokens[i].text), i + 1
            column_names = None
            if i < len(tokens) and tokens[i].text == '(':
                end = _closing(tokens, i)
                if end is None:
                    return None
                parts = [t for t in tokens[i + 1:end] if t.text != ',']
                if not all(_identifier(t.text) for t in parts):
                    return None
                column_names = [_name(t.text) for t in parts]
                i = end + 1
            if i + 1 >= len(tokens) or tokens[i].upper != 'AS' or tokens[i + 1].text != '(':
                return None
            start, end = i + 1, _closing(tokens, i + 1)
            if end is None:
                return None
            child = projection_lineage(sql[tokens[start].end:tokens[end].start], schemas, non_null_columns,
                                       _ctes=ctes, _depth=_depth + 1)
            if child is None:
                return None
            if column_names is not None:
                if len(column_names) != len(child.outputs):
                    return None
                child = Projection(tuple((n, value) for n, (_, value) in zip(column_names, child.outputs)), child.origins)
            ctes[name] = child
            i = end + 1
            if i < len(tokens) and tokens[i].text == ',':
                i += 1
            else:
                break

    select = next((i for i, t in enumerate(tokens) if t.depth == 0 and t.upper == 'SELECT'), None)
    if select is None:
        return None
    from_index = next((i for i in range(select + 1, len(tokens)) if tokens[i].depth == 0 and tokens[i].upper == 'FROM'), None)
    sources, origins = {}, set()
    physical_only = True
    outer_join = any(t.depth == 0 and t.upper in {'LEFT', 'RIGHT', 'FULL'} for t in tokens)
    if from_index is not None:
        i, expect_source = from_index + 1, True
        while i < len(tokens):
            t = tokens[i]
            if t.depth == 0 and t.upper in _END:
                break
            if not expect_source:
                expect_source = t.depth == 0 and (t.upper == 'JOIN' or t.text == ',')
                i += 1
                continue
            if t.text == '(':
                end = _closing(tokens, i)
                if end is None:
                    return None
                child = projection_lineage(sql[t.end:tokens[end].start], schemas, non_null_columns,
                                           _ctes=ctes, _depth=_depth + 1)
                if child is None:
                    return None
                table, i, physical_only = None, end + 1, False
            elif _identifier(t.text):
                table, i = _name(t.text), i + 1
                if i + 1 < len(tokens) and tokens[i].text == '.':
                    if table != 'main' or not _identifier(tokens[i + 1].text):
                        return None
                    table, i = _name(tokens[i + 1].text), i + 2
                if table in ctes:
                    child, physical_only = ctes[table], False
                elif table in schemas:
                    child = Projection(tuple((c, ('column', table, c)) for c in schemas[table]), frozenset({table}))
                else:
                    return None
            else:
                return None
            alias = table
            if i < len(tokens) and tokens[i].upper == 'AS':
                i += 1
                if i == len(tokens) or not _identifier(tokens[i].text):
                    return None
                alias, i = _name(tokens[i].text), i + 1
            elif (i < len(tokens) and _identifier(tokens[i].text)
                  and tokens[i].upper not in _END | _JOIN):
                alias, i = _name(tokens[i].text), i + 1
            # Self-join roles need more information than table/column names.
            if not alias or alias in sources or origins.intersection(child.origins):
                return None
            sources[alias] = child
            origins.update(child.origins)
            expect_source = False

    def resolve(parts):
        if len(parts) == 3 and parts[0] == 'main':
            parts = parts[1:]
        if len(parts) == 2:
            source = sources.get(parts[0])
            matches = [key for name, key in source.outputs if name == parts[1]] if source else []
        elif len(parts) == 1:
            matches = [key for source in sources.values() for name, key in source.outputs if name == parts[0]]
        else:
            return None
        return matches[0] if len(matches) == 1 else None

    outputs = []
    for expression in outer_projection(sql):
        expr, alias = _expression_alias(expression)
        if not expr:
            return None
        texts = [t.text for t in expr]
        if texts == ['*'] or (len(texts) == 3 and texts[1:] == ['.', '*']):
            # USING/NATURAL joins merge columns; abstain rather than guess width.
            if any(t.depth == 0 and t.upper in {'USING', 'NATURAL'} for t in tokens):
                return None
            chosen = list(sources.values()) if texts == ['*'] else [sources.get(_name(texts[0]))]
            if not chosen or any(s is None for s in chosen):
                return None
            outputs.extend(pair for source in chosen for pair in source.outputs)
            continue
        canonical, i = [], 0
        while i < len(expr):
            t = expr[i]
            if _identifier(t.text):
                if i + 1 < len(expr) and expr[i + 1].text == '(':
                    if t.upper not in _FUNCTIONS:
                        return None
                    canonical.append(('function', t.upper))
                    i += 1
                    continue
                parts = [_name(t.text)]
                j = i + 1
                while j + 1 < len(expr) and expr[j].text == '.' and _identifier(expr[j + 1].text):
                    parts.append(_name(expr[j + 1].text))
                    j += 2
                if len(parts) == 1 and t.upper in _WORDS:
                    canonical.append(('keyword', t.upper))
                else:
                    key = resolve(parts)
                    if key is None:
                        return None
                    canonical.append(key)
                i = j
            elif t.text.startswith("'"):
                canonical.append(('literal', t.text[1:-1].replace("''", "'")))
                i += 1
            else:
                canonical.append(t.text)
                i += 1
        # Remove only balanced outer parentheses, preserving inner arithmetic.
        while len(canonical) >= 3 and canonical[0] == '(' and canonical[-1] == ')':
            balance = 0
            if any((balance := balance + (x == '(') - (x == ')')) == 0 for x in canonical[:-1]):
                break
            canonical = canonical[1:-1]
        # Parentheses around one scalar operand carry no extra meaning. Keep
        # function-call parentheses and arithmetic grouping intact.
        j = 0
        while j + 2 < len(canonical):
            previous_is_function = j > 0 and isinstance(canonical[j - 1], tuple) and canonical[j - 1][0] == 'function'
            scalar = isinstance(canonical[j + 1], tuple) and canonical[j + 1][0] in {'column', 'literal'}
            if canonical[j] == '(' and scalar and canonical[j + 2] == ')' and not previous_is_function:
                canonical[j:j + 3] = [canonical[j + 1]]
                j = max(0, j - 1)
            else:
                j += 1
        key = canonical[0] if len(canonical) == 1 and isinstance(canonical[0], tuple) else ('expression', tuple(canonical))
        if len(canonical) == 4 and canonical[:2] == [('function', 'COUNT'), '('] and canonical[-1] == ')':
            argument = canonical[2]
            # COUNT(*)/COUNT(non-NULL literal) and COUNT(NOT NULL column) count
            # the same joined rows, except with possible outer-join NULL extension.
            constant = isinstance(argument, str) and (argument == '*' or re.fullmatch(r'\d+(?:\.\d+)?', argument))
            literal = isinstance(argument, tuple) and argument[0] == 'literal'
            nonnull = (physical_only and not outer_join and isinstance(argument, tuple)
                       and len(argument) == 3 and argument[0] == 'column'
                       and argument[1:] in non_null_columns)
            if constant or literal or nonnull:
                key = ('count_rows', tuple(sorted(origins)))
        output_name = alias or (key[-1] if key and key[0] == 'column' else expression.strip().casefold())
        outputs.append((output_name, key))
    # Restrict proof to this SELECT's physical sources. An outer join can
    # null-extend a previously joined table; nested scopes need separate proofs.
    equalities = (_inner_join_equalities(tokens, from_index, resolve)
                  if from_index is not None and physical_only and not outer_join else frozenset())
    return Projection(tuple(outputs), frozenset(origins), equalities) if outputs else None


def column_alignment(agent_sql, gold_sql, *, question='', schemas=None, non_null_columns=(), strict=None):
    strict = explicit_column_order(question) or bool(strict)
    result = {'policy': 'strict' if strict else 'semantic', 'applied': False,
              'agent_indices_in_gold_order': None, 'reason': 'unresolved_lineage', 'reject': False}
    agent = projection_lineage(agent_sql or '', schemas or {}, non_null_columns)
    gold = projection_lineage(gold_sql or '', schemas or {}, non_null_columns)
    if agent is None or gold is None:
        return result
    a, g = [key for _, key in agent.outputs], [key for _, key in gold.outputs]
    equivalents = _shared_equivalence_map(agent, gold)
    if equivalents:
        result.update(
            agent_join_equalities=[[repr(k) for k in edge] for edge in sorted(agent.equalities)],
            gold_join_equalities=[[repr(k) for k in edge] for edge in sorted(gold.equalities)],
            shared_equivalent_columns={repr(k): repr(v) for k, v in sorted(equivalents.items())})
        a = [_normalize_equivalent_columns(k, equivalents) for k in a]
        g = [_normalize_equivalent_columns(k, equivalents) for k in g]
    result.update(agent_semantics=[repr(k) for k in a], gold_semantics=[repr(k) for k in g],
                  agent_width=len(a), gold_width=len(g))
    if len(a) != len(g):
        result.update(reason='different_column_count', reject=True)
        return result
    # Single-column value-equivalent SQL forms (MAX vs ORDER BY/LIMIT) keep
    # their historical execution-score semantics; there is no permutation.
    if len(a) == 1:
        result.update(reason='single_column', agent_indices_in_gold_order=[0])
        return result
    if Counter(a) != Counter(g):
        def uncertain_count(key, origins):
            if (key[0] == 'expression' and len(key[1]) == 4
                    and key[1][:2] == (('function', 'COUNT'), '(') and key[1][-1] == ')'
                    and isinstance(key[1][2], tuple) and key[1][2][0] == 'column'):
                return ('count_rows', tuple(sorted(origins)))
            return key
        relaxed_a = [uncertain_count(k, agent.origins) for k in a]
        relaxed_g = [uncertain_count(k, gold.origins) for k in g]
        if Counter(relaxed_a) == Counter(relaxed_g):
            # With nullable inputs, these counts may or may not agree. Do not
            # infer a permutation or revoke an existing positional match.
            result.update(reason='unproven_count_equivalence')
            if strict and relaxed_a != relaxed_g:
                result.update(reason='explicit_column_order_violation', reject=True)
            return result
        result.update(reason='different_column_meanings', reject=True)
        return result
    positions = defaultdict(deque)
    for index, key in enumerate(a):
        positions[key].append(index)
    permutation = [positions[key].popleft() for key in g]
    if strict and permutation != list(range(len(a))):
        result.update(reason='explicit_column_order_violation', reject=True)
        return result
    result.update(agent_indices_in_gold_order=permutation,
                  reason='explicit_column_order' if strict else 'matched_lineage',
                  applied=permutation != list(range(len(a))))
    return result
