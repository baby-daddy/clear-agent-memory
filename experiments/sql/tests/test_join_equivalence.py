"""Evaluator regression tests: equality proofs must come from both SQL scopes."""
from pathlib import Path
import sqlite3
import unittest

from sqlite_sql.column_alignment import projection_lineage
from sqlite_sql.env import score_results


SCHEMA = {'a': ['id', 'label', 'other_id'], 'b': ['key', 'label', 'other_id'],
          'c': ['ref', 'label']}


class JoinEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.executescript('''
            CREATE TABLE a(id INTEGER, label TEXT, other_id INTEGER);
            CREATE TABLE b(key INTEGER, label TEXT, other_id INTEGER);
            CREATE TABLE c(ref INTEGER, label TEXT);
            INSERT INTO a VALUES(1, 'same', 9), (2, 'two', 8);
            INSERT INTO b VALUES(1, 'same', 9), (2, 'two', 8);
            INSERT INTO c VALUES(1, 'same'), (2, 'two');
        ''')

    def score(self, agent, gold, **kwargs):
        return score_results(self.db.execute(agent).fetchall(), self.db.execute(gold).fetchall(),
                             agent_sql=agent, gold_sql=gold, schemas=SCHEMA, **kwargs)

    def test_inner_join_aliases_reversed_tables_and_equality_operands(self):
        agent = 'SELECT x.label,x.id FROM a x INNER JOIN b y ON x.id=y.key ORDER BY x.id'
        gold = 'SELECT x.label,y.key FROM b y JOIN a x ON y.key=x.id ORDER BY y.key'
        result = self.score(agent, gold)
        self.assertEqual(result['reward'], 1)
        self.assertFalse(result['column_alignment']['applied'])
        self.assertTrue(result['column_alignment']['shared_equivalent_columns'])

    def test_alignment_uses_join_meaning_instead_of_output_aliases(self):
        agent = 'SELECT b.key AS label,a.label AS id FROM a JOIN b ON a.id=b.key ORDER BY a.id'
        gold = 'SELECT a.label,a.id FROM a JOIN b ON b.key=a.id ORDER BY a.id'
        result = self.score(agent, gold)
        self.assertEqual(result['positional_reward'], 0)
        self.assertEqual(result['reward'], 1)
        self.assertEqual(result['column_alignment']['agent_indices_in_gold_order'], [1, 0])

    def test_strict_order_still_rejects_reversal_and_accepts_equivalent_id(self):
        source = ' FROM a JOIN b ON a.id=b.key ORDER BY a.id'
        gold = 'SELECT a.label,a.id' + source
        for strict in ({'question': 'Return label then id.'}, {'strict_column_order': True}):
            with self.subTest(strict=strict):
                result = self.score('SELECT b.key,a.label' + source, gold, **strict)
                self.assertEqual(result['reward'], 0)
                self.assertEqual(result['column_alignment']['reason'], 'explicit_column_order_violation')
                self.assertEqual(self.score('SELECT a.label,b.key' + source, gold, **strict)['reward'], 1)

    def test_strict_order_is_not_waived_when_values_coincide(self):
        source = ' FROM a JOIN b ON a.id=b.key'
        result = score_results([(1, 1)], [(1, 1)],
                               agent_sql='SELECT b.key,a.other_id' + source,
                               gold_sql='SELECT a.other_id,a.id' + source,
                               schemas=SCHEMA, strict_column_order=True)
        self.assertEqual(result['positional_reward'], 1)
        self.assertEqual(result['reward'], 0)
        self.assertEqual(result['column_alignment']['reason'], 'explicit_column_order_violation')

    def test_parentheses_conjunctions_quoted_names_comments_and_double_equals(self):
        source = ' FROM a x JOIN b y ON (((x."id") == (y.[key])) AND (x.other_id > 0 AND y.other_id > 0)) /* equality */ ORDER BY x.id'
        result = self.score('SELECT x.label,y.key' + source, 'SELECT x.label,x.id' + source)
        self.assertEqual(result['reward'], 1)

    def test_transitive_equalities_with_different_join_trees(self):
        agent = 'SELECT c.ref,a.label FROM a JOIN b ON a.id=b.key JOIN c ON b.key=c.ref ORDER BY a.id'
        gold = 'SELECT a.label,a.id FROM c JOIN a ON a.id=c.ref JOIN b ON a.id=b.key ORDER BY a.id'
        self.assertEqual(self.score(agent, gold)['reward'], 1)

    def test_extra_proof_in_one_query_does_not_hide_shared_proof(self):
        agent = 'SELECT b.key,a.label FROM a JOIN b ON a.id=b.key JOIN c ON b.key=c.ref ORDER BY a.id'
        gold = 'SELECT a.label,a.id FROM a JOIN b ON a.id=b.key ORDER BY a.id'
        self.assertEqual(self.score(agent, gold)['reward'], 1)

    def test_aggregate_operand_normalization_keeps_the_function(self):
        source = ' FROM a JOIN b ON a.id=b.key GROUP BY a.label ORDER BY a.label'
        self.assertEqual(self.score('SELECT SUM(b.key),a.label' + source,
                                    'SELECT a.label,SUM(a.id)' + source)['reward'], 1)
        result = self.score('SELECT SUM(b.key),a.label' + source,
                            'SELECT MIN(a.id),a.label' + source)
        self.assertEqual(result['positional_reward'], 1)
        self.assertEqual(result['reward'], 0)

    def test_same_named_columns_and_identical_values_are_not_evidence(self):
        source = ' FROM a JOIN b ON a.id=b.key ORDER BY a.id'
        result = self.score('SELECT b.label,a.id' + source, 'SELECT a.label,a.id' + source)
        self.assertEqual(result['positional_reward'], 1)
        self.assertEqual(result['reward'], 0)

    def test_both_queries_must_prove_equivalence(self):
        agent = 'SELECT a.label,b.key FROM a JOIN b ON a.other_id=b.other_id ORDER BY a.id'
        gold = 'SELECT a.label,a.id FROM a JOIN b ON a.id=b.key ORDER BY a.id'
        for left, right in ((agent, gold), (gold, agent)):
            with self.subTest(agent=left):
                result = self.score(left, right)
                self.assertEqual(result['positional_reward'], 1)
                self.assertEqual(result['reward'], 0)

    def test_proofs_from_different_queries_cannot_be_combined_transitively(self):
        agent = 'SELECT b.key,a.label FROM a JOIN b ON a.id=b.key JOIN c ON c.label=a.label ORDER BY a.id'
        gold = 'SELECT c.ref,a.label FROM a JOIN b ON a.label=b.label JOIN c ON b.key=c.ref ORDER BY a.id'
        result = self.score(agent, gold)
        self.assertEqual(result['positional_reward'], 1)
        self.assertEqual(result['reward'], 0)

    def test_outer_join_equalities_are_not_inferred_even_if_all_rows_match(self):
        for join in ('LEFT JOIN', 'RIGHT JOIN', 'FULL OUTER JOIN'):
            with self.subTest(join=join):
                source = f' FROM a {join} b ON a.id=b.key ORDER BY a.id'
                result = self.score('SELECT a.label,b.key' + source, 'SELECT a.label,a.id' + source)
                self.assertEqual(result['positional_reward'], 1)
                self.assertEqual(result['reward'], 0)

    def test_later_outer_join_does_not_reuse_earlier_inner_proof(self):
        source = ' FROM a JOIN b ON a.id=b.key RIGHT JOIN c ON c.ref=a.id ORDER BY a.id'
        result = self.score('SELECT a.label,b.key' + source, 'SELECT a.label,a.id' + source)
        self.assertEqual(result['reward'], 0)

    def test_or_negation_expressions_collation_and_inequality_are_not_proofs(self):
        predicates = ('a.id=b.key OR a.other_id=b.other_id', 'NOT (a.id!=b.key)',
                      'a.id+0=b.key', 'a.id=CAST(b.key AS INTEGER)',
                      'a.id=b.key COLLATE NOCASE', 'a.id>=b.key',
                      'CASE WHEN a.id=b.key THEN 1 ELSE 0 END',
                      'a.id BETWEEN b.key AND b.key',
                      'EXISTS (SELECT 1 FROM c WHERE a.id=b.key)')
        for predicate in predicates:
            with self.subTest(predicate=predicate):
                source = f' FROM a JOIN b ON {predicate} ORDER BY a.id,b.key'
                result = self.score('SELECT a.label,b.key' + source, 'SELECT a.label,a.id' + source)
                self.assertEqual(result['reward'], 0)
                self.assertFalse(projection_lineage('SELECT a.id' + source, SCHEMA).equalities)

    def test_no_inference_from_where_cross_join_or_using(self):
        for source in (' FROM a,b WHERE a.id=b.key',
                       ' FROM a CROSS JOIN b ON a.id=b.key',
                       ' FROM a JOIN b USING(other_id)'):
            with self.subTest(source=source):
                result = self.score('SELECT a.label,b.key' + source, 'SELECT a.label,a.id' + source)
                self.assertEqual(result['reward'], 0)

    def test_subquery_equality_does_not_leak_into_outer_scope(self):
        source = (' FROM a JOIN b ON a.other_id=b.other_id WHERE EXISTS '
                  '(SELECT 1 FROM a JOIN b ON a.id=b.key) ORDER BY a.id')
        result = self.score('SELECT a.label,b.key' + source, 'SELECT a.label,a.id' + source)
        self.assertEqual(result['positional_reward'], 1)
        self.assertEqual(result['reward'], 0)

    def test_nonmatching_values_are_still_compared_after_proof(self):
        source = ' FROM a JOIN b ON a.id=b.key'
        result = score_results([('same', 99)], [('same', 1)],
                               agent_sql='SELECT a.label,b.key' + source,
                               gold_sql='SELECT a.label,a.id' + source, schemas=SCHEMA)
        self.assertFalse(result['column_alignment']['reject'])
        self.assertEqual(result['reward'], 0)


if __name__ == '__main__':
    unittest.main()
