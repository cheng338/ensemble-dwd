"""Exact accuracy comparisons retain equal fold/seed weighting and one prediction."""
from collections import ChainMap, Counter, OrderedDict, UserDict, UserList
from copy import deepcopy
from enum import IntEnum, StrEnum
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import ParameterGrid
from scipy.sparse import csr_matrix
from runtime_test_support import synthetic_runtime
from sklearn.base import BaseEstimator, ClassifierMixin

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)
import cv_checkpoint as checkpoint
import adaptive_search
from numerical_confirmation import compare_rankings, _candidate_evidence, _slice_results, _diagnostic_summary
from search_support import (CandidateEvaluator, eligible_accuracy, accuracy_fraction,
                            accuracy_evidence, apply_accuracy_evidence, score_value, score_ranks,
                            comparable_tokens, score_nonimproving, score_within_tolerance, token_value)
from tune_mnist import best_valid_candidate, ranked_valid_indices


class CountingClassifier(ClassifierMixin, BaseEstimator):
    predictions = 0
    fits = 0

    def __init__(self, shift=0, random_state=42):
        self.shift, self.random_state = shift, random_state

    def fit(self, X, y):
        type(self).fits += 1
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        type(self).predictions += 1
        return (np.asarray(X)[:, 0].astype(int) + self.shift) % 2


def evidence(values, sizes=None):
    sizes = [[1200] * len(row) for row in values] if sizes is None else sizes
    return accuracy_evidence([[{'correct': int(value), 'n_validation': int(size)}
                               for value, size in zip(row, ns)] for row, ns in zip(values, sizes)])


def results(items):
    count = len(items)
    n_folds = len(items[0]['fold_means'])
    result = {'params': [{'p': index} for index in range(count)],
              'mean_test_score': np.zeros(count), 'std_test_score': np.zeros(count),
              **{f'split{i}_test_score': np.zeros(count) for i in range(n_folds)}}
    apply_accuracy_evidence(result, items)
    return result


class AccuracyEvidenceTests(unittest.TestCase):
    def test_one_prediction_and_string_labels(self):
        model = CandidateEvaluator(CountingClassifier()).fit(np.arange(6).reshape(-1, 1), np.arange(6) % 2)
        CountingClassifier.predictions = 0
        self.assertEqual(eligible_accuracy(model, np.arange(6).reshape(-1, 1), np.arange(6) % 2), 1.)
        self.assertEqual(CountingClassifier.predictions, 1)
        self.assertEqual(model.accuracy_counts_, {'correct': 6, 'n_validation': 6})
        with patch.object(model, 'predict', return_value=np.array(['a', 'b', 'a'])) as predict:
            self.assertEqual(eligible_accuracy(model, np.zeros((3, 1)), np.array(['a', 'a', 'a'])), 2 / 3)
            self.assertEqual(model.accuracy_counts_, {'correct': 2, 'n_validation': 3})
            predict.assert_called_once()

    def test_generic_or_unrecognized_score_does_not_fabricate_counts(self):
        model = CandidateEvaluator(CountingClassifier()).fit(np.zeros((2, 1)), [0, 1])
        model.accuracy_counts_ = {'correct': 1, 'n_validation': 2}
        with patch('search_support.accuracy_score', return_value=.123456):
            self.assertEqual(eligible_accuracy(model, np.zeros((2, 1)), [0, 1]), .123456)
        self.assertIsNone(model.accuracy_counts_)
        scalar = {'params': [{}, {}], 'mean_test_score': [.123456, .123457],
                  'split0_test_score': [.123456, .123457]}
        self.assertEqual(ranked_valid_indices(scalar).tolist(), [1, 0])

    def test_sparse_multilabel_subset_accuracy_keeps_scalar_result_only(self):
        actual = csr_matrix([[1, 0], [0, 1]])
        predicted = csr_matrix([[1, 0], [1, 1]])
        model = SimpleNamespace(eligible_=True, predict=lambda X: predicted)
        self.assertEqual(eligible_accuracy(model, None, actual), .5)
        self.assertIsNone(model.accuracy_counts_)

    def test_unequal_folds_keep_equal_fold_then_seed_weighting(self):
        item = evidence([[1, 1], [2, 0]], [[2, 3], [2, 3]])
        exact = ((Fraction(1, 2) + 1) / 2 + (Fraction(1, 3) + 0) / 2) / 2
        record = results([item])
        self.assertEqual(score_value(record, 0), exact)
        self.assertNotEqual(exact, Fraction(4, 10))  # pooled row accuracy is a different metric

    def test_scalar_tolerance_boundary_retains_original_addition_rounding(self):
        self.assertGreater(.201 - .2, .001)
        self.assertTrue(score_nonimproving(.201, .2, .001))
        self.assertEqual(score_nonimproving(.201, .2, .001), .201 <= .2 + .001)
        self.assertTrue(score_nonimproving(Fraction(201, 1000), Fraction(1, 5), .001))
        self.assertFalse(score_nonimproving(Fraction(201, 1000), Fraction(1, 5), .000999))

    def test_scalar_expansion_and_full_strip_keep_tolerance_boundary(self):
        from sklearn.model_selection import ParameterGrid
        from joblib import hash as parameter_hash
        grid = {'ensemble__lambd': [2., 4.], 'ensemble__gamma': [2., 4.]}
        config = adaptive_search.AdaptiveSearchConfig(improvement_tol=.001)
        def scalar(parameters, values):
            return {'params': parameters, 'mean_test_score': np.asarray(values),
                    'split0_test_score': np.asarray(values), 'split1_test_score': np.asarray(values)}
        params = list(ParameterGrid(grid))
        before = scalar(params, [.1] * (len(params) - 1) + [.2])
        pending = adaptive_search.next_search_stage(before, grid, config)
        self.assertEqual(pending['phase'], 'expansion-1')
        after = scalar(params + pending['candidates'],
                       before['mean_test_score'].tolist() + [.201] * len(pending['candidates']))
        answer = adaptive_search.next_search_stage(after, grid, config, pending['state'])
        self.assertEqual(answer['state']['stalled_expansions'], 1)
        leader = {'ensemble__lambd': 1., 'ensemble__gamma': 1.}
        edge = {'ensemble__lambd': 8., 'ensemble__gamma': 1.}
        collection = scalar([leader] + [{'ensemble__lambd': v, 'ensemble__gamma': 1.} for v in (2., 4., 8.)],
                            [.5, .2, .201, .201])
        stages = [{'label': str(index), 'mean_score': .5, 'leader_key': parameter_hash(leader),
                   'levels': [{'axis': 'ensemble__lambd', 'side': 'high', 'from': first, 'to': second}]}
                  for index, (first, second) in enumerate(((2., 4.), (4., 8.)))]
        certificates = adaptive_search._full_strip_certificates(collection, [edge],
            adaptive_search._policy_records(collection), stages, leader, .5, config)
        self.assertTrue(certificates)

    def test_equal_count_totals_tie_despite_float_order(self):
        first = [[1105, 1114, 1126, 1132, 1100], [1119, 1123, 1108, 1121, 1136],
                 [1102, 1140, 1125, 1109, 1102]]
        flat = np.array(first).ravel()
        # Permutations of equal-size folds have the same mathematical mean.
        second = [[1121, 1119, 1102, 1126, 1125], [1105, 1114, 1102, 1109, 1108],
                  [1140, 1132, 1123, 1136, 1100]]
        # Floating reduction order may distinguish these permutations; the
        # count-based comparison must not depend on a NumPy reduction tree.
        items = [evidence(first), evidence(second)]
        record = results(items)
        self.assertEqual(score_value(record, 0), Fraction(int(flat.sum()), 18000))
        self.assertEqual(score_value(record, 0), score_value(record, 1))
        self.assertEqual(score_ranks(record).tolist(), [1, 1])
        self.assertEqual(ranked_valid_indices(record).tolist(), [0, 1])
        self.assertEqual(compare_rankings(record, results(items[::-1]))['state'], 'stable')

    def test_real_difference_smaller_than_float_ulp_is_not_a_tie(self):
        size = 2 ** 60
        record = results([evidence([[size // 2]], [[size]]),
                          evidence([[size // 2 + 1]], [[size]])])
        self.assertEqual(record['mean_test_score'][0], record['mean_test_score'][1])
        self.assertEqual(score_ranks(record).tolist(), [2, 1])
        self.assertEqual(ranked_valid_indices(record).tolist(), [1, 0])
        tied = results([record['accuracy_evidence'][0]] * 2)
        self.assertTrue(compare_rankings(tied, record)['ranking_changed'])

    def test_mixed_and_cross_budget_legacy_evidence_use_one_scalar_policy(self):
        exact = results([evidence([[1]], [[3]])] * 2)
        mixed = deepcopy(exact)
        mixed['accuracy_evidence'][1] = None
        self.assertEqual(ranked_valid_indices(mixed).tolist(), [0, 1])
        self.assertEqual(score_ranks(mixed).tolist(), [1, 1])
        report = compare_rankings(exact, mixed)
        self.assertEqual(report['comparison'], 'reported_scalar_scores')
        self.assertEqual(report['state'], 'stable')
        self.assertEqual(report['baseline_ranks'], [1, 1])
        self.assertEqual(report['confirmation_ranks'], [1, 1])

    def test_invalid_missing_and_tampered_counts(self):
        for counts in ({'correct': True, 'n_validation': 2}, {'correct': 3, 'n_validation': 2},
                       {'correct': 0, 'n_validation': 0}, {'correct': 1.0, 'n_validation': 2}):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                accuracy_fraction(counts)
        self.assertIsNone(accuracy_evidence([[None, {'correct': 1, 'n_validation': 2}]]))
        record = results([evidence([[2]], [[3]])])
        record['accuracy_evidence'][0]['mean']['numerator'] += 1
        with self.assertRaises(ValueError):
            score_value(record, 0)

    def test_exact_evidence_survives_accumulation_and_confirmation_slicing(self):
        record = results([evidence([[2, 1]], [[3, 2]])])
        row = {'params': record['params'][0], 'accuracy_evidence': record['accuracy_evidence'][0]}
        for key in ('mean_test_score', 'std_test_score', 'split0_test_score', 'split1_test_score'):
            row[key] = record[key][0]
        for key in ('mean_fit_time', 'std_fit_time', 'mean_score_time', 'std_score_time'):
            row[key] = 0.
        accumulated = adaptive_search._results([row], 2)
        sliced = _slice_results(accumulated, [0], record['params'])
        self.assertEqual(score_value(sliced, 0), Fraction(7, 12))
        search = SimpleNamespace(cv_results_=sliced, checkpoint_summary_={'diagnostics': [[{}, {}]]})
        self.assertEqual(_candidate_evidence(search, 0, 2)['accuracy_evidence'], record['accuracy_evidence'][0])

    def test_actual_policy_retains_tie_credit_but_resets_on_a_true_sub_ulp_gain(self):
        from sklearn.model_selection import ParameterGrid
        grid = {'ensemble__lambd': [2., 4., 8.], 'ensemble__gamma': [2., 4., 8.]}
        params = list(ParameterGrid(grid))
        size = 2 ** 60
        items = [evidence([[size // 2 if all(v == 4 for v in p.values()) else size // 4]], [[size]])
                 for p in params]
        initial = results(items)
        initial['params'] = params
        config = adaptive_search.AdaptiveSearchConfig(top_k=1)
        pending = adaptive_search.next_search_stage(initial, grid, config)
        self.assertEqual(pending['phase'], 'local')
        for gain, expected in ((0, 1), (1, 0)):
            new = [evidence([[size // 2 + gain if index == 0 else size // 4]], [[size]])
                   for index, _ in enumerate(pending['candidates'])]
            completed = results(items + new)
            completed['params'] = params + pending['candidates']
            answer = adaptive_search.next_search_stage(completed, grid, config, deepcopy(pending['state']))
            self.assertEqual(answer['state']['stable_rounds'], expected)

    def test_real_checkpoint_counts_resume_and_old_identity_refusal(self):
        X = np.arange(10).reshape(-1, 1)
        y = np.arange(10) % 2
        folds = [(np.arange(4, 10), np.arange(4)), (np.arange(4), np.arange(4, 10))]
        CountingClassifier.fits = CountingClassifier.predictions = 0
        with tempfile.TemporaryDirectory() as folder, patch.object(checkpoint, 'runtime_fingerprint', return_value=synthetic_runtime(source='accuracy-evidence-test')):
            def session(resume=False):
                return checkpoint.CheckpointedCV(folder, CountingClassifier(), X, y, folds,
                    cv_seeds=(42, 1729, 2026), seed_parameter='random_state', resume=resume)
            with session() as store:
                search = store.search({'shift': [0, 1]})
                identity = deepcopy(store.identity)
            self.assertEqual((CountingClassifier.fits, CountingClassifier.predictions), (12, 12))
            self.assertEqual(search.best_index_, 0)
            self.assertEqual(search.seed_results_['accuracy_counts'][0][0],
                             [{'correct': 4, 'n_validation': 4}, {'correct': 6, 'n_validation': 6}])
            with session(True) as store:
                replay = store.search({'shift': [0, 1]})
            self.assertEqual((CountingClassifier.fits, CountingClassifier.predictions), (12, 12))
            self.assertEqual(replay.cv_results_['accuracy_evidence'], search.cv_results_['accuracy_evidence'])
            identity.pop('accuracy_aggregation')
            path = Path(folder) / 'cv-checkpoints' / 'identity.json'
            # Simulate a valid old-format manifest with no new aggregation identity.
            path.unlink()
            checkpoint._write_receipt(path, {'identity': identity, 'identity_sha256': checkpoint._digest(identity)})
            with self.assertRaises(checkpoint.CheckpointError), session(True):
                pass

    def test_row_hashes_distinguish_order_and_set_and_keep_class_counts(self):
        y = np.array(['left', 'right', 'right', 'left'])
        first = checkpoint._row_diagnostics([0, 1, 3], y)
        reverse = checkpoint._row_diagnostics([3, 1, 0], y)
        other = checkpoint._row_diagnostics([0, 1, 2], y)
        self.assertEqual(first['set_sha256'], reverse['set_sha256'])
        self.assertNotEqual(first['order_sha256'], reverse['order_sha256'])
        self.assertNotEqual(first['set_sha256'], other['set_sha256'])
        self.assertEqual(first['class_counts'], [{'label': 'left', 'count': 2}, {'label': 'right', 'count': 1}])
        self.assertNotIn('class_counts', checkpoint._row_diagnostics([0, 1]))

    def test_resigned_wrong_denominator_is_refused_on_replay_and_source_scan(self):
        X = np.arange(8).reshape(-1, 1)
        y = np.arange(8) % 2
        folds = [(np.arange(4), np.arange(4, 8)), (np.arange(4, 8), np.arange(4))]
        for reuse in (False, True):
            with self.subTest(reuse=reuse), tempfile.TemporaryDirectory() as folder, \
                    patch.object(checkpoint, 'runtime_fingerprint', return_value=synthetic_runtime(source='accuracy-evidence-test')):
                def session(resume=False):
                    return checkpoint.CheckpointedCV(folder, CountingClassifier(), X, y, folds,
                                                      resume=resume, reuse_equivalent_folds=reuse)
                with session() as store:
                    store.search({'shift': [0]})
                path = next((Path(folder) / 'cv-checkpoints' / 'folds').glob('*.json'))
                record = json.loads(path.read_text())['payload']
                record['accuracy_counts'] = {'correct': 8, 'n_validation': 8}
                path.unlink()
                checkpoint._write_receipt(path, record)
                before = CountingClassifier.fits
                with session(True) as store, self.assertRaisesRegex(checkpoint.CheckpointError, 'accuracy counts'):
                    store.search({'shift': [0]})
                self.assertEqual(CountingClassifier.fits, before)

    def test_worker_cannot_commit_mismatched_count_denominator(self):
        X = np.arange(8).reshape(-1, 1)
        y = np.arange(8) % 2
        folds = [(np.arange(4), np.arange(4, 8)), (np.arange(4, 8), np.arange(4))]
        def forged(evaluator, X, y):
            score = eligible_accuracy(evaluator, X, y)
            evaluator.accuracy_counts_ = {'correct': 8, 'n_validation': 8}
            return score
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(checkpoint, 'runtime_fingerprint', return_value=synthetic_runtime(source='accuracy-evidence-test')), \
                patch.object(checkpoint, 'eligible_accuracy', side_effect=forged):
            with checkpoint.CheckpointedCV(folder, CountingClassifier(), X, y, folds) as store, \
                    self.assertRaisesRegex(checkpoint.CheckpointError, 'accuracy counts'):
                store.search({'shift': [0]})
            self.assertEqual(list((Path(folder) / 'cv-checkpoints' / 'folds').glob('*.json')), [])

    def test_stopping_summary_missing_flags_are_unknown(self):
        report = _diagnostic_summary([{'diagnostics': [{'n_iter': 3, 'optimality_met': False,
                                                      'criterion_reached': True}, {'n_iter_': 2}]}], 3)
        self.assertEqual(report['optimality_false'], 1)
        self.assertEqual(report['optimality_unknown'], 1)
        self.assertEqual(report['criterion_reached_true'], 1)
        self.assertEqual(report['criterion_reached_unknown'], 1)
        self.assertEqual(report['converged_unknown'], 2)
        self.assertEqual(report['objective_tolerance_unknown'], 2)


class Count(IntEnum):
    LOW = 143
    HIGH = 178
    SIZE = 225


class RevokingTolerance(Fraction):
    def __ge__(self, other):
        self.receipts[-1] = None
        return super().__ge__(other)


class ExactScoreOperandTests(unittest.TestCase):
    grid = {'ensemble__C': [1., 2., 3.], 'ensemble__gamma': [1., 2., 3.]}

    @staticmethod
    def records(params, counts, size):
        data = results([evidence([[correct]], [[size]]) for correct in counts])
        data['params'] = params
        return data

    def test_submitted_mean_fields_choose_178_over_143(self):
        def narrow_fraction(value):
            return Fraction(np.int16(value), np.int16(1))

        for numerator, denominator in (
                (np.int16, np.int16), (np.uint8, np.int16), (int, np.int16), (np.int16, int),
                (Fraction, np.int16), (np.int16, Fraction), (Count, np.int16), (np.int16, Count),
                (narrow_fraction, int), (int, narrow_fraction), (narrow_fraction, narrow_fraction)):
            with self.subTest(numerator=numerator, denominator=denominator), np.errstate(over='ignore'):
                data = self.records([{}, {}], [143, 178], 225)
                for item in data['accuracy_evidence']:
                    item['mean'] = {'numerator': numerator(item['mean']['numerator']),
                                    'denominator': denominator(item['mean']['denominator'])}
                self.assertEqual(score_ranks(data).tolist(), [2, 1])
                self.assertEqual(ranked_valid_indices(data).tolist(), [1, 0])
                self.assertEqual(best_valid_candidate(data), 1)
                low, high = (token_value(item['mean'], None) for item in data['accuracy_evidence'])
                self.assertGreater(high, low)

    def test_rational_tokens_keep_precision_in_both_operand_positions(self):
        # A subsequent comparison can overflow even when constructing the token did not.
        def check(numerator, denominator, expected):
            with self.subTest(numerator=numerator, denominator=denominator), np.errstate(over='raise'):
                value = token_value({'numerator': numerator, 'denominator': denominator}, None)
                scale = 2**80
                below = Fraction(expected.numerator * scale - 1, expected.denominator * scale)
                above = Fraction(expected.numerator * scale + 1, expected.denominator * scale)
                self.assertLess(below, value)
                self.assertLess(value, above)

        for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32,
                      np.int64, np.uint64, np.longlong, np.ulonglong):
            check(dtype(7), 11, Fraction(7, 11))
            check(7, dtype(11), Fraction(7, 11))
        check(True, np.int8(3), Fraction(1, 3))
        check(np.int8(3), True, Fraction(3))
        check(np.int64(7), np.uint64(11), Fraction(7, 11))
        for ratio in (Fraction(143, 225), Fraction(np.int16(143), np.int16(225))):
            check(ratio, np.int16(225), Fraction(143, 225 * 225))
            check(np.int16(225), ratio, Fraction(225 * 225, 143))

    def test_legacy_fractional_score_tokens_and_missing_tokens(self):
        low, high = (Fraction(np.int16(value), np.int16(225)) for value in (143, 178))
        for first in (None, {'score': low}, {'numerator': np.int16(143), 'denominator': 225}):
            for second in (None, {'score': high}, {'numerator': 178, 'denominator': np.int16(225)}):
                with self.subTest(first=first, second=second), np.errstate(over='raise'):
                    left, right = comparable_tokens(first, second, low, high)
                    self.assertLess(left, right)
        self.assertEqual(comparable_tokens({'score': 0.5}, None, 0., high), (0.5, float(high)))
        self.assertEqual(comparable_tokens(None, None, None, None), (None, None))

    def test_reject_malformed_operands_and_keep_strict_raw_counts(self):
        for bad in (np.timedelta64(1, 'ns'), np.bool_(True), 1., np.float32(1)):
            for field in ('numerator', 'denominator'):
                with self.subTest(bad=bad, field=field):
                    data = self.records([{}], [1], 1)
                    mean = data['accuracy_evidence'][0]['mean']
                    mean[field] = bad
                    with self.assertRaises(TypeError):
                        token_value(mean, None)
                    with self.assertRaises((TypeError, ValueError)):
                        score_value(data, 0)
        for field in ('correct', 'n_validation'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                counts = {'correct': 1, 'n_validation': 1}
                counts[field] = np.int64(1)
                accuracy_fraction(counts)

    def test_custom_numeric_protocol_and_mapping_reads(self):
        class CustomInteger(int):
            @property
            def numerator(self):
                raise RuntimeError('custom rational operation')

        class CustomEnum(IntEnum):
            ONE = 1

            @property
            def numerator(self):
                raise RuntimeError('custom rational operation')

        class CustomNumpyInteger(np.int16):
            @property
            def numerator(self):
                raise RuntimeError('custom rational operation')

        for custom in (CustomInteger(1), CustomEnum.ONE, CustomNumpyInteger(1)):
            for pair in ((custom, np.int16(1)), (np.int16(1), custom)):
                with self.subTest(pair=pair), self.assertRaisesRegex(RuntimeError, 'custom rational operation'):
                    token_value(dict(zip(('numerator', 'denominator'), pair)), None)

        class Read(dict):
            def __getitem__(self, key):
                reads.append(key)
                if key == failing_key:
                    raise LookupError('changed during read')
                return super().__getitem__(key)

        data = self.records([{}], [143], 225)
        item = data['accuracy_evidence'][0]
        item['mean'] = Read(item['mean'])
        for read in (lambda: score_value(data, 0), lambda: token_value(item['mean'], None)):
            for failing_key in (None, 'numerator', 'denominator'):
                with self.subTest(read=read, failing_key=failing_key):
                    reads = []
                    if failing_key is None:
                        self.assertEqual(read(), Fraction(143, 225))
                    else:
                        with self.assertRaisesRegex(LookupError, 'changed during read'):
                            read()
                    expected = ['numerator'] if failing_key == 'numerator' else ['numerator', 'denominator']
                    self.assertEqual(reads, expected)

    def test_custom_fold_comparisons_receive_ordinary_records_once(self):
        class Receipt(dict):
            def __ne__(self, other):
                events.append(('receipt', type(other), type(other['fold_means'])))
                return super().__ne__(other)

        class Folds(list):
            def __eq__(self, other):
                events.append(('folds', type(other)))
                return super().__eq__(other)

        class Fold(UserDict):
            def __eq__(self, other):
                events.append(('fold', type(other)))
                return super().__eq__(other)

        for outer in (dict, Receipt):
            for collection in (list, Folds):
                with self.subTest(outer=outer, collection=collection):
                    events = []
                    data = self.records([{}], [1], 2)
                    item = data['accuracy_evidence'][0]
                    item['fold_means'] = collection([Fold(item['fold_means'][0])])
                    data['accuracy_evidence'][0] = outer(item)
                    self.assertEqual(score_value(data, 0), Fraction(1, 2))
                    expected = [('receipt', dict, list)] if outer is Receipt else []
                    if collection is Folds:
                        expected.append(('folds', list))
                    self.assertEqual(events, [*expected, ('fold', dict)])

    def test_second_fold_exactness_precedes_scalar_fallback(self):
        for field, correct, size in (('numerator', 2**59 + 1, 2**60),
                                     ('denominator', 2**59, 2**60 + 1)):
            with self.subTest(field=field):
                item = evidence([[1, correct]], [[2, size]])
                data = results([item, deepcopy(item)])
                second_fold = item['fold_means'][1]
                original = second_fold[field]
                second_fold[field] = np.uint64(original)
                self.assertEqual(score_value(data, 0), (Fraction(1, 2) + Fraction(correct, size)) / 2)
                second_fold[field] = np.float64(original)
                self.assertNotEqual(int(second_fold[field]), original)
                self.assertEqual(float(correct / size), data['split1_test_score'][0])
                for exact in (True, False):
                    with self.assertRaises(ValueError):
                        score_value(data, 0, exact=exact)
                data['accuracy_evidence'][1] = None
                with self.assertRaises(ValueError):
                    score_ranks(data)
                with self.assertRaises(ValueError):
                    best_valid_candidate(data)

        data = self.records([{}], [1], 2)
        data['accuracy_evidence'][0]['fold_means'][0]['numerator'] = np.float64(1)
        self.assertEqual(score_value(data, 0), Fraction(1, 2))
        data['mean_test_score'][0] = 0.25
        with self.assertRaisesRegex(ValueError, 'Reported accuracy'):
            score_value(data, 0)

    def test_overall_mean_read_from_record_is_checked_below_float_precision(self):
        class CountAtHalf(IntEnum):
            HALF = 2**59

        class ChangedMean(dict):
            def __getitem__(self, key):
                value = super().__getitem__(key)
                return replacement if key == 'numerator' else value

        size = 2**60
        data = self.records([{}], [size // 2 + 1], size)
        item = data['accuracy_evidence'][0]
        item['mean'] = ChangedMean(item['mean'])
        self.assertEqual(data['mean_test_score'][0], 0.5)
        for replacement in (size // 2, CountAtHalf.HALF):
            for exact in (True, False):
                with self.subTest(replacement=type(replacement), exact=exact), self.assertRaises(ValueError):
                    score_value(data, 0, exact=exact)

    def test_callback_cannot_replace_the_count_reference_and_win(self):
        class ReplaceReference(dict):
            def __ne__(self, other):
                other['mean'].update(self['mean'])
                return super().__ne__(other)

        for select in (lambda data: score_value(data, 0), score_ranks, best_valid_candidate):
            data = self.records([{}, {}], [1, 2], 4)
            record = ReplaceReference(data['accuracy_evidence'][0])
            record['mean'] = {'numerator': 3, 'denominator': 4}
            data['accuracy_evidence'][0] = record
            data['mean_test_score'][0] = 0.75
            with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                select(data)

    def test_float16_integer_precision_at_a_fold_boundary(self):
        for n in (2048, 2049):
            data = self.records([{}], [n], 4099)
            fold = data['accuracy_evidence'][0]['fold_means'][0]
            fold['numerator'] = np.float16(n)
            if n == 2048:
                self.assertEqual(score_value(data, 0), Fraction(n, 4099))
            else:
                self.assertEqual(int(fold['numerator']), 2048)
                with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                    score_value(data, 0)

    def test_native_numpy_array_views_and_nested_object_fold_values(self):
        n, size = 2**59 + 1, 2**60 + 3

        def check(supplied, valid):
            data = self.records([{}], [n], size)
            data['accuracy_evidence'][0]['fold_means'][0]['numerator'] = supplied
            if valid:
                self.assertEqual(score_value(data, 0), Fraction(n, size))
            else:
                with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                    score_value(data, 0)

        with tempfile.TemporaryDirectory() as directory:
            for dtype, valid in ((np.float64, False), (np.uint64, True)):
                value = np.asarray(n, dtype=dtype)
                check(value.reshape(1, 1).view(np.matrix), valid)
                check(value.reshape(1).view(np.recarray), valid)
                nested = np.empty(1, dtype=object)
                nested[0] = value
                check(nested, valid)
                mapped = np.memmap(Path(directory) / dtype.__name__, dtype=dtype, mode='w+', shape=(1,))
                mapped[0] = value
                check(mapped, valid)
                del mapped

    def test_single_element_numpy_fold_fields_validate_the_exact_count(self):
        correct, size = 2**59 + 1, 2**60 + 3
        for shape in ((), (1,)):
            with self.subTest(shape=shape):
                data = self.records([{}], [correct], size)
                fold = data['accuracy_evidence'][0]['fold_means'][0]
                fold['numerator'] = np.asarray(correct, dtype=np.int64).reshape(shape)
                self.assertEqual(score_value(data, 0), Fraction(correct, size))
                fold['numerator'] = np.asarray(correct - 1, dtype=float).reshape(shape)
                with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                    score_value(data, 0)

    def test_fold_fields_are_read_once_from_a_user_mapping(self):
        class ReadOnce(UserDict):
            def __getitem__(self, key):
                if key in reads:
                    raise AssertionError(f'repeated read of {key}')
                reads.append(key)
                return super().__getitem__(key)

        data = self.records([{}], [1], 2)
        item = data['accuracy_evidence'][0]
        reads = []
        item['fold_means'][0] = ReadOnce(item['fold_means'][0])
        self.assertEqual(score_value(data, 0), Fraction(1, 2))
        self.assertEqual(reads, ['numerator', 'denominator'])

    def test_logical_fold_fields_of_read_only_and_layered_mappings(self):
        n, size = 2**59 + 1, 2**60 + 3
        for wrap in (MappingProxyType, ChainMap):
            for outer in (False, True):
                with self.subTest(mapping=wrap.__name__, outer=outer):
                    data = self.records([{}], [n], size)
                    item = data['accuracy_evidence'][0]
                    fold = item['fold_means'][0]
                    if outer:
                        data['accuracy_evidence'][0] = wrap(item)
                    else:
                        item['fold_means'][0] = wrap(fold)
                    self.assertEqual(score_value(data, 0), Fraction(n, size))
                    fold['numerator'] = np.float64(n - 1)
                    with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                        score_value(data, 0)

        class ReportedFold(UserDict):
            def __getitem__(self, key):
                calls.append(key)
                if key == 'numerator':
                    return reported
                return super().__getitem__(key)

        for stored, reported, valid in ((n, np.float64(n - 1), False), (n - 1, n, True)):
            data = self.records([{}], [n], size)
            item = data['accuracy_evidence'][0]
            item['fold_means'][0] = ReportedFold(numerator=stored, denominator=size)
            calls = []
            if valid:
                self.assertEqual(score_value(data, 0), Fraction(n, size))
            else:
                with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                    score_value(data, 0)
            self.assertEqual(calls, ['numerator', 'denominator'])

    def test_unmasked_numpy_fold_field_agrees_exactly_with_count(self):
        n, size = 2**59 + 1, 2**60 + 3
        data = self.records([{}], [n], size)
        fold = data['accuracy_evidence'][0]['fold_means'][0]
        for shape in ((), (1,)):
            fold['numerator'] = np.ma.array(n, dtype=np.int64, mask=False).reshape(shape)
            self.assertEqual(score_value(data, 0), Fraction(n, size))
            fold['numerator'] = np.ma.array(n - 1, dtype=float, mask=False).reshape(shape)
            with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                score_value(data, 0)

    def test_ordered_dict_and_counter_fold_evidence(self):
        n, size = 2**59 + 1, 2**60 + 3
        for wrap in (OrderedDict, Counter):
            for outer in (False, True):
                with self.subTest(mapping=wrap.__name__, outer=outer):
                    data = self.records([{}], [n], size)
                    item = data['accuracy_evidence'][0]
                    if outer:
                        data['accuracy_evidence'][0] = wrap(item)
                    else:
                        item['fold_means'][0] = wrap(item['fold_means'][0])
                    self.assertEqual(score_value(data, 0), Fraction(n, size))
                    item['fold_means'][0]['numerator'] = np.float64(n)
                    with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                        score_value(data, 0)

    def test_counter_comparison_keeps_nested_callback_order_during_selection(self):
        class InheritedList(list):
            pass

        class InheritedDict(dict):
            pass

        class Part(int):
            def __eq__(self, other):
                calls.append(int(self))
                return calls[-1] == order[(len(calls) - 1) % 2] and super().__eq__(other)

        for collection, mapping, order in (
                (list, dict, (2, 5)), (list, Counter, (2, 5)),
                (UserList, dict, (5, 2)), (InheritedList, dict, (5, 2)),
                (list, UserDict, (5, 2)), (list, ChainMap, (5, 2)),
                (list, MappingProxyType, (5, 2)), (list, InheritedDict, (5, 2)),
                (list, OrderedDict, (5, 2))):
            with self.subTest(collection=collection, mapping=mapping):
                calls = []
                data = self.records([{}, {}], [2, 1], 5)
                item = Counter(data['accuracy_evidence'][0])
                item['fold_means'] = collection([mapping({'denominator': Part(5), 'numerator': Part(2)})])
                data['accuracy_evidence'][0] = item
                self.assertEqual(best_valid_candidate(data), 0)
                self.assertEqual(calls, list(order))

    def test_equivalent_numpy_and_enum_text_keys_preserve_fold_exactness(self):
        class Field(StrEnum):
            FOLDS = 'fold_means'
            NUMERATOR = 'numerator'

        n, size = 2**59 + 1, 2**60 + 3
        for convert in (np.str_, Field):
            for key in ('fold_means', 'numerator'):
                with self.subTest(convert=convert.__name__, key=key):
                    data = self.records([{}], [n], size)
                    item = data['accuracy_evidence'][0]
                    fold = item['fold_means'][0]
                    mapping = item if key == 'fold_means' else fold
                    mapping[convert(key)] = mapping.pop(key)
                    self.assertEqual(score_value(data, 0), Fraction(n, size))
                    fold['numerator'] = np.float64(n)
                    with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                        score_value(data, 0)

    def test_mapping_proxy_preserves_backing_comparison_veto(self):
        class VetoEvidence(dict):
            def __ne__(self, other):
                calls.append('outer inequality')
                return True

        class VetoFold(dict):
            def __eq__(self, other):
                calls.append('fold equality')
                return False

        for outer in (False, True):
            with self.subTest(outer=outer):
                data = self.records([{}], [1], 2)
                item = data['accuracy_evidence'][0]
                if outer:
                    data['accuracy_evidence'][0] = MappingProxyType(VetoEvidence(item))
                else:
                    item['fold_means'][0] = MappingProxyType(VetoFold(item['fold_means'][0]))
                calls = []
                with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                    score_value(data, 0)
                self.assertEqual(calls, ['outer inequality' if outer else 'fold equality'])

    def test_mapping_proxy_keeps_native_dict_comparison_without_items(self):
        class NativeComparison(dict):
            def items(self):
                raise AssertionError('native dict comparison does not call items')

        n, size = 2**59 + 1, 2**60 + 3
        for outer in (False, True):
            with self.subTest(outer=outer):
                data = self.records([{}], [n], size)
                item = data['accuracy_evidence'][0]
                fold = item['fold_means'][0]
                if outer:
                    data['accuracy_evidence'][0] = MappingProxyType(NativeComparison(item))
                else:
                    fold = NativeComparison(fold)
                    item['fold_means'][0] = MappingProxyType(fold)
                self.assertEqual(score_value(data, 0), Fraction(n, size))
                fold['numerator'] = np.float64(n)
                with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                    score_value(data, 0)

    def test_evidence_key_equality_runs_once(self):
        class Once(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                calls.append(str(other))
                if len(calls) > 1:
                    raise AssertionError('repeated key comparison')
                return str.__eq__(self, other)

        for key in ('fold_means', 'numerator'):
            with self.subTest(key=key):
                data = self.records([{}], [1], 2)
                item = data['accuracy_evidence'][0]
                mapping = item if key == 'fold_means' else item['fold_means'][0]
                mapping[Once(key)] = mapping.pop(key)
                calls = []
                self.assertEqual(score_value(data, 0), Fraction(1, 2))
                self.assertEqual(calls, [key])

    def test_proxy_reads_logical_fold_fields_once(self):
        class ReadOnce(UserDict):
            def __getitem__(self, key):
                if key in calls:
                    raise AssertionError(f'repeated read of {key}')
                calls.append(key)
                return reported if key == 'numerator' else super().__getitem__(key)

        n, size = 2**59 + 1, 2**60 + 3
        for outer in (False, True):
            for valid in (True, False):
                with self.subTest(outer=outer, valid=valid):
                    data = self.records([{}], [n], size)
                    item = data['accuracy_evidence'][0]
                    fold = ReadOnce(numerator=n - 1 if valid else n, denominator=size)
                    item['fold_means'][0] = fold if outer else MappingProxyType(fold)
                    if outer:
                        data['accuracy_evidence'][0] = MappingProxyType(item)
                    reported = n if valid else np.float64(n)
                    calls = []
                    if valid:
                        self.assertEqual(score_value(data, 0), Fraction(n, size))
                    else:
                        with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                            score_value(data, 0)
                    self.assertEqual(calls, ['numerator', 'denominator'])

    def test_invalid_first_record_precedes_later_availability_read(self):
        class Unreadable:
            def __float__(self):
                raise AssertionError('later score was read before checking the first record')

        data = self.records([{}, {}], [1, 1], 2)
        data['mean_test_score'] = [0.5, Unreadable()]
        data['accuracy_evidence'][0]['axes'] = []
        data['accuracy_evidence'][1] = None
        with self.assertRaisesRegex(ValueError, 'does not match its counts'):
            score_ranks(data)

    def tie_decision(self, size, interior, boundary, tolerance):
        params = list(ParameterGrid(self.grid))
        counts = [0] * len(params)
        counts[4], counts[1] = interior, boundary
        data = self.records(params, counts, size)
        if isinstance(tolerance, RevokingTolerance):
            tolerance.receipts = data['accuracy_evidence']
        config = adaptive_search.AdaptiveSearchConfig(regularization='C', refine=False,
            max_expansions=0, allow_boundary_plateau=False, tie_tol=tolerance)
        answer = adaptive_search.next_search_stage(data, self.grid, config)
        self.assertIs(config.tie_tol, tolerance)
        return answer['review']['state'], len(answer['state']['boundary_issues']), answer['state']['identity']

    def test_planner_tie_tolerances_and_raw_config_identity(self):
        for size, boundary, canonical, narrow, decision in (
                (225, 82, Fraction(178, 225), Fraction(np.int16(178), np.int16(225)), 'needs_review'),
                (40001, 40000, 0, np.int8(0), 'accepted'),
                (40001, 40000, 1, np.int8(1), 'needs_review')):
            with self.subTest(narrow=narrow), np.errstate(over='raise'):
                expected = self.tie_decision(size, size, boundary, canonical)
                actual = self.tie_decision(size, size, boundary, narrow)
                self.assertEqual(expected[0], decision)
                self.assertEqual(actual[:2], expected[:2])
                self.assertNotEqual(actual[2], expected[2])

    def test_planner_rereads_availability_after_tolerance_callback(self):
        size = 2**60
        self.assertEqual(self.tie_decision(size, size // 2, size // 2 - 1, 0)[:2], ('accepted', 0))
        tolerance = RevokingTolerance(0)
        self.assertEqual(self.tie_decision(size, size // 2, size // 2 - 1, tolerance)[:2],
                         ('needs_review', 1))
        self.assertIsNone(tolerance.receipts[-1])

    def test_exact_tolerance_comparison_respects_the_operand_protocol(self):
        class Tolerance(Fraction):
            @property
            def __class__(self):
                raise AssertionError('unexpected tolerance type lookup')

            def __ge__(self, difference):
                comparisons.append(difference)
                return True

        comparisons = []
        difference = Fraction(2, 3)
        tolerance = Tolerance(1)
        self.assertTrue(score_within_tolerance(difference, tolerance))
        self.assertTrue(score_nonimproving(difference, Fraction(0), tolerance))
        self.assertEqual(comparisons, [difference, difference])

    def test_completed_expansion_improvement_tolerances(self):
        params = list(ParameterGrid(self.grid))
        for size, gain, tolerance, stalled in (
                (225, 143, Fraction(178, 225), 1),
                (225, 143, Fraction(np.int16(178), np.int16(225)), 1),
                (40001, 1, np.int8(0), 0), (40001, 1, np.int8(1), 1)):
            with self.subTest(tolerance=tolerance), np.errstate(over='raise'):
                config = adaptive_search.AdaptiveSearchConfig(regularization='C', refine=False,
                    allow_boundary_plateau=False, tie_tol=0, improvement_tol=tolerance)
                pending = adaptive_search.next_search_stage(self.records(params, [0] * len(params), size),
                                                           self.grid, config)
                self.assertEqual(pending['phase'], 'expansion-1')
                new = pending['candidates']
                data = self.records(params + new, [0] * len(params) + [gain] * len(new), size)
                answer = adaptive_search.next_search_stage(data, self.grid, config, pending['state'])
                self.assertEqual(answer['state']['stalled_expansions'], stalled)
                self.assertIs(config.improvement_tol, tolerance)


if __name__ == '__main__':
    unittest.main()
