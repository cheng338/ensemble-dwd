"""Policy and provenance checks for optional DWD iteration confirmation."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from joblib import hash as parameter_hash
import numpy as np
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)
from adaptive_search import AdaptiveSearchConfig
from cv_checkpoint import CheckpointError, diagnostics
from ensemble_dwd import EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier
from evaluation_reporting import (candidate_stationarity, dwd_stopping_profile,
                                  fitted_stationarity, refit_stationarity)
from search_support import json_safe
from numerical_confirmation import (NumericalConfirmationConfig, _diagnostic_summary,
                                    compare_rankings, run_numerical_confirmation,
                                    validate_confirmation)


def pipeline(max_iter=3):
    return Pipeline([('scale', StandardScaler()), ('ensemble',
        EnsembleKernelDWD(M=1, theta=.5, max_iter=max_iter, random_state=17))])


def results(means, parameters=None):
    parameters = ([{'ensemble__lambd': value, 'ensemble__gamma': .1}
                   for value in range(1, len(means) + 1)]
                  if parameters is None else parameters)
    values = np.asarray(means, dtype=float)
    return {'params': deepcopy(parameters), 'mean_test_score': values,
            'split0_test_score': values.copy(), 'split1_test_score': values.copy(),
            'mean_fit_time': np.ones(len(values)), 'mean_score_time': np.ones(len(values)) * .1}


def search_record(record):
    record = deepcopy(record)
    record['params'] = [{'estimator__' + name: value for name, value in candidate.items()}
                        for candidate in record['params']]
    return SimpleNamespace(cv_results_=record, n_splits_=2, checkpoint_summary_={
        'diagnostics': [[{'n_iter_': 3, 'converged_': False,
                          'termination_reason_': 'max_iter'}] * 2 for _ in record['params']],
        'new_folds': 2 * len(record['params']), 'reused_folds': 0, 'wall_seconds': .01})


class DerivedDWD(EnsembleKernelDWD):
    pass


class ConfirmationPolicyTests(unittest.TestCase):
    def test_nested_binary_and_ovo_reports_use_the_fitted_learners_and_full_seed_path(self):
        X = np.arange(24.).reshape(-1, 1)
        for ovo in (False, True):
            with self.subTest(ovo=ovo):
                y = np.arange(len(X)) % (3 if ovo else 2)
                binary = Pipeline([('scale', StandardScaler()), ('dwd', EnsembleKernelDWD(
                    M=1, theta=1., sv_selection_ratio=1., max_iter=2, stopping='fixed', random_state=17))])
                predictor = OvOClassifier(binary) if ovo else binary
                model = Pipeline([('inner', Pipeline([('predict', predictor)]))])
                prefix = 'inner__predict__' + ('estimator__' if ovo else '') + 'dwd__'
                profile = dwd_stopping_profile(model, seeds=[1, 2], seed_parameter=prefix + 'random_state')
                self.assertEqual(profile['ovo'], ovo)
                self.assertNotIn('seed', profile)
                other = dwd_stopping_profile(model, seeds=[1, 2], seed_parameter='other__random_state')
                self.assertEqual(other['seed'], 17)
                confirmation = validate_confirmation(model, {}, AdaptiveSearchConfig(prefix=prefix),
                                                      NumericalConfirmationConfig(4))
                self.assertEqual(confirmation['parameter'], prefix + 'max_iter')
                model.fit(X, y)
                facts = diagnostics(model, y)
                refit = refit_stationarity(model, facts)
                if ovo:
                    self.assertEqual(len(facts['pairwise_estimators']), 3)
                    for pair, child, row in zip(predictor.pairs_, predictor.estimators_,
                                                facts['pairwise_estimators'], strict=True):
                        pair_y = np.where(y[np.isin(y, pair)] == pair[0], 1, -1)
                        self.assertEqual(row['diagnostics'], diagnostics(child.named_steps['dwd'], pair_y))
                else:
                    self.assertEqual(facts, diagnostics(binary.named_steps['dwd'], y))
                pairs = 3 if ovo else 1
                for role in ('bases', 'finals'):
                    self.assertEqual(refit[role]['termination_reasons'], {'max_iter': pairs})
                summary = _diagnostic_summary([{'diagnostics': [facts]}], 2)
                self.assertEqual(summary['iteration_counts_reported'], 2 * pairs)
                self.assertEqual(summary['iteration_cap_reached'], 2 * pairs)

    def test_confirmation_targets_the_reported_terminal_not_a_preprocessing_estimator(self):
        shared = EnsembleKernelDWD(max_iter=2)
        model = Pipeline([('select', SelectFromModel(shared)), ('predict', shared)])
        config = NumericalConfirmationConfig(4)
        with self.assertRaisesRegex(ValueError, 'terminal EnsembleKernelDWD'):
            validate_confirmation(model, {}, AdaptiveSearchConfig(prefix='select__estimator__'), config)
        accepted = validate_confirmation(model, {}, AdaptiveSearchConfig(prefix='predict__'), config)
        self.assertEqual(accepted['parameter'], 'predict__max_iter')
        exposed = {**model.get_params(deep=True), 'predict': EnsembleKernelDWD(max_iter=2)}
        with patch.object(model, 'get_params', return_value=exposed), self.assertRaisesRegex(
                ValueError, 'terminal EnsembleKernelDWD'):
            validate_confirmation(model, {}, AdaptiveSearchConfig(prefix='predict__'), config)

    def test_ambiguous_underscore_path_routes_to_the_preprocessor(self):
        earlier = EnsembleKernelDWD(max_iter=2, random_state=11)
        final = EnsembleKernelDWD(max_iter=3, random_state=17)
        selector = SelectFromModel(earlier, importance_getter='final_estimator_.intercept_', threshold=-1)
        model = Pipeline([('a', Pipeline([('_wrap', selector)])),
                          ('a_', Pipeline([('wrap', OvOClassifier(final))]))])
        prefix = 'a___wrap__estimator__'
        seed_parameter = prefix + 'random_state'
        # The flattened key exists, but set_params splits it as a / _wrap.
        model.set_params(**{prefix + 'max_iter': 7, seed_parameter: 53})
        self.assertEqual((earlier.max_iter, earlier.random_state), (7, 53))
        self.assertEqual((final.max_iter, final.random_state), (3, 17))
        with self.assertRaisesRegex(ValueError, 'terminal EnsembleKernelDWD'):
            validate_confirmation(model, {}, AdaptiveSearchConfig(prefix=prefix), NumericalConfirmationConfig(9))
        profile = dwd_stopping_profile(model, seeds=[1, 2], seed_parameter=seed_parameter)
        self.assertEqual(profile['seed'], final.random_state)

    def test_confirmation_rejects_an_empty_component_in_a_nonempty_prefix(self):
        leaf = EnsembleKernelDWD(max_iter=2)
        for model in (leaf, Pipeline([('', leaf)])):
            with self.subTest(model=type(model)), self.assertRaisesRegex(ValueError, 'empty component'):
                validate_confirmation(model, {}, AdaptiveSearchConfig(prefix='__'), NumericalConfirmationConfig(4))

    def test_extended_tolerance_survives_profile_and_candidate_json(self):
        value = np.nextafter(np.longdouble(1), np.longdouble(2))
        model = pipeline().set_params(ensemble__tol=value)
        profile = dwd_stopping_profile(model)
        record = json.loads(json.dumps(json_safe({'settings': profile, 'params': {'ensemble__tol': value},
                                                   'array': np.array(value)}), allow_nan=False))
        for saved in (record['settings']['tol'], record['params']['ensemble__tol'], record['array']):
            self.assertEqual(np.longdouble(saved), value)
        self.assertIsNone(json_safe(np.array(np.longdouble('inf'))))

    def test_report_preserves_random_state_and_identifies_the_seed_schedule(self):
        rng = np.random.RandomState(51)
        model = pipeline().set_params(ensemble__random_state=rng)
        state = parameter_hash(rng.get_state())
        expected = {'type': 'numpy.random.RandomState', 'state_hash': state}
        self.assertEqual(dwd_stopping_profile(model)['seed'], expected)
        self.assertEqual(parameter_hash(rng.get_state()), state)
        # A seed schedule may apply to another pipeline parameter.
        profile = dwd_stopping_profile(model, seeds=[1, 2], seed_parameter='other__random_state')
        self.assertEqual(profile['seed'], expected)
        self.assertEqual(profile['cv_seeds'], [1, 2])
        model.steps[-1] = ('ovo', OvOClassifier(model.steps[-1][1]))
        profile = dwd_stopping_profile(model, seeds=[1, 2], seed_parameter='ovo__estimator__random_state')
        self.assertNotIn('seed', profile)

    def test_partial_ovo_coverage_preserves_known_flags_and_missing_slots(self):
        profile = {'ovo': True, 'M': 2}
        one_pair = {'converged_': [True, False, True], 'final_estimator': {'termination_reason_': 'max_iter'}}
        partial = {'pairwise_estimators': [{'diagnostics': one_pair}]}
        summary = fitted_stationarity(partial, profile, 3)
        self.assertEqual([summary['bases'][field] for field in ('met', 'missed', 'unknown')], [1, 1, 4])
        self.assertEqual([summary['finals'][field] for field in ('met', 'missed', 'unknown')], [1, 0, 2])
        self.assertEqual(summary['bases']['termination_reasons'], {'unknown': 6})
        self.assertEqual(summary['finals']['termination_reasons'], {'unknown': 2, 'max_iter': 1})
        for invalid_vector in ([True], [1, 0, 1]):
            one_pair['converged_'] = invalid_vector
            self.assertEqual(fitted_stationarity(partial, profile, 3)['bases']['unknown'], 6)

    def test_ineligible_receipt_has_no_assessed_learners(self):
        records = [(42, 0, ({'state': 'ineligible', 'score': None,
                              'failure': {'category': 'ineligible_selection'}}, True))]
        summary = candidate_stationarity({'ovo': False, 'M': 5}, [], records)
        self.assertEqual(summary['ineligible_evaluations'], 1)
        self.assertTrue(summary['evaluations'][0]['replayed'])
        self.assertEqual(summary['evaluations'][0]['failure_category'], 'ineligible_selection')
        self.assertNotIn('bases', summary['evaluations'][0])
        self.assertEqual(summary['bases']['unknown'], 0)

    def test_configuration_requires_explicit_larger_integer_budget(self):
        with self.assertRaises(TypeError):
            NumericalConfirmationConfig()
        for kwargs in ({'max_iter': 0}, {'max_iter': True}, {'max_iter': 2.5},
                       {'max_iter': np.bool_(True)}, {'max_iter': 5, 'top_k': 1},
                       {'max_iter': 5, 'top_k': True}, {'max_iter': 5, 'top_k': 2.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NumericalConfirmationConfig(**kwargs)
        value = NumericalConfirmationConfig(np.int64(5), np.int64(2))
        self.assertEqual(value.top_k, 2)

    def test_validation_preserves_profile_and_accepts_binary_and_nested_paths(self):
        config = NumericalConfirmationConfig(6)
        original = pipeline()
        before = parameter_hash(original)
        profile = validate_confirmation(original, {'ensemble__lambd': [1.]},
                                        AdaptiveSearchConfig(), config)
        self.assertEqual(profile['parameter'], 'ensemble__max_iter')
        self.assertEqual(profile['max_iter'], 3)
        self.assertEqual(profile['confirmation_max_iter'], 6)
        self.assertEqual(profile['stopping'], 'objective')
        self.assertEqual(profile['obj_tol'], 1e-5)
        self.assertEqual(parameter_hash(original), before)
        multiclass = Pipeline([('scale', StandardScaler()), ('ovo',
            OvOClassifier(EnsembleKernelDWD(max_iter=3)))])
        nested = validate_confirmation(multiclass, {},
                    AdaptiveSearchConfig(prefix='ovo__estimator__'), config)
        self.assertEqual(nested['parameter'], 'ovo__estimator__max_iter')
        direct = validate_confirmation(EnsembleKernelDWD(max_iter=3), {},
                    AdaptiveSearchConfig(prefix=''), config)
        self.assertEqual(direct['parameter'], 'max_iter')

    def test_invalid_target_caps_prefixes_and_grid_replacements(self):
        config = NumericalConfirmationConfig(6)
        invalid = [pipeline(0), pipeline(True), pipeline(3.), pipeline(6), pipeline(7),
                   Pipeline([('ensemble', EnsembleKernelSVM())]),
                   Pipeline([('ensemble', DerivedDWD(max_iter=3))])]
        for original in invalid:
            with self.subTest(original=original), self.assertRaises(ValueError):
                validate_confirmation(original, {}, AdaptiveSearchConfig(), config)
        for prefix in ('ensemble', 'ensemble____'):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                validate_confirmation(pipeline(), {}, AdaptiveSearchConfig(prefix=prefix), config)
        for name in ('ensemble__max_iter', 'ensemble', 'steps', 'ensemble__steps'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_confirmation(pipeline(), {name: [3]}, AdaptiveSearchConfig(), config)
        with self.assertRaises(ValueError):
            validate_confirmation(pipeline(), {}, AdaptiveSearchConfig(regularization='C'), config)
        with self.assertRaises(TypeError):
            validate_confirmation(pipeline(), {}, AdaptiveSearchConfig(), {'max_iter': 6})

    def test_nested_estimator_replacements_are_rejected(self):
        original = Pipeline([('ovo', OvOClassifier(EnsembleKernelDWD(max_iter=3)))])
        for name in ('ovo', 'ovo__estimator', 'steps', 'ovo__steps',
                     'ovo__estimator__max_iter'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_confirmation(original, {name: [None]},
                    AdaptiveSearchConfig(prefix='ovo__estimator__'), NumericalConfirmationConfig(6))

    def test_rank_gate_checks_ties_and_competitors_below_unchanged_winner(self):
        baseline = results([.9, .8, .8])
        self.assertEqual(compare_rankings(baseline, results([.95, .85, .85]))['state'], 'stable')
        for after in ([.9, .8, .7], [.9, .7, .8], [.9, .9, .9], [.8, .9, .9]):
            with self.subTest(after=after):
                report = compare_rankings(baseline, results(after))
                self.assertEqual(report['state'], 'needs_review')
                self.assertTrue(report['ranking_changed'])
        before = results([.9, .8, .7])
        self.assertTrue(compare_rankings(before, results([.9, .7, .8]))['ranking_changed'])
        self.assertTrue(compare_rankings(results([.9, .8]),
            results([.9, np.nextafter(.9, 0.)]))['state'] == 'stable')
        self.assertTrue(compare_rankings(results([.9, .9]),
            results([.9, np.nextafter(.9, 0.)]))['ranking_changed'])

    def test_invalid_fold_held_even_if_aggregate_is_finite(self):
        after = results([.9, .8])
        after['split1_test_score'][1] = np.nan
        report = compare_rankings(results([.9, .8]), after)
        self.assertEqual(report['state'], 'needs_review')
        self.assertEqual(report['eligible'].tolist(), [True, False])
        self.assertEqual(report['confirmation_order'], [0])
        with self.assertRaises(ValueError):
            compare_rankings(after, results([.9, .8]))

    def test_diagnostic_counts_visit_original_learners_once(self):
        binary = {'n_iter_': [2, 2, 3], 'converged_': [True, True, False],
                  'base_diagnostics_': [
                      {'n_iter': 2, 'converged': True, 'termination_reason': 'objective_tolerance',
                       'objective_tolerance_met': True},
                      {'n_iter': 2, 'converged': False, 'termination_reason': 'objective_tolerance',
                       'objective_tolerance_met': True}],
                  'final_estimator': {'n_iter_': 3, 'converged_': False,
                                      'termination_reason_': 'max_iter'}}
        multiclass = {'pairwise_estimators': [{'pair': [0, 1], 'diagnostics': binary},
                                             {'pair': [0, 2], 'diagnostics': binary}]}
        report = _diagnostic_summary([{'diagnostics': [[multiclass]]}], 3)
        self.assertEqual(report['learner_records'], 6)
        self.assertEqual(report['converged_true'], 2)
        self.assertEqual(report['converged_false'], 4)
        self.assertEqual(report['objective_tolerance_true'], 4)
        self.assertEqual(report['iteration_cap_reached'], 2)
        self.assertEqual(report['termination_reasons'], {'max_iter': 2, 'objective_tolerance': 4})

    def test_iteration_cap_counts_match_across_checkpoint_compaction(self):
        cap = 3
        model = EnsembleKernelDWD(M=15, max_iter=cap)
        model.final_estimator_ = SimpleNamespace(n_iter_=cap, termination_reason_='max_iter')
        for early in (0, 4):
            with self.subTest(early=early):
                model.n_iter_ = np.array([cap - 1] * early + [cap] * (16 - early))
                model.base_diagnostics_ = [
                    {'n_iter': int(n), 'termination_reason': 'objective_tolerance',
                     'objective_tolerance_met': True, 'optimality_met': False, 'criterion_reached': True}
                    for n in model.n_iter_[:-1]]
                full = diagnostics(model)
                self.assertIn('base_diagnostics_', full)
                for record in model.base_diagnostics_:
                    record['padding'] = 'x' * 2400
                compact = diagnostics(model)
                self.assertNotIn('base_diagnostics_', compact)
                self.assertEqual(compact['n_iter_'], model.n_iter_.tolist())
                for wrapper in (full, compact):
                    report = _diagnostic_summary([{'diagnostics': [wrapper]}], cap)
                    self.assertEqual(report['iteration_cap_reached'], 16 - early)
                    self.assertEqual(report['iteration_counts_reported'], 16)
                    self.assertEqual(report['learner_records'], 16)
                    self.assertEqual(report['termination_reasons'], {'objective_tolerance': 15, 'max_iter': 1})
                    for flag in ('objective_tolerance', 'optimality', 'criterion_reached'):
                        self.assertEqual(report[flag + '_unknown'], 16 if wrapper is compact else 1)
                pairs = {'pairwise_estimators': [{'diagnostics': w} for w in (full, compact)]}
                combined = _diagnostic_summary([{'diagnostics': [[pairs]]}], cap)
                self.assertEqual(combined['iteration_cap_reached'], 2 * (16 - early))
                self.assertEqual(combined['iteration_counts_reported'], 32)

    def test_oversized_iteration_vector_preserves_baseline_cap_and_coverage(self):
        cap = 3
        model = EnsembleKernelDWD(M=np.int16(32767), max_iter=cap)
        count = int(model.M)
        model.n_iter_ = np.repeat(cap, count + 1)
        model.n_iter_[0] -= 1
        model.base_diagnostics_ = [{'n_iter': int(n)} for n in model.n_iter_[:-1]]
        model.final_estimator_ = SimpleNamespace(n_iter_=cap)
        compact = diagnostics(model)
        self.assertNotIn('base_diagnostics_', compact)
        self.assertNotIn('n_iter_', compact)
        self.assertEqual(compact['base_iteration_cap'], {'max_iter': cap, 'reached': count - 1})
        evidence = [{'diagnostics': [compact]}]
        report = _diagnostic_summary(evidence, cap)
        self.assertEqual(report['iteration_cap_reached'], count)
        self.assertEqual(report['iteration_counts_reported'], count + 1)
        other = _diagnostic_summary(evidence, cap + 1)
        self.assertEqual(other['iteration_counts_reported'], 1)
        self.assertEqual(other['iteration_cap_reached'], 0)
        del compact['base_iteration_cap']  # An older receipt can lack both sources.
        older = _diagnostic_summary(evidence, cap)
        self.assertEqual(older['iteration_counts_reported'], 1)
        self.assertEqual(older['learner_records'], count + 1)
        self.assertEqual(older['iteration_cap_reached'], 1)

    def test_legacy_receipt_counts_subsets_when_base_iterations_are_missing(self):
        wrapper = {'subset_sizes': [9] * 15, 'converged_': [True] * 11 + [False] * 5,
                   'final_estimator': {'n_iter_': 2, 'converged_': False}}
        evidence = [{'diagnostics': [wrapper]}]
        for keep_iterations in (False, True):
            if keep_iterations:
                wrapper['n_iter_'] = [2] * 16
            report = _diagnostic_summary(evidence, 2)
            self.assertEqual(report['learner_records'], 16)
            self.assertEqual(report['iteration_counts_reported'], 16 if keep_iterations else 1)
            self.assertEqual(report['iteration_cap_reached'], 16 if keep_iterations else 1)
            self.assertEqual(report['converged_true'], 11)
            self.assertEqual(report['converged_false'], 5)
            self.assertEqual(report['converged_unknown'], 0)

    def run_mock(self, before, after, folder, *, resume=False):
        original = pipeline()
        baseline = search_record(before)
        rows = [{'params': candidate, 'stage': 'coarse', 'stage_index': index}
                for index, candidate in enumerate(before['params'])]
        captured = {}

        class Checkpoint:
            def __init__(self, child_dir, estimator, X, y, folds, **kwargs):
                captured.update(directory=child_dir, estimator=estimator, folds=folds, **kwargs)
                self.identity_sha256 = 'child-context'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def search(self, grid, *, stage):
                captured.update(grid=grid, stage=stage)
                selected = [{name: value[0] for name, value in candidate.items()} for candidate in grid]
                return search_record(results(after, selected))

        folds = [(np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1]))]
        with patch('numerical_confirmation.CheckpointedCV', Checkpoint):
            report = run_numerical_confirmation(
                pipeline=original, results=before, rows=rows, searches={'coarse': baseline},
                folds=folds, X=np.ones((4, 1)), y=np.array([0, 1, 0, 1]), run_dir=folder,
                config=NumericalConfirmationConfig(6, top_k=3), search_config=AdaptiveSearchConfig(),
                jobs=2, error_policy='nan', resume=resume, cv_seeds=None, seed_parameter=None,
                reuse_equivalent_folds=True, parent_identity='original-context')
        return report, captured, original

    def test_shortlist_freezes_stable_ranking_and_changes_only_cloned_cap(self):
        parameters = [{'ensemble__lambd': np.float64(index + 1),
                       'ensemble__gamma': np.float32(.1),
                       'ensemble__kernel_kws': {'shape': [1, 2]}}
                      for index in range(4)]
        before = results([.8, .9, .9, np.nan], parameters)
        original_hash = parameter_hash(before)
        with tempfile.TemporaryDirectory() as folder:
            report, captured, original = self.run_mock(before, [.95, .95, .85], folder)
        self.assertEqual(report['shortlist_indices'], [1, 2, 0])
        self.assertEqual(report['state'], 'stable')
        self.assertEqual(report['baseline_ranking'], [1, 2, 0])
        self.assertEqual(report['confirmation_ranking'], [1, 2, 0])
        self.assertEqual(report['shortlist'][0]['baseline_rank'], 1)
        self.assertEqual(report['shortlist'][1]['confirmation_rank'], 1)
        self.assertEqual(captured['estimator'].get_params()['ensemble__max_iter'], 6)
        self.assertEqual(original.get_params()['ensemble__max_iter'], 3)
        self.assertEqual(parameter_hash(before), original_hash)
        self.assertEqual(captured['directory'].name, 'numerical-confirmation')
        self.assertFalse(captured['resume'])
        self.assertEqual(captured['jobs'], 2)
        self.assertEqual(captured['provenance']['parent_identity_sha256'], 'original-context')
        self.assertEqual(captured['provenance']['shortlist_parameter_hashes'],
                         [parameter_hash(parameters[index]) for index in (1, 2, 0)])
        for candidate, index in zip(captured['grid'], (1, 2, 0), strict=True):
            selected = {name: values[0] for name, values in candidate.items()}
            self.assertEqual(parameter_hash(selected), parameter_hash(parameters[index]))
            self.assertNotIn('ensemble__max_iter', selected)
        self.assertEqual(report['checkpoint_summary']['executed_folds'], 6)
        self.assertFalse(report['held_out_scored'])

    def test_parent_resume_creates_new_child_only_until_child_identity_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            _, captured, _ = self.run_mock(results([.9, .8]), [.9, .8], folder, resume=True)
            self.assertFalse(captured['resume'])
            child = Path(folder) / 'numerical-confirmation' / 'cv-checkpoints'
            child.mkdir(parents=True)
            (child / 'identity.json').write_text('{}', encoding='utf-8')
            _, captured, _ = self.run_mock(results([.9, .8]), [.9, .8], folder, resume=True)
            self.assertTrue(captured['resume'])
            _, captured, _ = self.run_mock(results([.9, .8]), [.9, .8], folder, resume=False)
            self.assertFalse(captured['resume'])

    def test_missing_child_identity_with_old_receipts_is_not_recreated(self):
        with tempfile.TemporaryDirectory() as folder:
            child = Path(folder) / 'numerical-confirmation' / 'cv-checkpoints' / 'folds'
            child.mkdir(parents=True)
            saved = child / 'old.json'
            saved.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(CheckpointError, 'without their checkpoint identity'):
                self.run_mock(results([.9, .8]), [.9, .8], folder, resume=True)
            self.assertEqual(saved.read_text(encoding='utf-8'), '{}')
            self.assertFalse((child.parent / 'identity.json').exists())

    def test_candidate_numerical_overrides_are_preserved_and_reported(self):
        params = [{'ensemble__lambd': 1., 'ensemble__stopping': 'fixed', 'ensemble__obj_tol': 0.},
                  {'ensemble__lambd': 2., 'ensemble__tol': 1e-5}]
        with tempfile.TemporaryDirectory() as folder:
            report, captured, _ = self.run_mock(results([.9, .8], params), [.9, .8], folder)
        self.assertEqual(report['profile']['stopping'], 'objective')
        self.assertEqual(report['shortlist'][0]['profile']['stopping'], 'fixed')
        self.assertEqual(report['shortlist'][0]['profile']['obj_tol'], 0.)
        self.assertEqual(report['shortlist'][1]['profile']['tol'], 1e-5)
        for actual, expected in zip(captured['grid'], params, strict=True):
            self.assertEqual({key: value[0] for key, value in actual.items()}, expected)

    def test_insufficient_shortlist_does_not_start_confirmation(self):
        before = results([.9, np.nan])
        with tempfile.TemporaryDirectory() as folder:
            report, captured, _ = self.run_mock(before, [], folder)
        self.assertEqual(report['state'], 'needs_review')
        self.assertEqual(report['candidate_count'], 1)
        self.assertEqual(captured, {})

    def test_mismatched_original_evidence_is_rejected_before_dispatch(self):
        before = results([.9, .8])
        with tempfile.TemporaryDirectory() as folder:
            with patch('numerical_confirmation.bare_parameters', return_value={'wrong': 1}):
                with self.assertRaisesRegex(ValueError, 'baseline does not match'):
                    self.run_mock(before, [.9, .8], folder)

    def test_duplicate_tuples_are_not_counted_as_distinct_competitors(self):
        before = results([.9, .9], [{'ensemble__lambd': 1.}] * 2)
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, 'duplicate'):
            self.run_mock(before, [.9, .9], folder)

    def test_stage_summary_omits_nonshortlist_diagnostics_but_keeps_costs(self):
        original_record = search_record
        calls = []

        def annotated(record):
            answer = original_record(record)
            if not calls:
                answer.checkpoint_summary_['diagnostics'][0][0]['fact'] = 'selected learner detail'
                answer.checkpoint_summary_['diagnostics'][3][0]['fact'] = 'unselected detail' * 10000
                answer.checkpoint_summary_['seed_results'] = {'unselected detail': [0] * 10000}
                answer.checkpoint_summary_['candidate_count'] = 4
            calls.append(True)
            return answer

        with tempfile.TemporaryDirectory() as folder:
            with patch.object(sys.modules[__name__], 'search_record', side_effect=annotated):
                report, _, _ = self.run_mock(results([.9, .8, .7, .6]), [.9, .8, .7], folder)
        summary = report['baseline_stage_summaries']['coarse']['checkpoint_summary']
        self.assertEqual(summary['candidate_count'], 4)
        self.assertEqual(summary['new_folds'], 8)
        self.assertEqual(summary['wall_seconds'], .01)
        self.assertNotIn('diagnostics', summary)
        self.assertNotIn('seed_results', summary)
        self.assertEqual(report['shortlist'][0]['baseline']['diagnostics'][0]['fact'],
                         'selected learner detail')
        self.assertNotIn('unselected detail', str(report))


if __name__ == '__main__':
    unittest.main()
