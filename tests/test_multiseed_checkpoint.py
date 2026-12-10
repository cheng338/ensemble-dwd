"""Sampling-seed aggregation, immutable identity and partial-resume controls."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
import weakref
from unittest.mock import patch

import numpy as np
from runtime_test_support import synthetic_runtime
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
import cv_checkpoint as checkpoint
from ensemble_dwd import EnsembleKernelDWD, IneligibleSelectionError, IneligibleSubsetError, OvOClassifier


class SeededClassifier(ClassifierMixin, BaseEstimator):
    events = []
    interrupt_at = None

    def __init__(self, offset=0., invalid_seed=None, random_state=42, label='a',
                 invalid_subset_seed=None):
        self.offset = offset
        self.invalid_seed = invalid_seed
        self.invalid_subset_seed = invalid_subset_seed
        self.random_state = random_state
        self.label = label

    def fit(self, X, y):
        type(self).events.append((self.offset, self.random_state, self.label))
        if type(self).interrupt_at == len(type(self).events):
            raise KeyboardInterrupt('deliberate seed-fold interruption')
        if self.random_state == self.invalid_seed:
            raise IneligibleSelectionError('deliberate ineligible seed')
        if self.random_state == self.invalid_subset_seed:
            raise IneligibleSubsetError('deliberate single-class subset')
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.threshold_ = self.offset + np.random.RandomState(self.random_state).uniform(-1., 1.)
        self.n_iter_ = self.random_state + 1
        return self

    def predict(self, X):
        return self.classes_[(np.asarray(X)[:, 0] > self.threshold_).astype(int)]


class ReplacingClassifier(ClassifierMixin, BaseEstimator):
    """A wrapper whose nonstandard setter can silently replace its child."""
    def __init__(self, estimator=None, swap=False):
        self.estimator = estimator
        self.swap = swap

    def set_params(self, **params):
        super().set_params(**params)
        if self.swap:
            self.estimator = SeededClassifier(random_state=self.estimator.random_state)
        return self


class ExpiredCriterionFinal:
    property_reads = 0

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.n_iter_ = 1
        self.converged_ = False
        self.termination_reason_ = 'max_iter'
        flag = np.array(False)
        self.objective_tolerance_met_ = weakref.proxy(flag)
        return self

    def decision_function(self, X):
        return X[:, 0]

    @property
    def optimality_met_(self):
        type(self).property_reads += 1
        raise AssertionError('optional reporting property was invoked')


class EnsembleWithExpiredFinal(EnsembleKernelDWD):
    def _make_estimator(self, kernel_kws):
        created = getattr(self, 'created_learners_', 0)
        self.created_learners_ = created + 1
        if created < self.M:
            return super()._make_estimator(kernel_kws)
        return ExpiredCriterionFinal()


class MultiSeedCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name) / 'run'
        self.X = np.array([[-4., 0.], [-3., 1.], [-2., 3.], [-1., 5.],
                           [1., 8.], [2., 13.], [3., 21.], [4., 34.]])
        self.y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.folds = list(StratifiedKFold(2, shuffle=True, random_state=42).split(self.X, self.y))
        self.pipeline = Pipeline([('scale', StandardScaler()), ('model', SeededClassifier())])
        self.seeds = (0, 4, 8)
        self.grid = {'model__offset': [-.5, .5]}
        self.runtime = synthetic_runtime(source='fixed-test-runtime')
        runtime_patch = patch.object(checkpoint, 'runtime_fingerprint', side_effect=lambda **kwargs: deepcopy(self.runtime))
        runtime_patch.start()
        self.addCleanup(runtime_patch.stop)
        SeededClassifier.events = []
        SeededClassifier.interrupt_at = None

    def session(self, **kwargs):
        options = dict(run_dir=self.run, estimator=self.pipeline, X=self.X, y=self.y,
                       folds=self.folds, cv_seeds=self.seeds, seed_parameter='model__random_state')
        options.update(kwargs)
        store = checkpoint.CheckpointedCV(**options)
        # Production workflows create this directory through new_run_directory.
        # Create it after validation so invalid-constructor tests still prove
        # that no run files were written.
        (Path(options['run_dir']) / 'failures').mkdir(parents=True, exist_ok=True)
        return store

    def test_failed_optional_counts_preserve_single_and_repeated_seed_rankings(self):
        for seeds in (None, self.seeds):
            with self.subTest(seeds=seeds):
                options = {'run_dir': self.run / ('single' if seeds is None else 'repeated'),
                           'cv_seeds': seeds, 'seed_parameter': None if seeds is None else 'model__random_state'}
                with self.session(**options) as store:
                    first = store.search(self.grid)
                with self.session(**options, resume=True) as store, \
                        patch.object(checkpoint, 'summarize_eligibility', side_effect=ValueError), \
                        patch.object(checkpoint, 'ensemble_sampling_seed', side_effect=RuntimeError):
                    result = store.search(self.grid)
                self.assertIsNone(result.checkpoint_summary_['eligibility'])
                self.assertEqual(result.checkpoint_summary_['eligibility_error'], 'ValueError')
                self.assertEqual(result.best_index_, first.best_index_)
                np.testing.assert_array_equal(result.cv_results_['mean_test_score'],
                                              first.cv_results_['mean_test_score'])
                self.assertEqual(result.checkpoint_summary_['new_folds'], 0)
                if seeds is None:
                    self.assertEqual(result.checkpoint_summary_['candidate_sampling_seeds'],
                                     [{'reporting_status': 'unavailable', 'error_type': 'RuntimeError'}] * 2)

    def test_solver_warning_is_one_per_stage_and_survives_replay(self):
        model = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1.,
                                  max_iter=1, tol=1e-12, stopping='optimality')
        pipeline = clone(self.pipeline).set_params(model=model)
        grid = {'model__gamma': [.1, .2]}
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always', ConvergenceWarning)
            for resume in (False, True):
                seen.clear()
                with self.session(estimator=pipeline, cv_seeds=(1, 2), resume=resume) as store:
                    result = store.search(grid, stage='coarse')
                notices = [item for item in seen if issubclass(item.category, ConvergenceWarning)]
                self.assertEqual(len(notices), 1)
                self.assertIn("Checkpointed CV stage 'coarse'", str(notices[0].message))
                self.assertEqual(result.checkpoint_summary_['new_folds'], 0 if resume else 8)
                for candidate in result.checkpoint_summary_['diagnostics']:
                    for seed in candidate:
                        for fold in seed:
                            self.assertEqual(fold['ensemble_solver_outcomes'],
                                             {'bases': {'cap': 1}, 'finals': {'cap': 1}})

    def test_expired_final_criterion_preserves_fold_scores_and_replay(self):
        model = EnsembleWithExpiredFinal(M=1, theta=1., sv_selection_ratio=1.,
                                         gamma=.1, max_iter=1, obj_tol=0., stopping='objective')
        expected = {'bases': {'cap': 1}, 'finals': {'unknown': 1}}
        ExpiredCriterionFinal.property_reads = 0
        for resume in (False, True):
            with self.subTest(resume=resume), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always', ConvergenceWarning)
                with self.session(estimator=model, cv_seeds=None, seed_parameter=None,
                                  resume=resume) as store:
                    result = store.search({}, stage='coarse')
                notices = [item for item in seen if issubclass(item.category, ConvergenceWarning)]
                self.assertEqual(len(notices), 1)
                self.assertIn("Checkpointed CV stage 'coarse'", str(notices[0].message))
                self.assertIn('2 of 2 base learners', str(notices[0].message))
                self.assertEqual(result.best_score_, 1.)
                summary = result.checkpoint_summary_
                self.assertEqual(summary['new_folds'], 0 if resume else len(self.folds))
                self.assertEqual(summary['reused_folds'], len(self.folds) if resume else 0)
                for fold in summary['diagnostics'][0]:
                    self.assertEqual(fold['ensemble_solver_outcomes'], expected)
                    self.assertNotIn('optimality_met_', fold['final_estimator'])
                    self.assertNotIn('objective_tolerance_met_', fold['final_estimator'])
                self.assertEqual(ExpiredCriterionFinal.property_reads, 0)

                receipts = {p.name: p.read_bytes() for p in
                            (self.run / 'cv-checkpoints/folds').glob('*.json')}
                if resume:
                    self.assertEqual(receipts, original)
                else:
                    original = receipts
                    self.assertEqual(len(receipts), len(self.folds))
                    for content in receipts.values():
                        record = json.loads(content)['payload']
                        self.assertEqual(record['state'], 'complete')
                        self.assertEqual(record['diagnostics']['ensemble_solver_outcomes'], expected)
                        size = len(self.folds[record['fold']][1])
                        self.assertEqual(record['accuracy_counts'], {'correct': size, 'n_validation': size})

    def test_parallel_pair_pipeline_solver_warning_as_error_preserves_completed_folds(self):
        binary = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1.,
                                   max_iter=1, stopping='objective', obj_tol=0.)
        model = OvOClassifier(Pipeline([('scale', StandardScaler()), ('dwd', binary)]), n_jobs=2)
        y = np.repeat(np.arange(3), 6)
        X = np.column_stack((np.arange(len(y)), np.arange(len(y)) % 5))
        folds = list(StratifiedKFold(2).split(X, y))
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            with self.session(estimator=model, X=X, y=y, folds=folds,
                              cv_seeds=None, seed_parameter=None) as store:
                with self.assertRaisesRegex(ConvergenceWarning, 'Checkpointed CV stage'):
                    store.search({})
        receipts = list((self.run / 'cv-checkpoints' / 'folds').glob('*.json'))
        self.assertEqual(len(receipts), len(folds))
        for path in receipts:
            record = json.loads(path.read_text())['payload']
            self.assertEqual(record['state'], 'complete')
            self.assertEqual(record['diagnostics']['ensemble_solver_outcomes'],
                             {'bases': {'cap': 3}, 'finals': {'cap': 3}})
        self.assertFalse(list((self.run / 'failures').glob('*.json')))

    def test_validation_normalizes_without_mutating_input(self):
        for values in ([0, np.int64(4)], (0, 4), np.array([0, 4], dtype=np.uint64)):
            actual = checkpoint.validate_cv_seeds(values)
            self.assertEqual(actual, (0, 4))
            self.assertTrue(all(type(seed) is int for seed in actual))
        values = [0, 4]
        with self.session(cv_seeds=values) as store:
            values.append(8)
            self.assertEqual(store.cv_seeds, (0, 4))
            self.assertEqual(store.identity['seed_policy']['seeds'], [0, 4])
        self.assertIsNone(checkpoint.validate_cv_seeds(None))
        self.assertEqual(checkpoint.validate_seed(np.uint64(2 ** 32 - 1)), 2 ** 32 - 1)

    def test_invalid_seeds_are_rejected_before_writing(self):
        values = [[], (), [0, 0], [True], [np.bool_(False)], [-1], [2 ** 32], [1.],
                  {0, 1}, '1,2', iter([1, 2]), np.array([[1, 2]]),
                  np.array([1.]), np.array([1], dtype=object), np.array([True])]
        for seeds in values:
            with self.subTest(seeds=repr(seeds)), self.assertRaises(ValueError):
                self.session(cv_seeds=seeds)
        self.assertFalse(self.run.exists())

    def test_seed_parameter_must_be_an_existing_integer_random_state(self):
        for name in (None, '', 'model__offset', 'missing__random_state', 'model____random_state'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.session(seed_parameter=name)
        with self.assertRaises(ValueError):
            self.session(cv_seeds=None)
        for seed in (None, True, 1.5, np.random.RandomState(1)):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                self.session(estimator=clone(self.pipeline).set_params(model__random_state=seed))
        self.assertFalse(self.run.exists())

    def test_explicit_manual_loop_and_timing_aggregation(self):
        candidates = list(ParameterGrid(self.grid))
        expected = np.empty((len(candidates), len(self.seeds), len(self.folds)))
        for ci, parameters in enumerate(candidates):
            for si, seed in enumerate(self.seeds):
                for fi, (train, validation) in enumerate(self.folds):
                    model = clone(self.pipeline).set_params(**parameters, model__random_state=seed)
                    model.fit(self.X[train], self.y[train])
                    expected[ci, si, fi] = accuracy_score(self.y[validation], model.predict(self.X[validation]))
        SeededClassifier.events = []
        with self.session() as store:
            result = store.search(self.grid)
        np.testing.assert_array_equal(result.seed_results_['scores'], expected)
        fold_means = expected.mean(axis=1)
        for fi in range(len(self.folds)):
            np.testing.assert_array_equal(result.cv_results_[f'split{fi}_test_score'], fold_means[:, fi])
        np.testing.assert_array_equal(result.cv_results_['mean_test_score'], fold_means.mean(axis=1))
        np.testing.assert_array_equal(result.cv_results_['std_test_score'], fold_means.std(axis=1))
        for singular, plural in (('fit_time', 'fit_times'), ('score_time', 'score_times')):
            work = result.seed_results_[plural].sum(axis=1)
            np.testing.assert_array_equal(result.cv_results_['mean_' + singular], work.mean(axis=1))
            np.testing.assert_array_equal(result.cv_results_['std_' + singular], work.std(axis=1))
        self.assertEqual(result.n_splits_, 2)
        self.assertEqual(result.checkpoint_summary_['candidate_count'], 2)
        self.assertEqual(result.checkpoint_summary_['evaluation_count'], 12)
        self.assertEqual(result.checkpoint_summary_['new_folds'], 12)
        self.assertEqual(result.checkpoint_summary_['executed_folds'], 12)
        self.assertEqual(result.seed_results_['axes'], ['candidate', 'seed', 'fold'])
        self.assertNotIn('estimator__model__random_state', result.cv_results_['params'][0])
        self.assertEqual(result.seed_results_['candidate_params'], candidates)
        self.assertEqual([row['new_folds'] for row in result.checkpoint_summary_['seed_counts']], [4, 4, 4])
        self.assertEqual(self.pipeline.get_params()['model__random_state'], 42)

    def test_actual_receipts_and_diagnostics_identify_every_seed(self):
        with self.session() as store:
            result = store.search({'model__offset': [0.]})
        task_ids = result.seed_results_['receipt_task_sha256'][0]
        self.assertEqual(len({task for row in task_ids for task in row}), 6)
        for si, seed in enumerate(self.seeds):
            for fi, task in enumerate(task_ids[si]):
                record = json.loads((self.run / 'cv-checkpoints/folds' / (task + '.json')).read_text())['payload']
                self.assertEqual(record['parameters'], checkpoint._stable({'model__offset': 0., 'model__random_state': seed}))
                self.assertEqual(result.seed_results_['receipt_parameters'][0][si][fi], record['parameters'])
                self.assertEqual(result.seed_results_['diagnostics'][0][si][fi]['n_iter_'], seed + 1)
                self.assertEqual(record['fold'], fi)

    def test_ties_keep_first_candidate_and_seed_is_not_a_candidate_label(self):
        with self.session() as store:
            result = store.search({'model__label': ['first', 'second']})
        self.assertEqual(result.best_index_, 0)
        self.assertEqual(result.best_params_, {'estimator__model__label': 'first'})
        np.testing.assert_array_equal(result.cv_results_['rank_test_score'], [1, 1])
        self.assertEqual(result.cv_results_['param_estimator__model__label'].tolist(), ['first', 'second'])

    def test_ineligible_seed_invalidates_candidate_without_nanmean(self):
        with self.session() as store:
            result = store.search({'model__invalid_seed': [4, None]})
        self.assertTrue(np.isnan(result.cv_results_['mean_test_score'][0]))
        self.assertTrue(np.isnan(result.cv_results_['split0_test_score'][0]))
        self.assertTrue(np.isfinite(result.cv_results_['mean_test_score'][1]))
        self.assertTrue(np.isnan(result.seed_results_['scores'][0, 1]).all())
        self.assertTrue(np.isfinite(result.seed_results_['scores'][0, [0, 2]]).all())
        self.assertEqual(result.best_index_, 1)
        self.assertEqual(result.checkpoint_summary_['new_folds'], 12)
        failures = {path.name: path.read_bytes() for path in (self.run / 'failures').glob('*.json')}
        self.assertEqual(len(failures), len(self.folds))
        for content in failures.values():
            record = json.loads(content)
            self.assertEqual(record['category'], 'ineligible_selection')
            self.assertEqual(record['phase'], 'cv_fit')
            self.assertEqual(record['parameters']['model__random_state'], 4)
        SeededClassifier.events = []
        with self.session(resume=True) as store:
            resumed = store.search({'model__invalid_seed': [4, None]})
        self.assertEqual(SeededClassifier.events, [])
        self.assertEqual(resumed.checkpoint_summary_['reused_folds'], 12)
        np.testing.assert_array_equal(resumed.cv_results_['mean_test_score'], result.cv_results_['mean_test_score'])
        self.assertEqual({path.name: path.read_bytes() for path in (self.run / 'failures').glob('*.json')}, failures)

    def test_one_candidate_with_two_causes_across_seeds_counts_once(self):
        grid = [{'model__invalid_seed': [4], 'model__invalid_subset_seed': [8]},
                {'model__offset': [0.]}]
        with self.session() as store:
            result = store.search(grid)
        summary = result.checkpoint_summary_['eligibility']
        self.assertEqual(summary['candidates'], {
            'evaluated': 2, 'fully_eligible': 1, 'excluded': 1,
            'by_cause': {'ineligible_selection': 1, 'ineligible_subset': 1}})
        self.assertEqual(summary['evaluations'], {
            'committed': 12, 'eligible': 8, 'ineligible': 4,
            'by_cause': {'ineligible_selection': 2, 'ineligible_subset': 2}})
        self.assertEqual(result.best_index_, 1)
        with self.session(resume=True) as store:
            replay = store.search(grid)
        self.assertEqual(len(SeededClassifier.events), 12)
        self.assertEqual(replay.checkpoint_summary_['eligibility'], summary)

    def test_seed_or_ancestor_replacement_is_rejected_before_any_fit(self):
        alternatives = [
            {'model__random_state': [1]}, {'model': [SeededClassifier()]},
            {'steps': [[('scale', StandardScaler()), ('model', SeededClassifier())]]},
        ]
        with self.session() as store:
            for grid in alternatives:
                with self.subTest(keys=list(grid)), self.assertRaises(ValueError):
                    store.search(grid)
        self.assertEqual(SeededClassifier.events, [])
        self.assertFalse(list((self.run / 'cv-checkpoints/folds').glob('*.json')))

    def test_nonstandard_setter_cannot_replace_seeded_estimator(self):
        wrapper = ReplacingClassifier(estimator=SeededClassifier())
        with self.session(estimator=wrapper, seed_parameter='estimator__random_state') as store:
            with self.assertRaisesRegex(ValueError, 'sampling-seed path'):
                store.search({'swap': [True]})
        self.assertEqual(SeededClassifier.events, [])

    def test_interrupt_and_resume_only_unfinished_seed_folds(self):
        SeededClassifier.interrupt_at = 4
        with self.assertRaises(KeyboardInterrupt), self.session() as store:
            store.search(self.grid)
        saved = list((self.run / 'cv-checkpoints/folds').glob('*.json'))
        self.assertEqual(len(saved), 3)
        before = {path.name: path.read_bytes() for path in saved}
        SeededClassifier.events = []
        SeededClassifier.interrupt_at = None
        with self.session(resume=True) as store:
            result = store.search(self.grid)
        self.assertEqual(len(SeededClassifier.events), 9)
        self.assertEqual(result.checkpoint_summary_['reused_folds'], 3)
        self.assertEqual(result.checkpoint_summary_['new_folds'], 9)
        self.assertEqual([row['reused_folds'] for row in result.checkpoint_summary_['seed_counts']], [2, 1, 0])
        for path in saved:
            self.assertEqual(path.read_bytes(), before[path.name])
        attempts = [json.loads(path.read_text())['payload']['state']
                    for path in (self.run / 'cv-checkpoints/attempts').glob('*.json')]
        self.assertIn('interrupted', attempts)

    def test_complete_seed_policy_must_match_on_resume(self):
        with self.session():
            pass
        for seeds in ([8, 4, 0], [0, 4], [0, 4, 9], [0]):
            with self.subTest(seeds=seeds), self.assertRaises(checkpoint.CheckpointError):
                with self.session(resume=True, cv_seeds=seeds):
                    pass
        with self.assertRaises(checkpoint.CheckpointError):
            with self.session(resume=True, cv_seeds=None, seed_parameter=None):
                pass

    def test_changed_seed_policy_in_active_context_is_rejected(self):
        with self.session() as store:
            store.cv_seeds = (8, 4, 0)
            with self.assertRaises(checkpoint.CheckpointError):
                store.search(self.grid)
            store.cv_seeds = None
            with self.assertRaises(checkpoint.CheckpointError):
                store.search(self.grid)
            store.cv_seeds = self.seeds
            store.seed_parameter = 'random_state'
            with self.assertRaises(checkpoint.CheckpointError):
                store.search(self.grid)
        self.assertEqual(SeededClassifier.events, [])

    def test_one_explicit_seed_matches_old_path_and_old_results_stay_unextended(self):
        pipeline = clone(self.pipeline).set_params(model__random_state=4)
        with self.session(estimator=pipeline, cv_seeds=None, seed_parameter=None,
                          reuse_equivalent_folds=False) as store:
            original = store.search(self.grid)
            self.assertNotIn('seed_policy', store.identity)
        with self.session(run_dir=self.run.parent / 'explicit', estimator=pipeline, cv_seeds=[4],
                          reuse_equivalent_folds=False) as store:
            explicit = store.search(self.grid)
        for key in ('params', 'mean_test_score', 'std_test_score', 'split0_test_score',
                    'split1_test_score', 'rank_test_score', 'param_estimator__model__offset'):
            np.testing.assert_equal(explicit.cv_results_[key], original.cv_results_[key])
        self.assertEqual(original.best_params_, explicit.best_params_)
        self.assertEqual(original.n_splits_, explicit.n_splits_)
        self.assertFalse(hasattr(original, 'seed_results_'))
        self.assertNotIn('seed_policy', original.checkpoint_summary_)
        self.assertNotIn('executed_folds', original.checkpoint_summary_)


if __name__ == '__main__':
    unittest.main()
