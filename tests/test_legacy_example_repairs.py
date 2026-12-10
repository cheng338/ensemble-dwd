"""Small response surfaces for legacy selection and archive-validation repairs."""
import contextlib
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import pytest
from joblib._memmapping_reducer import ArrayMemmapForwardReducer, _get_backing_memmap
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ensemble_dwd import IneligibleSelectionError


PATH = Path(__file__).resolve().parents[1] / 'examples' / 'tune_mnist.py'
SPEC = importlib.util.spec_from_file_location('legacy_example_repairs', PATH)
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


class _IdentityClass(str):
    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    def __reduce__(self):
        return type(self), (str(self),)


@pytest.mark.parametrize('relation, first_score, refused', [
    ('shared', 1., True), ('partial', .5, True), ('disjoint', 0., False), ('replaced', 1., False),
    ('ordinary', 1., False), ('replaced-reducer', 1., False), ('active-reducer', 1., True),
    ('forward-scorer', 1., True), ('changed-fit', 0., True), ('changed-clone', 0., True),
    ('changed-predict', 0., True), ('changed-score', 0., True), ('changed-descriptor', 0., True),
])
def test_legacy_cv_scores_the_selected_frozen_delegate(tmp_path, monkeypatch, relation, first_score, refused):
    from dwd.kern_md import KernMD
    from sklearn.model_selection import KFold

    X = np.tile([[-3., 1.], [3., -1.]], (12, 1))
    low, high = (_IdentityClass(s) for s in ('low', 'high')) if relation != 'ordinary' else ('low', 'high')
    y = np.fromiter((low, high) * 12, dtype=object)
    disjoint = relation == 'disjoint' or relation.startswith('changed-')
    first = _IdentityClass('low') if disjoint else low
    second = _IdentityClass('high') if disjoint or relation == 'partial' else high
    fitted_y = np.fromiter((first, second) * 12, dtype=object)
    class ChangedFrozen(FrozenEstimator):
        def __reduce_ex__(self, protocol):
            return KernMD, ()

    if relation == 'forward-scorer':
        scorer = example.eligible_accuracy
        monkeypatch.setattr(example, 'eligible_accuracy', lambda estimator, features, target:
                            scorer(estimator, features, target))
    elif relation == 'changed-descriptor':
        slot = property(lambda obj: obj._selected, lambda obj, value: setattr(obj, '_selected', value))
        monkeypatch.setattr(example.CandidateEvaluator, 'estimator_', slot, raising=False)
    elif relation.startswith('changed-'):
        method = relation.removeprefix('changed-')
        name = '__sklearn_clone__' if method == 'clone' else method
        original = getattr(example.CandidateEvaluator, name)
        monkeypatch.setattr(example.CandidateEvaluator, name, lambda self, *args: original(self, *args))
    wrapper = ChangedFrozen if relation.endswith('-reducer') else FrozenEstimator
    frozen = wrapper(KernMD().fit(X, fitted_y))
    template = Pipeline([('leaf', frozen)])
    grid = {'leaf': [KernMD() if relation.startswith('replaced') else frozen, KernMD()]}
    folds = list(KFold(2).split(X))

    def run(jobs):
        out = example.new_run_directory(tmp_path / str(jobs))
        return example.run_search_workflow(template, grid, X, y, X, y, folds, out, jobs=jobs,
                                           error_policy='raise', verbose=0, selection_review=lambda p: ['CV only'])

    expected = [first_score, 1.]
    serial = run(1)
    for fold in range(2):
        np.testing.assert_array_equal(serial['coarse_search'].cv_results_[f'split{fold}_test_score'], expected)
    assert serial['selection']['candidate_index'] == (expected[0] < 1.)
    if refused:
        with pytest.raises(ValueError, match='class representative.*jobs=1'):
            run(2)
        assert not (tmp_path / '2' / 'coarse-cv.json').exists()
        assert not (tmp_path / '2' / 'selection.json').exists()
    else:
        parallel = run(2)
        for fold in range(2):
            np.testing.assert_array_equal(parallel['coarse_search'].cv_results_[f'split{fold}_test_score'], expected)
        assert parallel['selection']['candidate_index'] == serial['selection']['candidate_index']


def test_checkpoint_adapter_keeps_its_context_and_sklearn_clone():
    from sklearn.base import MetaEstimatorMixin, clone
    from pair_recovery import FoldEvaluator

    adapter = example.CandidateEvaluator(DecisionTreeClassifier())
    checkpoint = FoldEvaluator(adapter.estimator, context=None)
    cloned = clone(checkpoint)
    assert isinstance(cloned, MetaEstimatorMixin) and type(cloned) is FoldEvaluator
    assert type(cloned.estimator) is DecisionTreeClassifier and cloned.estimator is not adapter.estimator
    assert cloned.context is None


def test_legacy_workflow_requires_the_public_dwd_delegate(monkeypatch):
    from dwd import labels

    monkeypatch.delattr(labels, 'single_estimator_fold_delegate')
    spec = importlib.util.spec_from_file_location('provider_check', PATH.with_name('search_support.py'))
    with pytest.raises(ImportError, match='single_estimator_fold_delegate'):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


class ParameterSensitiveClassifier(ClassifierMixin, BaseEstimator):
    """Changing M changes the known score; no numerical solver is involved."""
    fit_sizes = []

    def __init__(self, lambd=1., gamma=1., theta=.1, sv_selection_ratio=.3,
                 M=5, q=1., backend='auto', kernel_kws=None, fail_test=False):
        self.lambd = lambd
        self.gamma = gamma
        self.theta = theta
        self.sv_selection_ratio = sv_selection_ratio
        self.M = M
        self.q = q
        self.backend = backend
        self.kernel_kws = kernel_kws
        self.fail_test = fail_test

    def fit(self, X, y):
        type(self).fit_sizes.append(len(y))
        if self.M == 0:
            raise IneligibleSelectionError('Controlled ineligible local candidate.')
        if self.M == -1:
            raise FloatingPointError('Controlled unexpected numerical failure.')
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        if self.fail_test and len(X) == 4:
            raise FloatingPointError('Controlled held-out prediction failure.')
        labels = (X[:, 0] > 0).astype(int)
        return labels if self.M == 3 else 1 - labels


class LegacyExampleRepairTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run_dir = example.new_run_directory(Path(self.temporary.name) / 'run')
        self.X = np.tile([[-1., 2.], [1., -2.]], (5, 1))
        self.y = np.tile([0, 1], 5)
        self.folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(self.X, self.y))
        self.grid = {'ensemble__lambd': [1.], 'ensemble__gamma': [1.],
                     'ensemble__theta': [.1], 'ensemble__sv_selection_ratio': [.3],
                     'ensemble__M': [3], 'ensemble__q': [2.],
                     'ensemble__backend': ['spectral'],
                     'ensemble__kernel_kws': [{'coef0': 2.}]}
        ParameterSensitiveClassifier.fit_sizes = []

    def read(self, name):
        return json.loads((self.run_dir / (name + '.json')).read_text(encoding='utf-8'))

    def run_workflow(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            return example.run_search_workflow(
                Pipeline([('ensemble', ParameterSensitiveClassifier())]), self.grid,
                self.X, self.y, self.X[:4], self.y[:4], self.folds, self.run_dir,
                jobs=1, verbose=0, **kwargs)

    def test_refinement_retains_full_parent_and_distinguishes_extra_parameters(self):
        first = {name: values[0] for name, values in self.grid.items()}
        second = {**deepcopy(first), 'ensemble__M': 4}
        third = {**deepcopy(first), 'ensemble__kernel_kws': {'coef0': 3.}}
        parents = [first, second, third]
        original = deepcopy(parents)
        means = np.array([.9, .8, .7])
        grid = example.local_refinement_grid({
            'params': parents, 'mean_test_score': means,
            'split0_test_score': means, 'split1_test_score': means})
        self.assertEqual(len(grid), 27)
        self.assertEqual(sum(row['ensemble__M'] == [4] for row in grid), 9)
        self.assertEqual(sum(row['ensemble__kernel_kws'] == [{'coef0': 3.}]
                             for row in grid), 9)
        self.assertTrue(all(row['ensemble__q'] == [2.] and
                            row['ensemble__backend'] == ['spectral'] for row in grid))
        grid[0]['ensemble__kernel_kws'][0]['coef0'] = 100.
        self.assertEqual(parents, original)
        self.assertEqual(grid[1]['ensemble__kernel_kws'], [{'coef0': 2.}])

    def test_real_workflow_preserves_tuned_M_and_other_parent_parameters(self):
        result = self.run_workflow(refine=True)
        model = result['model'].named_steps['ensemble']
        self.assertEqual((model.M, model.q, model.backend, model.kernel_kws),
                         (3, 2., 'spectral', {'coef0': 2.}))
        self.assertEqual(result['completed']['mean_cv_accuracy'], 1.)
        self.assertEqual(result['completed']['held_out_accuracy'], 1.)
        self.assertEqual(result['selection']['source_stage'], 'local')
        self.assertEqual(self.read('local-cv')['cv_results']['mean_test_score'], [1.] * 9)
        self.assertEqual(ParameterSensitiveClassifier.fit_sizes.count(10), 1)

    def test_refinement_does_not_require_pickleable_callable_kernel(self):
        kernel = lambda X, Y: X @ Y.T
        parent = {name: values[0] for name, values in self.grid.items()}
        parent['ensemble__kernel'] = kernel
        means = np.array([1.])
        grid = example.local_refinement_grid({
            'params': [parent], 'mean_test_score': means,
            'split0_test_score': means, 'split1_test_score': means})
        self.assertEqual(len(grid), 9)
        self.assertTrue(all(row['ensemble__kernel'][0] is kernel for row in grid))

    def test_worse_local_result_cannot_discard_coarse_incumbent(self):
        local = {**self.grid, 'ensemble__M': [5]}
        with patch.object(example, 'local_refinement_grid', return_value=[local]):
            result = self.run_workflow(refine=True)
        self.assertEqual(self.read('coarse-cv')['cv_results']['mean_test_score'], [1.])
        self.assertEqual(self.read('local-cv')['cv_results']['mean_test_score'], [0.])
        self.assertEqual(result['selection']['source_stage'], 'coarse')
        self.assertEqual(result['model'].named_steps['ensemble'].M, 3)
        self.assertEqual(result['completed']['held_out_accuracy'], 1.)

    def test_all_ineligible_local_results_preserve_coarse_and_failure_records(self):
        local = {**self.grid, 'ensemble__M': [0]}
        with patch.object(example, 'local_refinement_grid', return_value=[local]):
            result = self.run_workflow(refine=True)
        self.assertEqual(self.read('local-cv')['fully_valid'], [False])
        self.assertEqual(result['selection']['source_stage'], 'coarse')
        self.assertEqual(len(list((self.run_dir / 'failures').glob('failure-*.json'))), 5)
        self.assertEqual(ParameterSensitiveClassifier.fit_sizes.count(10), 1)

    def test_unexpected_local_failure_still_stops_without_refit(self):
        local = {**self.grid, 'ensemble__M': [-1]}
        with patch.object(example, 'local_refinement_grid', return_value=[local]):
            with self.assertRaisesRegex(FloatingPointError, 'unexpected numerical'):
                self.run_workflow(refine=True)
        self.assertEqual(self.read('status')['state'], 'failed')
        self.assertNotIn(10, ParameterSensitiveClassifier.fit_sizes)
        self.assertFalse((self.run_dir / 'completed.json').exists())

    def test_accepted_review_tracks_successful_refit_and_test(self):
        result = self.run_workflow(selection_review=lambda _: [])
        review = self.read('review')
        self.assertTrue(review['final_refit_performed'])
        self.assertTrue(review['held_out_scored'])
        self.assertEqual(review, result['review'])

    def test_review_keeps_refit_success_when_held_out_prediction_fails(self):
        self.grid['ensemble__fail_test'] = [True]
        with self.assertRaisesRegex(FloatingPointError, 'held-out prediction'):
            self.run_workflow(selection_review=lambda _: [])
        review = self.read('review')
        self.assertTrue(review['final_refit_performed'])
        self.assertFalse(review['held_out_scored'])
        self.assertEqual(self.read('status')['state'], 'failed')
        self.assertFalse((self.run_dir / 'completed.json').exists())

    def test_interrupts_preserve_completed_cv_without_ordinary_failure_record(self):
        original_fit = ParameterSensitiveClassifier.fit
        for index, error in enumerate((KeyboardInterrupt(), SystemExit(42))):
            with self.subTest(interruption=type(error).__name__):
                self.run_dir = example.new_run_directory(Path(self.temporary.name) / f'interrupt-{index}')

                def interrupted_fit(estimator, X, y):
                    if len(y) == 10:
                        raise error
                    return original_fit(estimator, X, y)

                with patch.object(ParameterSensitiveClassifier, 'fit', interrupted_fit):
                    with self.assertRaises(type(error)) as caught:
                        self.run_workflow(selection_review=lambda _: [])
                self.assertIs(caught.exception, error)
                self.assertEqual(self.read('status'), {
                    'state': 'interrupted', 'phase': 'final_refit',
                    'exception_type': type(error).__name__, 'resume_supported': False,
                    'final_runtime': {
                        'estimator_workers': 1, 'worker_parameters': {},
                        'requested_native_threads': 1, 'scope_changed': False,
                        'runtime_policy': 'noncheckpoint-native-scope-v1',
                        'source_installation_attestation': False,
                        'observed_final_runtime': None,
                        'observation': 'existing_workflow_scope',
                        'state': 'failed', 'fit_exception': type(error).__name__}})
                self.assertEqual(self.read('coarse-cv')['fully_valid'], [True])
                self.assertEqual(self.read('selection')['mean_cv_accuracy'], 1.)
                self.assertFalse(self.read('review')['final_refit_performed'])
                self.assertEqual(list((self.run_dir / 'failures').glob('failure-*.json')), [])
                self.assertFalse((self.run_dir / 'completed.json').exists())


class _Measurements(pd.DataFrame):
    _metadata = ['units']

    @property
    def _constructor(self):
        return _Measurements


def _fold_frame_metadata(frame):
    if isinstance(frame, pd.DataFrame):
        return {'type': type(frame).__name__, 'index': frame.index.tolist(), 'columns': frame.columns.tolist(),
                'dtypes': [str(dtype) for dtype in frame.dtypes], 'attrs': frame.attrs,
                'units': getattr(frame, 'units', None)}
    return None


class _InputRecordingTree(DecisionTreeClassifier):
    def __init__(self, observations):
        self.observations = observations
        super().__init__(random_state=17)

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            assert X.attrs['experiment'] == 'classification'
            assert (X.iloc[:, 1] == 12.).all()
            if isinstance(X, _Measurements):
                assert X.units == 'pixels'
        self.train_X_, self.train_y_ = X, y
        return super().fit(X, y)

    def predict(self, X):
        record = {'pid': os.getpid(), 'train': np.asarray(self.train_X_).tolist(),
                  'labels': np.asarray(self.train_y_).tolist(), 'validation': np.asarray(X).tolist(),
                  'frames': [_fold_frame_metadata(self.train_X_), _fold_frame_metadata(X)]}
        with tempfile.NamedTemporaryFile(mode='w', dir=self.observations, prefix='rows-',
                                         suffix='.json', delete=False, encoding='utf-8') as stream:
            json.dump(record, stream)
        return super().predict(X)


@pytest.mark.parametrize('carrier', ['transpose', 'reverse', 'named', 'object-feature',
                                     'object-frame', 'subclass', 'object-index', 'numeric-target'])
def test_legacy_process_cv_preserves_mapped_data_and_folds(tmp_path, monkeypatch, carrier):
    import dwd.model_selection as dwd_search

    rows = np.arange(12)
    data = np.column_stack((rows % 2, np.zeros(12), rows))
    labels = np.array(['left', 'right'] * 6, dtype=object)
    if carrier == 'numeric-target':
        labels = rows % 2
        np.save(tmp_path / 'labels.npy', np.zeros_like(labels))
        mapped_y = np.load(tmp_path / 'labels.npy', mmap_mode='c')
    else:
        mapped_y = np.memmap(tmp_path / 'labels', dtype=object, mode='w+', shape=(12,))
    mapped_y[:] = labels[::-1]
    y = np.asarray(mapped_y)[::-1]
    if carrier in ('object-feature', 'object-frame'):
        mapped_X = np.memmap(tmp_path / 'features', dtype=object, mode='w+', shape=data.shape)
        mapped_X[:] = data
        X = np.asarray(mapped_X)
    else:
        stored = data
        if carrier == 'transpose':
            stored = data.T
        if carrier == 'reverse':
            stored = data[::-1]
        np.save(tmp_path / 'features.npy', np.ascontiguousarray(stored))
        mode = 'c' if carrier in ('named', 'subclass', 'object-index') else 'r'
        mapped_X = np.load(tmp_path / 'features.npy', mmap_mode=mode)
        X = mapped_X
        if carrier == 'transpose':
            X = mapped_X.T
        if carrier == 'reverse':
            X = mapped_X[::-1]
    if carrier in ('named', 'object-frame', 'subclass', 'object-index'):
        mapped_X[:, 1] = 12.
        frame_type = _Measurements if carrier == 'subclass' else pd.DataFrame
        index = pd.Index(y, dtype=object, copy=False) if carrier == 'object-index' else None
        X = frame_type(mapped_X, columns=['signal', 'constant', 'row'], index=index, copy=False)
        assert _get_backing_memmap(X.to_numpy(copy=False)) is not None
        if index is not None:
            assert _get_backing_memmap(index.to_numpy(copy=False)) is not None
        X.attrs['experiment'] = 'classification'
        if isinstance(X, _Measurements):
            X.units = 'pixels'
    np.save(tmp_path / 'folds.npy', np.zeros((2, 6), dtype=np.int64))
    mapped_folds = np.load(tmp_path / 'folds.npy', mmap_mode='c')
    mapped_folds[:] = rows.reshape(2, 6)
    folds = [(mapped_folds[0, ::-1], mapped_folds[1]), (mapped_folds[1], mapped_folds[0, ::-1])]
    expected_folds = [(np.asarray(X)[tr].tolist(), labels[tr].tolist(), np.asarray(X)[va].tolist(),
                       [_fold_frame_metadata(X.iloc[idx]) if isinstance(X, pd.DataFrame) else None for idx in (tr, va)])
                      for tr, va in folds]
    submit = dwd_search.fit_shared_fold_search

    def checked_search(search, cv_X, cv_y):
        np.testing.assert_array_equal(cv_X, X)
        np.testing.assert_array_equal(cv_y, labels)
        for arg in (cv_X, cv_y):
            if isinstance(arg, np.ndarray) and arg.dtype.hasobject:
                assert arg.flags.owndata and _get_backing_memmap(arg) is None
        if isinstance(cv_X, pd.DataFrame):
            for buffer in (cv_X.to_numpy(copy=False), cv_X.index.to_numpy(copy=False)):
                if buffer.dtype.hasobject:
                    assert _get_backing_memmap(buffer) is None
        return submit(search, cv_X, cv_y)

    reduce_array = ArrayMemmapForwardReducer.__call__

    def checked_reduction(reducer, array):
        # If joblib handles the array, prevent reopening parent pointers in a child.
        if array.dtype.hasobject:
            assert _get_backing_memmap(array) is None
        return reduce_array(reducer, array)

    monkeypatch.setattr(ArrayMemmapForwardReducer, '__call__', checked_reduction)
    try:
        directory = example.new_run_directory(tmp_path / 'run')
        with patch.object(dwd_search, 'fit_shared_fold_search', side_effect=checked_search) as boundary:
            result = example.run_search_workflow(_InputRecordingTree(str(tmp_path)), {}, X, y,
                                                 X, y, folds, directory, jobs=2, verbose=0)
        boundary.assert_called_once()
        records = [json.loads(path.read_text(encoding='utf-8')) for path in tmp_path.glob('rows-*.json')]
        observed = [(r['train'], r['labels'], r['validation'], r['frames']) for r in records if r['pid'] != os.getpid()]
        assert sorted(observed) == sorted(expected_folds)
        assert result['selection']['mean_cv_accuracy'] == result['completed']['held_out_accuracy'] == 1.
        np.testing.assert_array_equal(result['model'].classes_, np.unique(labels))
        assert result['model'].train_X_ is X and result['model'].train_y_ is y
        if isinstance(X, pd.DataFrame):
            assert result['model'].feature_names_in_.tolist() == ['signal', 'constant', 'row']
        receipt = json.loads((directory / 'run.json').read_text(encoding='utf-8'))
        assert receipt['folds'] == [{'train': tr.tolist(), 'validation': va.tolist()} for tr, va in folds]
    finally:
        mapped_X._mmap.close()
        mapped_y._mmap.close()
        mapped_folds._mmap.close()


@pytest.mark.parametrize('jobs', [1, 2])
def test_legacy_cv_preserves_column_axis_name_for_feature_selection(tmp_path, jobs):
    def select_column(frame):
        return [1 if str.__str__(frame.columns.name) == 'features\0' else 0]

    labels = np.arange(12) % 2
    columns = pd.Index(['noise', 'signal'], dtype=object, name=np.str_('features\0'))
    X = pd.DataFrame({'noise': np.zeros(12), 'signal': labels}, columns=columns)
    selector = ColumnTransformer([('selected', 'passthrough', select_column)])
    model = Pipeline([('select', selector), ('classify', DecisionTreeClassifier(random_state=17))])
    halves = np.arange(12).reshape(2, 6)
    directory = example.new_run_directory(tmp_path / 'run')
    result = example.run_search_workflow(model, {}, X, labels, X, labels, [halves, halves[::-1]],
                                         directory, jobs=jobs, verbose=0, error_policy='raise')
    assert result['completed']['held_out_accuracy'] == result['selection']['mean_cv_accuracy'] == 1.


def test_legacy_process_cv_preserves_boxed_numpy_text(tmp_path):
    class ExactTextClassifier(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            assert all(type(label) is np.str_ for label in y)
            assert {str.__str__(label) for label in y} == {'a', 'a\0'}
            self.classes_ = np.array([np.str_('a'), np.str_('a\0')], dtype=object)
            return self

        def predict(self, X):
            return self.classes_[X[:, 0]]

    X = (np.arange(8) % 2)[:, None]
    y = np.array([np.str_('a'), np.str_('a\0')] * 4, dtype=object)
    halves = np.arange(8).reshape(2, 4)
    for jobs in (1, 2):
        directory = example.new_run_directory(tmp_path / f'jobs-{jobs}')
        result = example.run_search_workflow(ExactTextClassifier(), {}, X, y, X, y,
                                             [halves, halves[::-1]], directory, jobs=jobs, verbose=0)
        assert result['selection']['mean_cv_accuracy'] == result['completed']['held_out_accuracy'] == 1.


class BinaryComplexInputTests(unittest.TestCase):
    def test_complex_features_are_rejected_before_lossy_conversion(self):
        for imaginary in (0., 1.):
            with self.subTest(imaginary=imaginary), warnings.catch_warnings():
                warnings.simplefilter('error')
                with self.assertRaisesRegex(ValueError, 'features must be real'):
                    example.select_pair(np.ones((4, 2), dtype=complex) + imaginary * 1j,
                                        np.array([2, 3, 2, 3]), 2, 3)

    def test_complex_labels_are_rejected_before_lossy_conversion(self):
        for imaginary in (0., 1.):
            with self.subTest(imaginary=imaginary), warnings.catch_warnings():
                warnings.simplefilter('error')
                with self.assertRaisesRegex(ValueError, 'labels must be real'):
                    example.select_pair(np.ones((4, 2)),
                                        np.array([2, 3, 2, 3], dtype=complex) + imaginary * 1j, 2, 3)

    def test_binary_archive_loader_rejects_complex_supplied_test_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'complex-test.npz'
            np.savez(path, x_train=np.ones((4, 2)), y_train=[2, 3, 2, 3],
                     x_test=np.ones((4, 2), dtype=complex), y_test=[2, 3, 2, 3])
            with self.assertRaisesRegex(ValueError, 'features must be real'):
                example.load_local_data(path, 2, 3)


class BinaryFeaturePreflightTests(unittest.TestCase):
    def test_nonfinite_and_empty_features_are_rejected_in_supplied_arrays(self):
        labels = np.array([2, 3, 2, 3])
        invalid = [np.full((4, 2), value) for value in (np.nan, np.inf, -np.inf)]
        invalid += [np.empty((4, 0)), np.empty((4, 2, 0))]
        for features in invalid:
            with self.subTest(shape=features.shape), self.assertRaisesRegex(ValueError, 'nonempty and finite'):
                example.select_pair(features, labels, 2, 3)

    def test_binary_and_multiclass_feature_validation_agree(self):
        import tune_mnist_multiclass as multiclass
        labels = np.arange(10)
        valid = np.arange(40, dtype=np.uint16).reshape(10, 2, 2)
        binary_X, binary_y = example.select_pair(valid, labels, 2, 3)
        full_X, full_y = multiclass.validate_split(valid, labels, 'Validation')
        keep = np.isin(full_y, [2, 3])
        np.testing.assert_array_equal(binary_X, full_X[keep])
        np.testing.assert_array_equal(binary_y, full_y[keep])
        self.assertEqual(binary_X.dtype, np.float64)
        invalid = [np.full((10, 2), value) for value in (np.nan, np.inf, -np.inf)]
        invalid += [np.empty((10, 0)), np.empty((10, 2, 0)),
                    np.ones((10, 2), dtype=bool), np.full((10, 2), '1')]
        for features in invalid:
            with self.subTest(dtype=features.dtype, shape=features.shape):
                with self.assertRaises(ValueError):
                    example.select_pair(features, labels, 2, 3)
                with self.assertRaises(ValueError):
                    multiclass.validate_split(features, labels, 'Validation')

    def test_invalid_held_out_features_stop_both_binary_clis_before_run_or_cv(self):
        import adaptive_search
        import tune_mnist_svm as svm
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            archive = folder / 'invalid-test.npz'
            invalid = [np.full((4, 2), value) for value in (np.nan, np.inf, -np.inf)]
            invalid += [np.empty((4, 0)), np.empty((4, 2, 0))]
            for features in invalid:
                np.savez(archive, x_train=np.ones((20, 2)), y_train=np.tile([2, 3], 10),
                         x_test=features, y_test=[2, 3, 2, 3])
                for cli in (example, svm):
                    with self.subTest(cli=cli.__name__, shape=features.shape):
                        with (patch.object(cli, 'new_run_directory') as directory,
                              patch.object(adaptive_search, 'run_adaptive_search') as search,
                              contextlib.redirect_stdout(io.StringIO())):
                            with self.assertRaisesRegex(ValueError, 'nonempty and finite'):
                                cli.main(['--data', str(archive), '--digits', '2', '3', '--run',
                                          '--output-dir', str(folder / 'must-not-exist')])
                        directory.assert_not_called()
                        search.assert_not_called()
            self.assertFalse((folder / 'must-not-exist').exists())


if __name__ == '__main__':
    unittest.main()
