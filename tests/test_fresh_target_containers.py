"""Fresh estimators receive the same training targets as ordinary sklearn CV."""
import json
from pathlib import Path
import sys

from joblib import parallel_config
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import coo_matrix, csr_matrix, isspmatrix_csr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)
from adaptive_search import AdaptiveSearchConfig, run_adaptive_search
from fresh_cv import fresh_stage_search
from evaluation_reporting import classification_report
from search_support import new_run_directory
from cv_checkpoint import CheckpointError
from dwd.kern_md import KernMD
from dwd.labels import label_accuracy_score
from ensemble_dwd import EnsembleKernelDWD
from tune_mnist import _legacy_cv_input


class ArrayLabels:
    def __init__(self, values):
        self.values = values

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)


class IndexedLabels(ArrayLabels):
    @property
    def shape(self):
        return self.values.shape

    def __getitem__(self, key):
        return type(self)(self.values[key])


class Calibration(ClassifierMixin, BaseEstimator):
    def __init__(self, head, lambd=2., gamma=2., reverse=False):
        self.head = head
        self.lambd = lambd
        self.gamma = gamma
        self.reverse = reverse

    def fit(self, X, y):
        self.target_ = y
        self.classes_ = np.unique(y)
        self.outcomes_ = self.classes_
        if isinstance(y, pd.Series):
            # Only matching sample IDs identify the calibration records.
            assert y.name == 'response' and y.index.equals(X.index)
            assert y.index.name == 'patient' and y.cat.ordered
            self.outcomes_ = np.asarray(y.cat.categories)
        if self.reverse:
            self.outcomes_ = self.outcomes_[::-1]
        return self

    def predict(self, X):
        cutoff = (self.lambd - 2.) ** 2 + (self.gamma - 2.) ** 2
        return self.outcomes_[(self.head.decision_function(np.asarray(X)) > cutoff).astype(int)]


@pytest.mark.parametrize('jobs', [1, 2])
def test_ordered_series_matches_gridsearch_scores_winner_and_refit(tmp_path, jobs):
    index = pd.Index(500 + np.arange(24) * 7, name='patient')
    X = pd.DataFrame({'margin': np.tile([-.5, -.1, .1, .5], 6)}, index=index)
    labels = np.where(X.margin > 0, 0, 1)
    y = pd.Series(pd.Categorical(labels, categories=[1, 0], ordered=True), index=index, name='response')
    pre = np.array([[-2.], [-1.], [1.], [2.]])
    model = Calibration(FrozenEstimator(LogisticRegression().fit(pre, pre[:, 0] > 0)))
    folds = list(KFold(3, shuffle=True, random_state=43).split(X))
    grid = dict(lambd=[1., 2., 4.], gamma=[1., 2., 4.], reverse=[False, True])
    with parallel_config(backend='loky', inner_max_num_threads=1):
        oracle = GridSearchCV(model, grid, cv=folds, n_jobs=jobs, scoring='accuracy',
                              error_score='raise').fit(X, y)
    result = run_adaptive_search(model, grid, X, y, X.copy(), y.copy(), folds,
                                 new_run_directory(tmp_path / 'run'), jobs=jobs, checkpointing=False,
                                 config=AdaptiveSearchConfig(prefix='', refine=False))
    assert result['selection']['parameters'] == oracle.best_params_ == dict(lambd=2., gamma=2., reverse=False)
    actual = result['cv_results']
    assert len(actual['params']) == len(oracle.cv_results_['params'])
    order = [oracle.cv_results_['params'].index(params) for params in actual['params']]
    for i in range(len(folds)):
        key = f'split{i}_test_score'
        np.testing.assert_array_equal(actual[key], oracle.cv_results_[key][order])
    assert result['model'].target_ is y and oracle.best_estimator_.target_ is y
    np.testing.assert_array_equal(result['model'].predict(X), oracle.predict(X))
    assert result['completed']['held_out_accuracy'] == 1.


class ContainerObserver(ClassifierMixin, BaseEstimator):
    def __init__(self, fold_type, final_type, n_samples, lambd=2., gamma=2.):
        self.fold_type = fold_type
        self.final_type = final_type
        self.n_samples = n_samples
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        expected = self.final_type if len(X) == self.n_samples else self.fold_type
        assert type(y) is expected
        self.target_ = y
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        threshold = (self.lambd - 2.) ** 2 + (self.gamma - 2.) ** 2
        return (X[:, 0] > threshold).astype(int)


@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('carrier,fold_type,final_type', [
    (list, list, list), (tuple, list, tuple), (IndexedLabels, IndexedLabels, IndexedLabels),
    (ArrayLabels, np.ndarray, np.ndarray),
])
def test_fresh_target_uses_sklearn_indexable_and_row_selection(tmp_path, carrier, fold_type, final_type, jobs):
    X = np.tile([[-.5], [.5]], (8, 1))
    truth = (X[:, 0] > 0).astype(int)
    y = carrier(truth)
    model = ContainerObserver(fold_type, final_type, len(X))
    folds = list(KFold(2).split(X))
    grid = dict(lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    result = run_adaptive_search(model, grid, X, y, X, truth, folds, new_run_directory(tmp_path / 'run'),
                                 jobs=jobs, checkpointing=False, config=AdaptiveSearchConfig(prefix='', refine=False))
    assert result['selection']['parameters'] == dict(lambd=2., gamma=2.)
    assert result['completed']['held_out_accuracy'] == 1.
    if carrier is not ArrayLabels:
        assert result['model'].target_ is y


@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('domain', ['sparse-uint64', 'trailing-nul', 'numpy-text'])
def test_fresh_dwd_folds_keep_exact_labels_and_counts(tmp_path, jobs, domain):
    X = np.tile([[-1.], [1.]], (8, 1))
    if domain == 'sparse-uint64':
        labels = np.asarray([2**63, 2**63 + 1] * 8, dtype='uint64')
        y = pd.Series(pd.arrays.SparseArray(labels, fill_value=np.uint64(2**63)))
    elif domain == 'numpy-text':
        y = pd.Series(np.asarray([np.str_('class'), np.str_('class\0')] * 8, dtype=object), dtype=object)
    else:
        y = ['class', 'class\0'] * 8
    folds = list(KFold(2).split(X))
    model = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., random_state=0, obj_tol=1e-2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        stage = fresh_stage_search(model, [{}], X, y, folds, jobs=jobs, error_policy='raise',
                                   failure_dir=tmp_path)
    assert stage.best_score_ == 1.
    assert stage.stage_summary_['accuracy_counts'] == [[{'correct': 8, 'n_validation': 8}] * 2]


def test_worker_preparation_detaches_mapped_series_values_and_index(tmp_path):
    # Existing object maps contain process-local pointers. Verify detachment
    # before dispatch, including an index whose immutable storage pandas shares.
    labels = np.memmap(tmp_path / 'rows', dtype=object, mode='w+', shape=(8,))
    try:
        labels[:] = ['treated', 'control'] * 4
        index = pd.Index(labels[::-1], dtype=object, copy=False, name='patient')
        y = pd.Series(labels, dtype=object, index=index, name='outcome', copy=False)
        assert np.shares_memory(y.to_numpy(), labels) and np.shares_memory(index.to_numpy(), labels)
        worker_y = _legacy_cv_input(y)
        pd.testing.assert_series_equal(worker_y, y)
        assert not np.shares_memory(worker_y.to_numpy(), labels)
        assert not np.shares_memory(worker_y.index.to_numpy(), labels)
        pd.testing.assert_index_equal(_legacy_cv_input(index), index)
        assert not np.shares_memory(_legacy_cv_input(index).to_numpy(), labels)
    finally:
        labels._mmap.close()


def test_fresh_held_out_scoring_uses_an_owned_snapshot(tmp_path, monkeypatch):
    X = np.tile([[-.5], [.5]], (8, 1))
    truth = (X[:, 0] > 0).astype(int)
    held = truth.copy()
    original_fit = ContainerObserver.fit

    def fit(self, X, y):
        held[:] = 0
        return original_fit(self, X, y)

    monkeypatch.setattr(ContainerObserver, 'fit', fit)
    model = ContainerObserver(np.ndarray, np.ndarray, len(X))
    result = run_adaptive_search(model, dict(lambd=[1., 2., 4.], gamma=[1., 2., 4.]), X, truth, X, held,
                                 list(KFold(2).split(X)), new_run_directory(tmp_path / 'run'), checkpointing=False,
                                 config=AdaptiveSearchConfig(prefix='', refine=False))
    assert not np.any(held)
    assert result['completed']['held_out_accuracy'] == 1.


class MultilabelClassifier(ContainerObserver):
    def fit(self, X, y):
        assert isspmatrix_csr(y)
        self.classes_ = np.arange(y.shape[1])
        return self

    def predict(self, X):
        label = super().predict(X)
        return csr_matrix(np.column_stack((label, 1 - label)))


class ShiftedKernMD(ClassifierMixin, BaseEstimator):
    def __init__(self, lambd=2., gamma=2.):
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.model_ = KernMD().fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        shift = (self.lambd - 2.) ** 2 + (self.gamma - 2.) ** 2
        return self.model_.predict(X - shift)


class PythonIntegerID(int):
    """A predictor's class ID distinguishes Python int operands from NumPy integers."""

    __hash__ = int.__hash__
    __array_priority__ = 10000

    def __eq__(self, other):
        return type(other) in (int, PythonIntegerID) and int(self) == int(other)

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if method == '__call__' and ufunc is np.equal:
            return self == next(item for item in args if item is not self)
        return NotImplemented


class BoxedReadout(ShiftedKernMD):
    def predict(self, X):
        prediction = super().predict(X)
        rows = map(PythonIntegerID, prediction) if prediction.dtype.kind in 'iu' else prediction
        return np.fromiter(rows, dtype=object)


class HeldOutIDReadout(ClassifierMixin, BaseEstimator):
    def __init__(self, lambd=2., gamma=2.):
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.predictions_ = 0
        return self

    def predict(self, X):
        self.predictions_ += 1
        threshold = abs(self.lambd - 2.) + abs(self.gamma - 2.)
        ids = (X[:, 0] > threshold).astype(np.int64)
        return np.fromiter(map(PythonIntegerID, ids), dtype=object) if X[0, 1] else ids


@pytest.mark.parametrize('checkpointing', [True, False])
def test_per_class_report_uses_the_held_out_integer_comparisons(tmp_path, checkpointing):
    X = np.tile([[-.5, 0.], [.5, 0.]], (6, 1))
    training = (X[:, 0] > 0).astype(np.int64)
    held = np.array([[-.5, 1.], [.5, 1.]])
    truth = training[:2]
    prediction = HeldOutIDReadout().fit(X, training).predict(held)
    paired = [bool(a == b) for a, b in zip(truth, prediction)]
    reversed_pairs = [bool(b == a) for a, b in zip(truth, prediction)]
    assert label_accuracy_score(truth, prediction) == np.mean(paired)
    assert label_accuracy_score(truth.tolist(), prediction) == 1.
    assert classification_report(truth.tolist(), prediction)['accuracy'] == 1.
    # The two zero-valued observations compare equal to each other, but
    # only one equals the tagged zero. They cannot define disjoint classes.
    with pytest.raises(ValueError, match='disjoint report classes'):
        classification_report([0, np.int64(0)], np.fromiter([PythonIntegerID(0)] * 2, dtype=object))

    directory = new_run_directory(tmp_path / 'run')
    result = run_adaptive_search(HeldOutIDReadout(), dict(lambd=[1., 2., 4.], gamma=[1., 2., 4.]),
                                 X, training, held, truth, list(KFold(3).split(X)), directory,
                                 checkpointing=checkpointing, error_policy='raise',
                                 config=AdaptiveSearchConfig(prefix='', refine=False))
    assert result['selection']['parameters'] == dict(lambd=2., gamma=2.)
    assert result['selection']['mean_cv_accuracy'] == 1.
    assert result['model'].predictions_ == 1
    saved = json.loads((directory / 'completed.json').read_text())
    report = saved['held_out_classification']
    assert saved['held_out_accuracy'] == np.mean(paired)
    if paired != reversed_pairs:
        # NumPy may compare its native integer to the boxed ID differently
        # than the ID compares to that integer. Paired accuracy is defined.
        assert report['coverage'] == 'unavailable'
        assert 'disjoint report classes' in report['reporting_error']
        return
    assert report['accuracy'] == report['balanced_accuracy'] == saved['held_out_accuracy'] == 0.
    rows = report['per_class']
    assert [(r['support'], r['predicted_count'], r['correct']) for r in rows] == [
        (1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 0)]
    assert [r['label']['value'] for r in rows] == [0, 1, 0, 1]
    assert [r['label']['type'] for r in rows] == [
        'numpy.int64', 'numpy.int64', *([__name__ + '.PythonIntegerID'] * 2)]


@pytest.mark.parametrize('domain', ['integer', 'mixed-datetime'])
def test_fresh_held_out_truth_preserves_the_original_score_and_report(tmp_path, monkeypatch, domain):
    X = np.tile([[-.1], [.1]], (6, 1))
    if domain == 'integer':
        training = [0, 1] * 6
        held = [0, 1]
        expected = 1.
    else:
        day = np.datetime64('2500-01-01', 'D')
        training = np.array([day, np.datetime64('2000-01-01', 'D')] * 6)
        held = [day, np.datetime64('2000-01-01T00:00:00.000000001', 'ns')]
        expected = .5
    original = held.copy()
    oracle = BoxedReadout().fit(X, training)
    prediction = oracle.predict(X[:2])
    assert label_accuracy_score(original, prediction) == expected
    report = classification_report(original, prediction)
    original_fit = BoxedReadout.fit

    def fit(self, X, y):
        held[:] = [held[0]] * len(held)
        return original_fit(self, X, y)

    monkeypatch.setattr(BoxedReadout, 'fit', fit)
    directory = new_run_directory(tmp_path / 'fresh')
    folds = list(KFold(3).split(X))
    grid = dict(lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    result = run_adaptive_search(BoxedReadout(), grid, X, training, X[:2], held, folds, directory,
                                 checkpointing=False, error_policy='raise',
                                 config=AdaptiveSearchConfig(prefix='', refine=False))
    assert result['selection']['parameters'] == dict(gamma=2., lambd=2.)
    assert result['selection']['mean_cv_accuracy'] == 1.
    assert held[0] == held[1]
    assert result['completed']['held_out_classification'] == report
    stored = json.loads((directory / 'completed.json').read_text())
    assert stored['held_out_accuracy'] == result['completed']['held_out_accuracy'] == expected


@pytest.mark.parametrize('checkpointing', [True, False])
def test_mixed_sequence_class_ids_reach_cv_refit_and_held_out(tmp_path, checkpointing):
    X = np.tile([[-.1], [.1]], (6, 1))
    rows = [float(2**53), 2**53 + 1] * 6
    truth = np.array([2**53, 2**53 + 1] * 6, dtype=np.uint64)
    folds = list(KFold(3).split(X))
    grid = dict(lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    folder = new_run_directory(tmp_path / 'run')
    options = dict(config=AdaptiveSearchConfig(prefix='', refine=False),
                   error_policy='raise', checkpointing=checkpointing)

    def run(held, **kwargs):
        return run_adaptive_search(ShiftedKernMD(), grid, X, rows, X, held, folds, folder, **options, **kwargs)

    result = run(rows.copy())
    assert result['selection']['parameters'] == dict(lambd=2., gamma=2.)
    assert result['selection']['mean_cv_accuracy'] == 1.
    prediction = result['model'].predict(X)
    assert list(map(int, prediction)) == truth.tolist()
    assert result['completed']['held_out_accuracy'] == label_accuracy_score(rows, prediction) == 1.
    if checkpointing:
        assert run(rows.copy(), resume=True)['completed'] == result['completed']
        changed = rows.copy()
        changed[1] = float(2**53)
        with pytest.raises(CheckpointError, match='identity'):
            run(changed, resume=True)


def test_sparse_multilabel_targets_keep_sklearn_subset_accuracy(tmp_path):
    X = np.tile([[-.5], [.5]], (8, 1))
    truth = (X[:, 0] > 0).astype(int)
    y = coo_matrix(np.column_stack((truth, 1 - truth)))
    model = MultilabelClassifier(csr_matrix, csr_matrix, len(X))
    result = run_adaptive_search(model, dict(lambd=[1., 2., 4.], gamma=[1., 2., 4.]), X, y, X, y.copy(),
                                 list(KFold(2).split(X)), new_run_directory(tmp_path / 'run'), checkpointing=False,
                                 config=AdaptiveSearchConfig(prefix='', refine=False))
    assert result['selection']['parameters'] == dict(lambd=2., gamma=2.)
    assert result['completed']['held_out_accuracy'] == 1.


class MappedMargin(ClassifierMixin, BaseEstimator):
    def __init__(self, head=None, weight=1.):
        self.head, self.weight = head, weight

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        if self.head is not None:
            return self.head.predict(np.asarray(X))
        return (np.asarray(X)[:, 0] * self.weight > 0).astype(int)


@pytest.mark.parametrize('carrier', ['features', 'target', 'frame', 'series', 'parameter', 'frozen'])
def test_private_mapped_calibration_matches_serial_fold_scores(tmp_path, carrier):
    X = np.tile([[-1.], [1.]], (8, 1))
    y = (X[:, 0] > 0).astype(int)
    model, parameters = MappedMargin(), {}
    if carrier in ('features', 'frame'):
        actual = X
    elif carrier in ('target', 'series'):
        actual = y
    else:
        actual = np.ones((1, 1)) if carrier == 'frozen' else np.ones(1)
    backing = -actual if carrier not in ('target', 'series') else 1 - actual
    filename = tmp_path / 'private.npy'
    np.save(filename, backing)
    mapped = np.load(filename, mmap_mode='c')
    view = mapped[::-1]
    view[:] = actual
    if carrier == 'features':
        X = view
    elif carrier == 'frame':
        X = pd.DataFrame(view, columns=['signal'], copy=False)
    elif carrier == 'target':
        y = view
    elif carrier == 'series':
        y = pd.Series(view, name='response', copy=False)
    elif carrier == 'parameter':
        parameters = {'weight': view}
    else:
        head = LogisticRegression(fit_intercept=False).fit(X, y)
        head.coef_ = view
        model = MappedMargin(FrozenEstimator(head))
    folds = list(KFold(2).split(X))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for jobs in (1, 2):
            result = fresh_stage_search(model, [parameters], X, y, folds, jobs=jobs, error_policy='raise',
                                        failure_dir=tmp_path)
            assert [result.cv_results_[f'split{i}_test_score'][0] for i in range(2)] == [1., 1.]
    np.testing.assert_array_equal(np.load(filename), backing)
