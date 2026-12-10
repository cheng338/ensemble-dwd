"""Check parent preparation and actual pair fits for reverse-sliced mappings."""
import os

import numpy as np
import pytest
from joblib import Parallel, cpu_count, parallel_config
from joblib.parallel import LokyBackend, SequentialBackend, ThreadingBackend
from sklearn.base import BaseEstimator, ClassifierMixin

from dwd.kern_md import KernMD
from ensemble_dwd import EnsembleKernelDWD, IneligibleSelectionError, OvOClassifier
from ensemble_dwd._failure_context import failure_context
import ensemble_dwd.multiclass as multiclass


def _check_snapshot(result, original):
    # Fail in the parent if this implementation would dispatch a mapped view.
    assert type(result) is np.ndarray and result.flags.owndata
    np.testing.assert_array_equal(result, original)


def _prepare(X, y, jobs):
    with Parallel(n_jobs=jobs) as parallel:
        return multiclass._pair_worker_inputs(X, y, parallel._backend)


@pytest.mark.parametrize('backend', [SequentialBackend, ThreadingBackend])
def test_shared_backend_keeps_owning_labels_without_scanning(monkeypatch, backend):
    X = np.ones((4, 2))
    labels = np.array(['a', 'b', 'a', 'b'], dtype=object)

    def unexpected_scan(values):
        pytest.fail('shared-memory fitting can use the caller\'s labels directly')

    monkeypatch.setattr(multiclass, '_needs_caller_signs', unexpected_scan)
    worker_X, worker_y, transpose = multiclass._pair_worker_inputs(X, labels, backend())
    assert worker_X is X and worker_y is labels and not transpose


def test_caller_sign_admission_preserves_dynamic_backend_observation_order(monkeypatch):
    events = []

    class ObservedBackend:
        @property
        def supports_sharedmem(self):
            events.append('backend')
            return False

    class Label(str):
        pass

    scan = multiclass._needs_caller_signs

    def observe(y):
        events.append('scan')
        return scan(y)

    monkeypatch.setattr(multiclass, '_needs_caller_signs', observe)
    X = np.ones((4, 2))
    custom = np.fromiter((Label('a'), Label('b')) * 2, dtype=object)
    ordinary = np.array(['a', 'b'] * 2, dtype=object)
    for rows, target, expected in ((X, ordinary, ['scan']), (X, custom, ['scan', 'backend']),
                                   (X[:], custom, ['backend', 'scan'])):
        events.clear()
        _, prepared, _ = multiclass._pair_worker_inputs(rows, target, ObservedBackend())
        assert (prepared is None) == (target is custom)
        assert events == expected


@pytest.mark.parametrize('mode', ['r', 'r+'])
def test_reversed_process_preparation(tmp_path, mode):
    data = np.arange(60.).reshape(12, 5)
    path = tmp_path / 'data.npy'
    np.save(path, data)
    backing = np.load(path, mmap_mode=mode)
    a = np.asarray(backing)
    labels = a[::-1, 0]
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        for view in (backing[::-1], a[:, ::-1], a[::-2, ::-1]):
            X, y, transpose = _prepare(view, labels, None)
            _check_snapshot(X, view)
            _check_snapshot(y, labels)
            assert not transpose
            X, y, transpose = _prepare(view, labels, 1)
            assert X is view and y is labels and not transpose
        ordinary_labels = data[::-1, 0]
        for ordinary in (backing, a[::2], a[::2, :1][:, ::-1], data[::-1]):
            X, y, transpose = _prepare(ordinary, ordinary_labels, None)
            assert X is ordinary and y is ordinary_labels and not transpose
    with parallel_config(backend='threading', n_jobs=2):
        view = a[::-1, ::-1]
        X, y, transpose = _prepare(view, labels, None)
        assert X is view and y is labels and not transpose


class _RecordingBinary(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.pid_ = os.getpid()
        self.X_ = X.copy()
        self.y_ = y.copy()
        self.classes_ = np.unique(y)
        self.centers_ = [X[y == cls, 0].mean() for cls in self.classes_]
        return self

    def predict(self, X):
        return self.classes_[np.abs(X[:, :1] - self.centers_).argmin(axis=1)]


@pytest.mark.parametrize('view', [False, True])
@pytest.mark.parametrize('backend', ['loky', 'threading'])
def test_mapped_string_labels_reach_pair_fits_by_value(tmp_path, monkeypatch, view, backend):
    X = np.arange(36., dtype=float).reshape(18, 2)
    labels = np.repeat(np.array(['first', 'second', 'third'], dtype=object), 6)
    mapped = np.memmap(tmp_path / 'labels.bin', mode='w+', dtype=object, shape=labels.shape)
    mapped[:] = labels
    y = np.asarray(mapped) if view else mapped
    reference = OvOClassifier(_RecordingBinary(), n_jobs=1).fit(X, labels)
    original = multiclass.Parallel.__call__
    submissions = []

    def checked_submit(parallel, tasks):
        tasks = list(tasks)
        assert len(tasks) == len(reference.pairs_)
        targets = [args[2] for _, args, _ in tasks]
        assert all(target is targets[0] for target in targets)
        if backend == 'loky':
            _check_snapshot(targets[0], labels)
        else:
            assert np.shares_memory(targets[0], mapped)
        submissions.append(len(tasks))
        return original(parallel, tasks)

    monkeypatch.setattr(multiclass.Parallel, '__call__', checked_submit)
    with parallel_config(backend=backend, inner_max_num_threads=1 if backend == 'loky' else None):
        model = OvOClassifier(_RecordingBinary(), n_jobs=2).fit(X, y)
    assert submissions == [len(reference.pairs_)]
    for child, expected in zip(model.estimators_, reference.estimators_, strict=True):
        assert (child.pid_ != os.getpid()) == (backend == 'loky')
        np.testing.assert_array_equal(child.y_, expected.y_)
    np.testing.assert_array_equal(model.vote_counts(X), reference.vote_counts(X))
    np.testing.assert_array_equal(model.predict(X), reference.predict(X))


@pytest.mark.parametrize('storage', ['owning', 'mapped'])
@pytest.mark.parametrize('mixed', [False, True], ids=['boxed', 'mixed'])
def test_boxed_process_labels_preserve_pair_signs_and_votes(tmp_path, monkeypatch, storage, mixed):
    names = ['a', 'a\0', 'z'] * 5
    labels = np.fromiter((value if mixed and i % 2 else np.str_(value)
                          for i, value in enumerate(names)), dtype=object)
    X = (np.arange(len(labels)) % 3).astype(float)[:, None]
    y = labels
    if storage == 'mapped':
        mapped = np.memmap(tmp_path / 'boxed.bin', dtype=object, mode='w+', shape=labels.shape)
        mapped[:] = labels
        y = np.asarray(mapped)
    reference = OvOClassifier(KernMD(), n_jobs=1).fit(X, y)
    submit = multiclass.Parallel.__call__
    submitted = []

    def checked_submit(parallel, tasks):
        tasks = list(tasks)
        # Inspect the actual payloads in the parent before allowing transfer.
        for task, child in zip(tasks, reference.estimators_, strict=True):
            _, args, kwargs = task
            assert kwargs['encoded']
            signs = args[2]
            assert not signs.dtype.hasobject
            np.testing.assert_array_equal(signs, np.sign(child.dual_coef_[0]))
        submitted.append(len(tasks))
        return submit(parallel, tasks)

    monkeypatch.setattr(multiclass.Parallel, '__call__', checked_submit)
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        fitted = OvOClassifier(KernMD(), n_jobs=None).fit(X, y)
    assert submitted == [3]
    assert fitted.pairs_ == reference.pairs_
    for rows, expected_rows, child, expected in zip(
            fitted.pair_indices_, reference.pair_indices_, fitted.estimators_, reference.estimators_, strict=True):
        np.testing.assert_array_equal(rows, expected_rows)
        np.testing.assert_array_equal(child._Xfit, expected._Xfit)
        np.testing.assert_array_equal(child.dual_coef_, expected.dual_coef_)
    np.testing.assert_array_equal(fitted.vote_counts(X), reference.vote_counts(X))
    assert fitted.predict(X).tolist() == reference.predict(X).tolist() == names


@pytest.mark.parametrize('scalar, names', [(np.str_, ('a', 'a\0')), (np.bytes_, (b'a', b'a\0'))])
def test_boxed_process_labels_preserve_failure_context(scalar, names):
    y = np.fromiter((scalar(value) for value in names * 3), dtype=object)
    X = (np.arange(len(y)) % 2).astype(float)[:, None]
    estimator = EnsembleKernelDWD(sv_selection_ratio=.1)
    # Some sklearn versions reject byte targets in public fit validation.
    # Exercise the same process dispatcher directly for that label domain.
    def fit(jobs):
        if scalar is np.bytes_:
            pair = (y[0], y[1])
            return multiclass._fit_pairs(estimator, X, y, [np.arange(len(y))], [pair], jobs)
        return OvOClassifier(estimator, n_jobs=jobs).fit(X, y)

    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(IneligibleSelectionError) as reference:
            fit(1)
        with pytest.raises(IneligibleSelectionError) as observed:
            fit(2)
    assert str(observed.value) == str(reference.value)
    assert f'OVO pair {names!r}' in str(observed.value)
    assert failure_context(observed.value) == failure_context(reference.value)


@pytest.mark.parametrize('second_width', [1, 2])
def test_process_backend_owns_width_changes_with_private_mapped_data(tmp_path, second_width):
    from joblib import delayed

    class ChangingBackend(LokyBackend):
        def __init__(self):
            super().__init__()
            self.widths = []

        def effective_n_jobs(self, n_jobs):
            width = second_width if len(self.widths) == 1 else 2
            self.widths.append(width)
            return width

    path = tmp_path / 'features.npy'
    np.save(path, np.arange(16.).reshape(8, 2))
    X = np.load(path, mmap_mode='c')
    X[:, 0] += 100.
    y = np.repeat([0, 1], 4)
    reference_backend = ChangingBackend()
    with parallel_config(backend=reference_backend, inner_max_num_threads=1):
        with Parallel(n_jobs=2, pre_dispatch='n_jobs', batch_size=1) as parallel:
            reference_pid, = parallel([delayed(os.getpid)()])
    backend = ChangingBackend()
    with parallel_config(backend=backend, inner_max_num_threads=1):
        model = OvOClassifier(_RecordingBinary(), n_jobs=2).fit(X, y)
    child, = model.estimators_
    assert backend.widths == reference_backend.widths
    assert (child.pid_ == os.getpid()) == (reference_pid == os.getpid())
    np.testing.assert_array_equal(child.X_, X)
    np.testing.assert_array_equal(model.predict(np.asarray(X)), y)


@pytest.mark.parametrize(
    ('mode', 'backend', 'configured_jobs', 'requested_jobs', 'process_workers'),
    [
        ('r', 'loky', 2, None, True),
        ('r+', 'loky', 2, None, True),
        pytest.param('r', 'loky', 1.9, None, False, id='inherited-fraction-serial'),
        ('r', 'loky', '1', None, False),
        ('r', 'loky', '2', None, True),
        ('r', 'loky', -cpu_count(), None, False),
        ('r', 'loky', '2', 1, False),
        ('r', 'loky', '1', 2, True),
        ('r', 'threading', '2', None, False),
    ],
)
def test_reversed_public_ovo(tmp_path, mode, backend, configured_jobs,
                             requested_jobs, process_workers, monkeypatch):
    rows = np.arange(18)
    labels = rows % 3
    features = np.column_stack([20 * labels + rows, rows, -rows]).astype(float)
    np.save(tmp_path / 'X.npy', features[::-1, ::-1])
    np.save(tmp_path / 'y.npy', labels[::-1])
    X = np.asarray(np.load(tmp_path / 'X.npy', mmap_mode=mode))[::-1, ::-1]
    y = np.load(tmp_path / 'y.npy', mmap_mode=mode)[::-1]
    reference = OvOClassifier(_RecordingBinary(), n_jobs=1).fit(features, labels)
    prepare = multiclass._pair_worker_inputs
    prepared = []
    dispatched = []

    def checked_prepare(X, y, backend):
        worker_X, worker_y, transpose = prepare(X, y, backend)
        if process_workers:
            _check_snapshot(worker_X, X)
            _check_snapshot(worker_y, y)
        else:
            assert worker_X is X and worker_y is y
        assert not transpose
        prepared.append((worker_X, worker_y))
        return worker_X, worker_y, transpose

    dispatch = multiclass.Parallel.__call__

    def checked_dispatch(parallel, tasks):
        # Check every actual task in the parent before joblib starts a worker.
        tasks = list(tasks)
        assert len(prepared) == 1 and len(tasks) == len(reference.pairs_)
        safe_X, safe_y = prepared[0]
        for function, args, _ in tasks:
            assert function is multiclass._fit_pair
            assert args[1] is safe_X and args[2] is safe_y
        dispatched.append(len(tasks))
        return dispatch(parallel, tasks)

    monkeypatch.setattr(multiclass, '_pair_worker_inputs', checked_prepare)
    monkeypatch.setattr(multiclass.Parallel, '__call__', checked_dispatch)
    with parallel_config(backend=backend, n_jobs=configured_jobs,
                         inner_max_num_threads=1 if backend == 'loky' else None):
        # Exercise the same backend selection with the raw mapping views.
        _prepare(X, y, requested_jobs)
        prepared.clear()
        model = OvOClassifier(_RecordingBinary(), n_jobs=requested_jobs).fit(X, y)
    assert dispatched == [len(reference.pairs_)]
    assert model.pairs_ == reference.pairs_
    for child, expected in zip(model.estimators_, reference.estimators_):
        assert (child.pid_ != os.getpid()) == process_workers
        np.testing.assert_array_equal(child.X_, expected.X_)
        np.testing.assert_array_equal(child.y_, expected.y_)
    for actual, expected in zip(model.pair_indices_, reference.pair_indices_):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(model.vote_counts(features), reference.vote_counts(features))
    np.testing.assert_array_equal(model.predict(features), reference.predict(features))
    np.testing.assert_array_equal(X, features)
    np.testing.assert_array_equal(y, labels)
