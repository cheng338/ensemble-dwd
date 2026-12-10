"""Round-trip fitted ensemble models and their actual worker-returned predictions."""
from copy import deepcopy
from io import BytesIO
import os
import pickle

import joblib
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pytest
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline

from dwd.kern_md import KernMD
from dwd.model_selection import fit_shared_fold_search
from ensemble_dwd import EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier
from ensemble_dwd import IneligibleSelectionError
from ensemble_dwd._failure_context import failure_context


def _fit(family, numeric=False):
    rows = np.tile([-2., 2.], 8)
    labels = rows.astype('int16') if numeric else np.fromiter(
        (np.str_('word' if row < 0 else 'word\0') for row in rows), dtype=object)
    if family == 'ovo':
        model = OvOClassifier(KernMD())
    else:
        estimator = EnsembleKernelSVM if family == 'svm' else EnsembleKernelDWD
        options = {'stopping': 'fixed', 'max_iter': 3} if family == 'dwd' else {}
        model = estimator(M=1, theta=1., sv_selection_ratio=1., kernel='linear', **options)
    return model.fit(rows[:, None], labels)


def _round_trip(value, how):
    if how == 'deepcopy':
        return deepcopy(value)
    if how == 'joblib':
        stream = BytesIO()
        joblib.dump(value, stream)
        stream.seek(0)
        return joblib.load(stream)
    return pickle.loads(pickle.dumps(value, protocol=how))


def _values(array):
    return [(type(v), str.__getitem__(v, slice(None))) for v in array]


@pytest.mark.parametrize('family', ['ovo', 'dwd', 'svm'])
def test_ensemble_learners_keep_numpy_labels_and_predict_after_transport(family):
    X = np.array([[-2.], [2.]])
    expected = [(np.str_, 'word'), (np.str_, 'word\0')]
    model = _fit(family)
    for how in (4, 5, 'joblib', 'deepcopy'):
        restored = _round_trip(model, how)
        assert _values(restored.classes_) == _values(restored.predict(X)) == expected
        assert _values(_round_trip(restored.predict(X), how)) == expected
        if family == 'ovo':
            pair, = restored.pairs_
            assert _values(pair) == _values(_round_trip(pair, how)) == expected
            assert all(a is b for a, b in zip(restored.classes_, pair))
            np.testing.assert_array_equal(restored.vote_counts(X), model.vote_counts(X))
        else:
            for learner in [*restored.estimators_, restored.final_estimator_]:
                assert _values(learner.classes_) == _values(learner.predict(X)) == expected
    numeric = _fit(family, numeric=True)
    assert type(numeric.classes_) is type(numeric.predict(X)) is np.ndarray
    assert numeric.predict(X).dtype == np.int16
    if family == 'ovo':
        assert type(numeric.pairs_) is type(numeric.pairs_[0]) is tuple


def test_ovo_restores_historic_metadata_and_retains_edited_pairs():
    original = _fit('ovo')
    state = original.__getstate__().copy()
    state['classes_'] = np.asarray(state['classes_'])
    state['pairs_'] = tuple(tuple(pair) for pair in original.pairs_)
    legacy = OvOClassifier.__new__(OvOClassifier)
    legacy.__setstate__(state)
    for how in (4, 5, 'joblib', 'deepcopy'):
        restored = _round_trip(legacy, how)
        assert all(a is b for a, b in zip(restored.pairs_[0], restored.classes_))
    legacy.classes_[0] = 'edited'
    assert _values(_round_trip(legacy, 4).pairs_[0]) == _values(original.pairs_[0])


class _CustomConstruction(np.str_):
    def __new__(cls, value):
        return super().__new__(cls, value)


def _three_class_model(third):
    labels = np.fromiter((np.str_('alpha'), np.str_('beta\0'), third) * 4, dtype=object)
    return OvOClassifier(KernMD()).fit(np.tile([-1., 0., 1.], 4).reshape(-1, 1), labels)


@pytest.mark.parametrize('how', [4, 5, 'joblib', 'deepcopy'])
def test_single_pair_serializes_only_its_two_members(how):
    small = _three_class_model(np.str_('third'))
    large = _three_class_model(np.str_('x' * 16384))
    unportable = _three_class_model(_CustomConstruction('third'))
    with pytest.raises(ValueError, match='custom construction'):
        _round_trip(unportable, how)
    for model in (small, large, unportable):
        pair = _round_trip(model.pairs_[0], how)
        assert _values(pair) == [(np.str_, 'alpha'), (np.str_, 'beta\0')]
    if how in (4, 5):
        assert pickle.dumps(small.pairs_[0], how) == pickle.dumps(large.pairs_[0], how)


@pytest.mark.parametrize('how', [4, 5, 'joblib', 'deepcopy'])
def test_whole_model_rebinds_actual_pair_members_after_edits(how):
    model = _three_class_model(np.str_('third\0'))
    # Former representatives appear in multiple pairs, and live class order
    # can differ from the recorded pair order and class_pair_indices_.
    model.classes_[0] = np.str_('renamed\0')
    model.classes_[1:3] = model.classes_[1:3][::-1]
    model.pairs_ = (tuple(model.pairs_[1]), model.pairs_[2], model.pairs_[0])
    expected = [_values(pair) for pair in model.pairs_]
    for _ in range(2):
        model = _round_trip(model, how)
        first, middle, last = model.pairs_
        assert type(first) is tuple
        assert [_values(pair) for pair in model.pairs_] == expected
        assert first[0] is last[0]
        assert first[1] is middle[1] is model.classes_[1]
        assert middle[0] is last[1] is model.classes_[2]


@pytest.mark.parametrize('fit', [GridSearchCV.fit, fit_shared_fold_search])
def test_ovo_frozen_search_and_returned_predictions(fit):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    expected = ['word', 'word\0'] * 8
    model = _fit('ovo')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for jobs in (1, 2):
            search = GridSearchCV(make_pipeline(FrozenEstimator(model)), {}, cv=KFold(2),
                                  n_jobs=jobs, error_score='raise')
            truth = np.array(expected, dtype=object)
            fit(search, X, truth)
            assert search.best_score_ == search.score(X, truth) == 1.
        values, trained = Parallel(n_jobs=2)(
            (delayed(model.predict)(X), delayed(_fit)('ovo')))
    assert _values(values) == [(np.str_, label) for label in expected]
    assert _values(trained.classes_) == _values(model.classes_)
    assert all(a is b for a, b in zip(trained.pairs_[0], trained.classes_))


class _Identifier(np.str_):
    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    __hash__ = object.__hash__


class _Tagged(np.str_):
    __slots__ = ('tag',)


class _PythonIdentifier(str):
    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    __hash__ = object.__hash__


class _UserReducer(_Identifier):
    def __reduce__(self):
        return type(self), (str.__getitem__(self, slice(None)),)

    def __deepcopy__(self, memo):
        return type(self)(str.__getitem__(self, slice(None)))


def _bundle(model, X):
    return os.getpid(), model, model.predict(X), model.classes_[::-1], model.final_estimator_


@pytest.mark.parametrize('family', [EnsembleKernelSVM, EnsembleKernelDWD])
@pytest.mark.parametrize('kind', [_Identifier, _Tagged, _UserReducer, _PythonIdentifier])
def test_ensemble_and_worker_returns_share_class_representatives(family, kind):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    left, right = kind('alpha'), kind('beta\0')
    if kind is _Tagged:
        left.tag, right.tag = 'first', 'second'
    y = np.fromiter((left, right) * 8, dtype=object)
    options = {'stopping': 'fixed', 'max_iter': 3} if family is EnsembleKernelDWD else {}
    model = family(M=1, theta=1., sv_selection_ratio=1., kernel='linear', **options).fit(X, y)
    roots = _bundle(model, X[:2])
    copies = [_round_trip(roots, how) for how in (4, 5, 'deepcopy', 'joblib')]
    try:
        import cloudpickle
    except ModuleNotFoundError:
        from joblib.externals import cloudpickle
    copies.append(pickle.loads(cloudpickle.dumps(roots)))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        child, = Parallel(n_jobs=2)([delayed(_bundle)(model, X[:2])])
    assert child[0] != os.getpid()
    for _, restored, returned, reversed_view, final in [*copies, child]:
        assert final is restored.final_estimator_
        assert [type(v) for v in restored.classes_] == [kind, kind]
        assert _values(returned) == [(kind, 'alpha'), (kind, 'beta\0')]
        for observed in (returned, reversed_view[::-1], restored.predict(X[:2]),
                         final.classes_, final.predict(X[:2]), restored.estimators_[0].classes_):
            assert all(a is b for a, b in zip(observed, restored.classes_, strict=True))
        if kind is _Tagged:
            restored.classes_[1].tag = 'changed'
            assert returned[1].tag == final.classes_[1].tag == 'changed'


@pytest.mark.parametrize('edited', [(), (0,), (2,), (0, 2)])
def test_separately_returned_ovo_pairs_share_model_members(edited):
    labels = np.fromiter(tuple(map(np.str_, ('alpha', 'beta', 'third\0'))) * 4, dtype=object)
    model = OvOClassifier(KernMD()).fit(np.tile([-1., 0., 1.], 4).reshape(-1, 1), labels)
    for i in edited:
        model.classes_[i] = np.str_(f'edited {i}\0')
    for how in (4, 5, 'joblib', 'deepcopy'):
        restored, ordinary, affected = _round_trip((model, model.pairs_[0], model.pairs_[1]), how)
        assert all(a is b for a, b in zip(ordinary, restored.pairs_[0], strict=True))
        assert all(a is b for a, b in zip(affected, restored.pairs_[1], strict=True))


class _BoxedCode:
    def __init__(self, key):
        self.key = key

    def __lt__(self, other):
        return self.key < (other.key if isinstance(other, _BoxedCode) else other)

    def __gt__(self, other):
        return self.key > (other.key if isinstance(other, _BoxedCode) else other)


class _WorkerKernMD(KernMD):
    def fit(self, X, y):
        super().fit(X, y)
        self.fit_pid_ = os.getpid()
        self.pair_signs_ = y.copy()
        return self


class _CallerOnlyLabel(_PythonIdentifier):
    def __reduce__(self):
        raise AssertionError('a fitted pair attempted to transfer the caller label')

    def __repr__(self):
        self.repr_pids.append(os.getpid())
        return str.__repr__(self)


class _FailsOnFit(KernMD):
    def fit(self, X, y):
        raise ValueError('binary fit failed')


@pytest.mark.parametrize('failure', ['ineligible', 'generic'])
def test_caller_only_pair_labels_are_rendered_only_on_actual_failure(failure):
    a, b = _CallerOnlyLabel('a'), _CallerOnlyLabel('b\0')
    a.repr_pids, b.repr_pids = [], []
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((a, b) * 8, dtype=object)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        model = OvOClassifier(_WorkerKernMD(), n_jobs=2).fit(X, y)
        assert model.estimators_[0].fit_pid_ != os.getpid()
        assert model.score(X, y) == 1.
        assert not a.repr_pids and not b.repr_pids
        learner = EnsembleKernelDWD(sv_selection_ratio=.01) if failure == 'ineligible' else _FailsOnFit()
        errors = []
        for jobs in (1, 2):
            with pytest.raises(IneligibleSelectionError if failure == 'ineligible' else ValueError) as caught:
                OvOClassifier(learner, n_jobs=jobs).fit(X, y)
            errors.append(caught.value)
        assert errors[0].args == errors[1].args
        assert getattr(errors[0], '__notes__', ()) == getattr(errors[1], '__notes__', ())
        assert failure_context(errors[0]) == failure_context(errors[1])
        assert a.repr_pids == b.repr_pids == [os.getpid(), os.getpid()]


def test_mapped_caller_only_objects_stay_out_of_process_task(tmp_path, monkeypatch):
    import ensemble_dwd.multiclass as multiclass

    a, b = _CallerOnlyLabel('a'), _CallerOnlyLabel('b\0')
    a.repr_pids, b.repr_pids = [], []
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    labels = np.memmap(tmp_path / 'labels.bin', dtype=object, mode='w+', shape=(len(X),))
    submit = multiclass.Parallel.__call__
    seen = []

    def inspect(parallel, tasks):
        tasks = list(tasks)
        for _, args, kwargs in tasks:
            assert kwargs.get('encoded') and type(args[4]) is int
            assert args[2].dtype.kind == 'i' and args[2].flags.owndata
            seen.append(args[2])
        return submit(parallel, tasks)

    monkeypatch.setattr(multiclass.Parallel, '__call__', inspect)
    try:
        labels[:] = [a, b] * 8
        with parallel_config(backend='loky', inner_max_num_threads=1):
            model = OvOClassifier(_WorkerKernMD(), n_jobs=2).fit(X, np.asarray(labels))
        np.testing.assert_array_equal(seen, [[1, -1] * 8])
        assert model.estimators_[0].fit_pid_ != os.getpid()
        assert model.predict(X)[0] is a and model.predict(X)[1] is b
        assert not a.repr_pids and not b.repr_pids
    finally:
        labels._mmap.close()


@pytest.mark.parametrize('case', ['python-identifier', 'mixed-first-class', 'string', 'int16'])
@pytest.mark.parametrize('backend', ['threading', 'loky'])
def test_parallel_pair_fits_preserve_original_signs_and_worker_dispatch(case, backend, monkeypatch):
    import ensemble_dwd.multiclass as multiclass

    if case == 'python-identifier':
        classes = [_PythonIdentifier('a'), _PythonIdentifier('b')]
    elif case == 'mixed-first-class':
        # sklearn accepts a leading Python string. The separately transported
        # pair's positive representative is the earlier-sorting custom object.
        classes = ['zulu', _BoxedCode('aardvark')]
    elif case == 'string':
        classes = ['a', 'b']
    else:
        classes = [0, 1]
    y = np.array(classes * 8, dtype='int16' if case == 'int16' else object)
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    reference = OvOClassifier(_WorkerKernMD()).fit(X, y)
    submit = multiclass.Parallel.__call__
    encoded = []

    def inspect(parallel, tasks):
        tasks = list(tasks)
        encoded.extend(kwargs.get('encoded', False) for _, _, kwargs in tasks)
        return submit(parallel, tasks)

    monkeypatch.setattr(multiclass.Parallel, '__call__', inspect)
    options = {'inner_max_num_threads': 1} if backend == 'loky' else {}
    with parallel_config(backend=backend, **options):
        result = OvOClassifier(_WorkerKernMD(), n_jobs=2).fit(X, y)
    assert encoded == [backend == 'loky' and case in ('python-identifier', 'mixed-first-class')]
    child, = result.estimators_
    assert (child.fit_pid_ != os.getpid()) == (backend == 'loky')
    np.testing.assert_array_equal(child.pair_signs_, reference.estimators_[0].pair_signs_)
    np.testing.assert_array_equal(child.dual_coef_, reference.estimators_[0].dual_coef_)
    np.testing.assert_array_equal(result.vote_counts(X), reference.vote_counts(X))
    np.testing.assert_array_equal(result.predict(X), y)
    if case != 'mixed-first-class':
        # sklearn's accuracy metric can reject mixed target families even when
        # fitting and prediction accept the observed class representatives.
        assert result.score(X, y) == reference.score(X, y) == 1.


@pytest.mark.parametrize('family', [EnsembleKernelSVM, EnsembleKernelDWD, OvOClassifier])
def test_mixed_custom_class_shares_model_and_prediction_memo(family):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter(('alpha', _BoxedCode('zulu')) * 8, dtype=object)
    if family is OvOClassifier:
        model = family(KernMD())
    else:
        options = {'stopping': 'fixed', 'max_iter': 3} if family is EnsembleKernelDWD else {}
        model = family(M=1, theta=1., sv_selection_ratio=1., kernel='linear', random_state=2, **options)
    model.fit(X, y)
    for how in (4, 5, 'joblib', 'deepcopy'):
        restored, saved = _round_trip((model, model.predict(X[:2])), how)
        assert saved[0] == 'alpha'
        assert restored.predict(X[:2])[1] is saved[1] is restored.classes_[1]
        if family is OvOClassifier:
            assert saved[1] is restored.pairs_[0][1]
        else:
            assert saved[1] is restored.final_estimator_.classes_[1] is restored.estimators_[0].classes_[1]
