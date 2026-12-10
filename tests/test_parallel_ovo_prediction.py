"""Public OvO prediction-worker behavior and backward compatibility."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import pickle
import sys
import sysconfig
import threading

import numpy as np
from numpy.testing import assert_array_equal
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from dwd import _aligned_prediction, kernel_utils, runtime
from dwd.prediction import single_worker_prediction
from dwd.gen_kern_dwd import KernGDWD
from ensemble_dwd import EnsembleKernelDWD, OvOClassifier
from ensemble_dwd import _pair_prediction, estimator, multiclass
from test_multiclass import RecordingBinary, pair_data


def _kernel_model():
    return KernGDWD(kernel="rbf", kernel_kws={"gamma": 0.5},
                    max_iter=5, stopping="fixed")


@pytest.fixture
def ovo_topology_only(monkeypatch):
    # Isolate nesting, joining and worker capacity from empirical work sizing.
    # Separate work-limit and callback fixtures exercise genuine admission.
    monkeypatch.setattr(_pair_prediction, "_small_pair_work", lambda models, X: False)


@pytest.fixture
def ovo_vote_threads(monkeypatch):
    # Model an eligible two-worker host under pytest's warning recorder, while
    # exercising the real executor, readiness barrier, and pair predictions.
    class Blas:
        user_api = "blas"
        internal_api = "openblas"

        def get_num_threads(self):
            return 1

    class Controller:
        lib_controllers = [Blas()]

    monkeypatch.setattr(_pair_prediction, "ThreadpoolController", Controller)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "available_worker_cpus", lambda: 2)
    calls = []
    group_votes = OvOClassifier._group_votes.__code__

    def observe(frame, event, arg):
        if event == "call" and frame.f_code is group_votes:
            calls.append((frame.f_locals["self"], threading.get_ident()))

    previous, previous_workers = sys.getprofile(), threading.getprofile()
    with threadpool_limits(limits=1):
        threading.setprofile(observe)
        sys.setprofile(observe)
        try:
            yield calls
        finally:
            sys.setprofile(previous)
            threading.setprofile(previous_workers)


def test_ovo_prediction_checks_cpu_affinity(ovo_topology_only, ovo_vote_threads, monkeypatch):
    X, y = pair_data()
    model = OvOClassifier(_kernel_model()).fit(X, y)
    checks = []

    def one_cpu():
        checks.append(None)
        return 1

    monkeypatch.setattr(runtime, "_affinity_cpu_count", one_cpu)
    monkeypatch.setattr(runtime, "_joblib_cpu_count", lambda: pytest.fail("unnecessary joblib query"))
    monkeypatch.setattr(_pair_prediction, "available_worker_cpus", runtime.available_worker_cpus)
    monkeypatch.setattr(_pair_prediction, "ThreadPoolExecutor", lambda **kw: pytest.fail("started a pool"))
    for method in (model.predict, model.vote_counts):
        checks.clear()
        model.set_params(prediction_jobs=1)
        reference = method(X)
        assert not checks
        model.set_params(prediction_jobs=2)
        assert_array_equal(method(X), reference)
        assert checks


@pytest.mark.parametrize('base', [_kernel_model, DecisionTreeClassifier])
def test_vote_worker_admission_leaves_registered_default_factory_idle(base, ovo_vote_threads,
                                                                     ovo_topology_only, monkeypatch):
    import joblib

    X, y = pair_data()
    model = OvOClassifier(base(), prediction_batch_size=8).fit(X, y)
    labels, votes = model.predict(X), model.vote_counts(X)

    def factory(**kwargs):
        pytest.fail('Starting package-managed voting activated a joblib backend')

    monkeypatch.setattr(joblib.parallel, 'BACKENDS', joblib.parallel.BACKENDS.copy())
    monkeypatch.setattr(joblib.parallel, 'DEFAULT_BACKEND', joblib.parallel.DEFAULT_BACKEND)
    joblib.register_parallel_backend('application-backend', factory, make_default=True)
    model.set_params(prediction_jobs=2)
    ovo_vote_threads.clear()
    assert_array_equal(model.predict(X), labels)
    assert_array_equal(model.vote_counts(X), votes)
    assert {worker for _, worker in ovo_vote_threads} == {threading.get_ident()}


@pytest.mark.parametrize("features, limit_rows", [(2, 9216), (64, 768)],
                         ids=["kernel-entries", "feature-coordinates"])
@pytest.mark.parametrize("pairs", ["bare", "mixed", "wrapped"])
def test_small_ovo_dispatch_at_work_limits(ovo_vote_threads, monkeypatch, features, limit_rows, pairs):
    sizes = np.array([3, 3, 3, 3, 4])
    binary = _kernel_model()
    if pairs != "bare":
        # 80% selection from pairs of 8 or 9 rows retains 6 or 7 basis rows.
        sizes += 1
        binary = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=.8, gamma=.5,
                                   max_iter=5, stopping="fixed", random_state=7)
    y = np.repeat(np.arange(5), sizes)
    rng = np.random.default_rng(23)
    model = OvOClassifier(binary, prediction_batch_size=limit_rows // 2 + 1).fit(
        rng.normal(size=(len(y), features)), y)
    finals = [c.final_estimator_ if pairs != "bare" else c for c in model.estimators_]
    assert sorted(c.dual_coef_.shape[1] for c in finals) == [6] * 6 + [7] * 4
    if pairs == "mixed":
        model.estimators_[-1] = finals[-1]
    query = rng.normal(size=(limit_rows + 1, features))
    caller = threading.get_ident()

    for rows in (limit_rows, limit_rows + 1):
        for method in (model.predict, model.vote_counts):
            model.set_params(prediction_jobs=1)
            expected = method(query[:rows])
            model.set_params(prediction_jobs=2)
            ovo_vote_threads.clear()
            with monkeypatch.context() as guard:
                if rows == limit_rows:
                    guard.setattr(_pair_prediction, "_eligible_pairs",
                                  lambda *args: pytest.fail("Qualified small pairs for workers"))
                assert_array_equal(method(query[:rows]), expected)
            threads = {thread for _, thread in ovo_vote_threads}
            if rows == limit_rows:
                assert threads == {caller}
            else:
                assert threads and caller not in threads


def test_small_pair_work_inspects_only_stock_shapes(monkeypatch):
    class ApplicationMeta(type):
        def __eq__(cls, other):
            pytest.fail("Compared an application type")

    class ApplicationPairs(list, metaclass=ApplicationMeta):
        def __iter__(self):
            pytest.fail("Iterated an application container")

    class ApplicationArray(np.ndarray):
        @property
        def shape(self):
            pytest.fail("Read an application array shape")

    def descriptor(self):
        pytest.fail("Invoked a fitted-state descriptor")

    check = _pair_prediction._small_pair_work
    X = np.ones((1, 2))
    child = _kernel_model()
    child.dual_coef_ = np.ones((1, 2))
    wrapper = EnsembleKernelDWD()
    wrapper.final_estimator_ = child
    assert not check(ApplicationPairs([child]), X)
    assert not check([child], X.view(ApplicationArray))
    for coef in (np.ones(2), np.ones((2, 2)), child.dual_coef_.view(ApplicationArray)):
        child.dual_coef_ = coef
        assert not check([wrapper], X)
    monkeypatch.setattr(KernGDWD, "dual_coef_", property(descriptor), raising=False)
    assert not check([child], X)
    monkeypatch.setattr(EnsembleKernelDWD, "final_estimator_", property(descriptor), raising=False)
    assert not check([wrapper], X)


def test_small_work_does_not_invoke_outer_fitted_descriptor(ovo_vote_threads, monkeypatch):
    X, y = pair_data()
    model = OvOClassifier(_kernel_model()).fit(X, y)
    expected = model.predict(X[:1])
    seen = []

    def fitted_pairs(self):
        seen.append(threading.get_ident())
        return vars(self)["estimators_"]

    monkeypatch.setattr(OvOClassifier, "estimators_", property(fitted_pairs), raising=False)
    assert_array_equal(model.predict(X[:1]), expected)
    serial_reads = seen.copy()
    seen.clear()
    model.set_params(prediction_jobs=2)
    assert_array_equal(model.predict(X[:1]), expected)
    assert seen == serial_reads and set(seen) == {threading.get_ident()}


@pytest.mark.usefixtures("ovo_topology_only")
def test_nested_ovo_keeps_votes_on_caller(ovo_vote_threads):
    X, y = pair_data(samples_per_class=24)
    inner = OvOClassifier(_kernel_model()).fit(X, y)

    # Pipeline cloning preserves the closure's reference to the fitted model.
    def features(rows):
        return inner.vote_counts(rows)

    binary = Pipeline([
        ("features", FunctionTransformer(features)),
        ("tree", DecisionTreeClassifier(max_depth=2, random_state=1)),
    ])
    outer = OvOClassifier(binary, prediction_jobs=1).fit(X, y)
    expected = outer.vote_counts(X), outer.predict(X)
    inner.set_params(prediction_jobs=2)
    calls = ovo_vote_threads
    calls.clear()
    assert_array_equal(outer.vote_counts(X), expected[0])
    assert_array_equal(outer.predict(X), expected[1])
    assert {thread for model, thread in calls if model is inner} == {threading.get_ident()}

    calls.clear()
    inner.vote_counts(X)
    assert any(model is inner and thread != threading.get_ident() for model, thread in calls)


@pytest.mark.parametrize("method_name", ["predict", "vote_counts"])
@pytest.mark.usefixtures("ovo_topology_only")
def test_dwd_prediction_scope_caps_ovo(ovo_vote_threads, monkeypatch, method_name):
    X, y = pair_data(samples_per_class=24)
    model = OvOClassifier(_kernel_model()).fit(X, y)
    score = getattr(model, method_name)
    calls = ovo_vote_threads
    with monkeypatch.context() as guard:
        guard.setattr(_pair_prediction, "_small_pair_work",
                      lambda *args: pytest.fail("Inspected pair work in a single-worker call"))
        expected = score(X)
        model.set_params(prediction_jobs=2)
        calls.clear()
        with single_worker_prediction():
            assert_array_equal(score(X), expected)
            assert {thread for _, thread in calls} == {threading.get_ident()}
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert_array_equal(pool.submit(score, X).result(), expected)
    calls.clear()
    assert_array_equal(score(X), expected)
    assert any(thread != threading.get_ident() for _, thread in calls)


@pytest.mark.parametrize("method_name", ["predict", "vote_counts"])
@pytest.mark.usefixtures("ovo_topology_only")
def test_nested_ovo_during_array_conversion(ovo_vote_threads, method_name):
    X, y = pair_data(samples_per_class=24)
    outer = OvOClassifier(_kernel_model(), prediction_jobs=1).fit(X, y)
    inner = OvOClassifier(_kernel_model(), prediction_jobs=2).fit(X, y)
    score = getattr(outer, method_name)
    expected = score(X)

    class LazyFeatures:
        def __array__(self, dtype=None, copy=None):
            inner.vote_counts(X)
            return np.asarray(X, dtype=dtype)

    calls = ovo_vote_threads
    calls.clear()
    assert_array_equal(score(LazyFeatures()), expected)
    assert {thread for model, thread in calls if model is inner} == {threading.get_ident()}
    with pytest.raises(ValueError):
        score(X[:, :0])
    calls.clear()
    inner.vote_counts(X)
    assert any(model is inner and thread != threading.get_ident() for model, thread in calls)


@pytest.mark.usefixtures("ovo_topology_only")
def test_ovo_reentry_during_pool_shutdown_stays_serial(monkeypatch, ovo_vote_threads):
    X, y = pair_data(samples_per_class=24)
    outer = OvOClassifier(_kernel_model()).fit(X, y)
    inner = OvOClassifier(_kernel_model()).fit(X, y)
    expected_outer, expected_inner = outer.predict(X), inner.vote_counts(X)
    outer.set_params(prediction_jobs=2)
    inner.set_params(prediction_jobs=2)
    nested_counts = []

    class ReenterOnExit(ThreadPoolExecutor):
        def __exit__(self, *exc):
            if not nested_counts:
                # Reserve the slot before reentry, including on the broken path.
                nested_counts.append(None)
                nested_counts[0] = inner.vote_counts(X)
            return super().__exit__(*exc)

    monkeypatch.setattr(_pair_prediction, "ThreadPoolExecutor", ReenterOnExit)
    calls = ovo_vote_threads
    calls.clear()
    assert_array_equal(outer.predict(X), expected_outer)
    assert len(nested_counts) == 1
    assert_array_equal(nested_counts[0], expected_inner)
    caller = threading.get_ident()
    assert any(model is outer and thread != caller for model, thread in calls)
    assert {thread for model, thread in calls if model is inner} == {caller}


@pytest.mark.parametrize("jobs", [2, 16])
def test_prediction_budget_preserves_votes_labels_and_batching(jobs):
    labels = np.array([2**63 + 1, 2**63 + 4, 2**63 + 9], dtype=np.uint64)
    X, y = pair_data(labels=labels)
    model = OvOClassifier(_kernel_model(), prediction_batch_size=1366).fit(X, y)
    query = np.tile(X, (513, 1))[:12298][::-1]
    counts, labels = model.vote_counts(query), model.predict(query)
    model.set_params(prediction_jobs=jobs)
    assert model.n_jobs == 1
    assert clone(model).get_params()["prediction_jobs"] == jobs
    actual = model.vote_counts(query)
    predicted = model.predict(query)
    assert actual.dtype == np.int64
    assert predicted.dtype == y.dtype
    assert_array_equal(actual, counts)
    assert_array_equal(actual.sum(axis=1), np.full(len(query), 3))
    assert_array_equal(predicted, labels)
    assert_array_equal(predicted, model.classes_[actual.argmax(axis=1)])

    # Reusing the estimator with a different class set must score the new pairs.
    model.fit(X[8:], y[8:])
    new_reference = OvOClassifier(_kernel_model(), prediction_batch_size=1366).fit(X[8:], y[8:])
    assert len(model.estimators_) == 1
    assert_array_equal(model.vote_counts(query), new_reference.vote_counts(query))
    assert_array_equal(model.predict(query), new_reference.predict(query))


def test_legacy_pickle_defaults_to_one_prediction_worker():
    X, y = pair_data(samples_per_class=24)
    model = OvOClassifier(_kernel_model()).fit(X, y)
    query = np.tile(X, (57, 1))
    expected = model.predict(query)
    del model.prediction_jobs
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params()["prediction_jobs"] == 1
    assert_array_equal(restored.predict(query), expected)
    assert_array_equal(restored.set_params(prediction_jobs=2).predict(query), expected)


@pytest.mark.parametrize("child_type", [KernGDWD, EnsembleKernelDWD])
def test_named_pair_stays_on_caller_with_serial_warnings(child_type, monkeypatch):
    import pandas as pd
    X, y = pair_data(samples_per_class=32)
    binary = (_kernel_model() if child_type is KernGDWD else
              EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., gamma=.5,
                                max_iter=5, stopping="fixed", random_state=7))
    model = OvOClassifier(binary, prediction_batch_size=1036).fit(X, y)
    assert _pair_prediction._eligible_pairs(model.estimators_, stock_ensemble=True)
    rows = model.pair_indices_[0]
    child = model.estimators_[0]
    child.fit(pd.DataFrame(X[rows], columns=["a", "b"]),
              np.where(y[rows] == model.pairs_[0][0], 1, -1))
    assert not _pair_prediction._eligible_pairs(model.estimators_, stock_ensemble=True)
    if child_type is EnsembleKernelDWD:
        assert _pair_prediction.dwd_prediction.supports_threaded_prediction_v1(child.final_estimator_)

    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "available_worker_cpus", lambda: 2)
    monkeypatch.setattr(_pair_prediction, "ThreadpoolController",
                        lambda: pytest.fail("Named pair reached worker preflight"))
    query = np.tile(X[:45], (69, 1))
    assert not _pair_prediction._small_pair_work(model.estimators_, query)
    with pytest.warns(UserWarning, match="does not have valid feature names") as serial:
        expected = model.vote_counts(query)
    with pytest.warns(UserWarning, match="does not have valid feature names") as requested:
        actual = model.set_params(prediction_jobs=2).vote_counts(query)
    assert_array_equal(actual, expected)
    assert [str(w.message) for w in requested] == [str(w.message) for w in serial]

    def invalid_descriptor(instance):
        pytest.fail("Pair admission executed a caller's feature-name property")

    # Check a separate, unnamed child to isolate the class descriptor.
    monkeypatch.setattr(child_type, "feature_names_in_", property(invalid_descriptor), raising=False)
    assert not _pair_prediction._eligible_pairs(model.estimators_[1:], stock_ensemble=True)


@pytest.mark.parametrize("hook", ["__getattr__", "__getattribute__"])
def test_pool_admission_declines_ensemble_dynamic_names_without_lookup(monkeypatch, hook):
    X, y = pair_data(samples_per_class=24)
    base = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., gamma=.5,
                             max_iter=5, stopping="fixed", random_state=7)
    model = OvOClassifier(base, prediction_jobs=2).fit(X, y)
    query = np.tile(X, (57, 1))
    probes, reads = [], []

    class Controller:
        lib_controllers = ()

        def __init__(self):
            probes.append(True)

    def lookup(self, name):
        reads.append(name)
        if name == "feature_names_in_":
            return np.array(["a", "b"])
        return object.__getattribute__(self, name)

    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "available_worker_cpus", lambda: 2)
    monkeypatch.setattr(_pair_prediction, "ThreadpoolController", Controller)
    with _pair_prediction.prediction_batches(model, stock_wrapper=True, X=query):
        assert probes == [True]
    monkeypatch.setattr(EnsembleKernelDWD, hook, lookup, raising=False)
    assert_array_equal(model.estimators_[0].feature_names_in_, ["a", "b"])
    reads.clear()
    probes.clear()
    with _pair_prediction.prediction_batches(model, stock_wrapper=True, X=query) as batch:
        assert batch is None
    assert not reads and not probes


@pytest.fixture
def binary_scoring_threads(monkeypatch):
    # Exercise the scheduling decisions on a compact fitted model.
    monkeypatch.setattr(_pair_prediction, "_MIN_CHILD_ENTRIES", 8192)
    monkeypatch.setattr(_pair_prediction, "_MIN_CHILD_COORDINATES", 2_097_152)
    # Admit the standalone positive control under pytest's warning recorder.
    monkeypatch.setattr(_aligned_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_aligned_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_aligned_prediction, "available_worker_cpus", lambda: 2)
    seen = []
    code = KernGDWD._kernel_decision_product.__code__

    def observe(frame, event, arg):
        if event == "call" and frame.f_code is code:
            seen.append(threading.get_ident())

    previous, previous_workers = sys.getprofile(), threading.getprofile()
    with threadpool_limits(limits=1):
        threading.setprofile(observe)
        sys.setprofile(observe)
        try:
            yield seen
        finally:
            sys.setprofile(previous)
            threading.setprofile(previous_workers)


class InheritedEnsemble(EnsembleKernelDWD):
    pass


class ForwardingEnsemble(EnsembleKernelDWD):
    def predict(self, X):
        return super().predict(X, prediction_jobs=2)


def _one_pair_model(wrapped):
    rng = np.random.default_rng(147)
    X = rng.normal(size=(128, 64))
    labels = np.array([2**63 + 21, 2**63 + 57], dtype=np.uint64)
    y = labels[(X[:, 0] > np.median(X[:, 0])).astype(int)]
    options = dict(max_iter=5, stopping="fixed", prediction_jobs=2,
                   prediction_batch_size=64)
    binary = (EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1.,
                                random_state=9, **options) if wrapped
              else KernGDWD(kernel="rbf", **options))
    model = OvOClassifier(binary, prediction_batch_size=512).fit(X, y)
    return model, rng.normal(size=(512, X.shape[1]))


def test_two_class_delegation_work_boundaries():
    child = KernGDWD(kernel="rbf", prediction_jobs=2, prediction_batch_size=1024)
    child.dual_coef_ = np.empty((1, 512))
    eligible = _pair_prediction.substantial_child_batches
    assert eligible(child, 4096, 64)
    assert not eligible(child, 4095, 128)
    assert not eligible(child, 4096, 63)
    child.dual_coef_ = np.empty((1, 511))
    assert not eligible(child, 4096, 128)
    child.dual_coef_ = np.empty((1, 1024))
    assert not eligible(child, 3072, 128)


@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "wrapped"])
def test_two_class_ovo_delegates_only_with_both_worker_opt_ins(wrapped, binary_scoring_threads):
    model, query = _one_pair_model(wrapped)
    seen = binary_scoring_threads
    caller = threading.get_ident()
    for method in (model.predict, model.vote_counts):
        model.prediction_jobs = 1
        model.estimators_[0].prediction_jobs = 2
        seen.clear()
        expected = method(query)
        assert set(seen) == {caller}
        model.prediction_jobs = 2
        model.estimators_[0].prediction_jobs = 1
        seen.clear()
        assert_array_equal(method(query), expected)
        assert set(seen) == {caller}
        model.estimators_[0].prediction_jobs = 2
        with single_worker_prediction():
            seen.clear()
            assert_array_equal(method(query), expected)
            assert set(seen) == {caller}
        for budget in (2, 16):
            model.prediction_jobs = budget
            seen.clear()
            result = method(query)
            assert result.dtype == expected.dtype
            assert_array_equal(result, expected)
            assert any(worker != caller for worker in seen)


def test_two_class_ovo_reentry_on_same_child_and_storage(monkeypatch, binary_scoring_threads):
    model, query = _one_pair_model(False)
    child, = model.estimators_
    expected = model.predict(query)
    with single_worker_prediction():
        binary = child.predict(query)
    model.prediction_jobs = 2
    caller = threading.get_ident()
    in_callback = False
    nested = []
    pools = []

    class ObservedPool(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            pools.append(in_callback)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(_aligned_prediction, "ThreadPoolExecutor", ObservedPool)
    code = _aligned_prediction.score_batches.__code__
    previous = sys.getprofile()

    def observe(frame, event, value):
        nonlocal in_callback
        if previous is not None:
            previous(frame, event, value)
        if event == "call" and frame.f_code is code and not nested:
            # Enter through the same public child, with the identical buffer,
            # before the outer call admits its workers.
            in_callback = True
            try:
                nested.append(child.predict(frame.f_locals["query"]))
            finally:
                in_callback = False

    sys.setprofile(observe)
    try:
        result = model.predict(query)
    finally:
        sys.setprofile(previous)
    assert_array_equal(result, expected)
    assert len(nested) == 1
    assert_array_equal(nested[0], binary)
    assert pools and not any(pools)
    assert any(tid != caller for tid in binary_scoring_threads)


def test_two_class_ovo_rechecks_child_after_class_selection(monkeypatch, binary_scoring_threads):
    model, query = _one_pair_model(False)
    model.prediction_batch_size = len(query) // 2
    expected = model.predict(query)
    expected[model.prediction_batch_size:] = model.classes_[0]
    model.prediction_jobs = 2
    original = np.argmax
    used = []

    class Replacement:
        def predict(self, X):
            used.append(len(X))
            return np.ones(len(X), dtype=int)

    def select(votes, axis):
        result = original(votes, axis=axis)
        model.estimators_[0] = Replacement()
        return result

    monkeypatch.setattr(np, "argmax", select)
    assert_array_equal(model.predict(query), expected)
    assert used == [model.prediction_batch_size]


@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "wrapped"])
@pytest.mark.parametrize("field", ["dual_coef_", "intercept_", "prediction_precision_",
                                   "affine_computation_"])
def test_two_class_ovo_scores_with_fitted_properties_on_caller(
        wrapped, field, monkeypatch, binary_scoring_threads):
    model, query = _one_pair_model(wrapped)
    expected = model.predict(query)
    model.prediction_jobs = 2
    caller = threading.get_ident()
    reads = []

    def fitted_value(child):
        reads.append(threading.get_ident())
        return vars(child)[field]

    monkeypatch.setattr(KernGDWD, field, property(fitted_value), raising=False)
    binary_scoring_threads.clear()
    assert_array_equal(model.predict(query), expected)
    assert set(reads) == {caller}
    assert set(binary_scoring_threads) == {caller}


def test_two_class_ovo_wrapped_final_estimator_property(monkeypatch, binary_scoring_threads):
    model, query = _one_pair_model(True)
    expected = model.vote_counts(query)
    model.prediction_jobs = 2
    caller = threading.get_ident()
    reads = []

    def select_child(wrapper):
        reads.append(threading.get_ident())
        return vars(wrapper)["final_estimator_"]

    monkeypatch.setattr(EnsembleKernelDWD, "final_estimator_", property(select_child), raising=False)
    binary_scoring_threads.clear()
    assert_array_equal(model.vote_counts(query), expected)
    assert set(reads) == {caller}
    assert set(binary_scoring_threads) == {caller}


@pytest.mark.parametrize("hook", ["_batch_votes", "_group_votes"])
def test_two_class_ovo_honors_dynamic_voting_method(hook, monkeypatch, binary_scoring_threads):
    model, query = _one_pair_model(False)
    seen = []

    def votes(X):
        seen.append(len(X))
        result = np.zeros((len(X), 2), dtype=np.int64)
        result[:, 1] = 1
        return result

    def lookup(instance, name):
        if name == hook:
            return votes if hook == "_batch_votes" else lambda X, group: votes(X)
        return object.__getattribute__(instance, name)

    monkeypatch.setattr(OvOClassifier, "__getattribute__", lookup)
    expected = model.vote_counts(query)
    model.prediction_jobs = 2
    assert_array_equal(model.vote_counts(query), expected)
    assert seen == [len(query), len(query)]


def test_two_class_ovo_honors_voting_lookup_installed_between_batches(monkeypatch, binary_scoring_threads):
    model, query = _one_pair_model(False)
    model.prediction_batch_size = len(query) // 2
    expected = model.predict(query)
    expected[model.prediction_batch_size:] = model.classes_[1]
    model.prediction_jobs = 2
    original = np.argmax
    calls = []

    def votes(X):
        calls.append(len(X))
        result = np.zeros((len(X), 2), dtype=np.int64)
        result[:, 1] = 1
        return result

    def lookup(instance, name):
        return votes if name == "_batch_votes" else object.__getattribute__(instance, name)

    def select(votes, axis):
        result = original(votes, axis=axis)
        monkeypatch.setattr(OvOClassifier, "__getattribute__", lookup)
        return result

    monkeypatch.setattr(np, "argmax", select)
    binary_scoring_threads.clear()
    assert_array_equal(model.predict(query), expected)
    assert calls == [model.prediction_batch_size]
    assert any(thread != threading.get_ident() for thread in binary_scoring_threads)


def test_two_class_ovo_leaves_application_worker_setting_on_caller(binary_scoring_threads):
    class WorkerCount(int):
        def __eq__(self, other):
            if other == 2:
                raise AssertionError("Compared an application integer to two")
            return super().__eq__(other)

    model, query = _one_pair_model(False)
    expected = model.predict(query)
    model.prediction_jobs = WorkerCount(2)
    binary_scoring_threads.clear()
    assert_array_equal(model.predict(query), expected)
    assert set(binary_scoring_threads) == {threading.get_ident()}

    class ObservedCount(int):
        def __eq__(self, other):
            if other == 1:
                raise RuntimeError("checked the caller-only budget")
            return super().__eq__(other)

    model.prediction_jobs = ObservedCount(2)
    with pytest.raises(RuntimeError, match="checked the caller-only budget"):
        model.predict(query)


def test_two_class_ovo_keeps_custom_child_and_pair_error(monkeypatch, binary_scoring_threads):
    model, query = _one_pair_model(False)
    child, = model.estimators_
    expected = model.predict(query)
    model.prediction_jobs = 2

    class CustomChild:
        @property
        def prediction_jobs(self):
            pytest.fail("Prediction scheduling queried a custom child's worker setting")

        def predict(self, X):
            return child.predict(X)

    model.estimators_ = [CustomChild()]
    binary_scoring_threads.clear()
    assert_array_equal(model.predict(query), expected)
    assert set(binary_scoring_threads) == {threading.get_ident()}

    model.estimators_ = [child]
    def fail(*args):
        raise ValueError("child failure")

    with monkeypatch.context() as guard:
        guard.setattr(child, "predict", fail)
        for method in (model.predict, model.vote_counts):
            with pytest.raises(ValueError, match="child failure") as error:
                method(query)
            assert any("While predicting" in note for note in error.value.__notes__)
    binary_scoring_threads.clear()
    assert_array_equal(model.predict(query), expected)
    assert any(tid != threading.get_ident() for tid in binary_scoring_threads)


@pytest.mark.parametrize("child_type", [KernGDWD, EnsembleKernelDWD, InheritedEnsemble,
                                         ForwardingEnsemble, Pipeline])
def test_ovo_budget_applies_to_opted_in_binary_children(child_type, binary_scoring_threads):
    # Each full outer block presents 96 query rows to a 96-row fitted pair.
    X, y = pair_data(samples_per_class=48)
    X = X.astype(np.float64)
    base = _kernel_model().set_params(prediction_batch_size=32, prediction_jobs=2)
    if child_type is Pipeline:
        binary = Pipeline([("dwd", base)])
    elif child_type is KernGDWD:
        binary = base
    else:
        binary = child_type(M=1, theta=1., sv_selection_ratio=1., lambd=.1,
                            gamma=.5, max_iter=3, stopping="fixed", prediction_jobs=2,
                            prediction_batch_size=32)
    model = OvOClassifier(binary, prediction_jobs=1, prediction_batch_size=96).fit(X, y)
    votes = np.zeros((len(X), len(model.classes_)), dtype=np.int64)
    seen = binary_scoring_threads
    seen.clear()
    for child, (first, second) in zip(model.estimators_, model.class_pair_indices_):
        predictions = child.predict(X)
        votes[:, first] += predictions == 1
        votes[:, second] += predictions == -1
    caller = threading.get_ident()
    assert any(thread != caller for thread in seen)
    seen.clear()
    assert_array_equal(model.vote_counts(X), votes)
    assert_array_equal(model.predict(X), model.classes_[votes.argmax(axis=1)])
    assert set(seen) == {caller}


def test_single_worker_override_caps_custom_score_forwarding(binary_scoring_threads):
    class ForwardingScore(EnsembleKernelDWD):
        def decision_function(self, X):
            return super().decision_function(X)

    X, y = pair_data(n_classes=2, samples_per_class=48)
    X = X.astype(np.float64)
    model = ForwardingScore(M=1, theta=1., sv_selection_ratio=1., gamma=.5,
                            max_iter=3, stopping="fixed", prediction_jobs=2,
                            prediction_batch_size=32).fit(X, y)
    seen = binary_scoring_threads
    caller = threading.get_ident()
    seen.clear()
    reference = model.final_estimator_.decision_function(X, prediction_jobs=2)
    labels = model.classes_[(reference > 0).astype(int)]
    assert any(thread != caller for thread in seen)
    seen.clear()
    assert_array_equal(model.predict(X), labels)
    assert set(seen) == {caller}
    seen.clear()
    assert_array_equal(model.predict(X, prediction_jobs=1), labels)
    assert set(seen) == {caller}

    child = model.final_estimator_.set_params(prediction_jobs=2)
    class ForwardingChild:
        def decision_function(self, X, *, prediction_batch_size):
            return child.decision_function(X, prediction_batch_size=prediction_batch_size)

    model.final_estimator_ = ForwardingChild()
    seen.clear()
    assert_array_equal(model.predict(X), labels)
    assert set(seen) == {caller}


@pytest.mark.parametrize("bad", [True, np.bool_(False), 0, -1, 1.5, None, "2"])
def test_invalid_prediction_budget_is_rejected_at_fit_and_prediction(bad):
    X, y = pair_data()
    model = OvOClassifier(RecordingBinary(), prediction_jobs=bad)
    with pytest.raises(ValueError, match="prediction_jobs"):
        model.fit(X, y)
    model.set_params(prediction_jobs=np.int64(2)).fit(X, y)
    model.set_params(prediction_jobs=bad)
    for method in (model.predict, model.vote_counts):
        with pytest.raises(ValueError, match="prediction_jobs"):
            method(X)


@pytest.mark.parametrize("second_width", [1, 2], ids=["admitted", "mixed-fallback"])
@pytest.mark.parametrize("method_name", ["predict", "vote_counts"])
@pytest.mark.usefixtures("ovo_topology_only")
def test_worker_capacity_controls_where_stock_pairs_score(monkeypatch, second_width, method_name):
    X, y = pair_data(samples_per_class=32)
    model = OvOClassifier(_kernel_model(), prediction_batch_size=19).fit(X, y)
    query = X[:45]
    method = getattr(model, method_name)
    expected = method(query)
    caller = threading.get_ident()
    widths = {}
    lock = threading.Lock()

    class SyntheticBLAS:
        user_api = "blas"
        internal_api = "openblas"

        def get_num_threads(self):
            tid = threading.get_ident()
            if tid == caller:
                return 1
            with lock:
                return widths.setdefault(tid, second_width if widths else 1)

    class Controller:
        lib_controllers = [SyntheticBLAS()]

    submitted = []
    child_code = KernGDWD.predict.__code__
    first_calls = threading.Barrier(2)
    worker_calls = {}

    def observe_child(frame, event, arg):
        if event == "call" and frame.f_code is child_code:
            tid = threading.get_ident()
            with lock:
                calls = worker_calls.setdefault(tid, [])
                calls.append((id(frame.f_locals["self"]), len(frame.f_locals["X"])))
                first_call = len(calls) == 1
            if first_call:
                # Require independent workers at entry to their first stock
                # prediction, even when CI is scheduled on one physical core.
                first_calls.wait(timeout=10)

    class ObservedExecutor(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, initializer=sys.setprofile, initargs=(observe_child,), **kwargs)

        def submit(self, fn, *args, **kwargs):
            submitted.append(fn)
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(_pair_prediction, "ThreadpoolController", Controller)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "ThreadPoolExecutor", ObservedExecutor)
    monkeypatch.setattr(_pair_prediction, "available_worker_cpus", lambda: 2)
    # The synthetic preflight represents an ordinary call outside pytest's
    # own warning recorder, which independently requests serial execution.
    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    model.set_params(prediction_jobs=2)
    assert_array_equal(method(query), expected)
    assert sorted(widths.values()) == [1, second_width]
    if second_width == 1:
        assert set(worker_calls) == set(widths)
        expected_calls = [(id(child), n) for child in model.estimators_ for n in (19, 19, 7)]
        assert sorted(call for calls in worker_calls.values() for call in calls) == sorted(expected_calls)
    else:
        assert submitted == [_pair_prediction._worker_ready] * 2
        assert not worker_calls


@pytest.mark.skipif(sysconfig.get_platform() != "win-amd64", reason="Requires x64 Windows UCRT")
@pytest.mark.parametrize("mode", [0x100, 0x01000000], ids=["round-down", "flush-denormals"])
def test_windows_nondefault_arithmetic_keeps_public_prediction_on_caller(monkeypatch, mode):
    control = ctypes.CDLL("ucrtbase.dll", winmode=0x800)._controlfp_s
    control.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_uint, ctypes.c_uint]
    control.restype = ctypes.c_int

    def word(value=0, mask=0):
        current = ctypes.c_uint()
        assert control(ctypes.byref(current), value, mask) == 0
        return current.value

    X, y = pair_data(samples_per_class=24)
    model = OvOClassifier(_kernel_model(), prediction_batch_size=5).fit(X, y)
    arithmetic_ok = _pair_prediction._arithmetic_ok
    checks = []

    def check_arithmetic():
        accepted = arithmetic_ok()
        checks.append(accepted)
        return accepted

    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", check_arithmetic)
    monkeypatch.setattr(_pair_prediction, "ThreadPoolExecutor",
                        lambda **kw: pytest.fail("Started a pool with nondefault caller arithmetic"))
    mask = 0x03000300  # _MCW_DN | _MCW_RC
    saved = word()
    try:
        assert word(mode, mask) & mask == mode
        for method in (model.predict, model.vote_counts):
            model.set_params(prediction_jobs=1)
            try:
                expected = method(X)
            except FloatingPointError as serial_error:
                # Arithmetic requiring gradual underflow can reject FTZ.
                model.set_params(prediction_jobs=2)
                with pytest.raises(type(serial_error)) as error:
                    method(X)
                assert str(error.value) == str(serial_error)
                assert error.value.__notes__ == serial_error.__notes__
            else:
                model.set_params(prediction_jobs=2)
                assert_array_equal(method(X), expected)
            assert word() & mask == mode
        assert checks == [False, False]
    finally:
        assert word(saved, mask) == saved


def test_custom_children_execute_on_caller_and_preserve_exact_ties(monkeypatch):
    X, y = pair_data(labels=[-91, 3, 187])
    model = OvOClassifier(RecordingBinary(prediction="cycle"), prediction_batch_size=5,
                          prediction_jobs=2).fit(X, y)
    caller = threading.get_ident()
    calls = []
    def work_metadata(self):
        pytest.fail("Inspected an application's dual coefficients")

    monkeypatch.setattr(RecordingBinary, "dual_coef_", property(work_metadata), raising=False)
    for pair, child in enumerate(model.estimators_):
        original = child.predict

        def predict(block, original=original, pair=pair):
            calls.append((threading.get_ident(), pair, len(block)))
            return original(block)

        monkeypatch.setattr(child, "predict", predict)

    query = X[:17]
    assert_array_equal(model.vote_counts(query), np.ones((17, 3), dtype=np.int64))
    assert_array_equal(model.predict(query), np.full(17, -91, dtype=y.dtype))
    assert calls == [(caller, pair, size) for size in [5, 5, 5, 2] * 2 for pair in range(3)]


@pytest.mark.parametrize(("child_type", "module", "name"), [
    (KernGDWD, kernel_utils, "check_array"),
    (KernGDWD, kernel_utils, "check_is_fitted"),
    (EnsembleKernelDWD, kernel_utils, "check_array"),
    (EnsembleKernelDWD, kernel_utils, "check_is_fitted"),
    (EnsembleKernelDWD, estimator, "check_is_fitted"),
    (EnsembleKernelDWD, estimator, "validate_data"),
])
def test_replaced_prediction_validator_runs_on_caller(monkeypatch, child_type, module, name):
    X, y = pair_data(samples_per_class=32)
    binary = (_kernel_model() if child_type is KernGDWD else
              EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., gamma=.5,
                                max_iter=5, stopping="fixed"))
    model = OvOClassifier(binary, prediction_batch_size=1036).fit(X, y)
    query = np.tile(X[:45], (69, 1))
    assert not _pair_prediction._small_pair_work(model.estimators_, query)
    original = getattr(module, name)
    caller = threading.get_ident()
    calls = []

    def caller_only(*args, **kwargs):
        assert threading.get_ident() == caller
        inputs = tuple(arg.tobytes() if isinstance(arg, np.ndarray) else arg for arg in args)
        calls.append((inputs, kwargs))
        return original(*args, **kwargs)

    # Exercise pair eligibility even under pytest's warning capture or a one-CPU runner.
    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "available_worker_cpus", lambda: 2)
    monkeypatch.setattr(_pair_prediction, "ThreadpoolController",
                        lambda: pytest.fail("Reached worker preflight with a replaced validator"))
    monkeypatch.setattr(module, name, caller_only)

    for method in (model.predict, model.vote_counts):
        model.set_params(prediction_jobs=1)
        calls.clear()
        expected = method(query)
        serial_calls = calls.copy()
        assert serial_calls
        model.set_params(prediction_jobs=2)
        calls.clear()
        assert_array_equal(method(query), expected)
        assert calls == serial_calls


def test_reused_child_and_mixed_warning_policy_stay_serial(monkeypatch):
    X, y = pair_data(samples_per_class=24)
    X = X / 4
    model = OvOClassifier(_kernel_model(), prediction_jobs=2).fit(X, y)
    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "available_worker_cpus", lambda: 2)
    monkeypatch.setattr(_pair_prediction, "ThreadpoolController",
                        lambda: pytest.fail("Native preflight reached for a serial-only call"))
    query = np.tile(X, (57, 1))
    with np.errstate(over="raise", under="warn"):
        expected = model.set_params(prediction_jobs=1).vote_counts(query)
        assert_array_equal(model.set_params(prediction_jobs=2).vote_counts(query), expected)
    model.estimators_[1] = model.estimators_[0]
    expected = model.set_params(prediction_jobs=1).predict(query)
    assert_array_equal(model.set_params(prediction_jobs=2).predict(query), expected)


def test_concurrent_callers_keep_numpy_policy_and_first_pair_error():
    X = np.arange(48.0).reshape(-1, 1)
    y = np.tile([1, 3, 5], 16)
    model = OvOClassifier(_kernel_model(), prediction_jobs=2, prediction_batch_size=513)
    model.fit(X, y)
    query = np.full((6161, 1), 10000.0)

    def run(jobs_model, under):
        with np.errstate(under=under):
            if under == "ignore":
                return jobs_model.predict(query)
            with pytest.raises(FloatingPointError) as caught:
                jobs_model.vote_counts(query)
            return str(caught.value), caught.value.__notes__

    serial = clone(model).set_params(prediction_jobs=1).fit(X, y)
    expected_error = run(serial, "raise")
    assert expected_error[1] == ["While predicting OVO pair (1, 3)."]
    expected_labels = run(serial, "ignore")
    with ThreadPoolExecutor(2) as pool:
        labels, error = [pool.submit(run, model, policy) for policy in ("ignore", "raise")]
        assert_array_equal(labels.result(), expected_labels)
        assert error.result() == expected_error


@pytest.fixture
def multiclass_selection(ovo_vote_threads):
    labels = np.array([2**63 + 1, 2**63 + 4, 2**63 + 9], dtype=np.uint64)
    x, y = pair_data(samples_per_class=24, labels=labels)
    query = np.tile(x, (57, 1))[:4098].astype(float)
    model = OvOClassifier(_kernel_model(), prediction_batch_size=1366).fit(x, y)
    expected = model.predict(query)
    model.set_params(prediction_jobs=2)
    ovo_vote_threads.clear()
    # Keep observing real workers while running the ordinary caller path.
    # The profiler-return test installs its caller observer explicitly.
    previous = sys.getprofile()
    sys.setprofile(None)
    try:
        assert_array_equal(model.predict(query), expected)
        assert any(owner != threading.get_ident() for _, owner in ovo_vote_threads)
        yield model, query, expected
    finally:
        sys.setprofile(previous)


def _after_first_selection(monkeypatch, change, *, numpy_helper=False):
    # Restore the selected callable inside its first invocation. The change it
    # makes still applies when the caller releases the next batch.
    owner = threading.get_ident()
    if numpy_helper:
        namespace = np.argmax._implementation.__globals__
        wrap = namespace["_wrapfunc"]

        def wrapped(obj, method, *args, **kwargs):
            result = wrap(obj, method, *args, **kwargs)
            if method == "argmax" and kwargs.get("axis") == 1:
                assert threading.get_ident() == owner
                monkeypatch.setitem(namespace, "_wrapfunc", wrap)
                change()
            return result

        monkeypatch.setitem(namespace, "_wrapfunc", wrapped)
    else:
        argmax = np.argmax

        def select(*args, **kwargs):
            result = argmax(*args, **kwargs)
            assert threading.get_ident() == owner
            monkeypatch.setattr(np, "argmax", argmax)
            change()
            return result

        monkeypatch.setattr(np, "argmax", select)


@pytest.mark.parametrize("change", ["replace", "override_method", "numpy_helper"])
def test_multiclass_selection_can_change_next_pair(multiclass_selection, monkeypatch, change):
    model, query, expected = multiclass_selection
    original = model.estimators_[0].predict
    owner = threading.get_ident()
    calls = []

    class CallerPair:
        def predict(self, rows):
            calls.append((len(rows), threading.get_ident()))
            if calls[-1][1] != owner:
                raise RuntimeError("changed pair requires its caller")
            return original(rows)

    def change_pair():
        if change == "override_method":
            monkeypatch.setattr(model.estimators_[0], "predict", CallerPair().predict)
        else:
            model.estimators_[0] = CallerPair()

    _after_first_selection(monkeypatch, change_pair, numpy_helper=change == "numpy_helper")
    result = model.predict(query)
    assert_array_equal(result, expected, strict=True)
    assert calls == [(1366, owner), (1366, owner)]


def test_multiclass_selection_can_change_voting_lookup(multiclass_selection, monkeypatch):
    model, query, expected = multiclass_selection
    calls = []
    owner = threading.get_ident()

    def tied_votes(rows):
        calls.append((len(rows), threading.get_ident()))
        return np.ones((len(rows), 3), dtype=np.int64)

    def lookup(self, name):
        if name == "_batch_votes":
            return tied_votes
        return object.__getattribute__(self, name)

    _after_first_selection(monkeypatch, lambda: monkeypatch.setattr(
        OvOClassifier, "__getattribute__", lookup))
    expected[1366:] = model.classes_[0]
    assert_array_equal(model.predict(query), expected, strict=True)
    assert calls == [(1366, owner), (1366, owner)]


def test_multiclass_selection_can_change_numpy_errors(multiclass_selection, monkeypatch):
    model, query, _ = multiclass_selection
    query[1366:] = 10000.0
    errors = []
    for jobs in (1, 2):
        model.set_params(prediction_jobs=jobs)
        with np.errstate(under="ignore"), monkeypatch.context() as guard:
            _after_first_selection(guard, lambda: np.seterr(under="raise"))
            with pytest.raises(FloatingPointError) as caught:
                model.predict(query)
            errors.append((str(caught.value), caught.value.__notes__))
    assert errors[0][1] == [f"While predicting OVO pair {tuple(map(int, model.pairs_[0]))!r}."]
    assert errors[1] == errors[0]


def test_multiclass_selection_lookup_can_change_next_pair(multiclass_selection, monkeypatch):
    model, query, expected = multiclass_selection
    select = np.argmax
    previous = np.__getattr__
    original = model.estimators_[0].predict
    caller = threading.get_ident()
    calls = []

    def predict(rows):
        calls.append(threading.get_ident())
        return original(rows)

    def lookup(name):
        if name == "argmax":
            monkeypatch.setattr(model.estimators_[0], "predict", predict)
            # Restore the attribute without invoking this lookup again.
            vars(np)[name] = select
            return select
        return previous(name)

    with monkeypatch.context() as override:
        override.delitem(vars(np), "argmax")
        override.setattr(np, "__getattr__", lookup)
        actual = model.predict(query)
    assert_array_equal(actual, expected, strict=True)
    assert calls == [caller, caller]


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("change", ["observe", "child", "worker_limit", "native_limit"])
def test_multiclass_profiler_return_rechecks_next_batch(
        multiclass_selection, ovo_vote_threads, monkeypatch, change, jobs):
    model, query, expected = multiclass_selection
    model.set_params(prediction_jobs=jobs)
    caller = threading.get_ident()
    child = model.estimators_[0]
    selections, children, batch_owners = [], [], []
    selection_code = np.argmax._implementation.__code__
    previous = sys.getprofile()
    observe_groups = threading.getprofile()
    ovo_vote_threads.clear()

    class CallerPair:
        def predict(self, rows):
            children.append((len(rows), threading.get_ident()))
            if children[-1][1] != caller:
                raise RuntimeError("changed pair requires its caller")
            return child.predict(rows)

    def profile(frame, event, value):
        # Record the same group entries on the caller as on the real workers.
        observe_groups(frame, event, value)
        if event == "return" and frame.f_code is selection_code:
            selections.append(threading.get_ident())
            batch_owners.append([tid for seen, tid in ovo_vote_threads if seen is model])
            ovo_vote_threads.clear()
            if len(selections) == 1:
                if change == "child":
                    model.estimators_[0] = CallerPair()
                elif change == "worker_limit":
                    model.set_params(prediction_jobs=1)
                elif change == "native_limit":
                    lib = _pair_prediction.ThreadpoolController.lib_controllers[0]
                    monkeypatch.setattr(lib, "get_num_threads", lambda: 2)

    sys.setprofile(profile)
    try:
        actual = model.predict(query)
    finally:
        sys.setprofile(previous)

    assert_array_equal(actual, expected, strict=True)
    assert selections == [caller] * 3
    assert children == ([(1366, caller)] * 2 if change == "child" else [])
    for index, owners in enumerate(batch_owners):
        if jobs == 2 and (index == 0 or change == "observe"):
            assert owners and caller not in owners
        else:
            assert owners == [caller]


@pytest.mark.parametrize("mode", ["observe", "raise", "call"])
def test_traced_vote_counts_uses_current_numpy_policy(ovo_vote_threads, mode):
    X, y = pair_data(samples_per_class=24)
    model = OvOClassifier(_kernel_model(), prediction_batch_size=1366).fit(X, y)
    query = np.tile(X, (57, 1))[:4098].astype(float)
    query[1366:] = 10000.0
    owner = threading.get_ident()
    fill_batches = OvOClassifier._fill_predictions.__code__
    previous_trace = sys.gettrace()

    for jobs in (1, 2):
        model.set_params(prediction_jobs=jobs)
        ovo_vote_threads.clear()
        first_batch = []
        callbacks = []

        def report(error, flag):
            callbacks.append((error, flag, threading.get_ident()))

        def trace(frame, event, arg):
            if frame.f_code is not fill_batches:
                return None
            # The first result has already been stored. The caller has yet
            # to request any votes for the second batch.
            if event == "line" and frame.f_locals.get("start") == 1366 and not first_batch:
                first_batch.extend(tid for seen, tid in ovo_vote_threads if seen is model)
                if mode == "call":
                    np.seterrcall(report)
                if mode != "observe":
                    np.seterr(under=mode)
            return trace

        with np.errstate(all="ignore", call=None):
            sys.settrace(trace)
            try:
                if mode == "raise":
                    with pytest.raises(FloatingPointError) as caught:
                        model.vote_counts(query)
                    assert str(caught.value) == "underflow encountered in exp"
                    assert caught.value.__notes__ == ["While predicting OVO pair (0, 1)."]
                else:
                    votes = model.vote_counts(query)
            finally:
                sys.settrace(previous_trace)
        assert first_batch
        owners = [tid for seen, tid in ovo_vote_threads if seen is model]
        if jobs == 1:
            assert set(owners) == {owner}
            if mode != "raise":
                reference = votes
                expected_callbacks = callbacks
        else:
            assert owner not in first_batch
            if mode != "raise":
                assert_array_equal(votes, reference, strict=True)
                assert callbacks == expected_callbacks
            if mode == "observe":
                assert len(owners) == 6 and owner not in owners
        if mode == "call":
            assert callbacks and all(error == "underflow" and tid == owner
                                     for error, _, tid in callbacks)


@pytest.mark.parametrize("method_name", ["predict", "vote_counts"])
def test_idle_numpy_logger_stays_on_caller(ovo_vote_threads, method_name):
    import warnings

    X, y = pair_data(samples_per_class=32)
    model = OvOClassifier(_kernel_model(), prediction_batch_size=3168).fit(X, y)
    query = np.tile(X, (33, 1)).astype(float)
    method = getattr(model, method_name)
    owner = threading.get_ident()
    lookups = []

    class Logger:
        @property
        def write(self):
            lookups.append(threading.get_ident())
            if lookups[-1] != owner:
                raise RuntimeError("Only the caller may access this logger")
            return lambda text: None

    with warnings.catch_warnings(), np.errstate(all="ignore", call=None):
        warnings.resetwarnings()
        reference = method(query)
        model.set_params(prediction_jobs=2)
        ovo_vote_threads.clear()
        assert_array_equal(method(query), reference, strict=True)
        assert ovo_vote_threads and all(tid != owner for _, tid in ovo_vote_threads)

        # NumPy itself validates the logger once at installation. Compare
        # subsequent accesses during each public call against the serial path.
        np.seterrcall(Logger())
        for jobs in (1, 2):
            lookups.clear()
            ovo_vote_threads.clear()
            model.set_params(prediction_jobs=jobs)
            assert_array_equal(method(query), reference, strict=True)
            assert all(tid == owner for tid in lookups)
            assert {tid for _, tid in ovo_vote_threads} == {owner}
            if jobs == 1:
                serial_lookups = list(lookups)
            else:
                assert lookups == serial_lookups


@pytest.mark.parametrize("method_name", ["predict", "vote_counts"])
def test_warning_category_callback_and_error_stay_on_caller(ovo_vote_threads, method_name):
    import warnings

    X, y = pair_data(samples_per_class=32)
    model = OvOClassifier(_kernel_model(), prediction_batch_size=3168).fit(X, y)
    child = model.estimators_[0]
    # The first query equals the first basis row, so adding the two finite
    # terms overflows after an ordinary Gaussian score of exactly one.
    child.affine_computation_ = "standard"
    child.prediction_precision_ = "ordinary"
    child.dual_coef_ = np.zeros_like(child.dual_coef_)
    child.dual_coef_[0, 0] = 1.e308
    child.intercept_ = np.array([1.7e308])
    query = np.repeat(child._Xfit[:1], 3168, axis=0)
    owner = threading.get_ident()
    matches = []

    class Category(type):
        def __subclasscheck__(cls, candidate):
            if candidate is RuntimeWarning:
                matches.append(threading.get_ident())
                if matches[-1] != owner:
                    raise RuntimeError("Only the caller may match this warning")
                return True
            return super().__subclasscheck__(candidate)

    class CallerWarning(Warning, metaclass=Category):
        pass

    with warnings.catch_warnings(), np.errstate(all="ignore", over="warn", call=None):
        warnings.resetwarnings()
        warnings.filterwarnings("ignore", category=CallerWarning)
        for jobs in (1, 2):
            model.set_params(prediction_jobs=jobs)
            matches.clear()
            ovo_vote_threads.clear()
            with pytest.raises(FloatingPointError) as caught:
                getattr(model, method_name)(query)
            assert str(caught.value) == "Nonfinite kernel decision values."
            assert caught.value.__notes__ == ["While predicting OVO pair (0, 1)."]
            assert matches and set(matches) == {owner}
            assert {tid for _, tid in ovo_vote_threads} == {owner}
            if jobs == 1:
                serial_matches = list(matches)
            else:
                assert matches == serial_matches
