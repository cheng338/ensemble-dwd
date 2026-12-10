"""Public pair fits preserve execution and error policies."""
from os import getenv, getpid
from threading import get_ident
import warnings

import numpy as np
import pytest
from joblib import Parallel, _parallel_backends, delayed, effective_n_jobs, parallel_config
from joblib.parallel import LokyBackend, SequentialBackend, ThreadingBackend, get_active_backend
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dwd import runtime
from dwd.gen_kern_dwd import KernGDWD
from ensemble_dwd import EnsembleKernelDWD, OvOClassifier


X = np.arange(12.)[:, None] * 40.
Y = np.tile([0, 1, 2], 4)


@pytest.mark.parametrize('backend,jobs,nested', [
    ('threading', 1, False), ('threading', 2, False), ('loky', 2, False),
    ('threading', 2, True), ('loky', 2, True),
])
def test_iteration_cap_emits_one_warning_for_all_pairs(backend, jobs, nested):
    child = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1.,
                              max_iter=1, tol=1e-12, stopping='optimality')
    if nested:
        child = Pipeline([('scale', StandardScaler()), ('inner', Pipeline([('dwd', child)]))])
    model = OvOClassifier(child, n_jobs=jobs)
    options = {'inner_max_num_threads': 1} if backend == 'loky' else {}
    with (threadpool_limits(1), parallel_config(backend=backend, **options),
          warnings.catch_warnings(record=True) as seen):
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(X, Y)
        summaries = [item for item in seen if issubclass(item.category, ConvergenceWarning)]
        assert len(summaries) == 1
        assert 'estimators_' in str(summaries[0].message)
        for pair in model.estimators_:
            fitted = pair.named_steps['inner'].named_steps['dwd'] if nested else pair
            assert not fitted.final_estimator_.optimality_met_

        warnings.simplefilter('error', ConvergenceWarning)
        with pytest.raises(ConvergenceWarning, match='estimators_'):
            model.fit(X, Y)
        assert not hasattr(model, 'estimators_')


class _FitEnsembleThenScale(StandardScaler):
    def fit(self, X, y=None, sample_weight=None):
        EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., max_iter=1,
                          stopping='objective', obj_tol=0.).fit(X, y)
        return super().fit(X, y, sample_weight=sample_weight)


def test_preprocessing_ensemble_warning_remains_visible_inside_pair_pipeline():
    final = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., max_iter=1, stopping='fixed')
    model = OvOClassifier(Pipeline([('scale', _FitEnsembleThenScale()), ('dwd', final)]))
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        with pytest.raises(ConvergenceWarning, match='EnsembleKernelDWD'):
            model.fit(X, Y)
    assert not hasattr(model, 'estimators_')


class _FixedProcesses(LokyBackend):
    def effective_n_jobs(self, n_jobs):
        return 2


class _FixedThreads(ThreadingBackend):
    def effective_n_jobs(self, n_jobs):
        return 2


class _PolicyRecorder(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.owner_ = getpid(), get_ident()
        self.policy_ = np.geterr()
        self.has_handler_ = np.geterrcall() is not None
        backend, _ = get_active_backend()
        self.joblib_ = type(backend), backend.nesting_level, effective_n_jobs(None)
        self.omp_threads_ = getenv("OMP_NUM_THREADS")
        np.exp(-1000.)
        np.seterr(divide="ignore")
        return self

    def predict(self, X):
        return np.ones(len(X))


class _CallerSink:
    def __init__(self):
        self.events = []

    def __call__(self, message, status):
        self.events.append((getpid(), get_ident()))

    def write(self, message):
        self.events.append((getpid(), get_ident()))

    def __reduce__(self):
        raise AssertionError("NumPy handlers must stay with the caller")


@pytest.mark.parametrize("backend", ["threading", "loky"])
@pytest.mark.parametrize("ensemble", [False, True])
def test_real_rbf_fit_raises_under_the_same_serial_and_worker_policy(backend, ensemble):
    if ensemble:
        child = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1.,
                                  gamma=1., stopping="fixed", max_iter=2)
    else:
        child = KernGDWD(kernel="rbf", kernel_kws={"gamma": 1.}, stopping="fixed", max_iter=2)
    options = {"inner_max_num_threads": 1} if backend == "loky" else {}
    with threadpool_limits(1), parallel_config(backend=backend, **options):
        for jobs in (1, 2):
            wrapper = OvOClassifier(child, n_jobs=jobs)
            with np.errstate(under="ignore"):
                wrapper.fit(X, Y)
            with np.errstate(under="raise"), pytest.raises(FloatingPointError, match="underflow") as error:
                wrapper.fit(X, Y)
            assert any("While fitting OVO pair" in note for note in error.value.__notes__)
            assert not hasattr(wrapper, "estimators_")


@pytest.mark.parametrize("backend,actual_caller", [
    ("threading", True), (_FixedThreads(), False), (_FixedProcesses(), False),
])
def test_actual_dispatch_controls_scope_and_serial_mutations(backend, actual_caller):
    options = {"inner_max_num_threads": 1} if isinstance(backend, LokyBackend) else {}
    caller = getpid(), get_ident()
    with (parallel_config(backend=backend, **options),
          np.errstate(under="ignore", divide="raise", call=None)):
        fitted = OvOClassifier(_PolicyRecorder(), n_jobs=1).fit(X, Y)
        seen = [(child.policy_["divide"], child.has_handler_) for child in fitted.estimators_]
        expected = ["raise", "ignore", "ignore"] if actual_caller else ["raise"] * 3
        assert seen == [(mode, False) for mode in expected]
        assert all((child.owner_ == caller) == actual_caller for child in fitted.estimators_)
        assert np.geterr()["divide"] == ("ignore" if actual_caller else "raise")


@pytest.mark.parametrize("mode", ["ignore", "call", "log", "print"])
def test_handler_and_print_keep_public_pairs_on_caller(mode):
    caller = getpid(), get_ident()
    sink = None if mode == "print" else _CallerSink()
    with (parallel_config(backend=_FixedProcesses(), inner_max_num_threads=1),
          np.errstate(under=mode, divide="raise", call=sink)):
        fitted = OvOClassifier(_PolicyRecorder(), n_jobs=2).fit(X, Y)
        assert [child.owner_ for child in fitted.estimators_] == [caller] * 3
        assert [child.has_handler_ for child in fitted.estimators_] == [sink is not None] * 3
        assert np.geterrcall() is sink
        assert np.geterr()["divide"] == "ignore"
        if mode in ("call", "log"):
            assert sink.events == [caller] * 3


@pytest.fixture
def thread_pool_widths(monkeypatch):
    widths = []
    make_pool = _parallel_backends.ThreadPool

    def record_pool(processes, *args, **kwargs):
        widths.append(processes)
        return make_pool(processes, *args, **kwargs)

    monkeypatch.setattr(_parallel_backends, "ThreadPool", record_pool)
    return widths


@pytest.mark.parametrize("classes,jobs,context_jobs,affinity,pool_width", [
    (2, 5, 1, 1, 2), (3, 5, 1, 1, 3), (4, 3, 1, 6, 3),
    (3, -1, 1, 6, 3), (4, -2, 1, 8, 5), (3, -6, 1, 6, None),
    (3, -1, 1, 1, None), (3, -2, 1, 3, 2), (3, None, -1, 2, 2),
    (3, None, -2, 2, None), (3, None, 5, 1, 3),
    (2, None, 1, 6, None), (2, 1, -1, 6, None),
])
def test_stock_thread_pool_width_and_pair_results(
    monkeypatch, thread_pool_widths, classes, jobs, context_jobs, affinity, pool_width
):
    # Joblib can see the host quota while missing a narrower affinity mask.
    monkeypatch.setattr(_parallel_backends, "cpu_count", lambda: 6)
    monkeypatch.setattr(runtime, "_joblib_cpu_count", lambda: 6)
    monkeypatch.setattr(runtime, "_affinity_cpu_count", lambda: affinity)
    y = np.arange(len(X)) % classes
    child = KernGDWD(kernel="rbf", kernel_kws={"gamma": 0.001}, stopping="fixed", max_iter=2)
    with threadpool_limits(1), parallel_config(backend="threading", n_jobs=context_jobs):
        reference = OvOClassifier(child, n_jobs=1).fit(X, y)
        fitted = OvOClassifier(child, n_jobs=jobs).fit(X, y)
        assert thread_pool_widths == ([] if pool_width is None else [pool_width])
        assert fitted.pairs_ == reference.pairs_
        for rows, expected_rows, model, expected_model in zip(
            fitted.pair_indices_, reference.pair_indices_, fitted.estimators_, reference.estimators_, strict=True
        ):
            np.testing.assert_array_equal(rows, expected_rows)
            np.testing.assert_array_equal(model.decision_function(X), expected_model.decision_function(X))
        np.testing.assert_array_equal(fitted.vote_counts(X), reference.vote_counts(X))
        np.testing.assert_array_equal(fitted.predict(X), reference.predict(X))


@pytest.mark.parametrize("jobs,context_jobs", [(-1, 1), (None, -2)])
def test_denied_thread_affinity_fits_on_caller(monkeypatch, thread_pool_widths, jobs, context_jobs):
    class Recorder(_PolicyRecorder):
        def fit(self, X, y):
            self.owner_ = getpid(), get_ident()
            self.context_ = get_active_backend()
            return self

    def denied():
        raise PermissionError("CPU affinity unavailable")

    monkeypatch.setattr(runtime, "_affinity_cpu_count", lambda: 4)
    monkeypatch.setattr(runtime, "_joblib_cpu_count", denied)
    monkeypatch.setattr(_parallel_backends, "cpu_count", denied)
    with parallel_config(backend="threading", n_jobs=context_jobs):
        context = get_active_backend()
        fitted = OvOClassifier(Recorder(), n_jobs=jobs).fit(X, Y)
    assert [pair.owner_ for pair in fitted.estimators_] == [(getpid(), get_ident())] * 3
    assert all(pair.context_ == context for pair in fitted.estimators_)
    assert thread_pool_widths == []


def test_repeated_relative_thread_fits_read_current_capacity(monkeypatch, thread_pool_widths):
    capacities = iter((2, 1, 4))
    monkeypatch.setattr(runtime, "_affinity_cpu_count", lambda: next(capacities))
    monkeypatch.setattr(runtime, "_joblib_cpu_count", lambda: 6)
    caller = getpid(), get_ident()
    with parallel_config(backend="threading"), np.errstate(under="ignore"):
        for serial in (False, True, False):
            fitted = OvOClassifier(_PolicyRecorder(), n_jobs=-1).fit(X, Y)
            assert all((child.owner_ == caller) == serial for child in fitted.estimators_)
    assert thread_pool_widths == [2, 3]


@pytest.mark.parametrize("hook", ["configure", "effective_n_jobs"])
def test_class_hook_receives_relative_width(monkeypatch, thread_pool_widths, hook):
    original = getattr(ThreadingBackend, hook)
    seen = []

    def select_width(self, n_jobs, *args, **kwargs):
        if n_jobs is not None and n_jobs < 0:
            seen.append((self, n_jobs))
            n_jobs = 2
        return original(self, n_jobs, *args, **kwargs)

    monkeypatch.setattr(ThreadingBackend, hook, select_width)
    monkeypatch.setattr(runtime, "_affinity_cpu_count", lambda: pytest.fail("custom width"))
    # In the configure-hook case joblib also calls effective_n_jobs directly.
    monkeypatch.setattr(_parallel_backends, "cpu_count", lambda: 2)
    backend = ThreadingBackend()
    with parallel_config(backend=backend, n_jobs=-1), np.errstate(under="ignore"):
        fitted = OvOClassifier(_PolicyRecorder(), n_jobs=None).fit(X, Y)
    assert seen and all(item == (backend, -1) for item in seen)
    assert thread_pool_widths == [2]
    assert all(child.owner_ != (getpid(), get_ident()) for child in fitted.estimators_)


@pytest.mark.parametrize("hook", ["configure", "submit", "start_call", "stop_call", "retrieval_context"])
@pytest.mark.parametrize("requested,capacity", [(-1, 2), (-1, 6), (6, 6)])
def test_fit_preserves_selected_backend_for_lifecycle_hook(monkeypatch, hook, requested, capacity):
    backend = ThreadingBackend()
    original = getattr(ThreadingBackend, hook)
    calls = []

    def observe(self, *args, **kwargs):
        assert self is backend
        if hook == "configure":
            calls.append(args[0] if args else kwargs["n_jobs"])
        else:
            calls.append(self.parallel.n_jobs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ThreadingBackend, hook, observe)
    monkeypatch.setattr(_parallel_backends, "cpu_count", lambda: capacity)
    with parallel_config(backend=backend, n_jobs=requested), np.errstate(under="ignore"):
        OvOClassifier(_PolicyRecorder(), n_jobs=None).fit(X, Y)
    assert calls and all(width == requested for width in calls)


@pytest.mark.parametrize("cpus", [1, 2])
def test_relative_fit_inside_thread_worker_preserves_nesting(monkeypatch, cpus):
    monkeypatch.setattr(runtime, "_affinity_cpu_count", lambda: cpus)
    monkeypatch.setattr(runtime, "_joblib_cpu_count", lambda: 6)

    def nested_fit():
        with np.errstate(under="ignore"):
            pair, = OvOClassifier(_PolicyRecorder(), n_jobs=-1).fit(X, Y % 2).estimators_
        return pair.owner_ == (getpid(), get_ident()), pair.joblib_

    with parallel_config(backend="threading", n_jobs=2):
        [(on_caller, context)] = Parallel()([delayed(nested_fit)()])
    assert on_caller == (cpus == 1)
    assert context == ((ThreadingBackend, 1, 1) if cpus == 1 else (SequentialBackend, 2, 1))


def test_repeated_small_fits_in_same_threading_context(thread_pool_widths):
    with parallel_config(backend="threading", n_jobs=5), np.errstate(under="ignore"):
        model = OvOClassifier(_PolicyRecorder(), n_jobs=None)
        for y in (Y % 2, Y, Y % 2):
            model.fit(X, y)
            assert all(pair.owner_ != (getpid(), get_ident()) for pair in model.estimators_)
    assert thread_pool_widths == [2, 3, 2]


def test_shared_memory_fallback_is_reported_once(capsys, thread_pool_widths):
    with (parallel_config(backend="loky", require="sharedmem", verbose=10),
          np.errstate(under="ignore")):
        OvOClassifier(_PolicyRecorder(), n_jobs=5).fit(X, Y % 2)
    captured = capsys.readouterr()
    assert (captured.out + captured.err).count("Using ThreadingBackend as") == 1
    assert thread_pool_widths == [2]


@pytest.mark.parametrize("warm_pool", [False, True])
def test_managed_outer_thread_pool_keeps_configured_width(thread_pool_widths, warm_pool):
    with parallel_config(backend="threading", n_jobs=5), Parallel() as outer:
        if warm_pool:
            outer([delayed(get_ident)()])
        assert thread_pool_widths == ([5] if warm_pool else [])
        with np.errstate(under="ignore"):
            pair, = OvOClassifier(_PolicyRecorder(), n_jobs=None).fit(X, Y % 2).estimators_
        assert pair.owner_ != (getpid(), get_ident())
        assert thread_pool_widths == [5]
        # Joblib may reopen the pool on the next use of the managed Parallel.
        assert outer([delayed(get_ident)()])[0] != get_ident()
        assert thread_pool_widths[-1] == 5


class _NestedWidthBackend(ThreadingBackend):
    # Custom backends control both dispatch and the context exposed inside fit.
    def effective_n_jobs(self, n_jobs):
        return 2 if n_jobs == 1 else super().effective_n_jobs(n_jobs)

    def get_nested_backend(self):
        nested, _ = super().get_nested_backend()
        return nested, self._n_jobs


@pytest.mark.parametrize("backend,jobs,context_jobs,nested_level,nested_width", [
    ("threading", 1, 5, 0, 5), ("threading", 5, 1, 1, 1),
    (_NestedWidthBackend(), 1, 5, 1, 2), (_NestedWidthBackend(), 5, 1, 1, 5),
    (_NestedWidthBackend(), None, 4, 1, 4),
])
def test_sole_pair_keeps_learner_joblib_context(backend, jobs, context_jobs, nested_level, nested_width):
    caller = getpid(), get_ident()
    with (parallel_config(backend=backend, n_jobs=context_jobs),
          np.errstate(under="ignore", divide="raise", call=None)):
        pair, = OvOClassifier(_PolicyRecorder(), n_jobs=jobs).fit(X, Y % 2).estimators_
        assert pair.joblib_ == (ThreadingBackend, nested_level, nested_width)
        assert (pair.owner_ == caller) == (nested_level == 0)
        assert pair.policy_["divide"] == "raise"
        assert np.geterr()["divide"] == ("ignore" if nested_level == 0 else "raise")


def test_exact_backend_with_instance_hook_retains_nested_width(monkeypatch):
    backend = ThreadingBackend()
    monkeypatch.setattr(backend, "get_nested_backend", lambda: (ThreadingBackend(nesting_level=1), 4))
    with parallel_config(backend=backend, n_jobs=5), np.errstate(under="ignore"):
        pair, = OvOClassifier(_PolicyRecorder(), n_jobs=None).fit(X, Y % 2).estimators_
        assert pair.joblib_ == (ThreadingBackend, 1, 4)


@pytest.mark.parametrize("inner_threads", [None, 1])
def test_sole_loky_pair_retains_pool_width_and_native_policy(monkeypatch, inner_threads):
    monkeypatch.setattr(_parallel_backends, "cpu_count", lambda: 6)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    widths = []
    make_executor = _parallel_backends.get_memmapping_executor

    def record_executor(workers, *args, **kwargs):
        widths.append(workers)
        return make_executor(workers, *args, **kwargs)

    monkeypatch.setattr(_parallel_backends, "get_memmapping_executor", record_executor)
    with (parallel_config(backend="loky", n_jobs=3, inner_max_num_threads=inner_threads),
          np.errstate(under="ignore", divide="raise", call=None)):
        pair, = OvOClassifier(_PolicyRecorder(), n_jobs=None).fit(X, Y % 2).estimators_
        assert widths == [3]
        assert pair.owner_[0] != getpid()
        assert pair.joblib_ == (ThreadingBackend, 1, 1)
        assert pair.omp_threads_ == ("2" if inner_threads is None else "1")
        assert pair.policy_["divide"] == np.geterr()["divide"] == "raise"


def test_sole_pair_with_untransportable_warning_filter_stays_on_caller():
    class LocalWarning(UserWarning):
        pass

    with (parallel_config(backend="loky", n_jobs=3, inner_max_num_threads=1), warnings.catch_warnings(),
          np.errstate(under="ignore", divide="raise", call=None)):
        warnings.simplefilter("ignore", LocalWarning)
        pair, = OvOClassifier(_PolicyRecorder(), n_jobs=None).fit(X, Y % 2).estimators_
        assert pair.owner_ == (getpid(), get_ident())
        assert pair.joblib_ == (LokyBackend, 0, 3)
        assert np.geterr()["divide"] == "ignore"
