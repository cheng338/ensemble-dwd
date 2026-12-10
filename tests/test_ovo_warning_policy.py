"""Python warning policies for one-versus-one pair fits."""

from contextvars import ContextVar
from multiprocessing.process import BaseProcess
from os import getpid
import pickle
import sys
from threading import get_ident
from types import ModuleType
import warnings

from joblib import Parallel, _parallel_backends, delayed, parallel_config
from joblib.parallel import (FallbackToBackend, LokyBackend, MultiprocessingBackend,
                             ParallelBackendBase, ThreadingBackend)
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC

from ensemble_dwd import EnsembleKernelDWD, OvOClassifier


X = np.random.default_rng(19).normal(size=(30, 4))
Y = np.tile(np.arange(3), 10)


class WarningBinary(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.owner_ = getpid(), get_ident()
        try:
            warnings.warn_explicit("pair warning", UserWarning, "child.py", 17,
                                   module="pair.child")
        except UserWarning:
            self.raised_ = True
        else:
            self.raised_ = False
        return self

    def predict(self, X):
        return np.ones(len(X))


@pytest.fixture
def local_warning():
    class LocalWarning(UserWarning):
        pass

    return LocalWarning


def test_process_svc_refit_obeys_error_and_ignore():
    model = OvOClassifier(SVC(max_iter=1), n_jobs=2)
    with parallel_config(backend="loky", inner_max_num_threads=1), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, Y)
        warnings.simplefilter("error", ConvergenceWarning)
        with pytest.raises(ConvergenceWarning) as caught:
            model.fit(X, Y)
        assert any("While fitting OVO pair" in note for note in caught.value.__notes__)
        assert not hasattr(model, "estimators_")
        warnings.simplefilter("ignore", ConvergenceWarning)
        assert len(model.fit(X, Y).estimators_) == 3


@pytest.mark.parametrize("backend", ["loky", "multiprocessing"])
def test_process_pairs_observe_filter_precedence_and_policy_changes(backend):
    model = OvOClassifier(WarningBinary(), n_jobs=2)
    with parallel_config(backend=backend), warnings.catch_warnings():
        for action in ("error", "ignore", "error"):
            warnings.simplefilter("ignore" if action == "error" else "error", UserWarning)
            warnings.filterwarnings(action, "^pair warning$", UserWarning, r"^pair\.child$", 17)
            children = model.fit(X, Y).estimators_
            assert all(child.owner_[0] != getpid() for child in children)
            assert [child.raised_ for child in children] == [action == "error"] * 3
        warnings.resetwarnings()
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", "^pair warning$", UserWarning, r"^other\.child$", 17)
        warnings.filterwarnings("ignore", "^pair warning$", UserWarning, r"^pair\.child$", 18)
        assert all(child.raised_ for child in model.fit(X, Y).estimators_)


@pytest.mark.parametrize("jobs", [2, -1])
def test_multiprocessing_starts_workers_only_for_transportable_rules(monkeypatch, local_warning, jobs):
    monkeypatch.delenv("JOBLIB_TEMP_FOLDER", raising=False)
    starts = []
    start = BaseProcess.start

    def record_start(process):
        start(process)
        starts.append(process.pid)

    monkeypatch.setattr(BaseProcess, "start", record_start)
    monkeypatch.setattr(_parallel_backends, "cpu_count", lambda: 2)
    model = OvOClassifier(WarningBinary(), n_jobs=None)
    with parallel_config(backend="multiprocessing", n_jobs=jobs), warnings.catch_warnings():
        warnings.resetwarnings()
        warnings.simplefilter("error", UserWarning)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", local_warning)
            children = model.fit(X, Y).estimators_
            assert [child.owner_ for child in children] == [(getpid(), get_ident())] * 3
            assert all(child.raised_ for child in children)
            assert starts == []

        children = model.fit(X, Y).estimators_
        assert len(set(starts)) == 2
        assert all(child.owner_[0] in starts and child.raised_ for child in children)
        first_workers = list(starts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", local_warning)
            children = model.fit(X, Y).estimators_
            assert [child.owner_ for child in children] == [(getpid(), get_ident())] * 3
            assert starts == first_workers
        children = model.fit(X, Y).estimators_
        assert len(starts) == 4
        assert all(child.owner_[0] in starts[2:] for child in children)


@pytest.mark.parametrize("options,error,match", [
    ({"n_jobs": 2, "initializer": 17}, TypeError, "initializer"),
    ({"n_jobs": 0}, ValueError, "n_jobs"),
])
def test_caller_only_rules_preserve_multiprocessing_configuration_errors(options, error, match, local_warning):
    with parallel_config(backend="multiprocessing", **options), warnings.catch_warnings():
        warnings.simplefilter("ignore", local_warning)
        with pytest.raises(error, match=match):
            OvOClassifier(WarningBinary(), n_jobs=None).fit(X, Y)


@pytest.mark.parametrize("jobs", [1, 2])
def test_caller_records_warnings_from_shared_memory_pairs(jobs):
    caller = getpid(), get_ident()
    with parallel_config(backend="threading"), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", UserWarning)
        children = OvOClassifier(WarningBinary(), n_jobs=jobs).fit(X, Y).estimators_
    assert all((child.owner_ == caller) == (jobs == 1) for child in children)
    assert [str(item.message) for item in seen if item.category is UserWarning] == ["pair warning"] * 3


class NoTypeComparison(type):
    def __eq__(cls, other):
        raise AssertionError("pool option type comparison")


class CustomByteLimit(int, metaclass=NoTypeComparison):
    pass


@pytest.mark.parametrize("options", [{"mmap_mode": object()}, {"max_nbytes": object()},
                                     {"max_nbytes": CustomByteLimit(512)}, {}])
def test_caller_only_rules_leave_nonstandard_pool_options_to_joblib(monkeypatch, local_warning, options):
    monkeypatch.delenv("JOBLIB_TEMP_FOLDER", raising=False)
    if not options:
        monkeypatch.setenv("JOBLIB_TEMP_FOLDER", "user-selected-folder")

    def inspect_pool(*args, **kwargs):
        raise RuntimeError("entered configured pool")

    monkeypatch.setattr(_parallel_backends, "MemmappingPool", inspect_pool)
    with parallel_config(backend="multiprocessing", **options), warnings.catch_warnings():
        warnings.simplefilter("ignore", local_warning)
        with pytest.raises(RuntimeError, match="entered configured pool"):
            OvOClassifier(WarningBinary(), n_jobs=2).fit(X, Y)


def test_caller_only_rules_preserve_replaced_class_configuration(monkeypatch, local_warning):
    def redirect(backend, **kwargs):
        raise FallbackToBackend(ThreadingBackend(nesting_level=backend.nesting_level))

    monkeypatch.setattr(MultiprocessingBackend, "configure", redirect)
    with parallel_config(backend="multiprocessing"), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", local_warning)
        children = OvOClassifier(WarningBinary(), n_jobs=2).fit(X, Y).estimators_
    assert all(child.owner_[0] == getpid() and child.owner_[1] != get_ident() for child in children)


@pytest.mark.parametrize("hook", ["configure", "effective_n_jobs", "terminate"])
def test_caller_only_rules_preserve_preimport_process_hooks(hook):
    import json
    import subprocess

    script = r'''
import json, sys, warnings
sys.path[:] = json.loads(sys.argv[1])
from joblib import parallel_config
from joblib.parallel import MultiprocessingBackend
from sklearn.dummy import DummyClassifier

class LocalWarning(UserWarning):
    pass

hook = sys.argv[2]
original = getattr(MultiprocessingBackend, hook)
calls = []
def observe(self, *args, **kwargs):
    assert self is backend
    calls.append(hook)
    return original(self, *args, **kwargs)

setattr(MultiprocessingBackend, hook, observe)
from ensemble_dwd import OvOClassifier
import numpy as np
backend = MultiprocessingBackend()
with parallel_config(backend=backend), warnings.catch_warnings():
    warnings.simplefilter("ignore", LocalWarning)
    model = OvOClassifier(DummyClassifier(), n_jobs=2)
    model.fit(np.arange(18.).reshape(9, 2), np.tile([0, 1, 2], 3))
assert len(model.estimators_) == 3 and calls
'''
    subprocess.run([sys.executable, '-IB', '-c', script, json.dumps(sys.path), hook],
                   check=True, timeout=120)


class UnknownBackend(ParallelBackendBase):
    def effective_n_jobs(self, n_jobs):
        return 2

    def submit(self, func, callback=None):
        raise AssertionError("Pair fit submitted to a backend with unknown process isolation")


@pytest.mark.parametrize("backend_class", [LokyBackend, MultiprocessingBackend])
def test_configured_backend_redirects_to_shared_threads(backend_class, local_warning):
    class RedirectToThreads(backend_class):
        def configure(self, *args, **kwargs):
            raise FallbackToBackend(ThreadingBackend(nesting_level=self.nesting_level))

    with parallel_config(backend=RedirectToThreads()), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", UserWarning)
        warnings.simplefilter("ignore", local_warning)
        children = OvOClassifier(WarningBinary(), n_jobs=2).fit(X, Y).estimators_
        assert all(child.owner_[0] == getpid() and child.owner_[1] != get_ident()
                   for child in children)
        assert [str(item.message) for item in seen if item.category is UserWarning] == ["pair warning"] * 3


@pytest.mark.parametrize("local_category", [False, True])
def test_unsupported_process_policy_or_backend_keeps_pairs_on_caller(local_category, local_warning):
    backend = "loky" if local_category else UnknownBackend()
    with parallel_config(backend=backend), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        if local_category:
            warnings.simplefilter("ignore", local_warning)
        children = OvOClassifier(WarningBinary(), n_jobs=2).fit(X, Y).estimators_
    assert [child.owner_ for child in children] == [(getpid(), get_ident())] * 3
    assert all(child.raised_ for child in children)


class CountedBinary(WarningBinary):
    def __init__(self, directory):
        self.directory = directory

    def fit(self, X, y):
        low, high = np.unique(X[:, 0]).astype(int)
        with (self.directory / f"{low}-{high}").open("x") as marker:
            marker.write(str(getpid()))
        return super().fit(X, y)


def _add_worker_import_path(path):
    sys.path.insert(0, path)


@pytest.mark.parametrize("broken_module", [False, True])
def test_warning_category_available_only_to_caller_fits_each_pair_once(monkeypatch, tmp_path, broken_module):
    # The parent can pickle the class. A worker may have no such module or a
    # plugin whose dependencies fail to load before its category is available.
    module = ModuleType("temporary_pair_warning_category")
    module.FitWarning = type("FitWarning", (UserWarning,), {"__module__": module.__name__})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert pickle.loads(pickle.dumps(module.FitWarning)) is module.FitWarning
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    if broken_module:
        (plugin / (module.__name__ + ".py")).write_text(
            "from pathlib import Path\nPath(__file__).with_suffix('.attempted').touch()\n"
            "raise OSError('missing plugin library')\n", encoding="utf-8")
    fits = tmp_path / "fits"
    fits.mkdir()
    with (parallel_config(backend="loky", inner_max_num_threads=1, initializer=_add_worker_import_path,
                          initargs=(str(plugin),)), warnings.catch_warnings()):
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", module.FitWarning)
        children = OvOClassifier(CountedBinary(fits), n_jobs=2).fit(Y[:, None], Y).estimators_
    if broken_module:
        assert (plugin / (module.__name__ + ".attempted")).is_file()
    assert [child.owner_ for child in children] == [(getpid(), get_ident())] * 3
    assert all(child.raised_ for child in children)
    assert {path.name: path.read_text() for path in fits.iterdir()} == dict.fromkeys(
        ["0-1", "0-2", "1-2"], str(getpid()))


ambient_value = ContextVar("ambient_value", default="worker default")


class WarningMutator(WarningBinary):
    def fit(self, X, y):
        super().fit(X, y)
        self.ambient_ = ambient_value.get()
        warnings.simplefilter("ignore", UserWarning)
        return self


@pytest.mark.skipif(not getattr(sys.flags, "context_aware_warnings", False),
                    reason="requires context-aware warning scopes")
def test_thread_warning_mutations_are_local_and_other_context_variables_follow_joblib():
    token = ambient_value.set("caller value")
    try:
        with parallel_config(backend="threading"), warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            expected = Parallel(n_jobs=2)(delayed(ambient_value.get)() for _ in range(3))
            children = OvOClassifier(WarningMutator(), n_jobs=2).fit(X, Y).estimators_
            assert [child.ambient_ for child in children] == expected
            assert all(child.raised_ and child.owner_[1] != get_ident() for child in children)
            with pytest.raises(UserWarning, match="caller rule"):
                warnings.warn("caller rule", UserWarning)
    finally:
        ambient_value.reset(token)


def _check_worker_cleanup(payload, fail):
    from ensemble_dwd._pair_warnings import process_warning_policy

    get_filters = getattr(warnings, "_get_filters", lambda: warnings.filters)
    rules = tuple(get_filters())
    default = warnings.defaultaction
    # Catch the failure in this worker so joblib keeps the process alive.
    try:
        with process_warning_policy(payload):
            with pytest.raises(UserWarning):
                warnings.warn_explicit("unmatched", UserWarning, "child.py", 1)
            warnings.simplefilter("always")
            warnings.defaultaction = "ignore"
            if fail:
                raise ValueError("fit failed")
    except ValueError as exc:
        assert fail and exc.args == ("fit failed",)
    return getpid(), tuple(get_filters()) == rules, warnings.defaultaction == default


def test_process_restores_filter_list_and_default_after_success_and_failure(monkeypatch):
    from ensemble_dwd._pair_warnings import pair_warning_policy

    with warnings.catch_warnings(), monkeypatch.context() as context:
        warnings.resetwarnings()
        context.setattr(warnings, "defaultaction", "error")
        can_dispatch, payload = pair_warning_policy(LokyBackend(), 2)
        assert can_dispatch
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=2)(delayed(_check_worker_cleanup)(payload, fail)
                                     for fail in (False, True))
    assert all(pid != getpid() and rules_ok and default_ok for pid, rules_ok, default_ok in results)


def test_process_cache_reuse_respects_warning_errors(tmp_path):
    base = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., stopping="fixed",
                             max_iter=2, random_state=19, cache_dir=tmp_path)
    model = OvOClassifier(base, n_jobs=2)
    with parallel_config(backend="loky", inner_max_num_threads=1), warnings.catch_warnings():
        warnings.resetwarnings()
        warnings.simplefilter("ignore", ConvergenceWarning)
        assert [m.cache_status_ for m in model.fit(X, Y).estimators_] == ["miss"] * 3
        assert [m.cache_status_ for m in model.fit(X, Y).estimators_] == ["hit"] * 3
        warnings.simplefilter("error", ConvergenceWarning)
        children = model.fit(X, Y).estimators_
        assert all("warning policy" in m.cache_status_ and not m.cache_hit_ for m in children)
