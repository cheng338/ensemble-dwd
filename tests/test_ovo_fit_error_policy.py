"""Public pair fits observe the submitting thread's NumPy error policy."""
from os import getpid
from threading import get_ident

import numpy as np
import pytest
from joblib import parallel_config
from joblib.parallel import LokyBackend, ThreadingBackend
from sklearn.base import BaseEstimator, ClassifierMixin
from threadpoolctl import threadpool_limits

from dwd.gen_kern_dwd import KernGDWD
from ensemble_dwd import EnsembleKernelDWD, OvOClassifier


X = np.arange(12.)[:, None] * 40.
Y = np.tile([0, 1, 2], 4)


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
