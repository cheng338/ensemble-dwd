"""Threaded voting for fitted, read-only Gaussian DWD pairs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from functools import cache
from inspect import getattr_static
from multiprocessing import parent_process
import sys
from threading import Barrier, current_thread, main_thread
from types import FunctionType
import warnings

import numpy as np
from dwd import prediction as dwd_prediction
from joblib import cpu_count
from joblib.parallel import BACKENDS, get_active_backend
from sklearn import config_context, get_config
from sklearn.utils import validation as sklearn_validation
from threadpoolctl import ThreadpoolController

from . import estimator
from ._failure_context import uses_implementation
from .estimator import EnsembleKernelDWD


def _originals(cls, names):
    return tuple((name, getattr_static(cls, name, None)) for name in names)


_ENSEMBLE_METHODS = _originals(EnsembleKernelDWD, (
    "predict", "decision_function", "__sklearn_is_fitted__", "__sklearn_tags__",
))
_ENSEMBLE_SCORES = estimator._prediction_scores, estimator._binary_scores


def _stock_validator(name):
    fn = getattr(sklearn_validation, name)
    if (type(fn) is FunctionType and fn.__globals__ is vars(sklearn_validation)
            and fn.__code__.co_qualname == name):
        return fn, fn.__code__
    return None, None


_ENSEMBLE_VALIDATORS = tuple((name, *_stock_validator(name))
                             for name in ("check_is_fitted", "validate_data"))
_GETERR, _GETERRCALL, _ERRSTATE = np.geterr, np.geterrcall, np.errstate
_SHOWWARNING = getattr(warnings, "_showwarning_orig", warnings.showwarning)
_FORMATWARNING = getattr(warnings, "_formatwarning_orig", warnings.formatwarning)
_BACKENDS = tuple(BACKENDS[name] for name in ("threading", "loky") if name in BACKENDS)


def _original_methods(model, methods):
    return all(uses_implementation(model, name, original) for name, original in methods)


def _plain_array(value, kinds):
    return type(value) is np.ndarray and value.dtype.kind in kinds


def _safe_batch_size(size):
    return size is None or any(type(size) is t for t in (int, np.int32, np.int64)) and size > 0


def _standard_warning_output():
    # On CPython, catch_warnings(record=True) replaces the message sink with
    # a list's append method while leaving the public showwarning unchanged.
    sink = getattr(warnings, "_showwarnmsg_impl", None)
    return (sys.stderr is sys.__stderr__ and not getattr(sys.flags, "context_aware_warnings", False)
            and warnings.showwarning is _SHOWWARNING and warnings.formatwarning is _FORMATWARNING
            and getattr(sink, "__module__", None) == "warnings"
            and getattr(sink, "__name__", None) == "_showwarnmsg_impl")


def _eligible_pairs(models, stock_ensemble):
    seen = set()
    for model in models:
        if type(model) is EnsembleKernelDWD:
            state = vars(model)
            labels = state.get("classes_")
            jobs = state.get("prediction_jobs", 1)
            if (not stock_ensemble or any(name in state for name, _ in _ENSEMBLE_METHODS)
                    or not _safe_batch_size(state.get("prediction_batch_size"))
                    or not any(type(jobs) is t for t in (int, np.int32, np.int64))
                    or jobs not in (1, 2)
                    or not _plain_array(labels, "iu") or labels.shape != (2,)):
                return False
            model = state.get("final_estimator_")
        if id(model) in seen or dwd_prediction.supports_threaded_prediction_v1(model) is not True:
            return False
        seen.add(id(model))
    return True


def _native_one(controller):
    libs = controller.lib_controllers
    return (any(lib.user_api == "blas" for lib in libs)
            and all(lib.user_api in ("blas", "openmp") and lib.get_num_threads() == 1
                    for lib in libs))


@cache
def _windows_controlfp():
    import ctypes
    import sysconfig

    if sysconfig.get_platform() != "win-amd64":
        return None
    try:
        read = ctypes.CDLL("ucrtbase.dll", winmode=0x800)._controlfp_s  # system32
    except (AttributeError, OSError):
        return None
    read.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_uint, ctypes.c_uint]
    read.restype = ctypes.c_int
    return read


def _arithmetic_ok():
    if sys.platform == "linux":
        # pthread_create inherits the creating thread's floating-point environment.
        return True
    if sys.platform != "win32":
        return False
    import ctypes

    read = _windows_controlfp()
    if read is None:
        return False
    word = ctypes.c_uint()
    # Mask zero only reads the x64 control word. Require _MCW_EM (all traps
    # masked), _RC_NEAR and _DN_SAVE. Avoid inexact/subnormal probe operations.
    return read(ctypes.byref(word), 0, 0) == 0 and word.value == 0x0008001F


def _worker_ready(controller, barrier):
    # Hold every worker so admission checks run on distinct computing threads.
    barrier.wait()
    for lib in controller.lib_controllers:
        if lib.internal_api == "openmp" and lib.get_num_threads() != 1:
            # omp_set_num_threads updates this disposable thread's OpenMP ICV.
            # BLAS setters may be process-wide and must never be called here.
            lib.set_num_threads(1)
    return _native_one(controller) and _arithmetic_ok()


def _ready_pool(pool, workers, controller):
    barrier = Barrier(workers)
    try:
        futures = [pool.submit(_worker_ready, controller, barrier) for _ in range(workers)]
        return all(future.result() for future in futures)
    except (OSError, RuntimeError):
        # Thread startup or a native (OpenMP/BLAS) controller can be unavailable.
        return False
    finally:
        # submit() can fail after enqueuing a task or before starting a thread.
        barrier.abort()


@contextmanager
def prediction_batches(model, stock_wrapper):
    """Yield the batch voting operation; join all workers before returning."""
    jobs = model.prediction_jobs
    if (jobs == 1 or not stock_wrapper or current_thread() is not main_thread()
            or parent_process() is not None or type(model.estimators_) not in (list, tuple)
            or len(model.estimators_) < 2 or type(model.pairs_) is not tuple
            or type(model.classes_) is not np.ndarray or model.classes_.dtype.hasobject
            or not _plain_array(model.class_pair_indices_, "iu")
            or np.geterr is not _GETERR or np.geterrcall is not _GETERRCALL
            or np.errstate is not _ERRSTATE or not _standard_warning_output()
            or not _arithmetic_ok()):
        yield None
        return
    backend, _ = get_active_backend()
    policy = np.geterr()
    if (type(backend) not in _BACKENDS or backend.nesting_level != 0
            or any(mode in ("call", "log", "print") for mode in policy.values())
            or policy["under"] == "warn"
            or ("raise" in policy.values() and "warn" in policy.values())):
        yield None
        return
    stock_ensemble = (_original_methods(EnsembleKernelDWD, _ENSEMBLE_METHODS)
                      and estimator._prediction_scores is _ENSEMBLE_SCORES[0]
                      and estimator._binary_scores is _ENSEMBLE_SCORES[1]
                      and all(fn is not None and getattr(estimator, name) is fn and fn.__code__ is code
                              for name, fn, code in _ENSEMBLE_VALIDATORS))
    workers = min(int(jobs), len(model.estimators_), cpu_count())
    if workers < 2 or not _eligible_pairs(model.estimators_, stock_ensemble):
        yield None
        return
    try:
        controller = ThreadpoolController()
        native_one = _native_one(controller)
    except (OSError, RuntimeError):
        native_one = False
    if not native_one:
        yield None
        return
    handler = np.geterrcall()
    config = get_config()
    count = len(model.estimators_)
    groups = [slice(i * count // workers, (i + 1) * count // workers)
              for i in range(workers)]

    def vote(X, group):
        with np.errstate(call=handler, **policy), config_context(**config):
            return model._group_votes(X, group)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ensemble-dwd-vote") as pool:
        if _ready_pool(pool, workers, controller):
            def batch_votes(X):
                pending = [pool.submit(copy_context().run, vote, X, group) for group in groups]
                # Ascending contiguous groups retain the first serial pair failure.
                result = pending[0].result()
                for future in pending[1:]:
                    result += future.result()
                return result

            yield batch_votes
            return
    # No pair has run when worker-local resource admission fails.
    yield None
