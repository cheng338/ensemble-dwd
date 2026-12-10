"""Threaded voting for fitted, read-only Gaussian DWD pairs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
import builtins
from functools import cache, lru_cache
from inspect import getattr_static
from multiprocessing import parent_process
import sys
from threading import Barrier, current_thread, main_thread
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType
import warnings
from weakref import ref

import numpy as np
from dwd import prediction as dwd_prediction
from dwd.runtime import available_worker_cpus, prediction_backend_allows_workers_v1
from sklearn import config_context, get_config
from sklearn.utils import validation as sklearn_validation
from threadpoolctl import ThreadpoolController

from . import estimator
from ._failure_context import uses_implementation
from ._pair_warnings import caller_only_filters, effective_filters
from .estimator import EnsembleKernelDWD


def _originals(cls, names):
    return tuple((name, getattr_static(cls, name, None)) for name in names)


_ENSEMBLE_METHODS = _originals(EnsembleKernelDWD, (
    "predict", "decision_function", "__sklearn_is_fitted__", "__sklearn_tags__",
))
_ENSEMBLE_SCORES = estimator._prediction_scores, estimator._binary_scores
_DWD_PREDICT = getattr_static(estimator.KernGDWD, "predict")
_ENSEMBLE_FIELDS = frozenset(("classes_", "final_estimator_", "feature_names_in_",
                              "n_features_in_", "prediction_batch_size"))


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


@cache
def _registered_argmax():
    """Find the registered reduction independently of the public argmax binding."""
    core = "numpy._core" if "numpy._core.overrides" in sys.modules else "numpy.core"
    native = sys.modules.get(core + "._multiarray_umath")
    kind = getattr(native, "_ArrayFunctionDispatcher", None)
    registry = getattr(sys.modules.get(core + ".overrides"), "ARRAY_FUNCTIONS", None)
    provider = sys.modules.get(core + ".fromnumeric")
    if type(registry) is not set or type(provider) is not ModuleType or type(np) is not ModuleType:
        return None
    sources = [fn for fn in registry.copy() if type(fn) is kind
               and type(fn.__name__) is str and fn.__name__ == "argmax"
               and type(fn.__module__) is str and fn.__module__ == "numpy"]
    if len(sources) != 1:
        return None
    return sources[0], provider


@lru_cache(maxsize=1)
def _selection_functions(provider, impl_ref, selector_ref, wrap_ref, code_ids):
    """Recognize the currently installed functions once per change of bindings."""
    import gc

    # Remembering an excluded alias must not itself keep that alias alive.
    impl, selector, wrap = impl_ref(), selector_ref(), wrap_ref()
    namespace = vars(provider)
    for fn, name, globals_used in ((impl, "argmax", ("np", "_NoValue", "_wrapfunc")),
                                   (selector, "_argmax_dispatcher", ()),
                                   (wrap, "_wrapfunc", ("getattr", "_wrapit", "TypeError"))):
        if (fn.__globals__ is not namespace
                or fn.__code__.co_qualname != name or fn.__code__.co_filename != provider.__file__
                or fn.__code__.co_names != globals_used or fn.__closure__ is not None):
            return None
    # The registered dispatcher keeps its original selector even when another
    # function is installed under the provider's name before package import.
    try:
        references = gc.get_referrers(namespace)
        if not any(item is provider for item in references) or any(
                type(item) is FunctionType and item is not selector
                and any(str.__eq__("_argmax_dispatcher", name) is True for name in
                        (item.__name__, item.__qualname__, item.__code__.co_name))
                for item in references):
            return None
    except Exception:
        return None
    # Retain the verified code objects while their identities key this entry.
    return impl.__code__, selector.__code__, wrap.__code__


def _ordinary_selection(reduce, votes):
    if type(np) is not ModuleType or type(votes) is not np.ndarray or votes.dtype != np.int64 or votes.ndim != 2:
        return False
    registered = _registered_argmax()
    if registered is None or reduce is not registered[0]:
        return False
    provider = registered[1]
    if type(provider) is not ModuleType:
        return False
    ns = vars(provider)
    impl = getattr(reduce, "_implementation", None)
    selector, wrap = ns.get("_argmax_dispatcher"), ns.get("_wrapfunc")
    if type(impl) is not FunctionType or type(selector) is not FunctionType or type(wrap) is not FunctionType:
        return False
    code_ids = id(impl.__code__), id(selector.__code__), id(wrap.__code__)
    if _selection_functions(provider, ref(impl), ref(selector), ref(wrap), code_ids) is None:
        return False
    lookup = wrap.__builtins__.get("getattr")
    if (ns.get("np") is not np
            or "getattr" in ns or type(lookup) is not BuiltinFunctionType or lookup.__self__ is not builtins
            or lookup.__name__ != "getattr" or "_NoValue" not in vars(np)):
        return False
    for fn in (impl, selector):
        defaults, kw = fn.__defaults__, fn.__kwdefaults__
        if (type(defaults) is not tuple or len(defaults) != 2 or any(x is not None for x in defaults)
                or type(kw) is not dict or len(kw) != 1 or type(next(iter(kw))) is not str
                or next(iter(kw)) != "keepdims" or next(iter(kw.values())) is not vars(np)["_NoValue"]):
            return False
    return True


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


def _small_pair_work(models, X):
    """Whether all pair kernels together are small enough to score on the caller."""
    if ((type(models) is not list and type(models) is not tuple)
            or type(X) is not np.ndarray or X.ndim != 2 or not X.size):
        return False
    rows = X.shape[0]
    # Bound both the kernel entries and feature coordinates for the entire
    # public call. Each eligible binary model has at least two basis rows.
    limit = min(589_824 // rows, 3_145_728 // X.size)
    if 2 * len(models) > limit:
        return False
    basis_rows = 0
    for model in models:
        if type(model) is EnsembleKernelDWD:
            model = getattr_static(model, "final_estimator_", None)
        if type(model) is not estimator.KernGDWD:
            return False
        # Each fitted dual coefficient corresponds to one kernel basis row.
        coef = getattr_static(model, "dual_coef_", None)
        if type(coef) is not np.ndarray or coef.ndim != 2 or coef.shape[0] != 1:
            return False
        basis_rows += coef.shape[1]
        if basis_rows > limit:
            return False
    return True


def _eligible_pairs(models, stock_ensemble):
    seen = set()
    for model in models:
        if type(model) is EnsembleKernelDWD:
            if not stock_ensemble:
                return False
            state = vars(model)
            labels = state.get("classes_")
            jobs = state.get("prediction_jobs", 1)
            if (any(name in state for name, _ in _ENSEMBLE_METHODS)
                    or getattr_static(model, "feature_names_in_", None) is not None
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


def _stock_ensemble():
    return (getattr_static(EnsembleKernelDWD, "__getattr__", None) is None
            and getattr_static(EnsembleKernelDWD, "__getattribute__") is object.__getattribute__
            and type(getattr_static(EnsembleKernelDWD, "prediction_jobs", None)) is int
            and all(_ENSEMBLE_FIELDS.isdisjoint(vars(base)) for base in EnsembleKernelDWD.__mro__)
            and _original_methods(EnsembleKernelDWD, _ENSEMBLE_METHODS)
            and estimator._prediction_scores is _ENSEMBLE_SCORES[0]
            and estimator._binary_scores is _ENSEMBLE_SCORES[1]
            and all(fn is not None and getattr(estimator, name) is fn and fn.__code__ is code
                    for name, fn, code in _ENSEMBLE_VALIDATORS))


_MIN_CHILD_ENTRIES = 2_097_152
_MIN_CHILD_COORDINATES = 134_217_728


def substantial_child_batches(child, rows, features):
    """Whether one original outer batch provides enough work for two binary workers."""
    wrapped = type(child) is EnsembleKernelDWD
    if not wrapped and type(child) is not estimator.KernGDWD:
        return False
    jobs = getattr_static(child, "prediction_jobs", 1)
    inner = getattr_static(child, "prediction_batch_size", None)
    if (not any(type(jobs) is t for t in (int, np.int32, np.int64)) or jobs != 2
            or inner is None or not _safe_batch_size(inner)
            or rows < 4 * int(inner)):
        return False
    final = getattr_static(child, "final_estimator_", None) if wrapped else child
    if type(final) is not estimator.KernGDWD:
        return False
    coef = getattr_static(final, "dual_coef_", None)
    if type(coef) is not np.ndarray or coef.ndim != 2 or coef.shape[0] != 1:
        return False
    entries = rows * coef.shape[1]
    return entries >= _MIN_CHILD_ENTRIES and entries * features >= _MIN_CHILD_COORDINATES


def can_delegate_pair(child, predict, X):
    """Check the particular child and bound method about to receive the limit."""
    wrapped = type(child) is EnsembleKernelDWD
    if (type(predict) is not MethodType or predict.__self__ is not child
            or predict.__func__ is not (_ENSEMBLE_METHODS[0][1] if wrapped else _DWD_PREDICT)
            or type(X) is not np.ndarray or not substantial_child_batches(child, *X.shape)):
        return False
    return _eligible_pairs((child,), wrapped and _stock_ensemble())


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
def prediction_batches(model, stock_wrapper, X):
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
    policy = np.geterr()
    if (not prediction_backend_allows_workers_v1()
            or any(mode in ("call", "log", "print") for mode in policy.values())
            or policy["under"] == "warn"
            or ("raise" in policy.values() and "warn" in policy.values())
            or _small_pair_work(getattr_static(model, "estimators_", None), X)
            or np.geterrcall() is not None
            or caller_only_filters(effective_filters(), isolated=False)):
        yield None
        return
    stock_ensemble = _stock_ensemble()
    workers = min(int(jobs), len(model.estimators_), available_worker_cpus())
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
    config = get_config()
    count = len(model.estimators_)
    groups = [slice(i * count // workers, (i + 1) * count // workers)
              for i in range(workers)]

    def vote(X, group):
        with np.errstate(call=None, **policy), config_context(**config):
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
