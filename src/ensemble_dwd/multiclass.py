"""One-versus-one classification with the dissertation's maximum-wins rule."""

from contextlib import ExitStack, contextmanager, nullcontext
from inspect import getattr_static
from itertools import combinations
from mmap import mmap
from multiprocessing import current_process, parent_process
from numbers import Integral
from os import environ, getpid
import sys
from threading import current_thread, get_ident, main_thread
from types import FunctionType, ModuleType
from uuid import uuid4

import numpy as np
from joblib import Parallel, _parallel_backends, delayed
from joblib.parallel import MultiprocessingBackend, ThreadingBackend
from sklearn import config_context, get_config
from sklearn.base import BaseEstimator, clone
from sklearn.pipeline import Pipeline
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted, validate_data

from dwd.labels import ExactLabelClassifierMixin, comparison_labels, preserve_class_labels
from dwd import prediction as dwd_prediction
from dwd.preprocessing import normalize_feature_frame
from dwd.runtime import available_worker_cpus

from .estimator import EnsembleKernelDWD, IneligibleSelectionError, IneligibleSubsetError, _positive_integer
from ._failure_context import copy_failure_context
from ._fit_warnings import defer_pair_warning, warn_for_ensemble_fits
from ._pair_prediction import (_ordinary_selection, _original_methods, _originals, can_delegate_pair,
                               prediction_batches, substantial_child_batches)
from ._pair_warnings import (caller_only_filters, effective_filters, pair_warning_policy,
                             process_warning_policy, thread_warning_policy)
from ._validation import (_FeatureScoreMixin, _class_mask, _label_value, _reject_complex,
                          _validate_training_data)


# Value comparison also recognizes a task serialized within the same interpreter.
_INTERPRETER = uuid4().bytes


def _fit_caller():
    return _INTERPRETER, getpid(), get_ident()


def _pair_context(pair):
    descriptions = []
    for label in map(_label_value, pair):
        try:
            descriptions.append(repr(label))
        except ValueError:
            if type(label) is not int:
                raise
            # Decimal conversion can exceed Python's configured digit limit.
            # Preserve the learner's exception and identify the integer's size.
            sign = "negative" if label < 0 else "positive"
            descriptions.append(f"<{sign} {label.bit_length()}-bit integer>")
    return f"OVO pair ({', '.join(descriptions)})"


def _stored_pair_members(members):
    values = np.fromiter(members, dtype=object)
    protected = preserve_class_labels(values)
    # A plain object array has a separate memo under joblib persistence.
    # An ordinary tuple keeps unmodified members in the caller's memo.
    return tuple(members) if protected is values else protected


class _FittedPair(tuple):
    """A standalone pair transfers only its two class representatives."""

    __slots__ = ()

    def __reduce_ex__(self, protocol):
        return type(self), (_stored_pair_members(self),)


class _SavedPairRows:
    """Class references for a complete model, including edits made after fit."""

    def __init__(self, classes, pairs):
        positions = {id(value): i for i, value in enumerate(classes)}
        extras = []

        def position(value):
            key = id(value)
            if key not in positions:
                extras.append(value)
                positions[key] = -len(extras)
            return positions[key]

        self.rows = [(type(pair), tuple(map(position, pair)))
                     if (type(pair) is _FittedPair or type(pair) is tuple) and len(pair) == 2
                     else (None, pair) for pair in pairs]
        # Usually every pair member refers to classes_. If a class was
        # replaced, preserve each distinct former representative exactly once.
        self.extras = _stored_pair_members(extras) if extras else ()

    def restore(self, classes):
        classes = np.ndarray.view(classes, np.ndarray)

        def member(i):
            return classes[i] if i >= 0 else self.extras[-i - 1]

        return tuple(kind(map(member, row)) if kind is not None else row for kind, row in self.rows)


def _pair_training_rows(y, classes, pairs):
    """Return each pair's training positions in original row order."""
    if len(classes) > 2 and type(y) is np.ndarray and y.dtype.isbuiltin == 1 and (
        y.dtype.kind in "biuf"
        or (y.dtype.kind == "O" and classes.dtype is y.dtype
            and all(type(value) is str for value in y))
    ):
        by_class = [np.flatnonzero(_class_mask(y, label)) for label in classes]
        indices = []
        for first, second in combinations(by_class, 2):
            rows = np.concatenate((first, second))
            rows.sort(kind="stable")
            indices.append(rows)
        return tuple(indices)
    # Custom labels or missing-value markers can match a row to both classes.
    return tuple(np.flatnonzero(_class_mask(y, first) | _class_mask(y, second))
                 for first, second in pairs)


def _pair_ensemble(model):
    """Find the stock ensemble whose fitted diagnostics the caller can inspect."""
    while type(model) is Pipeline:
        try:
            model = model.steps[-1][1]
        except (IndexError, KeyError, TypeError):
            return None  # Pipeline.fit handles invalid step specifications.
    return model if type(model) is EnsembleKernelDWD else None


def _backing_memmap(array):
    """Find the NumPy map joblib would reopen, including through ndarray views."""
    base = array
    seen = set()
    while (parent := getattr(base, "base", None)) is not None and not isinstance(parent, mmap):
        if id(base) in seen:
            return None
        seen.add(id(base))
        base = parent
    return base if isinstance(base, np.memmap) and parent is not None else None


def _needs_snapshot(array, backing):
    if backing is None:
        return False
    if backing.mode == "c" or array.dtype.hasobject:
        return True
    if array.flags.c_contiguous or array.flags.f_contiguous or min(array.strides) >= 0:
        return False
    return any(stride < 0 and size > 1 for stride, size in zip(array.strides, array.shape))


def _pair_worker_inputs(X, y, backend):
    """Prepare worker inputs. A None target requests caller-encoded signs."""
    if X.base is None and y.base is None:
        if (y.dtype.kind != "O" or getattr_static(backend, "supports_sharedmem", False) is True
                or not _needs_caller_signs(y)):
            return X, y, False
        return X, y if getattr(backend, "supports_sharedmem", False) else None, False
    # Parallel has already entered its backend, including a possible serial
    # fallback. A process backend can change width again during dispatch.
    # Prepare its mapped inputs without consuming that decision in advance.
    if getattr(backend, "supports_sharedmem", False):
        return X, y, False
    X_base = _backing_memmap(X)
    copy_X = _needs_snapshot(X, X_base)
    transpose = False
    if X_base is not None and not copy_X and X.flags.c_contiguous != X.flags.f_contiguous:
        # joblib #1934 selects the backing map's order for contiguous views.
        file_is_fortran = X_base.ndim > 1 and X_base.flags.f_contiguous
        transpose = X.flags.f_contiguous != file_is_fortran
    if y.dtype.kind == "O" and _needs_caller_signs(y):
        y = None
    elif _needs_snapshot(y, _backing_memmap(y)):
        # An owning object array sends values instead of mapped pointers.
        y = np.array(y, copy=True, order="K")
    if copy_X:
        X = np.array(X, copy=True, order="K")
    return X.T if transpose else X, y, transpose


_VALUE_LABEL_TYPES = frozenset(id(kind) for kind in (
    type(None), bool, int, float, complex, str, bytes, np.bool_, np.datetime64, np.timedelta64,
    *(np.dtype(code).type for code in np.typecodes['AllInteger'] + np.typecodes['AllFloat']),
))


def _needs_caller_signs(y):
    # Targets and pair metadata can travel under separate pickle memos.
    # Only native value comparisons can be repeated independently there.
    # The usual object-string path needs just the first identity check.
    return any(type(label) is not str and id(type(label)) not in _VALUE_LABEL_TYPES for label in y)


@contextmanager
def _fit_worker_context(sklearn_config, numpy_errors, policy, same_process):
    warning_scope = nullcontext(True)
    if isinstance(policy, bytes) and not same_process:
        warning_scope = process_warning_policy(policy)
    elif isinstance(policy, tuple) and same_process:
        warning_scope = thread_warning_policy(policy)
    with warning_scope as ready, config_context(**sklearn_config), np.errstate(call=None, **numpy_errors):
        yield ready


class _WorkerPairFailure(Exception):
    """Return a failed encoded task's position and original exception."""

    def __str__(self):
        return f"Binary fit failed at pair position {self.args[0]}."


def _add_fit_pair_context(error, pair):
    if isinstance(error, IneligibleSelectionError):
        kind = IneligibleSubsetError if isinstance(error, IneligibleSubsetError) else IneligibleSelectionError
        wrapped = kind(f"{_pair_context(pair)}: {error}")
        try:
            copy_failure_context(error, wrapped)
        except Exception:
            pass
        raise wrapped from error
    error.add_note(f"While fitting {_pair_context(pair)}.")


def _fit_pair(estimator, X, y, indices, pair, transpose=False, *, encoded=False, worker_config=None):
    """Materialize only the pair being fitted in the current worker."""
    try:
        # Joblib can execute a task on the caller. Preserve its normal serial
        # side effects and leave process-wide warning filters alone in threads.
        scope = nullcontext(True)
        if worker_config is not None:
            worker = _fit_caller()
            caller, config, errors, policy = worker_config
            if caller != worker:
                scope = _fit_worker_context(config, errors, policy, caller[:2] == worker[:2])
        with scope as ready:
            if not ready:
                return None
            if transpose:
                X = X.T
            model = clone(estimator)
            pair_y = y if encoded else np.where(_class_mask(y[indices], pair[0]), 1, -1)
            terminal = _pair_ensemble(model)
            with (defer_pair_warning(terminal) if terminal is not None else nullcontext()):
                model.fit(X[indices], pair_y)
            return model
    except Exception as exc:
        if encoded and type(pair) is int:
            raise _WorkerPairFailure(pair, exc) from exc
        _add_fit_pair_context(exc, pair)
        raise


_CONTEXT_MANAGER_WRAPPER = _fit_worker_context.__code__


def _stock_pool_class(kind):
    # Application hooks can observe the selected backend object or signed
    # request, including when installed before this module was imported.
    if getattr_static(kind, "_pool", None) is not None:
        return False
    for cls in kind.__mro__[:-1]:
        for name, method in vars(cls).items():
            if name in ("__dict__", "__weakref__"):
                continue
            if type(method) in (classmethod, staticmethod):
                method = method.__func__
            elif type(method) is property:
                method = method.fget
            if type(method) is not FunctionType:
                if callable(method) or hasattr(type(method), "__get__"):
                    return False
                continue
            if method.__code__ is _CONTEXT_MANAGER_WRAPPER:
                method = method.__closure__[0].cell_contents
            if (type(method) is not FunctionType or method.__globals__ is not vars(_parallel_backends)
                    or method.__code__.co_qualname != f"{cls.__qualname__}.{name}"):
                return False
    return True


def _pair_parallel(n_jobs, pair_count):
    parallel = Parallel(n_jobs=n_jobs, pre_dispatch="n_jobs", batch_size=1)
    # A width of one moves a sole pair onto the caller and changes its nested
    # joblib context. Two is the smallest pool that keeps it on a worker.
    limit = max(2, pair_count)
    if 0 < parallel.n_jobs <= limit:
        return parallel
    backend = getattr(parallel, "_backend", None)
    # Only replace a pristine standard thread backend. A configured instance
    # can own another Parallel's pool, and an instance can install custom hooks.
    if (type(backend) is not ThreadingBackend
            or vars(backend).keys() != {"nesting_level", "inner_max_num_threads", "backend_kwargs"}
            or backend.inner_max_num_threads is not None or backend.backend_kwargs
            or not _stock_pool_class(ThreadingBackend)):
        return parallel
    if parallel.n_jobs < 0:
        # Parallel has already inherited the context's request. Resolve its
        # offset before joblib can query an unavailable affinity provider.
        width = min(limit, max(1, available_worker_cpus() + 1 + parallel.n_jobs))
    elif backend.effective_n_jobs(parallel.n_jobs) > limit:
        width = limit
    else:
        return parallel
    # Keep one backend selection and preserve the enclosing context for the
    # next fit, which may have a different available CPU count.
    parallel._backend = ThreadingBackend(nesting_level=backend.nesting_level)
    parallel.n_jobs = width
    return parallel


def _skip_unused_process_pool(parallel):
    """Avoid creating an idle multiprocessing pool for caller-only warning rules."""
    backend = getattr(parallel, "_backend", None)
    if type(backend) is not MultiprocessingBackend or parallel.n_jobs in (0, 1):
        return False
    # Configured pools, instance hooks, initializers and nested fallbacks
    # must go through joblib's normal configuration and cleanup.
    if (vars(backend).keys() - {"nesting_level", "inner_max_num_threads", "backend_kwargs",
                                "_effective_batch_size", "_smoothed_batch_duration", "_pool", "parallel"}
            or getattr_static(backend, "_pool", None) is not None
            or not _stock_pool_class(MultiprocessingBackend)
            or backend.nesting_level != 0 or backend.inner_max_num_threads is not None
            or backend.backend_kwargs or current_thread() is not main_thread()
            or parent_process() is not None or current_process().daemon):
        return False
    owner = getattr(backend, "parallel", None)
    if owner is not None and (type(owner) is not Parallel or owner._managed_backend or owner._running):
        return False
    # Parallel has resolved its context and parsed max_nbytes. The pool
    # itself still interprets temp_folder and converts verbose to an integer.
    options = parallel._backend_kwargs
    if (options.keys() - {"context", "max_nbytes", "mmap_mode", "prefer", "require", "temp_folder", "verbose"}
            or options.get("temp_folder") is not None or environ.get("JOBLIB_TEMP_FOLDER")
            or type(options.get("verbose")) is not int
            or (options.get("max_nbytes") is not None
                and (type(options["max_nbytes"]) is not int or options["max_nbytes"] < 0))
            or (options.get("mmap_mode") is not None
                and (type(options["mmap_mode"]) is not str or options["mmap_mode"] not in ("r", "r+", "w+", "c")))
            or options.get("prefer") is not None or options.get("require") is not None):
        return False
    rules = effective_filters()
    if type(rules) is not list or not caller_only_filters(rules):
        return False
    return parallel.n_jobs > 1 or backend.effective_n_jobs(parallel.n_jobs) > 1


def _fit_pairs(estimator, X, y, indices, pairs, n_jobs):
    numpy_errors = np.geterr()
    # A callback or log object can carry caller-local state, even when a
    # custom learner first activates it during fit. Keep printed events in order.
    if np.geterrcall() is not None or "print" in numpy_errors.values():
        return [_fit_pair(estimator, X, y, rows, pair) for rows, pair in zip(indices, pairs)]

    parallel = _pair_parallel(n_jobs, len(pairs))
    if _skip_unused_process_pool(parallel):
        return [_fit_pair(estimator, X, y, rows, pair) for rows, pair in zip(indices, pairs)]
    with parallel:
        # Backend configuration may redirect a custom pool to another backend.
        # joblib exposes the selected backend on the initialized Parallel object.
        backend = getattr(parallel, "_backend", None)
        can_dispatch, policy = pair_warning_policy(backend, parallel.n_jobs)
        if not can_dispatch:
            return [_fit_pair(estimator, X, y, rows, pair) for rows, pair in zip(indices, pairs)]
        worker_X, worker_y, transpose = _pair_worker_inputs(X, y, backend)
        worker_config = _fit_caller(), get_config(), numpy_errors, policy
        # A separate target pickle can alter boxed NumPy text or separate a
        # custom object from its class representative. Compare the original
        # rows on the caller before joblib consumes tasks on its dispatch thread.
        if worker_y is None:
            tasks = []
            for position, (rows, pair) in enumerate(zip(indices, pairs)):
                try:
                    signs = np.where(_class_mask(y[rows], pair[0]), 1, -1)
                except Exception as exc:
                    exc.add_note(f"While fitting {_pair_context(pair)}.")
                    raise
                # The worker needs only the signs. Leave even failure-only
                # formatting of the original representatives on the caller.
                tasks.append(delayed(_fit_pair)(estimator, worker_X, signs, rows, position,
                                                transpose, encoded=True, worker_config=worker_config))
        else:
            tasks = (delayed(_fit_pair)(estimator, worker_X, worker_y, rows, pair, transpose,
                                        worker_config=worker_config) for rows, pair in zip(indices, pairs))
        try:
            models = parallel(tasks)
        except _WorkerPairFailure as failure:
            position, error = failure.args
            # loky preserves the remote traceback as the transport exception's
            # cause. An inline backend already has the original exception.
            if failure.__cause__ is not error and failure.__cause__ is not None:
                error.__cause__ = failure.__cause__
            _add_fit_pair_context(error, pairs[position])
            raise error from error.__cause__
    if isinstance(policy, bytes):
        for position, model in enumerate(models):
            if model is None:
                models[position] = _fit_pair(estimator, X, y, indices[position], pairs[position])
    return models


class OvOClassifier(_FeatureScoreMixin, ExactLabelClassifierMixin, BaseEstimator):
    """Fit one binary estimator per class pair and predict by maximum wins.

    This implements the multiclass extension in Chang Cheng's dissertation:
    fit K * (K - 1) / 2 independent binary classifiers, give each pair one vote,
    and predict the class receiving the most votes. Ties choose the first class
    in sorted ``classes_`` order.
    Decision-score magnitudes do not change this voting rule.

    Parameters
    ----------
    estimator : estimator object
        Binary classifier with ``fit`` and ``predict``. Use an
        ``EnsembleKernelDWD`` instance for ensemble kernel DWD, or an
        ``EnsembleKernelSVM`` instance for the ensemble SVM comparator. A fresh clone
        is fitted for every pair with the first original class encoded as +1
        and the second as -1. In particular, an exactly zero DWD margin votes
        for the second original class.
    n_jobs : nonzero int or None, default=1
        Number of pair-fitting workers, using joblib's usual convention.
        None means one worker unless a joblib parallel context overrides it;
        -1 requests all available workers. With a fresh standard joblib
        threading backend, negative requests use the available CPU count
        from process affinity and joblib limits. The pool uses at most the
        larger of two workers and the number of class pairs. A single pair can then run on a
        worker when parallel fitting was requested. Keep this at 1 when
        parallelizing outer cross-validation to avoid multiplying concurrent kernel fits. Pair
        matrices are created within their worker, with at most one queued
        pair per worker. Workers inherit the caller's NumPy error modes.
        An installed NumPy error handler or a NumPy print mode keeps pair
        fitting on the caller's thread. Standard process workers apply the
        caller's Python warning filters and default action to each pair. Warning
        output and repeat suppression stay local to the worker fit. The caller
        fits pairs whose warning policy cannot be transported or whose backend
        cannot guarantee isolated process tasks.
    prediction_batch_size : positive int, default=1024
        Maximum number of query rows passed to a binary classifier at once.
        Each active prediction worker stores this many rows by K classes at
        most. The wrapper never constructs an n_samples by n_pairs matrix.
    prediction_jobs : positive int, default=1
        Maximum pair-prediction threads per call. The default votes in pair
        order on the caller's thread. Larger values can distribute whole
        fitted dense Gaussian DWD pairs across threads when the caller has
        configured its native libraries for one thread each. Eligibility is
        checked at prediction time. Custom, legacy and nested calls use the
        serial path. With two classes, a wrapper that permits at least two
        workers can let an eligible binary child set to two score its own
        substantial batches. Each child receives the same
        query batches in either mode.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted original class labels, with their original dtype.
    estimators_ : list of length n_classes * (n_classes - 1) / 2
        Fitted binary classifiers in lexicographic class-pair order.
    pairs_ : tuple of label pairs
        Original labels corresponding to each fitted binary classifier.
    class_pair_indices_ : ndarray of shape (n_pairs, 2)
        Positions in ``classes_`` corresponding to ``pairs_``.
    pair_indices_ : tuple of integer ndarrays
        Training-row positions used for each binary fit, relative to the
        input supplied to this estimator. A child's subset/selection indices
        are relative to its pair; index this array to recover original rows.
    n_features_in_ : int
        Number of input features seen during fit.
    feature_names_in_ : ndarray, when input has all-string feature names
        Feature names seen during fit.

    Notes
    -----
    All pairs clone the same parameter configuration, including its random
    state. No cross-validation is performed here. Use a preprocessing Pipeline
    and external GridSearchCV to select one shared configuration across all
    pairs, with nested parameter names such as ``estimator__lambd`` for DWD
    or ``estimator__C`` for SVM.

    A numeric kernel gamma is shared across pairs. Both ``EnsembleKernelDWD``
    and ``EnsembleKernelSVM`` resolve gamma='scale' from each pair's input
    separately, before sampling their base learners. Use numeric gamma for an
    identical coefficient across all pairwise classifiers. The wrapper leaves
    each binary estimator's objective, intercept handling, selection rule and
    stopping policy unchanged. DWD uses absolute consensus scores and its MM
    controls; SVM uses signed-margin selection and native SVC controls.
    When the pair estimator is ``EnsembleKernelDWD``, directly or as the final
    step of a scikit-learn ``Pipeline``, one solver warning covers all affected
    pairs. Each fitted pair in ``estimators_`` retains its diagnostics.

    Inputs are dense, finite feature rows converted to float64. Precomputed
    kernels are not supported because rows are selected for each pair.
    Failed fits propagate their errors, with pair context, and leave this
    estimator unfitted; no fallback classifier is substituted.
    """

    # Older fitted instances predate this option and use the historical default.
    prediction_jobs = 1

    def __getstate__(self):
        state = super().__getstate__()
        pairs = state.get("pairs_")
        classes = state.get("classes_")
        if (type(pairs) is tuple and pairs and issubclass(type(classes), np.ndarray)
                and (type(pairs[0]) is _FittedPair or type(classes) is not np.ndarray)):
            raw = np.ndarray.view(classes, np.ndarray)
            if raw.ndim == 1 and raw.dtype.kind == "O":
                # Use a verified ordinary NumPy allocation before inspecting
                # class identities. A caller can replace the fitted array.
                owner = raw
                while issubclass(type(owner), np.ndarray) and (base := np.ndarray.base.__get__(owner)) is not None:
                    owner = base
                if issubclass(type(owner), np.ndarray) and np.ndarray.flags.__get__(owner).owndata:
                    if type(classes) is np.ndarray:
                        classes = preserve_class_labels(classes)
                    state = dict(state, classes_=classes, pairs_=_SavedPairRows(raw, pairs))
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        classes = vars(self).get("classes_")
        pairs = vars(self).get("pairs_")
        if type(pairs) is _SavedPairRows:
            self.pairs_ = pairs.restore(classes)
        if type(classes) is np.ndarray and classes.dtype.kind == 'O':
            protected = preserve_class_labels(classes)
            if protected is not classes:
                self.classes_ = protected
                if type(pairs) is tuple:
                    self.pairs_ = tuple(_FittedPair(p) if type(p) is tuple and len(p) == 2 else p
                                        for p in pairs)

    def __init__(self, estimator, n_jobs=1, prediction_batch_size=1024, *, prediction_jobs=1):
        self.estimator = estimator
        self.n_jobs = n_jobs
        self.prediction_batch_size = prediction_batch_size
        self.prediction_jobs = prediction_jobs

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        tags.input_tags.sparse = False
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "estimators_")

    def _clear_fit(self):
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)

    def _validate_options(self):
        if (self.n_jobs is not None
                and (isinstance(self.n_jobs, (bool, np.bool_))
                     or not isinstance(self.n_jobs, Integral) or self.n_jobs == 0)):
            raise ValueError("n_jobs must be a nonzero integer or None.")
        _positive_integer(self.prediction_batch_size, "prediction_batch_size")
        _positive_integer(self.prediction_jobs, "prediction_jobs")
        if not all(callable(getattr(self.estimator, name, None))
                   for name in ("fit", "predict")):
            raise TypeError("estimator must provide callable fit and predict methods.")
        if get_tags(self.estimator).input_tags.pairwise:
            raise ValueError("OvOClassifier does not support precomputed kernels.")

    def fit(self, X, y):
        """Fit a fresh binary estimator for every observed class pair."""
        return self._fit(X, y)

    def _fit(self, X, y, *, pair_dispatch=None):
        """Fit with an explicit internal dispatcher, preserving pair semantics."""
        self._clear_fit()
        try:
            self._validate_options()
            X, y = _validate_training_data(self, X, y)
            label_dtype = y.dtype
            y = comparison_labels(y)
            classes = np.unique(y)
            if label_dtype.kind == "T":
                classes = classes.astype(label_dtype)
            if len(classes) < 2:
                raise ValueError("OvOClassifier requires at least 2 classes; got 1 class.")
            class_pairs = np.asarray(list(combinations(range(len(classes)), 2)),
                                     dtype=np.intp)
            pairs = tuple((classes[first], classes[second])
                          for first, second in class_pairs)
            indices = _pair_training_rows(y, classes, pairs)
            if pair_dispatch is None:
                models = _fit_pairs(self.estimator, X, y, indices, pairs, self.n_jobs)
            else:
                models = pair_dispatch(self.estimator, X, y, indices, pairs)
            self.classes_ = preserve_class_labels(classes)
            self.pairs_ = pairs if self.classes_ is classes else tuple(map(_FittedPair, pairs))
            self.class_pair_indices_ = class_pairs
            self.pair_indices_ = indices
            self.estimators_ = models
            ensembles = [terminal for model in models if (terminal := _pair_ensemble(model)) is not None]
            if ensembles:
                warn_for_ensemble_fits(ensembles, pairwise=True)
            return self
        except BaseException:
            self._clear_fit()
            raise

    def _prediction_data(self, X):
        check_is_fitted(self)
        _positive_integer(self.prediction_batch_size, "prediction_batch_size")
        _positive_integer(self.prediction_jobs, "prediction_jobs")
        _reject_complex(X, "Features")
        if type(X) is not np.ndarray:
            X = normalize_feature_frame(X)
        return validate_data(self, X, reset=False, accept_sparse=False, dtype=np.float64)

    def _batch_votes(self, X):
        return self._group_votes(X, None)

    def _group_votes(self, X, group, *, child_limit=None):
        votes = np.zeros((len(X), len(self.classes_)), dtype=np.int64)
        rows = np.arange(len(X))
        models, pairs, indices = self.estimators_, self.pairs_, self.class_pair_indices_
        if group is not None:
            models, pairs, indices = models[group], pairs[group], indices[group]
        for model, pair, (first, second) in zip(models, pairs, indices):
            try:
                if (child_limit is not None and (type(models) is tuple or type(models) is list)
                        and len(models) == 1):
                    predict = model.predict
                    predictions = np.asarray(predict(X, prediction_jobs=child_limit)
                                             if can_delegate_pair(model, predict, X) else predict(X))
                else:
                    predictions = np.asarray(model.predict(X))
                signed = predictions.dtype.kind == "i"
                if not signed:
                    _reject_complex(predictions, "Binary predicted labels")
                if predictions.shape != (len(X),):
                    raise ValueError("A binary estimator must predict one label per row.")
                if signed:
                    positive = predictions == 1
                    negative = predictions == -1
                    if (positive | negative).all():
                        votes[:, first] += positive
                        votes[:, second] += negative
                        continue
                else:
                    if np.isin(predictions, (-1, 1)).all():
                        winners = np.where(predictions == 1, first, second)
                        votes[rows, winners] += 1
                        continue
                raise ValueError("A binary estimator must predict labels -1 or +1.")
            except Exception as exc:
                exc.add_note(f"While predicting {_pair_context(pair)}.")
                raise
        return votes

    def vote_counts(self, X):
        """Return integer pairwise win counts in sorted ``classes_`` order.

        The result has shape (n_samples, n_classes). Each row sums to the
        number of fitted class pairs. Counts are votes, not probabilities.
        """
        return _ovo_prediction(self, X, counts=True)

    def predict(self, X):
        """Predict by maximum wins; exact vote ties choose the smallest class."""
        return _ovo_prediction(self, X, counts=False)

    _schema_checked_predict = predict

    def _fill_predictions(self, X, result, *, counts, batch_votes=None, select=None):
        starts = range(0, len(X), self.prediction_batch_size)
        for start in starts:
            stop = min(start + starts.step, len(X))
            votes = (self._batch_votes if batch_votes is None else batch_votes)(X[start:stop])
            if select is None:
                result[start:stop] = votes if counts else self.classes_[np.argmax(votes, axis=1)]
            else:
                result[start:stop] = self.classes_[select(votes)]


_OVO_FIELDS = frozenset(("estimators_", "pairs_", "classes_", "class_pair_indices_",
                         "prediction_batch_size"))
_PLAIN_JOB_TYPES = (int, np.int8, np.int16, np.int32, np.int64, np.longlong,
                    np.uint8, np.uint16, np.uint32, np.uint64, np.ulonglong)


def _stock_voting(model):
    return (type(model) is OvOClassifier
            and getattr_static(OvOClassifier, "__getattr__", None) is None
            and getattr_static(OvOClassifier, "__getattribute__") is object.__getattribute__
            and all(_OVO_FIELDS.isdisjoint(vars(base)) for base in OvOClassifier.__mro__)
            and type(getattr_static(OvOClassifier, "prediction_jobs", None)) is int
            and _original_methods(model, _OVO_VOTING))


def _permits_two(model):
    jobs = getattr_static(model, "prediction_jobs", 1)
    return any(type(jobs) is t for t in _PLAIN_JOB_TYPES) and int(jobs) >= 2


def _sole_work(model, child, X):
    outer = getattr_static(model, "prediction_batch_size", None)
    return (any(type(outer) is t for t in (int, np.int32, np.int64))
            and type(X) is np.ndarray and X.ndim == 2
            and substantial_child_batches(child, min(len(X), int(outer)), X.shape[1]))


def _plain_vote_batches(model, X, result, counts):
    size = getattr_static(model, "prediction_batch_size", None)
    classes = getattr_static(model, "classes_", None)
    return (type(X) is np.ndarray and X.ndim == 2 and X.dtype == np.float64
            and type(result) is np.ndarray and not result.dtype.hasobject
            and type(classes) is np.ndarray and result.dtype == (np.int64 if counts else classes.dtype)
            and any(type(size) is t for t in _PLAIN_JOB_TYPES) and int(size) > 0
            and _permits_two(model))


def _caller_monitored():
    monitor = getattr(sys, "monitoring", None)
    return (sys.getprofile() is not None or sys.gettrace() is not None
            or (monitor is not None and any(monitor.get_tool(i) is not None for i in range(6))))


def _predict_multiple_batches(model, X, result, *, counts):
    initial_jobs = int(getattr_static(model, "prediction_jobs"))
    observed = _caller_monitored()
    with ExitStack() as pool:
        shared = None if observed else pool.enter_context(prediction_batches(model, True, X))
        if not observed and shared is None:
            model._fill_predictions(X, result, counts=counts)
            return

        def check_monitor():
            nonlocal observed, shared
            if not observed and _caller_monitored():
                pool.close()
                shared = None
                observed = True
            return observed

        def live_votes(batch):
            if check_monitor():
                # A caller hook can replace a child or change the numerical
                # runtime between batches. New workers inherit the current
                # floating-point environment and join before class selection.
                if (_stock_voting(model) and _plain_vote_batches(model, X, result, counts)
                        and int(getattr_static(model, "prediction_jobs")) <= initial_jobs):
                    with prediction_batches(model, True, X) as current:
                        if current is not None:
                            return current(batch)
            elif shared is not None:
                return shared(batch)
            return model._batch_votes(batch)

        def choose(votes):
            nonlocal shared
            module = np
            if check_monitor() or shared is None:
                return module.argmax(votes, axis=1)
            bound = vars(module).get("argmax") if type(module) is ModuleType else None
            reduce = module.argmax
            if bound is not reduce or not _ordinary_selection(reduce, votes):
                pool.close()
                shared = None
            return reduce(votes, axis=1)

        model._fill_predictions(X, result, counts=counts, batch_votes=live_votes,
                                select=None if counts else choose)


def _ovo_prediction(model, X, *, counts):
    nested = dwd_prediction.single_worker_prediction_active()
    with dwd_prediction.single_worker_prediction(delegate=not nested) as child_limit:
        X = model._prediction_data(X)
        result = (np.empty((len(X), len(model.classes_)), dtype=np.int64) if counts
                  else np.empty_like(model.classes_, shape=len(X)))
        stock = not nested and model.prediction_jobs != 1 and type(model) is OvOClassifier
        models = getattr_static(model, "estimators_", None) if stock else None
        if (type(models) is list or type(models) is tuple) and len(models) == 1 and _permits_two(model):
            if _sole_work(model, models[0], X) and child_limit is not None and _stock_voting(model):
                def sole_votes(batch):
                    if _stock_voting(model) and _permits_two(model):
                        return model._group_votes(batch, None, child_limit=child_limit)
                    return model._batch_votes(batch)

                model._fill_predictions(X, result, counts=counts, batch_votes=sole_votes)
            else:
                model._fill_predictions(X, result, counts=counts)
            return result
        stock = stock and _stock_voting(model) and _plain_vote_batches(model, X, result, counts)
        if (stock and (type(models) is list or type(models) is tuple) and len(models) > 1
                and len(X) > int(getattr_static(model, "prediction_batch_size"))):
            _predict_multiple_batches(model, X, result, counts=counts)
            return result
        with prediction_batches(model, stock, X) as batch_votes:
            if batch_votes is None:
                model._fill_predictions(X, result, counts=counts)
            else:
                model._fill_predictions(X, result, counts=counts, batch_votes=batch_votes)
        return result


_OVO_VOTING = _originals(OvOClassifier, (
    "predict", "vote_counts", "_batch_votes", "_group_votes", "_fill_predictions",
    "_prediction_data",
))
