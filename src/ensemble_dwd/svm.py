"""Binary ensemble SVM with signed-margin selection and a final SVC refit."""

from copy import deepcopy
from inspect import getattr_static
from numbers import Integral
from os import PathLike
from types import FunctionType, MethodType
import sys
import warnings

import numpy as np
from sklearn import base as sklearn_base
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted, validate_data

from dwd.labels import ExactLabelClassifierMixin, comparison_labels, preserve_class_labels

from dwd.preprocessing import normalize_feature_frame

from ._cache import _CacheIdentityError, _cached_base_stage, _runtime_provenance, _RuntimeVerifier
from ._failure_context import attach_failure_context, failure_context_scope, uses_implementation
from ._validation import (_FeatureScoreMixin, _reject_complex, _same_classes,
                          _validate_training_data)
from .estimator import (
    IneligibleSelectionError,
    _finite_real,
    _fraction,
    _fraction_rows,
    _overflow_safe_consensus,
    _positive_integer,
    _private_random_state,
    _sample_subsets,
    _SAMPLING_SCHEME,
)

_SVC_TYPE = SVC


def _sklearn_svc_method(name, function):
    """Recognize the sklearn implementation even if a hook preceded this import."""
    if type(function) is not FunctionType:
        return False
    # sklearn decorates fit with _fit_context. An application wrapper can
    # copy __wrapped__ and __module__ while still executing its own code.
    if name == "fit" and function.__globals__ is vars(sklearn_base):
        if function.__code__.co_qualname != "_fit_context.<locals>.decorator.<locals>.wrapper":
            return False
        function = next((cell.cell_contents for key, cell in
                         zip(function.__code__.co_freevars, function.__closure__ or ())
                         if key == "fit_method"), None)
        if type(function) is not FunctionType:
            return False
    for owner in _SVC_TYPE.__mro__:
        if name in vars(owner):
            module = sys.modules.get(owner.__module__)
            return (module is not None and owner.__module__.startswith("sklearn.svm.")
                    and function.__globals__ is vars(module)
                    and function.__code__.co_qualname == f"{owner.__qualname__}.{name}")
    return False


def _batched_scores(model, X, batch_size):
    """Read one finite binary SVC decision value per feature row."""
    size = len(X) if batch_size is None else _positive_integer(
        batch_size, "prediction_batch_size")
    scores = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), size):
        stop = min(start + size, len(X))
        values = model.decision_function(X[start:stop])
        _reject_complex(values, "SVC decision values")
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (stop - start,) or not np.isfinite(values).all():
            raise FloatingPointError("SVC must return one finite decision value per observation.")
        scores[start:stop] = values
    return scores


def _unsigned_table_error(error, isin, values, classes):
    if (type(error) not in (TypeError, OverflowError) or type(values) is not np.ndarray
            or values.dtype.kind != "u"
            or type(classes) is not np.ndarray or classes.shape != (2,)
            or classes.dtype.kind != "u" or min(map(int, classes)) <= sys.maxsize):
        return False
    # A callback can raise the same error. Recognize the table calculation
    # called directly by NumPy, with the original subtraction ufunc.
    call = error.__traceback__.tb_next
    table = call.tb_next if call is not None else None
    native = (sys.modules.get("numpy._core._multiarray_umath")
              or sys.modules.get("numpy.core._multiarray_umath"))
    if (type(isin).__module__ != "numpy" or getattr(isin, "__name__", None) != "isin"
            or native is None or np.subtract is not getattr(native, "subtract", None)
            or table is None or table.tb_next is not None
            or call.tb_frame.f_code is not getattr(getattr(isin, "__wrapped__", None), "__code__", None)
            or table.tb_frame.f_globals is not call.tb_frame.f_globals
            or table.tb_frame.f_code.co_name not in ("_in1d", "_isin")):
        return False
    frame = table.tb_frame
    if type(error) is OverflowError:
        # The early NumPy 2.0 table uses intp directly after computing this mask.
        return "out" not in frame.f_code.co_varnames and "basic_mask" in frame.f_locals
    # Later tables allocate the intp output, then pass the nonnative dtype
    # to subtract. Reducer and allocator errors occur before this point.
    return (not classes.dtype.isnative
            and len(error.args) == 1 and type(error.args[0]) is str
            and error.args[0].startswith("The `dtype` and `signature` arguments to ufuncs "
                                         "only select the general DType")
            and frame.f_locals.get("dtype") is classes.dtype and "out" in frame.f_locals)


def _svc_label_membership(isin, values, classes):
    try:
        return isin(values, classes)
    except (TypeError, OverflowError) as error:
        if not _unsigned_table_error(error, isin, values, classes):
            raise
    # Both operands are unsigned. Each comparison is exact even at UINT64_MAX.
    return (values == classes[0]) | (values == classes[1])


def _diagnostics(model):
    """Normalize the diagnostics of one fitted binary SVC."""
    return dict(n_iter=int(model.n_iter_[0]), fit_status=int(model.fit_status_),
                n_support=np.asarray(model.n_support_, dtype=int).copy())


class EnsembleKernelSVM(_FeatureScoreMixin, ExactLabelClassifierMixin, BaseEstimator):
    """Fit sampled SVCs, select near signed consensus margins, and refit.

    One uniform random permutation supplies ``M`` disjoint subsets, each with
    ``max(2, floor(theta * n))`` rows. Each subset must contain both classes;
    an ineligible draw raises without resampling. The base decision values on
    all supplied training
    rows are averaged without normalization. With labels encoded as -1 for
    ``classes_[0]`` and +1 for ``classes_[1]``, rows are ranked by
    ``abs(y_signed * consensus - 1)``. A fresh SVC is fitted on the first
    ``floor(sv_selection_ratio * n)`` ranked rows. Ties retain input order.

    Chang Cheng's comparator adapts the support-vector-identification idea of
    Mao et al. (2016), Fast Kernel SVM Training via Support Vector Identification.
    Its signed-margin ranking and final hinge-loss SVC with a free intercept
    match the practical comparator in dissertation Section 5.2.2. Section
    4.2.1 describes Mao's final squared-loss kernel-coefficient fit, which
    differs from this SVC refit. See docs/ensemble-svm.md for details.

    Parameters
    ----------
    M : int, default=5
        Number of base models. All base fits run sequentially.
        Each of the disjoint subsets must contain both classes.
    theta : float in (0, 1], default=0.1
        Fraction of supplied training rows in each base subset.
        M * max(2, floor(theta * n_samples)) must not exceed n_samples.
    sv_selection_ratio : float in (0, 1], default=0.3
        Fraction selected for the final fit. A selection with fewer than two
        rows or containing only one class raises ``IneligibleSelectionError``.
    C : float, default=1.0
        Positive native SVC penalty, shared by all base and final models.
        It is not divided by their sample sizes. In a mean hinge-loss
        objective the corresponding squared-norm coefficient is 1/(2*C*n).
    gamma : {"scale", "auto"} or positive float, default="scale"
        RBF/polynomial coefficient, resolved once from the complete supplied training
        fold and then shared numerically by all learners. ``"scale"``
        evaluates 1.0 / (n_features * variance) on the float64 training
        input, with variance = X.var(), or 1 for constant data.
        ``"auto"`` uses 1/n_features.
    kernel : {"rbf", "linear", "poly"}, default="rbf"
        Named positive-semidefinite kernel shared by every learner.
        Linear kernels ignore gamma, degree and coef0.
    degree : int, default=3
        Positive polynomial degree. Ignored by RBF and linear kernels.
    coef0 : float, default=0.0
        Nonnegative polynomial constant. Ignored by RBF and linear kernels.
    tol : float, default=1e-3
        Positive tolerance passed to every SVC optimizer.
    max_iter : int, default=-1
        Positive SVC iteration cap, or -1 for no cap. Nonconvergence retains
        SVC's warning behavior and is recorded in the fitted diagnostics.
    shrinking : bool, default=True
        Whether each SVC uses the shrinking heuristic.
    cache_size : float, default=1024.0
        Temporary kernel-cache capacity target in MiB for each active SVC fit.
        LIBSVM allocates entries as needed and frees them after fitting. Its
        metadata and minimum two-column cache prevent a strict byte cap. Concurrent
        fits each have this allowance; it is not a total-memory limit or an
        admission check. Separate from the reusable disk cache in ``cache_dir``.
    random_state : int, RandomState, or None, default=42
        Private subset RNG. An input RandomState is copied, not consumed.
        None uses a fresh RNG and bypasses the reusable disk cache.
    prediction_batch_size : int or None, default=None
        Maximum rows per decision or prediction call; None uses all rows in
        one native call. Also controls base scores during consensus formation.
        Named-kernel prediction does not form a full query-by-support Gram
        matrix, but noncontiguous inputs can require a contiguous copy.
        Revalidated at prediction time when changed after fitting.
    cache_dir : path-like or None, default=None
        Trusted private directory for checksummed base-stage results. Data,
        ordered subsets, parameters, and runtime identify entries. Changing
        only the selection ratio reuses the base stage but fits a new final
        model. Custom subclasses bypass caching. Failed computations are not
        cached; a successful base stage can survive a failed final refit.
        Reusing unconverged base models emits a ConvergenceWarning.
    store_base_estimators : bool, default=True
        Retain fitted base models in ``estimators_``; otherwise this is None.
        Consensus scores and diagnostics remain available in either case.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Ordered original labels; positive decision values refer to classes_[1].
    gamma_ : float
        Shared numeric RBF/polynomial coefficient; ignored for a linear kernel.
    subset_indices_ : list of M ndarrays
        Ordered training-row indices used by the base models.
    selected_indices_ : ndarray
        Ordered training-row indices used by the final SVC.
    consensus_scores_, selection_distances_ : ndarrays of shape (n_samples,)
        Raw mean base scores and their signed-margin selection distances.
    estimators_ : list or None
        Retained fitted base SVCs, according to store_base_estimators.
    final_estimator_ : SVC
        Fitted final classifier. Predictions use its native tie convention.
    base_diagnostics_ : list of dict
        Iteration counts, fit statuses and support counts from the original
        base fits, retained in lean storage mode and on a cache hit.
    n_iter_, fit_status_, converged_, support_counts_ : ndarrays of shape (M+1,)
        Base diagnostics followed by the final model; status zero indicates
        convergence and support_counts_ gives the total support-vector count.
    n_support_ : ndarray of shape (M+1, 2)
        Support-vector counts by ordered class for each base and final model.
    cache_hit_, cache_key_, cache_status_
        Reusable base-stage cache diagnostics.

    Notes
    -----
    This estimator performs no internal cross-validation or probability
    calibration. Put preprocessing and the complete ensemble in a Pipeline
    and tune it externally with GridSearchCV. Prefer parallel outer CV with
    sequential base fits; avoid multiplying outer workers by OvO pair workers.
    ``OvOClassifier(EnsembleKernelSVM(...))`` provides multiclass support.
    """

    def __init__(self, M=5, theta=0.1, sv_selection_ratio=0.3, C=1.0,
                 gamma="scale", kernel="rbf", tol=1e-3, max_iter=-1,
                 shrinking=True, cache_size=1024.0, random_state=42,
                 prediction_batch_size=None, cache_dir=None,
                 store_base_estimators=True, degree=3, coef0=0.0):
        self.M = M
        self.theta = theta
        self.sv_selection_ratio = sv_selection_ratio
        self.C = C
        self.gamma = gamma
        self.kernel = kernel
        self.tol = tol
        self.max_iter = max_iter
        self.shrinking = shrinking
        self.cache_size = cache_size
        self.random_state = random_state
        self.prediction_batch_size = prediction_batch_size
        self.cache_dir = cache_dir
        self.store_base_estimators = store_base_estimators
        self.degree = degree
        self.coef0 = coef0

    def __setstate__(self, state):
        super().__setstate__(state)
        # Older public models supported only RBF and did not store these options.
        if not hasattr(self, "degree"):
            self.degree = 3
        if not hasattr(self, "coef0"):
            self.coef0 = 0.0
        classes = vars(self).get("classes_")
        if type(classes) is np.ndarray and classes.dtype.kind == 'O':
            self.classes_ = preserve_class_labels(classes)
            if self.classes_ is not classes:
                self._protect_svc_labels(vars(self).get("final_estimator_"))
                for learner in vars(self).get("estimators_") or ():
                    self._protect_svc_labels(learner)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        tags.input_tags.sparse = False
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "final_estimator_")

    def _clear_fit(self):
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)

    def _validate_options(self):
        _positive_integer(self.M, "M")
        _fraction(self.theta, "theta")
        _fraction(self.sv_selection_ratio, "sv_selection_ratio")
        _finite_real(self.C, "C")
        _finite_real(self.tol, "tol")
        _finite_real(self.cache_size, "cache_size")
        if not isinstance(self.kernel, str) or self.kernel not in ("rbf", "linear", "poly"):
            raise ValueError("kernel must be 'rbf', 'linear', or 'poly'.")
        _positive_integer(self.degree, "degree")
        _finite_real(self.coef0, "coef0", allow_zero=True)
        if isinstance(self.gamma, str):
            if self.gamma not in ("scale", "auto"):
                raise ValueError("gamma must be 'scale', 'auto', or a finite positive number.")
        else:
            _finite_real(self.gamma, "gamma")
        if (isinstance(self.max_iter, (bool, np.bool_))
                or not isinstance(self.max_iter, Integral)
                or (self.max_iter != -1 and self.max_iter < 1)):
            raise ValueError("max_iter must be a positive integer or -1.")
        if not isinstance(self.shrinking, (bool, np.bool_)):
            raise TypeError("shrinking must be boolean.")
        if self.prediction_batch_size is not None:
            _positive_integer(self.prediction_batch_size, "prediction_batch_size")
        if self.cache_dir is not None and not isinstance(self.cache_dir, (str, PathLike)):
            raise TypeError("cache_dir must be a directory path or None.")
        if not isinstance(self.store_base_estimators, (bool, np.bool_)):
            raise TypeError("store_base_estimators must be boolean.")

    def _resolve_gamma(self, X):
        if self.kernel == "linear":
            return 1.0  # SVC ignores gamma for the linear kernel.
        if isinstance(self.gamma, str):
            if self.gamma == "auto":
                return 1.0 / X.shape[1]
            with np.errstate(over="ignore", invalid="ignore"):
                variance = float(X.var())
            if not np.isfinite(variance) or (variance == 0 and X.min() != X.max()):
                raise ValueError("Feature variance is outside float64 range; rescale X or specify gamma.")
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                gamma = 1.0 / (X.shape[1] * variance) if variance != 0 else 1.0
            if not np.isfinite(gamma) or gamma <= 0:
                raise ValueError("Scaled gamma is outside float64 range; rescale X or specify gamma.")
            return gamma
        return float(self.gamma)

    def _make_estimator(self, gamma):
        return SVC(C=self.C, gamma=gamma, kernel=self.kernel,
                   degree=self.degree, coef0=self.coef0, tol=self.tol,
                   max_iter=self.max_iter, shrinking=self.shrinking,
                   cache_size=self.cache_size, random_state=0)

    @staticmethod
    def _protect_svc_labels(model):
        # sklearn's SVC predicts by indexing its own fitted classes. Retain
        # those observed labels, including for separately returned learners.
        if type(model) is SVC and type(model.classes_) is np.ndarray and model.classes_.dtype.kind == 'O':
            model.classes_ = preserve_class_labels(model.classes_)
        return model

    def _fit_svc(self, model, X, y, classes):
        fit = model.fit
        numeric_ids = (classes.dtype.kind == "f" or
                       classes.dtype.kind == "O" and all(type(label) is int for label in classes))
        if (numeric_ids
                and (int(classes[0]) < np.iinfo(int).min or int(classes[-1]) > np.iinfo(int).max)
                and type(model) is _SVC_TYPE and _SVC_TYPE.__module__.startswith("sklearn.svm.")
                and type(fit) is MethodType and fit.__self__ is model
                and _sklearn_svc_method("fit", fit.__func__)
                and _sklearn_svc_method("_validate_targets", getattr_static(model, "_validate_targets", None))
                and (model.class_weight is None or
                     type(model.class_weight) is str and model.class_weight == "balanced")):
            # Stock SVC fits libsvm on sorted class indices. Supply those
            # indices directly when sklearn cannot validate the original IDs.
            original, codes = np.unique(y, return_inverse=True)
            fitted = fit(X, codes)
            fitted.classes_ = original[fitted.classes_]
        else:
            fitted = fit(X, y)
        return self._protect_svc_labels(fitted)

    def fit(self, X, y):
        """Fit using only the supplied training rows; clear state on failure."""
        self._clear_fit()
        with failure_context_scope():
            try:
                return self._fit(X, y)
            except BaseException:
                self._clear_fit()
                raise

    def _base_stage(self, X, y, classes, subsets, gamma):
        context = dict(family="ensemble_svm", stage="base_setup", base_position=None,
                       base_fit_calls_completed=0, base_score_calls_completed=0,
                       cached_base_learners=0, final_fit_calls_completed=0,
                       base_work_source="current")
        indices = None
        try:
            models = []
            records = []
            score_sum = np.zeros(len(y), dtype=np.float64)
            for position, indices in enumerate(subsets, 1):
                context.update(stage="base_fit", base_position=position)
                model = self._fit_svc(self._make_estimator(gamma), X[indices], y[indices], classes)
                context["base_fit_calls_completed"] += 1
                context["stage"] = "base_validation"
                if not _same_classes(model.classes_, classes):
                    raise ValueError("All SVC learners must use the same ordered binary labels.")
                context["stage"] = "base_scoring"
                with np.errstate(over="ignore", invalid="ignore"):
                    scores = _batched_scores(model, X, self.prediction_batch_size)
                    context["base_score_calls_completed"] += 1
                    score_sum += scores
                    del scores
                models.append(model)
                context["stage"] = "base_diagnostics"
                records.append(_diagnostics(model))
            context.update(stage="base_consensus", base_position=None)
            indices = None
            if np.isfinite(score_sum).all():
                consensus = score_sum / self.M
            else:
                try:
                    consensus = _overflow_safe_consensus(models, X, self.prediction_batch_size)
                except FloatingPointError as error:
                    raise FloatingPointError("SVC must return finite binary decision values.") from error
            context["stage"] = "base_summary"
            # A slice preserves the label dtype, including trailing NULs in object strings.
            signed_labels = np.where(y == classes[1:2], 1.0, -1.0)
            distances = np.abs(signed_labels * consensus - 1.0)
            return dict(consensus=consensus, distances=distances,
                        order=np.argsort(distances, kind="stable"),
                        models=models if self.store_base_estimators else None,
                        diagnostics=records,
                        n_iter=np.asarray([item["n_iter"] for item in records], dtype=int),
                        fit_status=np.asarray([item["fit_status"] for item in records], dtype=int),
                        n_support=np.asarray([item["n_support"] for item in records], dtype=int))
        except BaseException as error:
            try:
                attach_failure_context(error, context, y=y, classes=classes, subset=indices)
            except Exception:
                pass
            raise

    def _base_result(self, X, y, classes, subsets, gamma):
        context = dict(family="ensemble_svm", stage="base_cache", base_position=None,
                       base_fit_calls_completed=None, base_score_calls_completed=None,
                       cached_base_learners=None, final_fit_calls_completed=0,
                       base_work_source="unknown")

        def compute():
            result = self._base_stage(X, y, classes, subsets, gamma)
            # Only the known implementation establishes these completed counts.
            if uses_implementation(self, "_base_stage", EnsembleKernelSVM._base_stage):
                context.update(base_fit_calls_completed=len(subsets),
                               base_score_calls_completed=len(subsets),
                               cached_base_learners=0, base_work_source="current")
            return result

        try:
            if self.cache_dir is None:
                reason = "disabled"
            elif self.random_state is None:
                reason = "bypassed: random_state=None"
            elif type(self) is not EnsembleKernelSVM:
                reason = "bypassed: custom estimator subclass"
            else:
                try:
                    provenance = _runtime_provenance(SVC)
                except _CacheIdentityError as error:
                    return compute(), False, None, "bypassed: " + str(error)
                parameters = self.get_params(deep=False).copy()
                for name in ("sv_selection_ratio", "cache_dir", "random_state", "gamma"):
                    parameters.pop(name)
                parameters["gamma"] = gamma
                key_data = dict(family="ensemble-kernel-svm-signed-margin-v2-named-kernels",
                                sampling=_SAMPLING_SCHEME,
                                X=X, y=y, classes=classes, subsets=subsets,
                                parameters=parameters, provenance=provenance)
                verifier = _RuntimeVerifier(lambda: _runtime_provenance(SVC), provenance)
                result, hit, key = _cached_base_stage(self.cache_dir, key_data, compute, verify=verifier)
                if hit:
                    context.update(base_fit_calls_completed=0, base_score_calls_completed=0,
                                   cached_base_learners=len(subsets), base_work_source="cache")
                if hit and np.any(result["fit_status"] != 0):
                    count = int(np.count_nonzero(result["fit_status"]))
                    warnings.warn(
                        f"Reusing {count} cached base SVC model(s) that did not converge. "
                        "Increase max_iter or change the parameter candidate.",
                        ConvergenceWarning, stacklevel=3)
                status = "bypassed: " + verifier.failure if verifier.failure else ("hit" if hit else "miss")
                return result, hit, key, status
            return compute(), False, None, reason
        except BaseException as error:
            try:
                attach_failure_context(error, context, y=y, classes=classes)
            except Exception:
                pass
            raise

    def _fit(self, X, y):
        context = dict(family="ensemble_svm", stage="options", base_position=None,
                       base_fit_calls_completed=0, base_score_calls_completed=0,
                       cached_base_learners=0, final_fit_calls_completed=0,
                       base_work_source="current")
        classes = selected = None
        try:
            self._validate_options()
            context["stage"] = "input_validation"
            X, y = _validate_training_data(self, X, y)
            label_dtype = y.dtype
            y = comparison_labels(y)
            classes, encoded = np.unique(y, return_inverse=True)
            if label_dtype.kind == "T":
                classes = classes.astype(label_dtype)
            if len(classes) < 2:
                raise ValueError("EnsembleKernelSVM requires two classes; the input contains one class.")
            if len(classes) > 2:
                raise ValueError("Only binary classification is supported. The input has more than two classes.")
            context["stage"] = "setup"
            selected_size = _fraction_rows(len(y), self.sv_selection_ratio, "sv_selection_ratio")
            if selected_size < 2:
                raise IneligibleSelectionError(
                    "sv_selection_ratio selects fewer than two observations. "
                    "Increase the ratio or provide more training observations.")
            subset_size = max(2, _fraction_rows(len(y), self.theta, "theta"))
            gamma = self._resolve_gamma(X)
            context["stage"] = "sampling"
            subsets = _sample_subsets(encoded, subset_size, self.M,
                                      _private_random_state(self.random_state))
            context.update(stage="base_work", base_fit_calls_completed=None,
                           base_score_calls_completed=None, cached_base_learners=None,
                           base_work_source="unknown")
            base, hit, key, status = self._base_result(X, y, classes, subsets, gamma)
            if (uses_implementation(self, "_base_stage", EnsembleKernelSVM._base_stage)
                    and uses_implementation(self, "_base_result", EnsembleKernelSVM._base_result)):
                context.update(base_fit_calls_completed=0 if hit else len(subsets),
                               base_score_calls_completed=0 if hit else len(subsets),
                               cached_base_learners=len(subsets) if hit else 0,
                               base_work_source="cache" if hit else "current")
            context["stage"] = "selection"
            selected = base["order"][:selected_size].copy()
            if len(np.unique(encoded[selected])) != 2:
                raise IneligibleSelectionError(
                    f"The {selected_size} selected observations contain only one class. "
                    "This candidate cannot fit the final binary SVC. Increase "
                    "sv_selection_ratio or use a different parameter candidate.")
            context["stage"] = "final_fit"
            final = self._fit_svc(self._make_estimator(gamma), X[selected], y[selected], classes)
            context["final_fit_calls_completed"] = 1
            context["stage"] = "final_validation"
            if not _same_classes(final.classes_, classes):
                raise ValueError("The final SVC must use the same ordered binary labels.")
            context["stage"] = "final_diagnostics"
            final_diagnostics = _diagnostics(final)
            context["stage"] = "finalization"
            self.classes_ = preserve_class_labels(classes)
            self.gamma_ = gamma
            self.subset_indices_ = subsets
            self.selected_indices_ = selected
            self.consensus_scores_ = base["consensus"]
            self.selection_distances_ = base["distances"]
            self.estimators_ = base["models"]
            context["stage"] = "final_diagnostics"
            self.base_diagnostics_ = deepcopy(base["diagnostics"])
            self.n_iter_ = np.append(base["n_iter"], final_diagnostics["n_iter"])
            self.fit_status_ = np.append(base["fit_status"], final_diagnostics["fit_status"])
            self.converged_ = self.fit_status_ == 0
            self.n_support_ = np.vstack((base["n_support"], final_diagnostics["n_support"]))
            self.support_counts_ = self.n_support_.sum(axis=1)
            context["stage"] = "finalization"
            self.final_estimator_ = final
            self.cache_hit_ = hit
            self.cache_key_ = key
            self.cache_status_ = status
            return self
        except BaseException as error:
            try:
                attach_failure_context(error, context, y=y, classes=classes, selected=selected)
            except Exception:
                pass
            raise

    def decision_function(self, X):
        """Return finite final-model scores, positive for classes_[1]."""
        check_is_fitted(self)
        _reject_complex(X, "Features")
        if type(X) is not np.ndarray:
            X = normalize_feature_frame(X)
        X = validate_data(self, X, reset=False, accept_sparse=False, dtype=np.float64)
        return _batched_scores(self.final_estimator_, X, self.prediction_batch_size)

    def predict(self, X):
        """Return original labels using the final SVC's native tie convention."""
        check_is_fitted(self)
        _reject_complex(X, "Features")
        if type(X) is not np.ndarray:
            X = normalize_feature_frame(X)
        X = validate_data(self, X, reset=False, accept_sparse=False, dtype=np.float64)
        size = len(X) if self.prediction_batch_size is None else _positive_integer(
            self.prediction_batch_size, "prediction_batch_size")
        result = np.empty_like(self.classes_, shape=len(X))
        # Object comparison preserves the trailing NULs in string class IDs.
        classes = comparison_labels(self.classes_)
        for start in range(0, len(X), size):
            stop = min(start + size, len(X))
            values = np.asarray(self.final_estimator_.predict(X[start:stop]))
            _reject_complex(values, "SVC predicted labels")
            if (values.shape != (stop - start,)
                    or not _svc_label_membership(np.isin, comparison_labels(values), classes).all()):
                raise ValueError("SVC must return one valid class label per observation.")
            result[start:stop] = values
        return result

    _schema_checked_predict = predict
