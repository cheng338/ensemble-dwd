"""Report requested DWD stopping criteria at the outer fit boundary."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from inspect import getattr_static
from types import MemberDescriptorType
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning


_collector = ContextVar("ensemble_dwd_fit_warning_counts", default=None)
_pair_learner = ContextVar("ensemble_dwd_pair_warning_learner", default=None)


@contextmanager
def defer_pair_warning(model):
    """Leave this terminal learner's warning to its OvO caller after the join."""
    token = _pair_learner.set(model)
    try:
        yield
    finally:
        _pair_learner.reset(token)


@contextmanager
def defer_fit_warning():
    """Collect child outcomes in this context without changing warning filters."""
    outcomes = Counter(), Counter()
    token = _collector.set(outcomes)
    try:
        yield outcomes
    finally:
        _collector.reset(token)


def _outcome(reason, met):
    # isinstance can inspect __class__ on a proxy for an unavailable diagnostic.
    if type(met) is not bool and type(met) is not np.bool_:
        return "unknown"
    if met:
        return "met"
    if type(reason) is np.str_:
        reason = reason.item()
    if type(reason) is not str:
        return "unknown"
    if reason == "max_iter":
        return "cap"
    if reason == "optimizer_stagnation":
        return "stagnation"
    return "other"


def stored_stopping_value(learner, name, missing=None):
    """Read a stored stopping diagnostic without invoking custom accessors."""
    value = getattr_static(learner, name, missing)
    if type(value) is MemberDescriptorType:
        try:
            value = value.__get__(learner, type(learner))
        except (AttributeError, TypeError):
            return missing
    kind = type(value)
    if value is None or kind is bool or kind is str or kind is int or kind is float:
        return value
    if kind is np.bool_ or kind is np.str_:
        return value.item()
    return missing


def ensemble_warning_counts(model):
    stopping = model.stopping
    if stopping == "fixed":
        return Counter(fixed=len(model.base_diagnostics_)), Counter(fixed=1)
    field = "optimality_met" if stopping == "optimality" else "objective_tolerance_met"
    bases = Counter(_outcome(row.get("termination_reason"), row.get(field))
                    for row in model.base_diagnostics_)
    final = model.final_estimator_
    # Optional custom properties can run caller code. Only use stored scalars.
    outcome = _outcome(stored_stopping_value(final, "termination_reason_"),
                       stored_stopping_value(final, field + "_"))
    return bases, Counter([outcome])


def warn_for_outcomes(outcomes, *, subject, details, stacklevel=3):
    """Publish or accumulate confirmed misses, retaining the two learner roles."""
    enclosing = _collector.get()
    if enclosing is not None:
        for target, source in zip(enclosing, outcomes):
            target.update(source)
        return
    bases, finals = outcomes
    if not any(group["cap"] or group["stagnation"] for group in outcomes):
        return
    parts = [f"{bases['cap']} of {bases.total()} base learners reported exhausting max_iter"]
    if bases["stagnation"]:
        parts.append(f"{bases['stagnation']} base learners stopped at optimizer stagnation")
    if finals.total() == 1:
        status = next(iter(finals))
        parts.append("the final learner " + {
            "cap": "exhausted max_iter", "stagnation": "stopped at optimizer stagnation",
            "met": "met its requested criterion", "fixed": "used a fixed budget",
            "other": "reported a different termination reason",
            "unknown": "has an unknown stopping outcome",
        }[status])
    else:
        parts.append(f"{finals['cap']} of {finals.total()} final learners reported exhausting max_iter")
        if finals["stagnation"]:
            parts.append(f"{finals['stagnation']} final learners stopped at optimizer stagnation")
    warnings.warn(f"{subject} missed the requested stopping criterion. "
                  + ", ".join(parts) + ". " + details, ConvergenceWarning, stacklevel=stacklevel)


def warn_for_ensemble_fits(models, *, pairwise=False):
    if not pairwise and models[0] is _pair_learner.get():
        return
    bases, finals = Counter(), Counter()
    affected = 0
    for model in models:
        if model is None:
            continue
        child_bases, child_finals = ensemble_warning_counts(model)
        bases.update(child_bases)
        finals.update(child_finals)
        affected += any(group["cap"] or group["stagnation"] for group in (child_bases, child_finals))
    if pairwise:
        subject = f"OvOClassifier ({affected} affected class pairs)"
        details = "Inspect the fitted pair estimators in estimators_."
    else:
        subject = f"EnsembleKernelDWD (stopping={models[0].stopping!r})"
        details = "Inspect base_diagnostics_ and final_estimator_ for the learner results."
    # The binary fit also passes through its profiling decorator.
    warn_for_outcomes((bases, finals), subject=subject, details=details,
                      stacklevel=5 if pairwise else 6)
