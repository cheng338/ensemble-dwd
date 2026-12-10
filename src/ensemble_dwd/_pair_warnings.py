"""Carry Python warning rules across isolated OvO pair fits."""

from contextlib import contextmanager
import pickle
import re
import sys
import warnings

from joblib.parallel import LokyBackend, MultiprocessingBackend, SequentialBackend, ThreadingBackend


def effective_filters():
    if getattr(sys.flags, "context_aware_warnings", False):
        getter = getattr(warnings, "_get_filters", None)
        return None if getter is None else getter()
    return warnings.filters


def _isolated_pool(backend):
    if type(backend) in (LokyBackend, MultiprocessingBackend):
        return True
    # A backend can customize the worker count while retaining loky's pool.
    return (isinstance(backend, LokyBackend)
            and getattr(backend.configure, "__func__", None) is LokyBackend.configure
            and getattr(backend.submit, "__func__", None) is LokyBackend.submit
            and getattr(backend.start_call, "__func__", None) is LokyBackend.start_call)


def caller_only_filters(rules, *, isolated=True):
    """Check for warning filters that require the caller without pickling them."""
    if rules is None or (not isolated and type(rules) is not list):
        return True
    for rule in rules:
        if type(rule) is not tuple or len(rule) != 5:
            return True
        action, message, category, module, line = rule
        if (type(action) is not str or type(line) is not int or type(category) is not type
                or not all(value is None or type(value) is str or type(value) is re.Pattern
                           for value in (message, module))):
            return True
        if isolated and (category.__module__ in ("__main__", "__mp_main__")
                         or (type(category.__qualname__) is str and "<locals>" in category.__qualname__
                             and "<locals>" in category.__qualname__.split("."))):
            return True
    return False


def pair_warning_policy(backend, jobs):
    """Return whether to dispatch, and the warning state needed by each task."""
    if jobs == 1 and type(backend) in (SequentialBackend, ThreadingBackend,
                                       LokyBackend, MultiprocessingBackend):
        return True, None
    if getattr(backend, "supports_sharedmem", False):
        if not getattr(sys.flags, "context_aware_warnings", False):
            return True, None
        variable = getattr(warnings, "_warnings_context", None)
        if variable is None:
            return False, None
        # Capture just the warning rules and recorder. Each worker takes its
        # own copy before fitting, preserving unrelated thread-local contexts.
        with warnings.catch_warnings():
            return True, (variable, variable.get())
    if not _isolated_pool(backend):
        return False, None
    rules = effective_filters()
    if caller_only_filters(rules):
        return False, None
    try:
        return True, pickle.dumps((tuple(rules), warnings.defaultaction))
    except Exception:
        # User-defined categories can fail during module lookup as well as pickling.
        return False, None


@contextmanager
def thread_warning_policy(policy):
    variable, caller = policy
    token = variable.set(caller)
    try:
        with warnings.catch_warnings():
            yield True
    finally:
        variable.reset(token)


@contextmanager
def process_warning_policy(payload):
    previous_default = warnings.defaultaction
    with warnings.catch_warnings():
        try:
            try:
                rules, default = pickle.loads(payload)
            except Exception:
                # A category importable on the caller can be unavailable in
                # a reused worker. Return this untouched pair to the caller.
                yield False
                return
            filters = effective_filters()
            if filters is None:
                yield False
                return
            # Importing a warning category can itself populate a warning registry.
            # Invalidate those decisions before installing the caller's rules.
            warnings.resetwarnings()
            filters[:] = rules
            warnings.defaultaction = default
            yield True
        finally:
            warnings.defaultaction = previous_default
