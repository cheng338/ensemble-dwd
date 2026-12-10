"""Validation shared by real-valued estimators and their examples."""

from collections import OrderedDict, defaultdict
from inspect import getattr_static

import numpy as np
from scipy.sparse import issparse

from dwd.preprocessing import check_feature_names
from dwd.labels import (
    comparison_labels, prepare_classification_target, validate_dense_classification_data,
)


class _FeatureScoreMixin:
    def score(self, X, y, sample_weight=None):
        """Return accuracy, checking named input before a custom predictor."""
        if (type(self).__getattribute__ is not object.__getattribute__
                or getattr_static(self, "predict") is not type(self)._schema_checked_predict):
            check_feature_names(self, X)
        return super().score(X, y, sample_weight=sample_weight)


def _plain_kernel_options(options):
    # Custom lookups need not describe what **options passes to the kernel.
    kind = type(options)
    if kind is OrderedDict:
        # Even an exact OrderedDict can have instance overrides for get/keys.
        if vars(options):
            return False
    elif kind is not dict and kind is not defaultdict:
        return False
    return all(type(key) is str for key in options)


def _validate_training_data(estimator, X, y):
    _reject_complex(X, "Features")
    prepared_y = prepare_classification_target(y)
    _reject_complex(prepared_y, "Labels")
    return validate_dense_classification_data(estimator, X, prepared_y)


def _label_value(value):
    """Return a scalar for reporting, preserving the payload of boxed NumPy text."""
    if isinstance(value, np.str_):
        return str.__getitem__(value, slice(None))
    if isinstance(value, np.bytes_):
        return bytes.__getitem__(value, slice(None))
    return value.item() if isinstance(value, np.generic) else value


def _class_mask(y, label):
    """Compare rows to one representative in the array's label domain."""
    y = comparison_labels(y)
    if y.dtype.kind == "O":
        # A scalar text operand can be inferred as fixed-width and lose
        # its trailing NULs. Assign a single element to avoid invoking
        # array conversion on a custom object representative.
        representative = np.empty(1, dtype=y.dtype)
        representative[0] = label
        return y == representative
    return y == label


def _same_classes(actual, expected):
    """Check the complete ordered class names reported by a nested learner."""
    if expected.dtype.kind == "T":
        return np.array_equal(np.asarray(actual, dtype=object), comparison_labels(expected))
    return np.array_equal(actual, expected)


def _reject_complex(value, name):
    """Reject complex scalars even when an object array hides their dtype.

    Inspect before a float conversion can discard imaginary components. The
    input is not replaced, so feature names and ordinary validation survive.
    """
    def reject():
        raise ValueError(f"Complex data not supported: {name} must be real values.")

    # NumPy may iterate older SciPy sparse arrays instead of treating them as
    # opaque objects. Reject them without conversion; these APIs require dense
    # inputs and decision values, even when their entries are real.
    if issparse(value):
        if value.dtype.kind == "c":
            reject()
        raise TypeError(f"Sparse data not supported: {name} must be dense values.")

    array = np.asarray(value)
    if array.dtype.kind == "c":
        reject()
    if array.dtype.kind != "O":
        return
    # Object arrays can contain zero-dimensional object arrays which float()
    # would unwrap and cast. An explicit stack also handles cyclic containers
    # without recursion or repeated traversal.
    pending, visited = [array], set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        for item in current.flat:
            if (isinstance(item, (complex, np.complexfloating))
                    or (isinstance(item, np.ndarray) and item.dtype.kind == "c")):
                reject()
            if isinstance(item, np.ndarray) and item.dtype.kind == "O":
                pending.append(item)
