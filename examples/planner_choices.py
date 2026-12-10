"""Identify fixed scalar and opaque choices during fresh adaptive planning."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real

from joblib import hash as joblib_hash
import numpy as np


@dataclass(frozen=True)
class _ChoiceOrdinal:
    index: int


@dataclass(frozen=True)
class _NumpyScalarKey:
    typecode: str
    dtype: str
    payload: bytes


_fresh_choices = ContextVar('adaptive_fresh_choices', default=None)


def positive_binary64(value):
    """Return an exact positive binary64 coordinate for geometric operations."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("A coordinate must be a finite positive binary64 real number.")
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError) as error:
        raise ValueError("A coordinate must be a finite positive binary64 real number.") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError("A coordinate must be a finite positive binary64 real number.")
    if type(value) is float:
        return number
    if isinstance(value, Integral):
        exact = Fraction(int(value))
    elif hasattr(value, "as_integer_ratio"):
        exact = Fraction(*value.as_integer_ratio())
    else:
        exact = Fraction(value)
    if exact != Fraction(number):
        raise ValueError("A coordinate must be exactly representable as binary64.")
    return number


def _numpy_scalar_key(value):
    if not isinstance(value, np.generic):
        return None
    dtype = np.generic.dtype.__get__(value)
    if (dtype.kind not in 'biufcmMSU' or type(value) is not np.dtype(dtype.char).type
            or dtype.metadata is not None):
        return None
    # Distinct scalar classes can have the same dtype.str and pickle on Windows.
    # Keep the time unit, signed zeros and NaN payloads in the value key.
    if dtype.char in 'gG':
        from search_support import owned_data_array
        payload = owned_data_array(value).tobytes()  # Discard only native x87 padding.
    else:
        payload = value.tobytes()
    return _NumpyScalarKey(dtype.char, dtype.str, payload)


@contextmanager
def fresh_planning(grid, adaptive_axes):
    """Keep typed NumPy scalar values and give opaque choices run-local ordinals.

    Fixed choices stay alive throughout the scope. Re-entering with the same
    grid yields the same ordinals across coefficient and ratio rounds.
    """
    originals, tokens, scalars = {}, {}, {}
    for name in sorted(grid):
        if name in adaptive_axes:
            continue
        for choice in grid[name]:
            key = id(choice)
            if key in originals or type(choice) in (type(None), bool, int, float, complex, str, bytes):
                continue
            originals[key] = choice
            scalar = _numpy_scalar_key(choice)
            tokens[key] = (_ChoiceOrdinal(len(tokens)) if scalar is None
                           else scalars.setdefault(scalar, scalar))
    previous = _fresh_choices.set((originals, tokens))
    try:
        yield
    finally:
        _fresh_choices.reset(previous)


def choice_copy_memo():
    """Preserve the supplied choice objects when copying fresh policy records."""
    active = _fresh_choices.get()
    return {} if active is None else active[0].copy()


def parameter_hash(value):
    """Use original joblib keys outside fresh planning."""
    active = _fresh_choices.get()
    if active is not None and active[1]:
        # Memoize the replacements before traversing the policy containers.
        # This never invokes an opaque choice's pickle or deep-copy protocol.
        value = deepcopy(value, active[1].copy())
    return joblib_hash(value)


_SEED_PARAMETERS = ('seed_results', 'candidate_params', None)
_CONFIRMATION_PARAMETERS = (
    ('shortlist', None, 'parameters'),
    ('cv_results', 'baseline', 'params', None), ('cv_results', 'confirmation', 'params', None),
    ('checkpoint_summary', *_SEED_PARAMETERS), ('stage_summary', *_SEED_PARAMETERS),
)
_PLATEAU_PARAMETERS = ('boundary_plateau_evidence', None, 'conditional_parameters')
_COMPLETED_PARAMETERS = (
    ('selection', 'parameters'), ('completed', 'parameters'),
    ('refit', 'parameters'), ('refit', 'refit_parameters'),
    ('cv_results', 'params', None), ('stages', None, 'parameters', None),
    ('stages', None, 'checkpoint', *_SEED_PARAMETERS),
    ('policy_state', 'best_parameters'), ('ratio_policy_state', 'best_parameters'),
    ('policy_state', *_PLATEAU_PARAMETERS), ('review', *_PLATEAU_PARAMETERS),
    ('review', 'coefficient_search', *_PLATEAU_PARAMETERS),
    ('review', 'search_review', *_PLATEAU_PARAMETERS),
    ('review', 'search_review', 'coefficient_search', *_PLATEAU_PARAMETERS),
    *(('numerical_confirmation', *fields) for fields in _CONFIRMATION_PARAMETERS),
)


def _matching_records(value, fields):
    # None iterates rows of a workflow-owned list. Diagnostic dictionaries
    # and user-supplied choice objects are never inspected as result schemas.
    if not fields:
        yield value
    elif fields[0] is None:
        for row in value:
            yield from _matching_records(row, fields[1:])
    elif fields[0] in value:
        yield from _matching_records(value[fields[0]], fields[1:])


def _parameter_records(payload, schema):
    for fields in schema:
        yield from _matching_records(payload, fields)


def retain_confirmation_parameters(display, shortlist):
    """Each confirmation table follows the actual submitted shortlist order."""
    for fields in _CONFIRMATION_PARAMETERS:
        targets = list(_matching_records(display, fields))
        if targets:
            for target, params in zip(targets, shortlist, strict=True):
                target.update(params)
    return display


class GridChoiceReferences:
    """Bind lossy report values to positions in the run's admitted initial grid."""

    def __init__(self, grid, adaptive_axes, *, scientific_key=None):
        self.axes = set(adaptive_axes)
        self.scientific_key = scientific_key
        self.choices = {name: values for name, values in grid.items()
                        if any(type(v) not in (bool, int, float, str, type(None))
                               or type(v) is float and not math.isfinite(v) for v in values)}
        self.positions = {}
        self.hashes = {}
        self.coordinates = {}
        for name, values in self.choices.items():
            positions = self.positions[name] = {}
            for index, value in enumerate(values):
                positions.setdefault(id(value), index)
            if name in self.axes:
                self.coordinates[name] = {float(v): i for i, v in enumerate(values)}

    def types(self, declared_grid):
        return {name: [type(v).__module__ + '.' + type(v).__qualname__ for v in declared_grid[name]]
                for name in self.choices}

    def indices(self, parameters):
        indices = {}
        for name in self.choices:
            if name not in parameters:
                continue
            value = parameters[name]
            if name in self.coordinates:
                index = self.coordinates[name].get(float(value))
                if index is None:
                    continue
                if type(value) is not type(self.choices[name][index]):
                    raise ValueError(f'Candidate scalar type differs from its supplied coordinate on {name!r}.')
            else:
                index = self.positions[name].get(id(value))
            if index is None:
                if self.scientific_key is None:
                    # Fresh CV returns its original choices. Serialization hooks
                    # on a custom callable or estimator must never run here.
                    raise ValueError(f'Fresh candidate lost its supplied choice for {name!r}.')
                if name not in self.hashes:
                    lookup = self.hashes[name] = {}
                    for i, choice in enumerate(self.choices[name]):
                        lookup.setdefault(self._key(name, choice), i)
                index = self.hashes[name].get(self._key(name, value))
                if index is None:
                    raise ValueError(f'Candidate does not match an admitted choice for {name!r}.')
            indices[name] = index
        return indices

    def _key(self, name, value):
        # A reporting copy can have a new object id. Require both the planner's
        # candidate identity and the checkpoint's typed scientific identity.
        return type(value), parameter_hash({name: value}), self.scientific_key(value)

    def record(self, payload):
        if self.choices:
            payload['grid_choice_references'] = [
                self.indices(params) for params in _parameter_records(payload, _COMPLETED_PARAMETERS)]
        return payload

    def restore(self, payload):
        if self.choices:
            records = _parameter_records(payload, _COMPLETED_PARAMETERS)
            for params, indices in zip(records, payload.pop('grid_choice_references'), strict=True):
                required = {name for name in self.choices if name in params and
                            (name not in self.coordinates or float(params[name]) in self.coordinates[name])}
                if indices.keys() != required:
                    raise ValueError('Completed candidate is missing its grid-choice identity.')
                for name, index in indices.items():
                    if (type(index) is not int or not 0 <= index < len(self.choices[name])
                            or name in self.coordinates and index != self.coordinates[name][float(params[name])]):
                        raise ValueError('Invalid completed grid-choice reference.')
                    params[name] = self.choices[name][index]
        return payload
