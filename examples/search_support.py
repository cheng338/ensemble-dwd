"""Failure handling and durable records for external parameter searches."""
from abc import ABCMeta
from bisect import bisect_left
from collections import Counter, OrderedDict, UserList, deque
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from gc import get_referents
import hashlib
from inspect import getattr_static
from itertools import repeat
import json
from operator import is_
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
from types import GetSetDescriptorType, MappingProxyType, MemberDescriptorType, SimpleNamespace
import uuid
import warnings

import numpy as np
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import accuracy_score
from sklearn.utils.validation import check_consistent_length
from checkpoint_frozen import _CheckpointFrozen, candidate_clones, owned_candidate_parameters
from planner_choices import choice_copy_memo

from dwd.label_reporting import (
    UnsupportedArrowStorage, dense_arrow_storage_issue, has_sparse_text_domain,
    snapshot_classification_target as preserve_text_sequence, snapshot_scoring_target, text_label_base,
)
from dwd.labels import (ExactLabelClassifierMixin, classification_accuracy_targets, label_accuracy_score,
                        single_estimator_fold_delegate)
from ensemble_dwd import IneligibleSelectionError, IneligibleSubsetError
from ensemble_dwd._failure_context import failure_context
from dwd.preprocessing import normalize_feature_frame
from ensemble_dwd._validation import _label_value


def copy_search_record(value, *, parameters=False, parameter_records=()):
    """Copy evidence and containers, retaining fixed array leaves in parameter records."""
    memo = choice_copy_memo()
    if parameter_records:
        # Use a separate memo for choice leaves: an array also present as
        # score evidence must still get an independent evidence copy.
        choice_memo = memo.copy()
        for record in parameter_records:
            if record is not None and id(record) not in memo:
                memo[id(record)] = _copy_search_value(record, choice_memo, parameters=True)
    return _copy_search_value(value, memo, parameters=parameters)


def _copy_search_value(value, memo, *, parameters):
    # sklearn grid choices are fixed objects. A reducer on a fitted estimator
    # or its enclosing Pipeline can replace its learned state during deepcopy.
    # The checkpoint configurator owns estimator copies before applying setters.
    seen, pending = set(), [value]
    while pending:
        item = pending.pop()
        if id(item) in seen or id(item) in memo:
            continue
        seen.add(id(item))
        if isinstance(item, BaseEstimator) or (parameters and type(item) is np.ndarray):
            # An ndarray deepcopy packs strided views and can change a reduction.
            # Leave the design with its choice until the estimator's normal clone.
            memo[id(item)] = item
        elif type(item) in (np.random.RandomState, np.random.Generator):
            # A bare grid RNG is copied into adaptive stages and confirmation.
            # Its native deepcopy may substitute an unrelated spawning seed.
            memo[id(item)] = owned_candidate_parameters(item)
        elif type(item) is dict:
            pending.extend(item.values())
        elif type(item) in (list, tuple):
            pending.extend(item)
    return deepcopy(value, memo)


def json_safe(value):
    """Convert numerical results to strict JSON; nonfinite values become null."""
    if isinstance(value, np.ma.MaskedArray):
        data = value.astype(object).data.copy()
        data[np.ma.getmaskarray(value)] = None
        return json_safe(data.tolist())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        scalar = _label_value(value)
        if isinstance(scalar, np.floating):
            # Extended precision may have no lossless Python scalar. Preserve
            # finite values outside binary64 precision/range as round-trip text.
            if not np.isfinite(scalar):
                return None
            number = float(scalar)
            return (number if type(scalar)(number) == scalar else
                    np.format_float_scientific(scalar, unique=True, trim='k'))
        return json_safe(scalar)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    kind = FrozenEstimator if type(value) is _CheckpointFrozen else type(value)
    return {'type': kind.__module__ + '.' + kind.__qualname__}


def _io_path(path):
    """Use extended Windows paths for I/O without changing public path spelling."""
    path = Path(path)
    if os.name != 'nt':
        return path
    absolute = os.path.abspath(os.fspath(path))
    if not absolute.startswith('\\\\?\\'):
        absolute = ('\\\\?\\UNC\\' + absolute[2:] if absolute.startswith('\\\\')
                    else '\\\\?\\' + absolute)
    return Path(absolute)


def _resolved_public_path(path):
    """Resolve through a long-path-safe name, retaining ordinary caller spelling."""
    requested = Path(path)
    resolved = _io_path(requested).resolve()
    if os.name == 'nt' and not str(requested).startswith('\\\\?\\'):
        value = str(resolved)
        if value.startswith('\\\\?\\UNC\\'):
            return Path('\\\\' + value[8:])
        if value.startswith('\\\\?\\'):
            return Path(value[4:])
    return resolved


_TEXT_PREFIX = '~ensemble-dwd:utf8:'
_SURROGATE_PAIR = re.compile(r'[\ud800-\udbff][\udc00-\udfff]')


def _encode_report_text(value):
    if value.startswith(_TEXT_PREFIX) or (not value.isascii() and _SURROGATE_PAIR.search(value)):
        return _TEXT_PREFIX + value.encode('utf-8', 'surrogatepass').hex()
    return value


def _decode_report_text(value):
    if not value.startswith(_TEXT_PREFIX):
        return value
    restored = bytes.fromhex(value[len(_TEXT_PREFIX):]).decode('utf-8', 'surrogatepass')
    if _encode_report_text(restored) != value:
        raise ValueError('Noncanonical encoded report text')
    return restored


def _map_report_text(value, transform):
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, (list, tuple)):
        return [_map_report_text(item, transform) for item in value]
    if isinstance(value, dict):
        return {transform(key) if isinstance(key, str) else key: _map_report_text(item, transform)
                for key, item in value.items()}
    return value


def report_json_dumps(value, **options):
    """Serialize report text and keys losslessly using ordinary JSON strings."""
    text = json.dumps(value, ensure_ascii=True, **options)
    # Only a surrogate escape or the reserved prefix can require any changes.
    if '\\ud' in text or _TEXT_PREFIX in text:
        text = json.dumps(_map_report_text(value, _encode_report_text), ensure_ascii=True, **options)
    return text


def report_json_loads(text, **options):
    """Read an example JSON report, including literal surrogate pairs in text."""
    value = json.loads(text, **options)
    return _map_report_text(value, _decode_report_text) if _TEXT_PREFIX in text else value


def write_json_atomic(path, payload, *, replace=False):
    """Write within an existing directory, replacing only when requested."""
    path = Path(path)
    io_path = _io_path(path)
    if io_path.exists() and not replace:
        raise FileExistsError(path)
    # Serialization errors should not leave even an unpublished temporary file.
    serialized = report_json_dumps(json_safe(payload), indent=2, allow_nan=False, sort_keys=True) + '\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=io_path.parent,
                                         prefix='.record-', suffix='.tmp', delete=False) as stream:
            temporary = _io_path(stream.name)
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        if io_path.exists() and not replace:
            raise FileExistsError(path)
        os.replace(temporary, io_path)
        temporary = None
    except BaseException:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except BaseException:
                pass
        raise
    return path


def _warn_logging_failure(error):
    # A warnings-as-errors policy must not hide the original numerical failure.
    try:
        warnings.warn('Could not write the failure record: '
                      + exception_message(error, catch=BaseException), RuntimeWarning)
    except Exception:
        pass


def write_failure_json(path, payload, *, replace=False):
    """Best-effort failure-only logging; successful checkpoints stay strict."""
    try:
        return write_json_atomic(path, payload, replace=replace)
    except Exception as logging_error:
        _warn_logging_failure(logging_error)
        return None


def new_run_directory(path=None, *, resume=False):
    """Create a fresh directory, or locate an explicitly requested saved run.

    Numerical checkpoint identity and exclusive ownership are checked by the
    search runner before it reuses or writes any evaluation records.
    """
    if resume:
        if path is None:
            raise ValueError('Resuming requires an explicit run directory.')
        path = _resolved_public_path(path)
        io_path = _io_path(path)
        if not io_path.is_dir() or not (io_path / 'failures').is_dir():
            raise ValueError('The resume directory must contain an existing search run.')
        return path
    if path is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        path = Path('results') / ('mnist-' + stamp + '-' + uuid.uuid4().hex[:8])
    path = _resolved_public_path(path)
    io_path = _io_path(path)
    io_path.mkdir(parents=True, exist_ok=False)
    (io_path / 'failures').mkdir()
    return path


class _UnavailableLabelIdentity(ValueError):
    """A scalar's stored payload cannot identify its comparison behavior."""


def _object_label_identity(value):
    """Encode a scalar's type and complete value for durable paired scoring."""
    cls = type(value)
    if issubclass(cls, (str, bytes)):
        base = text_label_base(value)
        if base is None:
            raise _UnavailableLabelIdentity('Cannot fingerprint object label of type ' + cls.__qualname__)
        payload = (bytes.__getitem__(value, slice(None)).hex() if base is bytes or base is np.bytes_
                   else str.__getitem__(value, slice(None)))
        if cls is not base:
            payload = [base.__module__, base.__qualname__, payload]
    elif cls is bytearray:
        payload = value.hex()
    elif cls is int:
        payload = hex(value)
    elif cls is bool or value is None:
        payload = value
    elif cls is float:
        payload = value.hex()
    elif cls is Fraction:
        payload = [hex(value.numerator), hex(value.denominator)]
    elif cls is Decimal:
        payload = value.as_tuple()
    elif (issubclass(cls, np.generic) and cls is np.generic.dtype.__get__(value).type
          and value.dtype.kind in 'biuf'):
        if value.dtype.kind == 'f':
            # Retain extended precision and avoid hashing longdouble's native padding.
            payload = np.format_float_scientific(value, unique=True, trim='k')
        else:
            payload = hex(int(value))
    else:
        # A user comparator can depend on instance state outside its scalar payload.
        raise _UnavailableLabelIdentity('Cannot fingerprint object label of type ' + cls.__qualname__)
    return [cls.__module__, cls.__qualname__, payload]


def _label_identity(value, parents, include_format):
    """Encode supported object labels without calling user serialization hooks."""
    cls = type(value)
    if issubclass(cls, np.ndarray):
        base = np.ndarray
        array = np.asarray(value)
        dtype = array.dtype
        if dtype.kind == 'T':
            if cls is not base:
                raise _UnavailableLabelIdentity('Cannot fingerprint this array label representation')
            return ['ndarray', 'StringDType', list(array.shape), _native_string_identity(array, include_format)]
        header = ['ndarray', dtype.str]
        if include_format:
            header.append(_array_format(dtype))
        header.append(list(array.shape))
        if dtype.kind != 'O':
            if cls is not base or dtype.fields or dtype.metadata is not None:
                raise _UnavailableLabelIdentity('Cannot fingerprint this array label representation')
            if dtype.kind in 'fc':
                # Extended precision may have native padding. Encode the numeric components.
                components = array.ravel() if dtype.kind == 'f' else array.ravel().view(array.real.dtype)
                return [*header, [np.format_float_scientific(v, unique=True, trim='k') for v in components]]
            if not dtype.hasobject:
                return [*header, array.tobytes(order='C').hex()]
            raise _UnavailableLabelIdentity('Cannot fingerprint this array label dtype')
        items = array.flat
    elif cls is UserList:
        base = UserList
        header = ['UserList']
        items = (value.data,)
    elif issubclass(cls, (list, tuple)):
        base = list if issubclass(cls, list) else tuple
        header = [base.__name__]
        items = base.__iter__(value)
    else:
        return _object_label_identity(value)

    if cls is not base or (base is np.ndarray and dtype.metadata is not None):
        raise _UnavailableLabelIdentity('Cannot fingerprint this label container representation')
    if id(value) in parents:
        raise _UnavailableLabelIdentity('Cannot fingerprint a cyclic label container')
    parents.add(id(value))
    try:
        return [*header, [_label_identity(item, parents, include_format) for item in items]]
    finally:
        parents.remove(id(value))


def _native_string_identity(array, include_format):
    """Identify the StringDType policy and the actual text or missing marker at each row."""
    dtype = array.dtype
    policy = [dtype.coerce]
    if not hasattr(dtype, 'na_object'):
        return [policy, array.ravel().tolist()]

    marker = dtype.na_object
    cls = type(marker)
    pd = sys.modules.get('pandas')
    if cls is object or (pd is not None and (marker is pd.NA or marker is pd.NaT)):
        key = [cls.__module__, cls.__qualname__]
    elif any(cls is t for t in (str, bytes, np.str_, np.bytes_, bool, int, type(None), Fraction, Decimal)):
        key = _object_label_identity(marker)
    elif cls is float or cls is complex:
        key = [cls.__name__, np.asarray(marker).tobytes().hex()]
    elif issubclass(cls, np.generic) and cls is np.generic.dtype.__get__(marker).type:
        scalar = np.asarray(marker)
        if scalar.dtype.kind not in 'biufcmM':
            raise _UnavailableLabelIdentity('Cannot fingerprint this StringDType missing-value marker')
        if scalar.dtype.kind in 'fc' and scalar.real.dtype.itemsize > 8:
            data = _label_identity(scalar, set(), include_format)  # Avoid native long-double padding.
        else:
            data = scalar.tobytes().hex()
        key = [cls.__module__, cls.__qualname__, scalar.dtype.str, data]
    else:
        # Even a str subclass can change equality or hashing without changing its text.
        raise _UnavailableLabelIdentity('Cannot fingerprint this StringDType missing-value marker')

    policy.append(key)
    if cls is str:
        # Extracting scalars maps both a missing entry and an equally spelled
        # literal to the same Python text (even the same interned object).
        # A native string-to-string cast carries the missing bit separately.
        nullable = np.dtypes.StringDType(na_object=None)
        return [policy, array.astype(nullable).ravel().tolist()]
    rows = array.ravel().tolist()
    for index, value in enumerate(rows):
        if type(value) is str:
            continue
        if value is not marker or cls is object:
            raise _UnavailableLabelIdentity('Cannot fingerprint this observed StringDType marker')
        # All ordinary rows are strings. JSON null refers to the typed marker above.
        rows[index] = None
    return [policy, rows]


# Inspect the native representation before treating any storage bytes as padding.
# IEEE binary128 and platforms where long double aliases double retain every byte.
_PADDED_X87 = (sys.byteorder == 'little' and np.dtype(np.longdouble).itemsize == 16
               and np.finfo(np.longdouble).nmant == 63 and np.finfo(np.longdouble).iexp == 15
               and np.array([1], dtype=np.longdouble).tobytes()[:10] == bytes.fromhex('0000000000000080ff3f'))


def owned_data_array(values, *, subok=False, order='K'):
    """Copy public data and initialize x87 padding consistently for hashing, fit and scoring."""
    array = np.array(values, copy=True, subok=subok, order=order)
    if _PADDED_X87 and array.dtype.char in 'gG':
        # Complex values contain two separately byte-ordered real components.
        components = array.ravel(order='K').view(np.uint8).reshape(-1, 16)
        padding = slice(10, 16) if array.dtype.isnative else slice(0, 6)
        components[:, padding] = 0
    return array


_LABEL_CONTAINERS = frozenset(map(id, (bytearray, list, tuple, UserList, np.ndarray)))


def _own_label_cell(value, copies):
    """Detach the mutable label representations supported by the fingerprint."""
    cls, key = type(value), id(value)
    if id(cls) not in _LABEL_CONTAINERS:
        # Scalar comparisons can have their own protocols. Keep the actual
        # operand and never invoke a caller-defined deepcopy or pickle hook.
        return value
    if key in copies:
        return copies[key]
    if cls is tuple:
        items = tuple(_own_label_cell(item, copies) for item in value)
        return copies.setdefault(key, items)  # A child may refer back to this tuple.
    if cls is list:
        owned = copies[key] = []
        owned.extend(_own_label_cell(item, copies) for item in value)
    elif cls is UserList:
        owned = copies[key] = UserList()
        owned.data = _own_label_cell(value.data, copies)
    elif cls is bytearray:
        owned = copies[key] = value.copy()
    else:
        owned = copies[key] = value.copy(order='K')
        if owned.dtype.kind == 'O':
            for i, item in enumerate(value.flat):
                owned.flat[i] = _own_label_cell(item, copies)
    return owned


_TYPE_MRO = type.__dict__['__mro__']
_TYPE_NAMESPACE = type.__dict__['__dict__']
_TYPE_DICT_OFFSET = type.__dict__['__dictoffset__']
_MISSING_DTYPE_FIELD = object()
_UNVERIFIED_DTYPE_FIELD = object()
# These exact built-in keys cannot equal a field-name string. Even a tuple or
# frozenset containing application objects can be excluded without inspecting its contents.
_NON_TEXT_KEY_BASES = (type(None), bool, int, float, complex, bytes, tuple, frozenset,
                       range, slice, memoryview, object, type, type(Ellipsis), type(NotImplemented))
_NON_TEXT_FIELD_KEYS = _NON_TEXT_KEY_BASES + tuple(np.dtype(code).type for code in
                                                   '?SmM' + np.typecodes['AllInteger'] + np.typecodes['AllFloat'])


def _field_key_method(cls, name):
    # Read an inherited special method without binding it or hashing the class.
    # Stop at an unconventional namespace instead of recursively inspecting its keys.
    for base in _TYPE_MRO.__get__(cls):
        fields = _TYPE_NAMESPACE.__get__(base)
        if any(type(key) is not str for key in fields):
            return None
        if name in fields:
            return fields[name]
    return None


def _field_key_matches(key, name):
    cls = type(key)
    if cls is np.str_:
        # An alias must agree with both the equality and the hash used by dict.
        return bool(key == name and hash(key) == hash(name))
    if any(cls is builtin for builtin in _NON_TEXT_FIELD_KEYS):
        return False
    equality = _field_key_method(cls, '__eq__')
    if not issubclass(cls, str):
        if equality is object.__eq__ or any(equality is base.__eq__ and issubclass(cls, base)
                                            for base in _NON_TEXT_KEY_BASES):
            return False
        return None
    # A reflected comparison from the built-in field name can still match
    # the text of a str subclass whose own comparison uses object identity.
    if equality is not str.__eq__ and equality is not object.__eq__:
        return None
    if not str.__eq__(key, name):
        return False
    return True if _field_key_method(cls, '__hash__') is str.__hash__ else None


def _dtype_mapping_field(fields, name, default):
    # A dictionary probe can compare its lookup key to an application-owned
    # key with the same hash. Such a key may also stand in for the field name.
    result = default
    for key, value in fields.items():
        matches = key == name if type(key) is str else _field_key_matches(key, name)
        if matches is None:
            return _UNVERIFIED_DTYPE_FIELD
        if matches:
            result = value
    return result


def _dtype_class_field(cls, name, default=None):
    # Bypass metaclass attribute lookup. inspect.getattr_static can also
    # consult class hashes and equality through its weak-reference cache.
    for parent in _TYPE_MRO.__get__(cls):
        namespace = _TYPE_NAMESPACE.__get__(parent)
        value = _dtype_mapping_field(namespace, name, _MISSING_DTYPE_FIELD)
        if value is not _MISSING_DTYPE_FIELD:
            return value
    return default


def _plain_dtype_metaclass(cls):
    meta = type(cls)
    return (meta is type or meta is ABCMeta
            or (_dtype_class_field(meta, '__getattribute__') is type.__getattribute__
                and _dtype_class_field(meta, '__dict__') is _TYPE_NAMESPACE))


def _registered_dtype_class(cls):
    if type(cls) is not type and type(cls) is not ABCMeta:
        return False
    module_name = _dtype_mapping_field(_TYPE_NAMESPACE.__get__(cls), '__module__', _MISSING_DTYPE_FIELD)
    if module_name is _MISSING_DTYPE_FIELD:
        module_name = cls.__module__  # A native pandas type may derive this from its type name.
    return (type(module_name) is str and (module_name == 'pandas' or module_name.startswith('pandas.'))
            and type(cls.__name__) is str and _pandas_implementation(cls))


def _is_column_dtype(value, pd):
    return any(base is np.dtype or base is pd.api.extensions.ExtensionDtype
               for base in _TYPE_MRO.__get__(type(value)))


def _stored_pandas_field(owner, name):
    """Return (value, is_class_descriptor) without binding application descriptors."""
    cls = type(owner)
    value = _dtype_class_field(cls, name, _MISSING_DTYPE_FIELD)
    if value is _UNVERIFIED_DTYPE_FIELD:
        return value, False
    if type(value) is MemberDescriptorType:
        try:
            return value.__get__(owner, cls), False
        except AttributeError:  # An empty slot takes precedence over the instance dictionary.
            return _missing_pandas_field(cls), False
        except TypeError:  # A slot borrowed from an unrelated class.
            return _UNVERIFIED_DTYPE_FIELD, False
    descriptor = type(value)
    getter = _dtype_class_field(descriptor, '__get__', _MISSING_DTYPE_FIELD)
    if getter is _UNVERIFIED_DTYPE_FIELD:
        return getter, False
    has_getter = getter is not _MISSING_DTYPE_FIELD
    if has_getter:
        setter = _dtype_class_field(descriptor, '__set__', _MISSING_DTYPE_FIELD)
        deleter = _dtype_class_field(descriptor, '__delete__', _MISSING_DTYPE_FIELD)
        if setter is not _MISSING_DTYPE_FIELD or deleter is not _MISSING_DTYPE_FIELD:
            return value, True
    if _TYPE_DICT_OFFSET.__get__(cls):
        storage = _dtype_class_field(cls, '__dict__')
        if (type(storage) is not GetSetDescriptorType or storage.__name__ != '__dict__'
                or not any(parent is storage.__objclass__ for parent in _TYPE_MRO.__get__(cls))):
            return _UNVERIFIED_DTYPE_FIELD, False
        state = storage.__get__(owner, cls)
        if type(state) is not dict:
            return _UNVERIFIED_DTYPE_FIELD, False
        stored = _dtype_mapping_field(state, name, _MISSING_DTYPE_FIELD)
        if stored is not _MISSING_DTYPE_FIELD:
            return stored, False
    if value is _MISSING_DTYPE_FIELD:
        return _missing_pandas_field(cls), False
    return value, has_getter


def _missing_pandas_field(cls):
    # Python can hand a missing field (including an uninitialized slot) to __getattr__.
    fallback = _dtype_class_field(cls, '__getattr__', _MISSING_DTYPE_FIELD)
    return _MISSING_DTYPE_FIELD if fallback is _MISSING_DTYPE_FIELD else _UNVERIFIED_DTYPE_FIELD


def _stored_ndarray_dtype(array, pd):
    cls = type(array)
    if cls is np.ndarray:
        return array.dtype
    if (not _plain_dtype_metaclass(cls)
            or _dtype_class_field(cls, '__getattribute__') is not np.ndarray.__getattribute__):
        return None
    declared, descriptor = _stored_pandas_field(array, 'dtype')
    if descriptor:
        return np.ndarray.dtype.__get__(array) if declared is np.ndarray.dtype else None
    return declared if _is_column_dtype(declared, pd) else None


class _UnverifiedPandasField(Exception):
    """A stock getter would need application code to read a backing field."""


class _PandasDtypeStorage:
    """Expose physical fields to a pandas dtype getter without dispatching to application code."""

    def __init__(self, array, pd, base):
        self._source_array = array
        self._pandas = pd
        self._base = base
        self.returned_dtypes = {}

    def __getattr__(self, name):
        value, descriptor = _stored_pandas_field(self._source_array, name)
        if value is _MISSING_DTYPE_FIELD:
            raise AttributeError(name)
        if descriptor:
            if (type(value) is not GetSetDescriptorType or not _registered_dtype_class(value.__objclass__)
                    or value is not _dtype_class_field(self._base, name)):
                raise _UnverifiedPandasField(name)
            try:
                value = value.__get__(self._source_array)
            except AttributeError:
                if _missing_pandas_field(type(self._source_array)) is _MISSING_DTYPE_FIELD:
                    raise
                raise _UnverifiedPandasField(name) from None
        if value is None or type(value) is np.ndarray or issubclass(type(value), np.dtype):
            return value
        if issubclass(type(value), np.ndarray):
            dtype = _stored_ndarray_dtype(value, self._pandas)
            if issubclass(type(dtype), np.dtype):
                # A pandas getter may use its buffer's dtype. Keep all other
                # operations on this application-defined buffer out of the getter.
                return SimpleNamespace(dtype=dtype)
            raise _UnverifiedPandasField(name)
        if (type(value) is type or type(value) is ABCMeta) and _registered_dtype_class(value):
            return value
        if _is_column_dtype(value, self._pandas):
            if _registered_dtype_class(type(value)):
                return value
            # A stock getter can return a stored application dtype unchanged.
            # Keep the actual object out of any computation inside that getter.
            token = object()
            self.returned_dtypes[token] = value
            return token
        raise _UnverifiedPandasField(name)


def _stored_column_dtype(array, pd):
    cls = type(array)
    if issubclass(cls, np.ndarray):
        return _stored_ndarray_dtype(array, pd)
    if not _plain_dtype_metaclass(cls):
        return None
    # An independent frame export can bypass arbitrary extension backing. Only
    # inspect a declared dtype or run the stock getter against safe fields.
    mro = _TYPE_MRO.__get__(cls)
    base = next((parent for parent in mro if _registered_dtype_class(parent)), None)
    if base is None or _dtype_class_field(cls, '__getattribute__') is not _dtype_class_field(base, '__getattribute__'):
        return None
    declared, descriptor = _stored_pandas_field(array, 'dtype')
    if not descriptor:
        return declared if _is_column_dtype(declared, pd) else None
    if declared is not _dtype_class_field(base, 'dtype'):
        return None
    if type(declared) is not property:
        if not _registered_dtype_class(type(declared)) or not hasattr(declared, 'fget'):
            return None
        # pandas cache_readonly consults the instance's cache before its getter.
        cache, cache_descriptor = _stored_pandas_field(array, '_cache')
        if cache_descriptor:
            return None
        if type(cache) is dict:
            cached = _dtype_mapping_field(cache, 'dtype', _MISSING_DTYPE_FIELD)
            if cached is not _MISSING_DTYPE_FIELD:
                return cached if _is_column_dtype(cached, pd) else None
        elif cache is None or cache is _MISSING_DTYPE_FIELD:
            # cache_readonly initializes this cache before running its getter.
            if _dtype_class_field(cls, '__setattr__') is not object.__setattr__:
                return None
        else:
            return None
    try:
        storage = _PandasDtypeStorage(array, pd, base)
        dtype = declared.fget(storage)
    except (_UnverifiedPandasField, AttributeError, KeyError, TypeError, ValueError, NotImplementedError):
        return None
    if type(dtype) is object:
        return storage.returned_dtypes.get(dtype)
    return dtype if _is_column_dtype(dtype, pd) else None


_UNVERIFIED_FRAME_DTYPES = object()


def _physical_block_columns(block, internals):
    # Use pandas' stored placement even if a custom block overrides mgr_locs.
    if not issubclass(type(block), internals.Block):
        return None
    placement = internals.Block._mgr_locs.__get__(block)
    if type(placement) is not internals.BlockPlacement:
        return None
    indexer = placement.indexer
    if type(indexer) is slice:
        # BlockPlacement normalizes finite slices, including reversed positions.
        return range(indexer.start, -1 if indexer.stop is None else indexer.stop, indexer.step)
    return np.ndarray.view(indexer, type=np.ndarray)


def pandas_feature_dtypes(frame):
    """Snapshot physical column dtypes without executing a custom frame projection."""
    pd = sys.modules.get('pandas')
    cls = type(frame)
    if pd is None or not any(base is pd.DataFrame for base in _TYPE_MRO.__get__(cls)):
        return None
    if cls is pd.DataFrame:
        state = vars(frame)
        manager = _dtype_mapping_field(state, '_mgr', None) if type(state) is dict else None
    elif (not _plain_dtype_metaclass(cls)
          or _dtype_class_field(cls, '__getattribute__') is not pd.DataFrame.__getattribute__):
        return _UNVERIFIED_FRAME_DTYPES
    else:
        manager, descriptor = _stored_pandas_field(frame, '_mgr')
        if descriptor:
            return _UNVERIFIED_FRAME_DTYPES
    if not _registered_dtype_class(type(manager)):
        return _UNVERIFIED_FRAME_DTYPES

    blocks = getattr(manager, 'blocks', None)
    if blocks is None:  # pandas 2.x ArrayManager stores columns in order.
        arrays = manager.arrays
        if type(arrays) is not list and type(arrays) is not tuple:
            return _UNVERIFIED_FRAME_DTYPES
        return tuple(_stored_column_dtype(array, pd) for array in arrays)
    # Accessing manager.blknos when uncached asks both frame axes for their
    # lengths. The block placements already contain all physical column positions.
    positions = [_physical_block_columns(block, pd._libs.internals) for block in blocks]
    if any(columns is None for columns in positions):
        return _UNVERIFIED_FRAME_DTYPES
    dtypes = [_stored_column_dtype(block.values, pd) if _registered_dtype_class(type(block)) else None
              for block in blocks]
    width = sum(map(len, positions))
    if len(blocks) == 1 and type(positions[0]) is range and positions[0] == range(width):
        return (dtypes[0],) * width
    ordered = [None] * width
    for columns, dtype in zip(positions, dtypes):
        for column in columns:
            if not 0 <= column < width:
                return _UNVERIFIED_FRAME_DTYPES
            ordered[column] = dtype
    return tuple(ordered)


def checkpoint_feature_dtype_status(original_dtypes, prepared):
    """Report (changed, unverified) for physical pandas dtypes compared by column position."""
    if original_dtypes is None:
        return False, False  # Non-pandas input.
    if original_dtypes is _UNVERIFIED_FRAME_DTYPES:
        return False, True
    unverified = (len(original_dtypes) != prepared.shape[1]
                  or any(dtype is None for dtype in original_dtypes))
    named = not isinstance(prepared, np.ndarray)
    projected = prepared.dtypes if named else repeat(prepared.dtype, prepared.shape[1])
    for source, observed in zip(original_dtypes, projected):
        if source is None:
            continue
        if named and isinstance(observed, np.dtype) and not observed.isnative:
            # feature_view normalizes named nonnative buffers for the estimator.
            observed = observed.newbyteorder('=')
        if source is observed:
            continue
        if type(source) is not type(observed) or source != observed:
            return True, unverified
        if isinstance(source, np.dtype):
            # Equal NumPy dtypes can expose different byte-order markers,
            # built-in status or scientific metadata to a transformer.
            try:
                if _array_format(source) != _array_format(observed):
                    return True, unverified
            except _UnavailableLabelIdentity:
                # An unrepresentable source annotation cannot survive in an
                # admitted checkpoint. The prepared matrix has its own checks.
                return True, unverified
    return False, unverified


def own_held_out_data(X, y, *, checkpointing):
    """Snapshot the observations used for held-out scoring and its identity."""
    if not checkpointing:
        features = _prediction_features(X, checkpointing=False)
        if issparse(y):
            return features, y.copy()
        return features, snapshot_scoring_target(y, copy_array=_owned_scoring_array)
    y = checkpoint_input(y, 'held-out labels')
    features = _prediction_features(X, checkpointing=True)
    target = preserve_text_sequence(y)
    target = _owned_scoring_array(target, subok=has_sparse_text_domain(target))
    check_consistent_length(features, target)
    return features, target


def _owned_scoring_array(target, *, subok=True):
    target = owned_data_array(target, subok=subok)
    if target.dtype.kind == 'O':
        # Copying object storage alone leaves nested labels shared with the caller.
        values = np.asarray(target)
        copies = {}
        for i, item in enumerate(values.flat):
            if id(type(item)) in _LABEL_CONTAINERS:
                values.flat[i] = _own_label_cell(item, copies)
    target.setflags(write=False)
    return target


def array_fingerprint(values, *, labels=False, include_format=True, canonical_padding=False):
    array = np.asarray(values)
    digest = hashlib.sha256()
    native_strings = labels and array.dtype.kind == 'T'
    # StringDType.str invokes repr on a caller-supplied missing-value marker.
    identity = {'shape': list(array.shape), 'dtype': 'StringDType' if native_strings else array.dtype.str}
    digest.update(json.dumps(identity, sort_keys=True).encode('utf-8'))
    # Row-major and column-major reductions can round differently on the
    # same values. Bind the layout the fitted or scoring estimator receives.
    if include_format:
        digest.update(json.dumps(array.strides).encode('ascii'))
        if not native_strings:
            digest.update(json.dumps(_array_format(array.dtype), ensure_ascii=False).encode('utf-8', 'surrogatepass'))
    if array.dtype.hasobject:
        # Object pointers are not stable data identities. Serialize values for
        # hashing only; the record contains the resulting digest, not the data.
        sparse_text = has_sparse_text_domain(values)
        if native_strings:
            payload = _native_string_identity(array, include_format)
        elif sparse_text:
            # These rows use the sparse target's paired scoring rule. A plain
            # object array containing the same scalars has a different domain.
            digest.update(b'sparse-text-observations-v2\0')
            payload = [_object_label_identity(v) for v in array.flat]
        elif labels and array.dtype.kind == 'O':
            digest.update(b'typed-object-labels-v1\0')
            parents = set()
            payload = [_label_identity(v, parents, include_format) for v in array.flat]
        else:
            payload = json_safe(array.tolist())
        digest.update(json.dumps(payload, sort_keys=True,
                                 ensure_ascii=False, allow_nan=False).encode('utf-8', 'surrogatepass'))
    else:
        if canonical_padding and _PADDED_X87 and array.dtype.char in 'gG':
            contiguous = owned_data_array(array, order='C')
        else:
            contiguous = np.ascontiguousarray(array)
        digest.update(contiguous.reshape(-1).view(np.uint8))
    return {**identity, 'sha256': digest.hexdigest()}


def _array_format(dtype):
    """Describe the public scalar type, byte order and literal scientific metadata."""
    if (dtype.fields is not None or dtype.subdtype is not None or dtype.kind not in 'biufcOSUmM'
            or type(dtype) is not type(np.dtype(dtype.char))):
        raise _UnavailableLabelIdentity('Checkpoint data require a plain NumPy dtype.')
    metadata = None
    if dtype.metadata is not None:
        metadata = []
        literal_types = (str, int, float, bool, bytes, type(None))
        for key, value in dtype.metadata.items():
            cls = type(value)
            if type(key) is not str or not any(cls is literal for literal in literal_types):
                raise _UnavailableLabelIdentity('Checkpoint dtype metadata require text keys and immutable '
                                                'scalar values (text, bytes, integer, float, bool or None).')
            if cls is float:
                value = struct.pack('>d', value).hex()
            elif cls is bytes:
                value = value.hex()
            elif cls is int:
                value = hex(value)
            metadata.append([key, cls.__name__, value])
    return [dtype.char, dtype.byteorder, dtype.isbuiltin, metadata]


class _FoldArray:
    """Send owned dense data as bytes so joblib can memmap it without changing its dtype."""

    def __init__(self, array, names=None):
        self.names = names
        self.shape, self.strides = array.shape, array.strides
        self.storage = array.ravel(order='K').view(np.uint8)
        dtype = array.dtype
        char, order, builtin, _ = _array_format(dtype)
        code = dtype.str if dtype.kind in 'SUmM' else char
        metadata = None if dtype.metadata is None else dict(dtype.metadata)
        self.descriptor = code, order, builtin, metadata

    def as_input(self):
        code, order, builtin, metadata = self.descriptor
        dtype = np.dtype(code)
        if dtype.byteorder != order or dtype.isbuiltin != builtin:
            dtype = dtype.newbyteorder(order)
        if metadata is not None:
            dtype = np.dtype(dtype, metadata=metadata)
        if dtype.byteorder != order or dtype.isbuiltin != builtin:
            raise ValueError('Cannot restore the checkpoint input dtype in this worker.')
        values = np.ndarray(self.shape, dtype=dtype, buffer=self.storage, strides=self.strides)
        values.setflags(write=False)
        if self.names is None:
            return values
        import pandas as pd
        frame = pd.DataFrame(values, columns=pd.Index(self.names, dtype=object), copy=False)
        if _array_format(np.asarray(frame).dtype) != _array_format(dtype):
            raise ValueError('Cannot restore the named checkpoint input dtype in this worker.')
        return frame


def feature_names(X):
    """Return the ordered text labels of a pandas frame, or None for positional data."""
    pd = sys.modules.get('pandas')
    if pd is None or not isinstance(X, pd.DataFrame):
        return None
    if isinstance(X.columns, (pd.RangeIndex, pd.MultiIndex)):
        return None
    labels = X.columns.to_numpy(dtype=object, copy=False)
    names = tuple(str.__str__(label) for label in labels if isinstance(label, str))
    if names and len(names) != len(labels):
        raise TypeError('Feature names must all be strings when any column name is a string.')
    if len(set(names)) != len(names):
        raise ValueError('Named feature columns must be unique.')
    return names or None


def check_feature_order(X_train, X_test):
    """Check held-out column order and return the original training schema."""
    train = feature_names(X_train)
    _check_prediction_order(train, X_test)
    return train


def _check_prediction_order(training_names, X):
    names = feature_names(X)
    if training_names is not None and names is not None and training_names != names:
        raise ValueError('Held-out columns must have the same names in the same order as training.')


def normalize_plain_frame(X, *, to_workers=False):
    # The noncheckpoint runner passes arbitrary estimators their original
    # DataFrame subclass, whose dtype-aware conversion can be significant.
    pd = sys.modules.get('pandas')
    if pd is None or not isinstance(X, pd.DataFrame):
        return X
    if type(X) is not pd.DataFrame:
        if (to_workers and not isinstance(X.columns, (pd.RangeIndex, pd.MultiIndex))
                and any(isinstance(name, np.str_) and str.endswith(name, '\0') for name in X.columns)):
            raise ValueError("Before parallel CV, convert trailing-NUL NumPy column names "
                             "on the training DataFrame subclass to built-in strings with "
                             "str.__str__(name), or use jobs=1.")
        return X
    result = normalize_feature_frame(X)
    if result is not X:
        result.columns.name = X.columns.name
        result.attrs = X.attrs
        result.flags.allows_duplicate_labels = X.flags.allows_duplicate_labels
    return result


def _pandas_physical_storage(array, pd):
    if isinstance(array, pd.arrays.SparseArray):
        # from_spmatrix can preserve a MaskedArray as the explicit values.
        return (array.sp_values,)
    if isinstance(array, (pd.arrays.IntegerArray, pd.arrays.FloatingArray, pd.arrays.BooleanArray)):
        return (array._data, array._mask)
    if isinstance(array, (pd.Categorical, pd.arrays.StringArray, pd.arrays.NumpyExtensionArray,
                          pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray, pd.arrays.PeriodArray)):
        # In particular, categorical codes and string values can retain a
        # NumPy mask that their public dense conversion discards.
        return (array._ndarray,)
    if isinstance(array, pd.arrays.IntervalArray):
        return (array._left, array._right)
    return ()


def _arrow_storage_error(array, role):
    issue = dense_arrow_storage_issue(array)
    if issue == 'masked':
        return _masked_input_error(role)
    if issue == 'nested':
        return _UnavailableLabelIdentity(
            f'Checkpoint {role} require flat Arrow scalar storage. Prepare explicit dense values '
            'before checkpointing, or use checkpointing=False.')
    return None


def _pandas_array_storage_error(array, role, pd, storage):
    if any(isinstance(buffer, np.ma.MaskedArray) for buffer in storage):
        return _masked_input_error(role)
    if type(array) is pd.Categorical:
        codes = storage[0]
        if type(codes) in (np.ndarray, np.memmap) and codes.size and np.ndarray.min(codes) < 0:
            return _masked_input_error(role)
    if isinstance(array, (pd.arrays.IntegerArray, pd.arrays.FloatingArray, pd.arrays.BooleanArray)):
        bitmap = storage[1]
        if type(bitmap) in (np.ndarray, np.memmap) and np.ndarray.any(bitmap):
            return _masked_input_error(role)
    if isinstance(array, pd.arrays.ArrowExtensionArray):
        physical = pd.arrays.ArrowExtensionArray.__arrow_array__(array)
        return _arrow_storage_error(physical, role)
    return None


def _check_array_mask(value, role):
    if isinstance(value, np.ma.MaskedArray):
        raise _masked_input_error(role)
    return value


def _masked_input_error(role):
    return _UnavailableLabelIdentity(
        f'Masked {role} cannot be represented by a dense checkpoint. Prepare explicit dense values '
        'before checkpointing, or use checkpointing=False for estimators and scorers that support the mask.')


_ARRAY_HOOKS = ('__array__', '__array_interface__', '__array_struct__', '__buffer__',
                '__getattr__', '__getattribute__')


def _pandas_implementation(cls):
    module = sys.modules.get(cls.__module__)
    return (module is not None and (cls.__module__ == 'pandas' or cls.__module__.startswith('pandas.'))
            and vars(module).get(cls.__name__) is cls)


def _pandas_feature_arrays(value, pd):
    """Inspect physical blocks without calling a column's dtype or conversion hooks."""
    if isinstance(value, (pd.DataFrame, pd.Series)):
        manager = getattr_static(value, '_mgr', None)
        if not _pandas_implementation(type(manager)):
            return None
        # pandas' block and array managers both expose their stored arrays.
        # An unknown manager or block cannot certify what a frame projects.
        blocks = getattr(manager, 'blocks', ())
        if any(not _pandas_implementation(type(block)) for block in blocks):
            return None
        arrays = getattr(manager, 'arrays', None)
        return arrays if type(arrays) in (list, tuple) else None
    if isinstance(value, pd.Index):
        if isinstance(value, pd.RangeIndex):
            return ()
        data = getattr_static(value, '_data', None)
        return (data,) if isinstance(data, (np.ndarray, pd.api.extensions.ExtensionArray)) else None
    return (value,)


def _pandas_valid_value_becomes_missing(array, pd):
    # The physical audit has already ruled out masks and custom storage.
    # These pandas columns can still mark an IEEE NaN or NumPy NaT as valid.
    codes = None
    if type(array) is pd.Categorical:
        if not len(array) or type(array.categories) is pd.RangeIndex:
            return False
        codes, array = array.codes, array.categories._data
    elif not isinstance(array, (pd.arrays.FloatingArray, pd.arrays.ArrowExtensionArray)):
        return False

    if isinstance(array, pd.arrays.ArrowExtensionArray):
        physical = pd.arrays.ArrowExtensionArray.__arrow_array__(array)
        pa = sys.modules['pyarrow']
        dtype = physical.type
        while pa.types.is_dictionary(dtype):
            dtype = dtype.value_type
        if not (pa.types.is_floating(dtype) or pa.types.is_timestamp(dtype)
                or pa.types.is_duration(dtype) or pa.types.is_date64(dtype)):
            return False
        # NumPy reads the selected dictionary values. For a direct column,
        # each chunk can be inspected without joining the entire column.
        parts = physical.iterchunks() if codes is None else (physical,)
    else:
        if array.dtype.kind not in 'fcmM':
            return False
        if type(array) is pd.arrays.FloatingArray:
            array = array._data
        elif type(array) in (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray):
            array = array._ndarray
        parts = (array,)

    for part in parts:
        values = np.asarray(part)
        if values.dtype.kind in 'fcmM':
            missing = np.isnan(values)
            if missing.any() and (codes is None or missing[codes].any()):
                return True
    return False


def _pandas_feature_storage_error(arrays, pd, role='features'):
    def custom_storage_error():
        action = ('Prepare the intended values with their original column names' if role == 'features'
                  else 'Prepare the intended class labels explicitly')
        return _UnavailableLabelIdentity(
            f'Checkpoint {role} with custom pandas extension storage require an explicit dense matrix. '
            f'{action}, or use checkpointing=False.')

    if arrays is None:
        return custom_storage_error()
    pending = list(arrays)
    seen_categories = set()
    while pending:
        array = pending.pop()
        if isinstance(array, np.ndarray):
            if isinstance(array, np.ma.MaskedArray):
                return _masked_input_error(role)
            if type(array) not in (np.ndarray, np.memmap):
                return custom_storage_error()
            continue
        if not isinstance(array, pd.api.extensions.ExtensionArray) or not _pandas_implementation(type(array)):
            return custom_storage_error()
        state = getattr(array, '__dict__', {})
        if not state.keys().isdisjoint((*_ARRAY_HOOKS, 'astype', 'to_numpy', 'isna', 'take')):
            return custom_storage_error()
        storage = _pandas_physical_storage(array, pd)
        # A pandas release can add a storage format whose dense projection
        # drops validity. Admit a format only once its storage is understood.
        if not storage and not isinstance(array, pd.arrays.ArrowExtensionArray):
            return custom_storage_error()
        error = _pandas_array_storage_error(array, role, pd, storage)
        if error is not None:
            return error
        pending.extend(storage)
        if isinstance(array, pd.Categorical) and id(array) not in seen_categories:
            seen_categories.add(id(array))
            levels = array.categories
            nested = _pandas_feature_arrays(levels, pd) if _pandas_implementation(type(levels)) else None
            if nested is None:
                return custom_storage_error()
            pending.extend(nested)
    if any(_pandas_valid_value_becomes_missing(array, pd) for array in arrays):
        return _UnavailableLabelIdentity(
            f'Pandas {role} mark a NaN or NaT as observed where the dense checkpoint marks it missing. '
            'Prepare explicit dense values before checkpointing, or use checkpointing=False.')
    return None


def _integer_values_lose_precision(values, dtype):
    """Whether any native integer cannot survive the selected real or complex dtype."""
    values = np.asarray(values)
    precision = np.finfo(dtype)
    bits = precision.nmant + 1
    signed = values.dtype.kind == 'i'
    width = values.dtype.itemsize * 8 - signed
    if not values.size or width <= bits:
        return False
    if int(values.max()) <= 2**bits and (not signed or int(values.min()) >= -(2**bits)):
        return False
    with np.errstate(over='ignore', invalid='ignore'):
        real = values.astype(precision.dtype)
        # The rounded upper endpoint is outside the integer range. Check it
        # before casting back, and compare only operands of the same integer dtype.
        return bool(not np.isfinite(real).all() or np.any(real >= float(2**width))
                    or not np.array_equal(real.astype(values.dtype), values))


def _integer_scalar_loses_precision(value, dtype):
    if not isinstance(value, (int, np.integer)) or isinstance(value, np.timedelta64):
        return False
    try:
        with np.errstate(over='ignore', invalid='ignore'):
            real = np.finfo(dtype).dtype.type(value)
        return not np.isfinite(real) or int(real) != int(value)
    except OverflowError:
        return True


def _pandas_integer_projection_loses(array, dtype, pd):
    if isinstance(array, pd.arrays.SparseArray):
        array = array.sp_values
    if isinstance(array, pd.Categorical):
        levels = array.categories
        if levels.dtype.kind not in 'iuO' and not isinstance(levels.dtype, pd.SparseDtype):
            return False
        # Scalar lookup preserves sparse fills and points that a dense take
        # of the category catalogue could already have rounded.
        return any(_integer_scalar_loses_precision(levels[int(code)], dtype)
                   for code in np.unique(array.codes))
    if isinstance(array, pd.arrays.ArrowExtensionArray):
        physical = pd.arrays.ArrowExtensionArray.__arrow_array__(array)
        return _arrow_integer_projection_loses(physical, dtype, sys.modules['pyarrow'])
    return array.dtype.kind in 'iu' and _integer_values_lose_precision(array, dtype)


def _sparse_number_matches(observed, actual):
    # Comparing a NumPy float to an integer can round the integer operand.
    # Compare finite components as exact ratios, including extended precision.
    def component(x):
        if isinstance(x, (bool, int, np.bool_, np.integer)):
            return int(x), 1
        if np.isnan(x):
            return 'nan'
        if np.isinf(x):
            return '-inf' if x < 0 else 'inf'
        if x == 0 and np.signbit(x):
            return '-0'
        return x.as_integer_ratio()

    if (not isinstance(observed, (bool, int, float, complex, np.bool_, np.number))
            or isinstance(observed, np.timedelta64)):
        return False
    return component(observed.real) == component(actual.real) and component(observed.imag) == component(actual.imag)


def _pandas_projection_loses_values(value, arrays, projected, pd):
    dtype = projected.dtype
    if dtype.kind not in 'biufc':
        return False
    if dtype.kind in 'fc' and any(_pandas_integer_projection_loses(array, dtype, pd) for array in arrays):
        return True
    # Sparse fills can differ from the dtype of the stored points. Expansion
    # of a sparse category index can also round levels before the final cast.
    if not any(isinstance(a, pd.arrays.SparseArray) and a.sp_index.ngaps
               or isinstance(a, pd.Categorical) and isinstance(a.categories.dtype, pd.SparseDtype) for a in arrays):
        return False
    if isinstance(value, pd.DataFrame):
        manager = getattr_static(value, '_mgr')
        if projected.shape != (manager.shape[1], manager.shape[0]):
            return False
        columns = ((manager.iget_values(i), projected[:, i]) for i in range(projected.shape[1]))
    else:
        columns = ((arrays[0], projected),)
    for column, dense in columns:
        if dense.shape != column.shape:
            continue
        if isinstance(column, pd.arrays.SparseArray) and column.sp_index.ngaps:
            index = column.sp_index
            # Before the first fill, each row's stored-point index equals its row.
            row = bisect_left(range(index.npoints), True, key=lambda i: index.lookup(i) != i)
            if not _sparse_number_matches(column.fill_value, dense[row]):
                return True
        elif isinstance(column, pd.Categorical) and isinstance(column.categories.dtype, pd.SparseDtype):
            codes, positions = np.unique(column.codes, return_index=True)
            if any(not _sparse_number_matches(column.categories[int(code)], dense[row])
                   for code, row in zip(codes, positions)):
                return True
    return False


def _checkpoint_projection(value, role, *, storage_error=None, pandas_arrays=()):
    # Bind the selected representation once and keep raw-pointer owners alive.
    try:
        exported = memoryview(value)
    except Exception:
        # NumPy also tries array protocols if the buffer exporter declines.
        pass
    else:
        return np.asarray(exported)
    for name in ('__array_struct__', '__array_interface__', '__array__'):
        if storage_error is not None and name == '__array__':
            raise storage_error
        try:
            protocol = getattr(value, name)
        except AttributeError:
            continue
        if name == '__array_interface__' and isinstance(protocol, dict) and dict.get(protocol, 'mask') is not None:
            # NumPy's dense conversion ignores the declared validity map.
            raise _masked_input_error(role)
        provider = SimpleNamespace(owner=value, **{name: protocol})
        projected = _check_array_mask(np.asanyarray(provider), role)
        if (name == '__array__' and pandas_arrays
                and _pandas_projection_loses_values(value, pandas_arrays, projected, sys.modules['pandas'])):
            raise _UnavailableLabelIdentity(
                'The common pandas feature dtype changes an observed value. Prepare '
                'exact dense values with their original column names, or use checkpointing=False.')
        return projected
    return NotImplemented


def _arrow_integer_projection_loses(column, dtype, pa):
    source = column.type
    while pa.types.is_dictionary(source):
        source = source.value_type
    if not pa.types.is_integer(source):
        return False
    chunks = column.iterchunks() if isinstance(column, pa.ChunkedArray) else (column,)
    # Conversion of each dictionary chunk selects its observed values, leaving
    # unreferenced levels out of the precision check.
    return any(_integer_values_lose_precision(np.asarray(chunk), dtype) for chunk in chunks)


def _positional_integer_projection_loses(source, dtype):
    if isinstance(source, np.ndarray):
        array = np.asarray(source)
        return array.dtype.kind in 'iu' and _integer_values_lose_precision(array, dtype)
    if type(source) in (list, tuple, range):
        return any(_positional_integer_projection_loses(item, dtype) for item in source)
    return _integer_scalar_loses_precision(source, dtype)


def _positional_precision_error(role):
    return _UnavailableLabelIdentity(
        f'The dense checkpoint dtype for {role} loses precision for an observed integer. '
        'Prepare exact dense values, or use checkpointing=False.')


def checkpoint_input(values, role, *, own_features=False):
    """Capture positional inputs once, checking the representation actually used."""
    if type(values) is np.ndarray:
        return owned_data_array(values) if own_features else values
    pd = sys.modules.get('pandas')
    pa = sys.modules.get('pyarrow')
    parents = set()

    def capture(value):
        cls = type(value)
        if isinstance(value, (np.generic, int, float, complex, str, bytes, bytearray, Decimal, Fraction, range)):
            return value
        if isinstance(value, np.ndarray):
            return _check_array_mask(value, role)
        if pa is not None and isinstance(value, (pa.Array, pa.ChunkedArray, pa.Table, pa.RecordBatch)):
            columns = value.columns if isinstance(value, (pa.Table, pa.RecordBatch)) else (value,)
            for column in columns:
                error = _arrow_storage_error(column, role)
                if error is not None:
                    raise error
            if cls in (pa.Table, pa.RecordBatch):
                # A native table can combine an exact integer column and a
                # floating column into a single already-rounded array.
                projected = _checkpoint_projection(value, role)
                if projected is not NotImplemented:
                    if projected.dtype.kind in 'fc' and any(
                            _arrow_integer_projection_loses(column, projected.dtype, pa) for column in columns):
                        raise _positional_precision_error(role)
                    return projected
        if pd is not None and isinstance(value, (pd.DataFrame, pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
            # Inherited pandas storage carries its native masks. An explicit
            # subclass projection may select unrelated, fully observed data.
            # A multicolumn target is assembled from pandas blocks just like a
            # feature matrix. The vector-label selector handles a single column.
            if role == 'features' or (isinstance(value, pd.DataFrame)
                                      and len(pd.DataFrame.columns.__get__(value)) > 1):
                arrays = _pandas_feature_arrays(value, pd)
                storage_error = _pandas_feature_storage_error(arrays, pd, role)
                if storage_error is not None:
                    # __array__ can delegate to pandas block conversion, which
                    # may discard a column's validity before returning.
                    return _checkpoint_projection(value, role, storage_error=storage_error)
            if role != 'features':
                try:
                    # A pandas target can also supply a row of column-shaped
                    # labels. Its dense array protocol can erase level masks.
                    return preserve_text_sequence(value, require_unmasked_pandas=True)
                except np.ma.MaskError as error:
                    raise _masked_input_error(role) from error
                except UnsupportedArrowStorage as error:
                    raise _UnavailableLabelIdentity(
                        f'Checkpoint {role} require flat Arrow scalar storage. Prepare explicit dense values '
                        'before checkpointing, or use checkpointing=False.') from error
            if (cls is pd.DataFrame and not parents and vars(value).keys().isdisjoint(_ARRAY_HOOKS)
                    and len(arrays) == 1 and isinstance(arrays[0], np.ndarray)):
                return value
            projected = _checkpoint_projection(value, role, pandas_arrays=arrays)
            return capture(list(value)) if projected is NotImplemented else projected
        if cls not in (list, tuple, deque, UserList):
            projected = _checkpoint_projection(value, role)
            if projected is not NotImplemented:
                return projected
            if (not hasattr(cls, '__len__') or not hasattr(cls, '__getitem__')
                    or isinstance(value, Mapping) or issparse(value)):
                return value
        key = id(value)
        if key in parents:
            raise _UnavailableLabelIdentity(f'Cannot snapshot cyclic checkpoint {role}.')
        parents.add(key)
        try:
            # Consume each positional source once. NumPy's later conversion
            # sees these captured rows, including the selected nested providers.
            source = value.copy() if cls is list else value
            if cls in (list, tuple) and source and (scalar := type(source[0])) in (int, float, bool, complex, str, bytes):
                if all(map(is_, map(type, source), repeat(scalar))):
                    return source
            rows = [capture(row) for row in source]
        finally:
            parents.remove(key)
        return tuple(rows) if cls is tuple else rows

    try:
        captured = capture(values)
        if type(captured) not in (list, tuple, range):
            return owned_data_array(captured) if own_features else captured
        # The label selector can keep full-width integers in a native or
        # object vector. Inspect the dtype that will actually be stored.
        selected = captured if role == 'features' else preserve_text_sequence(captured)
        dense = owned_data_array(selected) if own_features else np.asarray(selected)
        if dense.dtype.kind in 'fc':
            # Any rounded integer lands at or beyond this exact binary bound.
            # Skip the Python walk for ordinary small feature and label values.
            limit = 2 ** (np.finfo(dense.dtype).nmant + 1)
            real = dense.real
            if (np.fmax.reduce(real, axis=None, initial=0) >= limit
                    or np.fmin.reduce(real, axis=None, initial=0) <= -limit):
                if _positional_integer_projection_loses(captured, dense.dtype):
                    raise _positional_precision_error(role)
        return dense if role == 'features' else selected
    except RecursionError as error:
        raise _UnavailableLabelIdentity(f'Cannot snapshot deeply nested checkpoint {role}.') from error


class FeatureMatrix:
    """Own the checkpoint's dense positional values and optional column order."""

    def __init__(self, X):
        self.names = feature_names(X)
        self.values = checkpoint_input(X, 'features', own_features=True)
        if self.values.ndim != 2 or self.values.dtype.hasobject:
            raise ValueError('Checkpointed examples require dense numeric X for both training and held-out scoring.')
        if self.names is not None and (self.values.ndim != 2 or self.values.shape[1] != len(self.names)):
            raise ValueError('Named feature columns must match the width of the numerical matrix.')
        self.values.setflags(write=False)

    def as_input(self):
        if self.names is None:
            return self.values
        import pandas as pd
        # A fresh schema prevents mutations of a returned frame from renaming
        # the owned matrix. Fold indices always refer to positions in it.
        return pd.DataFrame(self.values, columns=pd.Index(self.names, dtype=object), copy=False)


def feature_view(X, rows=None, *, columns=None, for_estimator=False):
    """Select positional rows and optional fold columns, preserving named inputs."""
    if columns is not None and rows is None:
        rows = np.arange(len(X))
    selection = rows if columns is None else np.ix_(rows, columns)
    if isinstance(X, np.ndarray):
        return X if rows is None else X[selection]
    values = X.to_numpy(copy=False)
    if rows is None and (not for_estimator or values.dtype.isnative):
        return X
    index = X.index
    if rows is not None:
        # Fold indices use integer advanced indexing, which owns its buffer.
        values = values[selection]
        index = index.take(rows)
    if for_estimator and not values.dtype.isnative:
        # Older pandas cannot select columns from non-native numeric blocks.
        # Keep the original matrix untouched for checkpoint fingerprints.
        values = values.byteswap(inplace=rows is not None).view(values.dtype.newbyteorder('='))
        if rows is None:
            values.setflags(write=False)
    import pandas as pd
    names = X.columns.copy(deep=True) if columns is None else X.columns.take(columns)
    return pd.DataFrame(values, index=index, columns=names, copy=False)


def _prediction_features(X, *, checkpointing):
    return FeatureMatrix(X).as_input() if checkpointing else normalize_plain_frame(X)


def predict_adaptive_result(result, X):
    """Predict on a batch using the fitted adaptive result's held-out input rules.

    A checkpointed result constructs a new dense matrix using this batch's
    common dtype. A fresh result keeps estimator-facing containers and dtypes.
    When both training and query features have text names, their order must
    match. The fitted pipeline remains available as result['model']. A
    predictor that modifies its own state can give different predictions
    on successive calls with equivalent inputs.
    """
    model = result.get('model')
    if model is None:
        raise ValueError('Prediction requires an adaptive result with a fitted model.')
    checkpointing = result['checkpointing']
    features = _prediction_features(X, checkpointing=checkpointing)
    _check_prediction_order(result['training_feature_names'], features)
    if checkpointing:
        # Held-out fingerprinting admits only supported dtype descriptors.
        # Check the prepared batch's descriptor without hashing its values.
        _array_format(np.asarray(features).dtype)
        features = feature_view(features, for_estimator=True)
    return model.predict(features)


def feature_schema_sha256(names):
    # Encode the text directly so a supplementary character stays distinct
    # from two literal surrogate code points when a receipt is read as JSON.
    text = json.dumps(list(names), ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


def data_fingerprint(X, y, *, required=True):
    """Identify the reported features and labels by their historical row-major value hashes."""
    return _data_fingerprint(X, y, required=required, include_format=False)


def checkpoint_data_fingerprint(X, y, *, required=True):
    """Also bind the scalar format and layout visible to a checkpointed estimator."""
    feature_source = X
    try:
        X = checkpoint_input(X, 'features')
        y = checkpoint_input(y, 'labels')
    except _UnavailableLabelIdentity:
        if required:
            raise
        return None
    return _data_fingerprint(X, y, required=required, include_format=True, feature_source=feature_source)


def _data_fingerprint(X, y, *, required, include_format, feature_source=None):
    try:
        features = array_fingerprint(X, include_format=include_format, canonical_padding=include_format)
    except _UnavailableLabelIdentity:
        if required:
            raise
        return None
    names = feature_names(X if feature_source is None else feature_source)
    if names is not None:
        # Bind the numerical snapshot to the exact text and order, including
        # trailing NULs and unpaired surrogates, without publishing the labels.
        digest = hashlib.sha256(b'named-feature-matrix-v1\0')
        digest.update(features['sha256'].encode('ascii'))
        digest.update(feature_schema_sha256(names).encode('ascii'))
        digest.update(sys.modules['pandas'].__version__.encode('utf-8'))
        features['sha256'] = digest.hexdigest()
    labels = preserve_text_sequence(y)
    try:
        target = array_fingerprint(labels, labels=True, include_format=include_format, canonical_padding=include_format)
    except _UnavailableLabelIdentity:
        if required:
            raise
        return None
    except RecursionError as error:
        if required:
            raise _UnavailableLabelIdentity('Cannot fingerprint this deeply nested class label') from error
        return None
    return {'X': features, 'y': target}


def _parameter_value(value):
    if isinstance(value, np.ndarray):
        # Reports describe arrays even when a scientific checkpoint cannot
        # certify their format. CV validates the fitted parameters separately.
        return {'array': array_fingerprint(value, include_format=False)}
    if isinstance(value, dict):
        return {str(key): _parameter_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_parameter_value(item) for item in value]
    return json_safe(value)


def parameter_snapshot(estimator):
    return {key: _parameter_value(value) for key, value in estimator.get_params(deep=True).items()}


def exception_message(error, *, catch=Exception):
    """Use BaseException only when formatting must preserve a primary failure."""
    try:
        return str.__str__(str(error))
    except catch:
        return 'Error message could not be formatted'


class NoFullyEligibleCandidateError(ValueError):
    """The completed search has no candidate eligible for ranking."""


def exception_details(error):
    if isinstance(error, IneligibleSubsetError):
        category = 'ineligible_subset'
    elif isinstance(error, IneligibleSelectionError):
        category = 'ineligible_selection'
    elif isinstance(error, NoFullyEligibleCandidateError):
        category = 'no_fully_eligible_candidate'
    elif isinstance(error, MemoryError):
        category = 'memory_error'
    elif isinstance(error, FloatingPointError):
        category = 'numerical_error'
    else:
        category = 'unexpected_error'
    details = {'category': category,
               'exception_type': type(error).__module__ + '.' + type(error).__qualname__,
               'message': exception_message(error, catch=BaseException)}
    try:
        context = failure_context(error)
        if context is not None:
            details['ensemble_failure_context'] = context
    except Exception:
        # Supplementary failure evidence must not replace the original error.
        pass
    try:
        notes = getattr(error, '__notes__', None)
    except Exception:
        return details
    # Bound existing diagnostic notes without invoking user-defined containers.
    # Python and the older-interpreter compatibility helper use plain lists.
    if type(notes) not in (list, tuple):
        return details
    kept = []
    truncated = len(notes) > 8
    for note in notes[:8]:
        if not isinstance(note, str):
            continue
        # Avoid custom __str__, length or slicing methods on a str subclass.
        plain = str.__str__(note)
        truncated = truncated or len(plain) > 1024
        kept.append(plain[:1024])
    if kept:
        details['exception_notes'] = kept
    if truncated:
        details['exception_notes_truncated'] = True
    return details


def record_failure(directory, error, *, phase, estimator, training_data):
    """Atomically append one uniquely named record without exposing input rows."""
    details = exception_details(error)
    if directory is None:
        return details
    path = Path(directory) / ('failure-' + uuid.uuid4().hex + '.json')
    try:
        payload = {**details, 'phase': phase, 'parameters': parameter_snapshot(estimator),
                   'training_data': training_data, 'pid': os.getpid(),
                   'timestamp_utc': datetime.now(timezone.utc).isoformat()}
        write_json_atomic(path, payload)
    except Exception as logging_error:
        # Preserve the original fit/scoring exception even if the disk is full.
        _warn_logging_failure(logging_error)
    return details


@single_estimator_fold_delegate
class CandidateEvaluator(ExactLabelClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    """Cloneable search adapter for explicitly ineligible training-row selections.

    Only IneligibleSelectionError (including IneligibleSubsetError) may be
    represented as an ineligible candidate.
    All other fit or prediction exceptions are recorded and propagated.
    """
    def __init__(self, estimator, error_policy='nan', failure_dir=None):
        self.estimator = estimator
        self.error_policy = error_policy
        self.failure_dir = failure_dir

    def _fit_candidate(self, candidate, X, y):
        """Fit one cloned candidate; specialized examples may dispatch its work."""
        return candidate.fit(X, y)

    # Metadata getters on a custom estimator or Pipeline can change prediction
    # state. Forward them only when requested. The cache uses the ordinary
    # fitted attribute names, including values saved by older evaluators.
    @cached_property
    def classes_(self):
        return np.asarray(self.estimator_.classes_)

    @cached_property
    def n_features_in_(self):
        return self.estimator_.n_features_in_

    def fit(self, X, y):
        for name in list(vars(self)):
            if name.endswith('_'):
                delattr(self, name)
        self.eligible_ = False
        self.failure_ = None
        if self.error_policy not in ('nan', 'raise'):
            raise ValueError("error_policy must be 'nan' or 'raise'.")
        self.training_data_ = None
        candidate = self.estimator
        try:
            y = preserve_text_sequence(y, mode='fit')
            self.training_data_ = data_fingerprint(X, y, required=False)
            if not getattr(self, '_use_checked_fit_clone', False):
                with candidate_clones(for_fit=True):
                    candidate = clone(self.estimator)
            self._fit_candidate(candidate, X, y)
        except Exception as error:
            self.failure_ = record_failure(
                self.failure_dir, error, phase='cv_fit', estimator=candidate,
                training_data=self.training_data_)
            if isinstance(error, IneligibleSelectionError) and self.error_policy == 'nan':
                return self
            raise
        self.estimator_ = candidate
        self.eligible_ = True
        return self

    def predict(self, X):
        if not getattr(self, 'eligible_', False) or not hasattr(self, 'estimator_'):
            if getattr(self, 'failure_', None):
                if self.failure_['category'] == 'ineligible_subset':
                    raise IneligibleSubsetError(self.failure_['message'])
                if self.failure_['category'] == 'ineligible_selection':
                    raise IneligibleSelectionError(self.failure_['message'])
            raise NotFittedError('The search candidate did not finish fitting successfully.')
        try:
            return self.estimator_.predict(X)
        except Exception as error:
            record_failure(self.failure_dir, error, phase='cv_predict',
                           estimator=self.estimator_, training_data=self.training_data_)
            raise


def eligible_accuracy(estimator, X, y):
    """NaN is reserved for an explicitly recorded ineligible subset or selection."""
    estimator.accuracy_counts_ = None
    if not estimator.eligible_:
        if estimator.failure_ and estimator.failure_['category'] in (
                'ineligible_subset', 'ineligible_selection'):
            return np.nan
        raise RuntimeError('The candidate has no eligible fitted model.')
    predictions = estimator.predict(X)
    try:
        y, predictions = classification_accuracy_targets(y, predictions)
        score = float(accuracy_score(y, predictions))
        actual, predicted = np.asarray(y), np.asarray(predictions)
        if actual.ndim == predicted.ndim == 1 and actual.shape == predicted.shape and len(actual):
            counts = {'correct': int(np.count_nonzero(actual == predicted)),
                      'n_validation': len(actual)}
            # Keep custom or unsupported scorer behavior unchanged. Counts are
            # evidence only for the unweighted one-label-per-row accuracy above.
            if float(accuracy_fraction(counts)) == score:
                estimator.accuracy_counts_ = counts
        return score
    except Exception as error:
        record_failure(estimator.failure_dir, error, phase='cv_scoring',
                       estimator=estimator.estimator_, training_data=estimator.training_data_)
        raise


ACCURACY_AGGREGATION = 'exact-mean-seeds-within-fold-then-folds-v1'


def accuracy_fraction(counts):
    """Validate recorded counts; never infer them from a rounded score."""
    if not isinstance(counts, dict) or set(counts) != {'correct', 'n_validation'}:
        raise ValueError('Accuracy evidence must contain correct and n_validation counts.')
    correct, size = counts['correct'], counts['n_validation']
    if (type(correct) is not int or type(size) is not int
            or size <= 0 or not 0 <= correct <= size):
        raise ValueError('Invalid accuracy counts.')
    return Fraction(correct, size)


def _fraction_record(value):
    return {'numerator': value.numerator, 'denominator': value.denominator}


def accuracy_evidence(seed_folds):
    """Exact equal-seed-within-fold, then equal-fold mean; missing stays unknown."""
    if not seed_folds or not seed_folds[0]:
        return None
    n_folds = len(seed_folds[0])
    if any(len(folds) != n_folds for folds in seed_folds):
        raise ValueError('Accuracy evidence has inconsistent fold counts.')
    if any(counts is None for folds in seed_folds for counts in folds):
        return None
    fractions = [[accuracy_fraction(counts) for counts in folds] for folds in seed_folds]
    means = [sum((folds[fi] for folds in fractions), Fraction()) / len(fractions)
             for fi in range(n_folds)]
    return {'policy': ACCURACY_AGGREGATION, 'counts': seed_folds,
            'axes': ['seed', 'fold'], 'fold_means': [_fraction_record(v) for v in means],
            'mean': _fraction_record(sum(means, Fraction()) / n_folds)}


def exact_accuracy_available(*collections):
    """A comparison uses counts only if every eligible candidate has them."""
    for results in collections:
        evidence = results.get('accuracy_evidence')
        for index, score in enumerate(results['mean_test_score']):
            if np.isfinite(float(score)) and (evidence is None or evidence[index] is None):
                return False
    return True


def _score_integer(value):
    """Widen a genuine fixed-width integer without invoking subclass conversions."""
    cls = type(value)
    if cls is int or cls is bool:
        return int(value)
    if issubclass(cls, np.integer):
        descriptor = np.generic.dtype
        dtype = descriptor.__get__(value)
        if cls is dtype.type and dtype.kind in 'iu':
            return int(value)
    return None


def _score_operand(value):
    """Return a supported operand with unbounded components, or None for custom dispatch."""
    cls = type(value)
    if cls is Fraction:
        n, d = value.numerator, value.denominator
        if type(n) is int is type(d):
            return value
        n, d = _score_integer(n), _score_integer(d)
        return Fraction(n, d) if n is not None and d is not None else None
    if issubclass(cls, int) and cls is not int and cls is not bool:
        # Fraction's two-argument constructor reads these two properties.
        # Standard IntEnum members inherit both and expose ordinary Python ints.
        if (getattr_static(cls, '__getattribute__') is int.__getattribute__
                and getattr_static(cls, 'numerator') is int.numerator
                and getattr_static(cls, 'denominator') is int.denominator):
            return value
        return None
    return _score_integer(value)


def _score_ratio(numerator, denominator):
    if type(numerator) is not int or type(denominator) is not int:
        n, d = _score_operand(numerator), _score_operand(denominator)
        if n is not None and (d is not None or denominator is None):
            numerator, denominator = n, d
    return Fraction(numerator, denominator)


def _score_field_matches(value, expected):
    """Check fields whose native equality can round an integer from the counts."""
    cls = type(value)
    seen = None
    while issubclass(cls, np.ndarray):
        array = value
        if cls is not np.ndarray and cls is not np.ma.MaskedArray:
            if cls is not np.memmap and not (
                    getattr_static(cls, '__eq__') is np.ndarray.__eq__
                    and getattr_static(cls, '__array_ufunc__') is np.ndarray.__array_ufunc__
                    and getattr_static(cls, '__array_wrap__') is np.ndarray.__array_wrap__):
                return True
            # Read the same stored scalar as native equality without running
            # a subclass's indexing or attribute hooks.
            array = np.ndarray.view(value, np.ndarray)
        if seen is None:
            seen = set()
        if array.size != 1 or id(value) in seen:
            return True
        seen.add(id(value))
        value = array.flat[0]
        cls = type(value)
    if cls is int or cls is float or cls is bool:
        return value == expected
    if issubclass(cls, np.inexact):
        descriptor = np.generic.dtype
        dtype = descriptor.__get__(value)
        if cls is dtype.type and dtype.kind in 'fc':
            return (value.imag == 0 and np.isfinite(value.real)
                    and value.real.as_integer_ratio() == (expected, 1))
    if cls is Fraction or issubclass(cls, np.integer):
        normalized = _score_operand(value)
        if normalized is not None:
            return normalized == expected
    # The structural evidence comparison has already applied custom equality.
    return True


def _score_key(key):
    cls = type(key)
    return (cls is str or cls is np.str_
            or (issubclass(cls, str) and getattr_static(cls, '__hash__') is str.__hash__
                and getattr_static(cls, '__eq__') is str.__eq__))


def _standard_score_keys(mapping):
    return all(type(key) is str or _score_key(key) for key in dict.keys(mapping))


def _score_mapping(record, inequality, canonical_first):
    """Identify the native comparison with a plain dict and its operand order."""
    mapping = record
    while type(mapping) is MappingProxyType:
        # A proxy delegates comparison to its owner, which can veto a record
        # without consulting items(). Inspect only a uniquely reported owner.
        # Runtimes that do not expose it retain the proxy's native comparison.
        owners = get_referents(mapping)
        if len(owners) != 1:
            return record, canonical_first, False
        mapping = owners[0]
    cls = type(mapping)
    # A plain dict keeps its enclosing comparison's order. A proxy invokes
    # its owner's comparison first, including when the proxy is on the right.
    reverse = canonical_first and mapping is record
    if cls is not dict:
        method = getattr_static(cls, '__ne__' if inequality else '__eq__')
        if issubclass(cls, dict):
            # Counter defers to the plain dictionary on the right. OrderedDict
            # uses ordinary dictionary equality when the other operand is plain.
            if inequality:
                reverse = method is Counter.__ne__
                standard = method is dict.__ne__ or method is OrderedDict.__ne__
            else:
                reverse = method is Counter.__eq__
                standard = method is dict.__eq__ or method is OrderedDict.__eq__
            if not standard and not reverse:
                return record, canonical_first, False
        elif (getattr_static(cls, '__eq__') is Mapping.__eq__
              and (not inequality or method is object.__ne__)):
            # Mapping.__eq__ reads each logical item into a dict. Reuse this
            # snapshot even when custom keys require native dict comparison.
            mapping = dict(mapping.items())
            reverse = False
        else:
            return record, canonical_first, False
    if not _standard_score_keys(mapping):
        # Native dict equality uses cached hashes. A second lookup of a custom
        # key can replay equality or execute a hash that was never called.
        return mapping, reverse, False
    return mapping, reverse, True


def _fold_equal(actual, expected, reverse, checked_key, check_value):
    actual, reverse, check_fields = _score_mapping(actual, False, reverse)
    if not check_fields:
        return expected == actual if reverse else actual == expected
    if reverse:
        # The canonical dict is the stable left operand. Look up each of its
        # ordinary names once, so even a newly installed custom key sees str.
        if len(expected) != dict.__len__(actual):
            return False
        missing = object()
        for key, count in expected.items():
            # An earlier value callback can install a key that takes ownership
            # of equality. Preserve its native verdict on the current lookup.
            check_exact = count > 2048 and _standard_score_keys(actual)
            value = dict.get(actual, key, missing)
            if value is missing:
                return False
            if value is count:
                continue
            if check_exact:
                check_value(value, count)
            if not count == value:
                return False
        return True

    fields = {checked_key(actual, key, count): count for key, count in expected.items()}
    return actual == fields


def _native_fold_list(value):
    if type(value) is UserList:
        value = value.data
    cls = type(value)
    if cls is list or (issubclass(cls, list) and getattr_static(cls, '__eq__') is list.__eq__):
        return value
    return None


def _plain_score_evidence(actual, expected):
    """Native dict equality is exact for the package's built-in integer records."""
    def integer_fields(record):
        return type(record) is dict and all(type(k) is str and type(v) is int for k, v in record.items())

    if type(actual) is not dict or not all(type(key) is str for key in actual):
        return False
    axes, folds = actual.get('axes'), actual.get('fold_means')
    return (actual.get('counts') is expected['counts'] and type(actual.get('policy')) is str
            and type(axes) is list and all(type(axis) is str for axis in axes)
            and integer_fields(actual.get('mean')) and type(folds) is list
            and all(integer_fields(fold) for fold in folds))


def _evidence_equal(actual, expected):
    # Every integer up to and including 2048 is exactly representable even
    # in binary16. Native comparison already checks these fold fields exactly.
    if expected is None or all(max(fold.values()) <= 2048 for fold in expected['fold_means']):
        return not actual != expected
    if _plain_score_evidence(actual, expected):
        return actual == expected
    actual, reverse, check_fields = _score_mapping(actual, True, False)
    if not check_fields:
        return not (expected != actual if reverse else actual != expected)
    folds = expected['fold_means']
    exact = True

    def check_value(value, count):
        nonlocal exact
        if not _score_field_matches(value, count):
            exact = False

    class CheckedKey:
        __slots__ = ('mapping', 'name', 'count')

        def __init__(self, mapping, name, count):
            self.mapping = mapping
            self.name = name
            self.count = count

        def __hash__(self):
            return hash(self.name)

        def __eq__(self, other):
            if type(other) is type(self):
                return self.name == other.name
            if not self.name == other:
                return False
            if self.count <= 2048 or not _standard_score_keys(self.mapping):
                return True
            # The name match is the moment native dict equality selects its
            # value. Inspect that stored item without repeating a key lookup
            # or changing the plain integer passed to numeric equality.
            for key, value in dict.items(self.mapping):
                if key is other:
                    check_value(value, self.count)
                    break
            return True

    class FoldReference:
        __slots__ = ('count', 'canonical_first')

        def __init__(self, count, canonical_first):
            self.count = count
            self.canonical_first = canonical_first

        def __eq__(self, record):
            return _fold_equal(record, self.count, self.canonical_first, CheckedKey, check_value)

    class FoldSequence:
        __slots__ = ('source',)

        def __init__(self, source):
            self.source = source

        def __eq__(self, value):
            observed = _native_fold_list(value)
            if observed is None or not _standard_score_keys(self.source):
                return folds == value if reverse else value == folds
            order = reverse and type(value) is list
            references = [FoldReference(count, order) for count in folds]
            # Always dispatch the reference first. It resolves the actual row
            # at this visit and supplies a plain dict to custom equality.
            return list.__eq__(references, observed)

    sequence = FoldSequence(actual)
    if reverse:
        comparison = dict(expected, fold_means=sequence)
        return not comparison != actual and exact

    class ReceiptKey:
        __slots__ = ('name', 'target', 'actual', 'folds', 'sequence')

        def __init__(self, name, target, source, ordinary, checked):
            self.name = name
            self.target = target
            self.actual = source
            self.folds = ordinary
            self.sequence = checked

        def __hash__(self):
            return hash(self.name)

        def __eq__(self, other):
            if type(other) is type(self):
                return self.name == other.name
            if not self.name == other:
                return False
            if self.name != 'fold_means':
                return True
            # A previous field can replace the entire sequence. Select the
            # operand only when native dict lookup reaches the current value.
            # A custom sequence receives the original, ordinary list.
            for key, value in dict.items(self.actual):
                if key is other:
                    transparent = _standard_score_keys(self.actual) and _native_fold_list(value) is not None
                    self.target[self] = self.sequence if transparent else self.folds
                    break
            return True

    # Preserve the native insertion order and table growth from the first
    # key. Deleting/reinserting the fold key, or changing key representation
    # partway through, can change the probes seen by a stateful custom key.
    comparison = {}
    try:
        for name, value in expected.items():
            comparison[ReceiptKey(name, comparison, actual, folds, sequence)] = value
        return not actual != comparison and exact
    finally:
        comparison.clear()


def score_value(results, index, *, exact=None):
    """Compare a whole candidate set exactly or use its reported scalars."""
    score = float(results['mean_test_score'][index])
    evidence = results.get('accuracy_evidence')
    evidence = None if evidence is None else evidence[index]
    if evidence is None:
        return score
    expected = accuracy_evidence(evidence.get('counts'))
    # A caller's equality method can edit the dict it is given. Keep the
    # original integer components for the independent overall check.
    count_mean = None if expected is None else (
        expected['mean']['numerator'], expected['mean']['denominator'])
    if not _evidence_equal(evidence, expected) or count_mean is None:
        raise ValueError('Accuracy aggregation evidence does not match its counts.')
    mean = evidence['mean']
    n, d = mean['numerator'], mean['denominator']
    value = _score_ratio(n, d)
    if float(value) != score:
        raise ValueError('Reported accuracy does not match its count evidence.')
    if value.numerator != count_mean[0] or value.denominator != count_mean[1]:
        raise ValueError('Accuracy aggregation evidence does not match its counts.')
    if exact is None:
        exact = exact_accuracy_available(results)
    return value if exact else score


def score_token(results, index):
    value = score_value(results, index)
    return _fraction_record(value) if isinstance(value, Fraction) else {'score': value}


def token_value(token, fallback):
    """Read new exact policy evidence while retaining scalar-only old results."""
    if token is None or 'score' in token:
        value = fallback if token is None else token['score']
        if type(value) is Fraction:
            normalized = _score_operand(value)
            if normalized is not None:
                return normalized
        return value
    return _score_ratio(token['numerator'], token['denominator'])


def comparable_tokens(first, second, first_fallback, second_fallback):
    """Historical scalar-only stages cannot supply an exact comparison."""
    left, right = token_value(first, first_fallback), token_value(second, second_fallback)
    if isinstance(left, Fraction) and isinstance(right, Fraction):
        return left, right
    return (None if left is None else float(left), None if right is None else float(right))


def equal_score_tokens(first, second, first_fallback, second_fallback):
    left, right = comparable_tokens(first, second, first_fallback, second_fallback)
    return left == right


def score_nonimproving(after, before, tolerance):
    """Retain scalar addition rounding; count comparisons use exact differences."""
    if isinstance(after, Fraction) and isinstance(before, Fraction):
        if type(after) is Fraction is type(before):
            left, right = _score_operand(after), _score_operand(before)
            if left is not None and right is not None:
                after, before = left, right
        return score_within_tolerance(after - before, tolerance)
    return after <= before + tolerance


def score_within_tolerance(difference, tolerance):
    """Compare a count difference with the configured tolerance at full precision."""
    if type(difference) is Fraction and (type(tolerance) is Fraction or issubclass(type(tolerance), np.integer)):
        left, right = _score_operand(difference), _score_operand(tolerance)
        if left is not None and right is not None:
            return left <= right
    return difference <= tolerance


def apply_accuracy_evidence(results, evidence):
    """Keep public scores as floats, rounding exact fold/overall means once."""
    results['accuracy_evidence'] = evidence
    for index, item in enumerate(evidence):
        if item is None:
            continue
        folds = [float(_score_ratio(v['numerator'], v['denominator'])) for v in item['fold_means']]
        for fi, value in enumerate(folds):
            results[f'split{fi}_test_score'][index] = value
        mean = item['mean']
        results['mean_test_score'][index] = float(_score_ratio(mean['numerator'], mean['denominator']))
        results['std_test_score'][index] = float(np.std(folds))


def score_ranks(results, *, exact=None):
    values = [score_value(results, index, exact=exact) for index in range(len(results['params']))]
    valid = [value for value in values if np.isfinite(float(value))]
    return np.asarray([1 + sum(other > value for other in valid) if np.isfinite(float(value))
                       else len(valid) + 1 if valid else 1 for value in values], dtype=np.int32)


def check_parameter_transport(value, *, error_type=ValueError):
    """Check nested parameters before cloning or sending them to a worker."""
    seen = {}
    pd = sys.modules.get('pandas')
    pandas_sequences = () if pd is None else (pd.Index, pd.Series, pd.api.extensions.ExtensionArray)
    # A built-in selector instance already has its defining package loaded.
    column_selector = getattr(sys.modules.get('sklearn.compose'), 'make_column_selector', None)

    def check(item):
        if isinstance(item, np.str_) and str.endswith(item, '\0'):
            raise error_type('NumPy text parameters with a trailing NUL can be truncated '
                             'during cloning or worker transport. Use the equivalent '
                             'built-in Python string from str.__str__(value).')
        if isinstance(item, np.ndarray):
            if item.dtype.kind != 'O':
                return
        elif isinstance(item, pandas_sequences):
            if item.dtype.kind not in 'OUT':
                return
        elif (type(item) is not column_selector
              and not isinstance(item, (BaseEstimator, dict, list, tuple, set, frozenset, slice, re.Pattern))):
            return
        if id(item) in seen:
            return
        seen[id(item)] = item
        if isinstance(item, BaseEstimator):
            check(item.get_params(deep=False))
            check(getattr(item, '_sklearn_output_config', None))
        elif type(item) is column_selector:
            check(item.pattern)
            check(item.dtype_include)
            check(item.dtype_exclude)
        elif isinstance(item, re.Pattern):
            check(item.pattern)
        elif isinstance(item, slice):
            check(item.start)
            check(item.stop)
            check(item.step)
        elif isinstance(item, dict):
            for key, child in item.items():
                check(key)
                check(child)
        else:
            for child in (item.flat if isinstance(item, np.ndarray) else item):
                check(child)

    check(value)


def prefix_grid(grid):
    def one(mapping):
        return {'estimator__' + name: values for name, values in mapping.items()}
    return one(grid) if isinstance(grid, dict) else [one(mapping) for mapping in grid]


def bare_parameters(parameters):
    prefix = 'estimator__'
    if any(not name.startswith(prefix) for name in parameters):
        raise ValueError('Search parameters do not identify the constituent estimator.')
    return {name[len(prefix):]: value for name, value in parameters.items()}
