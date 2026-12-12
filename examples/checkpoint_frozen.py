"""Private, content-addressed copies of trusted pretrained checkpoint inputs."""
from collections import Counter
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from inspect import getattr_static, isdatadescriptor, signature
from io import BytesIO
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from threading import RLock, current_thread, local
from weakref import WeakKeyDictionary, WeakSet, finalize

from joblib import effective_n_jobs
import numpy as np
try:
    from numpy.lib.array_utils import byte_bounds
except ImportError:  # NumPy 1.x
    from numpy import byte_bounds
from sklearn.base import BaseEstimator, clone
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.model_selection._search import BaseSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.metadata_routing import MetadataRequest


class FrozenCheckpointError(ValueError):
    """A frozen estimator cannot be represented by the checkpoint format."""


# These stock predictors and transformers have self-contained prediction state.
# Check the live class binding as well as the name. A user subclass, callable
# kernel or arbitrary reducer can depend on state outside its serialized data.
_MODELS = {
    ('dwd.kern_md', 'KernMD'),
    ('dwd.gen_kern_dwd', 'KernGDWD'),
    ('ensemble_dwd', 'EnsembleKernelDWD'),
    ('ensemble_dwd', 'EnsembleKernelSVM'),
    ('ensemble_dwd', 'OvOClassifier'),
    ('sklearn.preprocessing', 'StandardScaler'),
    ('sklearn.linear_model', 'LogisticRegression'),
    ('sklearn.svm', 'LinearSVC'),
    ('sklearn.svm', 'SVC'),
    ('sklearn.tree', 'DecisionTreeClassifier'),
    ('sklearn.pipeline', 'Pipeline'),
}
_KERNMD_STATE = {('dwd._linear_kernmd', 'LinearMeanDifference'),
                 ('dwd._linear_exact', 'Plane')}
_TREE = ('sklearn.tree._tree', 'Tree')
_SETTER_SOURCES = ContextVar('checkpoint_frozen_setter_sources', default=None)
_CLONES = ContextVar('checkpoint_frozen_clones', default=None)
_PUBLIC_OUTPUTS = ContextVar('checkpoint_frozen_public_outputs', default=None)
# An in-process token relates two snapshots of the same caller wrapper
# without retaining its fitted model or recording a process-specific address.
_ORIGINS = WeakKeyDictionary()


class _CallbackParents(local):
    def __init__(self):
        self.stacks = {}


_CALLBACK_PARENTS = _CallbackParents()
_CURRENT_WRITES = ContextVar('checkpoint_frozen_write_scope', default=None)
_ACTIVE_WRITES = {}
_WRITE_LOCK = RLock()


@contextmanager
def candidate_clones(*, for_fit=False, independent=False):
    """Mirror FrozenEstimator's shared clone within one private candidate."""
    active = _CLONES.get()
    if not independent and active is not None and (not for_fit or active[1]):
        yield
        return
    token = _CLONES.set(({}, for_fit))
    try:
        yield
    finally:
        _CLONES.reset(token)


@contextmanager
def publish_frozen_outputs():
    """Release owned transport wrappers after an adaptive or final-only workflow."""
    outputs = WeakSet()
    token = _PUBLIC_OUTPUTS.set(outputs)
    try:
        yield
    finally:
        _PUBLIC_OUTPUTS.reset(token)
        for wrapper in outputs:
            # A fitted sklearn component can keep this object in an opaque
            # helper, independently of its constructor parameters. Restore the
            # stock type on the owned instance so every reference sees the
            # live fit, including a subsequent sklearn clone or pickle.
            del wrapper._payload, wrapper._digest, wrapper._origin, wrapper._nested_origins, wrapper._for_fit
            vars(wrapper).pop('_write_scope', None)
            vars(wrapper).pop('_write_owner', None)
            vars(wrapper).pop('_members', None)
            vars(wrapper).pop('_source', None)
            wrapper.__class__ = FrozenEstimator


def _supported_model(value):
    cls = type(value)
    return any(name == cls.__name__ and module in sys.modules
               and vars(sys.modules[module]).get(name) is cls for module, name in _MODELS)


def _stock_type(value):
    cls = type(value)
    name = cls.__module__, cls.__name__
    module = sys.modules.get(name[0])
    return name if module is not None and vars(module).get(name[1]) is cls else None


def _require_plain_dtype(dtype):
    if (dtype.kind not in 'biufcSUO' or dtype.metadata is not None
            or dtype.fields is not None or dtype.subdtype is not None
            or type(dtype) is not type(np.dtype(dtype.char))):
        raise FrozenCheckpointError('Unsupported dtype in frozen estimator state')


def _restore_dtype(code, byteorder):
    return np.dtype(code).newbyteorder(byteorder)


def _reduce_dtype(dtype):
    code = dtype.str[1:] if dtype.kind in 'SU' else dtype.char
    if dtype is np.dtype(code):
        return np.dtype, (code,)
    return _restore_dtype, (code, dtype.byteorder)


def _restore_array(buffer, dtype, shape, strides):
    return np.ndarray(shape, dtype=dtype, buffer=buffer, strides=strides)


def _reduce_array(value):
    if value.dtype.hasobject:
        return value.__reduce_ex__(5)
    # The ndarray reducer can use legacy restoration for nonnative longdouble
    # and normalize its byte order. Export the contiguous storage as bytes so
    # dtype, strides and writeability survive every numeric and text format.
    physical = value.ravel(order='K').view(np.uint8)
    return _restore_array, (pickle.PickleBuffer(physical), value.dtype, value.shape, value.strides)


def _seed_sequence(bit):
    return getattr(bit, 'seed_seq', getattr(bit, '_seed_seq', None))


def _restore_bit_generator(cls, seed, state):
    # Integer-seeded legacy RandomState uses MT19937 without a SeedSequence.
    bit = np.random.RandomState(0)._bit_generator if seed is None else cls(seed)
    bit.state = state
    return bit


def _reduce_bit_generator(bit):
    return _restore_bit_generator, (type(bit), _seed_sequence(bit), bit.state)


def _restore_random_state(bit, has_gauss, gauss):
    rng = np.random.RandomState(bit)
    state = rng.get_state(legacy=False)
    state.update(has_gauss=has_gauss, gauss=gauss)
    rng.set_state(state)
    return rng


def _reduce_random_state(rng):
    state = rng.get_state(legacy=False)
    return _restore_random_state, (rng._bit_generator, state['has_gauss'], state['gauss'])


def _reduce_generator(rng):
    return np.random.Generator, (rng.bit_generator,)


# The standard dtype reducer spells numeric types by width. On some hosts
# distinct C integer or floating types have the same width. Explicit native
# byte order can also be normalized to '='. Retain both codes, plus text width.
_SNAPSHOT_REDUCERS = {
    type(np.dtype(code)): _reduce_dtype for code in '?bhilqBHILQefdgFDGSUO'
}
_SNAPSHOT_REDUCERS[np.ndarray] = _reduce_array
_BIT_GENERATORS = frozenset(cls for cls in vars(np.random).values()
                            if isinstance(cls, type) and issubclass(cls, np.random.BitGenerator)
                            and cls is not np.random.BitGenerator and cls.__module__.startswith('numpy.random.')
                            and cls.__module__ in sys.modules
                            and vars(sys.modules[cls.__module__]).get(cls.__name__) is cls)
_SNAPSHOT_REDUCERS.update(dict.fromkeys(_BIT_GENERATORS, _reduce_bit_generator))
_SNAPSHOT_REDUCERS.update({np.random.Generator: _reduce_generator, np.random.RandomState: _reduce_random_state})


def _check_state(model, *, members=None):
    if not _supported_model(model):
        raise FrozenCheckpointError('Unsupported frozen estimator type: ' + type(model).__qualname__)
    return _check_members(model, members=members)


def _check_members(root, *, members=None):
    seen, nested_origins = set(), set()
    arrays = []
    pending = [root]
    while pending:
        value = pending.pop()
        cls = type(value)
        if value is None or cls in (bool, int, float, complex, str, bytes):
            continue
        if cls is range and type(root) is np.random.SeedSequence:
            continue  # NumPy accepts a range of integers as seed entropy.
        if id(value) in seen:
            continue
        seen.add(id(value))
        if cls is dict:
            pending.extend(value.keys())
            pending.extend(value.values())
        elif cls in (list, tuple):
            pending.extend(value)
        elif cls is np.ndarray:
            _require_plain_dtype(value.dtype)
            arrays.append(value)
            if not (value.flags.c_contiguous or value.flags.f_contiguous) or not value.flags.aligned:
                raise FrozenCheckpointError('Frozen estimator arrays require contiguous, aligned storage')
            if value.dtype.hasobject:
                # Protocol 5 preserves read-only numeric buffers. Object arrays
                # use the older reducer, which restores a writable object array.
                if not value.flags.writeable:
                    raise FrozenCheckpointError('Read-only object arrays in frozen estimator state are unsupported')
                pending.extend(value.flat)
        elif isinstance(value, np.dtype):
            _require_plain_dtype(value)
        elif isinstance(value, np.generic) and cls is value.dtype.type:
            _require_plain_dtype(value.dtype)
            if ((cls is np.str_ and str.endswith(value, '\0'))
                    or (cls is np.bytes_ and bytes.endswith(value, b'\0'))):
                raise FrozenCheckpointError('Trailing NUL in boxed NumPy text in frozen estimator state')
        elif cls in (np.random.RandomState, np.random.Generator):
            pending.append(value.bit_generator if cls is np.random.Generator else value._bit_generator)
        elif isinstance(value, np.random.BitGenerator):
            if cls not in _BIT_GENERATORS:
                raise FrozenCheckpointError('Unsupported bit generator in frozen estimator state')
            seed = _seed_sequence(value)
            if ((seed is None and cls is not np.random.MT19937)
                    or (seed is not None and type(seed) is not np.random.SeedSequence)):
                raise FrozenCheckpointError('Unsupported seed sequence in frozen estimator state')
            pending.extend((value.state, seed))
        elif cls is np.random.SeedSequence:
            if value.pool.dtype != np.uint32 or value.pool.shape != (value.pool_size,):
                raise FrozenCheckpointError('Unsupported frozen estimator SeedSequence pool layout.')
            # Stock SeedSequence reduction preserves the actual pool, its
            # distinct entropy, and aliases to those exact input objects.
            pending.extend((value.entropy, value.spawn_key, value.pool))
        elif cls is FrozenEstimator:
            if members is not None:
                members.append(value)
            nested_origins.add(_ORIGINS.setdefault(value, object()))
            pending.append(_wrapped(value))
        elif cls is _CheckpointFrozen:
            if members is not None:
                members.append(value)
            nested_origins.add(value._origin)
            if not value._for_fit:
                nested_origins.update(value._nested_origins)
            pending.append(value.estimator)
        else:
            name = _stock_type(value)
            if name == _TREE:
                # The stock Cython tree has a native pointer-free persistence
                # format. Its public array views refer to these same buffers.
                state = value.__getstate__()
                arrays.extend((state['nodes'], state['values']))
                continue
            if name not in _KERNMD_STATE and not _supported_model(value):
                raise FrozenCheckpointError('Unsupported fitted state in frozen estimator: ' + cls.__qualname__)
            fields = vars(value)
            if fields.keys() & {'__getstate__', '__setstate__', '__reduce__', '__reduce_ex__',
                                '__getnewargs__', '__getnewargs_ex__'}:
                raise FrozenCheckpointError('Instance-specific frozen estimator serialization is unsupported')
            pending.append(fields)
    # All admitted arrays are contiguous. Pickle preserves a repeated exact
    # object via its memo, but independent ndarray views restore separately.
    # Include native tree storage, SeedSequence entropy and its actual pool.
    end = 0
    for start, size in sorted((array.ctypes.data, array.nbytes) for array in arrays if array.nbytes):
        if start < end:
            raise FrozenCheckpointError('Distinct arrays in a frozen estimator share storage. '
                                        'Keep the same array object or provide separate copies.')
        end = start + size
    return frozenset(nested_origins)


def _wrapped(value):
    if type(value) is not FrozenEstimator or vars(value).keys() != {'estimator'}:
        raise FrozenCheckpointError('Checkpointing requires a stock FrozenEstimator with only its wrapped estimator')
    return value.estimator


def _dump(value):
    stream = BytesIO()
    pickler = pickle.Pickler(stream, protocol=5)
    # Scientific state is captured by stock reducers, independent of any
    # process-wide copyreg customization made by a caller or other library.
    pickler.dispatch_table = _SNAPSHOT_REDUCERS
    pickler.dump(value)
    return stream.getvalue()


def _canonical_payload(value):
    # NumPy and sklearn can change the sharing of immutable dtype or string
    # objects when restoring state. Pickle memoizes those objects by identity.
    # Use a restoration-stable encoding for both fresh and reloaded inputs.
    payload = _dump(value)
    for _ in range(3):
        restored = _dump(pickle.loads(payload))
        if restored == payload:
            return payload
        payload = restored
    raise FrozenCheckpointError('Frozen estimator snapshot is not stable after restoration')


def seed_identity(seed):
    """Identify the actual seed pool, spawn position and shared mutable entropy."""
    if type(seed) is not np.random.SeedSequence:
        raise FrozenCheckpointError('Unsupported random seed-sequence identity')
    _check_members(seed)
    return sha256(_canonical_payload(seed)).hexdigest()


def _capture(model):
    nested_origins = _check_state(model)
    payload = _canonical_payload(model)
    return payload, sha256(payload).hexdigest(), nested_origins


def _attach_live(wrapper, model, *, for_fit, scope=None, snapshot=None, origin=None, source=None, owner=None):
    """Wrap the actual fitted object selected by the copy or transport protocol."""
    if snapshot is None:
        snapshot = (None, None, frozenset()) if for_fit else _capture(model)
    payload, digest, nested = snapshot
    vars(wrapper).update(estimator=model, _origin=object() if origin is None else origin, _for_fit=for_fit,
                         _payload=payload, _digest=digest, _nested_origins=nested, _source=None if for_fit else source)
    members = []
    if for_fit:
        if scope is None:
            scope = _CURRENT_WRITES.get()
        owner = current_thread() if owner is None else owner
        _check_state(model, members=members)
        for member in members:
            if type(member) is _CheckpointFrozen and member._for_fit:
                continue
            origin = member._origin if type(member) is _CheckpointFrozen else _ORIGINS[member]
            member.__class__ = _CheckpointFrozen
            vars(member).update(_origin=origin, _for_fit=True, _digest=None, _payload=None,
                                _nested_origins=frozenset(), _members=(), _write_owner=owner,
                                _write_scope=None)
        wrapper._members = tuple(members)
        wrapper._write_owner = owner
        wrapper._write_scope = scope
        if scope is not None:
            scope.bind(wrapper)
    outputs = _PUBLIC_OUTPUTS.get()
    if outputs is None and scope is not None:
        outputs = scope.outputs
    if outputs is not None:
        outputs.add(wrapper)
        outputs.update(members)
    return wrapper


def _restore(payload, digest, nested_origins=frozenset(), origin=None, *, for_fit=False, scope=None, source=None):
    return _attach_live(object.__new__(_CheckpointFrozen), pickle.loads(payload), for_fit=for_fit, scope=scope,
                        snapshot=(payload, digest, nested_origins), origin=origin, source=source)


_FINISHED_SCOPE = object()


def _scope_from_marker(marker):
    scope = _CURRENT_WRITES.get()
    if scope is None and marker is not None:
        with _WRITE_LOCK:
            scope = next((s for s in _ACTIVE_WRITES.values() if s.marker == marker), None)
        if scope is None:
            if not Path(marker).is_file():
                # An estimator can retain its own pickle for prediction after
                # returning to the application. The issuing operation is over.
                return _FINISHED_SCOPE
            # This process owns its restored sklearn task. If a further
            # nested thread attempts a write, the caller must observe it.
            scope = _WriteScope([], marker=marker, worker=True)
    return scope


def _restore_for_fit(payload, digest, marker=None):
    scope = _scope_from_marker(marker)
    if scope is _FINISHED_SCOPE:
        return FrozenEstimator(pickle.loads(payload))
    return _restore(payload, digest, for_fit=True, scope=scope)


def _new_model_export(for_fit, scope):
    if scope is _FINISHED_SCOPE:
        return object.__new__(FrozenEstimator)
    wrapper = object.__new__(_CheckpointFrozen)
    vars(wrapper).update(_for_fit=for_fit, _write_scope=scope)
    return wrapper


def _set_model_export(wrapper, model):
    if type(wrapper) is FrozenEstimator:
        wrapper.estimator = model
    else:
        source = None if wrapper._for_fit else _SnapshotSource(model)
        _attach_live(wrapper, model, for_fit=wrapper._for_fit, scope=wrapper._write_scope, source=source)


class _CheckpointFrozen(FrozenEstimator):
    """Keep immutable transport bytes separate from a fold's working predictor."""

    # Pipeline temporarily attaches this attribute even when no callbacks are
    # registered. Frozen clones can share this wrapper across concurrent fits.
    # Keep each propagation scope with the thread that will clean it up.
    @property
    def _parent_callback_ctx(self):
        parents = _CALLBACK_PARENTS.stacks.get(self)
        if not parents:
            raise AttributeError('_parent_callback_ctx')
        return parents[-1]

    @_parent_callback_ctx.setter
    def _parent_callback_ctx(self, parent):
        _CALLBACK_PARENTS.stacks.setdefault(self, []).append(parent)

    @_parent_callback_ctx.deleter
    def _parent_callback_ctx(self):
        parents = _CALLBACK_PARENTS.stacks.get(self)
        if not parents:
            raise AttributeError('_parent_callback_ctx')
        parents.pop()
        if not parents:
            del _CALLBACK_PARENTS.stacks[self]

    def _load(self, payload, digest, nested_origins, *, source=None):
        # Payloads originate only from this process's checked input objects.
        # Receipts store just the digest and are never deserialized as models.
        self.estimator = pickle.loads(payload)
        self._payload = payload
        self._digest = digest
        self._nested_origins = nested_origins
        self._source = source

    def __sklearn_clone__(self):
        # Once owned by an actual fit, sklearn's FrozenEstimator clone is
        # the same object. This applies inside nested estimators, including
        # joblib threads or processes that never entered the outer context.
        if self._for_fit:
            return self
        active = _CLONES.get()
        key = self._origin, self._digest
        if active is None:
            # A caller may also supply a wrapper obtained from an older
            # result, or one restored outside the workflow's execution
            # context. Its current fitted estimator is authoritative.
            outputs = _PUBLIC_OUTPUTS.get()
            if outputs is None or self not in outputs:
                payload, digest, nested = _capture(self.estimator)
                source = self._source
                if digest == self._digest:
                    nested = nested | self._nested_origins
                else:
                    source = _SnapshotSource(self.estimator)
                return _restore(payload, digest, nested, self._origin, source=source)
            return _restore(self._payload, self._digest, self._nested_origins, self._origin, source=self._source)
        clones, for_fit = active
        if key not in clones:
            clones[key] = _restore(self._payload, self._digest, self._nested_origins, self._origin,
                                   for_fit=for_fit, source=self._source)
        return clones[key]

    def _scientific_reduction(self):
        if self._for_fit:
            # A nested estimator can replace the wrapped predictor during
            # fitting. Transport the current fit through our checked pickler.
            payload, digest, _ = _capture(self.estimator)
            return _restore_for_fit, (payload, digest)
        return _restore, (self._payload, self._digest)

    def __reduce__(self):
        active = _CLONES.get()
        if not self._for_fit and active is None:
            return self._scientific_reduction()
        # An application can serialize a pretrained head and one of its
        # calibration fields together. Give its pickler the actual model, so
        # the outer stream's memo also sees that field. Set the model after
        # allocation so the stream can refer back to this wrapper.
        model = self.estimator
        _check_state(model)
        for_fit = self._for_fit or active[1]
        scope = self._write_scope if self._for_fit else (_CURRENT_WRITES.get() if for_fit else None)
        return _new_model_export, (for_fit, scope), model, None, None, _set_model_export

    def __copy__(self):
        active = _CLONES.get()
        original = self.__sklearn_clone__() if not self._for_fit and active and active[1] else self
        model = original.estimator
        return _attach_live(object.__new__(_CheckpointFrozen), model, for_fit=original._for_fit,
                            scope=original._write_scope if original._for_fit else None,
                            owner=original._write_owner if original._for_fit else None,
                            source=None if original._for_fit else original._source)

    def __deepcopy__(self, memo):
        # A surrounding application copy can visit a fitted coefficient,
        # settings dictionary or nested predictor before or after this wrapper.
        # Python must see the very same copy through both paths.
        result = object.__new__(_CheckpointFrozen)
        memo[id(self)] = result
        model = deepcopy(self.estimator, memo)
        active = _CLONES.get()
        for_fit = self._for_fit or bool(active and active[1])
        return _attach_live(result, model, for_fit=for_fit,
                            scope=self._write_scope if self._for_fit else None,
                            owner=self._write_owner if self._for_fit else None,
                            source=None if for_fit else _SnapshotSource(model))

    def set_params(self, **params):
        if self._for_fit:
            return super().set_params(**params)
        if params.keys() - {'estimator'}:
            raise ValueError('Only the estimator parameter can be set on a frozen estimator')
        model = params.get('estimator')
        if model is not None:
            sources = _SETTER_SOURCES.get()
            if sources is not None:
                model = sources.get(id(model), model)
            self._load(*_capture(model), source=_SnapshotSource(model))
        return self

    def _check_write(self, value):
        fields = vars(self)
        if 'estimator' in fields and fields.get('_for_fit'):
            scope = fields.get('_write_scope')
            owner = fields['_write_owner'] is current_thread()
            if scope is not None:
                scope.check_assignment(self, value, owner)
            elif not owner:
                _threaded_error()

    @property
    def estimator(self):
        fields = vars(self)
        scope = fields.get('_write_scope')
        if scope is not None and fields['_write_owner'] is not current_thread():
            scope.check_read(self)
        return fields['estimator']

    @estimator.setter
    def estimator(self, value):
        self._check_write(value)
        vars(self)['estimator'] = value

    @estimator.deleter
    def estimator(self):
        self._check_write(None)
        del vars(self)['estimator']


def _empty_frozen():
    return object.__new__(FrozenEstimator)


def _set_stock_frozen_state(wrapper, state):
    vars(wrapper).update(state)


def _stock_frozen_reduction(value):
    # Use one representation for public and instrumented nested wrappers.
    # Supplying state after construction preserves pickle's back references.
    return _empty_frozen, (), {'estimator': value.estimator}, None, None, _set_stock_frozen_state


_SNAPSHOT_REDUCERS[_CheckpointFrozen] = _stock_frozen_reduction
_SNAPSHOT_REDUCERS[FrozenEstimator] = _stock_frozen_reduction


def frozen_identity(value):
    """Return the frozen state token, or None for an ordinary parameter."""
    if not isinstance(value, FrozenEstimator):
        return None
    if type(value) is _CheckpointFrozen:
        digest = _capture(value.estimator)[1] if value._for_fit else value._digest
    else:
        digest = _capture(_wrapped(value))[1]
    return ['frozen_estimator_pickle5_sha256_v1', digest]


def fitted_members(model, *, backing=False):
    """Live mutable state of an already checked pretrained model; RNG state dictionaries are copies."""
    pending, seen = [model], set()
    while pending:
        value = pending.pop()
        cls = type(value)
        if cls in (str, bytes, int, bool, float, complex, type(None)) or isinstance(value, (np.generic, np.dtype)):
            continue
        if cls is not tuple:
            yield value
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, FrozenEstimator):
            pending.append(value.estimator)
        elif cls is dict:
            pending.extend(value.keys())
            pending.extend(value.values())
        elif cls in (list, tuple):
            pending.extend(value)
        elif cls is np.ndarray:
            if backing:
                pending.append(value.base)
            if value.dtype.hasobject:
                pending.extend(value.flat)
        elif cls is memoryview:
            pending.append(value.obj)
        elif cls in (np.random.RandomState, np.random.Generator):
            pending.append(value.bit_generator if cls is np.random.Generator else value._bit_generator)
        elif isinstance(value, np.random.BitGenerator):
            pending.append(_seed_sequence(value))
        elif cls is np.random.SeedSequence:
            pending.extend((value.entropy, value.pool))
        elif hasattr(value, '__dict__'):
            pending.append(vars(value))


class _SnapshotSource:
    """Caller-owned reference witnesses, excluded from estimator pickle and scientific identity."""
    def __init__(self, model=None, *, members=None):
        self.objects = {id(value): value for value in (fitted_members(model) if members is None else members)}
        spans = []
        for value in self.objects.values():
            if type(value) is np.ndarray:
                arrays = (value,)
            elif _stock_type(value) == _TREE:
                state = value.__getstate__()
                arrays = (state['nodes'], state['values'])
            else:
                continue
            spans.extend(byte_bounds(a) for a in arrays if a.nbytes)
        self.spans = sorted(spans)

    def overlaps(self, other):
        return not self.objects.keys().isdisjoint(other.objects) or storage_overlaps(self.spans, other.spans)


def storage_overlaps(first, second):
    """Check two sorted lists of non-empty half-open byte ranges."""
    a, b = iter(first), iter(second)
    left, right = next(a, None), next(b, None)
    while left is not None and right is not None:
        if left[1] <= right[0]:
            left = next(a, None)
        elif right[1] <= left[0]:
            right = next(b, None)
        else:
            return True
    return False


def _custom_clone(value):
    if not isinstance(value, BaseEstimator) or isinstance(value, FrozenEstimator):
        return False
    hook = getattr(value, '__sklearn_clone__', None)
    return hook is not None and getattr(hook, '__func__', None) is not BaseEstimator.__sklearn_clone__


def _retained_members(value, ignored=()):
    """Live declared trainable state that can survive a custom clone outside a frozen wrapper."""
    pending, seen = [(value, (), False)], set()
    while pending:
        item, path, retained = pending.pop()
        if isinstance(item, FrozenEstimator) or any(path[:len(p)] == p for p, _ in ignored):
            continue
        retained = retained or _custom_clone(item)
        # Two paths to the same component can replace different descendants.
        excluded = tuple(p[len(path):] for p, _ in ignored if p[:len(path)] == path)
        key = id(item), retained, excluded
        if key in seen:
            continue
        seen.add(key)
        cls = type(item)
        if isinstance(item, BaseEstimator):
            if retained:
                yield item
                # These sklearn settings live outside the constructor. A
                # MetadataRequest's owner is provenance, not a routed value.
                for name in ('_sklearn_output_config', '_skl_callbacks'):
                    setting = getattr(item, name, None)
                    if setting is not None:
                        pending.append((setting, (*path, name), True))
                request = getattr(item, '_metadata_request', None)
                if request is not None:
                    yield request
                    if type(request) is MetadataRequest:
                        pending.extend((v, path, True) for v in request._serialize().values())
            children = item.get_params(deep=False).items()
        elif cls in (list, tuple, dict):
            if retained and cls is not tuple:
                yield item
            children = item.items() if cls is dict else enumerate(item)
        else:
            if retained and cls in (np.ndarray, np.random.RandomState, np.random.Generator):
                yield from (member for member in fitted_members(item, backing=True) if type(member) is not range)
            continue
        pending.extend((child, (*path, name), retained) for name, child in children)


def _check_retained_overlap(trainable, frozen):
    if frozen is not None and trainable.overlaps(frozen):
        raise FrozenCheckpointError('A custom clone retains mutable trainable state shared with a frozen '
                                    'predictor. Supply independent trainable and pretrained inputs or '
                                    'use ordinary cross-validation.')


def _check_before_detaching(model):
    trainable = _SnapshotSource(members=_retained_members(model))
    if trainable.objects:
        for wrapper, _ in _frozen_wrappers(model, include_public=True):
            _check_retained_overlap(trainable, _SnapshotSource(wrapper.estimator))
            if type(wrapper) is _CheckpointFrozen and not wrapper._for_fit:
                _check_retained_overlap(trainable, wrapper._source)


def _frozen_wrappers(value, *, include_public=False, axes=None):
    visiting = set()

    def visit(item, path, fixed_search):
        if type(item) is _CheckpointFrozen or include_public and isinstance(item, FrozenEstimator):
            yield item, path
            return
        if id(item) in visiting:
            return
        if isinstance(item, BaseEstimator):
            children = item.get_params(deep=False).items()
            # A parent search can rewrite any part of a descendant search.
            # Only a search reached through ordinary pipelines has a fixed
            # specification here. All deeper specifications remain visible.
            if axes is not None and fixed_search and type(item) in (GridSearchCV, RandomizedSearchCV):
                for key, spec in children:
                    if key in ('param_grid', 'param_distributions'):
                        axes.record(item.estimator, tuple(path), key, spec)
            fixed_search = fixed_search and type(item) is Pipeline
        elif type(item) is dict:
            children = item.items()
        elif type(item) in (tuple, list):
            children = enumerate(item)
        elif include_public and isinstance(item, np.ndarray) and item.dtype.hasobject:
            children = enumerate(item.flat)
        else:
            return
        visiting.add(id(item))
        for name, child in children:
            yield from visit(child, [*path, name], fixed_search)
        visiting.remove(id(item))

    yield from visit(value, [], isinstance(value, BaseEstimator))


def _setter_origin(wrapper):
    return wrapper._origin if type(wrapper) is _CheckpointFrozen else wrapper


_THREAD_MESSAGE = ('Concurrent inner fits or prediction workers can observe different predictors '
                   'through a shared FrozenEstimator. '
                   'Run its readers and replacements on one thread, including application scoring and '
                   'inner searches (n_jobs=1), or supply independent whole frozen steps. Outer CV jobs remain available.')


def _threaded_error():
    raise FrozenCheckpointError(_THREAD_MESSAGE)


def _setter_owners(estimator, grid, path):
    from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
    from checkpoint_pipeline_cache import _COLLECTIONS, _owners
    # Voting and stacking accept individual estimator names in set_params.
    named = dict.fromkeys((VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor), 'estimators')
    return _owners(estimator, grid, path, _COLLECTIONS | named)


_CUSTOM_SETTER = ('A custom parameter setter can change the fitted state or sharing of a frozen predictor. '
                  'Supply a fully configured, independent predictor as a whole choice. Use ordinary '
                  'cross-validation if the fit requires shared trainable and pretrained state.')


def check_setter_routes(estimator, grid):
    """Qualify setters that will receive a private frozen predictor or can reach one."""
    from checkpoint_pipeline_cache import _configuration, _explicit_choices, _published_stock_class, _standard_parameters
    from cv_checkpoint import CheckpointError

    def stock(model):
        cls = type(model)
        return (isinstance(model, FrozenEstimator) or
                _published_stock_class(cls, cls.__module__) and not vars(model).keys() & {'get_params', 'set_params'})

    def descriptor(model, name):
        return isdatadescriptor(getattr_static(type(model), name, None))

    if not any(_frozen_wrappers((estimator, grid), include_public=True)):
        return
    # Ordinary sklearn/DWD grids need neither per-path routing nor another
    # serialization of a fitted predictor.
    if all(stock(m) or _standard_parameters(m) and not any(descriptor(m, k) for k in m.get_params(deep=False))
           for m in _configuration((estimator, grid))):
        return

    def check(parent, options):
        if isinstance(parent, FrozenEstimator) or not any(_frozen_wrappers((parent, options), include_public=True)):
            return
        standard = _standard_parameters(parent)
        if not stock(parent) and (not standard or any(descriptor(parent, name) for name in options if '__' not in name)):
            raise FrozenCheckpointError(_CUSTOM_SETTER)
        groups = {}
        for name, values in options.items():
            child, sep, rest = name.partition('__')
            if sep:
                groups.setdefault(child, {})[rest] = values
        shallow = parent.get_params(deep=False)
        for name, nested in groups.items():
            if standard and name in shallow:
                children = options.get(name, [shallow[name]])
                if not _explicit_choices(children):
                    raise FrozenCheckpointError(_CUSTOM_SETTER)
            else:
                try:
                    children = _setter_owners(parent, options, [name])
                except CheckpointError as exc:
                    raise FrozenCheckpointError(_CUSTOM_SETTER) from exc
            for child in children:
                if isinstance(child, BaseEstimator):
                    check(child, nested)

    check(estimator, grid)


def check_bound_wrappers(model):
    """A setter-created public wrapper has no snapshot receipt for this candidate."""
    if any(type(wrapper) is not _CheckpointFrozen for wrapper, _ in _frozen_wrappers(model, include_public=True)):
        raise FrozenCheckpointError('A parameter setter or clone created a new FrozenEstimator while configuring '
                                    'the candidate. Supply the configured frozen predictor explicitly.')


def has_custom_frozen_clone(model):
    from checkpoint_pipeline_cache import _configuration
    return any(_custom_clone(node) and any(_frozen_wrappers(node)) for node in _configuration(model))


_CLONE_CHANGE = ('Cloning the configured estimator changes its fitted predictor, parameters or shared state. '
                 'Use an independent frozen predictor with ordinary cloning or run ordinary cross-validation.')


def _check_clone_graph(model, identity, *, private, for_fit=False):
    from cv_checkpoint import _stable
    if private:
        check_bound_wrappers(model)
    live = {}
    for wrapper, _ in _frozen_wrappers(model, include_public=True):
        if wrapper in live:
            continue
        if for_fit:
            members = [wrapper]
            _check_state(wrapper.estimator, members=members)
            if any(type(member) is not _CheckpointFrozen or not member._for_fit for member in members):
                raise FrozenCheckpointError('The application clone retained a frozen template outside the current '
                                            'fit. Pass the supplied fit-owned predictor through the clone.')
        if private and not wrapper._for_fit and _capture(wrapper.estimator)[1] != wrapper._digest:
            raise FrozenCheckpointError(_CLONE_CHANGE)
        source = _SnapshotSource(wrapper.estimator)
        if any(source.overlaps(prior) for prior in live.values()):
            raise FrozenCheckpointError('Distinct frozen wrappers share fitted state after cloning. '
                                        'Reuse one frozen wrapper or supply independent fitted heads.')
        live[wrapper] = source
    _check_before_detaching(model)
    if _stable(model) != identity:
        raise FrozenCheckpointError(_CLONE_CHANGE)


def qualify_frozen_clones(model, *, initial=False):
    """Compare ordinary clone and both checkpoint materializations on a detached public graph."""
    from cv_checkpoint import _stable
    if not has_custom_frozen_clone(model):
        return
    expected = _stable(model)
    public = _copy_inputs(model, own=False, public=True)
    ordinary = clone(public)
    if initial and _stable(ordinary) != expected:
        # A native deepcopy may compact a coefficient array (for instance,
        # LogisticRegression.coef_ with a zero leading stride). At the first
        # sklearn clone accept that exact change for each matching head.
        # Keep the original wrapper graph and all non-frozen parameters so
        # changed sharing, invented fitted values or other edits still fail.
        reference = _copy_inputs(model, own=False, public=True)
        heads = {tuple(path): wrapper for wrapper, path in _frozen_wrappers(ordinary, include_public=True)}
        for wrapper, path in _frozen_wrappers(reference, include_public=True):
            counterpart = heads.get(tuple(path))
            if counterpart is not None and frozen_identity(wrapper) != frozen_identity(counterpart):
                wrapper.estimator = deepcopy(wrapper.estimator)
        expected = _stable(reference)
    _check_clone_graph(ordinary, expected, private=False)
    for for_fit in (False, True):
        with candidate_clones(for_fit=for_fit, independent=True):
            template = fit_clone_template(model) if for_fit else model
            _check_clone_graph(clone(template), expected, private=True, for_fit=for_fit)


def fit_clone_template(model):
    """Give a custom hook its fold-owned head even if the hook retains that argument by reference."""
    return _copy_inputs(model, own=False, for_fit=True)


def checked_fit_clone(model):
    """Return this fold's actual, verified fit clone before cache instrumentation."""
    from cv_checkpoint import _stable
    expected = _stable(model)
    with candidate_clones(for_fit=True, independent=True):
        result = clone(fit_clone_template(model))
    _check_clone_graph(result, expected, private=True, for_fit=True)
    return result


def _check_parallel_search(search, parts, inherited):
    from checkpoint_pipeline_cache import _explicit_choices
    from cv_checkpoint import CheckpointError
    if not any(key.split('__')[-1] == 'estimator' for part in parts for key in part):
        return
    if not any(_frozen_wrappers((search.estimator, parts), include_public=True)):
        return
    branches, written = [], {}
    for part in parts:
        assigned = set()
        for name, values in part.items():
            path = name.split('__')
            if path[-1] != 'estimator':
                continue
            try:
                owners = _setter_owners(search.estimator, part, path[:-1])
            except CheckpointError:
                _threaded_error()
            targets = {_setter_origin(owner) for owner in owners if isinstance(owner, FrozenEstimator)}
            if not targets:
                continue
            if len(targets) != 1 or any(not isinstance(owner, FrozenEstimator) for owner in owners):
                _threaded_error()
            if not _explicit_choices(values) or len(values) == 0:
                _threaded_error()
            if all(value is None for value in values):
                continue
            # A single constant assignment is safe when every inner task that
            # uses this wrapper makes that same assignment. Another parallel
            # meta-estimator can also have readers outside this search.
            if inherited or any(value is not values[0] for value in values):
                _threaded_error()
            target = next(iter(targets))
            if written.setdefault(target, values[0]) is not values[0]:
                _threaded_error()
            assigned.add(target)
        branches.append((part, assigned))
    for part, assigned in branches:
        unassigned = written.keys() - assigned
        if unassigned:
            # Pipeline applies a replacement steps list before individual named
            # steps. Check the surviving branches, including any second alias.
            active = (search.estimator, part)
            if type(search.estimator) is Pipeline:
                layouts = part.get('steps', [search.estimator.steps])
                if not _explicit_choices(layouts):
                    _threaded_error()
                surviving = []
                for steps in layouts:
                    if type(steps) not in (list, tuple):
                        _threaded_error()
                    for name, step in steps:
                        # A tuple can keep its original fitted member even
                        # after sklearn accepts a replacement by name.
                        if type(steps) is tuple:
                            surviving.append(step)
                        surviving.append(part.get(name, [step]))
                active = (surviving, {k: v for k, v in part.items() if k != 'steps'})
            if any(_setter_origin(wrapper) in unassigned
                   for wrapper, _ in _frozen_wrappers(active, include_public=True)):
                _threaded_error()
    return written


def _replacement_state(value):
    if isinstance(value, FrozenEstimator):
        return 'frozen', _capture(value.estimator)[1]
    return 'model', _capture(value)[1]


def _write_permits(model, wrappers):
    """Permit a fixed write only within one ordinary, statically supplied sklearn search."""
    from checkpoint_pipeline_cache import _configuration, _published_stock_class
    from cv_checkpoint import CheckpointError
    # Only direct composition through stock serial pipelines is certified.
    # An arbitrary search generator or parallel parent must never inherit a
    # certificate for an estimator it configures later.
    parents = [model]
    while parents:
        parent = parents.pop()
        if type(parent) in (GridSearchCV, RandomizedSearchCV):
            search = parent
            break
        if type(parent) is Pipeline:
            parents.extend(child for _, child in parent.steps)
    else:
        return {}
    if not _can_parallelize(search.n_jobs):
        return {}
    spec = getattr(search, 'param_grid', getattr(search, 'param_distributions', ()))
    parts = spec if isinstance(spec, (tuple, list)) else [spec]
    if not any(key.split('__')[-1] == 'estimator' for part in parts for key in part):
        return {}
    nodes = list(_configuration(model))
    if (sum(isinstance(node, BaseSearchCV) for node in nodes) != 1
            or any(not _published_stock_class(type(node), type(node).__module__) for node in nodes)):
        return {}
    try:
        written = _check_parallel_search(search, parts, False) or {}
    except (FrozenCheckpointError, CheckpointError):
        return {}
    outside = Counter(_setter_origin(w) for w in wrappers)
    outside.subtract(_setter_origin(w) for w, _ in _frozen_wrappers(search))
    permitted = {}
    for origin, replacement in written.items():
        if outside[origin]:
            continue
        try:
            # sklearn clones the submitted parameter before applying it.
            # Check its stock graph before invoking that clone.
            _replacement_state(replacement)
            permitted[origin] = _replacement_state(clone(replacement))
        except (FrozenCheckpointError, TypeError, ValueError, AttributeError):
            continue
    return {(wrapper._origin, wrapper._digest): permitted[wrapper._origin]
            for wrapper in wrappers if wrapper._origin in permitted}


class _WriteScope:
    def __reduce__(self):
        # Wrappers in one stream can share the same scope on a worker.
        # Pickle memoizes this object and restores its marker only once.
        return _scope_from_marker, (self.transport_marker(),)

    def __init__(self, failures, marker=None, *, owner=None, worker=False, scoring=False):
        self.owner = current_thread() if owner is None else owner
        self.failures = failures
        self.marker = marker
        self.worker_status = Path(marker) if worker else None
        self.scoring = scoring
        self.directory = None
        self.outputs = _PUBLIC_OUTPUTS.get()
        self.bound = WeakSet()
        self.permits = {}
        self.foreign_reads = WeakSet()
        self.owner_writes = WeakSet()

    def bind(self, wrapper):
        with _WRITE_LOCK:
            if type(wrapper) is not _CheckpointFrozen:
                from cv_checkpoint import CheckpointError
                raise CheckpointError('Frozen checkpoint inputs were released before scoring completed.')
            if wrapper in self.bound:
                return
            previous = wrapper._write_scope
            if previous is not None and previous is not self:
                raise self.reject()
            wrapper._write_owner = self.owner
            wrapper._write_scope = self
            self.bound.add(wrapper)
            if self.outputs is not None:
                self.outputs.add(wrapper)
            for member in wrapper._members:
                self.bind(member)

    def transport_marker(self):
        # A worker can start another threaded search and convert its error
        # into a finite score. Share a sticky bit only for live transport.
        with _WRITE_LOCK:
            if self.marker is None:
                self.directory = TemporaryDirectory(prefix='dwd-frozen-write-')
                self.marker = str(Path(self.directory.name) / 'status')
                Path(self.marker).write_bytes(b'0S' if self.scoring else b'0')
            return self.marker

    def reject(self):
        from cv_checkpoint import CheckpointError
        error = CheckpointError(_THREAD_MESSAGE)
        with _WRITE_LOCK:
            self.failures.append(error)
            if self.marker is not None:
                with open(self.marker, 'r+b', buffering=0) as status:
                    status.write(b'1')
        return error

    def _worker_active(self):
        if self.worker_status is None:
            return True
        try:
            size = self.worker_status.stat().st_size
        except FileNotFoundError:
            return False
        if size == 2 and not self.scoring:
            # A process can keep the fitted object between calls. Start its
            # scoring history before recording the first access in that phase.
            self.owner_writes.clear()
            self.foreign_reads.clear()
            self.scoring = True
        return True

    def check_read(self, wrapper):
        with _WRITE_LOCK:
            if not self._worker_active():
                return
            if wrapper in self.owner_writes:
                raise self.reject()
            self.foreign_reads.add(wrapper)

    def check_assignment(self, wrapper, value, owner):
        allowed = self.permits.get((wrapper._origin, wrapper._digest))
        if allowed is not None:
            try:
                if _replacement_state(value) == allowed:
                    return
            except Exception:
                pass
        with _WRITE_LOCK:
            if not self._worker_active():
                return
            if owner and wrapper not in self.foreign_reads:
                self.owner_writes.add(wrapper)
                return
            raise self.reject()

    def check(self):
        from cv_checkpoint import CheckpointError
        if self.failures:
            raise self.failures[0]
        if self.marker is not None:
            try:
                status = Path(self.marker).read_bytes()
            except OSError as exc:
                raise CheckpointError('Cannot verify the worker frozen-write status.') from exc
            if status not in (b'0', b'0S'):
                self.failures.append(CheckpointError(_THREAD_MESSAGE))
                raise self.failures[0]


def check_write_failures(failures):
    with _WRITE_LOCK:
        scope = _ACTIVE_WRITES.get(id(failures))
    if scope is not None:
        scope.check()
    elif failures:
        raise failures[0]


def active_transport_marker(failures):
    with _WRITE_LOCK:
        scope = _ACTIVE_WRITES.get(id(failures))
        return scope.marker if scope is not None else None


class _FittedInputs:
    def __init__(self, scope, supplied):
        self.owner = scope.owner
        # A nested stock setter can replace a head. Keep the original model
        # available for detecting a bare fitted attribute left in another step.
        self.supplied_models = tuple(vars(head)['estimator'] for head in supplied)
        self.wrappers = scope.bound
        self.marker = None
        self.cleanup = None
        self.used = False

    def check_model(self, estimator):
        if self.supplied_models:
            from checkpoint_admission import check_fitted_frozen_policy
            check_fitted_frozen_policy(estimator, (*self.supplied_models, *self.wrappers))


@contextmanager
def bind_write_scope(failures):
    with _WRITE_LOCK:
        scope = _ACTIVE_WRITES.get(id(failures))
    token = _CURRENT_WRITES.set(scope)
    try:
        yield
    finally:
        _CURRENT_WRITES.reset(token)


@contextmanager
def _active_write_scope(scope, wrappers, *, handoff=None):
    with _WRITE_LOCK:
        _ACTIVE_WRITES[id(scope.failures)] = scope
    try:
        for wrapper in wrappers:
            scope.bind(wrapper)
        with bind_write_scope(scope.failures):
            try:
                yield
            finally:
                scope.check()
        if handoff is not None and scope.directory is not None:
            # Live pickles can outlast all local wrappers. Keep the same
            # checked marker for prediction; a failed fit never hands it off.
            handoff.marker = scope.marker
            handoff.cleanup = finalize(handoff, scope.directory.cleanup)
            scope.directory = None
    finally:
        with _WRITE_LOCK:
            del _ACTIVE_WRITES[id(scope.failures)]
            for wrapper in scope.bound:
                if vars(wrapper).get('_write_scope') is scope:
                    wrapper._write_scope = None
        if scope.directory is not None:
            scope.directory.cleanup()


@contextmanager
def threaded_write_scope(model, failures):
    from search_support import CandidateEvaluator
    # The evaluator creates its final fit-owned sklearn clones *inside* this
    # scope. Its frozen templates already carry the input origin and digest.
    root = model.estimator if type(model) is CandidateEvaluator else model
    wrappers = [wrapper for wrapper, _ in _frozen_wrappers(root)]
    scope = _WriteScope(failures)
    scope.permits = _write_permits(root, wrappers) if wrappers else {}
    fitted = _FittedInputs(scope, wrappers)
    with _active_write_scope(scope, (w for w in wrappers if w._for_fit), handoff=fitted):
        # Include live clones, cache hits and nested members without keeping
        # discarded inner CV fits alive or traversing arbitrary learned state.
        yield fitted


@contextmanager
def scoring_context(fitted_inputs):
    """Claim a fit's inputs for one prediction phase, including score materialization."""
    if not fitted_inputs.wrappers and fitted_inputs.marker is None:
        yield
        return
    with _WRITE_LOCK:
        if fitted_inputs.used:
            from cv_checkpoint import CheckpointError
            raise CheckpointError('Frozen checkpoint inputs were already claimed for scoring.')
        fitted_inputs.used = True
    scope = _WriteScope([], marker=fitted_inputs.marker, owner=fitted_inputs.owner, scoring=True)
    try:
        if scope.marker is not None:
            # The first byte belongs to the sticky error latch. Write the
            # phase separately so a concurrent worker refusal cannot be lost.
            try:
                with open(scope.marker, 'r+b', buffering=0) as status:
                    status.seek(1)
                    status.write(b'S')
            except OSError as exc:
                from cv_checkpoint import CheckpointError
                raise CheckpointError('Cannot mark the start of worker scoring.') from exc
        with _active_write_scope(scope, fitted_inputs.wrappers):
            yield
    finally:
        if fitted_inputs.cleanup is not None:
            fitted_inputs.cleanup()


def _search_dimensions(spec, field):
    if isinstance(spec, dict):
        for key, options in spec.items():
            path = key.split('__')
            if path[-1] == field:
                yield path, options
            if path[-1] in ('param_grid', 'param_distributions'):
                yield from _search_dimensions(options, field)
    elif isinstance(spec, (tuple, list, np.ndarray)):
        for part in spec:
            yield from _search_dimensions(part, field)
    else:
        yield [], None  # A distribution of replacement grids has unknown setters.


def _can_parallelize(jobs):
    return effective_n_jobs(None) != 1 if jobs is None else jobs != 1


def _check_search_rewrites(search, part, concurrent):
    from checkpoint_pipeline_cache import _COLLECTIONS, _configuration, _explicit_choices
    from cv_checkpoint import CheckpointError
    specs = ('param_grid', 'param_distributions')
    edits = [key.split('__') for key in part if 'estimator' in key.split('__') or key.split('__')[-1] in specs]
    if not edits:
        return
    nodes = list(_configuration((search.estimator, part)))
    nested = [item for item in nodes if isinstance(item, BaseSearchCV)]
    if not nested:
        return
    grids = [part] + [getattr(item, spec) for item in nested for spec in specs if hasattr(item, spec)]
    # A component named "estimator" in a numerical tuning path need not be a
    # write to a frozen wrapper. Resolve setter owners only for possible writes
    # in a potentially concurrent search.
    if not any(True for grid in grids for _ in _search_dimensions(grid, 'estimator')):
        return
    if (not concurrent and not any(_can_parallelize(item.get_params(deep=False).get('n_jobs', 1)) for item in nodes)
            and not any(not _explicit_choices(choices) or any(_can_parallelize(j) for j in choices)
                        for grid in grids for _, choices in _search_dimensions(grid, 'n_jobs'))):
        return
    if not any(_frozen_wrappers((search.estimator, part), include_public=True)):
        return
    for parts in edits:
        for i, field in enumerate(parts):
            if field not in (*specs, 'estimator'):
                continue
            try:
                owners = _setter_owners(search.estimator, part, parts[:i])
            except CheckpointError:
                _threaded_error()
            for owner in owners:
                if not isinstance(owner, BaseSearchCV):
                    continue
                if field in specs:
                    # An outer grid can turn on workers several searches
                    # below this replacement. The original inner specification
                    # cannot establish which tasks will share a fitted wrapper.
                    _threaded_error()
                paths = [p for spec in specs for p, _ in _search_dimensions(getattr(owner, spec, ()), 'estimator')]
                relative = parts[i + 1:]
                if relative and relative[-1] in (*_COLLECTIONS.values(), '_transformers', 'estimators'):
                    relative = relative[:-1]
                if any(not path or path[:len(relative)] == relative for path in paths):
                    _threaded_error()


def check_threaded_setters(model):
    """Check configured inner fits before sklearn can apply a finite error_score."""
    pending, seen = [(model, False)], set()
    while pending:
        value, inherited = pending.pop()
        if (not isinstance(value, (BaseEstimator, dict, list, tuple, np.ndarray)) or isinstance(value, FrozenEstimator)
                or (id(value), inherited) in seen):
            continue
        seen.add((id(value), inherited))
        concurrent = inherited
        if isinstance(value, BaseEstimator):
            params = value.get_params(deep=False)
            jobs = params.get('n_jobs', 1)
            concurrent = inherited or _can_parallelize(jobs)
            if isinstance(value, BaseSearchCV):
                spec = params.get('param_grid', params.get('param_distributions', {}))
                parts = spec if isinstance(spec, (list, tuple)) else [spec]
                if concurrent:
                    _check_parallel_search(value, parts, inherited)
                for part in parts:
                    check_setter_routes(value.estimator, part)
                    _check_search_rewrites(value, part, concurrent)
                # A parent grid can enable parallel execution on its child.
                if any(not isinstance(choices, (list, tuple, np.ndarray)) or any(_can_parallelize(j) for j in choices)
                       for _, choices in _search_dimensions(spec, 'n_jobs')):
                    concurrent = True
            children = params.values()
        elif isinstance(value, dict):
            children = value.values()
        elif isinstance(value, (tuple, list)):
            children = value
        elif isinstance(value, np.ndarray) and value.dtype.hasobject:
            children = value.flat
        else:
            continue
        pending.extend((child, concurrent) for child in children)


def frozen_alias_paths(value):
    """Find constructor paths that name the same fitted wrapper in a bound graph."""
    groups = {}
    for item, path in _frozen_wrappers(value):
        groups.setdefault((item._origin, item._digest), []).append(path)
    return [paths for paths in groups.values() if len(paths) > 1]


_PIPELINE_TRANSFORM_INPUT = signature(Pipeline).parameters['transform_input'].default


def plain_pipeline_input(pipeline):
    """These fits pass only X and y, so the stock X_val route is inactive."""
    names = pipeline.transform_input
    if names is None:
        return True
    # Earlier sklearn versions only allow lists or None. Keep both accepted
    # settings distinct in estimator identity, even when neither routes data.
    return (type(names) is tuple and len(names) == 1 and type(names[0]) is str
            and names[0] == 'X_val' and _PIPELINE_TRANSFORM_INPUT == names)


def _read_only_grid_fit(value):
    """A closed class of fits whose frozen scalers are only asked to transform."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    def plain(value):
        return type(value) in (type(None), bool, int, float, str)

    def visit(item, *, search=True, pretrained=False):
        if type(item) in (_CheckpointFrozen, FrozenEstimator):
            return visit(item.estimator, search=False, pretrained=True)
        if plain(item):
            return item is None or type(item) is str and item == 'passthrough'
        if type(item) not in (StandardScaler, DecisionTreeClassifier, Pipeline, GridSearchCV):
            return False
        # Cloning can carry application callbacks, metadata routing or
        # instance-specific hooks outside the constructor parameters.
        state = vars(item)
        if (not pretrained and state.keys() - item.get_params(deep=False).keys()
                or state.keys() & {'_skl_callbacks', '_metadata_request', '_parent_callback_ctx'}
                or any(callable(member) for member in state.values())):
            return False
        if type(item) is StandardScaler:
            return (item.copy is True and type(item.with_mean) is bool and type(item.with_std) is bool)
        if type(item) is DecisionTreeClassifier and not pretrained:
            return all(plain(v) for v in item.get_params(deep=False).values())
        if type(item) is Pipeline:
            return (item.memory is None and type(item.verbose) is bool and plain_pipeline_input(item)
                    and type(item.steps) is list
                    and all(visit(step, search=search, pretrained=pretrained) for _, step in item.steps))
        if type(item) is not GridSearchCV or not search or type(item.estimator) is not Pipeline:
            return False
        if (item.scoring is not None or type(item.refit) is not bool or type(item.cv) not in (int, type(None))
                or any(not plain(v) for k, v in item.get_params(deep=False).items()
                       if k not in ('estimator', 'param_grid')) or not visit(item.estimator, search=False)):
            return False
        steps = dict(item.estimator.steps)
        branches = item.param_grid if type(item.param_grid) is list else [item.param_grid]
        for branch in branches:
            if type(branch) is not dict:
                return False
            for key, options in branch.items():
                if type(options) not in (tuple, list):
                    return False
                if key in steps:
                    if not all(visit(option, search=False) for option in options):
                        return False
                else:
                    name, _, field = key.partition('__')
                    if (type(steps.get(name)) is not StandardScaler or name in branch
                            or field not in ('with_std', 'with_mean') or any(type(v) is not bool for v in options)):
                        return False
        return True

    return visit(value)


class _SearchChoices:
    def __init__(self):
        self.axes = set()
        self.defaults = []

    def record(self, estimator, path, name, spec):
        space = (*path, name)
        branches = spec if isinstance(spec, (tuple, list)) else [spec]
        if isinstance(spec, (tuple, list)):
            self.axes.add(space)
        for i, branch in enumerate(branches):
            if isinstance(branch, dict):
                base = (*space, i) if isinstance(spec, (tuple, list)) else space
                self.axes.update((*base, key) for key in branch)
        # Competing setters can replace a parent or its named collection
        # before a deeper edit. Do not infer its target from the old layout.
        removed = [tuple(p for key, options in branch.items()
                         if (p := _replaced_path(estimator, key, options)) is not None)
                   if type(branch) is dict and len(branch) == 1 else () for branch in branches]
        self.defaults.append(((*path, 'estimator'), space, removed))

    def conditions(self, path):
        selected = {path[:i]: {index} for i, index in enumerate(path) if path[:i] in self.axes}
        for base, space, removed in self.defaults:
            if path[:len(base)] != base:
                continue
            rest = path[len(base):]
            allowed = {i for i, branch in enumerate(removed)
                       if not any(rest[:len(p)] == p for p, _ in branch)}
            if not allowed:
                # Replacing the child keeps the wrapper itself alive. Another
                # snapshot containing it would observe that write in sklearn.
                keep_wrapper = any(write and rest == p for branch in removed for p, write in branch)
                return None, keep_wrapper
            if len(allowed) < len(removed):
                selected[space] = allowed
        return selected, False


def _replaced_path(model, parameter, options):
    """Resolve a guaranteed replacement through constructor fields and published named sklearn children."""
    from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
    from checkpoint_pipeline_cache import _COLLECTIONS, _explicit_choices, _standard_parameters
    path = ()
    parts = parameter.split('__')
    for i, name in enumerate(parts):
        if isinstance(model, FrozenEstimator):
            # FrozenEstimator.set_params(estimator=None) keeps its fitted
            # predictor. A distribution can draw None even on a later fit.
            if (parts[i:] == ['estimator'] and _explicit_choices(options) and len(options)
                    and all(value is not None for value in options)):
                return path, True
            return None
        if not isinstance(model, BaseEstimator):
            return None
        collection = _COLLECTIONS.get(type(model))
        if type(model) in (StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor):
            collection = 'estimators'
        if collection is None and not _standard_parameters(model):
            return None
        shallow = model.get_params(deep=False)
        if name in shallow:
            # A property can transform or ignore a setting while exposing
            # the same constructor value through get_params.
            if getattr_static(model, name, object()) is not shallow[name]:
                return None
            path += (name,)
            model = shallow[name]
            continue
        if collection is None:
            return None
        child = model.get_params(deep=True).get(name)
        # sklearn's named replacement updates a list of steps. A tuple can
        # still expose the name in get_params while retaining the old step.
        entries = shallow.get(collection)
        if type(entries) is not list:
            return None
        matches = [(collection, j, 1) for j, pair in enumerate(entries)
                   if isinstance(pair, (list, tuple)) and len(pair) >= 2
                   and isinstance(pair[0], str) and pair[0] == name and pair[1] is child]
        if len(matches) != 1:
            return None
        path += matches[0]
        model = child
    return path, False


_TRAINABLE_SOURCE = object()


def _source_roots(choice, replaced):
    # Adaptive outer dimensions choose one value for an entire public fit.
    # If they can change this search, its unconfigured inner defaults cannot
    # certify which heads survive. Actual configured candidates are rechecked.
    axes = None if replaced else _SearchChoices()
    ignored = [change for name, options in replaced if (change := _replaced_path(choice, name, options)) is not None]
    previous, read_only = [], None
    for wrapper, path in _frozen_wrappers(choice, include_public=True, axes=axes):
        if type(wrapper) is not _CheckpointFrozen:
            continue
        path = tuple(path)
        choices, keep_wrapper = axes.conditions(path) if axes is not None else ({}, False)
        for prefix, write in ignored:
            if path[:len(prefix)] == prefix:
                choices, keep_wrapper = None, write and path == prefix
                if not keep_wrapper:
                    break
        if choices is None and not keep_wrapper:
            continue
        if wrapper._origin in wrapper._nested_origins:
            _shared_wrapper_error()
        root = (wrapper._origin, wrapper._digest, frozenset() if keep_wrapper else wrapper._nested_origins,
                None if keep_wrapper or wrapper._for_fit else wrapper._source)
        for other, conditions in previous:
            try:
                _check_root_pair(root, other)
            except FrozenCheckpointError:
                # All inner alternatives and the eventual refit belong to one
                # sklearn fit. Distinct alternatives may exchange writes even
                # in serial. Waive only a proven read-only, exclusive pair.
                if choices is None or not any(axis in choices and choices[axis].isdisjoint(options)
                                               for axis, options in conditions.items()):
                    raise
                if read_only is None:
                    read_only = _read_only_grid_fit(choice)
                if not read_only:
                    raise
        previous.append((root, choices or {}))
        yield root
    trainable = _SnapshotSource(members=_retained_members(choice, ignored))
    if trainable.objects:
        for root, _ in previous:
            _check_retained_overlap(trainable, root[3])
        yield _TRAINABLE_SOURCE, None, frozenset(), trainable


def _shared_wrapper_error():
    raise FrozenCheckpointError('A frozen wrapper is shared across a pretrained snapshot boundary. '
                                'Use independent wrappers for those positions or run ordinary cross-validation.')


def _check_root_pair(left, right):
    origin, digest, nested, source = left
    other, other_digest, other_nested, other_source = right
    if origin is _TRAINABLE_SOURCE or other is _TRAINABLE_SOURCE:
        if origin is not other:
            trainable, frozen = (source, other_source) if origin is _TRAINABLE_SOURCE else (other_source, source)
            _check_retained_overlap(trainable, frozen)
        return
    if origin is not other and (origin in other_nested or other in nested or not nested.isdisjoint(other_nested)):
        _shared_wrapper_error()
    if ((origin is not other or digest != other_digest) and source is not None and other_source is not None
            and source.overlaps(other_source)):
        raise FrozenCheckpointError('Fitted state or array storage is shared across a pretrained snapshot boundary. '
                                    'Reuse the same frozen wrapper or supply independent fitted inputs.')


def check_fitted_aliases(*choice_groups, replaced=()):
    """Check coexisting references without enumerating an adaptive parameter grid."""
    earlier = set()
    for i, choices in enumerate(choice_groups):
        group = set()
        ignored = replaced
        if i and replaced:
            prefix = replaced[i - 1][0] + '__'
            ignored = [(name[len(prefix):], options) for name, options in replaced if name.startswith(prefix)]
        # An outer setter receives an independently cloned choice. Only a
        # custom clone inside that choice can retain its caller-owned inputs.
        for choice in choices:
            for root in _source_roots(choice, ignored):
                for other in earlier:
                    _check_root_pair(root, other)
                group.add(root)
        # Choices from the same dimension never coexist.
        earlier.update(group)


def _copy_inputs(value, *, own, retain_leaves=False, public=False, for_fit=False):
    """Copy parameter graphs without invoking ambient reducers on their parents."""
    memo = {}

    def visit(item):
        key = id(item)
        if key in memo:
            return memo[key]
        # Recursive constructor parameters cannot identify a checkpoint task.
        memo[key] = item, False
        cls = type(item)
        if public and isinstance(item, FrozenEstimator):
            # Reproduce sklearn's public clone behavior without exposing the
            # caller's trained estimator to application hooks.
            result, found = FrozenEstimator(pickle.loads(_capture(item.estimator)[0])), True
        elif cls is _CheckpointFrozen and item._for_fit:
            result, found = _restore(*_capture(item.estimator), item._origin,
                                     source=_SnapshotSource(item.estimator)), True
            if for_fit:
                result = result.__sklearn_clone__()
        elif cls is _CheckpointFrozen:
            result, found = item.__sklearn_clone__(), True
        elif isinstance(item, FrozenEstimator):
            if for_fit:
                raise FrozenCheckpointError('A custom fit clone requires a captured frozen predictor.')
            model = _wrapped(item)
            result = _restore(*_capture(model), _ORIGINS.setdefault(item, object()), source=_SnapshotSource(model))
            found = True
        elif own and isinstance(item, BaseEstimator):
            # A trainable estimator is configured and fitted as a normal sklearn
            # clone. Its old learned state need not support checkpoint storage.
            template = snapshot_inputs(item)
            result, found = clone(template), template is not item
            if result is item:
                raise FrozenCheckpointError('A trainable grid estimator must supply an independent clone')
        elif isinstance(item, (BaseEstimator, dict, tuple, list)):
            estimator = isinstance(item, BaseEstimator)
            if estimator:
                inputs = item.get_params(deep=False)
            elif isinstance(item, dict):
                inputs = item
            else:
                inputs = dict(enumerate(item))
            children = {name: visit(child) for name, child in inputs.items()}
            found = any(has_frozen for _, has_frozen in children.values())
            result = item
            if own or found:
                if estimator and found and not public:
                    # A joint clone of the caller's graph can preserve links
                    # that would disappear when a frozen child is detached.
                    _check_before_detaching(item)
                copied = {name: child for name, (child, _) in children.items()}
                if estimator:
                    # Standard sklearn estimators store constructor arguments in
                    # attributes of the same names. Bypass __copy__, deepcopy
                    # and pickle hooks on the containing estimator itself.
                    state = object.__getstate__(item)
                    if (type(state) is not dict or any(name not in state or state[name] is not child
                                                      for name, child in inputs.items())):
                        raise FrozenCheckpointError('Unsupported estimator layout around frozen parameters')
                    result = object.__new__(cls)
                    vars(result).update(state, **copied)
                    if not public and not for_fit and _custom_clone(item):
                        qualify_frozen_clones(result, initial=True)
                elif cls is dict:
                    result = copied
                elif cls in (tuple, list):
                    result = cls(copied.values())
                else:
                    raise FrozenCheckpointError('Unsupported container around frozen parameters')
        elif own and not retain_leaves:
            found = False
            result = item
            if cls is np.ndarray:
                _require_plain_dtype(item.dtype)
                if (item.dtype.hasobject or not item.flags.aligned
                        or not (item.flags.c_contiguous or item.flags.f_contiguous)):
                    raise FrozenCheckpointError('Unsupported array in frozen candidate parameters')
                result = pickle.loads(_dump(item))
            elif cls in (np.random.RandomState, np.random.Generator):
                result = pickle.loads(_dump(item))
            elif (item is not None and cls not in (str, bytes, bool, int, float, type(Path()))
                  and not (isinstance(item, np.generic) and cls is item.dtype.type)):
                raise FrozenCheckpointError('Unsupported frozen candidate parameter: ' + cls.__qualname__)
        else:
            result, found = item, False
        if own and not isinstance(item, FrozenEstimator):
            # sklearn clones each occurrence in a parameter dict, list or
            # tuple independently, even if two occurrences have one source.
            del memo[key]
        else:
            memo[key] = result, found
        return result, found

    return visit(value)[0]


def snapshot_inputs(value):
    """Detach nested frozen templates and grid choices before applying setters."""
    result = _copy_inputs(value, own=False)
    if result is not value and isinstance(value, BaseEstimator):
        check_fitted_aliases([result])
    return result


def owned_candidate_parameters(parameters):
    """Create a separate setter or receipt input for one frozen-aware candidate."""
    with candidate_clones():
        return _copy_inputs(parameters, own=True)


def supplies_estimator(value):
    """A later nested setter can mutate an estimator supplied through a grid."""
    if isinstance(value, BaseEstimator):
        return True
    if type(value) is dict:
        return any(supplies_estimator(child) for child in value.values())
    if type(value) in (tuple, list):
        return any(supplies_estimator(child) for child in value)
    return False


@contextmanager
def owned_candidate_setters(parameters, *, originals=None, ordinary=False):
    """Let the selected parent determine whether a bare model retains its fit."""
    owned = _copy_inputs(parameters, own=True, retain_leaves=ordinary)
    if ordinary:
        yield owned
        return
    # A mixed grid may replace the parent and its child in the same row.
    # sklearn's final setter knows which of the candidate's parents survived;
    # associate only its actual cloned input with the original fitted object.
    submitted = parameters if originals is None else originals
    sources = {id(owned[name]): model for name, model in submitted.items()
               if name.rsplit('__', 1)[-1] == 'estimator' and isinstance(model, BaseEstimator)
               and not isinstance(model, FrozenEstimator)}
    token = _SETTER_SOURCES.set(sources)
    try:
        yield owned
    finally:
        _SETTER_SOURCES.reset(token)
