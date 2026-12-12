"""Checked joblib storage for the Pipeline fits made by the checkpoint examples."""
import copyreg
from copy import deepcopy
from contextlib import contextmanager
import gc
from functools import lru_cache
import hashlib
from importlib.machinery import FrozenImporter
import inspect
from io import BytesIO
from mmap import mmap
from pathlib import Path
import pickle
import sys
import types

import joblib
import numpy as np
try:
    from numpy.lib.array_utils import byte_bounds
except ImportError:  # NumPy 1.x
    from numpy import byte_bounds
import sklearn
from sklearn import get_config
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection._search import BaseSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline
import sklearn.pipeline as sklearn_pipeline

import checkpoint_admission
import checkpoint_frozen
from checkpoint_frozen import scoring_context
from search_support import _io_path


_FORMAT = 'checkpoint-pipeline-v6'
_SEARCH_SPECS = ('param_grid', 'param_distributions')
_COLLECTIONS = {Pipeline: 'steps', FeatureUnion: 'transformer_list', ColumnTransformer: 'transformers'}
_HOOKS = {'__reduce__', '__reduce_ex__', '__getstate__', '__setstate__',
          '__getnewargs__', '__getnewargs_ex__', '__getattribute__', '__getattr__', '__setattr__', '__new__'}
_STOCK = sys.stdlib_module_names | {
    'numpy', 'scipy', 'sklearn', 'joblib', 'dwd', 'ensemble_dwd', 'pandas'}


def _fail(message):
    from cv_checkpoint import CheckpointError
    raise CheckpointError(message)


def _unsafe(step, cls):
    _fail(f'Pipeline cache step {step!r} uses custom pickle serialization on {cls.__qualname__}. '
          'Set memory=None on the caching pipeline or use stock serialization.')


@lru_cache(maxsize=64)
def _installed_codes(module_name, origin):
    """Recover original definitions without importing or executing application code."""
    if origin == 'frozen':
        code = FrozenImporter.get_code(module_name)
    else:
        code = compile(Path(origin).read_bytes(), origin, 'exec', dont_inherit=True)
    found = {}
    pending = [code]
    while pending:
        current = pending.pop()
        found[current.co_qualname, current.co_firstlineno] = current
        pending.extend(c for c in current.co_consts if type(c) is types.CodeType)
    return found


def _installed_function(fn, *, owner=None, module_names=None, definition=None):
    if type(fn) is not types.FunctionType:
        return False
    namespace = fn.__globals__
    name = namespace.get('__name__')
    if type(name) is not str or name.partition('.')[0] not in _STOCK:
        return False
    if module_names is not None and name not in module_names:
        return False
    module = sys.modules.get(name)
    if module is None or namespace is not vars(module):
        return False
    code = fn.__code__
    if definition is not None and code.co_qualname != definition:
        return False
    # A stock decorator can close over an application function. Only the
    # normal zero-argument-super cell belongs to the defining class.
    if fn.__closure__ is not None and not (
            owner is not None and code.co_freevars == ('__class__',)
            and fn.__closure__[0].cell_contents is owner):
        return False
    origin = getattr(module.__spec__, 'origin', None)
    if origin == 'frozen':
        if code.co_filename != f'<frozen {name}>':
            return False
    elif not origin or not origin.endswith('.py') or Path(code.co_filename) != Path(origin):
        return False
    return code == _installed_codes(name, origin).get((code.co_qualname, code.co_firstlineno))


def _published_stock_class(cls, module_name):
    if type(module_name) is not str or module_name.partition('.')[0] not in _STOCK:
        return False
    binding = sys.modules.get(module_name)
    for part in cls.__qualname__.split('.'):
        if not isinstance(binding, (types.ModuleType, type)):
            return False
        binding = vars(binding).get(part)
    return binding is cls


def _stock_hook(owner, hook):
    name = owner.__module__
    if name.partition('.')[0] not in _STOCK:
        return False
    method = vars(owner)[hook]
    if type(method) in (classmethod, staticmethod):
        method = method.__func__
    if type(method) is types.FunctionType:
        # A library may publish its class under a shorter public module name.
        # The actual hook's defining globals must also contain this exact class.
        return (_published_stock_class(owner, method.__globals__.get('__name__'))
                and _installed_function(method, owner=owner, definition=owner.__qualname__ + '.' + hook))
    # Native descriptors identify their C-level owner directly. A callable
    # object merely advertising a stock module has no such binding.
    if type(method) in (types.MethodDescriptorType, types.WrapperDescriptorType,
                        types.ClassMethodDescriptorType, types.GetSetDescriptorType):
        return method.__objclass__ is owner and method.__name__ == hook
    if type(method) is types.BuiltinFunctionType:
        return method.__self__ is owner and method.__name__ == hook
    return False


def _numpy_registration(cls, fn):
    name = '_DType_reduce' if cls is type(np.dtype) else '_ufunc_reduce' if cls is np.ufunc else None
    # NumPy deletes its two registration functions after initialization.
    # Their installed top-level code and defining globals remain verifiable.
    return (name is not None and _installed_function(fn, module_names=('numpy.core', 'numpy._core'),
                                                    definition=name)
            and fn.__defaults__ is None and fn.__kwdefaults__ is None)


def _buffer_owners(value):
    while isinstance(value, (np.ndarray, np.generic, memoryview, pickle.PickleBuffer)):
        if isinstance(value, np.ndarray):
            value = np.ndarray.base.__get__(value)
        elif isinstance(value, np.generic):
            if not _published_stock_class(type(value), type(value).__module__):
                return
            value = value.base
        else:
            value = memoryview(value).obj if type(value) is pickle.PickleBuffer else value.obj
        if value is None or type(value) is bytes:
            return
        yield value


@lru_cache(maxsize=256)
def _declares_buffer(cls):
    protocols = {'__array_interface__', '__array_struct__', '__array__', '__buffer__',
                 '__dlpack__', '__cuda_array_interface__'}
    return any(not protocols.isdisjoint(vars(base)) for base in cls.__mro__)


class _Storage:
    """Conservative byte bounds; addresses are local to the call and never enter a cache key."""

    def __init__(self):
        self.spans = set()
        self.unknown = False

    def observe(self, value):
        cls = type(value)
        if isinstance(value, np.ndarray):
            array = np.ndarray.view(value, type=np.ndarray)
        elif isinstance(value, np.generic):
            if not _published_stock_class(cls, cls.__module__):
                self.unknown = True
                return
            array = np.generic.__array__(value)
        elif cls in (bytearray, memoryview, pickle.PickleBuffer):
            try:
                array = np.asarray(memoryview(value))
            except (BufferError, TypeError, ValueError, NotImplementedError):
                self.unknown = True
                return
            if array.flags.owndata:
                self.unknown = True
                return
        else:
            # Never invoke an application's array conversion or buffer hook.
            if _declares_buffer(cls):
                self.unknown = True
            elif sys.version_info < (3, 12):
                # Before PEP 688, native buffers have no visible __buffer__
                # method and Python classes cannot implement the protocol.
                try:
                    memoryview(value).release()
                except TypeError:
                    pass
                except (BufferError, ValueError):
                    self.unknown = True
                else:
                    self.unknown = True
            return
        if not array.size:
            return
        span = byte_bounds(array)
        self.spans.add(span)
        owner = value
        for owner in _buffer_owners(value):
            pass
        # A native or application holder can hide fitted storage from the
        # Python object graph. Only reuse independently bounded, owned data.
        if not isinstance(owner, (np.ndarray, np.generic, bytes, bytearray, mmap)):
            self.unknown = True
        return span

    def overlaps(self, other):
        return checkpoint_frozen.storage_overlaps(sorted(self.spans), sorted(other.spans))


def _plain_buffer_dtype(dtype):
    # Compound fields, metadata and extension dtypes can hold Python objects
    # outside the visible array bytes. An object array exposes its elements
    # individually to the live traversal below.
    return (dtype.fields is None and dtype.subdtype is None and dtype.metadata is None
            and dtype.kind in 'biufcSUOmM' and type(dtype) is type(np.dtype(dtype.char)))


class _References:
    def __init__(self, value, *, track_contents=True):
        self.track_contents = track_contents
        self.visible = set()
        self.heads = {}
        self.storage = _Storage()
        self.buffers, self.buffer_spans, self.anchors = {}, {}, {}
        self.local = False
        # Follow the live scientific graph. Pickle also visits temporary
        # buffers created by ndarray reducers; those are not distinct views
        # held by the estimator or the returned transformed data.
        pending, seen, live = [value], set(), _Storage()
        while pending:
            item = pending.pop()
            cls = type(item)
            if (id(item) in seen or cls in (str, bytes, bool, int, float, complex, type(None))
                    or isinstance(item, (FrozenEstimator, _Memory, type, types.ModuleType,
                                         types.FunctionType, types.CodeType))):
                continue
            seen.add(id(item))
            if cls in (types.MethodType, types.BuiltinFunctionType, types.MethodWrapperType):
                # Pickle restores an instance method by looking it up on the
                # restored receiver. That receiver can be a view into fitted
                # storage even when the method itself exposes no buffer.
                receiver = item.__self__
                if receiver is not None and not isinstance(receiver, (type, types.ModuleType)):
                    self.local = True
                continue
            if isinstance(item, np.dtype):
                self.local |= not _plain_buffer_dtype(item)
                continue
            if isinstance(item, (np.random.Generator, np.random.BitGenerator,
                                 np.random.RandomState, np.random.SeedSequence)):
                self.local = True
                continue
            if isinstance(item, np.generic):
                if not _published_stock_class(cls, cls.__module__):
                    self.local = True
                    continue
                self.local |= not _plain_buffer_dtype(item.dtype)
                if item.base is None and not isinstance(item, np.void):
                    continue
            if isinstance(item, (np.ndarray, np.generic, bytearray, memoryview, pickle.PickleBuffer)):
                span = live.observe(item)
                self.buffers[id(item)] = item
                if span is not None:
                    self.buffer_spans[id(item)] = span
                if cls in (memoryview, pickle.PickleBuffer):
                    self.local = True
                if isinstance(item, np.ndarray):
                    raw = np.ndarray.view(item, type=np.ndarray)
                    self.local |= not _plain_buffer_dtype(raw.dtype)
                    if raw.dtype.hasobject:
                        pending.extend(raw.flat)
                    if hasattr(item, '__dict__'):
                        pending.append(vars(item))
                continue
            if cls not in (dict, list, tuple, set, frozenset):
                live.observe(item)
            pending.extend(gc.get_referents(item))
        end = 0
        for start, stop in sorted(self.buffer_spans.values()):
            if start < end:
                self.local = True
                break
            end = stop
        self.local |= live.unknown

    def prepare(self):
        self.bindings = (*self.heads, *self.anchors.values())
        self.indices = {id(value): i for i, value in enumerate(self.bindings)}
        self.contents = {}
        self.content_ids = set()
        self.protected = _Storage()
        self.exposes_content = self.local or (bool(self.heads) and self.storage.unknown)
        for head in self.heads:
            members = self.contents[head] = tuple(checkpoint_frozen.fitted_members(head.estimator, backing=True))
            ids = set(map(id, members))
            storage = _Storage()
            for member in members:
                storage.observe(member)
            # Separate opaque reductions also hide sharing *between* two
            # heads. A cached number could depend on those heads' aliases.
            if (not ids.isdisjoint(self.content_ids) or not ids.isdisjoint(self.visible)
                    or storage.unknown or storage.overlaps(self.protected) or storage.overlaps(self.storage)):
                self.exposes_content = True
            self.content_ids.update(ids)
            self.protected.spans.update(storage.spans)
        self.visible.clear()

    def buffer_state(self, step):
        if not self.buffers or self.exposes_content:
            return None
        stream = _HashStream()
        state = _dump(tuple(self.buffers.values()), stream, step)
        return state, stream.digest.digest()

    def changed(self, step):
        changed = False
        try:
            for head, digest in self.heads.items():
                if (head._scientific_reduction()[1][1] != digest
                        or tuple(map(id, self.contents[head])) != tuple(map(id, checkpoint_frozen.fitted_members(
                            head.estimator, backing=True)))):
                    changed = True
        except checkpoint_frozen.FrozenCheckpointError as exc:
            from cv_checkpoint import CheckpointError
            raise CheckpointError(f'Cannot verify the frozen input after pipeline cache step {step!r}.') from exc
        return changed

    def cannot_restore_aliases(self, observed):
        unbound = [span for key, span in observed.buffer_spans.items() if key not in self.indices]
        return (self.exposes_content or bool(observed.heads.keys() - self.heads.keys())
                or not self.content_ids.isdisjoint(observed.visible) or observed.storage.unknown
                or self.protected.overlaps(observed.storage) or observed.local
                or checkpoint_frozen.storage_overlaps(sorted(self.buffer_spans.values()), sorted(unbound)))


class _CheckedPickler(pickle.Pickler):
    """Check objects actually visited by pickle, including keys, slots and reducer arguments."""

    def __init__(self, stream, step, observed, inputs):
        super().__init__(stream, protocol=5)
        self.step = step
        self.observed = observed
        self.inputs = inputs
        self.checked_types = set()
        self.sources = {}
        self.arrays = []
        self.numpy_format = hashlib.sha256()

    def reducer_override(self, value):
        if isinstance(value, np.dtype) and _plain_buffer_dtype(value):
            # Width alone conflates C types on some platforms. Preserve the
            # true type code, time units or text width, byte order and builtin
            # singleton status of each dtype used by arrays and boxed scalars.
            code = value.str[1:] if value.kind in 'SUmM' else value.char
            if value is np.dtype(code):
                return np.dtype, (code,)
            return checkpoint_frozen._restore_dtype, (code, value.byteorder)
        # Persist the scientific Pipeline's public setting even for a nested
        # fitted pipeline. The live adapter itself belongs to this fit only.
        if type(value) is _Memory:
            return type(value.location), (str.__str__(value.location),)
        if type(value) is checkpoint_frozen._CheckpointFrozen:
            reduction = value._scientific_reduction()
            if self.observed is not None:
                self.observed.heads[value] = reduction[1][1]
            return reduction
        return NotImplemented

    def persistent_id(self, value):
        cls = type(value)
        if self.observed is not None and id(value) in self.observed.buffers:
            self.observed.anchors.setdefault(id(value), value)
        if (self.observed is not None and self.observed.track_contents
                and cls not in (str, bytes, int, bool, float, complex, tuple, type(None))
                and not isinstance(value, np.dtype)):
            self.observed.visible.add(id(value))
            self.observed.storage.observe(value)
            if isinstance(value, (np.ndarray, memoryview)):
                self.observed.visible.update(map(id, _buffer_owners(value)))
        reducer = copyreg.dispatch_table.get(cls)
        # NumPy registers these two global type reducers itself on both the
        # supported floor and current releases. Other registrations need not
        # preserve the state represented by their target type.
        if reducer is not None and not _numpy_registration(cls, reducer):
            _unsafe(self.step, cls)
        if (cls in (np.random.Generator, np.random.RandomState, np.random.SeedSequence)
                or cls in checkpoint_frozen._BIT_GENERATORS):
            # The local fit retains the live stream. NumPy's ordinary pickle
            # may reconstruct a different SeedSequence; never write or read
            # an RNG through this persistent cache.
            if self.observed is not None:
                self.observed.local = True
            elif self.inputs is not None:
                _fail(f'Unexpected RNG in the cached result for step {self.step!r}. Use a fresh cache directory.')
            return 'local RNG'
        if cls is _Memory:
            # reducer_override above emits the original public location.
            return None
        if isinstance(value, FrozenEstimator):
            if cls is not checkpoint_frozen._CheckpointFrozen:
                _fail(f'Pipeline cache step {self.step!r} lost the checkpoint-owned frozen snapshot. '
                      'Set memory=None or preserve the snapshot during transport.')
            if self.observed is not None:
                self.observed.heads.setdefault(value, None)
            if self.inputs is not None and id(value) in self.inputs.indices:
                # The input key already commits to this head's scientific
                # content. Keep sklearn's actual shared object on a cache hit.
                return self.inputs.indices[id(value)]
            return None
        if cls in (str, bytes, int, float, bool, type(None)):
            return None
        containers = (dict, list, tuple, set, frozenset, np.ndarray)
        if (cls not in self.checked_types and isinstance(value, containers) and cls not in containers
                and not _published_stock_class(cls, cls.__module__)):
            _fail(f'Pipeline cache step {self.step!r} contains unsupported container subclass '
                  f'{cls.__qualname__}. Set memory=None on the caching pipeline.')
        if isinstance(value, np.ndarray):
            dt = value.dtype
            self.arrays.append((value.shape, value.strides, dt.char, dt.byteorder, dt.str,
                                bool(value.flags.writeable), bool(value.flags.aligned)))
        if isinstance(value, (np.generic, np.ndarray, np.dtype)):
            dt = value if isinstance(value, np.dtype) else value.dtype
            plain = _plain_buffer_dtype(dt)
            if isinstance(value, np.generic):
                plain = plain and cls is dt.type
                # NumPy strips trailing NULs when reducing a boxed text value.
                if plain and dt.kind in 'SU':
                    plain = len(value) == len(np.generic.item(value))
            if self.observed is not None and not plain:
                self.observed.local = True
            if plain:
                # The stock pickle may spell distinct live NumPy types and
                # formats identically. Include their actual representation in
                # both the call key and the check on the restored fitted state.
                self.numpy_format.update(pickle.dumps((cls.__module__, cls.__qualname__, dt.num, dt.str,
                                                       dt.byteorder, dt.isbuiltin, dt.flags), protocol=5))
                if isinstance(value, np.generic):
                    self.numpy_format.update(np.generic.tobytes(value))
        fields = getattr(value, '__dict__', None)
        if type(fields) is dict and not _HOOKS.isdisjoint(fields):
            _unsafe(self.step, cls)
        if cls not in self.checked_types:
            for base in cls.__mro__:
                for hook in _HOOKS.intersection(vars(base)):
                    if not _stock_hook(base, hook):
                        _unsafe(self.step, cls)
            self.checked_types.add(cls)
        if type(value) is types.FunctionType and value not in (
                checkpoint_frozen._restore, checkpoint_frozen._restore_for_fit, checkpoint_frozen._restore_dtype):
            # A reducer's reconstruction function is itself part of the
            # serialized object graph. A copied module/name is not authority
            # to execute application code while materializing a cache hit.
            if not _installed_function(value):
                _unsafe(self.step, cls)
        if isinstance(value, (type, types.FunctionType)):
            module = value.__module__
            if module and module.partition('.')[0] not in _STOCK and module not in self.sources:
                from cv_checkpoint import _file_hash
                source = inspect.getsourcefile(value)
                if source is None:
                    _fail(f'Pipeline cache step {self.step!r} cannot identify source for {module!r}. '
                          'Set memory=None on the caching pipeline.')
                self.sources[module] = _file_hash(Path(source))
        return None if self.inputs is None else self.inputs.indices.get(id(value))


class _HashStream:
    def __init__(self):
        self.digest = hashlib.sha256()

    def write(self, data):
        view = pickle.PickleBuffer(data).raw()
        self.digest.update(view)
        return view.nbytes


def _dump(value, stream, step, *, observed=None, inputs=None):
    from cv_checkpoint import CheckpointError
    writer = _CheckedPickler(stream, step, observed, inputs)
    try:
        writer.dump(value)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f'Cannot serialize pipeline cache step {step!r}. Set memory=None.') from exc
    return tuple(sorted(writer.sources.items())), tuple(writer.arrays), writer.numpy_format.digest()


class _UseCurrentFit(Exception):
    """Return the checked fit to this caller without publishing it to joblib."""


def _fit_and_pack(key, function, args, kwargs, step, verified, failures, inputs):
    from cv_checkpoint import CheckpointError
    # joblib only sees the completed envelope. Exceptions raised while fitting
    # or serializing leave no result that another invocation can load.
    before = inputs.buffer_state(step)
    result = function(*args, **kwargs)
    # A nested search may turn a refused fit into a finite score. Its result
    # must never enter the shared directory, even if the outer fold aborts.
    checkpoint_frozen.check_write_failures(failures)
    checkpoint_admission.check_guarded_cache_output(result, inputs.admission_heads, step)
    stream = BytesIO()
    observed = _References(result, track_contents=bool(inputs.content_ids))
    try:
        state = _dump(result, stream, step, observed=observed, inputs=inputs)
    except CheckpointError as exc:
        # A valid fitted buffer view can also be intrinsically unpicklable.
        # Keep the actual fit once its observed alias rules out caching.
        if not (isinstance(exc.__cause__, (TypeError, BufferError, pickle.PicklingError))
                and inputs.cannot_restore_aliases(observed)):
            raise
        inputs.changed(step)
        verified.append(result)
        raise _UseCurrentFit from exc
    # A transformer can retain its pickle as a compressed stream or pass it
    # to a later step. Once a fit exports a live frozen predictor, its checked
    # results can serve this operation but must not enter a persistent cache.
    # A hit cannot replay mutations to a caller-owned input. Nor can an
    # opaque frozen reduction preserve a second path to one of its members.
    if (inputs.changed(step) or checkpoint_frozen.active_transport_marker(failures) is not None
            or inputs.cannot_restore_aliases(observed) or inputs.buffer_state(step) != before):
        verified.append(result)
        raise _UseCurrentFit
    payload = stream.getvalue()
    envelope = key, hashlib.sha256(payload).digest(), state, payload
    verified.append(result)
    _unpack(envelope, key, step, inputs, checking_fit=True)
    return envelope


def _unpack(envelope, key, step, inputs, *, checking_fit=False):
    if (type(envelope) is not tuple or len(envelope) != 4 or envelope[0] != key
            or type(envelope[3]) is not bytes or hashlib.sha256(envelope[3]).digest() != envelope[1]):
        _fail(f'Invalid checked pipeline cache entry for step {step!r}. Use a fresh cache directory.')
    state, payload = envelope[2:]
    try:
        reader = pickle.Unpickler(BytesIO(payload))
        reader.persistent_load = inputs.bindings.__getitem__
        result = reader.load()
    except Exception as exc:
        from cv_checkpoint import CheckpointError
        raise CheckpointError(f'Cannot restore pipeline cache step {step!r}. Use a fresh cache directory.') from exc
    checkpoint_admission.check_guarded_cache_output(result, inputs.admission_heads, step)
    # Recheck local hooks and fitted-only types under the current process.
    # For example a reducer can be registered after a clean cache was written.
    restored = _dump(result, _HashStream(), step, inputs=inputs)
    if restored != state:
        if checking_fit and restored[0] == state[0]:
            # NumPy could not reproduce the live layout, scalar value or
            # descriptor using this reducer. Only the live fit is usable.
            raise _UseCurrentFit
        _fail(f'Pipeline cache step {step!r} changed source or array layout during restoration. '
              'Set memory=None on the caching pipeline.')
    return result


class _Memory:
    """Memory interface cloned with a private Pipeline, including inner search clones."""

    def __init__(self, location, authority, failures, names=(), choices=None):
        self.location, self.authority, self.names = location, authority, names
        self.failures = failures
        self.choices = choices

    def __deepcopy__(self, memo):
        # Clones in the fold's sequential/threading backend share admission
        # failures, even if an inner GridSearchCV converts one into error_score.
        return self

    def __reduce_ex__(self, protocol):
        # A separate nested process would lose the fit's shared failure list.
        # Stop at dispatch, before its error_score policy can hide a refusal.
        from cv_checkpoint import CheckpointError
        error = CheckpointError('An active checkpoint pipeline cache cannot be transferred to a '
                                'nested process. Use the fold backend or set memory=None.')
        self.failures.append(error)
        raise error

    def cache(self, function, *, ignore=()):
        # sklearn 1.10 adds callback_params for callback notifications only.
        # Transformer metadata still travels in params and stays in the key.
        ignored = set(ignore)
        plain = getattr(sklearn_pipeline, '_fit_transform_one', None)
        callbacks = getattr(sklearn_pipeline, '_fit_transform_one_with_callbacks', None)
        signature = inspect.signature(function)
        data_fields = {'transformer', 'X', 'y', 'weight', 'message_clsname', 'message', 'params'}
        supported = ((function is plain and not ignored)
                     or (function is callbacks and ignored in (
                         {'caller', 'callback_ctx'}, {'caller', 'callback_ctx', 'callback_params'})))
        if not supported or set(signature.parameters) != data_fields | ignored:
            from cv_checkpoint import CheckpointError
            error = CheckpointError('Unsupported sklearn Pipeline cache call. Set memory=None on the caching pipeline.')
            self.failures.append(error)
            raise error
        memory = joblib.Memory(_io_path(Path(self.location) / _FORMAT), verbose=0)
        memo = memory.cache(_fit_and_pack, ignore=['function', 'args', 'kwargs', 'step', 'verified',
                                                   'failures', 'inputs'])
        names = iter(self.names)

        def fit_transform(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            data = {k: v for k, v in bound.arguments.items() if k not in ignored}
            step = next(names, type(data['transformer']).__qualname__)
            from cv_checkpoint import CheckpointError
            try:
                with checkpoint_frozen._WRITE_LOCK:
                    scope = checkpoint_frozen._ACTIVE_WRITES.get(id(self.failures))
                    heads = tuple(scope.bound) if scope is not None else ()
                named_scores = checkpoint_admission.check_guarded_cache_input(data['transformer'], heads, step)
                stream = _HashStream()
                inputs = _References(data)
                inputs.admission_heads = heads
                state = _dump((data, get_config(), np.geterr()), stream, step, observed=inputs)
                inputs.prepare()
                key = (self.authority, function.__name__, state, stream.digest.hexdigest())
                if named_scores:
                    key += (named_scores,)
                verified = []
                with checkpoint_frozen.bind_write_scope(self.failures):
                    checkpoint_frozen.check_write_failures(self.failures)
                    exported = checkpoint_frozen.active_transport_marker(self.failures) is not None
                    cache_call = _fit_and_pack if exported or inputs.exposes_content else memo
                    try:
                        envelope = cache_call(key, function, args, kwargs, step, verified, self.failures, inputs)
                    except _UseCurrentFit:
                        return verified[0]
                    return verified[0] if verified else _unpack(envelope, key, step, inputs)
            except CheckpointError as exc:
                self.failures.append(exc)
                raise

        return fit_transform


def _configuration(value):
    """Visit supplied estimators, including Pipelines supplied in an inner search grid."""
    pending, seen = [value], set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, FrozenEstimator):
            continue
        if isinstance(item, BaseEstimator):
            yield item
            pending.extend(item.get_params(deep=False).values())
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif isinstance(item, np.ndarray) and item.dtype.hasobject:
            pending.extend(item.flat)


def _enabled(value):
    return getattr(value, 'location', value) is not None


def _steps(pipe):
    return [(name, step) for name, step in pipe.steps[:-1] if step is not None and not isinstance(step, str)]


def _check_threaded_setters(model):
    try:
        checkpoint_frozen.check_threaded_setters(model)
    except checkpoint_frozen.FrozenCheckpointError as exc:
        from cv_checkpoint import CheckpointError
        raise CheckpointError(str(exc)) from exc


def check(model):
    _check_threaded_setters(model)
    for pipe in _configuration(model):
        if isinstance(pipe, Pipeline) and _enabled(pipe.memory):
            for name, step in _steps(pipe):
                _dump(step, _HashStream(), name)
        if isinstance(pipe, BaseSearchCV):
            for name in _SEARCH_SPECS:
                grid = getattr(pipe, name, ())
                for part in (grid if isinstance(grid, (list, tuple)) else [grid]):
                    _check_nested_search_edits(pipe.estimator, part)
                    for key in part:
                        if key.split('__')[-1] == 'memory':
                            _uses_pipeline_memory(pipe.estimator, part, key)


def _wrap_location(location, authority, failures, names=(), choices=None):
    if not _enabled(location) or isinstance(location, _Memory):
        return location
    if type(location) not in (str, np.str_):
        _fail('Checkpointed Pipeline caching requires a directory string or memory=None.')
    return _Memory(location, authority, failures, names, choices)


def _unknown_owner():
    _fail('Cannot resolve a consistent owner for an inner memory grid. '
          'Configure memory directly on each Pipeline supplied as a choice.')


def _explicit_choices(values):
    return type(values) in (list, tuple) or type(values) is np.ndarray and values.ndim == 1


def _standard_parameters(estimator):
    cls = type(estimator)
    return (isinstance(estimator, BaseEstimator) and cls.set_params is BaseEstimator.set_params
            and cls.get_params is BaseEstimator.get_params and cls.__setattr__ is object.__setattr__
            and cls.__getattribute__ is object.__getattribute__
            and 'set_params' not in vars(estimator) and 'get_params' not in vars(estimator))


def _child_choices(parent, prefix, child, grid, named_collections):
    # Read only the path receiving the nested setter. In particular a clone
    # of FrozenEstimator can share the live fit: trial setters are unsafe.
    cls = type(parent)
    collection = named_collections.get(cls)
    if collection is None and not (_standard_parameters(parent) and _published_stock_class(cls, cls.__module__)):
        _unknown_owner()
    if cls is ColumnTransformer and prefix + '_transformers' in grid:
        _unknown_owner()
    key = prefix + child
    if collection is None or child in parent.get_params(deep=False):
        value = inspect.getattr_static(parent, child, None)
        if value is None and key not in grid:
            _unknown_owner()
        default = [value]
    else:
        # Pipeline and FeatureUnion install the whole collection first. A
        # ColumnTransformer routes named setters via its prior _transformers
        # view, even when its public transformers argument is also replaced.
        collections = [vars(parent)[collection]]
        if cls is not ColumnTransformer and prefix + collection in grid:
            collections = grid[prefix + collection]
        if not _explicit_choices(collections):
            _unknown_owner()
        default = []
        for entries in collections:
            if type(entries) not in (list, tuple):
                _unknown_owner()
            if type(entries) is tuple and cls is not ColumnTransformer and key in grid:
                # sklearn can route a nested setter to the named replacement
                # while the estimator still fits the original tuple member.
                _unknown_owner()
            matches = [item[1] for item in entries if type(item) in (list, tuple) and len(item) >= 2
                       and type(item[0]) is str and item[0] == child]
            if len(matches) != 1:
                _unknown_owner()
            default.extend(matches)
    values = grid.get(key, default)
    if not _explicit_choices(values) or len(values) == 0:
        _unknown_owner()
    return values


def _owners(estimator, grid, path, collections=_COLLECTIONS):
    parents = [estimator]
    prefix = ''
    for child in path:
        # Different paths can point at the same supplied choice. Visit it once
        # per level without taking a product with unrelated grid dimensions.
        children = {id(value): value for parent in parents
                    for value in _child_choices(parent, prefix, child, grid, collections)}
        parents = children.values()
        prefix += child + '__'
    return parents


def _uses_pipeline_memory(estimator, grid, name):
    choices = grid[name]
    parents = _owners(estimator, grid, name.split('__')[:-1])
    for parent in parents:
        if type(parent) is Pipeline:
            continue
        # BaseEstimator.set_params uses setattr. A property can forward memory
        # to another pipeline, even on a class inheriting standard get/set.
        if (not _standard_parameters(parent) or 'memory' not in vars(parent)
                or inspect.isdatadescriptor(inspect.getattr_static(type(parent), 'memory', None))):
            _unknown_owner()
    # Only a known recipient gives None the ordinary meaning of a disabled
    # cache. A forwarding property may resolve it to a default directory.
    if _explicit_choices(choices) and all(value is None for value in choices):
        return False
    kinds = {type(parent) is Pipeline for parent in parents}
    if len(kinds) != 1:
        _unknown_owner()
    if True not in kinds:
        return False
    if not _explicit_choices(choices):
        _fail('Checkpointing requires explicit memory choices in an inner search.')
    return any(_enabled(value) for value in choices)


def _memory_paths(spec):
    """Read memory dimensions in literal conditional grids, including proposed replacement grids."""
    if _explicit_choices(spec):
        for part in spec:
            yield from _memory_paths(part)
    elif isinstance(spec, dict):
        for key, choices in spec.items():
            path = key.split('__')
            if path[-1] == 'memory':
                yield path
            elif path[-1] in _SEARCH_SPECS:
                yield from _memory_paths(choices)
    else:
        # An arbitrary distribution of parameter grids can introduce a cache.
        yield ['memory']


def _check_nested_search_edits(estimator, grid):
    edits = [key.split('__') for key in grid
             if 'estimator' in key.split('__') or key.split('__')[-1] in _SEARCH_SPECS]
    if not edits:
        return
    nested_paths = [path for search in _configuration((estimator, grid)) if isinstance(search, BaseSearchCV)
                    for spec in _SEARCH_SPECS for path in _memory_paths(getattr(search, spec, ()))]
    message = ('An outer search cannot reconfigure a nested search specification or its pipeline cache owner. '
               'Supply the fully configured inner search as an estimator choice.')
    for parts in edits:
        field = parts[-1]
        if field in _SEARCH_SPECS and (nested_paths or any(_memory_paths(grid['__'.join(parts)]))):
            # This replacement is interpreted only when the inner search fits,
            # after its original specification received its cache adapters.
            if any(isinstance(owner, BaseSearchCV) for owner in _owners(estimator, grid, parts[:-1])):
                _fail(message)
        for i, component in enumerate(parts):
            if component != 'estimator' or not nested_paths:
                continue
            relative = parts[i + 1:]
            # A whole named collection can replace every owner below it.
            if relative and relative[-1] in (*_COLLECTIONS.values(), '_transformers'):
                relative = relative[:-1]
            if any(path[:len(relative)] == relative for path in nested_paths):
                if any(isinstance(owner, BaseSearchCV) for owner in _owners(estimator, grid, parts[:i])):
                    _fail(message)


def _wrap_grid(estimator, grid, authority, failures):
    if isinstance(grid, (list, tuple)):
        return type(grid)(_wrap_grid(estimator, part, authority, failures) for part in grid)
    if not isinstance(grid, dict):
        return grid
    result = grid.copy()
    for name, choices in grid.items():
        if name.split('__')[-1] == 'memory' and _uses_pipeline_memory(estimator, grid, name):
            result[name] = [_wrap_location(value, authority, failures, choices=choices) for value in choices]
    return result


def _restore_public_settings(root, changes):
    # A meta-estimator may retain an executed clone behind an ordinary Python
    # helper, e.g. CalibratedClassifierCV.calibrated_classifiers_. Follow real
    # object references; avoid walking modules, code and numeric buffers.
    pending, seen = [root], set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, Pipeline) and isinstance(item.memory, _Memory):
            item.memory = item.memory.location
        if isinstance(item, BaseSearchCV):
            for name in ('param_grid', 'param_distributions'):
                grid = getattr(item, name, ())
                for part in (grid if isinstance(grid, (tuple, list)) else [grid]):
                    for key, choices in part.items():
                        if key.split('__')[-1] == 'memory' and isinstance(choices, list):
                            for value in choices:
                                if isinstance(value, _Memory) and value.choices is not None:
                                    part[key] = deepcopy(value.choices)
                                    break
        if isinstance(item, dict):
            for k, v in item.items():
                if isinstance(v, _Memory):
                    item[k] = v.location
                else:
                    pending.extend((k, v))
        elif isinstance(item, list):
            for i, v in enumerate(item):
                if isinstance(v, _Memory):
                    item[i] = v.location
                else:
                    pending.append(v)
        elif isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                # MaskedArray.flat wraps an assigned string in a 0-D array.
                # Restore the actual object column without touching its mask.
                values = np.asarray(item).flat
                for i, v in enumerate(values):
                    if isinstance(v, _Memory):
                        values[i] = v.location
                    else:
                        pending.append(v)
        elif not isinstance(item, (FrozenEstimator, type, types.ModuleType, types.FunctionType,
                                   types.MethodType, types.BuiltinFunctionType, types.CodeType)):
            pending.extend(gc.get_referents(item))
    for obj, name, original in reversed(changes):
        setattr(obj, name, original)


@contextmanager
def fit_context(model, runtime, threads=1):
    from cv_checkpoint import _digest, _file_hash
    _check_threaded_setters(model)
    changes, failures = [], []
    authority = None
    try:
        for item in _configuration(model):
            if not isinstance(item, (Pipeline, BaseSearchCV)):
                continue
            for name in ('memory',) if isinstance(item, Pipeline) else ('param_grid', 'param_distributions'):
                original = getattr(item, name, None)
                if original is None:
                    continue
                if name != 'memory':
                    parts = original if isinstance(original, (list, tuple)) else [original]
                    for part in parts:
                        _check_nested_search_edits(item.estimator, part)
                    if not any(isinstance(part, dict) and any(k.split('__')[-1] == 'memory' for k in part)
                               for part in parts):
                        continue
                if authority is None:
                    authority = _digest([_FORMAT, _file_hash(Path(__file__)),
                                         _file_hash(Path(checkpoint_admission.__file__)), sklearn.__version__,
                                         joblib.__version__, sys.version, runtime, threads])
                replacement = (_wrap_location(original, authority, failures, tuple(n for n, _ in _steps(item)))
                               if name == 'memory' else _wrap_grid(item.estimator, original, authority, failures))
                if replacement is not original:
                    changes.append((item, name, original))
                    setattr(item, name, replacement)
        with checkpoint_frozen.threaded_write_scope(model, failures) as fitted_inputs:
            yield fitted_inputs
    finally:
        if changes:
            _restore_public_settings(model, changes)
        active = sys.exc_info()[1]
        if failures and (active is None or isinstance(active, Exception)) and active is not failures[0]:
            raise failures[0] from active
