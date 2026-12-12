"""Structural admission before checkpoint code calls a supplied estimator or scorer."""
import copy
import copyreg
import sys
from collections import ChainMap, deque
from functools import lru_cache, partial
from inspect import getattr_static, unwrap
from itertools import chain
from pickle import Pickler
from types import (BuiltinFunctionType, FunctionType, GetSetDescriptorType, MemberDescriptorType,
                   MethodType, ModuleType)
from weakref import ReferenceType

import numpy as np
from joblib.externals.loky.backend import reduction as loky_reduction
from sklearn import get_config
from sklearn.base import BaseEstimator
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import _scorer
from sklearn.metrics._scorer import _PassthroughScorer, _Scorer
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV, RepeatedKFold,
                                     RepeatedStratifiedKFold, StratifiedKFold)
from sklearn.model_selection._split import _CVIterableWrapper
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelBinarizer, LabelEncoder
from sklearn.utils import Bunch
from sklearn.utils._available_if import _AvailableIfDescriptor
from sklearn.utils._metadata_requests import (COMPOSITE_METHODS, SIMPLE_METHODS, MetadataRequest,
                                              MethodMetadataRequest, RequestMethod)

import checkpoint_frozen


_SEARCH = (GridSearchCV, RandomizedSearchCV)
_SPLITTERS = {KFold, StratifiedKFold, RepeatedKFold, RepeatedStratifiedKFold, _CVIterableWrapper}
_SIMPLE = {type(None), bool, int, float, complex, str, bytes, range}
_WRAPPERS = (FrozenEstimator, checkpoint_frozen._CheckpointFrozen)
_PRIVATE_FIELDS = {'estimator', '_payload', '_digest', '_origin', '_nested_origins', '_for_fit',
                   '_source', '_write_scope', '_write_owner', '_members'}
_OPERATIONS = ('__init__', 'get_params', 'set_params', '__sklearn_clone__', '__getattribute__',
               '__getattr__', '__setattr__', '__reduce__', '__reduce_ex__', '__getstate__',
               '__setstate__', 'fit', '_fit', 'fit_transform', 'transform', 'score',
               'predict', 'predict_proba', 'decision_function', '__call__', '_score')


def _refuse(path, reason):
    from cv_checkpoint import CheckpointError
    raise CheckpointError(f'Frozen checkpoint policy refused {path}: {reason}. '
                          'Use an independent numeric component or ordinary cross-validation. '
                          'For a fresh adaptive search, set checkpointing=False.')


def _loaded(module, name):
    # The submitted instance already loaded its defining family. Importing all
    # sklearn families here would expand the source/runtime inventory of every run.
    package = sys.modules.get(module)
    return None if package is None else vars(package).get(name)


@lru_cache(maxsize=256)
def _layout(cls):
    # Access the actual instance storage, bypassing __getattribute__, properties,
    # get_params, custom iterators and pickle hooks on the submitted graph.
    dictionary = None
    slots = []
    for base in cls.__mro__:
        for name, descriptor in vars(base).items():
            if type(descriptor) is GetSetDescriptorType and name == '__dict__':
                dictionary = descriptor
            elif type(descriptor) is MemberDescriptorType:
                slots.append((name, descriptor))
    return dictionary, slots


def _fields(value):
    cls = type(value)
    dictionary, slots = _layout(cls)
    state = dictionary.__get__(value, cls) if dictionary is not None else {}
    if slots:
        state = dict(state)
        for name, descriptor in slots:
            try:
                state[name] = descriptor.__get__(value, cls)
            except AttributeError:
                pass
    return state


def _simple(value):
    cls = type(value)
    return cls in _SIMPLE or (
        issubclass(cls, np.generic) and cls is np.generic.dtype.__get__(value).type
        and not value.dtype.hasobject and value.dtype.metadata is None and value.dtype.fields is None)


def _children(value):
    cls = type(value)
    if _simple(value) or issubclass(cls, (type, ModuleType)):
        return ()
    if issubclass(cls, np.dtype):
        mappings = (m for m in (value.metadata, value.fields) if m is not None)
        return chain.from_iterable(chain(m.keys(), m.values()) for m in mappings)
    if cls in _WRAPPERS:
        return (_fields(value).get('estimator'),)
    if cls is slice:
        return (value.start, value.stop, value.step)
    if cls in (np.random.RandomState, np.random.Generator):
        return tuple(v for v in checkpoint_frozen.fitted_members(value, backing=True) if v is not value)
    if issubclass(cls, dict):
        return chain(dict.keys(value), dict.values(value), () if cls is dict else _fields(value).values())
    if issubclass(cls, (tuple, list, set, frozenset, deque)):
        base = next(t for t in (tuple, list, set, frozenset, deque) if issubclass(cls, t))
        return chain(base.__iter__(value), () if cls is base else _fields(value).values())
    if issubclass(cls, np.ndarray):
        raw = np.ndarray.view(value, type=np.ndarray)
        return chain(raw.flat if raw.dtype.hasobject else (), (raw.dtype,),
                     () if cls is np.ndarray else _fields(value).values())
    if issubclass(cls, np.void):
        # Object fields in a structured record are not visible to Python's GC.
        raw = np.asarray(value)
        fields = raw.dtype.names or ()
        return chain((raw[name][()] for name in fields if raw[name].dtype.hasobject), (raw.dtype,))
    if cls is FunctionType:
        cells = []
        for cell in value.__closure__ or ():
            try:
                cells.append(cell.cell_contents)
            except ValueError:
                pass
        return (value.__defaults__, value.__kwdefaults__, value.__dict__, *cells)
    if cls in (MethodType, BuiltinFunctionType):
        return (value.__self__,)
    if cls is partial:
        return (value.func, value.args, value.keywords)
    if cls is memoryview:
        return (value.obj,)
    if issubclass(cls, ReferenceType):
        return (ReferenceType.__call__(value), *_fields(value).values())
    if checkpoint_frozen._stock_type(value) == checkpoint_frozen._TREE:
        state = value.__getstate__()
        return (state['nodes'], state['values'])
    return _fields(value).values()


def _walk(roots, *, stop_at_wrapper=False, backing=False):
    seen = set()
    pending = list(roots)
    while pending:
        value = pending.pop()
        if _simple(value) or id(value) in seen:
            continue
        seen.add(id(value))
        yield value
        if not (stop_at_wrapper and issubclass(type(value), FrozenEstimator)):
            pending.extend(_children(value))
            if backing and issubclass(type(value), np.ndarray):
                pending.append(np.ndarray.base.__get__(value))


def _wrappers(roots):
    return [value for value in _walk(roots, stop_at_wrapper=True)
            if issubclass(type(value), FrozenEstimator)]


def _branches(grid, path):
    if grid is None:
        return [{}]
    parts = grid if type(grid) in (list, tuple) else [grid]
    for part in parts:
        if type(part) is not dict:
            _refuse(path, 'expected a plain parameter grid')
        for name, choices in part.items():
            if type(name) is not str or not all(name.split('__')):
                _refuse(path, 'expected a named sklearn parameter')
            if type(choices) not in (list, tuple, range) and not (
                    type(choices) is np.ndarray and choices.ndim == 1):
                _refuse(f'{path}.{name}', 'only explicit parameter choices can be checked')
    return parts


def _under(branch, name):
    prefix = name + '__'
    return {k[len(prefix):]: v for k, v in branch.items() if k.startswith(prefix)}


def _settings(branch, name, default):
    # Check both the original and replacement. A tuple of steps or a later
    # setter can leave the original live even after a same-name replacement.
    return (default, *branch.get(name, ()))


def _active(value):
    return value is not None and not (type(value) in (tuple, list, dict) and len(value) == 0)


def _transport_tables():
    # Never construct a caller's pickler to discover whether it is safe.
    # loky combines its registry with the selected pickler's table at dispatch.
    pickler = loky_reduction.get_loky_pickler()
    base = vars(pickler).get('_loky_pickler_cls')
    if loky_reduction.get_loky_pickler_name() == 'cloudpickle':
        # joblib releases use either the vendored or top-level cloudpickle.
        if not any(getattr(sys.modules.get(name), 'CloudPickler', None) is base
                   for name in ('cloudpickle', 'joblib.externals.cloudpickle')):
            _refuse('worker pickler', 'a custom pickler can see the fitted graph')
    elif base is not Pickler:
        _refuse('worker pickler', 'a custom pickler can see the fitted graph')
    table = getattr_static(pickler, 'dispatch_table', None)
    tables = [copyreg.dispatch_table, loky_reduction._dispatch_table]
    if type(table) is ChainMap:
        tables.extend(table.maps)
    elif type(table) is dict:
        tables.append(table)
    elif type(table) is not MemberDescriptorType:
        _refuse('worker pickler', 'the reducer registry cannot be checked')
    if any(type(t) is not dict for t in tables):
        _refuse('worker pickler', 'the reducer registry has custom lookup behavior')
    return tables


def _stock_operations(cls, path):
    # An exact sklearn class with a replaced fit/predict/clone still executes
    # the replacement. Read descriptors statically, including sklearn's
    # available_if wrapper, so admission never binds an application descriptor.
    for name in _OPERATIONS:
        owner = next((parent for parent in cls.__mro__ if name in vars(parent)), None)
        if owner is None or owner is object:
            continue
        descriptor = vars(owner)[name]
        if type(descriptor) is _AvailableIfDescriptor:
            functions = (descriptor.fn, descriptor.check)
        elif type(descriptor) in (classmethod, staticmethod):
            functions = (descriptor.__func__,)
        else:
            functions = (descriptor,)
        for fn in functions:
            while type(fn) is FunctionType:
                namespace = fn.__globals__
                modname = namespace.get('__name__')
                if (type(modname) is not str or modname.partition('.')[0] not in
                        ('sklearn', 'ensemble_dwd', 'dwd', 'checkpoint_frozen')
                        or modname not in sys.modules or namespace is not vars(sys.modules[modname])):
                    _refuse(path + '.' + name, 'the stock implementation has an application override')
                if '__wrapped__' not in fn.__dict__:
                    break
                fn = fn.__dict__['__wrapped__']
            if type(fn) is not FunctionType:
                _refuse(path + '.' + name, 'the stock operation uses an unqualified descriptor')


def _plain_data(value, seen, *, owners=()):
    if _simple(value):
        return True
    cls = type(value)
    if cls is slice:
        return all(type(index) in (int, type(None)) for index in (value.start, value.stop, value.step))
    if cls in (np.random.RandomState, np.random.Generator):
        return True
    if cls is type:
        return (value in owners or value in {str, int, bool, float, complex, np.ndarray}
                or issubclass(value, np.generic) and value is np.dtype(value).type)
    if cls is BuiltinFunctionType:
        if type(value.__self__) is not np.ndarray or value.__name__ != 'mean':
            return False
    elif cls not in (list, tuple, dict, set, frozenset, deque, np.ndarray, np.void, np.ma.MaskedArray) and not (
            issubclass(cls, np.dtype) or owners and cls in (FunctionType, RequestMethod)):
        return False
    if id(value) in seen:
        return True
    seen.add(id(value))
    return all(_plain_data(child, seen, owners=owners) for child in _children(value))


def _array_span(value):
    # Use ndarray's own storage even when the value is a subclass such as
    # MaskedArray. Its mask and other instance fields are visited separately.
    if issubclass(type(value), np.ndarray):
        raw = value if type(value) is np.ndarray else np.ndarray.view(value, type=np.ndarray)
        if raw.nbytes:
            return checkpoint_frozen.byte_bounds(raw)


def _score_registry(path):
    registry = _scorer._SCORERS
    if type(registry) is not dict or any(type(key) is not str for key in registry):
        _refuse(path, 'the sklearn scorer registry has custom lookup behavior')
    return registry


class _Admission:
    def __init__(self, heads, *, inspect_worker=True):
        self.column = _loaded('sklearn.compose', 'ColumnTransformer')
        self.calibration = _loaded('sklearn.calibration', 'CalibratedClassifierCV')
        self.calibrated = _loaded('sklearn.calibration', '_CalibratedClassifier')
        self.collections = {Pipeline: 'steps', FeatureUnion: 'transformer_list', self.column: 'transformers',
                            _loaded('sklearn.ensemble', 'VotingClassifier'): 'estimators'}
        self.stock = {*self.collections, *_SEARCH, self.calibration, self.calibrated,
                      _loaded('sklearn.calibration', '_SigmoidCalibration'), LabelBinarizer, LabelEncoder,
                      _loaded('sklearn.ensemble', 'BaggingClassifier'),
                      _loaded('sklearn.feature_selection', 'SelectFromModel'),
                      _loaded('sklearn.multiclass', 'OneVsRestClassifier')}
        self.protected = {}
        self.spans = []
        self.independent = []
        self.protect(heads)
        for head in heads:
            if type(head) is checkpoint_frozen._CheckpointFrozen:
                source = _fields(head).get('_source')
                if type(source) is checkpoint_frozen._SnapshotSource:
                    self.protected.update(source.objects)
                    self.spans.extend(source.spans)
        self.spans.sort()
        self.reducers = _transport_tables() if inspect_worker else ()
        self.active = set()
        self.verified = set()
        self.implementations = set()
        self.named_scores = {}

    def protect(self, roots):
        for member in _walk(roots):
            if (type(member) is tuple or issubclass(type(member), (type, np.dtype))
                    or id(member) in self.protected):
                continue
            self.protected[id(member)] = member
            span = _array_span(member)
            if span is not None:
                self.spans.append(span)
        self.spans.sort()
        for value, path in self.independent:
            if any(self.overlaps(child) for child in _walk((value,), backing=True)):
                _refuse(path, 'the numeric component shares mutable pretrained state')

    def overlaps(self, item):
        if id(item) in self.protected:
            return True
        span = _array_span(item)
        return span is not None and checkpoint_frozen.storage_overlaps([span], self.spans)

    def check_data(self, item, path, *, independent=False):
        if not _plain_data(item, set()):
            _refuse(path, 'an opaque hook or object can receive the frozen predictor')
        if independent and not _simple(item):
            self.require_independent(item, path)

    def require_independent(self, value, path):
        # A bare fitted replacement on a later setter route can introduce a
        # new protected object. Recheck these witnesses when one is found.
        self.independent.append((value, path))
        if any(self.overlaps(child) for child in _walk((value,), backing=True)):
            _refuse(path, 'the numeric component shares mutable pretrained state')

    def setting(self, owner, name, value, path):
        if name in ('_skl_callbacks', 'callbacks', '_parent_callback_ctx') and _active(value):
            _refuse(path, 'active callbacks are unsupported')
        if name == '_metadata_request':
            self.routing_request(value, path)
            return True
        if name == 'memory' and type(owner) is Pipeline:
            if value is not None and type(value) not in (str, np.str_):
                from checkpoint_pipeline_cache import _Memory
                if type(value) is not _Memory:
                    _refuse(path, 'pipeline caching requires a checked directory string')
            return True
        return False

    def scorer(self, value, path):
        if value is None:
            return
        if type(value) is str:
            names = (value,)
        elif type(value) is dict and all(type(key) is str for key in value):
            names = value.values()
        elif type(value) in (tuple, list):
            names = value
        else:
            _refuse(path, 'an unqualified scorer can receive the fitted estimator')
        # Read the very dictionary get_scorer resolves on this process, including
        # when an application has replaced the dictionary since module import.
        registry = _score_registry(path)
        for name in names:
            if type(name) is not str or type(registry.get(name)) is not _Scorer:
                _refuse(path, 'the named score does not resolve to a qualified sklearn metric')
            if name in self.named_scores:
                continue
            where = f'{path}[{name!r}]'
            # get_scorer deep-copies the entry. A registered reducer or copy
            # method can change the metric even when the registry is unchanged.
            if (_Scorer in copy._deepcopy_dispatch or _Scorer in copy.dispatch_table
                    or any(_Scorer in table for table in self.reducers)
                    or any(getattr_static(_Scorer, hook, None) is not None
                           for hook in ('__deepcopy__', '__getnewargs__', '__getnewargs_ex__'))):
                _refuse(where, 'the named score has an unqualified copy operation')
            expected = self.metric_identity(registry[name], where)
            resolved = _scorer.get_scorer(name)
            if type(resolved) is not _Scorer or self.metric_identity(resolved, where) != expected:
                _refuse(where, 'sklearn resolved a different metric when copying the named score')
            self.named_scores[name] = expected

    def metric_identity(self, value, path):
        from cv_checkpoint import _stable
        self.check_operations(_Scorer, path)
        state = _fields(value)
        required = {'_score_func', '_sign', '_response_method', '_kwargs'}
        if (not required <= state.keys() or state.keys() - required - {'_deprecation_msg'}
                or type(state.get('_deprecation_msg')) not in (str, type(None))):
            _refuse(path, 'the named score has unqualified state')
        metric = state['_score_func']
        if (type(metric) is not FunctionType or type(metric.__module__) is not str
                or not metric.__module__.startswith('sklearn.metrics.')
                or _loaded(metric.__module__, metric.__name__) is not metric):
            _refuse(path, 'the score function is not a published sklearn metric')
        definition = unwrap(metric)
        if (type(definition) is not FunctionType or definition.__globals__ is not vars(sys.modules[metric.__module__])
                or definition.__code__.co_qualname != metric.__qualname__):
            _refuse(path, 'the score function differs from its sklearn definition')
        methods = state['_response_method']
        responses = (methods,) if type(methods) is str else methods
        options = state['_kwargs']
        if (type(state['_sign']) is not int or state['_sign'] not in (-1, 1)
                or type(responses) not in (list, tuple) or not responses
                or any(type(m) is not str or m not in ('predict', 'predict_proba', 'decision_function')
                       for m in responses)
                or type(options) is not dict
                or any(type(k) is not str or type(v) not in (str, bool, int, float, type(None))
                       for k, v in options.items())):
            _refuse(path, 'the named score has unqualified responses or metric options')
        # The runtime already pins sklearn source. These values identify which
        # installed metric will actually select the inner search's winner.
        return _stable((metric.__module__, metric.__qualname__, state['_sign'], methods, options))

    def model(self, item, path, branch, *, data_role=False, captured=False):
        context = id(item), data_role, captured
        if not branch and context in self.verified:
            return
        if id(item) in self.active:
            if branch:
                _refuse(path, 'cyclic parameter overrides cannot be resolved')
            return
        self.active.add(id(item))
        try:
            self._model(item, path, branch, data_role, captured)
            if not branch:
                self.verified.add(context)
        finally:
            self.active.remove(id(item))

    def _model(self, item, path, branch, data_role, captured):
        cls = type(item)
        if item is None or cls is str:
            if branch:
                _refuse(path, 'a nested setter has an unresolved owner')
            return
        fields = _fields(item)
        for name in ('_skl_callbacks', '_parent_callback_ctx'):
            if name not in fields and cls is not checkpoint_frozen._CheckpointFrozen:
                if _active(getattr_static(cls, name, None)):
                    _refuse(path + '.' + name, 'active callbacks or custom callback descriptors are unsupported')
        if cls in _WRAPPERS:
            self.check_operations(cls, path)
            if any(cls in table for table in self.reducers):
                _refuse(path, 'a registered wrapper serialization hook has unqualified behavior')
            if cls is FrozenEstimator and fields.keys() != {'estimator'}:
                _refuse(path, 'the supplied frozen wrapper has instance-specific state')
            if cls is checkpoint_frozen._CheckpointFrozen and fields.keys() - _PRIVATE_FIELDS:
                _refuse(path, 'the checkpoint wrapper acquired an unqualified override')
            if set(branch) - {'estimator'}:
                _refuse(path, 'an unsupported setter targets the frozen wrapper')
            for index, child in enumerate(_settings(branch, 'estimator', fields['estimator'])):
                if child is None:
                    continue
                if type(child) not in _WRAPPERS and not checkpoint_frozen._supported_model(child):
                    _refuse(path + '.estimator', 'the pretrained implementation is unqualified')
                where = path + '.estimator'
                if index and type(child) not in _WRAPPERS:
                    # A naked fitted setter value is also a scientific grid
                    # choice. Its active reducers can run before it is wrapped.
                    self.protect((child,))
                    for member in _walk((child,), stop_at_wrapper=True):
                        if any(type(member) in table for table in self.reducers):
                            _refuse(where, 'a registered reducer can receive the bare pretrained choice')
                self.model(child, where, {}, captured=True)
            return
        if issubclass(cls, FrozenEstimator):
            _refuse(path, 'a frozen wrapper subclass has unqualified operations')
        if not issubclass(cls, BaseEstimator) and cls is not self.calibrated:
            _refuse(path, 'expected a declared estimator')
        stock = cls in self.stock or checkpoint_frozen._supported_model(item)
        if not stock:
            if not data_role or self.overlaps(item):
                _refuse(path, f'{cls.__qualname__} can observe a frozen predictor')
            self.custom_numeric(item, fields, path, branch)
            return
        self.check_operations(cls, path)
        # The checked wrapper captures its fitted referent with a private
        # dispatch table. An ordinary stock branch outside that envelope can
        # reach its active pickler during process transport.
        if not captured and any(cls in table for table in self.reducers) and any(
                self.overlaps(child) for child in _walk((item,))):
            _refuse(path, 'a registered serialization hook can observe the frozen predictor')
        self.fields(item, fields, path, branch)

    def check_operations(self, cls, path):
        if cls not in self.implementations:
            _stock_operations(cls, path)
            self.implementations.add(cls)

    def custom_bindings(self, item, path):
        # Only declared Python operations and inspectable data are eligible.
        # A native container can retain data even with an empty __dict__.
        owners = type(item).__mro__
        for base in owners:
            if base is object or (base.__module__.partition('.')[0] in ('sklearn', 'dwd', 'ensemble_dwd')
                                  and _loaded(base.__module__, base.__name__) is base):
                continue
            for name, member in vars(base).items():
                if type(member) in (GetSetDescriptorType, MemberDescriptorType) and member.__objclass__ is base:
                    continue  # The instance dictionary and slots are checked by _fields.
                if type(member) in (classmethod, staticmethod):
                    member = member.__func__
                elif type(member) is property:
                    member = (member.fget, member.fset, member.fdel)
                if not _simple(member):
                    where = path + '.' + name
                    if not _plain_data(member, set(), owners=owners):
                        _refuse(where, 'independence of the declared class state cannot be established')
                    self.require_independent(member, where)

    def custom_numeric(self, item, fields, path, branch):
        self.custom_bindings(item, path)
        for key in branch:
            if key.split('__', 1)[0] not in fields:
                _refuse(path + '.' + key, 'the custom setter has no verified numeric input')
        for name in fields:
            for value in _settings(branch, name, fields[name]):
                where = f'{path}.{name}'
                if self.setting(item, name, value, where):
                    continue
                if issubclass(type(value), BaseEstimator):
                    nested = _under(branch, name)
                    self.require_independent((value, nested), where)
                    self.model(value, where, nested, data_role=True)
                else:
                    self.check_data(value, where, independent=True)
        cls = type(item)
        if (getattr_static(cls, 'get_params') is not BaseEstimator.get_params
                or getattr_static(cls, '__getattribute__') is not object.__getattribute__):
            _refuse(path, 'the numeric component has an opaque parameter getter')

    def fields(self, item, fields, path, branch):
        cls = type(item)
        collection = self.collections.get(cls)
        named = set()
        for name, value in fields.items():
            where = path + '.' + name
            choices = _settings(branch, name, value)
            if collection is not None and name == collection:
                if name in branch:
                    self.collection(item, value, path, {})
                for entries in branch.get(name, (value,)):
                    named.update(self.collection(item, entries, path, branch))
                continue
            if cls in _SEARCH and name in ('param_grid', 'param_distributions'):
                continue
            if cls in _SEARCH and name == 'estimator':
                spec = 'param_grid' if cls is GridSearchCV else 'param_distributions'
                outer = _under(branch, name)
                for base in choices:
                    # The search fits a clone of this component on X and y.
                    # Its own settings and every grid override are checked.
                    self.model(base, where, outer, data_role=True)
                    for grid in _settings(branch, spec, fields[spec]):
                        for inner in _branches(grid, path + '.' + spec):
                            # Inner setters run on the outer configuration. A
                            # whole inner replacement displaces earlier edits
                            # to the same parent and its removed descendants.
                            combined = {k: v for k, v in outer.items()
                                        if not any(k == key or k.startswith(key + '__') for key in inner)}
                            combined.update(inner)
                            self.model(base, where, combined, data_role=True)
                continue
            for child in choices:
                self.field(item, name, child, where, _under(branch, name))
        for key in branch:
            first = key.split('__', 1)[0]
            if (first not in fields and first not in named
                    and getattr_static(cls, 'set_params', None) is not BaseEstimator.set_params):
                _refuse(f'{path}.{key}', 'the parameter setter has no verified owner')

    def collection(self, item, entries, path, branch):
        cls = type(item)
        if type(entries) not in (list, tuple):
            _refuse(path, 'expected a plain named estimator collection')
        names = set()
        for entry in entries:
            expected = 3 if cls is self.column else 2
            if type(entry) not in (list, tuple) or len(entry) != expected or type(entry[0]) is not str:
                _refuse(path, 'an estimator collection contains an unqualified entry')
            name, child = entry[:2]
            names.add(name)
            where = path + '.' + name
            if expected == 3:
                self.check_data(entry[2], where + '.columns')
            if name in branch:
                self.model(child, where, {}, data_role=True)
            for candidate in branch.get(name, (child,)):
                self.model(candidate, where, _under(branch, name), data_role=True)
        return names

    def field(self, owner, name, child, path, branch):
        cls = type(owner)
        if self.setting(owner, name, child, path):
            return
        if cls in _SEARCH and name == 'scoring':
            self.scorer(child, path)
            return
        if cls in _SEARCH and name == 'scorer_':
            self.fitted_scorer(child, path)
            return
        if (cls in (*_SEARCH, self.calibration) and name in ('cv', '_checked_cv_orig')
                and type(child) in _SPLITTERS):
            self.check_data(_fields(child), path)
            return
        if callable(child) and not _plain_data(child, set()):
            _refuse(path, 'a supplied hook can access the frozen predictor')
        if issubclass(type(child), BaseEstimator) or type(child) is self.calibrated:
            numeric_child = ((cls is self.column and name == 'remainder')
                             or (cls in _SEARCH and name == 'best_estimator_'))
            self.model(child, path, branch, data_role=numeric_child)
        elif child is np.ma.masked and cls in _SEARCH and name == 'cv_results_':
            return
        elif branch:
            _refuse(path, 'a nested setter has no verified estimator owner')
        elif type(child) in (list, tuple, dict, Bunch) or type(child) in (np.ndarray, np.ma.MaskedArray) and child.dtype.hasobject:
            if _plain_data(child, set()):
                return
            mapping = type(child) in (dict, Bunch)
            values = dict.items(child) if mapping else enumerate(child.flat if isinstance(child, np.ndarray) else child)
            for index, value in values:
                if mapping and not _simple(index):
                    _refuse(path, 'an opaque key has unqualified operations')
                self.field(owner, name, value, f'{path}[{index!r}]', {})
        else:
            # Fitted trees and DWD numerical state have a separate stock
            # representation checked by checkpoint_frozen._check_members.
            tag = checkpoint_frozen._stock_type(child)
            if tag == checkpoint_frozen._TREE or tag in checkpoint_frozen._KERNMD_STATE:
                return
            self.check_data(child, path)

    def routing_request(self, request, path):
        if type(request) is not MetadataRequest:
            _refuse(path, 'the supplied metadata request is unqualified')
        fields = _fields(request)
        # As in _routing_identity, inspect only stored methods. Looking up a
        # composite by attribute can create it and change the checkpoint key.
        modern = hasattr(MethodMetadataRequest, 'add_auto_request')
        root_fields = {'owner', *SIMPLE_METHODS}
        method_fields = {'_requests', 'owner', 'method'}
        policies = ('_auto_requests', '_explicit_requests') if modern else ()
        if modern:
            root_fields.add('_composite_requests')
            method_fields.update(policies)
        if (type(fields) is not dict or any(type(key) is not str for key in fields)
                or fields.keys() != root_fields):
            _refuse(path, 'the metadata request has unqualified settings')
        composite = fields.get('_composite_requests', {})
        if (type(composite) is not dict
                or any(type(key) is not str or key not in COMPOSITE_METHODS for key in composite)):
            _refuse(path, 'the composite request has unqualified settings')
        owner = fields['owner']
        if issubclass(type(owner), BaseEstimator):
            self.model(owner, path + '.owner', {}, data_role=True)
        else:
            self.check_data(owner, path + '.owner')
        for name in (*SIMPLE_METHODS, *composite):
            entry = composite[name] if name in composite else fields[name]
            if type(entry) is not MethodMetadataRequest:
                _refuse(path, 'the method request has unqualified behavior')
            state = _fields(entry)
            if (type(state) is not dict or any(type(key) is not str for key in state)
                    or state.keys() != method_fields
                    or type(state['method']) is not str or state['method'] != name
                    or type(state['_requests']) is not dict):
                _refuse(path, 'the method request has unqualified settings')
            for policy in policies:
                names = state[policy]
                if type(names) is not set or any(type(key) is not str for key in names):
                    _refuse(path, 'the method request has a custom routing policy')
            # A passthrough scorer can inherit the estimator's score request.
            if state['owner'] is not owner:
                if issubclass(type(state['owner']), BaseEstimator):
                    self.model(state['owner'], path + '.' + name + '.owner', {}, data_role=True)
                else:
                    self.check_data(state['owner'], path + '.' + name + '.owner')
            for key, value in state['_requests'].items():
                if type(key) is not str or type(value) not in (str, bool, type(None)):
                    _refuse(path, 'the method request has a custom routing value')

    def fitted_scorer(self, value, path):
        if type(value) is dict:
            for name, scorer in value.items():
                if type(name) is not str:
                    _refuse(path, 'a fitted scorer has an opaque name')
                self.fitted_scorer(scorer, path + '.' + name)
            return
        state = _fields(value)
        if (type(value) is _PassthroughScorer and '_estimator' in state
                and not state.keys() - {'_estimator', '_metadata_request'}):
            self.check_operations(type(value), path)
            if '_metadata_request' in state:
                self.routing_request(state['_metadata_request'], path)
            self.model(state['_estimator'], path + '._estimator', {}, data_role=True)
            return
        if type(value) is _Scorer:
            self.metric_identity(value, path)
            return
        _refuse(path, 'the fitted scorer has unqualified estimator access')


def check_frozen_policy(estimator, grid=None, *, scoring=None):
    """Check a template and explicit grid and return its verified named score rules."""
    heads = _wrappers((estimator, grid, scoring))
    if not heads:
        return
    return _qualified_graph(estimator, grid, heads, scoring=scoring).named_scores


def resolve_named_scores(names):
    """Identify the metric sklearn copies from this process's registry."""
    # Worker transport is checked when admitting an actual frozen graph. A
    # plain metric lookup uses Python's copy operations, including copyreg.
    admission = _Admission((), inspect_worker=False)
    admission.scorer(names, 'nested scoring')
    return admission.named_scores


def _scoring_values(value):
    """Yield literal metric specifications, including multimetric dict values."""
    if type(value) in (str, type(None)):
        yield value
    elif type(value) is np.str_:
        yield str.__str__(value)
    elif type(value) is dict:
        for item in value.values():
            yield from _scoring_values(item)
    elif type(value) in (list, tuple) or type(value) is np.ndarray and value.ndim == 1:
        for item in value:
            yield from _scoring_values(item)


def _grid_score_choices(grid, estimator):
    """Read only scoring dimensions of explicit search grids, without a product."""
    if type(grid) in (list, tuple):
        for part in grid:
            yield from _grid_score_choices(part, estimator)
    elif type(grid) is dict:
        for key, choices in grid.items():
            if type(key) is not str:
                continue
            path = key.split('__')
            field = path.pop()
            if field not in ('scoring', 'param_grid', 'param_distributions'):
                continue
            from checkpoint_pipeline_cache import _owners
            from cv_checkpoint import CheckpointError
            if field != 'scoring':
                path.append('estimator')
            try:
                parents = _owners(estimator, grid, path) if estimator is not None else (None,)
            except CheckpointError:
                # Custom parameter routes may only become known after cloning.
                # Include rules for every declared scoring consumer in that case.
                parents = (None,)
            for parent in parents:
                if field == 'scoring':
                    owner = type(parent) if parent is not None else None
                    yield from ((owner, value) for value in _scoring_values(choices))
                else:
                    yield from _grid_score_choices(choices, parent)


class ScoreSettings:
    """Accumulate declared metrics without expanding combinations of settings."""

    def __init__(self, estimator=None, grid=None):
        self.names = set()
        self.owners = set()
        self.overrides = set(_grid_score_choices(grid, estimator))
        self.grids = [] if grid is None else [grid]

    def observe(self, cls, parameters):
        if 'scoring' in parameters:
            self.owners.add(cls)
            self.names.update(_score_names(cls, _scoring_values(parameters['scoring'])))
        for spec in ('param_grid', 'param_distributions'):
            if spec in parameters:
                self.overrides.update(_grid_score_choices(parameters[spec], parameters.get('estimator')))
                self.grids.append(parameters[spec])

    def resolve(self):
        # A parent grid can introduce both a scoring owner and the setting it
        # receives. Include all applicable declared alternatives for replay.
        replacements = self.overrides and any(checkpoint_frozen.supplies_estimator(grid) for grid in self.grids)
        for owner, value in self.overrides:
            owners = self.owners if replacements or owner not in self.owners else (owner,)
            for cls in owners:
                self.names.update(_score_names(cls, (value,)))
        if not self.names:
            return {}
        # A custom estimator can use an application-specific scoring string.
        # Only registered names introduce an external sklearn dependency.
        names = sorted(self.names.intersection(_score_registry('declared scoring')))
        return resolve_named_scores(names) if names else {}


def declared_score_rules(estimator, grid=None):
    """Collect the configured scores after structural frozen admission."""
    scores = ScoreSettings(estimator, grid)
    seen = set()
    pending = [estimator, grid]
    while pending:
        item = pending.pop()
        cls = type(item)
        if id(item) in seen:
            continue
        if issubclass(cls, BaseEstimator):
            if issubclass(cls, FrozenEstimator):
                continue  # Its already fitted graph is qualified separately.
            parameters = item.get_params(deep=False)
            scores.observe(cls, parameters)
            pending.extend(parameters.values())
        elif cls is dict:
            pending.extend(item.values())
        elif cls in (tuple, list):
            pending.extend(item)
        elif cls is np.ndarray and item.dtype.hasobject:
            pending.extend(item.flat)
        else:
            continue
        seen.add(id(item))
    return scores.resolve()


def _score_names(cls, values):
    families = {base.__name__ for base in cls.__mro__ if base.__module__.startswith('sklearn.')}
    for value in values:
        if value is None or value == 'warn' and 'LogisticRegressionCV' in families:
            # RFECV selects a default according to its estimator's type. A
            # search grid can replace that estimator with a different kind.
            if 'RFECV' in families:
                yield from ('accuracy', 'r2')
            elif 'LogisticRegressionCV' in families:
                yield 'accuracy'
            elif families & {'RidgeClassifierCV', 'RidgeCV'} and get_config()['enable_metadata_routing']:
                if 'RidgeClassifierCV' in families:
                    yield 'accuracy'
                elif 'RidgeCV' in families:
                    yield 'r2'
        elif value == 'loss' and families & {'HistGradientBoostingClassifier', 'HistGradientBoostingRegressor'}:
            continue
        else:
            yield value


def _qualified_graph(estimator, grid, heads, *, scoring=None):
    admission = _Admission(heads)
    admission.scorer(scoring, 'scoring')
    for part in _branches(grid, 'grid'):
        admission.model(estimator, 'estimator', part)
    return admission


def check_fitted_frozen_policy(estimator, wrappers):
    """Check actual fitted state, including aliases to heads supplied at fit time."""
    heads = [*wrappers, *_wrappers((estimator,))]
    if heads:
        _Admission(heads).model(estimator, 'fitted estimator', {})


def check_guarded_cache_output(result, heads, step):
    """Validate the fitted return and transformed rows before storing or using them."""
    if not heads:
        return
    path = f'pipeline cache step {step!r}'
    if type(result) is not tuple or len(result) != 2:
        _refuse(path, 'the fitted cache result has an unknown layout')
    data, fitted = result
    admission = _Admission(heads)
    admission.model(fitted, path, {}, data_role=True)
    admission.check_data(data, path + '.transformed', independent=True)


def check_guarded_cache_input(transformer, heads, step):
    if heads:
        admission = _Admission(heads)
        admission.model(transformer, f'pipeline cache step {step!r}', {}, data_role=True)
        return {**admission.named_scores, **declared_score_rules(transformer)}
    return declared_score_rules(transformer)


def check_guarded_provenance(estimator, provenance, *, grid=None):
    """Check metadata observers before typed identity calls their parameter hooks."""
    seen, observers = set(), []
    pending = [('provenance', provenance)]
    while pending:
        path, value = pending.pop()
        cls = type(value)
        if _simple(value) or cls is np.ndarray or id(value) in seen:
            # Exact ndarrays are fingerprinted or rejected by dtype without
            # calling any contained object, even for a large object array.
            continue
        seen.add(id(value))
        if cls is dict:
            pending.extend((f'{path}.{name}' if type(name) is str else path, item)
                           for name, item in value.items())
        elif cls in (tuple, list):
            pending.extend((f'{path}[{index}]', item) for index, item in enumerate(value))
        else:
            observers.append((path, value))
    if not observers:
        return
    submitted_heads = _wrappers((estimator, grid))
    heads = [*submitted_heads, *_wrappers(value for _, value in observers)]
    if not heads:
        return
    # Frozen setters can receive bare fitted replacements. Resolve the
    # declared paths before checking a metadata observer's buffer aliases.
    admission = _qualified_graph(estimator, grid, heads) if submitted_heads else _Admission(heads)
    for path, observer in observers:
        if (issubclass(type(observer), BaseEstimator) and type(observer) not in admission.stock
                and not isinstance(observer, FrozenEstimator) and not checkpoint_frozen._supported_model(observer)):
            # Metadata get_params may summarize its inputs. Check the actual
            # fields and class bindings before that hook can read them.
            admission.custom_bindings(observer, path)
            for name, child in _fields(observer).items():
                admission.check_data(child, path + '.' + name, independent=True)
        elif any(admission.overlaps(member) for member in _walk((observer,), backing=True)):
            if not issubclass(type(observer), BaseEstimator):
                _refuse(path, 'a metadata object has unqualified access to pretrained state')
            admission.model(observer, path, {})
