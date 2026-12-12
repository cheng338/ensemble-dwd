"""Durable fixed-fold CV for the example workflows.

Completed folds are strict, checksummed JSON. Optional completed-pair recovery
loads only trusted local estimator pickles after identity and integrity checks.
An OS lock excludes a live coordinator. Per-fold worker locks and a generation
token prevent surviving workers from racing a replacement coordinator. A resume
refuses while an old worker is still fitting; it never terminates processes.

Runtime fingerprints describe disk artifacts and observed loaded native pools.
They require an installation that is immutable during the process lifetime;
they are not an attestation of machine code already mapped before import.
A checkpoint pins the complete worker execution runtime. The current coordinator
is pinned per session; only additional coordinator pools may differ across
sessions, with common source/library identity and worker pools unchanged.
"""
from datetime import datetime, timezone
from copy import deepcopy
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from collections import Counter, OrderedDict, UserList
from collections.abc import Mapping
from dataclasses import dataclass
import ast
import csv
import builtins
import errno
from fractions import Fraction
from functools import wraps
import gc
import hashlib
import importlib
import importlib.metadata
import inspect
from io import BytesIO
import json
import math
import os
from pathlib import Path
import pickle
import platform
import re
import stat
import sys
import threading
from time import perf_counter
from types import CodeType, FunctionType, GetSetDescriptorType, MappingProxyType, MemberDescriptorType, SimpleNamespace
import uuid
import warnings

import numpy as np
from joblib import Parallel, cpu_count, delayed, parallel_config
from joblib.externals.loky.backend.reduction import get_loky_pickler
from joblib.parallel import (BACKENDS, LokyBackend, MultiprocessingBackend, SequentialBackend,
                             ThreadingBackend, get_active_backend)
from sklearn import config_context, get_config
from sklearn.base import BaseEstimator, clone
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVC, SVC
from sklearn.utils import get_tags
from sklearn.utils._metadata_requests import COMPOSITE_METHODS, SIMPLE_METHODS, MethodMetadataRequest
from sklearn.utils.metadata_routing import MetadataRequest, UNUSED
from threadpoolctl import ThreadpoolController, threadpool_limits

import checkpoint_admission
import checkpoint_frozen
import checkpoint_pipeline_cache
from search_support import (CandidateEvaluator, FeatureMatrix, _FoldArray, array_fingerprint,
                            checkpoint_input, checkpoint_data_fingerprint as data_fingerprint,
                            eligible_accuracy, exception_details, json_safe, owned_data_array, preserve_text_sequence,
                            feature_view, report_json_dumps, report_json_loads, write_failure_json, write_json_atomic)
from search_support import check_parameter_transport as _check_parameter_transport
from search_support import (ACCURACY_AGGREGATION, accuracy_fraction, accuracy_evidence,
                            apply_accuracy_evidence, score_ranks, score_value)
from dwd.diagnostics import compact_solver_diagnostics_v1
from dwd.label_reporting import training_classes
from dwd.labels import comparison_labels, prepare_classification_target
from dwd.runtime import available_worker_cpus, named_kernel_worker_count_v1
from ensemble_dwd import EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier
from ensemble_dwd.multiclass import _stock_pool_class
from ensemble_dwd._fit_warnings import defer_fit_warning, stored_stopping_value, warn_for_outcomes
from ensemble_dwd._validation import _class_mask, _label_value
from phase_threads import _inline_kernel_dispatch
from work_reporting import summarize_records
from evaluation_reporting import (base_stationarity, candidate_stationarity, dwd_stopping_profile,
                                  ensemble_parameter_path, ensemble_sampling_seed, pipeline_terminal,
                                  plain_final_step, summarize_eligibility)
import mnist_preprocessing
from mnist_preprocessing import UnitPixelScaler
import tune_mnist
import search_support as _selection_support
from tune_mnist import fully_valid_candidate_mask, ranked_valid_indices

SCHEMA = 2
_HASHES = {}
_HASH_LOCK = threading.RLock()
_RUNTIME_FILES = None
_RUNTIME_PACKAGE_FILES = None
_RUNTIME_PACKAGES = None
_RUNTIME_MODULES = None
_RUNTIME_DIGEST = None
_RUNTIME_NATIVE = None
_RUNTIME_ACCELERATOR = None
_RUNTIME_GUARDS = set()
_RUNTIME_CONTROLLER = None
_RUNTIME_MODULE_COUNT = None
_RESOLVED_PATHS = {}
_RUNTIME_ARTIFACT_ALIASES = {}
_RUNTIME_CANONICAL_ARTIFACTS = {}
_RUNTIME_FILE_COUNT = None
_RUNTIME_COMMON_FILES = None
_RUNTIME_COMMON_DIGEST = None
_RUNTIME_COMMON_FILE_COUNT = None
_RUNTIME_ROLE_POLICY = 'execution-role-v3'
_SELECTION_STATE = None
_SELECTION_COMPILE_EVIDENCE = ()
_ACTIVE_ADAPTIVE_GLOBALS = ContextVar('checkpoint_active_adaptive_globals', default=None)
_EQUIVALENT_POLICY = 'retained-count-v2'
_SEED_AGGREGATION_POLICY = 'mean-seeds-within-fold-v1'
_REUSE_METHODS = {
    cls: {name: value for name, value in vars(cls).items() if callable(value)}
    for cls in (Pipeline, StandardScaler, UnitPixelScaler, OvOClassifier, EnsembleKernelDWD, EnsembleKernelSVM)
}


class CheckpointError(RuntimeError):
    """A saved identity or receipt cannot safely be reused."""


class CheckpointBusyError(CheckpointError):
    """Another coordinator or surviving fold worker still owns this run."""


def require_checkpoint_numpy():
    """Older NumPy can replace array formatting without exposing the active hook."""
    # NumpyVersion treats local build labels and post-releases as prereleases.
    release = np.__version__.partition('+')[0].partition('.post')[0]
    if np.lib.NumpyVersion(release) < '2.1.0':
        raise CheckpointError(
            f'Saved-fold checkpointing requires NumPy 2.1 or later (found {np.__version__}). '
            'For a fresh search, use run_adaptive_search(..., checkpointing=False) in a new directory.')


class _MissingEquivalentSource(CheckpointError):
    """A validated alias names an absent source; only its coordinator may recover it."""

    def __init__(self, task):
        super().__init__('Equivalent-fold source receipt is missing: ' + task)
        self.task = task


def validate_seed(value, *, name='seed'):
    """Return a Python integer accepted by the examples' random-state policy."""
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not 0 <= value < 2 ** 32):
        raise ValueError(f'{name} must be an integer between 0 and 2**32 - 1')
    return int(value)


def validate_cv_seeds(value):
    """Normalize an explicit, ordered, nonempty list of unique sampling seeds."""
    if value is None:
        return None
    if type(value) is np.ndarray:
        if value.ndim != 1 or value.dtype.kind not in 'iu':
            raise ValueError('cv_seeds must be a one-dimensional integer array')
    elif type(value) not in (list, tuple):
        raise ValueError('cv_seeds must be an ordered list, tuple or integer array')
    seeds = tuple(validate_seed(seed, name='cv_seeds entry') for seed in value)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('cv_seeds must be nonempty and contain no duplicate seeds')
    return seeds


def _seed_ancestors(seed_parameter):
    if (type(seed_parameter) is not str or not seed_parameter
            or any(not part for part in seed_parameter.split('__'))
            or seed_parameter.split('__')[-1] != 'random_state'):
        raise ValueError('seed_parameter must name an existing random_state parameter')
    parts = seed_parameter.split('__')
    return ['__'.join(parts[:length]) for length in range(1, len(parts))]


def validate_seed_parameters(parameters, seed_parameter):
    """Reject tuning the sampling seed or replacing its containing estimator.

    This accepts a candidate or a grid dictionary; only its parameter names
    are inspected. CheckpointedCV also checks the actual estimator path after
    setting each candidate, before any fold is dispatched.
    """
    ancestors = _seed_ancestors(seed_parameter)
    replaced_steps = {'__'.join(path + ['steps']) for path in
                      [seed_parameter.split('__')[:length] for length in range(len(ancestors))]}
    conflicts = {seed_parameter, *ancestors, *replaced_steps}.intersection(parameters)
    if conflicts:
        raise ValueError('Multi-seed CV cannot tune or replace the sampling-seed path: '
                         + ', '.join(sorted(conflicts)))


def _now():
    return datetime.now(timezone.utc).isoformat()


def _io_path(path):
    """Use extended Windows paths for all internal receipt and lock I/O."""
    absolute = os.path.abspath(os.fspath(path))
    if os.name == 'nt' and not absolute.startswith('\\\\?\\'):
        absolute = ('\\\\?\\UNC\\' + absolute[2:] if absolute.startswith('\\\\')
                    else '\\\\?\\' + absolute)
    return Path(absolute)


def _canonical(value):
    return report_json_dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError('Duplicate JSON key in checkpoint')
        result[key] = value
    return result


def _read_json(path):
    try:
        return report_json_loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=_unique_object,
                          parse_constant=lambda value: (_ for _ in ()).throw(CheckpointError('Nonfinite JSON token')))
    except (ValueError, OSError) as error:
        raise CheckpointError('Unreadable checkpoint: ' + str(path)) from error


def _write_receipt(path, payload):
    write_json_atomic(path, {'payload': payload, 'sha256': _digest(payload)}, replace=True)


_IDENTITY_DIAGNOSTIC_UNSET = object()


def _identity_mismatch_details(saved, expected):
    """Bounded top-level names only; never normalize or decide acceptance."""
    if type(saved) is not dict or type(expected) is not dict:
        return ' (identity value or structure differs)'
    shown, seen = [], set()
    omitted = False
    try:
        for value in (saved, expected):
            for key in value:
                if type(key) is not str:
                    return ' (identity structure or representation differs)'
                if key in seen:
                    continue
                if len(seen) == 64:
                    omitted = True
                    break
                seen.add(key)
                different = key not in saved or key not in expected
                if not different:
                    # Retain canonical distinctions, including 1/1.0 and -0.0.
                    different = json.dumps(saved[key], sort_keys=True, separators=(',', ':'),
                                           allow_nan=False) != json.dumps(
                        expected[key], sort_keys=True, separators=(',', ':'), allow_nan=False)
                if different:
                    if len(shown) == 5:
                        omitted = True
                        break
                    name = json.dumps(key[:32], ensure_ascii=True)
                    shown.append(name + ('...' if len(key) > 32 else ''))
            if omitted:
                break
        detail = ('differing identity fields: ' + ', '.join(shown) if shown
                  else 'identity structure or representation differs')
        if omitted:
            detail += '; additional identity detail omitted'
        if len(detail) > 506:
            detail = detail[:472] + '; additional details truncated'
        return ' (' + detail + ')'
    except Exception:
        # Formatting is supplementary and must not mask the refusal.
        return ' (identity details unavailable)'


def _run_identity_mismatch_message(path, payload, expected_identity):
    """Explain only a freshly checksummed run manifest, never a generic receipt."""
    try:
        valid = (set(payload) == {'identity_sha256', 'identity'}
                 and type(payload['identity']) is dict
                 and payload['identity'].get('schema') == SCHEMA)
        valid = valid and payload['identity_sha256'] == _digest(payload['identity'])
    except Exception:
        valid = False
    if not valid:
        return 'Checkpoint identity metadata inconsistent: ' + str(path)
    return ('Run identity changed; use a new run directory'
            + _identity_mismatch_details(payload['identity'], expected_identity)
            + ': ' + str(path))


def _read_receipt(path, identity_sha256, *, expected_identity=_IDENTITY_DIAGNOSTIC_UNSET):
    record = _read_json(path)
    if not isinstance(record, dict) or set(record) != {'payload', 'sha256'}:
        raise CheckpointError('Malformed checkpoint envelope: ' + str(path))
    payload = record['payload']
    if not isinstance(payload, dict):
        raise CheckpointError('Malformed checkpoint payload: ' + str(path))
    if record['sha256'] != _digest(payload):
        raise CheckpointError('Checkpoint checksum mismatch: ' + str(path))
    if payload.get('identity_sha256') != identity_sha256:
        if expected_identity is not _IDENTITY_DIAGNOSTIC_UNSET:
            raise CheckpointError(_run_identity_mismatch_message(path, payload, expected_identity))
        raise CheckpointError('Checkpoint identity mismatch: ' + str(path))
    return payload


class _Lease:
    """Non-inherited advisory lock; lockfiles remain as harmless stable names."""
    def __init__(self, path):
        self.path, self.stream = Path(path), None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = None
        try:
            descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            os.set_inheritable(descriptor, False)
            self.stream = os.fdopen(descriptor, 'r+b', buffering=0)
            descriptor = None  # The stream owns the descriptor from here.
            if os.fstat(self.stream.fileno()).st_size == 0:
                self.stream.write(b'\0')
            self.stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException as error:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            elif descriptor is not None:
                os.close(descriptor)
            if isinstance(error, OSError):
                raise CheckpointBusyError('Live or inaccessible checkpoint owner: ' + str(self.path)) from error
            raise
        return self

    def __exit__(self, *args):
        if self.stream is not None:
            try:
                self.stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            finally:
                self.stream.close()
                self.stream = None


def _file_hash(path):
    # Keep the lexical path: its live stat must detect alias retargeting.
    raw = os.fspath(path)
    if raw not in _RESOLVED_PATHS:
        _RESOLVED_PATHS[raw] = Path(path).absolute()
    path = _RESOLVED_PATHS[raw]
    info = path.stat()
    return _file_hash_observed(path, info)


def _inventory_regular_stat(path):
    """Fresh lexical classification with Path.is_file's primary-target errors.

    This is not DirEntry's cached metadata. Keep the observation before suffix
    filtering, including error propagation for files outside the inventory.
    """
    try:
        info = path.stat()
    except OSError as error:
        if (error.errno in (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)
                or getattr(error, 'winerror', None) in (21, 123, 1921)):
            return None
        raise
    except ValueError:
        return None
    return info if stat.S_ISREG(info.st_mode) else None


def _file_hash_observed(path, info):
    """Reuse this inventory visit's live stat; later observations stay fresh.

    An installation must remain immutable. Removing the adjacent second stat
    does not preserve every possible concurrent-mutation detection cutpoint.
    """
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    with _HASH_LOCK:
        if path in _HASHES:
            previous, digest = _HASHES[path]
            if previous != stamp:
                raise CheckpointError('Runtime artifact changed in this process: ' + str(path))
            return digest
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        after = path.stat()
        if stamp != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise CheckpointError('Runtime artifact changed while fingerprinting: ' + str(path))
        result = digest.hexdigest()
        _HASHES[path] = (stamp, result)
        return result


def _runtime_artifact_identity(path):
    """Emit a verified physical spelling while retaining the live lexical guard.

    Only first registration resolves the path. Every use still hashes/checks the
    original lexical name, so a cached resolved target cannot hide retargeting.
    The identity is for an immutable installation, not mapped-code attestation.
    """
    raw = Path(path).absolute()
    with _HASH_LOCK:
        digest = _file_hash(raw)
        stamp = _HASHES[raw][0]
        previous = _RUNTIME_ARTIFACT_ALIASES.get(str(raw))
        if previous is not None:
            if previous[1:] != (stamp, digest):
                raise CheckpointError('Runtime artifact alias changed: ' + str(raw))
            return previous
        # Windows public and extended spellings share one extended I/O form.
        # resolve(strict=True) supplies the physical spelling; no case folding
        # or unverified prefix/suffix matching establishes an alias.
        resolved = _io_path(raw.resolve(strict=True))
        physical = resolved.stat()
        physical_stamp = (physical.st_dev, physical.st_ino, physical.st_size,
                          physical.st_mtime_ns, physical.st_ctime_ns)
        if stamp[1] == 0 or physical_stamp != stamp:
            raise CheckpointError('Runtime artifact physical identity is unavailable: ' + str(raw))
        # Recheck both names around the existing hash guard before caching.
        verified_digest = _file_hash(raw)
        after_raw, after_resolved = raw.stat(), resolved.stat()
        stamps = [(item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns,
                   item.st_ctime_ns) for item in (after_raw, after_resolved)]
        if verified_digest != digest or any(item != stamp for item in stamps):
            raise CheckpointError('Runtime artifact alias changed while identifying: ' + str(raw))
        canonical = str(resolved)
        known = _RUNTIME_CANONICAL_ARTIFACTS.get(canonical)
        if known is not None and known != (stamp, digest):
            raise CheckpointError('Conflicting physical runtime artifact: ' + canonical)
        result = (canonical, stamp, digest)
        _RUNTIME_CANONICAL_ARTIFACTS[canonical] = (stamp, digest)
        _RUNTIME_ARTIFACT_ALIASES[str(raw)] = result
        return result


def _runtime_mismatch_details(expected, observed):
    """Bounded field names only; this never normalizes the equality predicate."""
    def fields(value):
        if (type(value) is not list or len(value) != 2 or value[0] != 'dict'
                or type(value[1]) is not list or len(value[1]) > 16):
            return None
        result = {}
        for pair in value[1]:
            if (type(pair) is not list or len(pair) != 2
                    or type(pair[0]) is not str or pair[0] in result):
                return None
            result[pair[0]] = pair[1]
        return result
    left, right = fields(expected), fields(observed)
    if left is None or right is None:
        return ' (runtime record structure differs)'
    names = ('python', 'implementation', 'machine', 'packages', 'package_native', 'sklearn_config',
             'numpy_error_modes', 'numpy_print_options', 'warning_error_policy', 'files_sha256', 'file_count', 'native_pools')
    changed = [name for name in names
               if (name in left) != (name in right) or left.get(name) != right.get(name)]
    if not changed:
        return ' (runtime field order or structure differs)'
    shown = changed[:4]
    return ' (differing fields: ' + ', '.join(shown) + ('; more' if len(changed) > 4 else '') + ')'


def _class_identity(value):
    cls = type(value)
    source = inspect.getsourcefile(cls)
    if not source:
        raise CheckpointError('Estimator class source is unavailable: ' + cls.__qualname__)
    return {'class': _text_identity(cls.__module__ + '.' + cls.__qualname__), 'source_sha256': _file_hash(source)}


_SURROGATE = re.compile(r'[\ud800-\udfff]')
_LOCAL_CONFIG_UNSET = object()


def _text_identity(value):
    # JSON readers join a literal pair of surrogate code points into one
    # supplementary character. Keep these inputs distinct on disk as well.
    if value.isascii() or _SURROGATE.search(value) is None:
        return value
    return ['utf8_surrogatepass', value.encode('utf-8', 'surrogatepass').hex()]


def check_parameter_transport(value):
    _check_parameter_transport(value, error_type=CheckpointError)
    # sklearn deep-copies ordinary RNG parameters, including those nested in
    # estimators supplied by a grid. Check the input before the first clone
    # can erase its spawning seed. Frozen wrappers have their own transport.
    pending, seen = [value], set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if type(item) in (np.random.Generator, np.random.RandomState):
            # scipy.integrate.qmc_quad can spawn from a bit-generator-seeded
            # RandomState. Compare the supplied seed before NumPy 1.26's clone
            # replaces it. Integer-seeded legacy RandomState has no such seed.
            supplied_seed = (type(item) is np.random.RandomState
                             and checkpoint_frozen._seed_sequence(item._bit_generator) is not None)
            expected = _rng_identity(item, supplied_seed=supplied_seed)
            copied = deepcopy(item)
            if (copied is item or type(copied) is not type(item)
                    or _rng_identity(copied, supplied_seed=supplied_seed) != expected):
                raise CheckpointError('Cloning changes the state of this NumPy RNG, including its '
                                      'spawning seed. Supply a reproducibly cloned parameter.')
        elif isinstance(item, BaseEstimator) and not isinstance(item, FrozenEstimator):
            pending.extend(item.get_params(deep=False).values())
        elif type(item) is dict:
            pending.extend(item.values())
        elif type(item) in (list, tuple):
            pending.extend(item)


# NumPy 1.26 gives even an integer-seeded legacy RandomState an unrelated
# private SeedSequence when sklearn clones it. Its complete public draw state
# (including the cached Gaussian) remains available through get_state.
_RANDOM_STATE_CLONES_KEEP_SEED = checkpoint_frozen._seed_sequence(
    deepcopy(np.random.RandomState(0))._bit_generator) is None


def _rng_identity(rng, *, supplied_seed=False):
    legacy = type(rng) is np.random.RandomState
    bit = rng._bit_generator if legacy else rng.bit_generator
    if type(bit) not in checkpoint_frozen._BIT_GENERATORS:
        raise CheckpointError('Unsupported random bit-generator identity')
    state = rng.get_state(legacy=False) if legacy else bit.state
    identity = [type(rng).__name__, type(bit).__name__, _stable(state)]
    if not legacy or supplied_seed or _RANDOM_STATE_CLONES_KEEP_SEED:
        seed = checkpoint_frozen._seed_sequence(bit)
        try:
            identity.append(None if seed is None else checkpoint_frozen.seed_identity(seed))
        except checkpoint_frozen.FrozenCheckpointError as exc:
            raise CheckpointError(str(exc)) from exc
    return identity


# These stock fits use ordinary RandomState draws. The DWD solvers initialize
# from normal(), the ensembles copy get_state() before permutation, and the
# sklearn fits use check_random_state for their solver or tree seeds.
_LEGACY_RNG_CONSUMERS = {
    'GenDWD': 'dwd.gen_dwd', 'GenDWDCV': 'dwd.gen_dwd',
    'KernGDWD': 'dwd.gen_kern_dwd', 'KernGDWDCV': 'dwd.gen_kern_dwd',
    'EnsembleKernelDWD': 'ensemble_dwd', 'EnsembleKernelSVM': 'ensemble_dwd',
    'LogisticRegression': 'sklearn.linear_model', 'DecisionTreeClassifier': 'sklearn.tree',
    'SVC': 'sklearn.svm', 'LinearSVC': 'sklearn.svm',
}


def _stock_legacy_rng_consumer(cls):
    module = sys.modules.get(_LEGACY_RNG_CONSUMERS.get(cls.__name__))
    return module is not None and vars(module).get(cls.__name__) is cls


def _restore_seedless_inputs(source, owned):
    """Keep native draw state and absent seeds in clones used as another search's input."""
    cls = type(source)
    if source is owned or type(owned) is not cls or isinstance(source, FrozenEstimator):
        return owned
    if cls is np.random.RandomState:
        if (checkpoint_frozen._seed_sequence(source._bit_generator) is None
                and checkpoint_frozen._seed_sequence(owned._bit_generator) is not None
                and _rng_identity(source) == _rng_identity(owned)):
            return checkpoint_frozen.owned_candidate_parameters(source)
        return owned
    estimator = isinstance(source, BaseEstimator)
    if estimator:
        before, after = source.get_params(deep=False), owned.get_params(deep=False)
    elif cls is dict:
        before, after = source, owned
    elif cls in (list, tuple):
        before, after = dict(enumerate(source)), dict(enumerate(owned))
    else:
        return owned

    changes = {}
    for name, value in after.items():
        if name in before:
            fixed = _restore_seedless_inputs(before[name], value)
            if fixed is not value:
                changes[name] = fixed
    if not changes:
        return owned
    if estimator:
        # Rebuild only the affected constructor paths, keeping the actual
        # sklearn clone's other state and never running a custom setter.
        state = object.__getstate__(owned)
        if type(state) is not dict or any(name not in state or state[name] is not after[name] for name in changes):
            raise CheckpointError('Unsupported estimator layout around a seedless RandomState')
        restored = object.__new__(cls)
        vars(restored).update(state, **changes)
        return restored
    if cls is dict:
        return owned | changes
    return cls(changes.get(i, value) for i, value in enumerate(owned))


def _clone_checkpoint_template(template):
    model = clone(template)
    return model if _RANDOM_STATE_CLONES_KEEP_SEED else _restore_seedless_inputs(template, model)


def _check_legacy_rng_fit(model):
    """Admit legacy draws only along verified fit paths on lossy NumPy builds."""
    if _RANDOM_STATE_CLONES_KEEP_SEED:
        return
    pending, seen = [(model, True)], set()
    while pending:
        item, delegated = pending.pop()
        if (id(item), delegated) in seen:
            continue
        seen.add((id(item), delegated))
        cls = type(item)
        if cls is np.random.RandomState:
            raise CheckpointError('This NumPy build gives a cloned legacy RandomState an unrelated spawning '
                                  'seed. Checkpointed fits require a verified RandomState consumer on this '
                                  'build. Pass an integer seed when the estimator supports it.')
        if isinstance(item, FrozenEstimator):
            continue  # Its fitted snapshot already preserves its actual RNG.
        if isinstance(item, BaseEstimator):
            stock = delegated and _stock_legacy_rng_consumer(cls)
            for name, child in item.get_params(deep=False).items():
                if stock and name == 'random_state' and type(child) is np.random.RandomState:
                    continue
                forwards = (cls is Pipeline and name == 'steps' or cls is OvOClassifier and name == 'estimator')
                pending.append((child, delegated and forwards))
        elif cls in (list, tuple, dict):
            children = item.values() if cls is dict else item
            pending.extend((child, delegated) for child in children)


def _snapshot_inputs(value):
    try:
        return checkpoint_frozen.snapshot_inputs(value)
    except checkpoint_frozen.FrozenCheckpointError as exc:
        raise CheckpointError(str(exc)) from exc


def _frozen_alias_identity(value):
    return sorted(sorted(_digest(_stable(path)) for path in group)
                  for group in checkpoint_frozen.frozen_alias_paths(value))


_check_pipeline_cache = checkpoint_pipeline_cache.check


@dataclass
class _FrozenFold:
    # Fold fitting must see the same configured candidate the coordinator keyed.
    model: BaseEstimator
    parameters: dict
    binds_frozen_parameters: bool = True

    def frozen_parameter_identity(self):
        return _stable(self.parameters) if self.binds_frozen_parameters else None

    def checked_parameters(self, identity, task, fold):
        observed = _fold_task(identity, _stable(self.model), fold, self.frozen_parameter_identity())
        if observed != task:
            raise CheckpointError('The configured frozen candidate changed before fold execution. '
                                  'Use jobs=1 if a process reducer changes the model.')
        return self.parameters


class _WorkerParameters:
    """Send plain constructor arrays through loky without changing their storage or dtype."""

    def __init__(self, source, leaves):
        self.source = source
        self.leaves = leaves

    def __reduce__(self):
        # Keep the active loky pickler for the actual estimator and its
        # reducers. Persistent IDs preserve references to the same leaf.
        stream = BytesIO()
        pickler = get_loky_pickler()(stream, protocol=5)
        indices = {id(item): i for i, item in enumerate(self.leaves)}
        pickler.persistent_id = lambda item: indices.get(id(item))
        pickler.dump(self.source)
        owners, arrays = {}, []
        for item in self.leaves:
            array = np.asarray(item)
            owner = array if array.base is None else array.base
            if id(owner) not in owners:
                owners[id(owner)] = len(owners), _FoldArray(owner), owner.flags.writeable
            index = owners[id(owner)][0]
            view = None
            if array is not owner:
                offset = array.ctypes.data - owner.ctypes.data
                dtype = array.dtype
                # Flexible width and temporal units live in dtype.str. Numeric
                # aliases sharing that string still have distinct type chars.
                code = dtype.str if dtype.kind in 'SUmM' else dtype.char
                view = ((code, dtype.byteorder, dtype.isbuiltin), array.shape, array.strides, offset,
                        array.flags.writeable)
            arrays.append((index, view, type(item) is not np.ndarray))
        return _restore_worker_parameters, (stream.getvalue(), list(owners.values()), arrays)


def _restore_worker_parameters(payload, owners, arrays):
    # Joblib can memmap the wire bytes. An originally owning array must
    # still own its storage, and overlapping views must share that owner.
    buffers = []
    for _, wire, _ in owners:
        source = wire.as_input()
        buffer = np.ndarray(source.shape, dtype=source.dtype, strides=source.strides)
        buffer.ravel(order='K').view(np.uint8)[:] = wire.storage
        buffers.append(buffer)
    leaves = []
    for index, view, scalar in arrays:
        array = buffers[index]
        if view is not None:
            (code, order, builtin), shape, strides, offset, writable = view
            dtype = np.dtype(code)
            if dtype.byteorder != order or dtype.isbuiltin != builtin:
                dtype = dtype.newbyteorder(order)
            array = np.ndarray(shape, dtype=dtype, buffer=array, offset=offset, strides=strides)
            array.setflags(write=writable)
        leaves.append(array[()] if scalar else array)
    # NumPy permits a pre-existing writable view of a subsequently locked owner.
    for index, _, writable in owners:
        buffers[index].setflags(write=writable)
    reader = pickle.Unpickler(BytesIO(payload))
    reader.persistent_load = leaves.__getitem__
    return reader.load()


def _worker_parameters(source):
    pending, seen, leaves = [source], set(), []
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        cls = type(item)
        if cls is _FrozenFold:
            pending.extend((item.model, item.parameters))
        elif isinstance(item, BaseEstimator) and not isinstance(item, FrozenEstimator):
            pending.extend(item.get_params(deep=False).values())
        elif cls in (np.random.Generator, np.random.RandomState):
            # NumPy's native reducer includes the actual SeedSequence pool and
            # mutable entropy. Let loky preserve their owning storage and aliases.
            pending.extend(member for member in checkpoint_frozen.fitted_members(item)
                           if type(member) is np.ndarray)
        elif cls is dict:
            pending.extend(item.values())
        elif cls in (list, tuple):
            pending.extend(item)
        elif cls is np.ndarray or (isinstance(item, np.generic) and cls is item.dtype.type):
            array = np.asarray(item)
            owner = array if array.base is None else array.base
            kinds = 'biufcSUmM' if cls is np.ndarray else 'biufc'
            if (type(owner) is np.ndarray and owner.flags.owndata and owner.dtype.kind in 'biufcSUmM'
                    and owner.dtype.metadata is None and (owner.flags.c_contiguous or owner.flags.f_contiguous)
                    and array.dtype.kind in kinds and array.dtype.metadata is None and array.flags.aligned):
                leaves.append(item)
    return _WorkerParameters(source, leaves) if leaves else source


def _received_parameters(value):
    # A joblib fallback can run a task in the caller without serialization.
    return value.source if isinstance(value, _WorkerParameters) else value


def _frozen_receipt_parameters(model, parameters):
    """Record the fitted value when a parameter replaces a frozen model's child."""
    child_keys = [key for key, value in parameters.items()
                  if key.rsplit('__', 1)[-1] == 'estimator' and isinstance(value, BaseEstimator)]
    if not child_keys:
        return parameters
    tree = model.get_params(deep=True)
    result = parameters.copy()
    for key in child_keys:
        prefix, separator, _ = key.rpartition('__')
        owner = tree.get(prefix) if separator else model
        if isinstance(owner, FrozenEstimator):
            result[key] = owner
    return result


def _frozen_submission(candidate, owned):
    # Nested setters can change supplied estimators. Keep a separate receipt
    # for the inputs selected by this candidate, including bare fitted children.
    try:
        checkpoint_frozen.check_fitted_aliases([candidate])
        receipt = _frozen_receipt_parameters(candidate, owned)
        receipt = checkpoint_frozen.owned_candidate_parameters(receipt)
    except checkpoint_frozen.FrozenCheckpointError as exc:
        raise CheckpointError(str(exc)) from exc
    return _FrozenFold(candidate, receipt)


def _frozen_candidate_sha256(configured, submitted, *, identities=None):
    """Identify a configured frozen predictor and the submitted settings bound to it."""
    if not isinstance(submitted, _FrozenFold) or not submitted.binds_frozen_parameters:
        return None
    if identities is None:
        identities = [_stable(configured), submitted.frozen_parameter_identity()]
    return _digest(identities)


@contextmanager
def _setter_parameters(parameters, owned, frozen_template, isolate_search):
    ordinary = owned is parameters and not frozen_template
    if ordinary and not isolate_search and not checkpoint_frozen.supplies_estimator(parameters):
        yield parameters
        return
    try:
        with checkpoint_frozen.owned_candidate_setters(owned, originals=parameters, ordinary=ordinary) as setters:
            yield setters
    except checkpoint_frozen.FrozenCheckpointError as exc:
        raise CheckpointError(str(exc)) from exc


def _apply_candidate_parameters(candidate, parameters, *, frozen):
    try:
        if frozen:
            checkpoint_frozen.check_setter_routes(candidate, {k: [v] for k, v in parameters.items()})
        configured = candidate.set_params(**parameters)
        checkpoint_frozen.check_bound_wrappers(configured)
        if frozen:
            checkpoint_frozen.qualify_frozen_clones(configured)
    except checkpoint_frozen.FrozenCheckpointError as exc:
        raise CheckpointError(str(exc)) from exc
    return configured


def _configured_candidate(estimator, parameters, frozen_template, *, owned=None, isolate_search=False):
    if owned is None:
        owned = _snapshot_inputs(parameters)
    with checkpoint_frozen.candidate_clones():
        candidate = clone(estimator)
        with _setter_parameters(parameters, owned, frozen_template, isolate_search) as setters:
            configured = _apply_candidate_parameters(candidate, setters, frozen=frozen_template or owned is not parameters)
            if setters is parameters:
                return configured, parameters
    if owned is parameters and not frozen_template:
        # The grid supplied trainable objects. They must remain private even in
        # an earlier, ordinary-only stage. Keep the ordinary task key and the
        # submitted settings as observed after sklearn applied its nested setters.
        return configured, _FrozenFold(configured, setters, binds_frozen_parameters=False)
    return configured, _frozen_submission(configured, owned)


def _checkpoint_candidates(candidate_grid):
    candidates = list(ParameterGrid(candidate_grid))
    if not candidates:
        raise ValueError('At least one candidate is required')
    check_parameter_transport(candidates)
    return candidates


class _FrozenReferences(dict):
    has_nested_search = False
    score_settings = None
    histogram_classes = ()

    def __init__(self, root):
        super().__init__()
        self.root = root
        self.routing_owners = {}
        self.routing_container_views = set()
        self.routing_print_options = None
        self.retained_instance_dicts = {}
        self.routing_declarations = {}


def _stable(value):
    """Encode scientific values and the sharing a clone can preserve in this graph."""
    wrappers = _FrozenReferences(value)
    retained = {}
    encoded = _stable_value(value, wrappers, retained)
    if wrappers.histogram_classes:
        _check_histogram_access(value, wrappers.histogram_classes)
    # A retained estimator can update a parameter or diagnostic owner through
    # its instance dictionary. Both traversals must finish before binding
    # those aliases: observing a dictionary here must never skip its contents.
    for key, (_, _, descriptor) in wrappers.retained_instance_dicts.items():
        if key in retained:
            descriptor['instance_dict_parameter'] = retained[key][1]
        if key in wrappers.routing_owners:
            descriptor['instance_dict_owner'] = wrappers.routing_owners[key][1]
    # Class-level routing declarations stay live across sklearn clones. A
    # retained parameter, estimator namespace or diagnostic owner can refer
    # to that same dictionary and update it while a fold is running.
    for key, (_, _, entry) in wrappers.routing_declarations.items():
        for role, objects in (('parameter', retained), ('namespace', wrappers.retained_instance_dicts),
                              ('owner', wrappers.routing_owners)):
            if key in objects:
                entry.append([role, objects[key][1]])
    # sklearn can preserve a diagnostic owner's constructor data at the same
    # time as an application clone preserves that object as a fit parameter.
    links = [[index, retained[key][1]] for key, (_, index, _) in wrappers.routing_owners.items() if key in retained]
    if links or wrappers.routing_print_options is not None:
        settings = [links, wrappers.routing_print_options]
        if isinstance(value, BaseEstimator):
            encoded[1]['routing_owner_settings'] = settings
        else:
            encoded = ['routing_owner_settings', encoded, settings]
    if (isinstance(value, BaseEstimator)
            and (wrappers.score_settings is not None or wrappers and wrappers.has_nested_search)):
        # Admission resolves nested grid overrides as well as template settings.
        # Record their live selection rules at the coordinator, worker and final
        # model boundaries, wherever the configured estimator is identified.
        scores = wrappers.score_settings.resolve() if wrappers.score_settings is not None else {}
        if wrappers and wrappers.has_nested_search:
            scores.update(checkpoint_admission.check_frozen_policy(value) or {})
        if scores:
            encoded[1]['named_scores'] = scores
    return encoded


def _retained_reference(value, members, *, array_parameter=False):
    """Number live mutable objects by first visit in this ordered parameter traversal."""
    key = id(value)
    if key in members:
        _, index, was_array_parameter = members[key]
        if array_parameter or was_array_parameter:
            raise CheckpointError('Custom estimator clones require independently owned array parameters. '
                                  'A retained view or shared array can change the fitted result.')
        return index
    # Keep a strong reference during traversal. Only the local ordinal can
    # enter the descriptor, including for children of two different RNGs.
    members[key] = value, len(members), array_parameter
    return None


def _retained_field_layout(estimator, parameters, instance_dict):
    """Bind every retained instance field to a declared parameter or sklearn setting."""
    fields = [(None, name, value) for name, value in instance_dict.items()]
    for position, cls in enumerate(type(estimator).__mro__):
        if '__slots__' in vars(cls):
            for name, descriptor in vars(cls).items():
                if type(descriptor) is MemberDescriptorType:
                    try:
                        fields.append((position, name, descriptor.__get__(estimator, cls)))
                    except AttributeError:
                        pass  # An unassigned slot holds no fitted state.
    for _, name, field in fields:
        if (name in ('_sklearn_output_config', '_metadata_request', '_skl_callbacks')
                and field is getattr(estimator, name, _LOCAL_CONFIG_UNSET)):
            continue  # Their public sklearn semantics are checked separately.
        parameter_name = name if name in parameters else name.removeprefix('_')
        if parameter_name not in parameters or field is not parameters[parameter_name]:
            raise CheckpointError(
                'A custom clone retains estimator state outside its declared parameters. '
                'Expose trainable state as a constructor parameter. Use ordinary '
                'cross-validation when custom code must retain a pretrained predictor.')
    # An optional private field can select a calibration even when its value
    # equals a declared parameter. Slots and dictionary entries are distinct.
    return [[position, _text_identity(name)] for position, name, _ in fields]


def _routing_owner(owner, wrappers, retained_members):
    # sklearn keeps the original owner even when cloning an ordinary estimator.
    # A public request setter can make it appear in a diagnostic later in fit.
    error = ('Checkpointed metadata routing requires an identifiable diagnostic message and owner state. '
             'Use ordinary CV for a custom owner representation or unsupported retained data.')

    def encode(value, *, request_state=False):
        cls = type(value)
        if (cls is np.ndarray or isinstance(value, np.generic)) and wrappers.routing_print_options is None:
            wrappers.routing_print_options = _stable_mapping(_checkpoint_print_options(), wrappers, retained_members, False)
        if cls in (str, bool, int, float, type(None)) or isinstance(value, np.generic):
            return _stable_value(value, wrappers, retained_members)
        prior = _retained_reference(value, wrappers.routing_owners)
        if cls in (dict, set):
            # The same method dictionary or set can also be a displayed
            # constructor parameter. Visit both roles under one object ordinal.
            view = (id(value), request_state)
            if view in wrappers.routing_container_views:
                return ['owner_reference', prior]
            wrappers.routing_container_views.add(view)
            if cls is dict:
                entries = []
                for key, item in value.items():
                    membership = (request_state and type(item) is set and type(key) is str
                                  and key in ('_auto_requests', '_explicit_requests'))
                    entries.append([encode(key), encode(item, request_state=membership)])
                data = ['dict', entries]
            elif all(type(item) in (str, np.str_) for item in value):
                names = [encode(item) for item in value]
                # Method request flags record membership. Elsewhere a stock
                # estimator can display a scorer set in iteration order.
                data = ['names', sorted(names, key=_canonical) if request_state else names]
            else:
                raise CheckpointError(error)
            return data if prior is None else ['owner_view', prior, data]
        if prior is not None:
            return ['owner_reference', prior]
        if cls is np.ndarray:
            array = _stable_value(value, wrappers, retained_members)
            if not value.flags.owndata:
                if type(value.base) is not np.ndarray:
                    raise CheckpointError(error)
                array.append(['base', value.ctypes.data - value.base.ctypes.data, encode(value.base)])
            return array
        if cls in (list, tuple):
            return [cls.__name__, [encode(item) for item in value]]
        if cls in (MetadataRequest, MethodMetadataRequest):
            state = vars(value)
            encoded = encode(state, request_state=cls is MethodMetadataRequest)
            if cls is MethodMetadataRequest:
                _check_routing_auto_insertions(state)
            return [cls.__name__, encoded]
        if (isinstance(value, BaseEstimator) and cls.__repr__ is BaseEstimator.__repr__
                and cls.__str__ is object.__str__ and cls.__format__ is object.__format__
                and cls.__getattribute__ is object.__getattribute__ and not hasattr(cls, '__getattr__')
                and inspect.getattr_static(value, '_routing_repr', _LOCAL_CONFIG_UNSET) is _LOCAL_CONFIG_UNSET
                and (cls.get_params is BaseEstimator.get_params or getattr(cls.get_params, '__module__', '').startswith('sklearn.'))
                and 'get_params' not in vars(value) and not any(vars(base).get('__slots__') for base in cls.__mro__)):
            # get_params constructs a temporary mapping. Only the input values
            # and actual instance fields can share mutable state with the fit.
            descriptor, _, stored = _estimator_routing_identity(value, wrappers)
            return ['estimator', descriptor, fields(_routing_parameters(value, stored)), encode(vars(value))]
        raise CheckpointError(error)

    def fields(mapping):
        if type(mapping) is not dict or any(type(key) is not str for key in mapping):
            raise CheckpointError(error)
        return [[_text_identity(key), encode(value)] for key, value in mapping.items()]

    if type(owner) not in (str, np.str_) and not isinstance(owner, BaseEstimator):
        raise CheckpointError(error)
    return encode(owner)


_SKLEARN_ROUTING_ROOT = Path(sys.modules['sklearn'].__file__).parent


def _sklearn_routing_class(cls):
    module = sys.modules.get(cls.__module__)
    return (cls.__module__.startswith('sklearn.') and module is not None
            and vars(module).get(cls.__name__) is cls
            and Path(vars(module).get('__file__') or '').is_relative_to(_SKLEARN_ROUTING_ROOT))


def _stock_routing_hook(cls, name):
    # Resolve descriptors without binding them. A user function can copy a
    # stock method's name and module, including via functools.wraps.
    hook = inspect.getattr_static(cls, name, None)
    function = hook.__func__ if type(hook) is classmethod else hook
    if type(function) is not FunctionType:
        return False
    return any(vars(base).get(name) is hook and _sklearn_routing_class(base)
               and function.__globals__ is vars(sys.modules[base.__module__])
               and function.__code__.co_qualname == base.__qualname__ + '.' + name
               for base in cls.__mro__)


def _stock_router_delegates(cls, state, custom_bases):
    # Stock routers call other estimator methods to select children, scorers
    # and callbacks. Preserve their dispatch without executing the router or
    # maintaining a separate list of private helpers for every meta-estimator.
    getter = inspect.getattr_static(cls, 'get_metadata_routing')
    if getter is BaseEstimator.get_metadata_routing:
        return True
    callbacks = sys.modules.get('sklearn.callback._callback_support')
    mixin = vars(callbacks).get('CallbackSupportMixin') if callbacks is not None else None
    compose = sys.modules.get('sklearn.compose._column_transformer')
    column = vars(compose).get('ColumnTransformer') if compose is not None else None
    # FeatureUnion and ColumnTransformer read their configured children
    # directly. Pipeline also delegates iteration over its steps.
    direct = (FeatureUnion.get_metadata_routing, vars(column).get('get_metadata_routing') if column else None)
    routing_methods = (getter,) if getter in direct else ()
    if getter is Pipeline.get_metadata_routing and '_add_callback_routing' not in getter.__code__.co_names:
        routing_methods = (getter, vars(Pipeline).get('_iter'))
    elif mixin is not None and getter in (vars(mixin).get('get_metadata_routing'), Pipeline.get_metadata_routing):
        # The stock callback helper only checks for partial_fit and callbacks.
        # Leave conditionally available methods to the conservative check.
        partial = inspect.getattr_static(cls, 'partial_fit', _LOCAL_CONFIG_UNSET)
        if (not state.keys() & {'_skl_callbacks', 'partial_fit'}
                and inspect.getattr_static(cls, '_skl_callbacks', _LOCAL_CONFIG_UNSET) is _LOCAL_CONFIG_UNSET
                and (partial is _LOCAL_CONFIG_UNSET or type(partial) is FunctionType)):
            routing_methods = (getter, vars(mixin).get('_add_callback_routing'))
            if getter is Pipeline.get_metadata_routing:
                routing_methods += (vars(Pipeline).get('_iter'),)
    reads = None
    if routing_methods and all(type(method) is FunctionType for method in routing_methods):
        reads = {name for method in routing_methods for name in (*method.__code__.co_names, *method.__code__.co_consts)
                 if type(name) is str}
    custom_ids = {id(base) for base in custom_bases}
    stock_bases = [base for base in cls.__mro__ if id(base) not in custom_ids]
    names = set(state)
    for base in custom_bases:
        if base is not object:
            names.update(vars(base))
    for name in names:
        if name.startswith('__') or name in SIMPLE_METHODS:
            continue
        stock = next((vars(base)[name] for base in stock_bases if name in vars(base)), _LOCAL_CONFIG_UNSET)
        if stock is _LOCAL_CONFIG_UNSET and name not in getter.__code__.co_names:
            continue
        member = inspect.getattr_static(cls, name, _LOCAL_CONFIG_UNSET)
        if (reads is not None and name not in reads and name not in state and not name.startswith('_')
                and name != 'get_params' and type(member) is FunctionType and type(stock) is FunctionType):
            continue  # This ordinary method participates in neither routing nor constructor parameter lookup.
        if (name in state or member is not stock) and inspect.getattr_static(type(stock), '__get__', None) is not None:
            # sklearn generates new set_*_request descriptors on subclasses.
            if name not in ('set_' + method + '_request' for method in SIMPLE_METHODS):
                return False
        if stock is _LOCAL_CONFIG_UNSET and inspect.getattr_static(type(member), '__get__', None) is not None:
            return False  # A descriptor can synthesize a child outside the stored parameters.
    return True


_HIST_VALIDATION_NAMES = ('X_val', 'y_val', 'sample_weight_val')


def _check_histogram_access(root, histogram_classes):
    """A public request setter during fit can remove several validation names."""
    walk = checkpoint_admission._walk
    models = [item for item in walk([root], stop_at_wrapper=True)
              if isinstance(item, BaseEstimator) and not isinstance(item, FrozenEstimator)]
    histograms = [item for item in models if isinstance(item, histogram_classes)]
    if not histograms:
        return
    custom = []
    for item in models:
        cls = type(item)
        family = checkpoint_frozen._stock_type(item)
        native = family and family[0].partition('.')[0] in ('dwd', 'ensemble_dwd')
        if (not (_sklearn_routing_class(cls) or native or cls is UnitPixelScaler)
                or any(name in vars(item) for name in checkpoint_admission._OPERATIONS)):
            custom.append(item)
    if not custom:
        return
    error = ('Checkpointed metadata routing cannot preserve automatic request order when application '
             'code can reconfigure a histogram gradient booster. Use ordinary cross-validation.')
    # Include live dictionaries a retained estimator can edit without holding
    # the booster itself. The original request owner is diagnostic state and
    # may refer to a different estimator, so do not expand that edge here.
    protected = set()
    for item in histograms:
        protected.update((id(item), id(vars(item))))
        for base in type(item).__mro__:
            protected.update(id(mapping) for name, mapping in vars(base).items()
                             if '__metadata_request__fit' in name)
        request = vars(item).get('_metadata_request')
        if type(request) is MetadataRequest:
            protected.update((id(request), id(vars(request))))
            fit = vars(request).get('fit')
            if type(fit) is MethodMetadataRequest:
                state = vars(fit)
                protected.update((id(fit), id(state)))
                protected.update(id(state[name]) for name in ('_requests', '_auto_requests', '_explicit_requests')
                                 if name in state)
    # Start a fresh traversal at all custom roots. A shared container can be
    # reached first from an ordinary stock step when encoding the identity.
    if any(id(item) in protected for item in walk(custom, stop_at_wrapper=True)):
        raise CheckpointError(error)
    custom_ids = {id(item) for item in custom}
    callback_ids = {id(item) for item in custom if callable(item)}
    histogram_ids = {id(item) for item in histograms}
    for item in models:
        state = vars(item)
        # A stock fit can pass a child or itself to a callback, for example
        # RANSAC's is_model_valid. Stop at estimator boundaries: a callback
        # belonging to a separate pipeline step does not receive its siblings.
        # Pipeline dispatches a step through fit/transform/predict even if
        # that step also implements __call__. Other settings may be callbacks.
        settings = (field for name, field in state.items() if type(item) is not Pipeline or name != 'steps')
        callback_access = callback_ids and _contains_histogram_callback(settings, callback_ids)
        # A nested search can attach an estimator from its grid to a different
        # owner during fit. Its original constructor edges alone are insufficient.
        grid = state.get('param_grid', state.get('param_distributions'))
        rewires = isinstance(item, checkpoint_admission._SEARCH) and checkpoint_frozen.supplies_estimator(grid)
        if callback_access or rewires:
            descendants = {id(node) for node in walk([item], stop_at_wrapper=True)}
            if descendants & histogram_ids and (callback_access or descendants & custom_ids):
                raise CheckpointError(error)


def _contains_histogram_callback(settings, callback_ids):
    pending = list(settings)
    seen = set()
    while pending:
        value = pending.pop()
        key = id(value)
        if key in callback_ids:
            return True
        if key in seen:
            continue
        if type(value) is dict:
            pending.extend(value.values())
        elif type(value) in (list, tuple):
            pending.extend(value)
        else:
            continue
        seen.add(key)
    return False


def _class_routing_declarations(cls, descriptor, wrappers):
    # Keep declaration order and sharing, including inherited stock defaults.
    removed_validation = {}
    defaults = []
    for base in reversed(cls.__mro__):
        for name, mapping in vars(base).items():
            if '__metadata_request__' not in name:
                continue
            if type(mapping) is not dict:
                raise CheckpointError('Unsupported class metadata request declaration for checkpoint identity')
            entries = []
            for key, alias in mapping.items():
                if type(key) is not str or type(alias) not in (str, bool, type(None)):
                    raise CheckpointError('Unsupported class metadata request declaration for checkpoint identity')
                # sklearn removes its UNUSED singleton by identity.
                entries.append([_text_identity(key), _text_identity(alias) if type(alias) is str else alias,
                                alias is UNUSED])
                if '__metadata_request__fit' in name and key in _HIST_VALIDATION_NAMES:
                    removed_validation[key] = alias is UNUSED
            declaration = [_text_identity(name), entries]
            key = id(mapping)
            declarations = wrappers.routing_declarations
            if key in declarations:
                declaration.append(['shared_declaration', declarations[key][1]])
            else:
                declarations[key] = mapping, len(declarations), declaration
            defaults.append(declaration)
    if defaults:
        descriptor['sklearn_metadata_defaults'] = defaults
    return sum(removed_validation.values())


def _routing_method_inputs(estimator, descriptor, *, infer):
    # sklearn probes method availability on instances. For default requests
    # it also reads signatures on the class, following Python wrapper chains.
    cls = type(estimator)
    error = 'Checkpointed metadata routing requires statically identifiable method availability and signatures'
    inputs = []
    stored = {}
    for name in (*SIMPLE_METHODS, *COMPOSITE_METHODS):
        owner = next((base for base in cls.__mro__ if name in vars(base)), None)
        member = vars(owner)[name] if owner is not None else _LOCAL_CONFIG_UNSET
        # A constructor field can be called transform. A plain class default
        # or a Python slot also exposes data, with no class method signature.
        if (owner is None or type(member) is MemberDescriptorType
                or inspect.getattr_static(type(member), '__get__', None) is None):
            field = (_stored_fact(estimator, name, _LOCAL_CONFIG_UNSET) if type(member) is MemberDescriptorType
                     else vars(estimator).get(name, member))
            if field is not _LOCAL_CONFIG_UNSET:
                if callable(field):
                    raise CheckpointError(error)
                if field is not None:
                    stored[name] = field
                inputs.append([name, 'stored_field', field is None])
            continue
        if name in vars(estimator):
            raise CheckpointError(error)
        stock = _sklearn_routing_class(owner)
        kind = type(member)
        if kind is checkpoint_admission._AvailableIfDescriptor and stock:
            function = vars(member)['fn']  # Its class-level wrapper exposes this signature.
            if (infer and name in SIMPLE_METHODS and type(function) is FunctionType
                    and vars(function).get('__signature__', _LOCAL_CONFIG_UNSET) is None):
                raise CheckpointError(error)  # The generated wrapper stops signature inference at *args, **kwargs.
        elif kind in (staticmethod, classmethod):
            function = member.__func__
        else:
            function = member
        if type(function) is not FunctionType:
            raise CheckpointError(error)
        entry = [name, kind.__name__]
        if infer and name in SIMPLE_METHODS and kind is not classmethod:
            seen = set()
            while '__signature__' not in vars(function) and '__wrapped__' in vars(function):
                seen.add(id(function))
                function = vars(function)['__wrapped__']
                if type(function) is not FunctionType or id(function) in seen:
                    raise CheckpointError(error)
            signature = vars(function).get('__signature__')
            if signature is not None:
                if type(signature) is not inspect.Signature or type(signature.parameters) is not MappingProxyType:
                    raise CheckpointError(error)
                mapping, = gc.get_referents(signature.parameters)
                if type(mapping) not in (dict, OrderedDict) or any(type(key) is not str
                        or type(p) is not inspect.Parameter or type(p.kind) is not type(inspect.Parameter.KEYWORD_ONLY)
                        for key, p in mapping.items()):
                    raise CheckpointError(error)
                names = [key for key, p in list(mapping.items())[1:]
                         if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
            elif vars(function).get('__text_signature__') is not None:
                raise CheckpointError(error)
            else:
                code = function.__code__
                names = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
                # sklearn discards the first signature parameter. For
                # (*args, option=...), it discards *args and keeps option.
                if code.co_argcount or not code.co_flags & inspect.CO_VARARGS:
                    names = names[1:]
            entry.append([_text_identity(key) for key in names])
        if not stock or len(entry) > 2:
            inputs.append(entry)
    if inputs:
        descriptor['sklearn_method_inputs'] = inputs
    return stored


def _routing_parameters(estimator, stored):
    parameters = estimator.get_params(deep=False)
    if type(parameters) is not dict:
        raise CheckpointError('An estimator must return a plain constructor parameter dictionary')
    if any(parameters.get(name, _LOCAL_CONFIG_UNSET) is not value for name, value in stored.items()):
        raise CheckpointError('Checkpointed metadata routing requires stored method fields to be declared parameters')
    return parameters


def _estimator_routing_identity(estimator, wrappers):
    cls = type(estimator)
    error = ('Checkpointed metadata routing cannot identify custom metadata routing hooks or '
             'dynamic request defaults. Use ordinary cross-validation.')
    if (inspect.getattr_static(type(cls), '__getattribute__') is not type.__getattribute__
            or inspect.getattr_static(type(cls), '__getattr__', None) is not None
            or inspect.getattr_static(cls, '__getattribute__') is not object.__getattribute__
            or inspect.getattr_static(cls, '__getattr__', None) is not None
            or type(inspect.getattr_static(cls, '__dict__')) not in (GetSetDescriptorType, MemberDescriptorType)):
        raise CheckpointError(error)
    state = vars(estimator)
    request = inspect.getattr_static(estimator, '_metadata_request', _LOCAL_CONFIG_UNSET)
    if type(request) is MemberDescriptorType:
        request = _stored_fact(estimator, '_metadata_request', _LOCAL_CONFIG_UNSET)
    if request is not _LOCAL_CONFIG_UNSET and type(request) is not MetadataRequest:
        raise CheckpointError('Unsupported estimator metadata request for checkpoint identity')
    descriptor = _class_identity(estimator)
    stored = _routing_method_inputs(estimator, descriptor, infer=request is _LOCAL_CONFIG_UNSET)
    modern = hasattr(MethodMetadataRequest, 'add_auto_request')
    hooks = ['get_metadata_routing', '_get_metadata_request']
    custom_bases = [base for base in reversed(cls.__mro__) if not _sklearn_routing_class(base)]
    if modern and ('_auto_request_sample_weight' in state
                   or any('_auto_request_sample_weight' in vars(b) for b in custom_bases)):
        flag = inspect.getattr_static(estimator, '_auto_request_sample_weight')
        if type(flag) is not bool:
            raise CheckpointError(error)
        descriptor['sklearn_auto_request_sample_weight'] = flag
    removed_validation = 0
    if request is _LOCAL_CONFIG_UNSET:
        if hasattr(BaseEstimator, '_get_class_level_metadata_request_values'):
            hooks.append('_get_class_level_metadata_request_values')
        else:
            hooks.extend(('_get_default_requests', '_build_request_for_signature'))
        removed_validation = _class_routing_declarations(cls, descriptor, wrappers)
    if (any(name in state or not _stock_routing_hook(cls, name) for name in hooks)
            or not _stock_router_delegates(cls, state, custom_bases)):
        raise CheckpointError(error)
    if not modern:
        return descriptor, request, stored
    # Histogram boosting adds these names in get_metadata_routing, after
    # copying the local request. They can be absent after a public UNUSED.
    ensemble = sys.modules.get('sklearn.ensemble')
    if ensemble is not None:
        histogram_classes = (ensemble.HistGradientBoostingClassifier, ensemble.HistGradientBoostingRegressor)
        for stock in histogram_classes:
            if isinstance(estimator, stock):
                wrappers.histogram_classes = histogram_classes
                if request is _LOCAL_CONFIG_UNSET:
                    if (inspect.getattr_static(cls, 'fit') is not inspect.getattr_static(stock, 'fit')
                            or removed_validation > 1):
                        raise CheckpointError(error)
                else:
                    method = vars(request).get('fit')
                    if type(method) is MethodMetadataRequest:
                        # A custom enclosing estimator can enable automatic
                        # requests during fit. Only a standalone stock learner
                        # with built-in scoring and scalar settings rules that out.
                        root = wrappers.root
                        disabled = (type(root) in histogram_classes and type(estimator) in histogram_classes
                                    and get_config().get('enable_metadata_auto_requests') is False
                                    and all(type(field) in (str, bool, int, float, type(None))
                                            for name, field in vars(root).items() if name != '_metadata_request')
                                    and root.scoring == 'loss')
                        if not disabled:
                            _check_routing_auto_insertions(vars(method), _HIST_VALIDATION_NAMES)
                break
    return descriptor, request, stored


def _check_routing_auto_insertions(state, inferred=()):
    # Overwriting a request preserves its dictionary position. Adding several
    # new names makes sklearn's set-difference iteration order observable.
    if '_auto_requests' not in state:
        return  # Earlier sklearn versions have no automatic requests.
    auto, explicit, requests = (state.get(name) for name in ('_auto_requests', '_explicit_requests', '_requests'))
    if type(auto) is not set or type(explicit) is not set or type(requests) is not dict:
        raise CheckpointError('Unsupported estimator metadata request layout for checkpoint identity')
    if inferred:
        auto = auto.union(inferred)
    if len(auto) > 1 and len(auto.difference(explicit, requests)) > 1:
        # Successive sklearn clones can reconstruct the sets in different
        # orders, even when the first two observed insertion orders agree.
        raise CheckpointError('Checkpointed metadata routing cannot preserve the order of multiple new '
                              'automatic requests across sklearn clones. Use ordinary cross-validation.')


def _routing_identity(request, wrappers, retained_members, retains):
    # The display serialization drops empty methods, auto-requests, explicit
    # overrides and stored composite methods. Reading a composite can create it.
    fields = vars(request)
    modern = hasattr(MethodMetadataRequest, 'add_auto_request')
    error = 'Unsupported estimator metadata request layout for checkpoint identity'
    method_fields = {'owner', 'method', '_requests'}
    root_fields = {'owner', *SIMPLE_METHODS}
    if modern:
        method_fields.update(('_auto_requests', '_explicit_requests'))
        root_fields.add('_composite_requests')
    if fields.keys() != root_fields:
        raise CheckpointError(error)
    composite = fields.get('_composite_requests', {})
    if type(composite) is not dict or any(type(k) is not str or k not in COMPOSITE_METHODS for k in composite):
        raise CheckpointError(error)

    def name_key(key):
        if type(key) not in (str, np.str_):
            raise CheckpointError(error)
        return _stable_value(key, wrappers, retained_members)

    records = []
    members = [fields, composite] if modern else [fields]
    owner_ids = [_routing_owner(fields['owner'], wrappers, retained_members)]
    for name in (*SIMPLE_METHODS, *composite):
        record = composite[name] if name in composite else fields[name]
        if type(record) is not MethodMetadataRequest:
            raise CheckpointError(error)
        state = vars(record)
        if state.keys() != method_fields or type(state['method']) is not str or state['method'] != name:
            raise CheckpointError(error)
        raw = state['_requests']
        if type(raw) is not dict:
            raise CheckpointError(error)
        requests = []
        for key, value in raw.items():
            if type(value) not in (str, bool, int, float, type(None)) and not isinstance(value, np.generic):
                raise CheckpointError(error)
            requests.append([name_key(key), _stable_value(value, wrappers, retained_members)])
        entry = [name, requests]
        members.extend((record, state, raw))
        if modern:
            for field in ('_auto_requests', '_explicit_requests'):
                names = state[field]
                if type(names) is not set:
                    raise CheckpointError(error)
                entry.append(sorted((name_key(key) for key in names), key=_canonical))
                members.append(names)
            _check_routing_auto_insertions(state)
        owner_ids.append(_routing_owner(state['owner'], wrappers, retained_members))
        records.append(entry)

    # Composite methods can issue warnings using the root owner. A custom
    # clone can also retain shared request records, containers and owners.
    links = []
    if retains:
        for index, member in enumerate(members):
            prior = _retained_reference(member, retained_members)
            if prior is not None:
                links.append([index, prior])
    return ['method_requests', records, owner_ids, links]


def _stable_value(value, frozen_wrappers, retained_members, custom_clone=False):
    """Encode values and types without changing their numerical semantics.

    Every node is tagged, including ordinary containers, so user parameters
    cannot impersonate an array, estimator or RNG encoding. Unsupported
    subclasses are rejected rather than identified only by their base value.
    """
    cls = type(value)
    if custom_clone and cls in (dict, list):
        prior = _retained_reference(value, retained_members)
        if prior is not None:
            return ['shared_clone_parameter', prior]
    if value is None:
        return ['none']
    if cls is str:
        return ['str', _text_identity(value)]
    if cls in (bool, int):
        return [cls.__name__, value]
    if cls is float:
        if not math.isfinite(value):
            raise CheckpointError('Nonfinite parameter identity')
        return ['float', value.hex()]
    if isinstance(value, np.generic) and cls is value.dtype.type:
        if isinstance(value, np.floating):
            if not np.isfinite(value):
                raise CheckpointError('Nonfinite parameter identity')
            # A round-trippable value avoids longdouble's platform padding bytes
            # and the precision loss of conversion to a Python float.
            scalar = np.format_float_scientific(value, unique=True, trim='k')
        elif isinstance(value, np.integer):
            scalar = str(int(value))
        elif isinstance(value, np.bool_):
            scalar = bool(value)
        elif isinstance(value, np.str_):
            scalar = _text_identity(str.__str__(value))
        else:
            raise CheckpointError('Unsupported NumPy scalar parameter identity: ' + cls.__qualname__)
        return ['numpy_scalar', cls.__module__ + '.' + cls.__qualname__, value.dtype.str, scalar]
    if cls is type(Path()):
        return ['path', cls.__module__ + '.' + cls.__qualname__, _text_identity(str(value))]
    if cls is np.ndarray:
        if (value.dtype.hasobject or value.dtype.fields is not None
                or value.dtype.subdtype is not None or value.dtype.metadata is not None):
            raise CheckpointError('Object, structured and metadata dtypes lack a supported parameter identity')
        if custom_clone:
            # A custom sklearn clone can retain both the unseen portion of a
            # view's backing store and aliases between equal-valued parameters.
            if not value.flags.owndata:
                raise CheckpointError('Custom estimator clones require independently owned array parameters. '
                                      'A retained view or shared array can change the fitted result.')
            _retained_reference(value, retained_members, array_parameter=True)
        return ['array', value.dtype.type.__module__ + '.' + value.dtype.type.__qualname__,
                array_fingerprint(value), list(value.strides),
                [bool(value.flags[name]) for name in ('C_CONTIGUOUS', 'F_CONTIGUOUS', 'WRITEABLE', 'ALIGNED', 'OWNDATA')]]
    if cls in (np.random.Generator, np.random.RandomState):
        identity = _rng_identity(value)
        if custom_clone:
            # One stream used twice draws successive features. Two wrappers
            # can also share their bit generator or their spawning sequence.
            links = []
            for index, member in enumerate(checkpoint_frozen.fitted_members(value)):
                if type(member) is range:
                    continue  # Immutable SeedSequence entropy.
                if type(member) is np.ndarray and not member.flags.owndata:
                    raise CheckpointError('Custom estimator clones require independently owned RNG array storage.')
                prior = _retained_reference(member, retained_members)
                if prior is not None:
                    links.append([index, prior])
            if links:
                identity.append(['shared_clone_state', links])
        return identity
    if isinstance(value, BaseEstimator):
        if isinstance(value, FrozenEstimator):
            try:
                state = checkpoint_frozen.frozen_identity(value)
            except checkpoint_frozen.FrozenCheckpointError as exc:
                raise CheckpointError(str(exc)) from exc
            # An estimator can run its own grid search and update a shared
            # frozen step during fit. Record which previous wrapper this is.
            if value in frozen_wrappers:
                return ['shared_frozen_estimator', frozen_wrappers[value], state]
            frozen_wrappers[value] = len(frozen_wrappers)
            return state
        descriptor, request, stored = _estimator_routing_identity(value, frozen_wrappers)
        retains = custom_clone or checkpoint_frozen._custom_clone(value)
        if retains:
            # A child can return itself even when its parent uses sklearn's
            # ordinary clone. Number the configured estimator as well as its inputs.
            prior = _retained_reference(value, retained_members)
            if prior is not None:
                return ['shared_clone_parameter', prior]
        parameters = _routing_parameters(value, stored)
        if parameters.get('random_state', 0) is None:
            raise CheckpointError('Checkpointed estimators require an explicit random_state; None cannot safely resume stochastic work')
        if cls in checkpoint_admission._SEARCH:
            frozen_wrappers.has_nested_search = True
        if 'scoring' in parameters or 'param_grid' in parameters or 'param_distributions' in parameters:
            if frozen_wrappers.score_settings is None:
                frozen_wrappers.score_settings = checkpoint_admission.ScoreSettings()
            frozen_wrappers.score_settings.observe(cls, parameters)
        # sklearn.clone preserves local set_output settings outside get_params.
        # They can change which named features reach the next pipeline step.
        output_config = getattr(value, '_sklearn_output_config', _LOCAL_CONFIG_UNSET)
        if output_config is not _LOCAL_CONFIG_UNSET:
            descriptor['sklearn_output_config'] = _stable_value(output_config, frozen_wrappers, retained_members, retains)
        # set_*_request stores the consumer's per-method decisions outside its
        # constructor. Routers build their child routes from the estimators
        # below, so encode each explicit request once at its owning estimator.
        if request is not _LOCAL_CONFIG_UNSET:
            if type(request) is not MetadataRequest:
                raise CheckpointError('Unsupported estimator metadata request for checkpoint identity')
            prior = _retained_reference(request, retained_members) if retains else None
            if prior is None:
                descriptor['sklearn_metadata_request'] = _routing_identity(
                    request, frozen_wrappers, retained_members, retains)
            else:
                descriptor['sklearn_metadata_request'] = ['shared_clone_parameter', prior]
        # sklearn shares callback instances across clones. Their mutable state
        # and fit hooks cannot be identified by the constructor parameters.
        if getattr(value, '_skl_callbacks', ()):
            raise CheckpointError('Checkpointed estimators with active fit callbacks are unsupported')
        if retains and hasattr(value, '_skl_callbacks'):
            descriptor['sklearn_callbacks'] = _stable_value(value._skl_callbacks, frozen_wrappers, retained_members, True)
        if retains:
            instance_dict = vars(value)
            descriptor['retained_fields'] = _retained_field_layout(value, parameters, instance_dict)
            key = id(instance_dict)
            instance_dicts = frozen_wrappers.retained_instance_dicts
            if key in instance_dicts:
                descriptor['shared_instance_dict'] = instance_dicts[key][1]
            else:
                instance_dicts[key] = instance_dict, retained_members[id(value)][1], descriptor
        # get_params builds a projection; its values are the declared inputs.
        # Number those inputs, never the temporary dictionary returned here.
        return ['estimator', descriptor, _stable_mapping(parameters, frozen_wrappers, retained_members, retains)]
    if cls is dict:
        return _stable_mapping(value, frozen_wrappers, retained_members, custom_clone)
    if cls in (tuple, list):
        return [cls.__name__, [_stable_value(item, frozen_wrappers, retained_members, custom_clone) for item in value]]
    raise CheckpointError('Unsupported reusable parameter identity: ' + type(value).__qualname__)


def _stable_mapping(value, frozen_wrappers, retained_members, custom_clone):
    if any(type(key) is not str for key in value):
        raise CheckpointError('Parameter dictionaries require string keys')
    return ['dict', [[_text_identity(key), _stable_value(item, frozen_wrappers, retained_members, custom_clone)]
                     for key, item in value.items()]]


def _runtime_package_names(modules=None):
    names = [('dwd', 'dwd'), ('ensemble_dwd', 'ensemble-dwd'),
             ('numpy', 'numpy'), ('scipy', 'scipy'), ('sklearn', 'scikit-learn'),
             ('joblib', 'joblib'), ('threadpoolctl', 'threadpoolctl')]
    modules = sys.modules if modules is None else modules
    # Fingerprint an already active bridge, without activating an absent backend.
    if modules.get('aocl_runtime') is not None:
        names.append(('aocl_runtime', 'aocl-runtime'))
    return names


def _metadata_record_members(installed):
    """Select ordinary RECORD metadata with metadata-only existence checks.

    This path uses the CPython 3.12+ missing-member policy. Older interpreters,
    nonstandard providers and non-filesystem roots retain Distribution.files.
    Validation/performance evidence is limited to the tested interpreters.
    """
    if (sys.implementation.name != 'cpython' or sys.version_info[:2] < (3, 12)
            or type(installed) is not importlib.metadata.PathDistribution):
        return installed.files or ()
    try:
        root = installed.locate_file('')
    except Exception:
        return installed.files or ()
    if type(root) is not type(Path()):
        return installed.files or ()
    record = installed.read_text('RECORD')
    if not record:
        return installed.files or ()

    def member(name, hash=None, size_str=None):
        path = importlib.metadata.PackagePath(name)
        if size_str:
            int(size_str)
        return path

    selected = []
    for row in csv.reader(record.splitlines()):
        path = member(*row)
        # B deliberately omits filesystem failure checks for unrelated records.
        if (str(path).replace('\\', '/').endswith('.dist-info/METADATA')
                and installed.locate_file(path).exists()):
            selected.append(path)
    return selected


def _metadata_identity(distribution):
    try:
        installed = importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None
    for member in _metadata_record_members(installed):
        if str(member).replace('\\', '/').endswith('.dist-info/METADATA'):
            path = Path(installed.locate_file(member)).absolute()
            _file_hash(path)
            _RUNTIME_GUARDS.add(path)
    return installed.version


def _loaded_source_guards():
    """Only executed module sources need a per-fit stat; inventory checks are deeper."""
    prefixes = tuple(name for name, _ in _runtime_package_names())
    for name, module in tuple(sys.modules.items()):
        if not any(name == prefix or name.startswith(prefix + '.') for prefix in prefixes):
            continue
        path = getattr(module, '__file__', None)
        if path is None:
            continue
        if path.endswith('.pyc'):
            path = importlib.util.source_from_cache(path)
        path = Path(path).absolute()
        if path.suffix.lower() in ('.py', '.pyd', '.dll', '.so', '.dylib') or '.so.' in path.name:
            # A newly imported file must be one of the initially identified artifacts.
            if str(path) not in _RUNTIME_PACKAGE_FILES:
                raise CheckpointError('A numerical module loaded outside the frozen inventory: ' + str(path))
            _RUNTIME_GUARDS.add(path)


def _preprocessing_source():
    """Keep the example transformer tied to the adjacent source file."""
    expected = Path(__file__).with_name('mnist_preprocessing.py').resolve()
    if (Path(mnist_preprocessing.__file__).resolve() != expected
            or mnist_preprocessing.UnitPixelScaler is not UnitPixelScaler
            or Path(inspect.getsourcefile(UnitPixelScaler)).resolve() != expected):
        raise CheckpointError('MNIST preprocessing loaded outside the frozen example source')
    return expected


def _selection_source():
    """Bind the eligibility and ranking rules to the adjacent example source."""
    expected = Path(__file__).with_name('tune_mnist.py').resolve()
    if (sys.modules.get('tune_mnist') is not tune_mnist
            or Path(tune_mnist.__file__).resolve() != expected
            or tune_mnist.fully_valid_candidate_mask is not fully_valid_candidate_mask
            or tune_mnist.ranked_valid_indices is not ranked_valid_indices
            or Path(inspect.getsourcefile(fully_valid_candidate_mask)).resolve() != expected
            or Path(inspect.getsourcefile(ranked_valid_indices)).resolve() != expected):
        raise CheckpointError('Selection policy loaded outside the frozen example source')
    check_selection_state()
    return expected


def _selection_failure():
    raise CheckpointError('Selection policy changed in memory; restart before resuming')


def _selection_defaults(function, name):
    if function.__defaults__ is not None or function.__closure__ is not None:
        _selection_failure()
    keywords = function.__kwdefaults__
    if name in ('score_value', 'score_ranks'):
        if type(keywords) is not dict or set(keywords) != {'exact'} or keywords['exact'] is not None:
            _selection_failure()
    elif keywords is not None:
        _selection_failure()


def _selection_aggregation_literal(tree):
    """Read the fixed source's sole direct string declaration, without execution.

    This conservative syntax contract also declines nested-local rebinding. It
    is not a general Python binding analyzer or a hostile-code security boundary.
    """
    name = 'ACCURACY_AGGREGATION'
    declarations = [node for node in tree.body
                    if isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == name]
    if len(declarations) != 1:
        _selection_failure()
    declaration = declarations[0]
    if not isinstance(declaration.value, ast.Constant) or type(declaration.value.value) is not str:
        _selection_failure()
    bindings = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and node.id == name
                and isinstance(node.ctx, (ast.Store, ast.Del))):
            bindings.append(node)
        elif (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                               ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
              and node.name == name):
            bindings.append(node)
        elif isinstance(node, ast.MatchMapping) and node.rest == name:
            bindings.append(node)
        elif isinstance(node, ast.alias) and (node.asname or node.name.split('.')[0]) == name:
            bindings.append(node)
    if len(bindings) != 1 or bindings[0] is not declaration.targets[0]:
        _selection_failure()
    return declaration.value.value

def _initialize_selection_state():
    """Compare the loaded selection functions with compiled, unexecuted source.

    This is a bounded consistency check, not an interpreter security boundary.
    Library internals, hostile changes to this guard and concurrent mutation
    between a check and use remain outside its guarantee.
    """
    global _SELECTION_COMPILE_EVIDENCE
    directory = Path(__file__).resolve().parent
    modules = ((tune_mnist, 'tune_mnist'), (_selection_support, 'search_support'))
    sources = {}
    for module, name in modules:
        path = directory / (name + '.py')
        if (sys.modules.get(name) is not module or type(module.__name__) is not str or module.__name__ != name
                or Path(module.__file__).resolve() != path):
            _selection_failure()
        digest = _file_hash(path)
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest or _file_hash(path) != digest:
            _selection_failure()
        sources[name] = (source, digest)
    functions = (
        (tune_mnist, 'fully_valid_candidate_mask', fully_valid_candidate_mask),
        (tune_mnist, 'ranked_valid_indices', ranked_valid_indices),
        (_selection_support, 'score_value', score_value),
        (_selection_support, 'accuracy_evidence', accuracy_evidence),
        (_selection_support, 'accuracy_fraction', accuracy_fraction),
        (_selection_support, '_fraction_record', _selection_support._fraction_record),
        (_selection_support, '_score_integer', _selection_support._score_integer),
        (_selection_support, '_score_operand', _selection_support._score_operand),
        (_selection_support, '_score_ratio', _selection_support._score_ratio),
        (_selection_support, '_score_field_matches', _selection_support._score_field_matches),
        (_selection_support, '_score_key', _selection_support._score_key),
        (_selection_support, '_standard_score_keys', _selection_support._standard_score_keys),
        (_selection_support, '_score_mapping', _selection_support._score_mapping),
        (_selection_support, '_fold_equal', _selection_support._fold_equal),
        (_selection_support, '_native_fold_list', _selection_support._native_fold_list),
        (_selection_support, '_plain_score_evidence', _selection_support._plain_score_evidence),
        (_selection_support, '_evidence_equal', _selection_support._evidence_equal),
        (_selection_support, 'exact_accuracy_available', _selection_support.exact_accuracy_available),
        (_selection_support, 'score_token', _selection_support.score_token),
        (_selection_support, 'token_value', _selection_support.token_value),
        (_selection_support, 'comparable_tokens', _selection_support.comparable_tokens),
        (_selection_support, 'equal_score_tokens', _selection_support.equal_score_tokens),
        (_selection_support, 'score_within_tolerance', _selection_support.score_within_tolerance),
        (_selection_support, 'score_nonimproving', _selection_support.score_nonimproving),
        (_selection_support, 'apply_accuracy_evidence', apply_accuracy_evidence),
        (_selection_support, 'score_ranks', score_ranks),
    )
    # Function code objects do not include evaluated defaults. Check the fixed
    # release's source declarations too, before trusting loaded None defaults.
    constants = {}
    for module, module_name in modules:
        names = {name for owner, name, _ in functions if owner is module}
        definitions = {name: [] for name in names}
        tree = ast.parse(sources[module_name][0], filename=str(directory / (module_name + '.py')))
        if module_name == 'search_support':
            constants['ACCURACY_AGGREGATION'] = _selection_aggregation_literal(tree)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in definitions:
                definitions[node.name].append(node)
        for name, matches in definitions.items():
            if (len(matches) != 1 or not isinstance(matches[0], ast.FunctionDef)
                    or matches[0].decorator_list):
                _selection_failure()
            arguments = matches[0].args
            if arguments.defaults:
                _selection_failure()
            if name in ('score_value', 'score_ranks'):
                if (len(arguments.kwonlyargs) != 1 or arguments.kwonlyargs[0].arg != 'exact'
                        or len(arguments.kw_defaults) != 1
                        or not isinstance(arguments.kw_defaults[0], ast.Constant)
                        or arguments.kw_defaults[0].value is not None):
                    _selection_failure()
            elif arguments.kwonlyargs or arguments.kw_defaults:
                _selection_failure()
    compiled, states, evidence = {}, [], []
    for module, name, function in functions:
        if (type(function) is not FunctionType or getattr(module, name) is not function
                or function.__globals__ is not module.__dict__):
            _selection_failure()
        _selection_defaults(function, name)
        module_name = 'tune_mnist' if module is tune_mnist else 'search_support'
        source, digest = sources[module_name]
        filename = function.__code__.co_filename
        if Path(filename).resolve() != directory / (module_name + '.py'):
            _selection_failure()
        key = (module_name, filename)
        if key not in compiled:
            # compile constructs code objects only; it does not execute imports
            # or module statements. Use the loaded filename/optimization mode
            # so normal interpreter-specific code metadata compares correctly.
            module_code = compile(source, filename, 'exec', dont_inherit=True,
                                  optimize=sys.flags.optimize)
            compiled[key] = {item.co_name: item for item in module_code.co_consts
                             if type(item) is CodeType}
        expected = compiled[key].get(name)
        if expected is None or function.__code__ != expected:
            _selection_failure()
        states.append((module, name, function, function.__code__))
        evidence.append((module_name, digest, filename, name))
    by_name = {name: function for _, name, function, _ in states}
    declared_aggregation = constants['ACCURACY_AGGREGATION']
    for loaded in (_selection_support.ACCURACY_AGGREGATION, ACCURACY_AGGREGATION):
        if type(loaded) is not str or loaded != declared_aggregation:
            _selection_failure()
    bindings = [
        (sys.modules, 'tune_mnist', tune_mnist),
        (sys.modules, 'search_support', _selection_support),
        (sys.modules, 'numpy', np), (sys.modules, 're', re),
        (tune_mnist.__dict__, 'np', np), (tune_mnist.__dict__, 're', re),
        (tune_mnist.__dict__, 'score_value', by_name['score_value']),
        (_selection_support.__dict__, 'np', np),
        # A local comparison class reads its module name and the class builder implicitly.
        (_selection_support.__dict__, '__name__', _selection_support.__name__),
        (by_name['_evidence_equal'].__builtins__, '__build_class__', builtins.__build_class__),
        (_selection_support.__dict__, 'Fraction', Fraction),
        (_selection_support.__dict__, 'getattr_static', inspect.getattr_static),
        (_selection_support.__dict__, 'get_referents', gc.get_referents),
        (_selection_support.__dict__, 'Counter', Counter),
        (_selection_support.__dict__, 'OrderedDict', OrderedDict),
        (_selection_support.__dict__, 'Mapping', Mapping),
        (_selection_support.__dict__, 'MappingProxyType', MappingProxyType),
        (_selection_support.__dict__, 'UserList', UserList),
        (_selection_support.__dict__, 'ACCURACY_AGGREGATION', _selection_support.ACCURACY_AGGREGATION),
        (globals(), 'ACCURACY_AGGREGATION', ACCURACY_AGGREGATION),
    ]
    for module, name, function, _ in states:
        bindings.append((module.__dict__, name, function))
    for name in ('fully_valid_candidate_mask', 'ranked_valid_indices', 'score_value',
                 'accuracy_evidence', 'accuracy_fraction', 'apply_accuracy_evidence', 'score_ranks'):
        bindings.append((globals(), name, by_name[name]))
    # A global shadow of a builtin also changes these functions' semantics.
    # The fixed names below are the builtins used by the guarded source functions.
    builtin_names = {
        'tune_mnist': ('sorted', 'int', 'list', 'range', 'len', 'float', 'ValueError'),
        'search_support': ('isinstance', 'issubclass', 'dict', 'set', 'ValueError', 'type',
                           'int', 'bool', 'list', 'len', 'any', 'sum', 'enumerate',
                           'float', 'range', 'object', 'all', 'str', 'id', 'max', 'hash'),
    }
    missing_globals = []
    for module, name, function, _ in states:
        module_name = 'tune_mnist' if module is tune_mnist else 'search_support'
        for builtin_name in builtin_names[module_name]:
            if builtin_name in module.__dict__:
                _selection_failure()
            missing_globals.append((module.__dict__, builtin_name))
            bindings.append((function.__builtins__, builtin_name, getattr(builtins, builtin_name)))
    attributes = (
        (np, 'ma', np.ma), (np.ma, 'asarray', np.ma.asarray),
        (np, 'nan', np.nan), (np, 'isfinite', np.isfinite),
        (np, 'flatnonzero', np.flatnonzero), (np, 'asarray', np.asarray),
        (np, 'std', np.std), (np, 'int32', np.int32),
        (np, 'integer', np.integer), (np, 'inexact', np.inexact), (np, 'ndarray', np.ndarray),
        (np, 'memmap', np.memmap), (np.ndarray, 'view', np.ndarray.view),
        (np.ndarray, '__eq__', np.ndarray.__eq__),
        (np.ndarray, '__array_ufunc__', np.ndarray.__array_ufunc__),
        (np.ndarray, '__array_wrap__', np.ndarray.__array_wrap__),
        (np, 'generic', np.generic), (np.generic, 'dtype', np.generic.dtype),
        (np.ma, 'MaskedArray', np.ma.MaskedArray),
        (np, 'str_', np.str_), (Mapping, '__eq__', Mapping.__eq__),
        (Counter, '__eq__', Counter.__eq__), (Counter, '__ne__', Counter.__ne__),
        (OrderedDict, '__eq__', OrderedDict.__eq__), (OrderedDict, '__ne__', OrderedDict.__ne__),
        (re, 'fullmatch', re.fullmatch),
    )
    unique_bindings, binding_keys = [], set()
    for mapping, name, expected in bindings:
        if mapping.get(name) is not expected:
            _selection_failure()
        key = (id(mapping), name)
        if key not in binding_keys:
            binding_keys.add(key)
            unique_bindings.append((mapping, name, expected))
    unique_missing = {(id(mapping), name): (mapping, name)
                      for mapping, name in missing_globals}
    consumers = (
        ('adaptive_search', (('fully_valid_candidate_mask', by_name['fully_valid_candidate_mask']),
                             ('ranked_valid_indices', by_name['ranked_valid_indices']),
                             ('score_value', by_name['score_value']),
                             ('exact_accuracy_available', by_name['exact_accuracy_available']),
                             ('score_token', by_name['score_token']),
                             ('token_value', by_name['token_value']),
                             ('comparable_tokens', by_name['comparable_tokens']),
                             ('equal_score_tokens', by_name['equal_score_tokens']),
                             ('score_within_tolerance', by_name['score_within_tolerance']),
                             ('score_nonimproving', by_name['score_nonimproving']))),
        ('ratio_refinement', (('score_token', by_name['score_token']),
                              ('comparable_tokens', by_name['comparable_tokens']))),
        ('numerical_confirmation', (('score_value', by_name['score_value']),
                                    ('score_ranks', by_name['score_ranks']),
                                    ('exact_accuracy_available', by_name['exact_accuracy_available']))),
    )
    _SELECTION_COMPILE_EVIDENCE = tuple(evidence)
    return tuple(states), tuple(unique_bindings), attributes, tuple(unique_missing.values()), consumers


@contextmanager
def _adaptive_selection_scope(namespace):
    """Bind the executing controller for the lifetime of this adaptive search."""
    token = _ACTIVE_ADAPTIVE_GLOBALS.set(namespace)
    try:
        if namespace is not None:
            check_selection_state()
        yield
    finally:
        _ACTIVE_ADAPTIVE_GLOBALS.reset(token)


def check_selection_state():
    """Check the finite selection dependency set without rescanning the runtime."""
    global _SELECTION_STATE
    if _SELECTION_STATE is None:
        with _HASH_LOCK:
            if _SELECTION_STATE is None:
                _SELECTION_STATE = _initialize_selection_state()
    states, bindings, attributes, missing_globals, consumers = _SELECTION_STATE
    for module, name, function, code in states:
        if (getattr(module, name, None) is not function or function.__code__ is not code
                or function.__globals__ is not module.__dict__):
            _selection_failure()
        _selection_defaults(function, name)
    for mapping, name, expected in bindings:
        if mapping.get(name) is not expected:
            _selection_failure()
    for owner, name, expected in attributes:
        if getattr(owner, name, None) is not expected:
            _selection_failure()
    if any(name in mapping for mapping, name in missing_globals):
        _selection_failure()
    # Consumers may load after cv_checkpoint. Do not import them here: adaptive
    # and optional workflows import this module themselves. Ratio/confirmation
    # lazy selector imports are bound by the tune_mnist module/function checks.
    active = _ACTIVE_ADAPTIVE_GLOBALS.get()
    for module_name, aliases in consumers:
        module = sys.modules.get(module_name)
        # A source-checkout import can execute the same file under a second name.
        if module_name == 'adaptive_search' and active is not None:
            for name, expected in aliases:
                if active.get(name) is not expected:
                    _selection_failure()
            if getattr(module, '__dict__', None) is active:
                continue
        if module is not None:
            for name, expected in aliases:
                if getattr(module, name, None) is not expected:
                    _selection_failure()


def _native_pool_fingerprint(files, *, native_threads):
    """Observe native pools; callers own complete runtime boundary checks.

    ``files`` receives the same lexical artifact guards used by the full
    fingerprint. This helper does not claim to observe package/source identity.
    """
    global _RUNTIME_CONTROLLER, _RUNTIME_MODULE_COUNT
    _RUNTIME_CONTROLLER = ThreadpoolController()
    _RUNTIME_MODULE_COUNT = len(sys.modules)
    pools = []
    for pool in _RUNTIME_CONTROLLER.info():
        record = {key: value for key, value in pool.items() if key != 'filepath'}
        path = Path(pool['filepath']).absolute()
        files[str(path)] = _file_hash(path)
        canonical, _, verified = _runtime_artifact_identity(path)
        if verified != files[str(path)]:
            raise CheckpointError('Runtime pool artifact identity changed')
        record.update(filepath=canonical, sha256=verified)
        if pool.get('num_threads') != native_threads:
            if native_threads == 1:
                raise CheckpointError('Checkpointed CV requires one active native thread per worker')
            raise CheckpointError('Final-fit runtime does not match its requested native-thread budget')
        pools.append(record)
    if not any(pool.get('user_api') == 'blas' for pool in pools):
        raise CheckpointError('Loaded BLAS identity is unavailable')
    return pools


def _runtime_package_paths(root):
    """Enumerate a stable package tree, retaining live caller file checks.

    Directory entries select traversal only; the caller uses fresh lexical
    regular-file classification and hash checks. Do not descend into directory symlinks
    or excluded bytecode caches. A changed installation is rejected by the
    existing cross-observation inventories and live artifact guards; no traversal
    is an atomic filesystem snapshot.
    """
    if not hasattr(type(root), 'walk'):
        # Preserve the older pathlib traversal and its narrower error policy.
        yield from root.rglob('*')
        return
    if not root.is_dir() or '__pycache__' in root.parts:
        return
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            scan = os.scandir(directory)
        except OSError:
            # Match pathlib's default handling of an unlistable directory.
            continue
        with scan:
            entries = list(scan)
        children = []
        for entry in entries:
            if entry.name == '__pycache__':
                continue
            path = directory / entry.name
            yield path
            try:
                is_directory = entry.is_dir(follow_symlinks=False)
            except OSError:
                is_directory = False
            if is_directory:
                children.append(path)
        pending.extend(reversed(children))


def runtime_fingerprint(*, check_inventory=True, native_threads=1):
    """Hash once, check complete inventory per stage and core/native guards per fit.

    Workers avoid traversing large numerical package trees on every fast fit.
    Their first call still identifies the full runtime. The coordinator checks
    the full inventory before and after each search, while every worker checks
    the DWD/ensemble cache identity, loaded DLLs and checkpoint source each fit.
    """
    require_checkpoint_numpy()
    if isinstance(native_threads, (bool, np.bool_)) or not isinstance(native_threads, (int, np.integer)) or native_threads < 1:
        raise ValueError('native_threads must be a positive integer')
    global _RUNTIME_FILES, _RUNTIME_PACKAGE_FILES, _RUNTIME_PACKAGES, _RUNTIME_MODULES
    global _RUNTIME_DIGEST, _RUNTIME_NATIVE, _RUNTIME_ACCELERATOR, _RUNTIME_FILE_COUNT
    global _RUNTIME_CONTROLLER, _RUNTIME_MODULE_COUNT
    global _RUNTIME_COMMON_FILES, _RUNTIME_COMMON_DIGEST, _RUNTIME_COMMON_FILE_COUNT
    from ensemble_dwd._cache_identity import (
        _CacheIdentityError, _package_identity, _residual_observation, _same_residual_observation,
    )
    import scipy.linalg  # Load numerical dependencies before observing thread pools.
    deep = check_inventory or _RUNTIME_PACKAGE_FILES is None
    files, packages = ({} if deep else dict(_RUNTIME_PACKAGE_FILES)), {}
    module_guards = {}
    try:
        if _RUNTIME_NATIVE is None:
            np.dot(np.ones((2, 2)), np.ones((2, 2)))
            _RUNTIME_NATIVE, _RUNTIME_ACCELERATOR = _package_identity(include_observation=True)
        current = _residual_observation()
    except _CacheIdentityError as error:
        raise CheckpointError(str(error)) from error
    if not _same_residual_observation(current, _RUNTIME_ACCELERATOR):
        raise CheckpointError('Loaded accelerator availability or identity changed')
    for name, distribution in _runtime_package_names():
        module = importlib.import_module(name)
        origin = Path(module.__file__).absolute()
        root = origin.parent
        if _RUNTIME_PACKAGES is None:
            installed = _metadata_identity(distribution)
        else:
            if name not in _RUNTIME_PACKAGES:
                raise CheckpointError('An optional numerical backend activated after runtime initialization')
            installed = _RUNTIME_PACKAGES[name]['distribution_version']
        packages[name] = {'version': str(getattr(module, '__version__', installed)),
                          'distribution_version': installed, 'origin': str(origin)}
        module_guards[name] = (module, str(origin), packages[name]['version'])
        if deep:
            candidates = [origin] if not hasattr(module, '__path__') else _runtime_package_paths(root)
            for path in candidates:
                if '__pycache__' in path.parts:
                    continue
                info = _inventory_regular_stat(path)
                if info is None:
                    continue
                suffixes = ('.py', '.c', '.h', '.pyd', '.dll', '.so', '.dylib')
                if path.suffix.lower() in suffixes or '.so.' in path.name or (name == 'aocl_runtime' and path.suffix.lower() == '.json'):
                    path = path.absolute()
                    files[str(path)] = _file_hash_observed(path, info)
                    if name in ('dwd', 'ensemble_dwd', 'aocl_runtime'):
                        _RUNTIME_GUARDS.add(path)
    if _RUNTIME_PACKAGES is None:
        _RUNTIME_PACKAGES, _RUNTIME_MODULES = packages, module_guards
    elif packages != _RUNTIME_PACKAGES or module_guards != _RUNTIME_MODULES:
        raise CheckpointError('Loaded numerical package identity changed')
    if deep:
        if _RUNTIME_PACKAGE_FILES is not None and files != _RUNTIME_PACKAGE_FILES:
            raise CheckpointError('Numerical package inventory changed; restart before resuming')
        _RUNTIME_PACKAGE_FILES = dict(files)
    _loaded_source_guards()
    for path in _RUNTIME_GUARDS:
        _file_hash(path)
    # Native loads (including ctypes) need not change sys.modules. Discover
    # pools at every observation; shallow calls still reuse package inventories.
    common_files = dict(files)
    pools = _native_pool_fingerprint(files, native_threads=native_threads)
    for path in (Path(sys.executable), Path(__file__), Path(checkpoint_admission.__file__),
                 Path(checkpoint_frozen.__file__), Path(checkpoint_pipeline_cache.__file__),
                 Path(__file__).with_name('phase_threads.py'),
                 _preprocessing_source(), _selection_source(),
                 Path(inspect.getsourcefile(CandidateEvaluator))):
        name = str(path.absolute())
        files[name] = common_files[name] = _file_hash(path)
    for path in _RUNTIME_GUARDS:
        if path.name == 'METADATA':
            files[str(path)] = common_files[str(path)] = _file_hash(path)
    inventory = sorted(files)
    common_inventory = sorted(common_files)
    if _RUNTIME_FILES is None:
        canonical_files = {}
        canonical_stamps = {}
        canonical_common = {}
        for name, digest in files.items():
            canonical, stamp, verified = _runtime_artifact_identity(name)
            if verified != digest:
                raise CheckpointError('Runtime artifact inventory identity changed')
            if canonical in canonical_files and (canonical_files[canonical] != digest
                                                  or canonical_stamps[canonical] != stamp):
                raise CheckpointError('Conflicting canonical runtime inventory: ' + canonical)
            canonical_files[canonical], canonical_stamps[canonical] = digest, stamp
            if name in common_files:
                canonical_common[canonical] = digest
        _RUNTIME_FILES = inventory
        _RUNTIME_DIGEST = _digest(canonical_files)
        _RUNTIME_FILE_COUNT = len(canonical_files)
        _RUNTIME_COMMON_FILES = common_inventory
        _RUNTIME_COMMON_DIGEST = _digest(canonical_common)
        _RUNTIME_COMMON_FILE_COUNT = len(canonical_common)
    elif inventory != _RUNTIME_FILES or common_inventory != _RUNTIME_COMMON_FILES:
        raise CheckpointError('Loaded runtime inventory changed in this process; restart before resuming')
    emitted_packages = {name: {**record, 'origin': _runtime_artifact_identity(record['origin'])[0]}
                        for name, record in packages.items()}
    runtime = {'python': sys.version, 'implementation': platform.python_implementation(),
            'machine': platform.machine(), 'packages': emitted_packages, 'package_native': _RUNTIME_NATIVE,
            'sklearn_config': get_config(), 'numpy_error_modes': _checkpoint_error_modes(),
            'numpy_print_options': _checkpoint_print_options(),
            'files_sha256': _RUNTIME_DIGEST, 'file_count': _RUNTIME_FILE_COUNT,
            'native_pools': sorted(pools, key=lambda row: row['filepath']),
            'runtime_policy': _RUNTIME_ROLE_POLICY,
            'common_files_sha256': _RUNTIME_COMMON_DIGEST,
            'common_file_count': _RUNTIME_COMMON_FILE_COUNT}
    warning_policy = _warning_error_policy()
    if warning_policy is not None:
        runtime['warning_error_policy'] = warning_policy
    return runtime


def _runtime_fields(value):
    """Read only the closed runtime encoding; never decode estimator identities."""
    if (type(value) is not list or len(value) != 2 or value[0] != 'dict'
            or type(value[1]) is not list):
        raise CheckpointError('Malformed execution-role runtime identity')
    fields = {}
    for row in value[1]:
        if (type(row) is not list or len(row) != 2 or type(row[0]) is not str
                or row[0] in fields):
            raise CheckpointError('Malformed or duplicate runtime identity field')
        fields[row[0]] = row[1]
    return fields


def _role_runtime(value):
    fields = _runtime_fields(value)
    required = {'python', 'implementation', 'machine', 'packages', 'package_native', 'sklearn_config',
                'numpy_error_modes', 'numpy_print_options', 'files_sha256', 'file_count', 'native_pools', 'runtime_policy',
                'common_files_sha256', 'common_file_count'}
    if set(fields) - {'warning_error_policy'} != required or fields['runtime_policy'] != _stable(_RUNTIME_ROLE_POLICY):
        raise CheckpointError('Unsupported execution-role runtime policy')
    for name in ('files_sha256', 'common_files_sha256'):
        encoded = fields[name]
        if (type(encoded) is not list or len(encoded) != 2 or encoded[0] != 'str'
                or type(encoded[1]) is not str
                or re.fullmatch(r'[0-9a-f]{64}', encoded[1]) is None):
            raise CheckpointError('Malformed runtime artifact digest')
    for name in ('file_count', 'common_file_count'):
        encoded = fields[name]
        if (type(encoded) is not list or len(encoded) != 2 or encoded[0] != 'int'
                or type(encoded[1]) is not int or encoded[1] < 1):
            raise CheckpointError('Malformed runtime artifact count')
    if fields['common_file_count'][1] > fields['file_count'][1]:
        raise CheckpointError('Common runtime inventory exceeds full inventory')
    encoded_pools = fields['native_pools']
    if (type(encoded_pools) is not list or len(encoded_pools) != 2
            or encoded_pools[0] != 'list' or type(encoded_pools[1]) is not list):
        raise CheckpointError('Malformed runtime native-pool list')
    blas = False
    for row in encoded_pools[1]:
        pool = _runtime_fields(row)
        if not {'filepath', 'sha256', 'num_threads', 'user_api'}.issubset(pool):
            raise CheckpointError('Incomplete runtime native-pool identity')
        for name in ('filepath', 'sha256'):
            encoded = pool[name]
            if (type(encoded) is not list or len(encoded) != 2 or encoded[0] != 'str'
                    or type(encoded[1]) is not str or not encoded[1]):
                raise CheckpointError('Malformed native-pool artifact identity')
        if (not Path(pool['filepath'][1]).is_absolute()
                or re.fullmatch(r'[0-9a-f]{64}', pool['sha256'][1]) is None):
            raise CheckpointError('Malformed native-pool artifact path or digest')
        if pool['user_api'] not in (_stable('blas'), _stable('openmp')):
            raise CheckpointError('Unsupported native-pool API identity')
        count = pool['num_threads']
        if (type(count) is not list or len(count) != 2 or count[0] != 'int'
                or type(count[1]) is not int or count[1] != 1):
            raise CheckpointError('Execution-role runtime requires native threads equal to one')
        blas = blas or pool['user_api'] == _stable('blas')
    if not blas:
        raise CheckpointError('Loaded BLAS identity is unavailable')
    return fields


def _require_execution_compatible(execution, coordinator):
    """Admit only P-only pools; actual workers still require exact full W."""
    worker, parent = _role_runtime(execution), _role_runtime(coordinator)
    common = ('python', 'implementation', 'machine', 'packages', 'package_native', 'sklearn_config',
              'numpy_error_modes', 'numpy_print_options', 'warning_error_policy', 'runtime_policy',
              'common_files_sha256', 'common_file_count')
    changed = [name for name in common
               if _canonical(worker.get(name)) != _canonical(parent.get(name))]
    if changed:
        raise CheckpointError('Execution and coordinator common runtime differs: '
                              + ', '.join(changed[:4]))
    worker_pools = Counter(_canonical(row) for row in worker['native_pools'][1])
    parent_pools = Counter(_canonical(row) for row in parent['native_pools'][1])
    if worker_pools - parent_pools:
        raise CheckpointError('Execution native pools are not contained in coordinator runtime')
    worker_paths = {_runtime_fields(row)['filepath'][1] for row in worker['native_pools'][1]}
    parent_paths = {_runtime_fields(row)['filepath'][1] for row in parent['native_pools'][1]}
    worker_count, parent_count = worker['file_count'][1], parent['file_count'][1]
    if not worker_count <= parent_count <= worker_count + len(parent_paths - worker_paths):
        raise CheckpointError('Execution and coordinator artifact counts are inconsistent')
    # Exact common identity plus pool inclusion permits only additional files.
    # These are necessary aggregate joins, not reconstruction of a hidden map.
    if (worker_pools == parent_pools or worker_count == parent_count) and (
            worker['file_count'] != parent['file_count']
            or worker['files_sha256'] != parent['files_sha256']):
        raise CheckpointError('Execution and coordinator full artifact identities are inconsistent')


def _warning_error_policy():
    """Identify ordered filters that can turn a warning into a fit failure."""
    get_filters = getattr(warnings, '_get_filters', None)
    if get_filters is None and getattr(sys.flags, 'context_aware_warnings', False):
        raise CheckpointError('Checkpointed CV cannot identify context-local warning filters')
    filters = tuple(get_filters() if get_filters is not None else warnings.filters)
    default_error = warnings.defaultaction == 'error'
    if not default_error:
        # Rules below the last error rule can only select other reporting actions.
        end = next((i for i in range(len(filters), 0, -1) if filters[i - 1][0] == 'error'), 0)
        if not end:
            return None
        filters = filters[:end]

    def pattern_key(pattern):
        if pattern is None or type(pattern) is str:
            return pattern
        if type(pattern) is re.Pattern and type(pattern.pattern) is str:
            return [pattern.pattern, pattern.flags]
        raise CheckpointError('Checkpointed CV cannot identify a custom warning filter pattern')

    rules = []
    for action, message, category, module, line in filters:
        if type(category) is not type or not issubclass(category, Warning):
            raise CheckpointError('Checkpointed CV cannot identify a custom warning category')
        qualified = category.__qualname__
        owner = sys.modules.get(category.__module__)
        for name in qualified.split('.'):
            owner = vars(owner).get(name) if hasattr(owner, '__dict__') else None
        if owner is not category:
            raise CheckpointError('Checkpointed CV requires importable warning categories')
        rules.append([action == 'error', pattern_key(message), category.__module__, qualified,
                      pattern_key(module), line])
    return {'default_error': default_error, 'rules': rules}


def _checkpoint_print_options():
    # A request created during fit can display an array in a warning that
    # selects which inner fits fail. Read each process's effective options.
    options = np.get_printoptions()
    formatter = options.get('formatter')
    if (formatter is not None and not (type(formatter) is dict and
                                       all(type(key) is str and fn is None for key, fn in formatter.items()))
            or options.get('override_repr') is not None):
        raise CheckpointError('Checkpointed CV cannot identify custom NumPy diagnostic formatting. '
                              'Use checkpointing=False with an application formatter.')
    if formatter is not None:
        options['formatter'] = formatter.copy()
    # MaskedArray uses a separate NumPy setting for the text in missing cells.
    # A stock estimator created during fit can include masked priors in a warning.
    masked = np.ma.masked_print_option
    marker, enabled = masked.display(), masked.enabled()
    integer_flag = type(enabled) in (bool, int, np.bool_) or (
        isinstance(enabled, np.integer) and type(enabled) is enabled.dtype.type)
    if type(marker) not in (str, np.str_) or not integer_flag:
        raise CheckpointError('Checkpointed CV requires a string marker and a scalar flag for NumPy masked display')
    options['masked_display'] = [marker, enabled]
    # NumPy accepts infinite bounds to print the whole array or line. Encode
    # these display values without changing the finite estimator-parameter policy.
    for name in ('threshold', 'linewidth', 'edgeitems'):
        value = options[name]
        if type(value) is float:
            options[name] = ['float', value.hex()]
        elif isinstance(value, np.floating) and type(value) is value.dtype.type:
            options[name] = ['numpy_float', value.dtype.str, np.format_float_scientific(value, unique=True, trim='k')]
        else:
            options[name] = ['bound', value]
    return options


def _checkpoint_error_modes():
    # A custom estimator can inspect or activate even a currently idle handler.
    if np.geterrcall() is not None:
        raise CheckpointError('Checkpointed CV cannot replay a caller-installed NumPy error handler')
    return np.geterr()


def _fold_cpu_count():
    # Relative inner requests use joblib's own count. On Windows its
    # optional psutil provider can translate an OS error into AccessDenied.
    try:
        return cpu_count()
    except (OSError, getattr(sys.modules.get('psutil'), 'AccessDenied', PermissionError)):
        return None


def _stock_fold_threading():
    return BACKENDS.get('threading') is ThreadingBackend and _stock_pool_class(ThreadingBackend)


def _require_sequential_fold_backend(active=None):
    # Joblib can also select this backend inside a threaded pair.
    if not _stock_pool_class(SequentialBackend):
        raise CheckpointError('Checkpointed CV requires the standard sequential backend for inline fold work')
    if active is None:
        # With a stock resolver and shared-memory support, a fresh sequential
        # backend always wins. Completed replays need no backend setup here.
        if SequentialBackend.supports_sharedmem is True and named_kernel_worker_count_v1(2) is not None:
            return
        # Validate the same private fold scope on a new, partial or complete run.
        backend = SequentialBackend(nesting_level=1)
        with parallel_config(backend=backend, n_jobs=1):
            verified = _inline_kernel_dispatch(backend)
    else:
        verified = _inline_kernel_dispatch(active)
    if not verified:
        raise CheckpointError('Checkpointed CV could not verify sequential kernel dispatch')


def _threaded_fold_kernels(active=None):
    def known_widths():
        return (named_kernel_worker_count_v1(2) == 2
                and named_kernel_worker_count_v1(-1) is not None)

    if active is not None:
        return get_active_backend()[0] is active and known_widths()
    if known_widths():
        return True
    # The outer backend can differ from the private threaded fold. Checking
    # its actual named-kernel resolver starts no executor or worker.
    backend = ThreadingBackend(nesting_level=1)
    with parallel_config(backend=backend, n_jobs=1):
        return get_active_backend()[0] is backend and known_widths()


def _fold_joblib_policy():
    # Fresh joblib threads can start with NumPy's default error modes. Ordinary
    # sklearn kernels can use such threads even for a single fold.
    defaults = dict(divide='warn', over='warn', under='ignore', invalid='warn')
    _require_sequential_fold_backend()
    if np.geterr() != defaults:
        return {'backend': 'sequential'}
    backend, _ = get_active_backend()
    if (not _stock_fold_threading()
            or type(backend) not in (LokyBackend, MultiprocessingBackend, ThreadingBackend)
            or backend.nesting_level or backend.effective_n_jobs(2) == 1):
        return {'backend': 'sequential'}
    count = _fold_cpu_count()
    if count is None or not _threaded_fold_kernels():
        return {'backend': 'sequential'}
    policy = {'backend': 'threading', 'cpu_count': count}
    if count > 1:
        pair_cpus = available_worker_cpus()
        if pair_cpus != count:
            policy['pair_worker_cpus'] = pair_cpus
    return policy


def _check_fold_capacity(policy, *, backend=None):
    # Negative explicit requests such as n_jobs=-1 use this worker's CPU
    # count. Reused processes can have a different affinity or environment.
    _require_sequential_fold_backend(backend if policy['backend'] == 'sequential' else None)
    if policy['backend'] == 'threading':
        # sklearn's parallel pairwise kernels select "threading" by name.
        if not _stock_fold_threading():
            raise CheckpointError('Worker joblib threading backend differs from the frozen CV identity')
        if not _threaded_fold_kernels(backend):
            raise CheckpointError('Worker named-kernel dispatch differs from the frozen threaded CV identity')
        count = _fold_cpu_count()
        if count is None:
            raise CheckpointError('Worker joblib CPU count could not be verified')
        if count != policy['cpu_count']:
            raise CheckpointError('Worker joblib CPU count differs from the frozen CV identity')
        if count > 1 and available_worker_cpus() != policy.get('pair_worker_cpus', count):
            raise CheckpointError('Worker CPU budget for pair fitting differs from the frozen CV identity')


def _capture_worker_config():
    return (os.getpid(), threading.get_ident()), get_config(), _checkpoint_error_modes()


def _with_worker_config(function):
    @wraps(function)
    def run(*args, worker_config=None, **kwargs):
        # Even a worker that finds a completed fold can open a lock and read a receipt.
        require_checkpoint_numpy()
        # Serial dispatch (including a joblib fallback) runs in the caller's
        # own configuration. Keep its ordinary estimator side effects visible.
        if worker_config is None or worker_config[0] == (os.getpid(), threading.get_ident()):
            return function(*args, **kwargs)
        with config_context(**worker_config[1]), np.errstate(call=None, **worker_config[2]):
            return function(*args, **kwargs)
    return run


@_with_worker_config
def _execution_runtime_probe(estimator):
    # The real task payload has already deserialized/imported its estimator.
    # No fitting, prediction, scoring or random-state draws occur here.
    received = _received_parameters(estimator)
    checkpoint_admission.check_frozen_policy(received)
    _stable(received)
    with threadpool_limits(limits=1):
        return _stable(runtime_fingerprint())


def _execution_import_probe():
    # Resolving this module-qualified task imports the checkpoint module.
    # No estimator payload, runtime fingerprint or identity is created here.
    return None


def _probe_execution_runtime(estimator, *, jobs):
    if type(jobs) is not int or jobs <= 1:
        raise CheckpointError('A parallel execution probe requires jobs greater than one')
    with parallel_config(backend='loky', inner_max_num_threads=1), threadpool_limits(limits=1):
        result = Parallel(n_jobs=jobs, pre_dispatch=jobs, batch_size=1)(
            [delayed(_execution_runtime_probe)(estimator, worker_config=_capture_worker_config())]
            + [delayed(_execution_import_probe)() for _ in range(jobs - 1)])
    if len(result) != jobs or any(row is not None for row in result[1:]):
        raise CheckpointError('Invalid execution runtime probe result')
    return result[0]


def _saved_identity(path, *, schema=SCHEMA):
    """Authenticate a saved identity before extracting its execution runtime."""
    record = _read_json(path)
    if type(record) is not dict or set(record) != {'payload', 'sha256'}:
        raise CheckpointError('Malformed saved identity envelope')
    payload = record['payload']
    if (type(payload) is not dict or set(payload) != {'identity_sha256', 'identity'}
            or record['sha256'] != _digest(payload)):
        raise CheckpointError('Saved identity checksum or structure mismatch')
    identity = payload['identity']
    if (type(identity) is not dict or identity.get('schema') != schema
            or payload['identity_sha256'] != _digest(identity)):
        raise CheckpointError('Saved identity digest or schema mismatch')
    return identity, payload['identity_sha256']


def _training_labels(y):
    # The caller can reuse these observations for every subset and pair.
    labels = y if type(y) is np.ndarray else np.asarray(prepare_classification_target(y))
    return comparison_labels(labels)


def _row_diagnostics(rows, y=None):
    """Compact row identities, relative to this fitted model's training data."""
    rows = np.asarray(rows)
    if rows.ndim != 1 or rows.dtype.kind not in 'iu':
        return {'available': False}
    rows = rows.astype(np.int64, copy=False)
    result = {'size': len(rows), 'order_sha256': array_fingerprint(rows)['sha256'],
              'set_sha256': array_fingerprint(np.unique(rows))['sha256']}
    if y is not None:
        labels = _training_labels(y)
        if labels.ndim == 1 and np.all((rows >= 0) & (rows < len(labels))):
            classes, counts = np.unique(labels[rows], return_counts=True)
            result['class_counts'] = [{'label': json_safe(_label_value(label)), 'count': int(count)}
                                      for label, count in zip(classes, counts)]
    return result


_NO_FACT = object()
_INTEGER_FACTS = {id(int), *(id(np.dtype(code).type) for code in
                            np.typecodes['Integer'] + np.typecodes['UnsignedInteger'])}
_SCALAR_FACTS = _INTEGER_FACTS | {id(bool), id(float), id(str), *(id(np.dtype(code).type) for code in
                                   np.typecodes['Float'] + '?U')}
_DIAGNOSTIC_NAMES = ('n_iter_', 'total_iterations_', 'iterations_per_attempt_', 'converged_',
                     'criterion_reached_', 'objective_tolerance_met_', 'optimality_met_', 'fit_status_',
                     'stopping_reason_', 'termination_reason_', 'backend_', 'backend_used_',
                     'gradient_inf_norm_', 'rkhs_gradient_norm_', 'dual_gap_',
                     'equality_residual_', 'dual_equality_residual_', 'stationarity_residual_',
                     'returned_iteration_', 'support_counts_', 'n_support_', 'gamma_',
                     'cache_hit_', 'cache_status_', 'base_diagnostics_', 'final_objective_',
                     'stationarity_checked_', 'C_conversion_finite_', 'prediction_precision_')
_DIAGNOSTIC_STORAGE = frozenset((*_DIAGNOSTIC_NAMES, 'steps', '_n_support', 'diagnostics_', 'final_estimator_',
                                'estimators_', 'selected_indices_', 'subset_indices_'))


def _stored_fact(model, name, default=None):
    value = inspect.getattr_static(model, name, default)
    # A native Python slot can be read directly. Other descriptors may execute
    # user code on the very model that will make the held-out prediction.
    if type(value) is MemberDescriptorType:
        try:
            return value.__get__(model, type(model))
        except (AttributeError, TypeError):
            return default
    if inspect.getattr_static(type(value), '__get__', None) is not None:
        return default
    return value


def _stored_facts(model):
    """Read ordinary fields together, resolving slots and class declarations only when present."""
    kind = type(model)
    fields = {}
    declared = {}
    dictionary = None
    for base in reversed(type.__getattribute__(kind, '__mro__')):
        namespace = type.__getattribute__(base, '__dict__')
        for name in namespace.keys() & _DIAGNOSTIC_STORAGE:
            declared[name] = namespace[name]
        descriptor = namespace.get('__dict__')
        if ((type(descriptor) is GetSetDescriptorType or type(descriptor) is MemberDescriptorType)
                and descriptor.__name__ == '__dict__'
                and descriptor.__objclass__ is base):
            dictionary = descriptor
    if dictionary is not None:
        state = dictionary.__get__(model, kind)
        fields = {k: value for k, value in dict.items(state) if type(k) is str and k in _DIAGNOSTIC_STORAGE}
    # A data descriptor can hide a same-named instance field. Resolve the
    # current class declarations anew, including edits made after an earlier report.
    for name, member in declared.items():
        stored = _NO_FACT if type(member) is property else _stored_fact(model, name, _NO_FACT)
        if stored is _NO_FACT:
            fields.pop(name, None)
        else:
            fields[name] = stored
    return fields


def _copy_fact(value, *, solver=False, ancestors=()):
    """Detach plain diagnostic data before any JSON or solver reporting hooks run."""
    kind = type(value)
    if value is None or id(kind) in _SCALAR_FACTS:
        return value
    if id(value) in ancestors:
        return _NO_FACT
    if kind is dict:
        # Solver histories may contain large arrays. Its v1 projection reads
        # only nested mappings of scalars, so leave other values untouched.
        return {key: copied for key, item in value.items() if type(key) is str
                and (copied := _copy_fact(item, solver=solver, ancestors=(*ancestors, id(value)))) is not _NO_FACT}
    if solver:
        return _NO_FACT
    if kind is np.ndarray and value.dtype.kind in 'biufU':
        return value
    if kind is list or kind is tuple:
        items = [_copy_fact(item, ancestors=(*ancestors, id(value))) for item in value]
        if all(item is not _NO_FACT for item in items):
            return items
    return _NO_FACT


def _index_rows(value):
    if type(value) is np.ndarray:
        return value.ndim == 1 and value.dtype.kind in 'iu'
    return (type(value) is list or type(value) is tuple) and all(id(type(i)) in _INTEGER_FACTS for i in value)


def diagnostics(estimator, y=None, *, _ensemble_final=False, _parents=()):
    """Copy stored facts without evaluating optional properties on a fitted estimator."""
    if issubclass(type(estimator), CandidateEvaluator):
        estimator = _stored_fact(estimator, 'estimator_', _stored_fact(estimator, 'estimator'))
    if id(estimator) in _parents:
        return {}
    _parents = (*_parents, id(estimator))
    if issubclass(type(estimator), FrozenEstimator):
        # Its row indices belong to the earlier fit. Preserve the stored row
        # identities without indexing labels from this evaluation fold.
        # The owned checkpoint wrapper guards reads of its stored predictor.
        wrapped = (estimator.estimator if type(estimator) is checkpoint_frozen._CheckpointFrozen
                   else _stored_fact(estimator, 'estimator'))
        return diagnostics(wrapped, _ensemble_final=_ensemble_final, _parents=_parents)
    fields = _stored_facts(estimator)
    step = plain_final_step(fields.get('steps'))
    if step is not None:
        terminal, _ = pipeline_terminal(step[1])
        return diagnostics(terminal, y, _ensemble_final=_ensemble_final, _parents=_parents)
    result = {}
    if (type(estimator) is SVC or type(estimator) is NuSVC) and '_n_support' in fields:
        # Both stock classifiers expose their stored per-class counts via a property.
        fields['n_support_'] = fields['_n_support']
    for name in _DIAGNOSTIC_NAMES:
        if name not in fields:
            continue
        if _ensemble_final and name in ('termination_reason_', 'objective_tolerance_met_', 'optimality_met_'):
            raw = stored_stopping_value(estimator, name, _NO_FACT)
        else:
            raw = fields[name]
        raw = _copy_fact(raw)
        if raw is _NO_FACT:
            continue
        value = json_safe(raw)
        if len(_canonical(value)) <= 32768:
            result[name] = value
        elif name == 'base_diagnostics_' and type(estimator) is EnsembleKernelDWD:
            # Preserve compact stop counts when detailed solver records exceed the receipt limit.
            flags = _copy_fact(fields.get('converged_'))
            flags = None if flags is _NO_FACT else json_safe(flags)
            count = int(estimator.M)
            result['base_stationarity'] = base_stationarity(value, flags, count)
            iterations = fields.get('n_iter_')
            if 'n_iter_' not in result and _index_rows(iterations):
                # Both detailed records and the iteration vector exceeded the limit.
                # The last entry belongs to the separately recorded final learner.
                iterations = np.asarray(iterations)
                if iterations.shape == (count + 1,) and iterations.dtype.kind in 'iu':
                    result['base_iteration_cap'] = {
                        'max_iter': int(estimator.max_iter),
                        'reached': int(np.count_nonzero(iterations[:-1] >= estimator.max_iter))}
    if 'diagnostics_' in fields:
        solver = compact_solver_diagnostics_v1(_copy_fact(fields['diagnostics_'], solver=True))
        if solver:
            result['solver_diagnostics'] = solver
    final = fields.get('final_estimator_')
    children = fields.get('estimators_') if type(estimator) is OvOClassifier else None
    fitted_ovo = type(children) is list or type(children) is tuple
    subsets = fields.get('subset_indices_')
    has_subsets = (type(subsets) is list or type(subsets) is tuple) and all(map(_index_rows, subsets))
    selected = fields.get('selected_indices_')
    has_selected = _index_rows(selected)
    if y is not None and (fitted_ovo or has_subsets or has_selected):
        y = _training_labels(y)
    if has_subsets:
        result['subset_sizes'] = [len(rows) for rows in subsets]
        result['subset_rows'] = [_row_diagnostics(rows, y) for rows in subsets]
    if has_selected:
        result['selected_size'] = len(selected)
        result['selected_rows'] = _row_diagnostics(selected, y)
    if final is not None and final is not estimator:
        result['final_estimator'] = diagnostics(final, _ensemble_final=type(estimator) is EnsembleKernelDWD,
                                                _parents=_parents)
    if fitted_ovo:
        # Only OvO's fitted children represent class pairs. Binary ensembles
        # already summarize their base fits in base_diagnostics_.
        result['pairwise_estimators'] = []
        for pair, child in zip(estimator.pairs_, children, strict=True):
            pair_y = None
            if y is not None:
                first = _class_mask(y, pair[0])
                included = first | _class_mask(y, pair[1])
                pair_y = np.where(first[included], 1, -1)
            result['pairwise_estimators'].append(
                {'pair': json_safe(tuple(map(_label_value, pair))),
                 'diagnostics': diagnostics(child, pair_y, _parents=_parents)})
    return result


def _folds(folds, n_rows):
    result = []
    for train, validation in folds:
        pair = []
        for values in (train, validation):
            values = np.asarray(values)
            if (values.ndim != 1 or values.dtype.kind not in 'iu' or len(values) == 0
                    or np.any(values < 0) or np.any(values >= n_rows)
                    or len(np.unique(values)) != len(values)):
                raise ValueError('CV indices must be nonempty, unique integer rows inside the dataset')
            pair.append(values.astype(np.int64, copy=True))
        if np.intersect1d(*pair).size:
            raise ValueError('CV training and validation rows overlap')
        result.append(tuple(pair))
    if len(result) < 2:
        raise ValueError('At least two fixed folds are required')
    return result


def _unchanged_methods(estimator):
    cls = type(estimator)
    return (cls in _REUSE_METHODS
            and {name: value for name, value in vars(cls).items() if callable(value)} == _REUSE_METHODS[cls])


def _parameter_column(candidates, name):
    # Each candidate contributes one object, even when its parameter is a
    # sequence of column selectors or a multidimensional array.
    values = np.fromiter((params.get(name) for params in candidates), dtype=object, count=len(candidates))
    return np.ma.array(values, mask=[name not in params for params in candidates])


def _reuse_parameter_types(value):
    """Limit semantic reuse to the parameter types covered by its proof.

    NumPy scalars can multiply differently from Python floats. Array and custom
    parameter behavior is also outside this proof. Typed exact checkpoints do
    not by themselves establish equivalence between different ratio values.
    """
    if value is None or type(value) in (str, bool, int, float, type(Path())):
        return True
    if type(value) in _REUSE_METHODS:
        # Decline altered built-in methods before querying their parameters.
        if not _unchanged_methods(value):
            return False
        return _reuse_parameter_types(value.get_params(deep=False))
    if type(value) is dict:
        return all(type(key) is str and _reuse_parameter_types(item)
                   for key, item in value.items())
    if type(value) in (tuple, list):
        return all(_reuse_parameter_types(item) for item in value)
    return False


def _retention_identity(candidate_identity):
    """Return a normalized identity and the original built-in scalar ratio."""
    normalized = deepcopy(candidate_identity)
    node = normalized

    def parameters(item):
        if (type(item) is not list or len(item) != 3 or item[0] != 'estimator'
                or type(item[1]) is not dict or type(item[2]) is not list
                or len(item[2]) != 2 or item[2][0] != 'dict'
                or type(item[2][1]) is not list):
            raise CheckpointError('Unsupported estimator in equivalent-fold identity')
        result = {}
        for pair in item[2][1]:
            if (type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str
                    or pair[0] in result):
                raise CheckpointError('Malformed parameters in equivalent-fold identity')
            result[pair[0]] = pair[1]
        return result

    params = parameters(node)
    if node[1]['class'] == Pipeline.__module__ + '.' + Pipeline.__qualname__:
        steps = params['steps']
        if steps[0] not in ('list', 'tuple') or steps[1][-1][0] not in ('list', 'tuple'):
            raise CheckpointError('Unsupported pipeline steps in equivalent-fold identity')
        node = steps[1][-1][1][1]
        params = parameters(node)
    if node[1]['class'] == OvOClassifier.__module__ + '.' + OvOClassifier.__qualname__:
        node = params['estimator']
        params = parameters(node)
    if node[1]['class'] not in {cls.__module__ + '.' + cls.__qualname__
                               for cls in (EnsembleKernelDWD, EnsembleKernelSVM)}:
        raise CheckpointError('Unsupported estimator in equivalent-fold identity')
    encoded = params['sv_selection_ratio']
    if type(encoded) is not list or len(encoded) != 2:
        raise CheckpointError('Invalid retention ratio in equivalent-fold identity')
    if encoded[0] == 'float' and type(encoded[1]) is str:
        ratio = float.fromhex(encoded[1])
        if ratio.hex() != encoded[1]:
            raise CheckpointError('Noncanonical retention ratio in equivalent-fold identity')
    elif encoded[0] == 'int' and type(encoded[1]) is int:
        ratio = encoded[1]
    else:
        ratio = None
    if type(ratio) not in (float, int) or not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise CheckpointError('Invalid retention ratio in equivalent-fold identity')
    encoded[:] = _stable(0.0)
    return normalized, ratio


def _equivalence_key(proof, identity, fold):
    normalized, ratio = _retention_identity(proof['candidate_identity'])
    populations = proof['populations']
    counts = [int(item['n_train'] * ratio) for item in populations]
    if proof['policy'] != _EQUIVALENT_POLICY or counts != proof['retained_counts']:
        raise CheckpointError('Invalid equivalent-fold retained-count proof')
    return _digest({'identity': identity, 'fold': fold, 'policy': _EQUIVALENT_POLICY,
                    'estimator': normalized, 'populations': populations, 'retained_counts': counts})


def _fold_equivalence(candidate, identity, fold, y_train):
    """Conservative semantic identity; unsupported candidates still fit normally.

    Only supported built-in parameter types are eligible. Row-count
    normalization does not merge concrete parameter identities or extend
    this reuse proof to NumPy scalar parameters.
    """
    if not _reuse_parameter_types(candidate):
        return None
    model = candidate
    if type(model) is Pipeline:
        if (not _unchanged_methods(model) or len(model.steps) != 2
                or type(model.steps[0][1]) not in (StandardScaler, UnitPixelScaler)
                or not _unchanged_methods(model.steps[0][1])
                or not checkpoint_frozen.plain_pipeline_input(model)):
            return None
        try:
            model._validate_params()
            model._validate_steps()
            scaler = model.steps[0][1]
            if type(scaler) is UnitPixelScaler:
                scaler._validate_options()
            else:
                scaler._validate_params()
        except (TypeError, ValueError):
            return None
        model = model.steps[-1][1]
    is_ovo = type(model) is OvOClassifier
    if is_ovo:
        if not _unchanged_methods(model):
            return None
        try:
            model._validate_options()
        except (TypeError, ValueError):
            return None
        model = model.estimator
    if type(model) not in (EnsembleKernelDWD, EnsembleKernelSVM) or not _unchanged_methods(model):
        return None
    # Apply the estimator's own validation before granting any equivalence.
    try:
        model._validate_options()
    except (TypeError, ValueError):
        # Preserve the ordinary fit's validation and failure-recording path.
        return None
    if (type(model.sv_selection_ratio) not in (float, int)
            or type(model.random_state) is not int or callable(model.kernel)):
        return None
    def contains_callable(value):
        if callable(value):
            return True
        if isinstance(value, dict):
            return any(contains_callable(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return any(contains_callable(item) for item in value)
        return False
    if contains_callable(getattr(model, 'kernel_kws', None)):
        return None
    labels, sizes = np.unique(_training_labels(y_train), return_counts=True)
    if len(labels) < 2 or (not is_ovo and len(labels) != 2):
        return None
    if is_ovo:
        populations = [{'pair': json_safe([labels[first], labels[second]]),
                        'n_train': int(sizes[first] + sizes[second])}
                       for first in range(len(labels)) for second in range(first + 1, len(labels))]
    else:
        populations = [{'pair': json_safe(labels), 'n_train': len(y_train)}]
    proof = {'policy': _EQUIVALENT_POLICY, 'candidate_identity': _stable(candidate),
             'populations': populations,
             'retained_counts': [int(item['n_train'] * model.sv_selection_ratio) for item in populations]}
    proof['key'] = _equivalence_key(proof, identity, fold)
    return proof


def _fold_task(identity, candidate_identity, fold, frozen_parameters=None):
    fields = {'identity': identity, 'estimator': candidate_identity, 'fold': fold}
    if frozen_parameters is not None:
        fields['frozen_parameters'] = frozen_parameters
    return _digest(fields)


def _validate_equivalence(record, identity, task):
    proof = record.get('equivalent_fold')
    if proof is None:
        return None
    try:
        submitted = record['parameters'] if proof.get('binds_frozen_parameters') is True else None
        if (_equivalence_key(proof, identity, record['fold']) != proof['key']
                or _fold_task(identity, proof['candidate_identity'], record['fold'], submitted) != task):
            raise CheckpointError('Equivalent-fold proof does not match its task')
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
        raise CheckpointError('Malformed equivalent-fold proof') from error
    return proof


def _validate_accuracy_counts(record, validation_size=None):
    counts = record.get('accuracy_counts')
    if counts is not None:
        try:
            if (record['state'] != 'complete' or float(accuracy_fraction(counts)) != record['score']
                    or (validation_size is not None and counts['n_validation'] != validation_size)):
                raise ValueError('Count/score or validation-size mismatch')
        except (TypeError, ValueError) as error:
            raise CheckpointError('Invalid fold accuracy counts') from error


def _valid_fold(path, identity, task, *, parameters=None, fold=None, _allow_alias=True,
                validation_size=None, validation_sizes=None):
    record = _read_receipt(path, identity)
    if (record.get('schema') != SCHEMA or record.get('task_sha256') != task
            or record.get('state') not in ('complete', 'ineligible')):
        raise CheckpointError('Fold receipt does not identify a completed matching fit')
    if (parameters is not None
            and _canonical(record.get('parameters')) != _canonical(_stable(parameters))):
        raise CheckpointError('Fold receipt parameter mismatch')
    if fold is not None and (isinstance(record.get('fold'), bool) or record.get('fold') != fold):
        raise CheckpointError('Fold receipt index mismatch')
    for field in ('fit_time', 'score_time'):
        value = record.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise CheckpointError('Invalid fold timing')
    if record['state'] == 'complete':
        score = record.get('score')
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise CheckpointError('Invalid accuracy score in completed fold')
        if record.get('failure') is not None:
            raise CheckpointError('Successful fold cannot carry a fit failure')
    elif (record.get('score') is not None or record.get('failure', {}).get('category')
          not in ('ineligible_selection', 'ineligible_subset')):
        raise CheckpointError('Only a recorded expected ineligibility may omit a score')
    if validation_sizes is not None:
        index = record.get('fold')
        if type(index) is not int or not 0 <= index < len(validation_sizes):
            raise CheckpointError('Fold receipt index is outside the fixed folds')
        validation_size = validation_sizes[index]
    _validate_accuracy_counts(record, validation_size)
    if 'pair_recovery' in record:
        from pair_recovery import validate_summary
        validate_summary(record)
    proof = _validate_equivalence(record, identity, task)
    if 'equivalent_reuse' in record:
        if not _allow_alias or proof is None or record['state'] != 'complete':
            raise CheckpointError('Equivalent fold must point directly to a completed fitted source')
        _validate_alias(record, path, identity, validation_size=validation_size)
    return record


def _source_fold(folder, identity, source_task, key, *, validation_size=None):
    if not isinstance(source_task, str) or not re.fullmatch(r'[a-f0-9]{64}', source_task):
        raise CheckpointError('Invalid equivalent-fold source task')
    path = Path(folder) / 'folds' / (source_task + '.json')
    try:
        source = _valid_fold(path, identity, source_task, _allow_alias=False,
                             validation_size=validation_size)
    except CheckpointError as error:
        if isinstance(error.__cause__, FileNotFoundError):
            try:
                path.lstat()
            except FileNotFoundError:
                raise _MissingEquivalentSource(source_task) from error
        # A dangling link or an existing unreadable/corrupt receipt is not absent.
        raise
    if (source['state'] != 'complete' or source.get('equivalent_fold', {}).get('key') != key):
        raise CheckpointError('Equivalent-fold source is not a matching completed fit')
    return source


def _validate_alias(record, path, identity, *, validation_size=None):
    reuse = record['equivalent_reuse']
    try:
        try:
            source = _source_fold(Path(path).parent.parent, identity, reuse['source_task_sha256'],
                                  record['equivalent_fold']['key'], validation_size=validation_size)
        except _MissingEquivalentSource as error:
            error.alias, error.path, error.validation_size = record, Path(path), validation_size
            raise
        _validate_alias_source(record, source)
    except (KeyError, TypeError, ValueError) as error:
        raise CheckpointError('Malformed equivalent-fold alias') from error


def _validate_alias_source(record, source):
    """Check the complete source anchor without reading or changing any files."""
    reuse = record['equivalent_reuse']
    try:
        elapsed = reuse['reuse_seconds']
        if (reuse['policy'] != _EQUIVALENT_POLICY
                or reuse['source_task_sha256'] != source['task_sha256']
                or record['fold'] != source['fold']
                or record['equivalent_fold']['key'] != source['equivalent_fold']['key']
                or reuse['source_receipt_sha256'] != _digest(source)
                or reuse['source_parameters'] != source['parameters']
                or reuse['source_fit_time'] != source['fit_time']
                or reuse['source_score_time'] != source['score_time']
                or reuse['diagnostics_source_task_sha256'] != source['task_sha256']
                or record['score'] != source['score']
                or record.get('accuracy_counts') != source.get('accuracy_counts')
                or record.get('diagnostics') != source.get('diagnostics')
                or record['fit_time'] != 0.0 or record['score_time'] != 0.0
                or isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed) or elapsed < 0):
            raise CheckpointError('Equivalent-fold alias disagrees with its source')
    except (KeyError, TypeError, ValueError) as error:
        raise CheckpointError('Malformed equivalent-fold alias') from error


def _publish_restored_source(path, content, *, assert_owner):
    """Publish an owned complete copy atomically, never replacing a destination."""
    temporary = path.with_name('.source-restore-' + uuid.uuid4().hex + '.tmp')
    descriptor = None
    owned = False
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                             | getattr(os, 'O_BINARY', 0), 0o600)
        owned = True
        with os.fdopen(descriptor, 'wb') as stream:
            descriptor = None
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        assert_owner()
        # Same-directory hard-link publication is atomic and fails if any entry
        # already has the destination name. There is no replacing fallback.
        os.link(temporary, path)
    except OSError as error:
        raise CheckpointError('Cannot restore missing equivalent-fold source: ' + str(path)) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if owned:
            try:
                temporary.unlink()
            except OSError:
                # The scientific receipt, if linked, is already complete. An
                # auxiliary temporary-name cleanup must not undo publication.
                pass


def _restore_alias_sources(folder, identity, token, missing, alias_paths, validation_sizes):
    """Restore absent sources only from exact, independently validated attempt copies.

    Called by the coordinator after its existing fold-index scan. Validators
    remain read-only; healthy searches never inspect the auxiliary attempts.
    """
    folder = Path(folder)
    grouped = {}
    for error in missing:
        grouped.setdefault(error.task, []).append(error)

    def assert_owner():
        owner = _read_json(folder / 'owner.json')
        if owner.get('token') != token or owner.get('state') != 'active':
            raise CheckpointBusyError('The recovering coordinator no longer owns this run')

    def assert_absent(path):
        try:
            path.lstat()
        except FileNotFoundError:
            return
        raise CheckpointError('Equivalent-fold source appeared during recovery: ' + str(path))

    with ExitStack() as leases:
        for task in sorted(grouped):
            leases.enter_context(_Lease(folder / 'locks' / (task + '.lock')))
        assert_owner()
        expected, targets = {}, {}
        for task, aliases in grouped.items():
            targets[task] = folder / 'folds' / (task + '.json')
            assert_absent(targets[task])
            # Include aliases validated earlier in this same index scan, in
            # case their source disappeared only later. Read again only on the
            # recovery path; healthy searches keep just these existing names.
            captured = {error.path for error in aliases}
            for path in alias_paths.get(task, ()):
                if path in captured:
                    continue
                try:
                    _valid_fold(path, identity, path.stem, validation_sizes=validation_sizes)
                except _MissingEquivalentSource as error:
                    if error.task != task:
                        raise CheckpointError('Equivalent-fold alias source changed during recovery')
                    aliases.append(error)
                else:
                    raise CheckpointError('Equivalent-fold source appeared during recovery')
            for error in aliases:
                if _read_receipt(error.path, identity) != error.alias:
                    raise CheckpointError('Equivalent-fold alias changed during recovery')
                anchor = error.alias['equivalent_reuse'].get('source_receipt_sha256')
                if not isinstance(anchor, str) or not re.fullmatch(r'[a-f0-9]{64}', anchor):
                    raise CheckpointError('Invalid equivalent-fold source digest')
                if task in expected and expected[task] != anchor:
                    raise CheckpointError('Equivalent-fold aliases disagree on their source digest')
                expected[task] = anchor

        recovered = {}
        for path in sorted((folder / 'attempts').glob('*.json')):
            # Attempts are auxiliary and may contain unrelated failures or torn
            # records. None is authority without the alias's exact full digest.
            try:
                info = path.lstat()
                if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                        or getattr(info, 'st_file_attributes', 0) & 0x400):
                    continue
                record = _read_receipt(path, identity)
                task = record.get('task_sha256')
                if (not isinstance(task, str) or task not in expected
                        or _digest(record) != expected[task]
                        or not re.fullmatch(r'[a-f0-9]{32}', path.stem)
                        or record.get('attempt') != path.stem):
                    continue
                record = _valid_fold(path, identity, task, _allow_alias=False,
                                     fold=grouped[task][0].alias['fold'],
                                     validation_size=grouped[task][0].validation_size)
                if record['state'] != 'complete' or _digest(record) != expected[task]:
                    raise CheckpointError('Matching source attempt is not a complete original fit')
                for error in grouped[task]:
                    _validate_accuracy_counts(record, error.validation_size)
                    _validate_alias_source(error.alias, record)
                # Copy the producer's envelope bytes, preserving line endings.
                # Reparse this captured image so concurrent changes cannot swap
                # different bytes in after the preceding source validation.
                content = path.read_bytes()
                envelope = report_json_loads(content.decode('utf-8'), object_pairs_hook=_unique_object,
                    parse_constant=lambda value: (_ for _ in ()).throw(CheckpointError('Nonfinite JSON token')))
                if envelope != {'payload': record, 'sha256': expected[task]}:
                    raise CheckpointError('Matching source attempt changed during recovery')
                recovered[task] = (record, content)
            except (CheckpointError, OSError, ValueError, TypeError):
                # If the matching attempt itself is invalid, it cannot recover
                # the source. The missing-source refusal below remains strict.
                continue
        if set(recovered) != set(grouped):
            raise CheckpointError('Missing equivalent-fold source has no valid exact completed attempt copy')

        # Validate the whole recovery plan before publishing any missing source.
        assert_owner()
        for task, aliases in grouped.items():
            assert_absent(targets[task])
            for error in aliases:
                if _read_receipt(error.path, identity) != error.alias:
                    raise CheckpointError('Equivalent-fold alias changed before recovery publication')
        for task in sorted(recovered):
            assert_owner()
            _publish_restored_source(targets[task], recovered[task][1], assert_owner=assert_owner)
        return [recovered[task][0] for task in sorted(recovered)]


def _checked_worker_model(estimator, parameters, identity, task, fold):
    # A process reducer may lose a constructor setting on the fixed template.
    # Apply the grid row before checking, since an explicit setter can restore it.
    checkpoint_admission.check_frozen_policy(estimator, {key: [value] for key, value in parameters.items()})
    model = clone(estimator).set_params(**parameters)
    checkpoint_admission.check_frozen_policy(model)
    if _fold_task(identity, _stable(model), fold) != task:
        raise CheckpointError('Worker transport changed the configured candidate before fold execution. '
                              'Check named scoring rules on the worker and use a serializer that '
                              'preserves the configuration, or use jobs=1.')
    return model


@_with_worker_config
def _fit_fold(folder, identity, runtime, token, task, estimator, parameters, X, y,
              train, validation, fold, error_policy, failure_dir, *, equivalent_fold=None,
              pair_recovery=None, fold_joblib=None, check_transport=False):
    if isinstance(X, _FoldArray):
        X, y = X.as_input(), y.as_input()
    estimator, parameters = _received_parameters(estimator), _received_parameters(parameters)
    prepared = parameters if isinstance(parameters, _FrozenFold) else None
    model = None
    if prepared is not None:
        checkpoint_admission.check_frozen_policy(prepared.model)
        parameters = prepared.checked_parameters(identity, task, fold)
        model = prepared.model
    elif check_transport:
        model = _checked_worker_model(estimator, parameters, identity, task, fold)
    folder = Path(folder)
    with _Lease(folder / 'locks' / (task + '.lock')):
        owner = _read_json(folder / 'owner.json')
        if owner.get('token') != token or owner.get('state') != 'active':
            raise CheckpointBusyError('The dispatching coordinator no longer owns this run')
        context = None
        if pair_recovery is not None:
            from pair_recovery import FoldContext, cleanup_context
            context = FoldContext(folder, identity, runtime, token, task, parameters, fold,
                                  train, validation, X, y, pair_recovery)
            context.assert_owner()
        result_path = folder / 'folds' / (task + '.json')
        if result_path.exists():
            saved = _valid_fold(result_path, identity, task, parameters=parameters, fold=fold,
                                validation_size=len(validation))
            if context is not None:
                result = cleanup_context(context, already_validated=saved)
                saved = deepcopy(saved)
                saved['pair_recovery']['cleanup_status'] = result['status']
            return saved, True
        attempt = {'schema': SCHEMA, 'identity_sha256': identity, 'task_sha256': task,
                   'attempt': uuid.uuid4().hex, 'owner_token': token, 'pid': os.getpid(),
                   'fold': fold, 'parameters': _stable(parameters), 'state': 'running',
                   'started_at': _now()}
        if equivalent_fold is not None:
            attempt['equivalent_fold'] = equivalent_fold
        path = folder / 'attempts' / (attempt['attempt'] + '.json')
        _write_receipt(path, attempt)
        if context is not None:
            context.attempt = attempt
        fold_receipt_committed = False
        try:
            # Use the same implicit job count and nesting level in a serial
            # fold and an outer worker. Ordinary explicit child requests can
            # still use threads under the recorded threading backend.
            policy = fold_joblib if fold_joblib is not None else {'backend': 'sequential'}
            kind = ThreadingBackend if policy['backend'] == 'threading' else SequentialBackend
            backend = kind(nesting_level=1)
            with threadpool_limits(limits=1), parallel_config(backend=backend, n_jobs=1):
                _check_fold_capacity(policy, backend=backend)
                observed_runtime = _stable(runtime_fingerprint(check_inventory=False))
                if observed_runtime != runtime:
                    raise CheckpointError('Worker runtime differs from the frozen CV identity'
                                          + _runtime_mismatch_details(runtime, observed_runtime))
                if model is None:
                    model = clone(estimator).set_params(**parameters)
                _check_legacy_rng_fit(model)
                _check_pipeline_cache(model)
                if context is None:
                    evaluator = CandidateEvaluator(model, error_policy=error_policy, failure_dir=failure_dir)
                else:
                    from pair_recovery import FoldEvaluator
                    evaluator = FoldEvaluator(model, context, error_policy=error_policy, failure_dir=failure_dir)
                if prepared is not None and checkpoint_frozen.has_custom_frozen_clone(model):
                    try:
                        evaluator.estimator = checkpoint_frozen.checked_fit_clone(model)
                    except checkpoint_frozen.FrozenCheckpointError as exc:
                        raise CheckpointError(str(exc)) from exc
                    evaluator._use_checked_fit_clone = True
                # A grid can replace the estimator or change the first pipeline
                # step's input contract. Query the configured candidate once,
                # before fitting, for both the training and validation views.
                train_columns = None
                if get_tags(evaluator.estimator).input_tags.pairwise:
                    if X.shape[0] != X.shape[1]:
                        raise ValueError('A pairwise CV candidate requires a square training matrix.')
                    train_columns = train
                started = perf_counter()
                with (defer_fit_warning() as outcomes,
                      checkpoint_pipeline_cache.fit_context(evaluator, runtime) as fitted_inputs):
                    evaluator.fit(feature_view(X, train, columns=train_columns, for_estimator=True), y[train])
                fit_time = perf_counter() - started
                started = perf_counter()
                with checkpoint_pipeline_cache.scoring_context(fitted_inputs):
                    if prepared is not None and prepared.binds_frozen_parameters and evaluator.eligible_:
                        fitted_inputs.check_model(evaluator.estimator_)
                    score = eligible_accuracy(
                        evaluator, feature_view(X, validation, columns=train_columns, for_estimator=True), y[validation])
                score_time = perf_counter() - started
                if evaluator.eligible_:
                    if not math.isfinite(score):
                        raise FloatingPointError('An eligible fold returned a nonfinite score')
                    state, failure = 'complete', None
                else:
                    state, failure = 'ineligible', evaluator.failure_
                    if error_policy != 'nan' or failure['category'] not in ('ineligible_selection', 'ineligible_subset'):
                        raise CheckpointError('Unexpected ineligible result')
                # Check core package/native guards and newly loaded pools before committing.
                _check_fold_capacity(policy, backend=backend)
                observed_runtime = _stable(runtime_fingerprint(check_inventory=False))
                if observed_runtime != runtime:
                    raise CheckpointError('Worker runtime changed during the fit'
                                          + _runtime_mismatch_details(runtime, observed_runtime))
                record = {**attempt, 'state': state, 'completed_at': _now(),
                          'score': float(score) if state == 'complete' else None,
                          'fit_time': fit_time, 'score_time': score_time,
                          'accuracy_counts': deepcopy(getattr(evaluator, 'accuracy_counts_', None)),
                          'failure': failure, 'diagnostics': diagnostics(evaluator, y[train])}
                if any(outcomes):
                    record['diagnostics']['ensemble_solver_outcomes'] = {
                        'bases': dict(outcomes[0]), 'finals': dict(outcomes[1])}
                _validate_accuracy_counts(record, len(validation))
                if context is not None:
                    from pair_recovery import annotate_record, validate_summary
                    annotate_record(record, context)
                    validate_summary(record)
                    context.assert_owner()
                _write_receipt(result_path, record)
                fold_receipt_committed = True
                if context is None:
                    _write_receipt(path, record)
                else:
                    # Attempt/evidence records are auxiliary once the scientific
                    # fold is committed. Optional reporting cannot discard it.
                    try:
                        _write_receipt(path, record)
                    except Exception:
                        pass
                    result = cleanup_context(context, already_validated=record)
                    record = deepcopy(record)
                    record['pair_recovery']['cleanup_status'] = result['status']
                    context.write_evidence()
                return record, False
        except BaseException as error:
            failed = {**attempt, 'state': 'interrupted' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'failed',
                      'finished_at': _now(), 'failure': exception_details(error)}
            if context is not None:
                failed['fold_receipt_committed'] = fold_receipt_committed
                failed['pair_recovery'] = context.summary()
            write_failure_json(path, {'payload': failed, 'sha256': _digest(failed)}, replace=True)
            if context is not None:
                # Never replace the original numerical/interruption exception.
                try:
                    context.write_evidence()
                except Exception:
                    pass
            raise


def _reuse_fold(folder, identity, runtime, token, task, parameters, fold, proof, source_task,
                *, validation_size=None):
    started = perf_counter()
    folder = Path(folder)
    with _Lease(folder / 'locks' / (task + '.lock')), threadpool_limits(limits=1):
        owner = _read_json(folder / 'owner.json')
        if owner.get('token') != token or owner.get('state') != 'active':
            raise CheckpointBusyError('The dispatching coordinator no longer owns this run')
        observed_runtime = _stable(runtime_fingerprint(check_inventory=False))
        if observed_runtime != runtime:
            raise CheckpointError('Worker runtime differs from the frozen CV identity'
                                  + _runtime_mismatch_details(runtime, observed_runtime))
        path = folder / 'folds' / (task + '.json')
        if path.exists():
            return _valid_fold(path, identity, task, parameters=parameters, fold=fold,
                               validation_size=validation_size), True
        source = _source_fold(folder, identity, source_task, proof['key'], validation_size=validation_size)
        record = {'schema': SCHEMA, 'identity_sha256': identity, 'task_sha256': task,
                  'attempt': uuid.uuid4().hex, 'owner_token': token, 'pid': os.getpid(),
                  'fold': fold, 'parameters': _stable(parameters), 'state': 'complete',
                  'started_at': _now(), 'completed_at': _now(), 'failure': None,
                  'score': source['score'], 'fit_time': 0.0, 'score_time': 0.0,
                  'accuracy_counts': deepcopy(source.get('accuracy_counts')),
                  'diagnostics': deepcopy(source.get('diagnostics', {})), 'equivalent_fold': proof,
                  'equivalent_reuse': {
                      'policy': _EQUIVALENT_POLICY, 'source_task_sha256': source_task,
                      # This is the checksummed payload digest in the source envelope.
                      'source_receipt_sha256': _digest(source), 'source_parameters': source['parameters'],
                      'source_fit_time': source['fit_time'], 'source_score_time': source['score_time'],
                      'diagnostics_source_task_sha256': source_task, 'reuse_seconds': perf_counter() - started}}
        _validate_equivalence(record, identity, task)
        _validate_alias(record, path, identity, validation_size=validation_size)
        observed_runtime = _stable(runtime_fingerprint(check_inventory=False))
        if observed_runtime != runtime:
            raise CheckpointError('Worker runtime changed before equivalent-fold publication'
                                  + _runtime_mismatch_details(runtime, observed_runtime))
        # Include all verification before publication; the atomic write itself
        # remains part of the enclosing stage's wall time.
        record['equivalent_reuse']['reuse_seconds'] = perf_counter() - started
        _write_receipt(path, record)
        return record, False


@_with_worker_config
def _fit_fold_group(folder, identity, runtime, token, estimator, X, y, error_policy,
                    failure_dir, members, source_task=None, *, pair_recovery=None,
                    fold_joblib=None, check_transport=False):
    """Dispatch one representative, then commit aliases; never reuse failures."""
    if isinstance(X, _FoldArray):
        X, y = X.as_input(), y.as_input()
    estimator = _received_parameters(estimator)
    completed = []
    if pair_recovery is not None and source_task is None:
        # Scheduling hint only: fit_pipeline still validates every parent/pair
        # identity under its task lease before restoring any model. Keep the
        # caller's candidate indices, so tie order and candidate labels survive.
        members = sorted(members, key=lambda member: not
                         (folder / 'pair-stores' / member[2]).exists())
    for ci, fi, task, parameters, train, validation, proof in members:
        parameters = _received_parameters(parameters)
        if source_task is not None and proof is not None:
            if isinstance(parameters, _FrozenFold):
                checkpoint_admission.check_frozen_policy(parameters.model)
                parameters = parameters.checked_parameters(identity, task, fi)
            elif check_transport:
                _checked_worker_model(estimator, parameters, identity, task, fi)
            result = _reuse_fold(folder, identity, runtime, token, task, parameters, fi, proof, source_task,
                                 validation_size=len(validation))
        else:
            result = _fit_fold(folder, identity, runtime, token, task, estimator, parameters,
                               X, y, train, validation, fi, error_policy, failure_dir,
                               equivalent_fold=proof, pair_recovery=pair_recovery, fold_joblib=fold_joblib,
                               check_transport=check_transport)
            if proof is not None and result[0]['state'] == 'complete':
                source_task = task
        if pair_recovery is not None and 'equivalent_reuse' in result[0]:
            from pair_recovery import cleanup_saved_fold
            result = (cleanup_saved_fold(folder, identity, runtime, token, task, parameters, fi,
                       train, validation, X, y, pair_recovery), result[1])
        completed.append((ci, fi, result))
    return completed


class _EntryImportPreparation:
    """Overlap fixed import-only tasks; never qualify or serialize an estimator."""

    def __init__(self, manifest, *, jobs, resume):
        self.manifest, self.jobs, self.resume = manifest, jobs, resume
        self.enabled = False
        self.failure = None
        self.stack = self.pool = self.pending = None
        self.pool_enter_attempted = False

    def start(self):
        if self.jobs <= 1 or self.resume:
            return
        try:
            if self.manifest.exists():
                return
        except OSError:
            # This is only a routing hint. The original authoritative lookup
            # still follows the first parent fingerprint and observes errors.
            return
        except Exception as error:
            self.enabled = True
            self.failure = (error, error.__traceback__)
            return
        self.enabled = True
        try:
            self.stack = ExitStack()
            self.stack.enter_context(parallel_config(backend='loky', inner_max_num_threads=1))
            self.stack.enter_context(threadpool_limits(limits=1))
            self.pool = Parallel(n_jobs=self.jobs, pre_dispatch=self.jobs,
                                 batch_size=1, return_as='generator')
            # A failed __enter__ can still have partially initialized a backend.
            self.pool_enter_attempted = True
            self.pool.__enter__()
            self.pending = self.pool(
                [delayed(_execution_import_probe)() for _ in range(self.jobs - 1)])
        except Exception as error:
            # Retain the failure until the original parent/manifest checks have
            # had their precedence. No preparation or real task is retried.
            self.failure = (error, error.__traceback__)
            self.close(primary=error)
        except BaseException as error:
            self.close(primary=error)
            raise

    def probe(self, estimator):
        if not self.enabled:
            return _probe_execution_runtime(estimator, jobs=self.jobs)
        if self.failure is not None:
            error, traceback = self.failure
            raise error.with_traceback(traceback)
        imported = list(self.pending)
        self.pending = None
        if len(imported) != self.jobs - 1 or any(value is not None for value in imported):
            raise CheckpointError('Invalid entry import preparation result')
        # The caller has completed its first parent fingerprint and original
        # manifest validation. This is the only estimator-bearing submission.
        self.pending = self.pool([
            delayed(_execution_runtime_probe)(estimator, worker_config=_capture_worker_config())])
        result = list(self.pending)
        self.pending = None
        if len(result) != 1:
            raise CheckpointError('Invalid execution runtime probe result')
        return result[0]

    def close(self, *, primary=None):
        if primary is not None and self.failure is not None and self.failure[0] is not primary:
            try:
                secondary = self.failure[0]
                primary.add_note('Entry preparation also failed: ' + repr(secondary))
                for note in getattr(secondary, '__notes__', ()):
                    primary.add_note(note)
            except BaseException:
                pass
        pending, pool, stack = self.pending, self.pool, self.stack
        attempted = self.pool_enter_attempted
        self.pending = self.pool = self.stack = None
        self.pool_enter_attempted = False
        errors = []
        if pending is not None:
            try:
                pending.close()
            except BaseException as error:
                errors.append(('pending import/authority generator', error))
        if pool is not None and attempted:
            try:
                pool.__exit__(None, None, None)
            except BaseException as error:
                errors.append(('managed preparation pool', error))
        if stack is not None:
            try:
                stack.close()
            except BaseException as error:
                errors.append(('preparation configuration/limits', error))
        if errors:
            target = primary if primary is not None else errors[0][1]
            for where, error in errors:
                try:
                    target.add_note('Entry preparation cleanup failed at ' + where + ': ' + repr(error))
                except BaseException:
                    # Diagnostics must not replace the primary error.
                    pass
            if primary is None:
                raise target



class CheckpointedCV:
    """Context-managed, fixed-fold, accuracy-only whole-pipeline CV.

    Creating or resuming saved folds requires NumPy 2.1 or later.

    ``provenance`` must contain stable run settings, not timestamps or the
    subsequently returned ``identity``. ``resume=True`` permits only exact
    provenance/execution-runtime/data/fold matches. Common source/library
    identity remains exact; coordinator-only native pools are session provenance.
    New parallel runs establish one worker runtime before fitting. Resume uses
    that saved runtime and every actual worker checks it before and after work.
    Workers inherit the caller's scikit-learn configuration. Resume requires
    the same configuration and a checkpoint that recorded it.
    Estimator identities also include explicit local transformer output settings
    from ``set_output``, including those on nested pipeline steps.
    Supported scikit-learn FrozenEstimator inputs include the pretrained model
    in the checkpoint identity. Each fold uses a private copy of that snapshot.
    A custom step can receive independent numeric data from an admitted step.
    If an unverified component can access the frozen predictor, the search
    raises CheckpointError identifying the path. Use ordinary cross-validation
    for custom consumers that copy, calibrate, or serialize the predictor.
    Joblib defaults to one inner job during fold fitting and scoring. Explicit
    estimator job counts can use threads with default NumPy error modes.
    Nondefault modes, an enclosing sequential backend, or an already nested
    caller keep ordinary inner joblib work on the fold thread.
    Explicit random seeds are required whenever an estimator exposes a
    random_state parameter.

    Schema 2 preserves parameter types, including NumPy scalar types and
    list/tuple distinctions. Older checkpoint directories cannot be resumed;
    use a new run directory. Custom scalar/container subclasses and object,
    structured or metadata-bearing array parameters are unsupported here.
    Estimators with a custom sklearn clone must use independently owned
    array parameters, including in nested settings retained by that clone.

    ``reuse_equivalent_folds='auto'`` (the default) or True
    reuses successful folds for exact built-in
    ensembles with identical retained counts and all other inputs unchanged.
    Supported wrappers are the package's OvOClassifier and a two-step Pipeline
    containing exact StandardScaler or UnitPixelScaler followed by a supported classifier. Python
    float/int ratios and fixed integer seeds are required; unsupported cases
    retain ordinary fitting and validation. Explicit False disables reuse.

    ``new_folds`` counts newly committed candidate/fold receipts, including
    aliases. When enabled, ``executed_folds`` counts actual new fits and
    ``equivalent_reused_folds`` counts aliases in this result, including saved
    aliases. Aliases have zero fit/score time, separate reuse time, and explicit
    source fit/score timings and diagnostics provenance. Final refitting is
    outside this class and is unaffected.

    Explicit ``cv_seeds`` evaluates each candidate on the same ordered sampling
    seeds and folds. ``seed_parameter`` names the existing integer random_state
    parameter to vary. Seed scores are averaged within each fold, then across
    folds; any ineligible seed makes the candidate ineligible. Candidate grids
    cannot tune that seed or replace its containing estimator. The default
    ``cv_seeds=None`` keeps the ordinary single-seed behavior.

    A completed search's ``checkpoint_summary_['eligibility']`` counts distinct
    candidates and committed candidate/seed/fold outcomes. Duplicate candidate
    tasks within one search are rejected. A candidate contributes at most once
    to the excluded count and once to each observed cause across its cells.
    Single-seed summaries list each configured binary ensemble's sampling seed
    in candidate order. An entry is null when an ensemble seed is unavailable.

    In multi-seed results, ``seed_results_`` and its summary copy use explicitly
    labeled candidate/seed/fold axes and expose actual receipt task identities,
    timings and diagnostics. Fold counts in ``new_folds``, ``reused_folds`` and
    ``executed_folds`` count fold-seed evaluations; ``n_splits_`` still counts
    folds. Mean fit/score timings sum seed work within each fold before averaging
    across folds. ``wall_seconds`` measures the search's elapsed time, including
    aggregation, rather than summing parallel worker times.

    ``pair_recovery=True`` optionally restores completed binary pairs inside an
    unfinished multiclass fold. This requires a plain StandardScaler or UnitPixelScaler/OvO
    pipeline, one inner pair worker, exact KernGDWD or EnsembleKernelDWD, fixed
    integer seeds, named RBF and a positive numeric gamma for every candidate.
    It cannot combine multi-seed CV or ensemble caches. Equivalent-fold reuse
    preserves the representative's pair recovery and records aliases separately.
    ``pair_recovery_max_bytes`` limits committed pair payloads/manifests per
    fold; zero keeps fitting while saving no pairs. Trusted local checkpoints
    only: integrity checks do not make untrusted pickle loading safe. Pair work
    and restored historical fit times are reported separately. Pair recovery
    defaults to disabled and its size limit defaults to unlimited.
    """
    diagnostics = staticmethod(diagnostics)

    def __init__(self, run_dir, estimator, X, y, folds, *, jobs=1, error_policy='nan',
                 resume=False, provenance=None, reuse_equivalent_folds='auto',
                 cv_seeds=None, seed_parameter=None, pair_recovery=False,
                 pair_recovery_max_bytes=None):
        require_checkpoint_numpy()
        if isinstance(jobs, bool) or not isinstance(jobs, (int, np.integer)) or jobs < 1:
            raise ValueError('jobs must be a positive integer')
        if error_policy not in ('nan', 'raise'):
            raise ValueError('error_policy must be nan or raise')
        requested_reuse_mode = reuse_equivalent_folds
        if type(reuse_equivalent_folds) is str and reuse_equivalent_folds == 'auto':
            reuse_equivalent_folds = True
        self.requested_reuse_mode = requested_reuse_mode
        if type(reuse_equivalent_folds) is not bool:
            raise ValueError('reuse_equivalent_folds must be boolean or auto')
        if type(pair_recovery) is not bool:
            raise ValueError('pair_recovery must be boolean')
        if pair_recovery_max_bytes is not None and (
                type(pair_recovery_max_bytes) is not int or pair_recovery_max_bytes < 0):
            raise ValueError('pair_recovery_max_bytes must be a nonnegative integer or None')
        if not pair_recovery and pair_recovery_max_bytes is not None:
            raise ValueError('pair_recovery_max_bytes requires pair_recovery=True')
        self.pair_recovery, self.pair_recovery_max_bytes = pair_recovery, pair_recovery_max_bytes
        self._pair_recovery_config = None
        checkpoint_admission.check_frozen_policy(estimator)
        checkpoint_admission.check_guarded_provenance(estimator, provenance)
        if pair_recovery:
            from pair_recovery import normalize_config, validate_supported
            if cv_seeds is not None:
                raise ValueError('Pair recovery cannot combine multi-seed CV')
            validate_supported(estimator, require_numeric_gamma=False)
            self._pair_recovery_config = normalize_config(True, pair_recovery_max_bytes)
        self.folder = _io_path(Path(run_dir) / 'cv-checkpoints')
        # Caller-owned arrays and RNG objects may change after entering a context.
        # Own immutable data and a cloned estimator so saved identities stay true.
        check_parameter_transport(estimator)
        template = _snapshot_inputs(estimator)
        self._frozen_template = template is not estimator
        with checkpoint_frozen.candidate_clones():
            self.estimator = _clone_checkpoint_template(template)
        self._features = FeatureMatrix(X)
        values = self._features.values
        self.y = owned_data_array(preserve_text_sequence(checkpoint_input(y, 'training labels')))
        self.cv_seeds = validate_cv_seeds(cv_seeds)
        self.seed_parameter = seed_parameter
        if self.cv_seeds is None:
            if seed_parameter is not None:
                raise ValueError('seed_parameter requires explicit cv_seeds')
        else:
            _seed_ancestors(seed_parameter)
            parameters = self.estimator.get_params(deep=True)
            if seed_parameter not in parameters:
                raise ValueError('seed_parameter must name an existing random_state parameter')
            validate_seed(parameters[seed_parameter], name='estimator sampling seed')
        if values.ndim != 2 or self.y.ndim != 1 or len(values) != len(self.y) or values.dtype.hasobject or self.y.dtype.hasobject:
            raise ValueError('Checkpointed examples require dense numeric X and one-dimensional labels')
        if self.pair_recovery and (values.dtype.kind not in 'biuf'
                or self.y.dtype.kind not in 'biuf' or not np.isfinite(values).all()
                or not np.isfinite(self.y).all()):
            raise ValueError('Pair recovery requires dense finite numeric data and labels')
        self.y.setflags(write=False)
        self.folds = _folds(folds, len(self.y))
        self.jobs, self.error_policy = int(jobs), error_policy
        self.resume, self.provenance = bool(resume), {} if provenance is None else provenance
        self.reuse_equivalent_folds = reuse_equivalent_folds
        self.lease, self.token, self.identity = None, None, None

    @property
    def X(self):
        return self._features.as_input()

    def __enter__(self):
        # A restored session can enter on a different NumPy version than its constructor used.
        require_checkpoint_numpy()
        checkpoint_admission.check_frozen_policy(self.estimator)
        checkpoint_admission.check_guarded_provenance(self.estimator, self.provenance)
        self.folder.mkdir(parents=True, exist_ok=True)
        preparation = None
        # A failed contender must leave any active session on this object intact.
        self.lease = _Lease(self.folder / 'session.lock').__enter__()
        try:
            for name in ('folds', 'attempts', 'locks', 'artifacts', 'sessions'):
                (self.folder / name).mkdir(exist_ok=True)
            preparation = _EntryImportPreparation(self.folder / 'identity.json', jobs=self.jobs, resume=self.resume)
            preparation.start()
            with threadpool_limits(limits=1):
                self.runtime = _stable(runtime_fingerprint())
            manifest = self.folder / 'identity.json'
            saved_identity = None
            if manifest.exists():
                if not self.resume:
                    raise CheckpointError('Checkpoint already exists; explicitly request resume')
                saved_identity, _ = _saved_identity(manifest)
                self.execution_runtime = saved_identity.get('runtime')
            else:
                if self.resume:
                    raise CheckpointError('No checkpoint identity exists for this run')
                self.execution_runtime = (self.runtime if self.jobs == 1 else
                    preparation.probe(_worker_parameters(self.estimator)))
            _require_execution_compatible(self.execution_runtime, self.runtime)
            if self.jobs == 1 and _canonical(self.execution_runtime) != _canonical(self.runtime):
                raise CheckpointError('Serial execution runtime differs from the frozen CV identity')
            # Probe serialization/imports must not silently redefine this session.
            if saved_identity is None and self.jobs > 1:
                with threadpool_limits(limits=1):
                    if _canonical(_stable(runtime_fingerprint())) != _canonical(self.runtime):
                        raise CheckpointError('Coordinator runtime changed while establishing execution identity')
            preparation.close()
            preparation = None
            self.identity = {'schema': SCHEMA, 'data': data_fingerprint(self.X, self.y),
                             'folds': [{'train': array_fingerprint(t), 'validation': array_fingerprint(v)} for t, v in self.folds],
                             'estimator': _stable(self.estimator), 'error_policy': self.error_policy,
                             'frozen_policy': 'guarded-v1',
                             'scoring': 'accuracy', 'accuracy_aggregation': ACCURACY_AGGREGATION,
                             'native_threads': 1, 'fold_joblib': _fold_joblib_policy(),
                             'runtime': self.execution_runtime,
                             'provenance': _stable(self.provenance)}
            if self._frozen_template and (aliases := _frozen_alias_identity(self.estimator)):
                self.identity['frozen_alias_paths'] = aliases
            if self.pair_recovery:
                self.identity['pair_recovery'] = deepcopy(self._pair_recovery_config)
            if self.reuse_equivalent_folds:
                self.identity['equivalent_fold_policy'] = _EQUIVALENT_POLICY
                self.identity['equivalent_fold_mode'] = self.requested_reuse_mode
            if self.cv_seeds is not None:
                self.identity['seed_policy'] = self._seed_policy()
            self.identity_sha256 = _digest(self.identity)
            if saved_identity is not None:
                saved = _read_receipt(manifest, self.identity_sha256,
                                      expected_identity=self.identity)
                if _canonical(saved.get('identity')) != _canonical(self.identity):
                    raise CheckpointError(_run_identity_mismatch_message(manifest, saved, self.identity))
            else:
                _write_receipt(manifest, {'identity_sha256': self.identity_sha256, 'identity': self.identity})
            # Invalidate unstarted work from a dead parent before checking live workers.
            token = uuid.uuid4().hex
            self._runtime_session = {
                'identity_sha256': self.identity_sha256, 'owner_token': token,
                'policy': _RUNTIME_ROLE_POLICY, 'runtime': self.runtime,
                'execution_runtime_sha256': _digest(self.execution_runtime),
                'fold_joblib': dict(self.identity['fold_joblib']),
                'pid': os.getpid(), 'started_at': _now()}
            self._runtime_session_path = self.folder / 'sessions' / (token + '.json')
            if self._runtime_session_path.exists():
                raise CheckpointError('Coordinator session identifier already exists')
            _write_receipt(self._runtime_session_path, self._runtime_session)
            owner_path = self.folder / 'owner.json'
            try:
                write_json_atomic(owner_path, {'token': token, 'state': 'active',
                                  'pid': os.getpid(), 'started_at': _now()}, replace=True)
                self.token = token
            except BaseException:
                # An interrupted atomic write can have already published this token.
                try:
                    owner = _read_json(owner_path)
                except BaseException:
                    # A failed recovery read must preserve the publication error.
                    owner = None
                if isinstance(owner, dict) and owner.get('token') == token and owner.get('state') == 'active':
                    self.token = token
                raise
            for path in (self.folder / 'locks').glob('*.lock'):
                with _Lease(path):
                    pass
            return self
        except BaseException as error:
            try:
                if preparation is not None:
                    preparation.close(primary=error)
            finally:
                self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *args):
        lease = self.lease
        if lease is None:
            return
        try:
            if self.token is not None:
                write_failure_json(self.folder / 'owner.json', {'token': self.token, 'state': 'inactive',
                                   'pid': os.getpid(), 'finished_at': _now()}, replace=True)
        finally:
            self.token = None
            self.lease = None
            lease.__exit__(*args)

    def _active(self):
        if self.lease is None or self.identity is None or self.token is None:
            raise CheckpointError('Use CheckpointedCV inside its context manager')

    def write_artifact(self, name, payload):
        self._active()
        self._check_runtime()
        path = self._artifact_path(name)
        _write_receipt(path, {'identity_sha256': self.identity_sha256, 'artifact': name,
                             'value': json_safe(payload)})
        return path

    def read_artifact(self, name):
        self._active()
        self._check_runtime()
        path = self._artifact_path(name)
        if not path.exists():
            return None
        payload = _read_receipt(path, self.identity_sha256)
        if payload.get('artifact') != name:
            raise CheckpointError('Artifact name mismatch')
        return payload['value']

    def _artifact_path(self, name):
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
            raise ValueError('Artifact names must be simple filenames')
        return self.folder / 'artifacts' / (name + '.json')

    def _check_runtime(self):
        if (_canonical(self.execution_runtime) != _canonical(self.identity.get('runtime'))
                or _digest(self.execution_runtime) != self._runtime_session['execution_runtime_sha256']
                or self.identity.get('fold_joblib') != self._runtime_session['fold_joblib']
                or self.token != self._runtime_session['owner_token']
                or _canonical(self.runtime) != _canonical(self._runtime_session['runtime'])
                or _canonical(_read_receipt(self._runtime_session_path, self.identity_sha256))
                   != _canonical(self._runtime_session)):
            raise CheckpointError('Coordinator session or execution runtime identity changed')
        frozen = self.identity.get('pair_recovery')
        if (self.pair_recovery is not (frozen is not None)
                or (frozen is not None and self.pair_recovery_max_bytes != frozen['max_bytes'])
                or self._pair_recovery_config != frozen):
            raise CheckpointError('Pair-recovery configuration changed during this run')
        if frozen is not None:
            from pair_recovery import check_source_hashes
            check_source_hashes(frozen)
        with threadpool_limits(limits=1):
            observed_runtime = _stable(runtime_fingerprint())
            if observed_runtime != self.runtime:
                raise CheckpointError('Coordinator runtime changed during this run'
                                      + _runtime_mismatch_details(self.runtime, observed_runtime))

    def check_runtime(self):
        """Verify full frozen provenance, including immediately after final refit."""
        self._active()
        self._check_runtime()

    def search(self, candidate_grid, *, stage='cv'):
        call_started = perf_counter()
        self._active()
        checkpoint_admission.check_frozen_policy(self.estimator, candidate_grid)
        checkpoint_admission.check_guarded_provenance(self.estimator, self.provenance, grid=candidate_grid)
        if self.cv_seeds is not None or (self.identity is not None and 'seed_policy' in self.identity):
            if self.identity.get('seed_policy') != self._seed_policy():
                raise CheckpointError('Sampling-seed policy changed during this run')
        if self.cv_seeds is None:
            search = self._search_single_seed(candidate_grid, stage=stage)
            if search.work_summary_ is not None:
                search.work_summary_['search_call_wall_seconds'] = perf_counter() - call_started
                search.work_summary_['search_call_count'] = 1
            return search
        started = perf_counter()
        candidates = _checkpoint_candidates(candidate_grid)
        owned_candidates = _snapshot_inputs(candidates)
        isolate_search = self._frozen_template or owned_candidates is not candidates
        expanded, profiles = [], []
        frozen_sources = [] if isolate_search else None
        frozen_keys = []
        _, terminal_path, _ = ensemble_parameter_path(self.estimator)
        other_parameter = self.seed_parameter.split('__') != [*terminal_path, 'random_state']
        terminal_seeds = []
        ancestors = _seed_ancestors(self.seed_parameter)
        for parameters, owned in zip(candidates, owned_candidates):
            validate_seed_parameters(parameters, self.seed_parameter)
            with checkpoint_frozen.candidate_clones():
                candidate = clone(self.estimator)
                original = candidate.get_params(deep=True)
                with _setter_parameters(parameters, owned, self._frozen_template, isolate_search) as setters:
                    candidate = _apply_candidate_parameters(candidate, setters,
                                                            frozen=self._frozen_template or owned is not parameters)
            profiles.append(dwd_stopping_profile(candidate, seeds=self.cv_seeds, seed_parameter=self.seed_parameter))
            if other_parameter:
                terminal_seeds.append(self._report_seed(candidate, profiles[-1]))
            changed = candidate.get_params(deep=True)
            if (any(changed.get(path) is not original[path] for path in ancestors)
                    or self.seed_parameter not in changed
                    or changed[self.seed_parameter] != original[self.seed_parameter]):
                raise ValueError('Multi-seed CV cannot replace the sampling-seed path')
            if frozen_sources is not None:
                source = (_frozen_submission(candidate, owned)
                          if self._frozen_template or owned is not parameters else None)
                frozen_sources.append(source)
                frozen_keys.append(_frozen_candidate_sha256(candidate, source))
            for seed in self.cv_seeds:
                expanded.append({name: [value] for name, value in
                                 {**parameters, self.seed_parameter: seed}.items()})
        source_options = {'_seed_sources': frozen_sources} if frozen_sources is not None else {}
        raw = self._search_single_seed(expanded, stage=stage, _include_records=True, **source_options)
        search = self._aggregate_seeds(candidates, raw, started)
        search.frozen_candidate_sha256_ = tuple(frozen_keys) if frozen_sources is not None else (None,) * len(candidates)
        if other_parameter:
            search.checkpoint_summary_['candidate_sampling_seeds'] = terminal_seeds
        if any(profiles):
            self._stationarity_results(search.cv_results_, profiles, raw._fold_records_, self.cv_seeds)
        if search.work_summary_ is not None:
            search.work_summary_['search_call_wall_seconds'] = perf_counter() - call_started
            search.work_summary_['search_call_count'] = 1
        return search

    def _seed_policy(self):
        if self.cv_seeds is None:
            return None
        return {'seeds': list(self.cv_seeds), 'seed_parameter': self.seed_parameter,
                'aggregation_policy': _SEED_AGGREGATION_POLICY}

    def _stationarity_results(self, results, profiles, records, seeds):
        pairs_per_fold = []
        if any(profile and profile['ovo'] for profile in profiles):
            for train, _ in self.folds:
                classes = len(training_classes(self.y[train]))
                pairs_per_fold.append(classes * (classes - 1) // 2)
        coverage = []
        for index, profile in enumerate(profiles):
            if profile is None:
                coverage.append(None)
                continue
            draws = [profile['seed']] if seeds is None else seeds
            evaluations = ((seed, fold, records[index * len(draws) + si, fold])
                           for si, seed in enumerate(draws) for fold in range(len(self.folds)))
            coverage.append(candidate_stationarity(profile, pairs_per_fold, evaluations))
        results['stationarity'] = coverage

    @staticmethod
    def _report_eligibility(summary, records, candidate_count, seed_count):
        try:
            summary['eligibility'] = summarize_eligibility(
                records, candidate_count=candidate_count, seed_count=seed_count)
        except Exception as error:
            # Scores and ranks come from the validated receipts. A missing
            # optional summary must not discard that completed stage.
            summary['eligibility'] = None
            summary['eligibility_error'] = type(error).__name__

    @staticmethod
    def _report_seed(candidate, profile):
        try:
            return ensemble_sampling_seed(candidate, stopping_profile=profile)
        except Exception as error:
            return {'reporting_status': 'unavailable', 'error_type': type(error).__name__}

    def _aggregate_seeds(self, candidates, raw, started):
        n_candidates, n_seeds, n_folds = len(candidates), len(self.cv_seeds), len(self.folds)
        records = raw._fold_records_

        def rows(function):
            return [[[function(*records[ci * n_seeds + si, fi]) for fi in range(n_folds)]
                     for si in range(n_seeds)] for ci in range(n_candidates)]

        details = {'axes': ['candidate', 'seed', 'fold'], 'candidate_params': candidates,
                   **self._seed_policy(),
                   'scores': np.asarray(rows(lambda row, reused:
                       np.nan if row['state'] == 'ineligible' else row['score'])),
                   'fit_times': np.asarray(rows(lambda row, reused: row['fit_time'])),
                   'score_times': np.asarray(rows(lambda row, reused: row['score_time'])),
                   'states': rows(lambda row, reused: row['state']),
                   'diagnostics': rows(lambda row, reused: row.get('diagnostics', {})),
                   'accuracy_counts': rows(lambda row, reused: row.get('accuracy_counts')),
                   'receipt_task_sha256': rows(lambda row, reused: row['task_sha256']),
                   'receipt_parameters': rows(lambda row, reused: row['parameters']),
                   'reused': rows(lambda row, reused: bool(reused)),
                   'equivalent_reuse': rows(lambda row, reused: row.get('equivalent_reuse'))}
        results = {'params': [{'estimator__' + key: value for key, value in params.items()}
                              for params in candidates]}
        # Every requested seed must succeed in every fold. No nanmean or
        # selection of a favorable seed is used to make a candidate eligible.
        scores = np.mean(details['scores'], axis=1)
        for fi in range(n_folds):
            results[f'split{fi}_test_score'] = scores[:, fi]
        results['mean_test_score'], results['std_test_score'] = np.mean(scores, axis=1), np.std(scores, axis=1)
        apply_accuracy_evidence(results, [accuracy_evidence(counts) for counts in details['accuracy_counts']])
        # Sum fit work across seeds within a fold. These receipt timings are
        # not the elapsed time of parallel dispatch; wall_seconds reports that.
        for field in ('fit_time', 'score_time'):
            times = np.sum(details[field + 's'], axis=1)
            results['mean_' + field], results['std_' + field] = np.mean(times, axis=1), np.std(times, axis=1)
        means = results['mean_test_score']
        valid = np.isfinite(means)
        results['rank_test_score'] = score_ranks(results)
        for name in sorted(set().union(*(params.keys() for params in candidates))):
            results['param_estimator__' + name] = _parameter_column(candidates, name)
        counts = []
        for si, seed in enumerate(self.cv_seeds):
            selected = [records[ci * n_seeds + si, fi] for ci in range(n_candidates) for fi in range(n_folds)]
            counts.append({'seed': seed, 'evaluation_count': len(selected),
                           'reused_folds': sum(bool(reused) for _, reused in selected),
                           'new_folds': sum(not reused for _, reused in selected),
                           'executed_folds': sum(not reused and 'equivalent_reuse' not in row for row, reused in selected),
                           'equivalent_reused_folds': sum('equivalent_reuse' in row for row, _ in selected)})
        summary = dict(raw.checkpoint_summary_)
        self._report_eligibility(summary, records, n_candidates, n_seeds)
        summary.update(candidate_count=n_candidates, seed_count=n_seeds,
                       evaluation_count=n_candidates * n_seeds * n_folds,
                       seed_policy=self._seed_policy(), seed_counts=counts,
                       axes=details['axes'], diagnostics=details['diagnostics'],
                       seed_results=details, wall_seconds=perf_counter() - started,
                       timing_policy='sum-seed-times-within-fold-v1',
                       executed_folds=sum(item['executed_folds'] for item in counts))
        if self.reuse_equivalent_folds:
            summary['equivalent_reuse'] = details['equivalent_reuse']
        search = SimpleNamespace(cv_results_=results, n_splits_=n_folds,
                                 checkpoint_summary_=summary, seed_results_=details,
                                 work_summary_=raw.work_summary_)
        if np.any(valid):
            index = int(max(np.flatnonzero(valid), key=lambda i: score_value(results, i)))
            search.best_index_, search.best_params_, search.best_score_ = index, results['params'][index], float(means[index])
        return search

    def _search_single_seed(self, candidate_grid, *, stage='cv', _include_records=False, _seed_sources=None):
        self._active()
        X = self.X
        self._check_runtime()
        if _fold_joblib_policy() != self.identity['fold_joblib']:
            raise CheckpointError('Fold joblib policy changed during this run')
        candidates = _checkpoint_candidates(candidate_grid)
        # A grid can offer the same pretrained model in many parameter combinations.
        # Capture each distinct input once at the start of this search call.
        owned_candidates = _snapshot_inputs(candidates) if _seed_sources is None else candidates
        isolate_search = self._frozen_template or owned_candidates is not candidates or _seed_sources is not None
        sources, restored_sources = {}, []
        if self.reuse_equivalent_folds:
            # Receipts are the index: a representative committed before a parent
            # crash is immediately discoverable, with no separate index to repair.
            missing, alias_paths = [], {}
            for path in sorted((self.folder / 'folds').glob('*.json')):
                try:
                    saved = _valid_fold(path, self.identity_sha256, path.stem,
                                        validation_sizes=[len(v) for _, v in self.folds])
                except _MissingEquivalentSource as error:
                    missing.append(error)
                    continue
                if (saved['state'] == 'complete' and saved.get('equivalent_fold') is not None
                        and 'equivalent_reuse' not in saved):
                    sources.setdefault(saved['equivalent_fold']['key'], saved['task_sha256'])
                if 'equivalent_reuse' in saved:
                    alias_paths.setdefault(saved['equivalent_reuse']['source_task_sha256'], []).append(path)
            if missing:
                restored_sources = _restore_alias_sources(self.folder, self.identity_sha256, self.token,
                    missing, alias_paths, [len(v) for _, v in self.folds])
                for saved in restored_sources:
                    sources.setdefault(saved['equivalent_fold']['key'], saved['task_sha256'])
        work, records, seen, profiles, sampling_seeds = [], {}, set(), [], []
        frozen_keys = []
        for candidate_index, parameters in enumerate(candidates):
            # Validate changed estimator parameters, including any newly unseeded setting.
            source = None if _seed_sources is None else _seed_sources[candidate_index // len(self.cv_seeds)]
            if source is not None:
                # Bind every draw to the frozen predictor captured before seed
                # expansion, even when the caller later refits a shared input.
                seed = parameters[self.seed_parameter]
                with checkpoint_frozen.candidate_clones():
                    candidate = clone(source.model)
                candidate = _apply_candidate_parameters(candidate, {self.seed_parameter: seed}, frozen=True)
                receipt = {name: seed if name == self.seed_parameter else source.parameters[name] for name in parameters}
                submitted = _FrozenFold(candidate, receipt)
            else:
                candidate, submitted = _configured_candidate(self.estimator, parameters, self._frozen_template,
                                                              owned=owned_candidates[candidate_index],
                                                              isolate_search=isolate_search)
            receipt_params = submitted.parameters if isinstance(submitted, _FrozenFold) else parameters
            if isolate_search:
                checkpoint_admission.check_frozen_policy(candidate)
            if not _include_records:
                profile = dwd_stopping_profile(candidate)
                profiles.append(profile)
                sampling_seeds.append(self._report_seed(candidate, profile))
            candidate_identity = _stable(candidate)
            frozen_parameters = submitted.frozen_parameter_identity() if isinstance(submitted, _FrozenFold) else None
            _check_legacy_rng_fit(candidate)
            _check_pipeline_cache(candidate)
            if not _include_records:
                frozen_keys.append(_frozen_candidate_sha256(candidate, submitted,
                                   identities=[candidate_identity, frozen_parameters]))
            if self.pair_recovery:
                from pair_recovery import validate_supported
                validate_supported(candidate)
            worker_submission = None
            for fold, (train, validation) in enumerate(self.folds):
                proof = (_fold_equivalence(candidate, self.identity_sha256, fold, self.y[train])
                         if self.reuse_equivalent_folds else None)
                if proof is not None and frozen_parameters is not None:
                    proof['binds_frozen_parameters'] = True
                task = _fold_task(self.identity_sha256, candidate_identity, fold, frozen_parameters)
                if task in seen:
                    raise ValueError('Duplicate candidate/fold in one checkpointed search')
                seen.add(task)
                result_path = self.folder / 'folds' / (task + '.json')
                if result_path.exists():
                    saved = _valid_fold(result_path, self.identity_sha256, task, parameters=receipt_params, fold=fold,
                                        validation_size=len(validation))
                    if self.reuse_equivalent_folds and saved.get('equivalent_fold') != proof:
                        raise CheckpointError('Saved equivalent-fold eligibility or identity changed')
                    if self.pair_recovery:
                        from pair_recovery import cleanup_saved_fold
                        saved = cleanup_saved_fold(self.folder, self.identity_sha256, self.execution_runtime,
                            self.token, task, receipt_params, fold, train, validation, X, self.y,
                            self._pair_recovery_config)
                    records[candidate_index, fold] = (saved, True)
                else:
                    if worker_submission is None:
                        worker_submission = _worker_parameters(submitted) if self.jobs > 1 else submitted
                    work.append((candidate_index, fold, task, worker_submission, train, validation, proof))
        started = perf_counter()
        if work:
            # Workers commit each result before returning; bounded dispatch never queues an unbounded grid.
            fold_options = dict(pair_recovery=self._pair_recovery_config,
                                fold_joblib=self.identity['fold_joblib'])
            fold_X, fold_y = X, self.y
            fold_estimator = self.estimator
            if self.jobs > 1:
                fold_options['check_transport'] = True
                fold_estimator = _worker_parameters(self.estimator)
                fold_X = _FoldArray(np.asarray(X), self._features.names)
                fold_y = _FoldArray(self.y)
            with parallel_config(backend='loky', inner_max_num_threads=1), threadpool_limits(limits=1):
                # Joblib may advance these generators from a dispatch callback thread.
                worker_config = _capture_worker_config() if self.jobs > 1 else None
                if self.reuse_equivalent_folds:
                    groups = {}
                    for member in work:
                        proof = member[-1]
                        key = proof['key'] if proof is not None else member[2]
                        groups.setdefault(key, []).append(member)
                    arguments = (self.folder, self.identity_sha256, self.execution_runtime, self.token,
                                 fold_estimator, fold_X, fold_y, self.error_policy,
                                 str(self.folder.parent / 'failures'))
                    if self.jobs == 1:
                        for key, members in groups.items():
                            for ci, fi, result in _fit_fold_group(*arguments, members, sources.get(key), **fold_options):
                                records[ci, fi] = result
                    else:
                        completed = Parallel(n_jobs=self.jobs, pre_dispatch=self.jobs, batch_size=1)(
                            delayed(_fit_fold_group)(*arguments, members, sources.get(key),
                                worker_config=worker_config, **fold_options)
                            for key, members in groups.items())
                        for group in completed:
                            for ci, fi, result in group:
                                records[ci, fi] = result
                elif self.jobs == 1:
                    for ci, fi, task, params, train, validation, _ in work:
                        records[ci, fi] = _fit_fold(self.folder, self.identity_sha256, self.execution_runtime, self.token,
                            task, self.estimator, params, X, self.y, train, validation, fi,
                            self.error_policy, str(self.folder.parent / 'failures'),
                            **fold_options)
                else:
                    completed = Parallel(n_jobs=self.jobs, pre_dispatch=self.jobs, batch_size=1)(
                        delayed(_fit_fold)(self.folder, self.identity_sha256, self.execution_runtime, self.token,
                            task, fold_estimator, params, fold_X, fold_y, train, validation, fi,
                            self.error_policy, str(self.folder.parent / 'failures'),
                            worker_config=worker_config, **fold_options)
                        for ci, fi, task, params, train, validation, _ in work)
                    for (ci, fi, *_), result in zip(work, completed):
                        records[ci, fi] = result
        self._check_runtime()
        n_candidates, n_folds = len(candidates), len(self.folds)
        results = {'params': [{'estimator__' + key: value for key, value in params.items()} for params in candidates]}
        scores = np.empty((n_candidates, n_folds))
        for ci in range(n_candidates):
            for fi in range(n_folds):
                row = records[ci, fi][0]
                scores[ci, fi] = np.nan if row['state'] == 'ineligible' else row['score']
        for fi in range(n_folds):
            results[f'split{fi}_test_score'] = scores[:, fi]
        results['mean_test_score'], results['std_test_score'] = np.mean(scores, axis=1), np.std(scores, axis=1)
        apply_accuracy_evidence(results, [accuracy_evidence([
            [records[ci, fi][0].get('accuracy_counts') for fi in range(n_folds)]])
            for ci in range(n_candidates)])
        for field in ('fit_time', 'score_time'):
            values = np.asarray([[records[ci, fi][0][field] for fi in range(n_folds)] for ci in range(n_candidates)])
            results['mean_' + field], results['std_' + field] = np.mean(values, axis=1), np.std(values, axis=1)
        valid = np.isfinite(results['mean_test_score'])
        means = results['mean_test_score']
        results['rank_test_score'] = score_ranks(results)
        for name in sorted(set().union(*(params.keys() for params in candidates))):
            results['param_estimator__' + name] = _parameter_column(candidates, name)
        summary = {'stage': str(stage), 'candidate_count': n_candidates, 'fold_count': n_folds,
                   'reused_folds': sum(reused for _, reused in records.values()),
                   'new_folds': sum(not reused for _, reused in records.values()),
                   'wall_seconds': perf_counter() - started,
                   'diagnostics': [[records[ci, fi][0].get('diagnostics', {}) for fi in range(n_folds)] for ci in range(n_candidates)]}
        if self.reuse_equivalent_folds:
            summary.update(
                equivalent_fold_policy=_EQUIVALENT_POLICY,
                equivalent_reused_folds=sum('equivalent_reuse' in row for row, _ in records.values()),
                executed_folds=sum(not reused and 'equivalent_reuse' not in row for row, reused in records.values()),
                equivalent_reuse=[[records[ci, fi][0].get('equivalent_reuse') for fi in range(n_folds)]
                                  for ci in range(n_candidates)])
        if restored_sources:
            summary['restored_source_receipts'] = len(restored_sources)
        if self.pair_recovery:
            summary['pair_recovery'] = [[records[ci, fi][0].get('pair_recovery') for fi in range(n_folds)]
                                        for ci in range(n_candidates)]
        try:
            work_summary = summarize_records(records)
        except Exception as error:
            # Auxiliary reporting must not discard successful numerical work.
            work_summary = None
            summary['work_summary_error'] = type(error).__name__
            try:
                warnings.warn('Work summary unavailable: ' + type(error).__name__, RuntimeWarning)
            except Exception:
                pass
        summary['work_summary'] = work_summary
        search = SimpleNamespace(cv_results_=results, n_splits_=n_folds,
                                 checkpoint_summary_=summary, work_summary_=work_summary)
        if _include_records:
            search._fold_records_ = records
        else:
            search.frozen_candidate_sha256_ = tuple(frozen_keys)
            self._report_eligibility(summary, records, n_candidates, 1)
            summary['candidate_sampling_seeds'] = sampling_seeds
            if any(profiles):
                self._stationarity_results(results, profiles, records, None)
        if np.any(valid):
            index = int(max(np.flatnonzero(valid), key=lambda i: score_value(results, i)))
            search.best_index_, search.best_params_, search.best_score_ = index, results['params'][index], float(means[index])
        # Every candidate/seed/fold is present here, including in multi-seed
        # searches. Replayed and equivalent evaluations retain their counts.
        totals = Counter(), Counter()
        for row, _ in records.values():
            outcomes = row.get('diagnostics', {}).get('ensemble_solver_outcomes')
            if outcomes:
                totals[0].update(outcomes['bases'])
                totals[1].update(outcomes['finals'])
        warn_for_outcomes(totals, subject=f"Checkpointed CV stage {stage!r}",
                          details="Totals cover recorded outcomes across candidate/seed/fold "
                                  "evaluations, including reused results. "
                                  "Inspect checkpoint_summary_['diagnostics'] for each fold.")
        return search
