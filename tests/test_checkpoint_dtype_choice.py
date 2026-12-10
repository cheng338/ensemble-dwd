"""The adaptive Python entry point warns once about implicit feature dtype changes."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from test_final_thread_preflight import (PhaseSurface, PhaseTransform, Workflow, adaptive_search,
                                         cv_checkpoint, new_run_directory)


def run(workflow, folder, **options):
    return adaptive_search.run_adaptive_search(
        workflow.pipeline, workflow.grid, workflow.X, workflow.y, workflow.test_X,
        workflow.test_y, workflow.folds, folder, config=workflow.config, **options)


def frame(values, mixed=True):
    return pd.DataFrame({'row': values[:, 0].astype('float32' if mixed else 'float64'),
                         'signal': values[:, 1].astype('float64')},
                        index=np.arange(len(values))[::-1] + 101, copy=False)


@pytest.mark.parametrize(('train_changed', 'held_changed'), [(True, False), (False, True), (True, True)])
def test_one_actionable_warning_at_caller_for_affected_splits(tmp_path, monkeypatch, train_changed, held_changed):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.X = frame(workflow.X, train_changed)
    workflow.test_X = frame(workflow.test_X, held_changed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', FutureWarning)
        result = run(workflow, new_run_directory(workflow.root / 'run'))
    assert result['completed']['held_out_accuracy'] == 1.
    reported = [warning for warning in caught if warning.category is FutureWarning
                and 'Checkpoint preparation' in str(warning.message)]
    assert len(reported) == 1
    warning, = reported
    assert Path(warning.filename).resolve() == Path(__file__).resolve()
    assert warning.lineno == run.__code__.co_firstlineno + 1
    message = str(warning.message)
    assert ('X_train' in message) == train_changed and ('X_test' in message) == held_changed
    assert 'checkpointing=True' in message and 'checkpointing=False' in message
    assert 'next public release' in message


@pytest.mark.parametrize('column', ['category', 'Int64', 'sparse'])
def test_admitted_extension_with_exact_values_warns_before_fit_or_writes(tmp_path, monkeypatch, column):
    workflow = Workflow(tmp_path, monkeypatch)
    values = workflow.X[:, 0]
    extension = pd.arrays.SparseArray(values, fill_value=0) if column == 'sparse' else pd.array(values, dtype=column)
    workflow.X = pd.DataFrame({0: extension}, copy=False)  # positional column
    workflow.test_X = pd.DataFrame({0: workflow.test_X[:, 0]}, copy=False)
    folder = new_run_directory(workflow.root / 'run')
    before = len(PhaseSurface.fits), len(PhaseTransform.fits)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match='training .*X_train'):
            run(workflow, folder)
    assert (len(PhaseSurface.fits), len(PhaseTransform.fits)) == before
    assert list(folder.rglob('*')) == [folder / 'failures']


def test_warning_for_dropped_units_does_not_compare_application_types(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    comparisons = []

    class UnitsMeta(type):
        def __eq__(self, other):
            comparisons.append(other)
            return self is other

        __hash__ = type.__hash__

    class Units(metaclass=UnitsMeta):
        pass

    units = Units()
    annotated = np.dtype('float64', metadata={'units': units})
    workflow.X = pd.DataFrame({'row': workflow.X[:, 0].astype(annotated),
                               'signal': workflow.X[:, 1].astype('float32')}, copy=False)
    assert workflow.X.dtypes.iloc[0].metadata['units'] is units
    assert workflow.X.to_numpy().dtype.metadata is None
    comparisons.clear()
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'changes .*training .*X_train'):
            run(workflow, new_run_directory(workflow.root / 'run'))
    assert comparisons == []


def test_dtype_comparison_uses_the_admitted_snapshot_once(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    conversions = []

    class IndependentProjection(pd.DataFrame):
        @property
        def dtypes(self):
            raise AssertionError('subclass dtypes hook was invoked')

        def __array__(self, *args, **kwargs):
            conversions.append(id(self))
            assert conversions.count(id(self)) == 1
            return self.to_numpy(dtype='float32')

    # Both source columns are float64. The selected array protocol projects
    # float32, even though standard pandas conversion would preserve float64.
    workflow.X = IndependentProjection(frame(workflow.X, mixed=False))
    workflow.test_X = IndependentProjection(frame(workflow.test_X, mixed=False))
    with pytest.warns(FutureWarning, match=r'X_train.*X_test'):
        result = run(workflow, new_run_directory(workflow.root / 'run'))
    assert result['completed']['held_out_accuracy'] == 1.
    assert conversions == [id(workflow.test_X), id(workflow.X)]


@pytest.mark.parametrize('shared', [False, True], ids=['separate-frames', 'same-frame-for-both-splits'])
def test_both_source_dtypes_precede_mutating_projections(tmp_path, monkeypatch, shared):
    workflow = Workflow(tmp_path, monkeypatch)
    conversions = []

    class MutatingFrame(pd.DataFrame):
        def __array__(self, *args, **kwargs):
            conversions.append(id(self))
            self['row'] = self['row'].astype('float64')
            return self.to_numpy()

    workflow.X = MutatingFrame(frame(workflow.X))
    if shared:
        workflow.test_X, workflow.test_y = workflow.X, workflow.y
    else:
        workflow.test_X = MutatingFrame(frame(workflow.test_X))
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'X_train.*X_test'):
            run(workflow, folder)
    assert conversions == [id(workflow.test_X), id(workflow.X)]
    assert list(folder.rglob('*')) == [folder / 'failures']


@pytest.mark.parametrize('mixed', [False, True], ids=['homogeneous', 'mixed'])
def test_slotted_frame_backing_with_independent_export(tmp_path, monkeypatch, mixed):
    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')

    class SlottedFrame(pd.DataFrame):
        __slots__ = ('_mgr',)

        @property
        def __array_interface__(self):
            return exported.__array_interface__

    workflow.X = SlottedFrame(frame(workflow.X, mixed=mixed))
    workflow.test_X = frame(workflow.test_X, mixed=False)
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        if mixed:
            with pytest.raises(FutureWarning, match='training .*X_train'):
                run(workflow, folder)
        else:
            assert run(workflow, folder)['completed']['held_out_accuracy'] == 1.


@pytest.mark.parametrize('known_changes', [False, True], ids=['opaque-only', 'known-column-changes'])
def test_unobserved_dtype_warns_before_fits_and_writes(tmp_path, monkeypatch, known_changes):
    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')
    armed = False

    class CustomColumn(pd.arrays.SparseArray):
        @property
        def dtype(self):
            if armed:
                pytest.fail('the independent export bypasses this application dtype hook')
            return super().dtype

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    other = exported[:, 1].astype('float32' if known_changes else 'float64')
    workflow.X = ExportedFrame({'row': CustomColumn(exported[:, 0]), 'signal': other}, copy=False)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    armed = True
    folder = new_run_directory(workflow.root / 'run')
    before = len(PhaseSurface.fits), len(PhaseTransform.fits)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'cannot verify .*training .*X_train') as caught:
            run(workflow, folder)
    assert ('changes at least one' in str(caught.value)) == known_changes
    assert 'X_test' not in str(caught.value)
    assert (len(PhaseSurface.fits), len(PhaseTransform.fits)) == before
    assert list(folder.rglob('*')) == [folder / 'failures']


@pytest.mark.parametrize(('train_changed', 'train_opaque', 'held_changed', 'held_opaque'), [
    (False, False, False, True), (True, False, False, True), (False, True, True, False),
    (True, True, True, True)])
def test_delegating_dtype_getter_yields_one_qualified_warning(
        tmp_path, monkeypatch, train_changed, train_opaque, held_changed, held_opaque):
    workflow = Workflow(tmp_path, monkeypatch)
    reads = []

    class Counts(pd.arrays.IntegerArray):
        @property
        def dtype(self):
            reads.append(id(self))
            return super().dtype

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return self.__dict__['exported'].__array_interface__

    def features(values, changed, opaque):
        exported = values.astype('float64')
        column = Counts(values[:, 0].astype('int64'), np.zeros(len(values), dtype=bool)) if opaque else exported[:, 0]
        result = ExportedFrame({'row': column, 'signal': values[:, 1].astype('float32' if changed else 'float64')},
                               copy=False)
        result.__dict__['exported'] = exported
        if opaque:
            assert result.dtypes.iloc[0] == pd.Int64Dtype()
        return result

    workflow.X = features(workflow.X, train_changed, train_opaque)
    workflow.test_X = features(workflow.test_X, held_changed, held_opaque)
    reads.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', FutureWarning)
        result = run(workflow, new_run_directory(workflow.root / 'run'), reuse_equivalent_folds=True)
    assert reads == []
    assert result['completed']['held_out_accuracy'] == 1.
    warning, = [w for w in caught if w.category is FutureWarning and 'Checkpoint preparation' in str(w.message)]
    assert Path(warning.filename).resolve() == Path(__file__).resolve()
    assert warning.lineno == run.__code__.co_firstlineno + 1
    roles = ['training (X_train)', 'held-out (X_test)']
    reasons = []
    if train_changed or held_changed:
        changed = [role for role, flag in zip(roles, (train_changed, held_changed)) if flag]
        reasons.append('changes at least one pandas feature column dtype in ' + ' and '.join(changed))
    opaque = [role for role, flag in zip(roles, (train_opaque, held_opaque)) if flag]
    reasons.append('cannot verify all pandas feature column dtypes in ' + ' and '.join(opaque))
    assert str(warning.message).startswith('Checkpoint preparation ' + ' and '.join(reasons) + '.')
    assert 'checkpointing=True' in str(warning.message) and 'checkpointing=False' in str(warning.message)


def private_manager_frame(values):
    exported = values.astype('float64')

    class PrivateManager(pd.DataFrame):
        @property
        def _mgr(self):
            return self.__dict__['manager']

        @_mgr.setter
        def _mgr(self, value):
            self.__dict__['manager'] = value

        @property
        def __array_interface__(self):
            return exported.__array_interface__

    return PrivateManager(exported, columns=['row', 'signal'])


def test_unavailable_pandas_manager_differs_from_positional_input(tmp_path, monkeypatch):
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')
    workflow.X = private_manager_frame(workflow.X)
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(exported), exported) == (False, False)
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(workflow.X), exported) == (False, True)
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'^Checkpoint preparation cannot verify .*X_train'):
            run(workflow, folder)
        assert list(folder.rglob('*')) == [folder / 'failures']
        assert run(workflow, folder, checkpointing=True)['completed']['held_out_accuracy'] == 1.
        assert run(workflow, folder, resume=True)['resumed_completed']


def test_dtype_inspection_leaves_custom_storage_metaclass_unobserved(monkeypatch):
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    class StorageMeta(type):
        def __getattribute__(self, name):
            pytest.fail('dtype inspection looked up application storage class metadata')

    class Storage(metaclass=StorageMeta):
        pass

    values = np.ones((2, 1))
    source = pd.DataFrame(values)
    monkeypatch.setitem(vars(source), '_mgr', Storage())
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), values) == (False, True)


def test_frame_runtime_manager_lookup_is_unverified(tmp_path, monkeypatch):
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')
    selected = pd.DataFrame(workflow.X.astype('int64'), columns=['row', 'signal'])
    lookups = []
    active = False

    class SwitchingFrame(pd.DataFrame):
        def __getattribute__(self, name):
            if active and name == '_mgr':
                lookups.append(name)
                return selected._mgr
            return super().__getattribute__(name)

        @property
        def __array_interface__(self):
            return exported.__array_interface__

    workflow.X = SwitchingFrame(exported, columns=selected.columns)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    active = True
    assert list(workflow.X.dtypes) == [np.dtype('int64')] * 2
    lookups.clear()
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(workflow.X), exported) == (False, True)
    assert lookups == []
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'^Checkpoint preparation cannot verify .*X_train'):
            run(workflow, folder)
    assert list(folder.rglob('*')) == [folder / 'failures']


@pytest.mark.parametrize('storage', ['block', 'array'])
def test_implicit_search_does_not_measure_custom_axes_for_feature_dtypes(tmp_path, monkeypatch, storage):
    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.test_X.astype('float64')
    reads = []
    armed = False

    class InstrumentAxis(pd.RangeIndex):
        def __len__(self):
            if armed:
                reads.append(self.name)
                pytest.fail(f'dtype inspection requested the length of the {self.name} axis')
            return super().__len__()

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    rows = InstrumentAxis(len(exported), name='row')
    columns = InstrumentAxis(exported.shape[1], name='column')
    if storage == 'array':
        pytest.importorskip('pandas.core.internals.array_manager')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            with pd.option_context('mode.data_manager', 'array'):
                workflow.test_X = ExportedFrame(exported, index=rows, columns=columns)
    else:
        workflow.test_X = ExportedFrame(exported, index=rows, columns=columns)
        manager = workflow.test_X._mgr
        manager._blknos = manager._blklocs = None
    armed = True
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        for name, options in [('explicit', {'checkpointing': True}), ('implicit', {})]:
            result = run(workflow, new_run_directory(workflow.root / name), **options)
            assert result['completed']['held_out_accuracy'] == 1.
            assert reads == []
            if storage == 'block':
                assert manager._blknos is None


def test_physical_block_placements_preserve_interleaved_and_unknown_columns():
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    assert pandas_feature_dtypes(pd.DataFrame(index=range(3))) == ()
    kinds = ['float64', 'int64', 'float64', 'float32', 'int64', 'float64']
    source = pd.DataFrame({i: np.ones(3, dtype=dtype) for i, dtype in enumerate(kinds)})
    assert pandas_feature_dtypes(source) == tuple(np.dtype(dtype) for dtype in kinds)
    manager = source._mgr
    block = next(b for b in manager.blocks if b.dtype == np.dtype('int64'))

    class OpaqueBlock(type(block)):
        __slots__ = ()

        @property
        def mgr_locs(self):
            pytest.fail('warning inspection invoked a custom block accessor')

    block.__class__ = OpaqueBlock
    manager._blknos = manager._blklocs = None
    dtypes = pandas_feature_dtypes(source)
    assert dtypes == (np.dtype('float64'), None, np.dtype('float64'), np.dtype('float32'), None, np.dtype('float64'))
    assert checkpoint_feature_dtype_status(dtypes, np.ones((3, len(kinds)))) == (True, True)
    assert manager._blknos is None


def test_unrelated_builtin_mapping_keys_preserve_verified_pandas_dtypes(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.X = frame(workflow.X, mixed=False)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    for source in (workflow.X, workflow.test_X):
        for key in (0, True, 2.5, 3j, b'_mgr', ('dtype', 1), frozenset({'_mgr'}), range(2), None):
            vars(source)[key] = 'cache'
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        result = run(workflow, new_run_directory(workflow.root / 'run'))
    assert result['checkpointing'] and result['completed']['held_out_accuracy'] == 1.


@pytest.mark.parametrize('changed', [False, True])
def test_scientific_metadata_keys_preserve_known_column_dtypes(changed):
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    values = np.arange(12).reshape(6, 2)
    keys = [np.dtype(code).type(1) for code in '?' + np.typecodes['AllInteger'] + np.typecodes['AllFloat']]
    keys += [np.str_('units'), np.str_('_mgr\0'), np.bytes_(b'_mgr'),
             np.datetime64('2026-01-01'), np.timedelta64(1, 's')]
    for key in keys:
        source = frame(values, mixed=changed)
        vars(source)[key] = 'metadata'
        assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), source.to_numpy()) == (changed, False)


@pytest.mark.parametrize('kind', ['numpy-text', 'inherited-text', 'reflected-text'])
@pytest.mark.parametrize('changed', [False, True])
def test_genuine_text_key_alias_selects_the_stored_manager(kind, changed):
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    class InheritedText(str):
        pass

    class ReflectedText(str):
        __eq__ = object.__eq__
        __hash__ = str.__hash__

    alias = {'numpy-text': np.str_, 'inherited-text': InheritedText, 'reflected-text': ReflectedText}[kind]('_mgr')
    source = frame(np.arange(12).reshape(6, 2), mixed=changed)
    manager = source._mgr
    state = {k: v for k, v in vars(source).items() if k != '_mgr'}
    state[alias] = manager
    assert any(key is alias for key in state) and state['_mgr'] is manager
    source.__dict__ = state
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), source.to_numpy()) == (changed, False)


def test_identity_keys_and_attrs_are_unobserved_by_dtype_lookup():
    from collections import namedtuple
    from enum import IntEnum
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    reads = []

    class CacheKey:
        def __hash__(self):
            reads.append('hash')
            return hash('_mgr')

    class CustomEquality(CacheKey):
        __hash__ = CacheKey.__hash__

        def __eq__(self, other):
            reads.append('equal')
            return False

    def cache_function():
        pass

    class Measurement(IntEnum):
        PRIMARY = 7

    values = np.ones((4, 1))
    source = pd.DataFrame(values)
    vars(source)[CacheKey()] = 'cache'
    vars(source)[cache_function] = 'cached function'
    vars(source)[Measurement.PRIMARY] = 'measurement'
    vars(source)[namedtuple('Channel', ['key'])(CacheKey())] = 'channel'
    source.attrs[CustomEquality()] = 'application metadata'
    reads.clear()
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), values) == (False, False)
    assert reads == []


def test_numeric_subclass_with_custom_comparison_remains_unverified():
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    reads = []

    class CustomCount(int):
        def __hash__(self):
            return hash('_mgr')

        def __eq__(self, other):
            reads.append('comparison')
            return False

    values = np.ones((4, 1))
    source = pd.DataFrame(values)
    vars(source)[CustomCount(1)] = 'cache'
    reads.clear()
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), values) == (False, True)
    assert reads == []


def test_matching_text_with_application_hash_remains_unverified():
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    reads = []

    class ApplicationHash(str):
        def __hash__(self):
            reads.append('hash')
            return hash('separate key')

    values = np.ones((4, 1))
    source = pd.DataFrame(values)
    vars(source)[ApplicationHash('_mgr')] = 'application metadata'
    reads.clear()
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), values) == (False, True)
    assert reads == []


def test_unrelated_container_keys_do_not_inspect_their_contents():
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes

    reads = []

    class Entry:
        def __hash__(self):
            reads.append('hash')
            return 1

        def __eq__(self, other):
            reads.append('equal')
            return False

    values = np.ones((4, 1))
    source = pd.DataFrame(values)
    entry = Entry()
    vars(source)[(entry,)] = 'cache'
    vars(source)[frozenset({entry})] = 'cache'
    reads.clear()
    assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), values) == (False, False)
    assert reads == []


@pytest.mark.parametrize('location', ['frame-instance', 'subclass-instance', 'subclass-namespace', 'dtype-cache'])
@pytest.mark.parametrize('key_base', [object, str])
def test_application_dictionary_keys_are_not_probed_to_check_dtypes(location, key_base):
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes, _stored_column_dtype

    reads = []
    field = {'frame-instance': '_mgr', 'subclass-instance': '_mgr',
             'subclass-namespace': '__getattribute__', 'dtype-cache': 'dtype'}[location]

    class Key(key_base):
        def __hash__(self):
            reads.append('hash')
            return hash(field)

        def __eq__(self, other):
            reads.append('equal')
            return False

    key = Key()
    values = np.arange(4, dtype='int64')
    if location == 'dtype-cache':
        class Column(pd.arrays.IntegerArray):
            pass
        source = Column(values, np.zeros(len(values), dtype=bool))
        source._cache = {key: None}
        reads.clear()
        assert _stored_column_dtype(source, pd) is None
    else:
        namespace = {key: None} if location == 'subclass-namespace' else {}
        cls = pd.DataFrame if location == 'frame-instance' else type('Frame', (pd.DataFrame,), namespace)
        source = cls(values[:, None])
        if location != 'subclass-namespace':
            state = vars(source)
            manager = state.pop('_mgr')
            state[key] = None
            state['_mgr'] = manager
        reads.clear()
        assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), values[:, None]) == (False, True)
    assert reads == []


def test_static_extension_dtype_uses_native_ancestry_for_comparison():
    from search_support import checkpoint_feature_dtype_status, _stored_column_dtype

    reads = []

    class Meta(type(pd.Int64Dtype)):
        def __hash__(cls):
            reads.append('hash')
            return type.__hash__(cls)

        def __eq__(cls, other):
            reads.append('equal')
            return cls is other

    class Dtype(pd.Int64Dtype, metaclass=Meta):
        pass

    declared = Dtype()

    class Readings(np.ndarray):
        dtype = declared

    values = np.arange(4, dtype='float64')
    source = values.view(Readings)
    reads.clear()
    observed = _stored_column_dtype(source, pd)
    assert observed is declared
    assert checkpoint_feature_dtype_status((observed,), values[:, None]) == (True, False)
    assert reads == []


@pytest.mark.parametrize('data_descriptor', [False, True], ids=['non-data', 'data'])
def test_class_selected_dtype_descriptor_warns_only_about_unverified_dtype(tmp_path, monkeypatch, data_descriptor):
    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')
    reads = []

    class ApplicationDtype(pd.Int64Dtype):
        def __get__(self, column, owner):
            reads.append('get')
            return np.ndarray.dtype.__get__(column)

    if data_descriptor:
        ApplicationDtype.__set__ = lambda self, column, value: pytest.fail('unexpected descriptor write')

    class Column(np.ndarray):
        dtype = ApplicationDtype()

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    workflow.X = ExportedFrame({'row': exported[:, 0].view(Column), 'signal': exported[:, 1]}, copy=False)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    assert workflow.X.dtypes.iloc[0] == np.dtype('float64')
    reads.clear()
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'^Checkpoint preparation cannot verify .*X_train') as caught:
            run(workflow, folder)
    assert 'changes at least one' not in str(caught.value)
    assert reads == [] and list(folder.rglob('*')) == [folder / 'failures']


@pytest.mark.parametrize('family', ['numpy', 'pandas', 'pandas-getter'])
@pytest.mark.parametrize('origin', ['class', 'shadowed', 'data-precedes-instance', 'instance', 'slot'])
def test_dtype_read_distinguishes_descriptor_origin_even_for_the_identical_object(family, origin):
    from search_support import _stored_column_dtype

    reads = []

    class ApplicationDtype(pd.Int64Dtype):
        def __get__(self, array, owner):
            reads.append('get')
            return np.dtype('float64')

    if origin == 'data-precedes-instance':
        ApplicationDtype.__set__ = lambda self, array, value: pytest.fail('unexpected descriptor write')
    stored = ApplicationDtype()
    # BooleanArray's inherited dtype getter returns its _dtype backing field.
    base = {'numpy': np.ndarray, 'pandas': pd.arrays.IntegerArray, 'pandas-getter': pd.arrays.BooleanArray}[family]
    field = '_dtype' if family == 'pandas-getter' else 'dtype'
    if origin == 'slot':
        attributes = {'__slots__': (field,)}
    else:
        attributes = {field: None}
    cls = type('Column', (base,), attributes)
    if family == 'numpy':
        column = np.arange(4, dtype='float64').view(cls)
    else:
        values = np.array([True, False]) if family == 'pandas-getter' else np.arange(2, dtype='int64')
        column = cls(values, np.zeros(2, dtype=bool))
    if origin in ('class', 'shadowed', 'data-precedes-instance'):
        # Install the accessor after construction; BooleanArray initializes _dtype.
        vars(column).pop(field, None)
        setattr(cls, field, stored)
    if origin == 'slot':
        setattr(column, field, stored)
    elif origin != 'class':
        vars(column)[field] = stored
    selected_data = origin in ('shadowed', 'instance', 'slot')
    if selected_data:
        assert column.dtype is stored
    else:
        assert column.dtype == np.dtype('float64')
    reads.clear()
    assert _stored_column_dtype(column, pd) is (stored if selected_data else None)
    assert reads == []


def test_pandas_getter_does_not_bind_a_native_descriptor_stored_as_data():
    from search_support import _stored_column_dtype

    class ShadowedBacking(pd.Categorical):
        _dtype = None

    column = pd.Categorical([0, 1])
    native_field = pd.Categorical._dtype
    assert _stored_column_dtype(column, pd) is column.dtype
    # The stock getter now returns the descriptor object as plain instance data.
    column.__class__ = ShadowedBacking
    vars(column)['_dtype'] = native_field
    assert column.dtype is native_field
    assert _stored_column_dtype(column, pd) is None


def test_computed_pandas_dtype_does_not_consult_an_application_dtype_as_a_buffer():
    from search_support import _stored_column_dtype

    class ApplicationDtype(pd.Int64Dtype):
        @property
        def dtype(self):
            pytest.fail('the trusted numeric getter accessed application backing')

    class Column(pd.arrays.IntegerArray):
        pass

    column = Column(np.arange(2, dtype='int64'), np.zeros(2, dtype=bool))
    vars(column)['_data'] = ApplicationDtype()
    vars(column).get('_cache', {}).clear()
    assert _stored_column_dtype(column, pd) is None


@pytest.mark.parametrize('base', [pd.DataFrame, np.ndarray, pd.arrays.IntegerArray])
@pytest.mark.parametrize('hook', ['class-lookup', 'class-dict', 'class-hash-and-equality'])
def test_dtype_inspection_avoids_application_metaclass_hooks(base, hook):
    from search_support import checkpoint_feature_dtype_status, pandas_feature_dtypes, _stored_column_dtype

    reads = []
    armed = False

    def class_namespace(cls):
        if armed:
            reads.append('__dict__')
        return type.__dict__['__dict__'].__get__(cls)

    def lookup(cls, name):
        if armed:
            reads.append(name)
        return type.__getattribute__(cls, name)

    def hash_class(cls):
        if armed:
            reads.append('__hash__')
        return type.__hash__(cls)

    def equal(cls, other):
        if armed:
            reads.append('__eq__')
        return cls is other

    methods = {'class-lookup': {'__getattribute__': lookup},
               'class-dict': {'__dict__': property(class_namespace)},
               'class-hash-and-equality': {'__hash__': hash_class, '__eq__': equal}}
    meta = type('Meta', (type(base),), methods[hook])
    derived = meta('Derived', (base,), {})
    values = np.arange(4, dtype='int64')
    if base is pd.DataFrame:
        source = derived(values[:, None])
    elif base is np.ndarray:
        source = values.view(derived)
    else:
        source = derived(values, np.zeros(len(values), dtype=bool))
    armed = True
    unknown = hook != 'class-hash-and-equality'
    if base is pd.DataFrame:
        assert checkpoint_feature_dtype_status(pandas_feature_dtypes(source), values[:, None]) == (False, unknown)
    else:
        dtype = _stored_column_dtype(source, pd)
        if unknown:
            assert dtype is None
        else:
            assert dtype == (np.dtype('int64') if base is np.ndarray else pd.Int64Dtype())
    assert reads == []


@pytest.mark.parametrize('lookup', ['different-property', 'delegating-property', 'custom-lookup', 'declared',
                                    'inherited', 'ordinary-view', 'memmap', 'hidden-dict',
                                    'slot-only-equal', 'slot-only-change'])
def test_independent_export_uses_the_stored_array_views_dtype(tmp_path, monkeypatch, lookup):
    from search_support import pandas_feature_dtypes

    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')
    reads = []

    class Column(np.ndarray):
        pass

    if lookup in ('different-property', 'delegating-property', 'ordinary-view'):
        def read_dtype(column):
            reads.append('dtype')
            return np.dtype('float32') if lookup != 'delegating-property' else np.ndarray.dtype.__get__(column)
        Column.dtype = property(read_dtype)
    elif lookup == 'custom-lookup':
        def read_attribute(column, name):
            if name == 'dtype':
                reads.append(name)
            return np.ndarray.__getattribute__(column, name)
        Column.__getattribute__ = read_attribute
    elif lookup == 'hidden-dict':
        class Column(np.ndarray):
            __dict__ = None
            dtype = np.dtype('float64')

            def __array_finalize__(self, parent):
                self.dtype = np.dtype('float32')
    elif lookup.startswith('slot-only'):
        class Column(np.ndarray):
            __slots__ = ()
            __dict__ = None
            dtype = np.dtype('float32' if lookup == 'slot-only-change' else 'float64')
    elif lookup == 'declared':
        Column.dtype = np.dtype('float32')

    column = exported[:, 0].view(Column)
    if lookup == 'ordinary-view':
        column = column.view(np.ndarray)
    elif lookup == 'memmap':
        column = np.memmap(tmp_path / 'sensor.bin', dtype='float64', mode='w+', shape=column.shape)
        column[:] = exported[:, 0]

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    workflow.X = ExportedFrame({'row': column, 'signal': exported[:, 1]}, copy=False)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    opaque = lookup in ('different-property', 'delegating-property', 'custom-lookup', 'hidden-dict')
    changed = lookup in ('declared', 'slot-only-change')
    expected = np.dtype('float32' if changed or lookup in ('different-property', 'hidden-dict') else 'float64')
    assert workflow.X.dtypes.iloc[0] == expected
    reads.clear()
    observed = pandas_feature_dtypes(workflow.X)[0]
    if opaque:
        assert observed is None
    else:
        assert observed == expected
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        if opaque or changed:
            reason = 'cannot verify' if opaque else 'changes at least one'
            with pytest.raises(FutureWarning, match=rf'^Checkpoint preparation {reason} .*X_train') as caught:
                run(workflow, folder)
            assert ('cannot verify' in str(caught.value)) == opaque
            assert ('changes at least one' in str(caught.value)) == changed
            assert list(folder.rglob('*')) == [folder / 'failures']
        else:
            assert run(workflow, folder)['completed']['held_out_accuracy'] == 1.
    assert reads == []


@pytest.mark.parametrize('slot', [False, True], ids=['instance-dict', 'slot'])
def test_missing_extension_cache_can_dispatch_to_application_fallback(tmp_path, monkeypatch, slot):
    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')
    reads = []

    class Column(pd.arrays.IntegerArray):
        __slots__ = ('_cache',) if slot else ()

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    column = Column(exported[:, 0].astype('int64'), np.zeros(len(exported), dtype=bool))
    workflow.X = ExportedFrame({'row': column, 'signal': exported[:, 1]}, copy=False)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    if hasattr(column, '_cache'):
        del column._cache

    def fallback(self, name):
        if name == '_cache':
            reads.append(name)
            return {'dtype': np.dtype('float64')}
        raise AttributeError(name)

    Column.__getattr__ = fallback
    assert workflow.X.dtypes.iloc[0] == np.dtype('float64') and reads
    reads.clear()
    folder = new_run_directory(workflow.root / 'run')
    before = len(PhaseSurface.fits), len(PhaseTransform.fits)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'^Checkpoint preparation cannot verify .*X_train') as caught:
            run(workflow, folder)
    assert 'changes at least one' not in str(caught.value)
    assert reads == [] and (len(PhaseSurface.fits), len(PhaseTransform.fits)) == before
    assert list(folder.rglob('*')) == [folder / 'failures']


@pytest.mark.parametrize('cache', ['missing', 'none', 'empty', 'populated'])
def test_static_and_default_pandas_caches_preserve_dtype(cache):
    from search_support import _stored_column_dtype

    class Column(pd.arrays.IntegerArray):
        pass

    column = Column(np.arange(3, dtype='int64'), np.zeros(3, dtype=bool))
    vars(column).pop('_cache', None)
    if cache != 'missing':
        column._cache = {'none': None, 'empty': {}, 'populated': {'dtype': np.dtype('float64')}}[cache]
        Column.__getattr__ = lambda self, name: pytest.fail(f'unexpected fallback for {name}')
    observed = _stored_column_dtype(column, pd)
    expected = np.dtype('float64') if cache == 'populated' else pd.Int64Dtype()
    assert observed == expected and column.dtype == expected


def test_missing_field_inside_pandas_getter_respects_application_fallback():
    from search_support import _stored_column_dtype

    reads = []

    class Column(pd.arrays.BooleanArray):
        __slots__ = ('_dtype',)

        def __getattr__(self, name):
            if name == '_dtype':
                reads.append(name)
                return np.dtype('float64')
            raise AttributeError(name)

    column = Column(np.ones(2, dtype=bool), np.zeros(2, dtype=bool))
    column._dtype = np.dtype('float32')
    assert _stored_column_dtype(column, pd) is column.dtype
    del column._dtype
    reads.clear()
    assert column.dtype == np.dtype('float64') and reads == ['_dtype']
    reads.clear()
    assert _stored_column_dtype(column, pd) is None and reads == []


@pytest.mark.parametrize(('source_width', 'prepared_width'), [(2, 1), (1, 2)])
@pytest.mark.parametrize('comparable_change', [True, False])
def test_different_positional_widths_leave_unmatched_columns_unverified(
        tmp_path, monkeypatch, source_width, prepared_width, comparable_change):
    workflow = Workflow(tmp_path, monkeypatch)
    values = workflow.X[:, 0]
    exported = np.tile(values[:, None], (1, prepared_width)).astype('float64')

    class Projected(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    workflow.X = Projected({i: values.astype('float32' if comparable_change or i >= prepared_width else 'float64')
                            for i in range(source_width)})
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'cannot verify .*training .*X_train') as caught:
            run(workflow, new_run_directory(workflow.root / 'run'))
    assert ('changes at least one' in str(caught.value)) == comparable_change


@pytest.mark.parametrize('declared', [False, True], ids=['inherited-sparse-dtype', 'static-dtype'])
def test_independent_export_compares_a_known_custom_column_dtype(tmp_path, monkeypatch, declared):
    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')

    class CustomColumn(pd.arrays.SparseArray):
        pass

    if declared:
        CustomColumn.dtype = pd.SparseDtype('float64', fill_value=0.)

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    workflow.X = ExportedFrame({'row': CustomColumn(exported[:, 0], fill_value=0.),
                                'signal': exported[:, 1]}, copy=False)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match='training .*X_train'):
            run(workflow, new_run_directory(workflow.root / 'run'))


def test_independent_export_warns_for_dtype_stored_in_a_slot(tmp_path, monkeypatch):
    from search_support import _stored_column_dtype

    class SensorCounts(pd.arrays.IntegerArray):
        __slots__ = ('dtype',)

    workflow = Workflow(tmp_path, monkeypatch)
    values = workflow.X[:, 0].astype('int64')
    counts = SensorCounts(values, np.zeros(len(values), dtype=bool))
    assert _stored_column_dtype(counts, pd) is None
    counts.dtype = pd.Int64Dtype()
    exported = workflow.X.astype('float64')

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    workflow.X = ExportedFrame({'row': counts, 'signal': exported[:, 1]}, copy=False)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match='training .*X_train'):
            run(workflow, folder)
    assert list(folder.rglob('*')) == [folder / 'failures']


@pytest.mark.parametrize('dtype', ['Int64', 'Float32', 'boolean', 'category', 'string',
                                   'datetime64[ns]', 'timedelta64[ns]', 'period[M]',
                                   'interval', 'int64[pyarrow]'])
def test_independent_export_reads_an_inherited_pandas_dtype(tmp_path, monkeypatch, dtype):
    from search_support import pandas_feature_dtypes

    if dtype == 'int64[pyarrow]':
        pytest.importorskip('pyarrow')
    workflow = Workflow(tmp_path, monkeypatch)
    exported = workflow.X.astype('float64')
    values = workflow.y
    if dtype.startswith(('datetime', 'period')):
        values = np.where(values, '2011-01-01', '2012-01-01')
    if dtype == 'interval':
        source = pd.arrays.IntervalArray.from_breaks(np.arange(len(values) + 1))
    else:
        source = pd.array(values, dtype=dtype)

    class Inherited(type(source)):
        pass

    class PassiveMeta(type(Inherited)):
        pass

    class Indirect(Inherited, metaclass=PassiveMeta):
        def unrelated(self):
            pytest.fail('unrelated application method was invoked')

    cls = Indirect if dtype != 'Float32' else Inherited
    if dtype == 'interval':
        column = cls.from_breaks(np.arange(len(values) + 1))
    else:
        column = cls._from_sequence(source, dtype=source.dtype)
    assert type(column) is cls

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            return exported.__array_interface__

    workflow.X = ExportedFrame({'row': column, 'signal': exported[:, 1]}, copy=False)
    workflow.test_X = frame(workflow.test_X, mixed=False)
    assert type(workflow.X['row'].array) is cls
    expected = column.dtype
    assert pandas_feature_dtypes(workflow.X)[0] == expected
    vars(column).get('_cache', {}).clear()
    assert pandas_feature_dtypes(workflow.X)[0] == expected
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match='training .*X_train'):
            run(workflow, new_run_directory(workflow.root / 'run'))


@pytest.mark.parametrize('hook', ['backing-property', 'backing-array', 'attribute-access'])
def test_inherited_dtype_cannot_dispatch_to_application_backing(hook):
    from search_support import _stored_column_dtype

    class Column(pd.arrays.IntegerArray):
        pass

    data = np.arange(4)
    column = Column(data, np.zeros(len(data), dtype=bool))
    vars(column).get('_cache', {}).clear()

    def refuse(*args):
        pytest.fail('dtype lookup dispatched to application code')

    if hook == 'backing-property':
        Column._data = property(refuse)
    elif hook == 'backing-array':
        class Readings(np.ndarray):
            dtype = property(refuse)

        column._data = data.view(Readings)
    else:
        Column.__getattribute__ = refuse
    assert _stored_column_dtype(column, pd) is None


def test_inherited_pandas_dtype_can_read_a_plain_numpy_subclass_buffer():
    from search_support import _stored_column_dtype

    class Readings(np.ndarray):
        pass

    class Column(pd.arrays.IntegerArray):
        pass

    data = np.arange(4, dtype='int64').view(Readings)
    column = Column(data, np.zeros(len(data), dtype=bool))
    vars(column).get('_cache', {}).clear()
    assert _stored_column_dtype(column, pd) == pd.Int64Dtype()


def test_extension_metaclass_lookup_remains_unobserved():
    from search_support import _stored_column_dtype

    armed = False

    class ActiveMeta(type(pd.arrays.IntegerArray)):
        def __getattribute__(self, name):
            if armed:
                pytest.fail('dtype lookup dispatched to an application metaclass')
            return super().__getattribute__(name)

    class Column(pd.arrays.IntegerArray, metaclass=ActiveMeta):
        pass

    column = Column(np.arange(4), np.zeros(4, dtype=bool))
    armed = True
    assert _stored_column_dtype(column, pd) is None


def test_same_numeric_dtype_with_distinct_metadata_warns(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    grams = np.dtype('int64', metadata={'units': 'g'})
    seconds = np.dtype('int64', metadata={'units': 's'})
    assert grams == seconds
    workflow.X = pd.DataFrame({'one': workflow.X[:, 0].astype(grams),
                               'two': workflow.X[:, 1].astype(seconds)}, copy=False)
    workflow.test_X = pd.DataFrame(workflow.test_X, columns=workflow.X.columns)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match='training .*X_train'):
            run(workflow, new_run_directory(workflow.root / 'run'))


def test_non_native_named_frame_changes_at_estimator_boundary(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.X = frame(workflow.X, mixed=False).astype(np.dtype('f8').newbyteorder('S'))
    workflow.test_X = frame(workflow.test_X, mixed=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match='training .*X_train'):
            run(workflow, new_run_directory(workflow.root / 'run'))


@pytest.mark.parametrize('marker', ['=', '<' if np.little_endian else '>'])
def test_equal_native_dtypes_with_distinct_scalar_formats_warn(tmp_path, monkeypatch, marker):
    workflow = Workflow(tmp_path, monkeypatch)
    implicit = np.dtype('float64')
    explicit = implicit.newbyteorder(marker)
    assert implicit == explicit and implicit.isbuiltin != explicit.isbuiltin
    workflow.X = pd.DataFrame({'one': workflow.X[:, 0].astype(explicit),
                               'two': workflow.X[:, 1].astype(implicit)}, copy=False)
    workflow.test_X = pd.DataFrame(workflow.test_X, columns=workflow.X.columns)
    with pytest.warns(FutureWarning, match='training .*X_train'):
        run(workflow, new_run_directory(workflow.root / 'run'))


@pytest.mark.parametrize('as_frame', [False, True], ids=['array', 'homogeneous-frame-custom-index'])
def test_unchanged_feature_dtypes_keep_implicit_checkpoint(tmp_path, monkeypatch, as_frame):
    workflow = Workflow(tmp_path, monkeypatch)
    if as_frame:
        workflow.X = frame(workflow.X, mixed=False)
        workflow.test_X = frame(workflow.test_X, mixed=False)
        workflow.y = pd.Series(workflow.y, index=workflow.X.index, dtype='Int64')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        result = run(workflow, new_run_directory(workflow.root / 'run'))
    assert result['checkpointing'] is True
    assert (workflow.root / 'run/cv-checkpoints/identity.json').is_file()


@pytest.mark.parametrize('mode', [True, False])
def test_explicit_choices_skip_warning_inspection(tmp_path, monkeypatch, mode):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.X, workflow.test_X = frame(workflow.X), frame(workflow.test_X)

    def unexpected(*args):
        pytest.fail('explicit choice inspected pandas dtypes for a warning')

    monkeypatch.setattr(adaptive_search, 'checkpoint_feature_dtype_status', unexpected)
    monkeypatch.setattr(adaptive_search, 'pandas_feature_dtypes', unexpected)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        result = run(workflow, new_run_directory(workflow.root / 'run'), checkpointing=np.bool_(mode))
    assert result['checkpointing'] is mode
    assert result['completed']['held_out_accuracy'] == 1.


@pytest.mark.parametrize('option', ['reuse_equivalent_folds', 'pair_recovery'])
@pytest.mark.parametrize('prepare', [frame, private_manager_frame], ids=['changed', 'unverified'])
def test_checkpoint_only_optimization_on_new_study_still_warns(tmp_path, monkeypatch, option, prepare):
    from test_equivalent_ratio_recovery import pipeline

    workflow = Workflow(tmp_path, monkeypatch)
    workflow.X, workflow.test_X = prepare(workflow.X), prepare(workflow.test_X)
    workflow.pipeline = pipeline()
    workflow.config = adaptive_search.AdaptiveSearchConfig(prefix='model__estimator__', refine=False)
    workflow.grid = {'model__estimator__lambd': [.1], 'model__estimator__gamma': [.2]}
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        with pytest.raises(FutureWarning, match=r'X_train.*X_test'):
            run(workflow, folder, **{option: True})
        with pytest.raises(ValueError, match='require checkpointing=True'):
            run(workflow, folder, checkpointing=False, **{option: True})
    assert list(folder.rglob('*')) == [folder / 'failures']


def test_only_existing_matching_identity_can_resume(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.X, workflow.test_X = frame(workflow.X), frame(workflow.test_X)
    folder = new_run_directory(workflow.root / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        run(workflow, folder, checkpointing=True)
        before = len(PhaseSurface.fits), len(PhaseSurface.predictions)
        assert run(workflow, folder, resume=True)['resumed_completed']
        workflow.X.iloc[0, 0] = -88.
        with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
            run(workflow, folder, resume=True)
        empty = new_run_directory(workflow.root / 'empty')
        with pytest.raises(cv_checkpoint.CheckpointError, match='No checkpoint identity'):
            run(workflow, empty, resume=True)
    assert (len(PhaseSurface.fits), len(PhaseSurface.predictions)) == before
    assert not (empty / 'run.json').exists()
    assert not (empty / 'cv-checkpoints/identity.json').exists()
