"""Checkpointed admission for named instrument columns backed by pandas extensions."""
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix
from sklearn.model_selection import GridSearchCV, KFold

from test_checkpoint_masked_inputs import Sensor, sensor_data
from test_final_recovery import RecoveryFixture, event_counts
from test_final_thread_preflight import Workflow, adaptive_search, cv_checkpoint, new_run_directory


class InstrumentColumn(pd.arrays.SparseArray):
    reads = []

    @property
    def __array_interface__(self):
        self.reads.append('interface')
        self.exported = super().__array__()
        return {**self.exported.__array_interface__, 'mask': self.exported != 99}


class NamedSensor(Sensor):
    def predict(self, X):
        column = X.iloc[:, self.channel].array
        validity = getattr(column, '__array_interface__', {}).get('mask')
        reading = np.asarray(column)
        if validity is not None:
            reading = np.where(validity, reading, -1)
        if isinstance(column, pd.arrays.SparseArray) and np.ma.isMaskedArray(column.sp_values):
            reading = reading.copy()
            reading[column.sp_index.indices] = column.sp_values.filled(-1)
        cutoff = 4. * (abs(self.lambd - 2.) + abs(self.gamma - 2.))
        return (reading > cutoff).astype(int)


def stock_sparse_column(values):
    compressed = csc_matrix(values[:, None])
    compressed.data = np.ma.masked_equal(compressed.data, 99)
    column = pd.arrays.SparseArray.from_spmatrix(compressed)
    assert type(column) is pd.arrays.SparseArray and np.ma.isMaskedArray(column.sp_values)
    return column


def instrument_table(stock=False):
    masked, y = sensor_data()
    raw = masked.filled(99)
    first = stock_sparse_column(raw[:, 0]) if stock else InstrumentColumn(raw[:, 0], fill_value=0)
    table = pd.DataFrame({'primary': first, 'backup': raw[:, 1]}, copy=False)
    plain = pd.DataFrame(raw, columns=table.columns)
    return table, plain, y


@pytest.mark.parametrize('stock', [False, True], ids=['extension-subclass', 'stock-sparse-masked-values'])
def test_named_instrument_search_and_completed_replay(tmp_path, stock):
    table, plain, y = instrument_table(stock)
    error = 'Masked features' if stock else 'custom pandas extension storage'
    folds = list(KFold(2).split(table))
    grid = dict(channel=[0, 1], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    options = dict(config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False), error_policy='raise')
    oracle = GridSearchCV(NamedSensor(), grid, cv=folds, scoring='accuracy', error_score='raise').fit(table, y)

    def run(train, test, name, **kwargs):
        folder = new_run_directory(tmp_path / name, resume=kwargs.get('resume', False))
        return adaptive_search.run_adaptive_search(NamedSensor(), grid, train, y, test, y[:16],
                                                   folds, folder, **options, **kwargs)

    held = table.iloc[:16]
    fresh = run(table, held, 'fresh', checkpointing=False)
    assert oracle.best_params_['channel'] == 0 and oracle.best_score_ == 1.
    assert fresh['selection']['parameters'] == oracle.best_params_
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(fresh['cv_results'][key], oracle.cv_results_[key])
    assert fresh['completed']['held_out_accuracy'] == oracle.score(held, y[:16]) == 1.
    with pytest.raises(ValueError, match=error + '.*checkpointing=False'):
        run(table, plain.iloc[:16], 'new')
    assert not (tmp_path / 'new/cv-checkpoints').exists()
    dense = run(plain, plain.iloc[:16], 'completed')
    assert dense['selection']['parameters']['channel'] == 1 and dense['selection']['mean_cv_accuracy'] == .875
    folder = tmp_path / 'completed'
    saved = {p: p.read_bytes() for p in folder.rglob('*.json')}
    for train, test in ((table, plain.iloc[:16]), (plain, held)):
        InstrumentColumn.reads.clear()
        with pytest.raises(ValueError, match=error):
            run(train, test, 'completed', resume=True)
        assert InstrumentColumn.reads == []
    assert {p: p.read_bytes() for p in folder.rglob('*.json')} == saved


def test_custom_columns_rows_and_category_levels_refuse_without_conversion(tmp_path):
    table, _, y = instrument_table()
    folds = list(KFold(2).split(y))
    one = table[['primary']]
    series = table['primary']
    levels = pd.Index(InstrumentColumn([1, 99, 3], fill_value=0))
    category = pd.Categorical.from_codes(np.arange(len(y)) % 3, categories=levels)
    assert isinstance(category.categories.array, InstrumentColumn)
    ordinary = pd.DataFrame({'primary': pd.arrays.SparseArray(y, fill_value=0)}, copy=False)
    ordinary['primary'].array.__dict__['__array_interface__'] = {**y.__array_interface__, 'mask': np.ones_like(y)}

    class DelegatingFrame(pd.DataFrame):
        def __array__(self, dtype=None, copy=None):
            raise AssertionError('custom storage must be admitted before __array__ can delegate')

    for value in (table, one, DelegatingFrame(one), ordinary, series, [series] * len(y),
                  pd.DataFrame({'measurement': category}), category):
        InstrumentColumn.reads.clear()
        with pytest.raises(ValueError, match='original column names'):
            cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), value, y, folds)
        assert InstrumentColumn.reads == []


def test_explicit_outer_exports_and_standard_pandas_columns_are_admitted(tmp_path):
    table, plain, y = instrument_table()
    folds = list(KFold(2).split(y))
    stored = plain.to_numpy(copy=True)
    reads = []

    class Exported(pd.DataFrame):
        @property
        def __array_interface__(self):
            reads.append('outer')
            return {**stored.__array_interface__, 'mask': valid}

    frame = Exported(table, copy=False)
    for valid in (None, np.array(True)):
        InstrumentColumn.reads.clear()
        if valid is None:
            store = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, y, folds)
            np.testing.assert_array_equal(store.X, stored)
            assert store.X.columns.tolist() == ['primary', 'backup']
        else:
            with pytest.raises(ValueError, match='Masked features'):
                cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, y, folds)
        assert InstrumentColumn.reads == []
    assert reads == ['outer', 'outer']

    class StructFrame(Exported):
        @property
        def __array_struct__(self):
            reads.append('struct')
            return stored.__array_struct__

    class BufferFrame(StructFrame):
        def __buffer__(self, flags):
            reads.append('buffer')
            return memoryview(stored)

    for cls, expected in ((StructFrame, 'struct'), (BufferFrame, 'buffer' if sys.version_info >= (3, 12) else 'struct')):
        reads.clear()
        InstrumentColumn.reads.clear()
        store = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), cls(table, copy=False), y, folds)
        np.testing.assert_array_equal(store.X, stored)
        assert reads == [expected]
        assert InstrumentColumn.reads == []

    for column in (plain['primary'].to_numpy(), pd.array(y, dtype='Int64'),
                   pd.arrays.SparseArray(y, fill_value=0), pd.Categorical(y)):
        frame = pd.DataFrame({'primary': column})
        store = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, y, folds)
        np.testing.assert_array_equal(store.X, frame.to_numpy())
        assert store.X.columns.tolist() == ['primary']


def test_delegating_frame_cannot_flatten_a_mask_in_standard_nullable_storage(tmp_path):
    class DelegatingFrame(pd.DataFrame):
        def __array__(self, dtype=None, copy=None):
            reads.append('delegate')
            return super().__array__(dtype)

    mask, y = sensor_data()
    raw = np.ma.array(mask.filled(99)[:, 0], mask=mask.mask[:, 0])
    stored = pd.arrays.IntegerArray(raw, np.zeros(len(y), dtype=bool))
    frame = DelegatingFrame({'primary': stored})
    folds = list(KFold(2).split(y))
    reads = []
    assert np.ma.isMaskedArray(frame['primary'].array.to_numpy(copy=False))
    assert np.asarray(frame)[2, 0] == 99
    reads.clear()
    with pytest.raises(ValueError, match='Masked features.*checkpointing=False'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, y, folds)
    assert reads == []
    prepared = pd.DataFrame({'primary': raw.filled(-1)})
    store = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), prepared, y, folds)
    np.testing.assert_array_equal(store.X, prepared)
    assert store.X.columns.tolist() == ['primary']


def test_final_recovery_rejects_custom_feature_storage_before_fit_and_replay(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.interrupt_after_handoff()
    parent = RecoveryFixture(workflow)
    for resume in (False, True):
        if resume:
            assert parent.recover()['completed']['held_out_accuracy'] == 1.
        counts = event_counts(workflow)
        reports = workflow.hashes()
        attempt = workflow.root / 'attempt'
        saved = {p: p.read_bytes() for p in attempt.rglob('*') if p.is_file()}
        for field, values in (('X_train', workflow.X), ('X_test', workflow.test_X)):
            for first, error in ((InstrumentColumn(values[:, 0], fill_value=0), 'custom pandas extension storage'),
                                 (stock_sparse_column(values[:, 0]), 'Masked features')):
                frame = pd.DataFrame({0: first, 1: values[:, 1]})
                InstrumentColumn.reads.clear()
                with pytest.raises(ValueError, match=error):
                    parent.recover(resume=resume, **{field: frame})
                assert InstrumentColumn.reads == []
        assert event_counts(workflow) == counts
        assert workflow.hashes() == reports
        assert {p: p.read_bytes() for p in attempt.rglob('*') if p.is_file()} == saved


@pytest.mark.parametrize('kind', ['categorical', 'string'])
def test_categorical_codes_and_string_storage_with_numpy_masks(tmp_path, kind):
    _, y = sensor_data()
    masked = np.ma.array(y, mask=y == 1)
    if kind == 'categorical':
        column = pd.Categorical.from_codes(masked, categories=[2, 4], validate=False)
    else:
        column = pd.arrays.StringArray(np.ma.array(y.astype(str).astype(object), mask=masked.mask))
    if not np.ma.isMaskedArray(column._ndarray):
        pytest.skip('This pandas version materializes an ordinary array during construction.')
    folds = list(KFold(2).split(y))
    with pytest.raises(ValueError, match='Masked features'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), pd.DataFrame({'signal': column}), y, folds)


def test_custom_numpy_feature_storage_and_ordinary_memory_map(tmp_path):
    class Readings(np.ndarray):
        @property
        def __array_interface__(self):
            raise AssertionError('custom stored array should be refused without projection')

    _, y = sensor_data()
    folds = list(KFold(2).split(y))
    column = y.view(Readings)
    for storage in (column, pd.arrays.IntegerArray(column, np.zeros(len(y), dtype=bool))):
        with pytest.raises(ValueError, match='custom pandas extension storage'):
            cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), pd.DataFrame({'signal': storage}, copy=False), y, folds)
    mapped = np.memmap(tmp_path / 'signal.dat', dtype=y.dtype, mode='w+', shape=y.shape)
    mapped[:] = y
    store = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), pd.DataFrame({'signal': mapped}, copy=False), y, folds)
    np.testing.assert_array_equal(store.X['signal'], y)


def test_arrow_numeric_validity_is_distinct_from_explicit_nan(tmp_path):
    pa = pytest.importorskip('pyarrow')
    _, y = sensor_data()
    folds = list(KFold(2).split(y))
    for missing in (True, False):
        column = pd.arrays.ArrowExtensionArray(pa.array([None if missing else np.nan, *y[1:]], type=pa.float64()))
        frame = pd.DataFrame({'signal': column})
        assert bool(frame['signal'].isna().iloc[0]) == missing
        error = 'Masked features' if missing else 'NaN or NaT as observed'
        with pytest.raises(ValueError, match=error):
            cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, y, folds)
    prepared = frame.astype('float64')
    store = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), prepared, y, folds)
    np.testing.assert_array_equal(store.X['signal'], prepared['signal'].to_numpy())


class ValidityReadout(Sensor):
    def predict(self, X):
        s = X['signal']
        if self.channel == 0:
            reading = s.isna().to_numpy(dtype=float)
        else:
            reading = np.nan_to_num(s.to_numpy(dtype=float, na_value=np.nan)) == 0.
        cutoff = .5 + (self.lambd - 2.)**2 + (self.gamma - 2.)**2
        return (reading > cutoff).astype(int)


def test_fully_valid_nullable_nan_changes_the_winning_feature(tmp_path):
    values = np.tile([np.nan] * 4 + [0., 0., 1., 1.], 4)
    y = np.isnan(values).astype(int)
    table = pd.DataFrame({'signal': pd.arrays.FloatingArray(values, np.zeros(len(y), dtype=bool))})
    dense = pd.DataFrame({'signal': values})
    assert not table['signal'].isna().any()
    np.testing.assert_array_equal(dense['signal'].isna(), y.astype(bool))
    folds = list(KFold(2).split(y))
    grid = dict(channel=[0, 1], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    oracle = GridSearchCV(ValidityReadout(), grid, cv=folds, scoring='accuracy', error_score='raise').fit(table, y)

    def run(train, held, name, **kwargs):
        folder = new_run_directory(tmp_path / name, resume=kwargs.get('resume', False))
        return adaptive_search.run_adaptive_search(
            ValidityReadout(), grid, train, y, held, y[:8], folds, folder,
            config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False), error_policy='raise', **kwargs)

    fresh = run(table, table[:8], 'fresh', checkpointing=False)
    assert fresh['selection']['parameters'] == oracle.best_params_
    assert oracle.best_params_['channel'] == 1
    assert fresh['completed']['held_out_accuracy'] == oracle.score(table[:8], y[:8]) == .75
    np.testing.assert_array_equal(fresh['cv_results']['mean_test_score'], oracle.cv_results_['mean_test_score'])
    with pytest.raises(ValueError, match='NaN or NaT as observed'):
        run(table, table[:8], 'new')
    assert not (tmp_path / 'new/cv-checkpoints').exists()
    completed = run(dense, dense[:8], 'prepared')
    assert completed['selection']['parameters']['channel'] == 0
    assert completed['selection']['mean_cv_accuracy'] == completed['completed']['held_out_accuracy'] == 1.
    saved = {p: p.read_bytes() for p in (tmp_path / 'prepared').rglob('*.json')}
    for train, held in ((table, dense[:8]), (dense, table[:8])):
        with pytest.raises(ValueError, match='NaN or NaT as observed.*checkpointing=False'):
            run(train, held, 'prepared', resume=True)
    assert {p: p.read_bytes() for p in (tmp_path / 'prepared').rglob('*.json')} == saved


def test_observed_nan_categories_and_independent_pandas_export():
    from search_support import FeatureMatrix, checkpoint_input

    levels = pd.Index(pd.arrays.FloatingArray(np.array([np.nan, 3.]), np.zeros(2, dtype=bool)))
    selected = pd.Categorical.from_codes([0, 1], categories=levels)
    table = pd.DataFrame({'a': selected, 'b': selected})
    assert not table.isna().any().any() and pd.isna(table.to_numpy()[0]).all()
    for role in ('features', 'held-out labels'):
        with pytest.raises(ValueError, match='NaN or NaT as observed'):
            checkpoint_input(table, role)
    unused = pd.Categorical.from_codes([1, 1], categories=levels)
    np.testing.assert_array_equal(FeatureMatrix(pd.DataFrame({'a': unused})).values[:, 0], [3., 3.])

    explicit = np.array([[0.], [3.]])

    class Measurements(pd.DataFrame):
        @property
        def __array_interface__(self):
            return explicit.__array_interface__

    np.testing.assert_array_equal(FeatureMatrix(Measurements({'a': selected})).values, explicit)
