"""Arrow validity must survive checkpoint admission before fitting and replay."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV, KFold

from test_checkpoint_masked_inputs import Sensor
from test_final_thread_preflight import adaptive_search, new_run_directory
from search_support import FeatureMatrix, checkpoint_input


pa = pytest.importorskip('pyarrow')


class Instrument(Sensor):
    def predict(self, X):
        if self.lambd != 2. or self.gamma != 2.:
            return np.zeros(len(X), dtype=int)
        # The first channel treats an observed NaN differently from no reading.
        def reading(value):
            if value is pd.NA or value is None:
                return 1
            if np.isnan(value):
                return self.channel
            return int(value > 0)

        return np.fromiter(map(reading, X['instrument']), dtype=int, count=len(X))


def readings(offset, n):
    codes = np.roll(np.resize([1, 2, 3, 1, 3, 0, 1, 3], n), offset)
    measured = pa.DictionaryArray.from_arrays(pa.array(codes, type=pa.int8()),
                                               pa.array([np.nan, None, 1., -1.]))
    assert measured.null_count == 0 and measured.dictionary.null_count == 1
    frame = pd.DataFrame({'instrument': pd.arrays.ArrowExtensionArray(measured)})
    return frame, np.isin(codes, [1, 2]).astype(int)


def test_dictionary_null_and_valid_nan_at_fit_and_completed_replay(tmp_path):
    X, y = readings(0, 40)
    held, truth = readings(3, 16)
    grid = dict(channel=[0, 1], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    folds = list(KFold(4).split(X))
    oracle = GridSearchCV(Instrument(), grid, cv=folds, scoring='accuracy', error_score='raise').fit(X, y)

    def run(train, test, name, **kwargs):
        folder = new_run_directory(tmp_path / name, resume=kwargs.get('resume', False))
        return adaptive_search.run_adaptive_search(
            Instrument(), grid, train, y, test, truth, folds, folder,
            config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False), error_policy='raise', **kwargs)

    fresh = run(X, held, 'fresh', checkpointing=False)
    assert oracle.best_score_ == oracle.score(held, truth) == 1.
    assert oracle.best_params_['channel'] == 0
    assert fresh['selection']['parameters'] == oracle.best_params_
    assert fresh['completed']['held_out_accuracy'] == 1.
    np.testing.assert_array_equal(fresh['cv_results']['mean_test_score'], oracle.cv_results_['mean_test_score'])

    dense, dense_held = X.astype('float64'), held.astype('float64')
    completed = run(dense, dense_held, 'completed')
    assert completed['selection']['parameters']['channel'] == 1
    assert completed['selection']['mean_cv_accuracy'] == completed['completed']['held_out_accuracy'] == .875
    saved = {p: p.read_bytes() for p in (tmp_path / 'completed').rglob('*.json')}
    for train, test in ((X, dense_held), (dense, held), (pa.table({'instrument': X['instrument']}), dense_held)):
        with pytest.raises(ValueError, match='Masked features.*checkpointing=False'):
            run(train, test, 'completed', resume=True)
    assert {p: p.read_bytes() for p in (tmp_path / 'completed').rglob('*.json')} == saved
    with pytest.raises(ValueError, match='Masked features'):
        run(X, held, 'new')
    assert not (tmp_path / 'new/cv-checkpoints').exists()


def test_arrow_composite_storage_requires_explicit_values_across_carriers():
    import pyarrow.compute as pc

    children = pa.array([None, 1.])
    indices = pa.array([0, 1], type=pa.int8())
    encoded = pa.DictionaryArray.from_arrays(indices, children)
    union = pa.UnionArray.from_sparse(pa.array([0, 0], type=pa.int8()), [children])
    cases = [(encoded, 'Masked features'), (union, 'flat Arrow scalar storage')]
    if hasattr(pc, 'run_end_encode'):
        cases.append((pc.run_end_encode(children), 'flat Arrow scalar storage'))
    if hasattr(pa, 'FixedShapeTensorArray'):
        tensor = pa.FixedShapeTensorArray.from_numpy_ndarray(np.array([[0.], [1.]]))
        cases.append((tensor, 'flat Arrow scalar storage'))
    for array, reason in cases:
        assert array.null_count == 0
        for carrier in (array, pa.chunked_array([array]), [array], pa.table({'x': array}),
                        pa.record_batch([array], names=['x'])):
            with pytest.raises(ValueError, match=reason):
                checkpoint_input(carrier, 'features')
    column = pd.arrays.ArrowExtensionArray(encoded)
    frame = pd.DataFrame({'first': column, 'second': column})
    for labels in (encoded, column, pd.Series(column), pd.Index(column), frame[['first']], frame):
        with pytest.raises(ValueError, match='Masked held-out labels'):
            checkpoint_input(labels, 'held-out labels')


def test_arrow_numeric_dictionaries_require_valid_indices_and_values_in_every_chunk():
    codes = pa.array([1, 0], type=pa.int8())
    good = pa.DictionaryArray.from_arrays(codes, pa.array([1., np.nan]))
    other = pa.DictionaryArray.from_arrays(codes, pa.array([2., -1.]))
    chunks = pa.chunked_array([good, other])
    frame = pd.DataFrame({'x': pd.arrays.ArrowExtensionArray(chunks)})
    assert not frame['x'].isna().any()
    np.testing.assert_array_equal(frame.to_numpy()[:, 0], [np.nan, 1., -1., 2.])
    with pytest.raises(ValueError, match='NaN or NaT as observed'):
        FeatureMatrix(frame)
    unused = pa.DictionaryArray.from_arrays(pa.array([0, 0], type=pa.int8()), good.dictionary)
    finite = pd.DataFrame({'x': pd.arrays.ArrowExtensionArray(pa.chunked_array([unused, other]))})
    np.testing.assert_array_equal(FeatureMatrix(finite).values[:, 0], [1., 1., -1., 2.])
    hidden = pa.DictionaryArray.from_arrays(codes, pa.array([2., -1., None]))
    absent_index = pa.DictionaryArray.from_arrays(pa.array([None, 0], type=pa.int8()), other.dictionary)
    for invalid in (hidden, absent_index):
        with pytest.raises(ValueError, match='Masked features'):
            checkpoint_input(pa.chunked_array([good, invalid]), 'features')
    levels = pd.Index(pd.arrays.ArrowExtensionArray(hidden))
    labels = pd.Categorical.from_codes([0, 1, 0, 1], categories=levels)

    class Delegated(pd.Series):
        def __array__(self, dtype=None, copy=None):
            raise AssertionError('an opaque array method can erase dictionary validity')

    class Exported(Delegated):
        @property
        def __array_interface__(self):
            return explicit.__array_interface__

    for source in (labels, Delegated(labels), Delegated(levels.array),
                   [labels[i:i + 1] for i in range(len(labels))]):
        with pytest.raises(ValueError, match='Masked training labels'):
            checkpoint_input(source, 'training labels')
    explicit = np.array([1., -1., 1., -1.])
    np.testing.assert_array_equal(checkpoint_input(Exported(labels), 'training labels'), explicit)
    np.testing.assert_array_equal(checkpoint_input(Exported(levels.array), 'training labels'), explicit)


@pytest.mark.parametrize('dtype', [pa.timestamp('ns'), pa.duration('ns')])
def test_observed_arrow_temporal_payload_and_ordinary_nat(dtype):
    values = pa.array([np.iinfo(np.int64).min, 1], type=pa.int64()).view(dtype)
    for physical in (values, pa.DictionaryArray.from_arrays([0, 1], values)):
        frame = pd.DataFrame({'when': pd.arrays.ArrowExtensionArray(physical)})
        assert not frame['when'].isna().any()
        np.testing.assert_array_equal(np.isnat(np.asarray(physical)), [True, False])
        with pytest.raises(ValueError, match='NaN or NaT as observed'):
            checkpoint_input(frame, 'features')
    dense = pd.DataFrame({'when': np.asarray(values)})
    np.testing.assert_array_equal(checkpoint_input(dense, 'features'), dense.to_numpy())


@pytest.mark.parametrize('table', [pa.table, pa.record_batch])
def test_native_arrow_tables_keep_ordinary_values_and_check_each_column(table):
    valid = pa.array([np.nan, 1.])
    missing = pa.array([None, 1.])
    for source in (missing, pa.chunked_array([valid, missing]), [missing],
                   table([valid, missing], names=['a', 'b'])):
        with pytest.raises(ValueError, match='Masked features.*checkpointing=False'):
            checkpoint_input(source, 'features')
    source = table([valid, valid], names=['a', 'b'])
    np.testing.assert_array_equal(FeatureMatrix(source).values, np.asarray(source))
    np.testing.assert_array_equal(checkpoint_input(pa.chunked_array([valid, valid]), 'labels'),
                                  [np.nan, 1., np.nan, 1.])


def test_flat_arrow_text_and_uint64_vector_labels_retain_values():
    high = 2**63
    for values, dtype in ((['no', 'yes'], pa.large_string()), ([b'no', b'yes'], pa.binary()),
                          ([high, high + 1], pa.uint64())):
        data = pa.array(values, type=dtype)
        vector = pd.arrays.ArrowExtensionArray(data)
        for source in (data, vector, pd.Series(vector), pd.Index(vector)):
            assert checkpoint_input(source, 'training labels').tolist() == values
