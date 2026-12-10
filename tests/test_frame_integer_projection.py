"""Integer observations must survive the common dtype of checkpointed features."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

from search_support import FeatureMatrix, checkpoint_data_fingerprint


@pytest.mark.parametrize('dtype,exact,rounded,other,named', [
    ('int64', -(2**63), -(2**53 + 1), 'float64', True),
    ('int64', 2**63 - 1024, 2**63 - 1, 'uint64', False),
    ('uint64', 2**64 - 2048, 2**64 - 1, 'int64', True),
    ('uint64', 2**53 + 2, 2**53 + 1, 'complex128', False),
])
def test_common_dtype_must_preserve_each_integer(dtype, exact, rounded, other, named):
    names = ['count', 'signal'] if named else [0, 1]
    frame = pd.DataFrame({names[0]: np.array([0, exact], dtype=dtype),
                          names[1]: np.array([1, 2], dtype=other)})
    y = np.array([0, 1])
    matrix = FeatureMatrix(frame)
    assert matrix.names == (tuple(names) if named else None)
    assert int(matrix.values[1, 0].real) == exact
    assert checkpoint_data_fingerprint(frame, y)['X']['dtype'] == matrix.values.dtype.str

    frame.iloc[1, 0] = rounded
    assert int(frame.iloc[1, 0]) == rounded
    assert int(frame.to_numpy()[1, 0].real) != rounded
    with pytest.raises(ValueError, match='checkpointing=False'):
        FeatureMatrix(frame)
    with pytest.raises(ValueError, match='checkpointing=False'):
        checkpoint_data_fingerprint(frame, y)
    assert checkpoint_data_fingerprint(frame, y, required=False) is None


@pytest.mark.parametrize('storage', ['nullable', 'categorical', 'sparse', 'arrow'])
def test_single_integer_column_retains_full_width(storage):
    counts = np.array([2**64 - 1, 2**64 - 2], dtype=np.uint64)
    if storage == 'arrow':
        pa = pytest.importorskip('pyarrow')
        column = pd.arrays.ArrowExtensionArray(pa.array(counts))
    elif storage == 'nullable':
        column = pd.array(counts, dtype='UInt64')
    elif storage == 'categorical':
        column = pd.Categorical(counts)
    else:
        column = pd.arrays.SparseArray(counts, fill_value=counts[0])
    frame = pd.DataFrame({'count': column})
    matrix = FeatureMatrix(frame)
    assert matrix.values.dtype == counts.dtype
    np.testing.assert_array_equal(matrix.values[:, 0], counts)


@pytest.mark.parametrize('storage', ['categorical', 'sparse'])
def test_only_observed_integer_levels_and_fill_values_constrain_projection(storage):
    exact, rounded = 2**53, 2**53 + 1
    for counts in ([exact, exact], [rounded, exact]):
        if storage == 'categorical':
            column = pd.Categorical(counts, categories=[exact, rounded])
        else:
            column = pd.arrays.SparseArray(counts, fill_value=rounded)
        frame = pd.DataFrame({'count': column, 'signal': [0., 1.]})
        assert frame.to_numpy()[:, 0].tolist() == [float(exact)] * 2
        if rounded in counts:
            with pytest.raises(ValueError, match='checkpointing=False'):
                FeatureMatrix(frame)
        else:
            assert FeatureMatrix(frame).values[:, 0].tolist() == counts


@pytest.mark.parametrize('storage', ['sparse-category-levels', 'sparse-fill'])
@pytest.mark.filterwarnings('ignore:Allowing arbitrary scalar fill_value in SparseDtype is deprecated:FutureWarning')
def test_integer_matrix_preserves_sparse_observations(storage):
    if storage == 'sparse-category-levels':
        counts = np.array([0, 2**53 + 1], dtype=np.uint64)
        levels = pd.Index(pd.arrays.SparseArray(counts, fill_value=0))
        column = pd.Categorical.from_codes([0, 1], categories=levels)
    else:
        try:
            dtype = pd.SparseDtype('uint64', -1)
        except ValueError:
            # Newer pandas requires the fill itself to fit the subtype.
            dtype = pd.SparseDtype('uint64', np.uint64(2**64 - 1))
        column = pd.arrays.SparseArray(np.array([0, dtype.fill_value], dtype=object), dtype=dtype)
    frame = pd.DataFrame({'count': column, 'other': np.array([0, 1], dtype=np.uint64)})
    observed = int(column[1])
    dense = frame.to_numpy()
    assert dense.dtype == np.dtype('uint64')
    if int(dense[1, 0]) == observed:
        assert int(FeatureMatrix(frame).values[1, 0]) == observed
    else:
        with pytest.raises(ValueError, match='checkpointing=False'):
            FeatureMatrix(frame)
        assert checkpoint_data_fingerprint(frame, [0, 1], required=False) is None


@pytest.mark.parametrize('fill', [np.nan, .5, -1., .1])
@pytest.mark.filterwarnings('ignore:Allowing arbitrary scalar fill_value in SparseDtype is deprecated:FutureWarning')
@pytest.mark.filterwarnings('ignore:invalid value encountered in cast:RuntimeWarning')
def test_sparse_fill_preserves_its_actual_row_value(fill):
    subtype = 'uint64' if fill == -1 else 'float32' if fill == .1 else 'int8'
    try:
        sparse = pd.arrays.SparseArray([2, 3, fill, 4], dtype=pd.SparseDtype(subtype, fill))
    except (TypeError, ValueError):
        pytest.skip('This pandas version rejects the fill at construction.')
    frame = pd.DataFrame({'count': sparse, 'other': np.ones(4, dtype=subtype)})
    observed = float(sparse[2])
    actual = frame.to_numpy()[2, 0].item()
    if actual == observed or (np.isnan(actual) and np.isnan(observed)):
        np.testing.assert_equal(FeatureMatrix(frame).values[2, 0], actual)
    else:
        with pytest.raises(ValueError, match='checkpointing=False'):
            FeatureMatrix(frame)
        assert checkpoint_data_fingerprint(frame, [0, 1, 0, 1], required=False) is None
    # An unused fill does not change the represented observations.
    np.testing.assert_array_equal(FeatureMatrix(frame.iloc[[0, 1, 3]]).values[:, 0], [2, 3, 4])


def test_independent_frame_export_supplies_checkpoint_values():
    exported = np.array([[5., 6.], [7., 8.]])
    calls = []

    class ExportedFrame(pd.DataFrame):
        @property
        def __array_interface__(self):
            calls.append('interface')
            return exported.__array_interface__

    frame = ExportedFrame({'count': [2**53 + 1, 2**53], 'signal': [0., 1.]})
    matrix = FeatureMatrix(frame)
    assert calls == ['interface']
    assert matrix.names == ('count', 'signal')
    np.testing.assert_array_equal(matrix.values, exported)
    expected = pd.DataFrame(exported, columns=frame.columns, copy=False)
    y = np.array([0, 1])
    assert checkpoint_data_fingerprint(frame, y) == checkpoint_data_fingerprint(expected, y)
    assert calls == ['interface', 'interface']
