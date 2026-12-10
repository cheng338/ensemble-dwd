"""Keep the observed integer IDs when capturing positional checkpoint inputs."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC

from path_support import extended_path
from test_final_thread_preflight import adaptive_search, new_run_directory
from search_support import FeatureMatrix, checkpoint_data_fingerprint, checkpoint_input


ORIGIN = 1_700_000_000_000_000_000


@pytest.mark.parametrize('rows', [
    lambda value: [[value, .5], [0, 1.]],
    lambda value: ((value, 1j), (0, 2j)),
    lambda value: [range(value, value + 2, 2), [.5]],
    lambda value: [np.array([value], dtype='uint64'), np.array([-1], dtype='int64')],
    lambda value: [pd.Series([value], dtype='Int64'), np.array([.5])],
])
def test_positional_rows_validate_the_actual_dense_dtype(rows):
    exact = rows(ORIGIN)
    matrix = FeatureMatrix(exact).values
    assert matrix.dtype.kind in 'fc'
    assert int(matrix[0, 0].real) == ORIGIN
    rounded = rows(ORIGIN + 1)
    np.testing.assert_array_equal(np.asarray(rounded), matrix)
    with pytest.raises(ValueError, match='loses precision.*checkpointing=False'):
        FeatureMatrix(rounded)
    assert checkpoint_data_fingerprint(rounded, [0, 1], required=False) is None


def test_positional_integer_only_rows_and_exact_mixed_labels_are_preserved():
    rows = [[ORIGIN + 1, ORIGIN + 2], [ORIGIN + 3, ORIGIN + 4]]
    assert FeatureMatrix(rows).values.tolist() == rows
    for role in ('training labels', 'held-out labels'):
        captured = checkpoint_input([ORIGIN + 1, 2.], role)
        assert list(map(int, captured)) == [ORIGIN + 1, 2]


def test_nested_row_reads_its_selected_integer_projection_once():
    class Row:
        reads = 0

        def __array__(self, dtype=None, copy=None):
            self.reads += 1
            assert self.reads == 1
            return np.array([ORIGIN + 1], dtype='int64')

    source = Row()
    with pytest.raises(ValueError, match='loses precision'):
        FeatureMatrix([source, [.5]])
    assert source.reads == 1


def test_arrow_rows_and_table_columns_check_observed_dictionary_values():
    pa = pytest.importorskip('pyarrow')
    levels = pa.array([ORIGIN, ORIGIN + 1], type=pa.int64())
    for observed in (0, 1):
        indices = pa.array([observed, 0], type=pa.int8())
        encoded = pa.DictionaryArray.from_arrays(indices, levels)
        direct = pa.array([levels[observed].as_py(), ORIGIN])
        raw = pa.array([.5, 1.5])
        for column in (encoded, direct):
            sources = [[pa.chunked_array([column]), raw], [column, raw]]
            for make in (pa.table, pa.record_batch):
                table = make([column, raw], names=['id', 'value'])
                sources.append(table)
                with pytest.raises(ValueError, match='Masked features'):
                    FeatureMatrix(make([column, pa.array([.5, None])], names=['id', 'value']))
                if observed:
                    with pytest.raises(ValueError, match='loses precision'):
                        checkpoint_input(table, 'held-out labels')
            for source in sources:
                expected = np.asarray(source)
                assert expected.dtype.kind == 'f'
                if observed:
                    with pytest.raises(ValueError, match='loses precision'):
                        FeatureMatrix(source)
                else:
                    np.testing.assert_array_equal(FeatureMatrix(source).values, expected)


def test_raw_positional_codes_preserve_search_winner_or_refuse_checkpoint(tmp_path):
    rng = np.random.default_rng(1)
    levels = rng.integers(0, 6, 144)
    margin = rng.normal(size=len(levels))
    signal = np.sin(1.6 * margin) + .72 * (-1)**levels + .35 * rng.normal(size=len(levels))
    labels = np.where(signal > 0, 'late', 'early')
    rows = [[ORIGIN + int(code), float(value)] for code, value in zip(levels, margin)]
    train, held = rows[:120], rows[120:]
    y, truth = labels[:120], labels[120:]
    features = ColumnTransformer([
        ('code', OneHotEncoder(dtype='float64', sparse_output=False, handle_unknown='ignore'), [0]),
        ('margin', 'passthrough', [1]),
    ])
    model = Pipeline([('features', features), ('svc', SVC(random_state=63))])
    grid = {'svc__C': [.2, 1., 5.], 'svc__gamma': [.05, .2, 1., 5.]}
    folds = list(StratifiedKFold(3, shuffle=True, random_state=12).split(train, y))
    root = Path(extended_path(tmp_path))

    def run(train, held, name, **options):
        return adaptive_search.run_adaptive_search(
            model, grid, train, y, held, truth, folds,
            new_run_directory(root / name, resume=options.get('resume', False)),
            config=adaptive_search.AdaptiveSearchConfig(
                prefix='svc__', regularization='C', max_expansions=0, refine=False),
            error_policy='raise', **options)

    oracle = GridSearchCV(model, grid, cv=folds, scoring='accuracy', error_score='raise').fit(train, y)
    fresh = run(train, held, 'fresh', checkpointing=False)
    assert fresh['selection']['parameters'] == oracle.best_params_ == {'svc__C': 1., 'svc__gamma': 1.}
    assert fresh['completed']['held_out_accuracy'] == oracle.score(held, truth) == 20 / 24

    safe_train, safe_held = ([[ORIGIN, value] for _, value in group] for group in (train, held))
    for source, safe in ((train, safe_train), (held, safe_held)):
        np.testing.assert_array_equal(np.asarray(safe), np.asarray(source))
    completed = run(safe_train, safe_held, 'saved')
    assert completed['selection']['parameters']['svc__gamma'] == .2
    assert completed['completed']['held_out_accuracy'] == 15 / 24
    saved = {p: p.read_bytes() for p in (root / 'saved').rglob('*') if p.is_file()}
    for training, test in ((train, safe_held), (safe_train, held)):
        with pytest.raises(ValueError, match='loses precision'):
            run(training, test, 'saved', resume=True)
    assert {p: p.read_bytes() for p in (root / 'saved').rglob('*') if p.is_file()} == saved
