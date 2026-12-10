"""Dtype-sensitive stock pipelines can select different models on the same feature values."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Binarizer, Normalizer, StandardScaler
from sklearn.svm import SVC

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)
import adaptive_search
from search_support import new_run_directory


def _project(frame):
    """Independently build the common-dtype frame used in these numeric studies."""
    projected = pd.DataFrame(frame.to_numpy(), columns=frame.columns)
    for name in frame:
        np.testing.assert_array_equal(projected[name], frame[name])
    return projected


@pytest.fixture
def scored_predictions(monkeypatch):
    predictions = []
    score = adaptive_search.accuracy_score

    def observe(y, predicted):
        predictions.append(np.array(predicted, copy=True))
        return score(y, predicted)

    monkeypatch.setattr(adaptive_search, 'accuracy_score', observe)
    return predictions


def _run(root, model, grid, train, y, held, folds, checkpointing):
    directory = new_run_directory(root / ('checkpoint' if checkpointing else 'fresh'))
    # The normalizer scores perfectly across its grid. One outward round suffices here.
    config = adaptive_search.AdaptiveSearchConfig(prefix='svc__', regularization='C',
                                                  refine=False, plateau_rounds=1)
    return adaptive_search.run_adaptive_search(
        model, grid, train, y[:len(train)], held, y[len(train):], folds, directory,
        config=config, jobs=1, error_policy='raise', checkpointing=checkpointing)


@pytest.mark.parametrize('checkpointing', [True, False], ids=['checkpoint', 'fresh'])
def test_normalizer_returned_model_reproduces_the_scored_vector(tmp_path, scored_predictions, checkpointing):
    # Normalizer treats the small positive value differently in float32 and float64.
    code = np.tile(np.array([0., 4e-7], dtype=np.float32), 24)
    frame = pd.DataFrame({'code': code, 'measurement': np.linspace(-1., 1., len(code))})
    y = (code > 0).astype(int)
    train, held = frame.iloc[:40], frame.iloc[40:]
    stage = Pipeline([('normalize', Normalizer()), ('scale', StandardScaler())])
    features = ColumnTransformer([('code', stage, ['code'])])
    model = Pipeline([('features', features), ('svc', SVC(random_state=1))])
    grid = {'svc__C': [.25, 1.], 'svc__gamma': [.25, 1.]}
    folds = list(StratifiedKFold(2).split(train, y[:len(train)]))

    result = _run(tmp_path, model, grid, train, y, held, folds, checkpointing)
    fitted = result['model']
    assert type(fitted) is Pipeline
    raw = fitted.predict(held)
    projected = fitted.predict(_project(held))
    prediction = adaptive_search.predict_adaptive_result(result, held)
    assert len(scored_predictions) == 1
    np.testing.assert_array_equal(prediction, scored_predictions[0])
    np.testing.assert_array_equal(prediction, projected if checkpointing else raw)
    np.testing.assert_array_equal(prediction, y[len(train):])
    assert result['completed']['held_out_accuracy'] == np.mean(prediction == y[len(train):])
    if checkpointing:
        np.testing.assert_array_equal(raw, np.zeros_like(prediction))


def test_binarizer_folds_winners_and_predictions_match_each_input_mode(tmp_path, scored_predictions):
    signal = np.tile(np.array([0, 1, 2], dtype=np.float32), 60)
    rng = np.random.default_rng(4)
    margin = rng.normal(size=len(signal))
    y = (np.sin(2.1 * margin) + .8 * (2 * (signal == 2) - 1)
         + .45 * rng.normal(size=len(signal)) > 0).astype(int)
    frame = pd.DataFrame({'signal': signal, 'margin': margin})
    train, held = frame.iloc[:144], frame.iloc[144:]
    train_projected, held_projected = _project(train), _project(held)
    # The threshold is between the native and projected scaled upper levels.
    stage = Pipeline([('scale', StandardScaler()), ('cut', Binarizer(threshold=1.22474486))])
    features = ColumnTransformer([('signal', stage, ['signal']), ('margin', 'passthrough', ['margin'])])
    model = Pipeline([('features', features), ('svc', SVC(random_state=63))])
    levels = [.01, .1, 1., 10., 100.]
    grid = {'svc__C': levels, 'svc__gamma': levels}
    folds = list(KFold(3).split(train))
    winners = []

    for checkpointing in (True, False):
        result = _run(tmp_path, model, grid, train, y, held, folds, checkpointing)
        oracle = GridSearchCV(model, grid, scoring='accuracy', cv=folds, n_jobs=1, error_score='raise')
        oracle.fit(train_projected if checkpointing else train, y[:len(train)])
        actual, expected = result['cv_results'], oracle.cv_results_
        order = [expected['params'].index(params) for params in actual['params']]
        assert sorted(order) == list(range(len(expected['params'])))
        for i in range(len(folds)):
            key = f'split{i}_test_score'
            np.testing.assert_array_equal(actual[key], expected[key][order])
        assert np.count_nonzero(expected['rank_test_score'] == 1) == 1
        assert result['selection']['parameters'] == oracle.best_params_
        winners.append(oracle.best_params_)

        fitted = result['model']
        raw, projected = fitted.predict(held), fitted.predict(held_projected)
        prediction = adaptive_search.predict_adaptive_result(result, held)
        np.testing.assert_array_equal(raw, oracle.predict(held))
        np.testing.assert_array_equal(projected, oracle.predict(held_projected))
        np.testing.assert_array_equal(prediction, projected if checkpointing else raw)
        np.testing.assert_array_equal(prediction, scored_predictions[-1])
        assert result['completed']['held_out_accuracy'] == np.mean(prediction == y[len(train):])
        if checkpointing:
            assert np.any(raw != projected)

    assert len(scored_predictions) == 2
    assert winners[0] != winners[1]
