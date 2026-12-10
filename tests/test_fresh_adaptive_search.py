"""Ordinary fixed-fold CV and held-out prediction with a custom frozen consumer."""
import copyreg
from io import BytesIO
import json
from pathlib import Path
import pickle
import sys

from joblib import parallel_config
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)
from adaptive_search import AdaptiveSearchConfig, run_adaptive_search
from cv_checkpoint import CheckpointError
from search_support import new_run_directory


def _restore_head(payload):
    return FrozenEstimator(pickle.loads(payload))


def _store_head(head):
    # A separately serialized predictor has its own coefficient buffer.
    return _restore_head, (pickle.dumps(head.estimator, protocol=5),)


class BatchCalibratedMargin(ClassifierMixin, BaseEstimator):
    fits = []
    held_out_predictions = []

    def __init__(self, head, held_out_only=False, lambd=4., gamma=4.):
        self.head = head
        self.held_out_only = held_out_only
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.fits.append(tuple(X[:, 1]))
        return self

    def predict(self, X):
        held_out = np.all(X[:, 1] >= 100)
        if (self.lambd, self.gamma) != (4., 4.):
            prediction = (X[:, 0] > 2.).astype(int)
        elif self.held_out_only and not held_out:
            prediction = self.head.predict(X[:, :1])
        else:
            stream = BytesIO()
            writer = pickle.Pickler(stream, protocol=5)
            writer.dispatch_table = {**copyreg.dispatch_table, FrozenEstimator: _store_head}
            writer.dump((self.head, self.head.estimator.coef_))
            reader, coef = pickle.loads(stream.getvalue())
            coef *= -1.
            prediction = reader.predict(X[:, :1])
        if held_out:
            self.held_out_predictions.append(prediction.copy())
        return prediction


@pytest.fixture
def study(monkeypatch):
    monkeypatch.setattr(BatchCalibratedMargin, 'fits', [])
    monkeypatch.setattr(BatchCalibratedMargin, 'held_out_predictions', [])
    pretraining = np.array([[-3.], [-1.], [1.], [3.]])
    head = LogisticRegression(fit_intercept=False).fit(pretraining, pretraining[:, 0] > 0.)
    model = Pipeline([('ensemble', BatchCalibratedMargin(FrozenEstimator(head)))])
    values = np.array([-3., -1., 1., 1., 1., -1., -3., 3., 3., 3., -1., -3.])
    X = np.column_stack((values, np.arange(len(values))))
    y = (values > 0.).astype(int)
    test = np.column_stack(([-2., 1., -1., 3., .25], np.arange(100, 105)))
    test_y = np.array([0, 1, 0, 1, 0])
    grid = {'ensemble__lambd': [1., 4., 16.], 'ensemble__gamma': [1., 4., 16.]}
    return model, grid, X, y, test, test_y, list(KFold(3).split(X))


def _run(study, directory, **options):
    model, grid, X, y, test, test_y, folds = study
    return run_adaptive_search(model, grid, X, y, test, test_y, iter(folds), directory,
                               config=AdaptiveSearchConfig(refine=False), **options)


def _contents(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('held_out_only', [False, True], ids=['cv-and-held-out', 'held-out-only'])
def test_fresh_search_matches_ordinary_folds_winner_and_prediction(tmp_path, study, jobs, held_out_only):
    model, grid, X, y, test, test_y, folds = study
    model.set_params(ensemble__held_out_only=held_out_only)
    original_coef = model['ensemble'].head.estimator.coef_.copy()
    # The initial winner sits on the upper lambd edge.
    initial_grid = {**grid, 'ensemble__lambd': [1., 4.]}
    directory = new_run_directory(tmp_path / 'fresh')
    result = _run((model, initial_grid, X, y, test, test_y, folds), directory,
                  checkpointing=False, jobs=jobs)
    actual = result['cv_results']
    np.testing.assert_array_equal(model['ensemble'].head.estimator.coef_, original_coef)
    assert type(result['model']['ensemble'].head) is FrozenEstimator
    assert BatchCalibratedMargin.fits.count(tuple(X[:, 1])) == 1
    if jobs == 1:
        for train, _ in folds:
            assert BatchCalibratedMargin.fits.count(tuple(X[train, 1])) == len(actual['params'])
        assert len(BatchCalibratedMargin.fits) == 1 + len(folds) * len(actual['params'])
    predictions = list(BatchCalibratedMargin.held_out_predictions)

    # Replay the same floating-point coordinates independently. A logarithmic
    # extension can differ from 16 by a last bit between math libraries.
    levels = sorted({params['ensemble__lambd'] for params in actual['params']})
    np.testing.assert_allclose(levels, [1., 4., 16.], rtol=1e-14)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        oracle = GridSearchCV(model, {**grid, 'ensemble__lambd': levels}, scoring='accuracy',
                              cv=folds, n_jobs=jobs, error_score='raise').fit(X, y)
    expected = oracle.predict(test)
    np.testing.assert_array_equal(expected, [0, 1, 0, 1, 1])
    np.testing.assert_array_equal(predictions, [expected])
    assert oracle.best_params_ == {'ensemble__lambd': 4., 'ensemble__gamma': 4.}
    assert [oracle.cv_results_[f'split{i}_test_score'][0] for i in range(3)] == [.5, .75, 1.]
    order = [oracle.cv_results_['params'].index(params) for params in actual['params']]
    assert sorted(order) == list(range(len(oracle.cv_results_['params'])))
    for key in ['mean_test_score', 'std_test_score', *(f'split{i}_test_score' for i in range(3))]:
        np.testing.assert_array_equal(actual[key], oracle.cv_results_[key][order])
    assert result['review']['state'] == 'accepted'
    assert [stage['new_candidates'] for stage in result['stages']] == [6, 3]
    assert result['selected_search'] is result['coarse_search']
    assert result['selected_search'] is not result['last_search']
    assert result['selection']['parameters'] == oracle.best_params_
    assert result['completed']['held_out_accuracy'] == np.mean(expected == test_y)

    assert json.loads((directory / 'status.json').read_bytes())['state'] == 'completed'
    assert json.loads((directory / 'completed.json').read_bytes())['held_out_accuracy'] == .8
    stage = json.loads((directory / 'coarse-cv.json').read_bytes())
    assert 'fresh_cv' in stage and 'checkpoint' not in stage
    assert not (directory / 'cv-checkpoints').exists()


def test_default_guard_and_fresh_output_are_isolated(tmp_path, study):
    guarded = new_run_directory(tmp_path / 'guarded')
    with pytest.raises(CheckpointError, match='ensemble'):
        _run(study, guarded)
    assert not (guarded / 'cv-checkpoints').exists()
    assert BatchCalibratedMargin.fits == []

    fresh = new_run_directory(tmp_path / 'fresh')
    for directory in (fresh, new_run_directory(tmp_path / 'independent')):
        BatchCalibratedMargin.fits.clear()
        result = _run(study, directory, checkpointing=False)
        assert len(BatchCalibratedMargin.fits) == len(result['cv_results']['params']) * len(study[-1]) + 1
        assert not (directory / 'cv-checkpoints').exists()
    assert len(BatchCalibratedMargin.held_out_predictions) == 2
    before = _contents(fresh)
    BatchCalibratedMargin.fits.clear()
    with pytest.raises(FileExistsError, match='new run directory'):
        _run(study, fresh, checkpointing=False)
    assert not BatchCalibratedMargin.fits and len(BatchCalibratedMargin.held_out_predictions) == 2
    assert _contents(fresh) == before


def test_fresh_invocation_preserves_a_completed_checkpoint_run(tmp_path, monkeypatch, study):
    from test_final_thread_preflight import Workflow

    guarded = Workflow(tmp_path, monkeypatch)
    original = guarded.run()
    assert original['completed']['held_out_accuracy'] == 1.
    directory = original['run_dir']
    assert (directory / 'cv-checkpoints').is_dir()
    before = _contents(directory)
    with pytest.raises(FileExistsError, match='new run directory'):
        _run(study, directory, checkpointing=False)
    assert _contents(directory) == before
    assert not BatchCalibratedMargin.fits and not BatchCalibratedMargin.held_out_predictions
    held_out_count = guarded.held_out_count
    assert guarded.run(resume=True)['resumed_completed']
    assert guarded.held_out_count == held_out_count


@pytest.mark.parametrize('option', ['resume', 'reuse_equivalent_folds', 'pair_recovery'])
def test_fresh_mode_rejects_checkpoint_only_options_before_fit(tmp_path, study, option):
    directory = new_run_directory(tmp_path / 'fresh')
    with pytest.raises(ValueError, match='checkpointing'):
        _run(study, directory, checkpointing=False, **{option: True})
    assert not BatchCalibratedMargin.fits and not BatchCalibratedMargin.held_out_predictions
    assert not _contents(directory) and not (directory / 'cv-checkpoints').exists()
