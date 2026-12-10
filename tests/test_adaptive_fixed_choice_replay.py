"""Grid positions distinguish fixed scientific choices with identical JSON displays."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GridSearchCV, KFold

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import cv_checkpoint
from adaptive_search import AdaptiveSearchConfig, run_adaptive_search
from runtime_test_support import synthetic_runtime
from search_support import new_run_directory


class Calibration(BaseEstimator):
    def __init__(self, decay=1.):
        self.decay = decay


def decay(setting):
    if isinstance(setting, Calibration):
        return setting.decay
    if isinstance(setting, dict):
        return setting['decay'][0]
    if isinstance(setting, np.ndarray):
        return setting[0]
    return setting


class Sensor(ClassifierMixin, BaseEstimator):
    def __init__(self, calibration=1., gamma=1., lambd=1.):
        self.calibration, self.gamma, self.lambd = calibration, gamma, lambd

    def fit(self, X, y):
        self.cutoff_ = float(np.exp(-decay(self.calibration))) + abs(self.gamma - 1.)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.classes_[(X[:, 0] > self.cutoff_ + self.lambd * X[:, 1]).astype(int)]


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('form', ['scalar', 'nested', 'array', 'estimator'])
def test_rebuild_selected_fixed_choice_and_all_cv_rows(tmp_path, monkeypatch, checkpointing, form):
    monkeypatch.setattr(cv_checkpoint, 'runtime_fingerprint',
                        lambda **kwargs: synthetic_runtime(source='fixed-choice-replay'))
    half = np.float16(1.)
    if form == 'nested':
        marker = 'A' if checkpointing else b'A'
        choices = [{'decay': (half,), 'instrument': marker}, {'decay': [1.], 'instrument': marker}]
    elif form == 'array':
        choices = [np.array([half]), np.array([1.])]
    elif form == 'estimator':
        choices = [Calibration(half), Calibration(1.)]
    else:
        choices = [half, 1.]
    cutoff = float(np.exp(-half))
    gap = cutoff - float(np.exp(-1.))

    def data(noise):
        shift = np.repeat(np.tile([-.1, 0., .1], 3), len(noise))
        offset = np.tile(noise, 9) * gap
        return np.column_stack((cutoff + shift + offset, shift)), (offset > 0).astype(int)

    X, y = data([-.4, .4, -.7, .7])
    held, truth = data([-.25, .5])
    folds = list(KFold(2).split(X))
    grid = dict(lambd=[.5, 1., 2.], gamma=[.5, 1., 2.], calibration=choices)
    oracle = GridSearchCV(Sensor(), grid, cv=folds, scoring='accuracy', error_score='raise').fit(X, y)
    folder = new_run_directory(tmp_path / 'run')

    def run(resume=False):
        return run_adaptive_search(Sensor(), grid, X, y, held, truth, folds, folder,
                                   config=AdaptiveSearchConfig(prefix='', refine=False), jobs=1,
                                   checkpointing=checkpointing, resume=resume, error_policy='raise')

    first = run()
    for result in ([first, run(resume=True)] if checkpointing else [first]):
        assert result['selection']['grid_choice_indices'] == {'calibration': 0}
        winner = result['selection']['parameters']
        assert type(decay(winner['calibration'])) is np.float16
        if form == 'nested':
            assert type(winner['calibration']['decay']) is tuple
            assert winner['calibration']['instrument'] == marker
        model = clone(Sensor()).set_params(**winner).fit(X, y)
        np.testing.assert_array_equal(model.predict(held), oracle.predict(held))
        assert model.score(held, truth) == result['completed']['held_out_accuracy'] == 1.
        for field in ('selection', 'completed', 'refit'):
            assert type(decay(result[field]['parameters']['calibration'])) is np.float16
        assert type(decay(result['policy_state']['best_parameters']['calibration'])) is np.float16
        for i, (actual, expected) in enumerate(zip(result['cv_results']['params'], oracle.cv_results_['params'])):
            assert type(decay(actual['calibration'])) is type(decay(expected['calibration']))
            assert result['cv_results']['mean_test_score'][i] == oracle.cv_results_['mean_test_score'][i]
            assert type(decay(result['stages'][0]['parameters'][i]['calibration'])) is type(decay(expected['calibration']))
    public = json.loads((folder / 'selection.json').read_bytes())
    assert public['grid_choice_indices'] == {'calibration': 0}
    stages = json.loads((folder / 'coarse-cv.json').read_bytes())
    assert [p['calibration'] for p in stages['grid_choice_indices']] == [0] * 9 + [1] * 9
    if checkpointing:
        handoff = json.loads((folder / 'cv-checkpoints/finalization/handoff.json').read_bytes())
        assert handoff['payload']['selection']['grid_choice_indices'] == {'calibration': 0}
        receipt = folder / 'cv-checkpoints/artifacts/completed.json'
        previous = receipt.read_bytes()
        grid['calibration'] = list(reversed(choices))
        with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
            run(resume=True)
        assert receipt.read_bytes() == previous
        if form == 'nested':
            grid['calibration'] = [{'decay': (half,), 'instrument': b'A'}]
            with pytest.raises(cv_checkpoint.CheckpointError, match='Unsupported reusable parameter identity: bytes'):
                run(resume=True)
            assert receipt.read_bytes() == previous
