"""Keep the submitted layout of fixed calibration choices through adaptive stages."""
from pathlib import Path
import sys

import numpy as np
import pytest
from runtime_test_support import synthetic_runtime
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from ensemble_dwd import EnsembleKernelDWD

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

from adaptive_search import AdaptiveSearchConfig, _own_frozen_grid, next_search_stage, run_adaptive_search
import cv_checkpoint
from cv_checkpoint import CheckpointError, CheckpointedCV
from numerical_confirmation import NumericalConfirmationConfig, _slice_results, run_numerical_confirmation
from planner_choices import parameter_hash
from ratio_refinement import RatioRefinementConfig, next_ratio_stage
from search_support import bare_parameters, new_run_directory


class ChannelCalibration(ClassifierMixin, BaseEstimator):
    def __init__(self, corrections=None, lambd=2., gamma=2.):
        self.corrections = corrections
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.offsets_ = self.corrections.sum(axis=0)
        return self

    def predict(self, X):
        if self.lambd != 2. or self.gamma != 2.:
            return np.full(len(X), self.classes_[0])
        return self.classes_[((X - self.offsets_).mean(axis=1) > 0).astype(int)]


class CorrectChannels(TransformerMixin, BaseEstimator):
    def __init__(self, corrections=None):
        self.corrections = corrections

    def fit(self, X, y=None):
        self.offsets_ = self.corrections.sum(axis=0)
        return self

    def transform(self, X):
        return X - self.offsets_


def tables():
    raw = np.full((6, 1024), .1, dtype=np.float32)
    raw[:, 0], raw[:, -1] = 1e6, -1e6
    return [raw.T[:, ::2], np.full((1024, 3), 110. / 1024, dtype=np.float32)]


@pytest.mark.parametrize('jobs', [1, 2])
def test_guarded_calibration_completes_once_and_replays_equivalent_design(tmp_path, jobs):
    X = np.repeat(np.tile([100., 105., 120., 130.], 8)[:, None], 3, axis=1)
    y = np.tile([0, 1, 1, 1], 8)
    held = np.repeat(np.array([99., 104., 108., 111.])[:, None], 3, axis=1)
    truth = np.array([0, 1, 1, 1])
    folds = list(KFold(2).split(X))
    grid = dict(corrections=tables(), lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    oracle = GridSearchCV(ChannelCalibration(), grid, cv=folds, scoring='accuracy',
                          n_jobs=1, error_score='raise').fit(X, y)
    folder = new_run_directory(tmp_path / 'run')

    def run(choices, *, resume=False):
        return run_adaptive_search(ChannelCalibration(), {**grid, 'corrections': choices},
                                   X, y, held, truth, folds, folder, jobs=jobs, resume=resume,
                                   config=AdaptiveSearchConfig(prefix='', refine=False),
                                   error_policy='raise')

    result = run(grid['corrections'])
    assert [s['name'] for s in result['stages']] == ['coarse']
    assert result['stages'][0]['checkpoint']['new_folds'] == 36
    assert result['selection']['parameters']['corrections'] is oracle.best_params_['corrections']
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(result['cv_results'][key], oracle.cv_results_[key])
    np.testing.assert_array_equal(result['model'].offsets_, oracle.best_estimator_.offsets_)
    np.testing.assert_array_equal(result['model'].predict(held), oracle.predict(held))
    assert result['completed']['held_out_accuracy'] == oracle.score(held, truth)

    def receipts():
        return {p.name: p.read_bytes() for p in (folder / 'cv-checkpoints/folds').glob('*.json')}

    saved = receipts()
    assert len(saved) == 36
    assert run(tables(), resume=True)['resumed_completed']
    changed = tables()
    changed[0] = changed[0].copy(order='F')  # Equal values, different strides and owner.
    with pytest.raises(CheckpointError, match='identity'):
        run(changed, resume=True)
    assert receipts() == saved


def test_pending_policy_and_shortlist_keep_choices_and_own_evidence():
    value = tables()[0]
    nested = {'channels': [value]}
    grid = dict(calibration=[nested], lambd=[1., 2., 4.], gamma=[1., 2., 4.],
                sv_selection_ratio=[.25, .5, .75])
    config = AdaptiveSearchConfig(prefix='', top_k=1)
    empty = dict(params=[], mean_test_score=[], split0_test_score=[], split1_test_score=[])
    coarse = next_search_stage(empty, grid, config)
    coarse['state']['evidence_copy_probe'] = value
    replay = next_search_stage(empty, grid, config, coarse['state'])
    assert not np.shares_memory(replay['state']['evidence_copy_probe'], value)
    candidate = replay['candidates'][0]
    assert candidate is not coarse['candidates'][0]
    assert candidate['calibration'] is not nested
    assert candidate['calibration']['channels'] is not nested['channels']
    assert candidate['calibration']['channels'][0] is value

    candidates = replay['candidates']
    scores = np.array([float(p['lambd'] == p['gamma'] == 2. and p['sv_selection_ratio'] == .5)
                       for p in candidates])
    results = dict(params=candidates, mean_test_score=scores, split0_test_score=scores,
                   split1_test_score=scores)
    ratio = next_ratio_stage(results, grid, config, RatioRefinementConfig())
    partial = next_ratio_stage(results, grid, config, RatioRefinementConfig(), ratio['state'])
    assert partial['candidates']
    assert [parameter_hash(p) for p in partial['candidates']] == [
        parameter_hash(p) for p in ratio['candidates']]
    assert all(p['calibration']['channels'][0] is value for p in partial['candidates'])
    shortlist = _slice_results(results, [0], [candidate])
    assert shortlist['params'][0]['calibration']['channels'][0] is value
    assert not np.shares_memory(shortlist['split0_test_score'], scores)


def test_equal_hash_owned_and_view_choices_still_require_distinct_identities():
    owned = np.arange(6.)
    view = owned.view()
    assert parameter_hash(owned) == parameter_hash(view)
    with pytest.raises(CheckpointError, match='same joblib hash'):
        _own_frozen_grid(ChannelCalibration(), {'corrections': [owned, view]})


def test_higher_budget_uses_the_original_strided_shortlist(tmp_path, monkeypatch):
    monkeypatch.setattr(cv_checkpoint, 'runtime_fingerprint', lambda **kw: synthetic_runtime())
    x = np.tile([-2., -1., 1., 2.], 8)
    X, y = np.column_stack((x, x*x)), (x > 0).astype(int)
    folds = list(KFold(2).split(X))
    first = np.arange(24.).reshape(4, 6).T[:, ::2]
    second = (first + 1.).copy()
    pipeline = Pipeline([('correct', CorrectChannels()), ('ensemble', EnsembleKernelDWD(
        M=1, theta=.75, sv_selection_ratio=.75, lambd=.05, gamma=.5, random_state=42,
        max_iter=2, stopping='fixed'))])
    folder = new_run_directory(tmp_path / 'confirmation')
    with CheckpointedCV(folder, pipeline, X, y, folds, error_policy='raise') as original:
        coarse = original.search({'correct__corrections': [first, second]}, stage='coarse')
        parent_identity = original.identity_sha256
    parameters = [bare_parameters(p) for p in coarse.cv_results_['params']]
    rows = [dict(params=p, stage='coarse', stage_index=i) for i, p in enumerate(parameters)]
    report = run_numerical_confirmation(
        pipeline=pipeline, results={**coarse.cv_results_, 'params': parameters}, rows=rows,
        searches={'coarse': coarse}, folds=folds, X=X, y=y, run_dir=folder,
        config=NumericalConfirmationConfig(max_iter=4, top_k=2),
        search_config=AdaptiveSearchConfig(), jobs=1, error_policy='raise',
        parent_identity=parent_identity)
    assert report['checkpoint_summary']['new_folds'] == 4
    assert {item['parameter_hash'] for item in report['shortlist']} == {
        parameter_hash(p) for p in parameters}
