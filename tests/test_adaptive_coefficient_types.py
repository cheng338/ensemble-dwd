"""Supplied coefficient precision in fitting, geometric search and replay."""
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

from adaptive_search import AdaptiveSearchConfig, next_search_stage, run_adaptive_search
from cv_checkpoint import CheckpointError
from ratio_refinement import RatioRefinementConfig, next_ratio_stage
from search_support import json_safe, new_run_directory


class DecayCalibration(ClassifierMixin, BaseEstimator):
    def __init__(self, gamma=1., lambd=1., offset=0., random_state=3):
        self.gamma, self.lambd, self.offset = gamma, lambd, offset
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.cutoff_ = float(np.exp(-self.gamma)) + self.offset
        return self

    def predict(self, X):
        return self.classes_[(X[:, 0] > self.cutoff_ + self.lambd * X[:, 1]).astype(int)]


@pytest.mark.parametrize(('checkpointing', 'jobs', 'seeds'), [
    (False, 1, None), (False, 2, None), (True, 1, None), (True, 2, None), (True, 1, [5, 19]),
])
def test_binary16_decay_matches_all_reference_folds_and_refit(tmp_path, checkpointing, jobs, seeds):
    cutoff = float(np.exp(np.float16(-1)))
    gap = cutoff - float(np.exp(-1.))

    def data(margins):
        noise = np.tile(np.array(margins) * gap, 9)
        shift = np.repeat(np.tile([-.05, 0., .05], 3), len(margins))
        return np.column_stack([cutoff + shift + noise, shift]), (noise > 0).astype(int)

    X, y = data([-.8, -.4, -.2, .2, .4, .8])
    held, truth = data([-.4, -.2, -.1, .1, .2, .4])
    folds = list(KFold(3).split(X))
    grid = dict(gamma=np.array([.5, 1., 2.], dtype=np.float16), lambd=[.5, 1., 2.],
                offset=[0., .75 * gap])
    oracle = GridSearchCV(DecayCalibration(), grid, cv=folds, scoring='accuracy',
                          n_jobs=1, error_score='raise').fit(X, y)
    folder = new_run_directory(tmp_path / 'run')

    def run(resume=False):
        options = {} if seeds is None else dict(cv_seeds=seeds, refit_seed=41)
        return run_adaptive_search(DecayCalibration(), grid, X, y, held, truth, folds, folder,
                                   config=AdaptiveSearchConfig(prefix='', refine=False), jobs=jobs,
                                   checkpointing=checkpointing, error_policy='raise', resume=resume, **options)

    result = run()
    assert result['selection']['parameters'] == oracle.best_params_
    assert result['selection']['parameters']['offset'] == 0.
    assert type(result['model'].gamma) is np.float16
    assert result['selection']['mean_cv_accuracy'] == oracle.best_score_ == 1.
    for fold in range(len(folds)):
        key = f'split{fold}_test_score'
        np.testing.assert_array_equal(result['cv_results'][key], oracle.cv_results_[key])
    np.testing.assert_array_equal(result['model'].predict(held), oracle.predict(held))
    assert result['completed']['held_out_accuracy'] == oracle.score(held, truth) == 1.

    manifest = json.loads((folder / 'run.json').read_bytes())
    assert manifest['initial_coefficient_types'] == {'gamma': ['numpy.float16'] * 3}
    if checkpointing:
        replay = run(resume=True)
        assert replay['resumed_completed']
        assert replay['completed'] == result['completed']
        for section in ('completed', 'selection', 'refit'):
            assert type(replay[section]['parameters']['gamma']) is np.float16
        for params in replay['cv_results']['params']:
            assert type(params['gamma']) is np.float16
        if seeds is not None:
            for record in (result, replay):
                params = record['refit']['refit_parameters']
                assert type(params['gamma']) is np.float16 and params['random_state'] == 41
                fitted = clone(DecayCalibration()).set_params(**params).fit(X, y)
                np.testing.assert_array_equal(fitted.predict(held), oracle.predict(held))
        receipt = folder / 'cv-checkpoints' / 'artifacts' / 'completed.json'
        previous = receipt.read_bytes()
        grid['gamma'] = [float(value) for value in grid['gamma']]
        with pytest.raises(CheckpointError, match='identity'):
            run(resume=True)
        assert receipt.read_bytes() == previous


def scores(parameters):
    values = [float(p['lambd'] == p['gamma'] == 2 and p['sv_selection_ratio'] == .5)
              for p in parameters]
    return dict(params=parameters, mean_test_score=values, split0_test_score=values,
                split1_test_score=values)


def test_geometric_and_ratio_stages_reuse_typed_coordinates():
    grid = dict(lambd=[np.int32(1), 2, np.int64(4)], gamma=np.array([1, 2, 4], dtype=np.float16),
                sv_selection_ratio=[.25, .5, .75])
    config = AdaptiveSearchConfig(prefix='', top_k=1)
    initial = next_search_stage(scores([]), grid, config)['candidates']
    results = scores(initial)
    ratio = RatioRefinementConfig()
    for propose in (lambda state: next_search_stage(results, grid, config, state),
                    lambda state: next_ratio_stage(results, grid, config, ratio, state)):
        stage = propose(None)
        assert stage['candidates']
        replay = propose(json.loads(json.dumps(json_safe(stage['state']))))
        assert replay['candidates'] == stage['candidates']
        for p in initial + stage['candidates'] + replay['candidates']:
            for axis in config.axes:
                original = next((v for v in grid[axis] if float(v) == float(p[axis])), None)
                assert type(p[axis]) is (float if original is None else type(original))


@pytest.mark.parametrize('choices,reason', [
    ([np.float16(1), 1.], 'multiple scalar types'),
    ([1, 1.], 'multiple scalar types'),
    ([np.int64(2**53 + 1)], 'exactly representable'),
    ([True], 'integer or floating-point scalars'),
    ([np.inf], 'finite positive'),
])
def test_ambiguous_or_unrepresentable_axes_fail_before_dispatch(choices, reason):
    with pytest.raises(ValueError, match=reason):
        next_search_stage(scores([]), dict(lambd=[1.], gamma=choices), AdaptiveSearchConfig(prefix=''))
