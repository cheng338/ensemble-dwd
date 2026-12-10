"""Opaque grid values keep their sklearn meaning in fresh adaptive searches."""
from pathlib import Path
import sys

from joblib import hash as joblib_hash
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

from adaptive_search import AdaptiveSearchConfig, next_search_stage, run_adaptive_search
from planner_choices import fresh_planning, parameter_hash
from ratio_refinement import RatioRefinementConfig, next_ratio_stage
from search_support import new_run_directory


class FixedDecision(BaseEstimator):
    def __init__(self, enabled=False):
        self.enabled = enabled

    def __reduce__(self):
        # Serialization loses this setting. Ordinary sklearn cloning retains it.
        return FixedDecision, ()


class ChoiceClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, lambd=1., gamma=1., decision=None, classify=None):
        self.lambd = lambd
        self.gamma = gamma
        self.decision = decision
        self.classify = classify

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        predictions = self.classify(X)
        if self.decision.enabled and self.lambd == self.gamma == 2:
            return predictions
        return 1 - predictions


def test_fresh_grid_fits_distinct_choices_and_preserves_public_objects(tmp_path):
    off, on = FixedDecision(False), FixedDecision(True)
    assert joblib_hash(off) == joblib_hash(on)
    classify = lambda X: X[:, 0] % 2
    X = np.arange(16).reshape(-1, 1)
    y = classify(X)
    a, b = np.arange(8), np.arange(8, 16)
    grid = {'lambd': [1, 2, 4], 'gamma': [1, 2, 4], 'classify': [classify],
            'decision': [off, on, off]}
    result = run_adaptive_search(
        ChoiceClassifier(), grid, X, y, X.copy(), y.copy(), [(a, b), (b, a)],
        new_run_directory(tmp_path / 'search'), checkpointing=False,
        config=AdaptiveSearchConfig(prefix='', refine=False, max_candidates=18))
    assert len(result['cv_results']['params']) == 18
    assert result['selection']['parameters']['decision'] is on
    assert result['selection']['parameters']['classify'] is classify
    assert result['model'].decision.enabled
    assert result['completed']['held_out_accuracy'] == 1.


def test_fresh_ratio_proposals_keep_original_opaque_parameters():
    off, on = FixedDecision(False), FixedDecision(True)
    classify = lambda X: X
    config = AdaptiveSearchConfig(prefix='', top_k=1)
    grid = {'lambd': [1, 2, 4], 'gamma': [1, 2, 4], 'sv_selection_ratio': [.25, .5, .75],
            'decision': [off, on], 'classify': [classify]}
    axes = (*config.axes, 'sv_selection_ratio')
    empty = {'params': [], 'mean_test_score': [], 'split0_test_score': [], 'split1_test_score': []}
    with fresh_planning(grid, axes):
        stage = next_search_stage(empty, grid, config)
        assert parameter_hash(off) != parameter_hash(on)
    with fresh_planning(grid, axes):
        candidates = next_search_stage(empty, grid, config, stage['state'])['candidates']
        assert len(candidates) == 54
        scores = [float(candidate['decision'] is on and candidate['lambd'] == candidate['gamma'] == 2
                        and candidate['sv_selection_ratio'] == .5) for candidate in candidates]
        results = {'params': candidates, 'mean_test_score': scores,
                   'split0_test_score': scores, 'split1_test_score': scores}
        proposal = next_ratio_stage(results, grid, config, RatioRefinementConfig())
        assert proposal['candidates']
        assert all(candidate['decision'] is on and candidate['classify'] is classify
                   for candidate in proposal['candidates'])
    assert parameter_hash(off) == parameter_hash(on) == joblib_hash(on)
