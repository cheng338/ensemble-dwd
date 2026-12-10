"""Precomputed similarities at the checkpoint fold, cache and final boundaries."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from test_phase_threads import adaptive_search, cv_checkpoint, observed_runtime, synthetic_native_pools
from final_recovery import recover_final_fit
from search_support import new_run_directory


class ParzenClassifier(ClassifierMixin, BaseEstimator):
    """A permissive pairwise classifier can return plausible scores for wrong columns."""
    def __init__(self, lambd=1., gamma=1.):
        self.lambd = lambd
        self.gamma = gamma

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.pairwise = True
        return tags

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.by_class_ = [np.flatnonzero(y == label) for label in self.classes_]
        return self

    def predict(self, X):
        left, right = [(np.asarray(X)[:, ids] ** self.gamma).mean(axis=1) for ids in self.by_class_]
        return self.classes_[(right > self.lambd * left).astype(int)]


def study(seed):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(30, 2))
    y = (features[:, 0] + .8 * rng.normal(size=len(features)) > 0).astype(int)
    held_out = rng.normal(size=(16, 2))
    y_test = (held_out[:, 0] + .8 * rng.normal(size=len(held_out)) > 0).astype(int)

    def gram(rows):
        return np.exp(-np.sum((rows[:, None] - features[None, :])**2, axis=2))

    return gram(features), y, gram(held_out), y_test, list(KFold(3, shuffle=True, random_state=23).split(features))


@pytest.fixture(autouse=True)
def small_runtime(monkeypatch):
    monkeypatch.setattr(cv_checkpoint, 'runtime_fingerprint', observed_runtime)
    monkeypatch.setattr(cv_checkpoint, '_native_pool_fingerprint', synthetic_native_pools)


@pytest.mark.parametrize('seed,winner,state', [(34, .1, 'needs_review'), (35, 1., 'accepted')])
def test_checkpoint_pairwise_selection_and_replay(tmp_path, seed, winner, state):
    X, y, held_out, y_test, folds = study(seed)
    grid = {'lambd': [.6, 1., 1.6], 'gamma': [.1, 1., 10.]}
    oracle = GridSearchCV(ParzenClassifier(), grid, cv=folds, scoring='accuracy', error_score='raise').fit(X, y)
    config = adaptive_search.AdaptiveSearchConfig(prefix='', refine=False, max_expansions=0)
    run_dir = new_run_directory(tmp_path / 'run')
    args = (ParzenClassifier(), grid, X, y, held_out, y_test, folds, run_dir)
    result = adaptive_search.run_adaptive_search(*args, config=config)
    assert result['selection']['parameters'] == oracle.best_params_ == {'gamma': winner, 'lambd': 1.}
    assert result['review']['state'] == state
    for fold in range(len(folds)):
        key = f'split{fold}_test_score'
        np.testing.assert_array_equal(result['cv_results'][key], oracle.cv_results_[key])
    replay = adaptive_search.run_adaptive_search(*args, config=config, resume=True)
    assert replay['review']['state'] == state
    if state == 'accepted':
        assert replay['resumed_completed']
        assert result['completed']['held_out_accuracy'] == replay['completed']['held_out_accuracy'] == oracle.score(held_out, y_test)
    else:
        assert result['completed'] is replay['completed'] is None
        assert not (run_dir / 'cv-checkpoints/finalization/handoff.json').exists()


def test_pairwise_accepted_handoff_recovers_with_full_training_columns(tmp_path, monkeypatch):
    X, y, held_out, y_test, folds = study(35)
    grid = {'lambd': [.6, 1., 1.6], 'gamma': [.1, 1., 10.]}
    run_dir = new_run_directory(tmp_path / 'run')
    config = adaptive_search.AdaptiveSearchConfig(prefix='', refine=False, max_expansions=0)
    publish = adaptive_search.publish_final_handoff

    def stop(*args, **kwargs):
        publish(*args, **kwargs)
        raise KeyboardInterrupt('after accepted selection')

    monkeypatch.setattr(adaptive_search, 'publish_final_handoff', stop)
    with pytest.raises(KeyboardInterrupt, match='after accepted selection'):
        adaptive_search.run_adaptive_search(ParzenClassifier(), grid, X, y, held_out, y_test,
                                            folds, run_dir, config=config)
    args = (ParzenClassifier(), X, y, held_out, y_test, run_dir, tmp_path / 'attempt')
    recovered = recover_final_fit(*args, final_native_threads=1)
    expected = ParzenClassifier().fit(X, y).score(held_out, y_test)
    assert recovered['completed']['held_out_accuracy'] == expected
    assert recovered['completed']['cv_fits_performed'] == 0
    replay = recover_final_fit(*args, final_native_threads=1, resume=True)
    assert replay['resumed_completed'] and replay['completed'] == recovered['completed']


class CheckAnchors(TransformerMixin, BaseEstimator):
    def __init__(self, pairwise=False):
        self.pairwise = pairwise

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.pairwise = self.pairwise
        return tags

    def fit(self, X, y):
        self.anchors_ = np.asarray(X)[:, 0] // 12 if self.pairwise else np.arange(12)
        return self

    def transform(self, X):
        values = np.asarray(X)
        rows = values[:, 0] // 12
        if isinstance(X, pd.DataFrame):
            assert X.columns.tolist() == [f'anchor-{i}' for i in self.anchors_]
            np.testing.assert_array_equal(X.index, rows)
            assert values.dtype.isnative
        np.testing.assert_array_equal(values, rows[:, None] * 12 + self.anchors_)
        return values


@pytest.mark.parametrize('named', [True, False], ids=['named', 'cached-array'])
def test_replacement_selects_fold_columns_in_order(tmp_path, named):
    values = np.arange(12**2).reshape(12, 12).astype(np.dtype('i4').newbyteorder('S'))
    X = pd.DataFrame(values, columns=[f'anchor-{i}' for i in range(12)]) if named else values
    y = np.arange(12) % 2
    folds = [(train[::-1], valid[::-1]) for train, valid in KFold(3).split(X)]
    pipe = Pipeline([('anchors', CheckAnchors()), ('model', SVC(kernel='linear', random_state=7))],
                    memory=None if named else str(tmp_path / 'cache'))
    grid = {'anchors': [CheckAnchors(False), CheckAnchors(True)], 'model__C': [.1, 1.]}
    args = (tmp_path / 'run', pipe, X, y, folds)
    with cv_checkpoint.CheckpointedCV(*args) as session:
        first = session.search(grid)
    with cv_checkpoint.CheckpointedCV(*args, resume=True) as session:
        replay = session.search(grid)
    assert first.checkpoint_summary_['new_folds'] == replay.checkpoint_summary_['reused_folds'] == 12
    np.testing.assert_array_equal(first.cv_results_['mean_test_score'], replay.cv_results_['mean_test_score'])


def test_pairwise_fold_refuses_rectangular_training_input(tmp_path):
    X, y, _, _, folds = study(34)
    with cv_checkpoint.CheckpointedCV(tmp_path, ParzenClassifier(), X[:, :-1], y, folds) as session:
        with pytest.raises(ValueError, match='square training matrix'):
            session.search({})
    assert not list((tmp_path / 'cv-checkpoints/folds').glob('*.json'))
