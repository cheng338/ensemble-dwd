"""Refit reporting must preserve predictions and the state of the returned model."""
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)
import adaptive_search
from final_recovery import recover_final_fit
from search_support import CandidateEvaluator, eligible_accuracy, new_run_directory


class CalibratedMargin(ClassifierMixin, BaseEstimator):
    calls = []

    def __init__(self, lambd=2., gamma=2., random_state=11):
        self.lambd = lambd
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y):
        self.calls.append(('fit', len(y)))
        self.classes_ = np.unique(y)
        self.margins_ = X[:, 0].copy()
        self.threshold_ = self.margins_.mean() + abs(self.lambd - 2.) + abs(self.gamma - 2.)
        self.rng_ = np.random.default_rng(self.random_state)
        return self

    @property
    def diagnostics_(self):
        # Computing a bootstrap standard error advances the same stream that
        # predict uses to break ties at the fitted decision boundary.
        if not hasattr(self, 'bootstrap_margin_se_'):
            draws = self.rng_.choice(self.margins_, size=(41, len(self.margins_)))
            self.bootstrap_margin_se_ = float(draws.mean(axis=1).std(ddof=1))
        return {'bootstrap_margin_se': self.bootstrap_margin_se_}

    def predict(self, X):
        self.calls.append(('predict', len(X)))
        margins = X[:, 0] - self.threshold_
        prediction = (margins > 0.).astype(int)
        ties = margins == 0.
        prediction[ties] = self.rng_.integers(0, 2, size=np.count_nonzero(ties))
        self.last_prediction_ = prediction.copy()
        return prediction


@pytest.fixture
def study(monkeypatch):
    monkeypatch.setattr(CalibratedMargin, 'calls', [])
    # The frozen centering step puts the held-out rows exactly on the
    # boundary. Each training fold has balanced, nonzero margins.
    scaler = StandardScaler().fit([[0.], [4.]])
    pipeline = Pipeline([('scale', FrozenEstimator(scaler)), ('ensemble', CalibratedMargin())])
    X = 2. + np.tile([-3., 3., -2., 2., -1., 1.], 2).reshape(-1, 1) / 4.
    return dict(pipeline=pipeline, grid={'ensemble__lambd': [1., 2., 4.],
                                         'ensemble__gamma': [1., 2., 4.]},
                X_train=X, y_train=(X[:, 0] > 2.).astype(int),
                X_test=np.full((16, 1), 2.), y_test=np.tile([0, 1], 8),
                folds=list(KFold(2).split(X)))


@pytest.fixture
def oracle(study):
    search = GridSearchCV(study['pipeline'], study['grid'], cv=study['folds'],
                          scoring='accuracy', error_score='raise')
    search.fit(study['X_train'], study['y_train'])
    search.predict(study['X_test'])
    CalibratedMargin.calls.clear()
    return search


def assert_pristine_prediction(result, oracle, study):
    expected = oracle.best_estimator_['ensemble']
    actual = result['model']['ensemble']
    assert type(result['model']['scale']) is FrozenEstimator
    np.testing.assert_array_equal(result['model']['scale'].estimator.mean_, [2.])
    np.testing.assert_array_equal(actual.last_prediction_, expected.last_prediction_)
    assert result['completed']['held_out_accuracy'] == np.mean(expected.last_prediction_ == study['y_test'])
    assert 'bootstrap_margin_se_' not in vars(actual)
    assert actual.rng_.bit_generator.state == expected.rng_.bit_generator.state


@pytest.mark.parametrize('checkpointing', [True, False], ids=['checkpointed', 'fresh'])
def test_adaptive_diagnostics_preserve_sklearn_prediction(study, oracle, tmp_path, checkpointing):
    result = adaptive_search.run_adaptive_search(
        **study, run_dir=new_run_directory(tmp_path / 'run'), checkpointing=checkpointing,
        config=adaptive_search.AdaptiveSearchConfig(refine=False))
    assert result['review']['state'] == 'accepted'
    assert result['selection']['parameters'] == oracle.best_params_
    cv = result['cv_results']
    order = [oracle.cv_results_['params'].index(params) for params in cv['params']]
    assert sorted(order) == list(range(len(oracle.cv_results_['params'])))
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(cv[key], oracle.cv_results_[key][order])
    assert CalibratedMargin.calls.count(('fit', len(study['y_train']))) == 1
    assert CalibratedMargin.calls.count(('predict', len(study['X_test']))) == 1
    assert_pristine_prediction(result, oracle, study)


def test_final_only_recovery_preserves_sklearn_prediction_once(study, oracle, tmp_path, monkeypatch):
    source = new_run_directory(tmp_path / 'source')
    publish = adaptive_search.publish_final_handoff

    def interrupt_after_handoff(*args, **kwargs):
        publish(*args, **kwargs)
        raise KeyboardInterrupt('accepted handoff')

    with monkeypatch.context() as patch:
        patch.setattr(adaptive_search, 'publish_final_handoff', interrupt_after_handoff)
        with pytest.raises(KeyboardInterrupt, match='accepted handoff'):
            adaptive_search.run_adaptive_search(**study, run_dir=source,
                config=adaptive_search.AdaptiveSearchConfig(refine=False))
    assert ('fit', len(study['y_train'])) not in CalibratedMargin.calls
    assert ('predict', len(study['X_test'])) not in CalibratedMargin.calls
    folds = {p: p.read_bytes() for p in (source / 'cv-checkpoints/folds').glob('*.json')}
    assert len(folds) == len(study['folds']) * len(oracle.cv_results_['params'])
    CalibratedMargin.calls.clear()

    selected = clone(study['pipeline']).set_params(**oracle.best_params_)
    args = (selected, study['X_train'], study['y_train'], study['X_test'], study['y_test'],
            source, tmp_path / 'attempt')
    recovered = recover_final_fit(*args, final_native_threads=1)
    assert_pristine_prediction(recovered, oracle, study)
    replay = recover_final_fit(*args, final_native_threads=1, resume=True)
    assert replay['resumed_completed'] and replay['model'] is None
    assert replay['completed'] == recovered['completed']
    assert CalibratedMargin.calls == [('fit', len(study['y_train'])), ('predict', len(study['X_test']))]
    assert all(p.read_bytes() == contents for p, contents in folds.items())


class PosteriorMargin(ClassifierMixin, BaseEstimator):
    def __init__(self, lambd=2., gamma=2., reverse=False):
        self.lambd = lambd
        self.gamma = gamma
        self.reverse = reverse

    def fit(self, X, y):
        self.labels_ = np.unique(y)
        self.center_ = X.mean(axis=0)
        self.mean_ = (X - self.center_)[y == self.labels_[1]].mean(axis=0)
        self.rng_ = np.random.default_rng(2)
        self.feature_reads_ = self.class_reads_ = 0
        return self

    @property
    def classes_(self):
        self.class_reads_ += 1
        return self.labels_

    @property
    def coef_(self):
        return self.rng_.normal(loc=self.mean_, scale=1.)

    @property
    def n_features_in_(self):
        self.feature_reads_ += 1
        return len(self.coef_)

    def predict(self, X):
        margin = (X - self.center_) @ self.coef_ * (-1 if self.reverse else 1)
        return self.labels_[(margin > abs(self.lambd - 2.) + abs(self.gamma - 2.)).astype(int)]


@pytest.mark.parametrize('checkpointing', [True, False], ids=['checkpointed', 'fresh'])
def test_fold_metadata_preserves_posterior_winner(tmp_path, checkpointing):
    X = np.tile([[-.1], [.1]], (12, 1))
    y = (X[:, 0] > 0.).astype(int)
    held = np.array([[-.08], [.04], [-.03], [.09]])
    truth = (held[:, 0] > 0.).astype(int)
    folds = list(KFold(2).split(X))
    model = Pipeline([('inner', Pipeline([('margin', PosteriorMargin())]))])
    prefix = 'inner__margin__'
    grid = {prefix + 'lambd': [1., 2., 4.], prefix + 'gamma': [1., 2., 4.], prefix + 'reverse': [False, True]}
    oracle = GridSearchCV(model, grid, cv=folds, scoring='accuracy', error_score='raise').fit(X, y)
    expected = oracle.predict(held)
    assert oracle.best_params_ == {prefix + 'lambd': 2., prefix + 'gamma': 2., prefix + 'reverse': False}
    result = adaptive_search.run_adaptive_search(
        model, grid, X, y, held, truth, folds, new_run_directory(tmp_path / 'run'), checkpointing=checkpointing,
        config=adaptive_search.AdaptiveSearchConfig(prefix=prefix, refine=False))
    assert result['selection']['parameters'] == oracle.best_params_
    cv = result['cv_results']
    order = [oracle.cv_results_['params'].index(params) for params in cv['params']]
    assert sorted(order) == list(range(len(order))) and len(order) == len(oracle.cv_results_['params'])
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(cv[key], oracle.cv_results_[key][order])
    assert result['completed']['held_out_accuracy'] == np.mean(truth == expected) == 1.
    fitted = result['model']['inner']['margin']
    assert fitted.feature_reads_ == 0
    assert fitted.rng_.bit_generator.state == oracle.best_estimator_['inner']['margin'].rng_.bit_generator.state


def test_fold_adapter_forwards_fitted_metadata_only_on_request():
    X = np.array([[-.1], [.1]])
    y = np.array([0, 1])
    adapter = CandidateEvaluator(Pipeline([('margin', PosteriorMargin())]))
    assert not hasattr(adapter, 'classes_') and not hasattr(adapter, 'n_features_in_')
    # State from an older fitted adapter remains readable and is cleared on refit.
    vars(adapter).update(classes_=np.array([8, 9]), n_features_in_=7)
    np.testing.assert_array_equal(adapter.classes_, [8, 9])
    assert adapter.n_features_in_ == 7
    adapter.fit(X, y)
    assert eligible_accuracy(adapter, X, y) == 1.
    fitted = adapter.estimator_['margin']
    assert (fitted.class_reads_, fitted.feature_reads_) == (0, 0)
    for _ in range(2):
        np.testing.assert_array_equal(adapter.classes_, y)
        assert adapter.n_features_in_ == 1
    assert (fitted.class_reads_, fitted.feature_reads_) == (1, 1)
