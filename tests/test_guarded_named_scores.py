"""A nested search's selection rule belongs to its scientific checkpoint."""
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import _scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
import checkpoint_admission
import cv_checkpoint as cv
import final_recovery
from runtime_test_support import synthetic_runtime


@pytest.mark.parametrize('scale_before_search', [False, True])
def test_completed_fold_replay_checks_actual_nested_selection_rule(tmp_path, monkeypatch, scale_before_search):
    rows = np.arange(40, dtype=float).reshape(-1, 1)
    labels = np.tile([0, 0, 0, 1], 10)
    folds = list(StratifiedKFold(2).split(rows, labels))
    scaler = FrozenEstimator(StandardScaler().fit(rows))
    classifier = DummyClassifier(strategy='constant', constant=0, random_state=42)
    if scale_before_search:
        search = GridSearchCV(classifier, {'constant': [0, 1]}, cv=2, scoring='accuracy', error_score='raise')
        inner = Pipeline([('scale', scaler), ('search', search)])
    else:
        pipe = Pipeline([('scale', scaler), ('classifier', classifier)])
        inner = GridSearchCV(pipe, {'classifier__constant': [0, 1]}, cv=2,
                             scoring='accuracy', error_score='raise')
    monkeypatch.setattr(cv, 'runtime_fingerprint', lambda **_: synthetic_runtime())

    def ordinary():
        return np.mean([np.mean(clone(inner).fit(rows[t], labels[t]).predict(rows[v]) == labels[v])
                        for t, v in folds])

    def checkpoint(folder, *, resume=False):
        with cv.CheckpointedCV(folder, inner, rows, labels, folds, resume=resume, error_policy='raise') as run:
            return run.search({}).cv_results_['mean_test_score'].item()

    original = tmp_path / 'original'
    assert ordinary() == checkpoint(original) == checkpoint(original, resume=True) == .75
    records = {p: p.read_bytes() for p in (original / 'cv-checkpoints/folds').glob('*.json')}
    assert len(records) == len(folds)
    # Preserve the configured name while changing the rule that selects the
    # inner winner. The new registry also exercises sklearn's live lookup.
    monkeypatch.setattr(_scorer, '_SCORERS', {**_scorer._SCORERS, 'accuracy': _scorer._SCORERS['recall']})
    assert ordinary() == checkpoint(tmp_path / 'fresh') == .25
    with pytest.raises(cv.CheckpointError, match='Run identity changed'):
        checkpoint(original, resume=True)
    assert records == {p: p.read_bytes() for p in (original / 'cv-checkpoints/folds').glob('*.json')}


def test_data_only_classifier_with_stock_routing_replays(tmp_path, monkeypatch):
    rows = np.arange(40, dtype=float).reshape(-1, 1)
    labels = np.tile([0, 0, 0, 1], 10)
    folds = list(StratifiedKFold(2).split(rows, labels))
    monkeypatch.setattr(cv, 'runtime_fingerprint', lambda **_: synthetic_runtime())
    with config_context(enable_metadata_routing=True):
        classifier = DummyClassifier(strategy='most_frequent', random_state=7).set_fit_request(sample_weight=False)
        model = Pipeline([('scale', FrozenEstimator(StandardScaler().fit(rows))), ('classifier', classifier)])
        expected = [clone(model).fit(rows[t], labels[t]).score(rows[v], labels[v]) for t, v in folds]
        assert expected == [.75, .75]
        for resume in (False, True):
            with cv.CheckpointedCV(tmp_path, model, rows, labels, folds, resume=resume, error_policy='raise') as run:
                result = run.search({})
            assert [result.cv_results_[f'split{i}_test_score'].item() for i in range(2)] == expected
            assert result.checkpoint_summary_['reused_folds'] == (2 if resume else 0)


def test_stock_named_score_receipts_cover_single_and_multiple_metrics(monkeypatch):
    head = FrozenEstimator(StandardScaler().fit([[1.], [2.]]))
    for name in _scorer.get_scorer_names():
        identity = checkpoint_admission.check_frozen_policy(head, scoring=name)
        assert set(identity) == {name}
    inner = GridSearchCV(head, {}, scoring={'auc': 'roc_auc', 'correct': 'accuracy'},
                         refit='auc', error_score='raise')
    outer = GridSearchCV(inner, {'scoring': ['balanced_accuracy']}, error_score='raise')
    scores = cv._stable(outer)[1]['named_scores']
    assert set(scores) == {'roc_auc', 'accuracy', 'balanced_accuracy'}
    parent = {'provenance': cv._stable({'named_scores': scores})}
    final_recovery._check_selection_scores(parent, list(scores))
    # Final-only recovery receives the selected model. The accepted search
    # also depended on the metric introduced only in an alternative branch.
    monkeypatch.setitem(_scorer._SCORERS, 'balanced_accuracy', _scorer._SCORERS['accuracy'])
    with pytest.raises(cv.CheckpointError, match='nested scoring rules'):
        final_recovery._check_selection_scores(parent, list(scores))


def test_ordinary_selector_and_grid_replacements_bind_live_scores(monkeypatch):
    selector = SequentialFeatureSelector(DummyClassifier(random_state=1), scoring='accuracy')
    model = Pipeline([('selector', 'passthrough'), ('classifier', DummyClassifier(random_state=1))])
    grid = {'selector': [selector], 'selector__scoring': ['balanced_accuracy']}
    expected = checkpoint_admission.declared_score_rules(model, grid)
    assert set(expected) == {'accuracy', 'balanced_accuracy'}
    assert checkpoint_admission.check_guarded_cache_input(selector, (), 'selector') == {
        'accuracy': expected['accuracy']}
    assert cv._stable(selector)[1]['named_scores'] == {'accuracy': expected['accuracy']}
    search = GridSearchCV(model, grid, scoring={'outer': 'recall'}, refit='outer', error_score='raise')
    old = cv._stable(search)
    assert set(old[1]['named_scores']) == {*expected, 'recall'}
    task = cv._fold_task('coordinator', old, 0)
    monkeypatch.setitem(_scorer._SCORERS, 'balanced_accuracy', _scorer._SCORERS['recall'])
    with pytest.raises(cv.CheckpointError, match='Worker transport'):
        cv._checked_worker_model(search, {}, 'coordinator', task, 0)
    parent = {'provenance': cv._stable({'named_scores': expected})}
    with pytest.raises(cv.CheckpointError, match='nested scoring rules'):
        final_recovery._check_selection_scores(parent, list(expected))


def test_unrelated_metric_and_builtin_loss_do_not_affect_checkpoint(monkeypatch):
    ordinary = DummyClassifier(strategy='constant', constant=0, random_state=1)
    hist = HistGradientBoostingClassifier(scoring='loss', random_state=1)
    models = (ordinary, hist, GridSearchCV(hist, {'scoring': ['loss']}, cv=2, error_score='raise'))
    before = [cv._stable(model) for model in models]
    assert all('named_scores' not in identity[1] for identity in before)
    monkeypatch.setitem(_scorer._SCORERS, 'loss', _scorer._SCORERS['recall'])
    monkeypatch.setitem(_scorer._SCORERS, 'accuracy', _scorer._SCORERS['recall'])
    assert [cv._stable(model) for model in models] == before


def test_custom_scorer_requires_a_reusable_identity(monkeypatch):
    custom = lambda estimator, X, y: 1.
    model = GridSearchCV(DummyClassifier(random_state=1), {}, scoring=custom, error_score='raise')
    with pytest.raises(cv.CheckpointError, match='Unsupported reusable parameter identity'):
        cv._stable(model)
    monkeypatch.setitem(_scorer._SCORERS, 'project_metric', custom)
    model.set_params(scoring='project_metric')
    with pytest.raises(cv.CheckpointError, match='qualified sklearn metric'):
        cv._stable(model)
