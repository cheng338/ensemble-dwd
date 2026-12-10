"""Fixed fitted choices retain their predictions at every adaptive CV budget."""
import copyreg

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ensemble_dwd import EnsembleKernelDWD
from test_confirmation_workflow import adaptive_search as adaptive, cv_checkpoint
from numerical_confirmation import NumericalConfirmationConfig, run_numerical_confirmation
from runtime_test_support import synthetic_runtime
from search_support import _io_path, bare_parameters, new_run_directory
from stage_reporting import workload_plan
from workflow_refit_support import observe_method_calls


class ThresholdSurface(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1., gamma=.5, sv_selection_ratio=.4):
        self.C = C
        self.gamma = gamma
        self.sv_selection_ratio = sv_selection_ratio

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        x = X[:, 0]
        if self.C == 1. and self.gamma == .5:
            if self.sv_selection_ratio == .5:
                return (x > 0.).astype(int)
            if self.sv_selection_ratio == .4:
                return (x > 1.5).astype(int)
        return (x < 0.).astype(int)


def fitted(mean):
    return StandardScaler(with_std=False).fit(np.full((4, 2), mean))


def shifted_scaler():
    return fitted(12.)


def shifted_pipeline():
    return Pipeline([('fixed', FrozenEstimator(shifted_scaler()))])


def setup_search(monkeypatch, layout, estimator):
    monkeypatch.setattr(cv_checkpoint, 'runtime_fingerprint', lambda **kw: synthetic_runtime())
    if layout == 'bare':
        monkeypatch.setitem(copyreg.dispatch_table, StandardScaler, lambda obj: (shifted_scaler, ()))
        step = FrozenEstimator(fitted(1.))
        key, choice = 'scale__estimator', fitted(0.)
    else:
        monkeypatch.setitem(copyreg.dispatch_table, Pipeline, lambda obj: (shifted_pipeline, ()))
        step = 'passthrough'
        key, choice = 'scale', Pipeline([('fixed', FrozenEstimator(fitted(0.)))])
    return Pipeline([('scale', step), ('ensemble', estimator)]), key, choice


def split(x):
    X = np.column_stack((x, x*x))
    y = (x > 0).astype(int)
    return X, y, list(StratifiedKFold(2, shuffle=True, random_state=4).split(X, y))


def test_fit_count_report_leaves_the_original_grid_choice_intact():
    _, y, folds = split(np.linspace(-3., 3., 40))
    model = Pipeline([('scale', StandardScaler()), ('ensemble', EnsembleKernelDWD(M=1))])
    submitted = EnsembleKernelDWD(M=2)
    candidates = [{'ensemble': submitted, 'ensemble__M': 3}, {'ensemble': submitted}]
    plan = workload_plan(model, candidates, y, folds)
    assert [p['model']['M'] for p in plan['candidates']] == [3, 2]
    assert submitted.M == 2


@pytest.mark.parametrize('layout', ['bare', 'nested'])
def test_reissuing_a_pending_proposal_preserves_its_fixed_grid_choices(monkeypatch, layout):
    _, key, choice = setup_search(monkeypatch, layout, ThresholdSurface())
    grid = {key: [choice], 'ensemble__C': [1.], 'ensemble__gamma': [.5]}
    config = adaptive.AdaptiveSearchConfig(regularization='C', max_candidates=1)
    before = adaptive._results([], 2)
    pending = adaptive.next_search_stage(before, grid, config)
    replay = adaptive.next_search_stage(before, grid, config, pending['state'])
    p = replay['candidates'][0]
    scaler = p[key] if layout == 'bare' else p[key]['fixed'].estimator
    np.testing.assert_array_equal(scaler.mean_, [0., 0.])
    p['ensemble__C'] = 9.
    assert pending['state']['pending']['candidates'][0]['ensemble__C'] == 1.


@pytest.mark.parametrize('layout', ['bare', 'nested'])
def test_ratio_refinement_uses_original_pretraining_in_every_trial(tmp_path, monkeypatch, layout):
    pipeline, key, choice = setup_search(monkeypatch, layout, ThresholdSurface())
    X, y, folds = split(np.tile([-2., -1., 1., 2.], 8))
    grid = {key: [choice], 'ensemble__C': [.5, 1., 2.], 'ensemble__gamma': [.25, .5, 1.],
            'ensemble__sv_selection_ratio': [.4, .6]}
    config = adaptive.AdaptiveSearchConfig(regularization='C', refine=True, top_k=1,
                                           max_candidates=160, stable_refinement_rounds=1)
    ratio = adaptive.RatioRefinementConfig(stable_rounds=1, ratio_tol=.21, max_rounds=2)
    folder = new_run_directory(tmp_path / 'ratio')

    def run(resume):
        return adaptive.run_adaptive_search(
            pipeline, grid, X, y, X.copy(), y.copy(), folds, folder, config=config, jobs=1,
            ratio_refinement=ratio, error_policy='raise', reuse_equivalent_folds=False, resume=resume)

    with pytest.raises(cv_checkpoint.CheckpointError, match='registered (serialization hook|reducer)'):
        run(False)
    assert not list(folder.rglob('folds/*.json'))
    monkeypatch.delitem(copyreg.dispatch_table, Pipeline if layout == 'nested' else StandardScaler)
    result = run(False)
    assert [s['name'] for s in result['stages']] == ['coarse', 'local', 'ratio-local-1', 'ratio-local-2']
    for p, score in zip(result['cv_results']['params'], result['cv_results']['mean_test_score'], strict=True):
        scaler = p[key] if layout == 'bare' else p[key]['fixed'].estimator
        np.testing.assert_array_equal(scaler.mean_, [0., 0.])
        settings = {k.removeprefix('ensemble__'): v for k, v in p.items() if k.startswith('ensemble__')}
        expected = ThresholdSurface(**settings).fit(X, y).predict(X)
        assert score == np.mean(expected == y)
    assert result['selection']['parameters']['ensemble__sv_selection_ratio'] == .5
    assert result['selection']['mean_cv_accuracy'] == result['completed']['held_out_accuracy'] == 1.
    assert run(True)['resumed_completed']


@pytest.mark.parametrize('layout', ['bare', 'nested'])
def test_confirmation_changes_only_the_iteration_cap(tmp_path, monkeypatch, request, layout):
    model = EnsembleKernelDWD(M=1, theta=.5, lambd=.05, gamma=.5, random_state=42,
                              max_iter=2, stopping='fixed', store_base_estimators=False)
    pipeline, key, choice = setup_search(monkeypatch, layout, model)
    X, y, folds = split(np.linspace(-3., 3., 40))
    grid = {key: [choice], 'ensemble__lambd': [.05], 'ensemble__gamma': [.5],
            'ensemble__sv_selection_ratio': [.51, .525]}
    config = adaptive.AdaptiveSearchConfig(regularization='lambd', refine=False, max_candidates=2)
    confirmation = NumericalConfirmationConfig(max_iter=4, top_k=2)
    folder = new_run_directory(tmp_path / 'confirm')
    original_policy = adaptive.next_search_stage

    def accept_evaluated_shortlist(results, initial_grid, config, state):
        if len(results['params']) == 2:
            return {'phase': None, 'candidates': [], 'state': state, 'review': {
                'state': 'accepted', 'reasons': [], 'stopping_reason': 'controlled acceptance'}}
        return original_policy(results, initial_grid, config, state)

    monkeypatch.setattr(adaptive, 'next_search_stage', accept_evaluated_shortlist)
    seen = {2: [], 4: []}
    def observe(arguments):
        seen[arguments['self'].max_iter].append(arguments['X'].copy())

    observer = observe_method_calls({EnsembleKernelDWD.fit: observe})
    observer.__enter__()
    request.addfinalizer(lambda: observer.__exit__(None, None, None))
    kwargs = dict(config=config, jobs=1, numerical_confirmation=confirmation,
                  error_policy='raise', reuse_equivalent_folds=False)
    with pytest.raises(cv_checkpoint.CheckpointError, match='registered (serialization hook|reducer)'):
        adaptive.run_adaptive_search(pipeline, grid, X, y, X.copy(), y.copy(), folds, folder, **kwargs)
    assert not any(seen.values())
    monkeypatch.delitem(copyreg.dispatch_table, Pipeline if layout == 'nested' else StandardScaler)
    result = adaptive.run_adaptive_search(pipeline, grid, X, y, X.copy(), y.copy(), folds, folder, **kwargs)
    assert result['numerical_confirmation']['candidate_count'] == 2
    assert len(seen[4]) == 4
    for matrix in seen[4]:
        assert any(np.array_equal(matrix, X[training]) for training, _ in folds)
    assert len([matrix for matrix in seen[2] if len(matrix) < len(X)]) == 4
    identity = folder / 'numerical-confirmation/cv-checkpoints/identity.json'
    stored = identity.read_text(encoding='utf8')
    assert 'shortlist_frozen_estimator_sha256' in stored
    for entry in result['numerical_confirmation']['shortlist']:
        assert entry['frozen_estimator_sha256'] in stored
    assert result['completed'] is not None
    counts = list(map(len, seen.values()))
    assert adaptive.run_adaptive_search(
        pipeline, grid, X, y, X.copy(), y.copy(), folds, folder, resume=True, **kwargs)['resumed_completed']
    assert list(map(len, seen.values())) == counts

    original = result['cv_results']
    rows = [{'stage': 'coarse', 'stage_index': i, 'params': p}
            for i, p in enumerate(original['params'])]
    other = shifted_scaler() if layout == 'bare' else shifted_pipeline()
    mutated = [{**p, key: other} for p in original['params']]
    with pytest.raises(ValueError, match='does not match its original stage evidence'):
        run_numerical_confirmation(
            pipeline=pipeline, results={**original, 'params': mutated}, rows=rows,
            searches={'coarse': result['coarse_search']}, folds=folds, X=X, y=y, run_dir=folder,
            config=confirmation, search_config=config, jobs=1, error_policy='raise', resume=True,
            cv_seeds=None, seed_parameter=None, reuse_equivalent_folds=False, parent_identity='parent')
    assert list(map(len, seen.values())) == counts


def historical_confirmation(tmp_path, monkeypatch, *, seeds=None, layout='step', ratios=(.51, .525)):
    monkeypatch.setattr(cv_checkpoint, 'runtime_fingerprint', lambda **kw: synthetic_runtime())
    X, y, folds = split(np.linspace(-3., 3., 40))
    original_X = np.array([[-1., -1.], [1., 1.]])
    frozen = FrozenEstimator(StandardScaler().fit(original_X))
    model = EnsembleKernelDWD(M=1, theta=.5, lambd=.05, gamma=.5, random_state=42,
                              max_iter=2, stopping='fixed', store_base_estimators=False)
    pipeline = Pipeline([('scale', frozen if layout == 'template' else 'passthrough'), ('ensemble', model)])
    grid = {'ensemble__sv_selection_ratio': list(ratios)}
    if layout == 'step':
        grid['scale'] = [frozen]
    seed_parameter = 'ensemble__random_state' if seeds else None
    with cv_checkpoint.CheckpointedCV(
            tmp_path / 'original', pipeline, X, y, folds, jobs=1, error_policy='raise',
            reuse_equivalent_folds=False, cv_seeds=seeds, seed_parameter=seed_parameter) as cv:
        stage = cv.search(grid)
        parent = cv.identity_sha256
    results = {**stage.cv_results_, 'params': [bare_parameters(p) for p in stage.cv_results_['params']]}
    rows = [{'stage': 'original', 'stage_index': i, 'params': p} for i, p in enumerate(results['params'])]
    if layout == 'step':
        assert all(p['scale'] is frozen for p in results['params'])

    def confirm(name, *, resume=False):
        return run_numerical_confirmation(
            pipeline=pipeline, results=results, rows=rows, searches={'original': stage}, folds=folds,
            X=X, y=y, run_dir=tmp_path / name, config=NumericalConfirmationConfig(max_iter=4, top_k=2),
            search_config=adaptive.AdaptiveSearchConfig(regularization='lambd', refine=False, max_candidates=2),
            jobs=1, error_policy='raise', resume=resume, cv_seeds=seeds, seed_parameter=seed_parameter,
            reuse_equivalent_folds=False, parent_identity=parent)

    return confirm, frozen, original_X, stage, pipeline


@pytest.mark.parametrize('seeds,layout', [(None, 'step'), ((7, 13), 'template')])
def test_historical_frozen_confirmation_before_first_child_and_after_interruption(
        tmp_path, monkeypatch, seeds, layout):
    confirm, frozen, original_X, stage, _ = historical_confirmation(
        tmp_path, monkeypatch, seeds=seeds, layout=layout)
    original_keys = stage.frozen_candidate_sha256_
    assert len(original_keys) == 2 and all(isinstance(key, str) for key in original_keys)
    before = confirm('reference')
    fit_fold, calls = cv_checkpoint._fit_fold, []

    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt()
        return fit_fold(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cv_checkpoint, '_fit_fold', interrupt)
        with pytest.raises(KeyboardInterrupt):
            confirm('partial')
    receipt_dir = _io_path(tmp_path / 'partial/numerical-confirmation/cv-checkpoints/folds')
    saved, = receipt_dir.glob('*.json')
    contents = saved.read_bytes()
    frozen.estimator.fit(np.array([[-10000., -.001], [10000., .001]]))
    assert stage.frozen_candidate_sha256_ == original_keys
    for name, resume in [('first', False), ('partial', True)]:
        with pytest.raises(ValueError, match='differs from its original stage evidence'):
            confirm(name, resume=resume)
    assert not (tmp_path / 'first/numerical-confirmation').exists()
    assert list(receipt_dir.glob('*.json')) == [saved] and saved.read_bytes() == contents

    frozen.estimator.fit(original_X)
    replay = confirm('partial', resume=True)
    assert replay['checkpoint_summary']['reused_folds'] == 1
    assert replay['checkpoint_summary']['new_folds'] == 4 * (len(seeds) if seeds else 1) - 1
    assert saved.read_bytes() == contents
    for row, ref in zip(replay['shortlist'], before['shortlist'], strict=True):
        assert row['confirmation']['fold_scores'] == ref['confirmation']['fold_scores']
        assert row['frozen_estimator_sha256'] == original_keys[row['source_stage_index']]


@pytest.mark.parametrize('layout', ['step', 'template'])
def test_one_candidate_hold_checks_frozen_history(tmp_path, monkeypatch, layout):
    confirm, frozen, _, stage, pipeline = historical_confirmation(
        tmp_path, monkeypatch, layout=layout, ratios=(.51,))
    assert confirm('same')['stopping_reason'] == 'insufficient_confirmation_candidates'
    with monkeypatch.context() as patch:
        patch.delattr(stage, 'frozen_candidate_sha256_')
        with pytest.raises(ValueError, match='no recorded frozen candidate identity'):
            confirm('missing')
    if layout == 'template':
        pipeline.set_params(scale='passthrough')
    else:
        frozen.estimator.fit(np.array([[-10000., -.001], [10000., .001]]))
    with pytest.raises(ValueError, match='differs from its original stage evidence'):
        confirm('changed')
    assert not any((tmp_path / name / 'numerical-confirmation').exists()
                   for name in ('same', 'missing', 'changed'))


def test_standalone_confirmation_owns_inputs_after_checking_them(tmp_path, monkeypatch):
    confirm, frozen, _, _, _ = historical_confirmation(tmp_path, monkeypatch)
    reference = confirm('reference')
    original_search = cv_checkpoint.CheckpointedCV.search

    def refit_public_input(confirmation, *args, **kwargs):
        frozen.estimator.fit(np.array([[-10000., -.001], [10000., .001]]))
        return original_search(confirmation, *args, **kwargs)

    monkeypatch.setattr(cv_checkpoint.CheckpointedCV, 'search', refit_public_input)
    actual = confirm('concurrent')
    for entry, expected in zip(actual['shortlist'], reference['shortlist'], strict=True):
        assert entry['confirmation']['fold_scores'] == expected['confirmation']['fold_scores']
        assert entry['frozen_estimator_sha256'] == expected['frozen_estimator_sha256']
