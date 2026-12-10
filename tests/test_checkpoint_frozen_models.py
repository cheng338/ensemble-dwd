"""Checkpointed CV must bind each frozen model's learned predictor to its scores."""
import copyreg
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from dwd.kern_md import KernMD
from ensemble_dwd import EnsembleKernelSVM
from runtime_test_support import synthetic_runtime

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
import cv_checkpoint as checkpoint


@pytest.mark.parametrize('options, tuple_steps, retains_default', [
    ('none', False, True), ('mixed', False, True), ('child', False, False),
    ('step', True, True), ('step', False, False)])
def test_nested_grid_checks_the_frozen_step_sklearn_actually_keeps(options, tuple_steps, retains_default):
    storage = StandardScaler().fit([[0.], [1.]])
    alternative = StandardScaler().fit([[4.], [5.]])
    values = {'none': [None], 'mixed': [alternative, None], 'child': [alternative],
              'step': [FrozenEstimator(alternative)]}
    for shared in (True, False):
        head = storage if shared else StandardScaler().fit([[0.], [1.]])
        steps = [('features', FrozenEstimator(head)), ('decision', LogisticRegression())]
        model = Pipeline(tuple(steps) if tuple_steps else steps)
        name = 'features' if options == 'step' else 'features__estimator'
        nested = GridSearchCV(model, {name: values[options]}, cv=2)
        pipeline = Pipeline([('shared', FrozenEstimator(storage)), ('search', nested)])
        if shared and retains_default:
            with pytest.raises(checkpoint.CheckpointError, match='shared across a pretrained snapshot boundary'):
                checkpoint._snapshot_inputs(pipeline)
        else:
            checkpoint._snapshot_inputs(pipeline)


def test_nested_pretrained_choices_in_one_grid_dimension_are_exclusive(tmp_path):
    X = np.tile([[-1.], [1.]], (8, 1))
    y = (X[:, 0] > 0).astype(int)
    fitted = FrozenEstimator(StandardScaler().fit(X))
    nested = FrozenEstimator(Pipeline([('scale', fitted)]).fit(X))
    model = Pipeline([('prepare', 'passthrough'), ('tree', DecisionTreeClassifier(random_state=13))])
    inner = GridSearchCV(model, {'prepare': [fitted, nested]}, cv=2, n_jobs=1, error_score='raise')
    folds = list(KFold(2).split(X))
    direct = [clone(inner).fit(X[t], y[t]).score(X[v], y[v]) for t, v in folds]
    assert direct == [1., 1.]
    for resume in (False, True):
        with checkpoint.CheckpointedCV(tmp_path, inner, X, y, folds, resume=resume, jobs=1,
                                       error_policy='raise', reuse_equivalent_folds=False) as cv:
            result = cv.search({})
        assert [result.cv_results_[f'split{i}_test_score'][0] for i in range(2)] == direct
        assert result.checkpoint_summary_['reused_folds'] == (2 if resume else 0)


@pytest.mark.parametrize('shared', [False, True])
def test_successive_inner_choices_share_writes_inside_one_public_fit(tmp_path, shared):
    X = np.tile([[7.], [9.], [11.], [13.]], (8, 1))
    y = (X[:, 0] > 10).astype(int)
    folds = list(KFold(2).split(X))

    def threshold(cut):
        tree = DecisionTreeClassifier(random_state=9, max_depth=1).fit([[cut - 1], [cut + 1]], [0, 1])
        return FrozenEstimator(tree)

    def inputs():
        scaler = FrozenEstimator(StandardScaler(with_std=False).fit([[0.], [0.]]))
        second = scaler if shared else FrozenEstimator(StandardScaler(with_std=False).fit([[0.], [0.]]))
        shift = FrozenEstimator(StandardScaler(with_std=False).fit([[10.], [10.]]))
        writer = GridSearchCV(Pipeline([('offset', scaler), ('rule', threshold(100))]),
                              {'offset__estimator': [Pipeline([('shift', shift)]).fit(X)]},
                              cv=2, n_jobs=1, error_score='raise')
        reader = FrozenEstimator(Pipeline([('offset', second), ('rule', threshold(0))]).fit(X, y))
        search = GridSearchCV(Pipeline([('rule', threshold(100))]), {'rule': [writer, reader]},
                              cv=2, n_jobs=1, error_score='raise')
        return Pipeline([('search', search)]), [{}, {'search': [threshold(8)]}], scaler

    direct = []
    for train, valid in folds:
        scores = []
        for index in range(2):
            model, grid, _ = inputs()
            model.set_params(**{key: choices[0] for key, choices in grid[index].items()})
            scores.append(model.fit(X[train], y[train]).score(X[valid], y[valid]))
        direct.append(scores)
    assert direct == ([[1., .75]] if shared else [[.5, .75]]) * 2
    for resume in (False, True):
        model, grid, caller = inputs()
        if shared:
            with pytest.raises(checkpoint.CheckpointError, match='shared across a pretrained snapshot boundary'):
                with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, jobs=1, resume=resume) as cv:
                    cv.search(grid)
            assert not list(tmp_path.rglob('folds/*.json'))
        else:
            with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, jobs=1, resume=resume,
                                           reuse_equivalent_folds=False, error_policy='raise') as cv:
                result = cv.search(grid)
            assert [result.cv_results_[f'split{i}_test_score'].tolist() for i in range(2)] == direct
            assert result.best_index_ == 1
            assert result.checkpoint_summary_['reused_folds'] == (4 if resume else 0)
        np.testing.assert_array_equal(caller.estimator.mean_, [0.])


def test_replacing_frozen_child_keeps_its_wrapper_visible_inside_another_snapshot():
    scaler = FrozenEstimator(StandardScaler().fit([[0.], [1.]]))
    nested = FrozenEstimator(Pipeline([('scale', scaler)]).fit([[0.], [1.]]))
    pipeline = Pipeline([('scale', scaler), ('reader', nested)])
    search = GridSearchCV(pipeline, {'scale__estimator': [StandardScaler().fit([[2.], [3.]])]}, cv=2)
    with pytest.raises(checkpoint.CheckpointError, match='shared across a pretrained snapshot boundary'):
        checkpoint._snapshot_inputs(search)


def test_an_outer_search_can_reactivate_displaced_inner_defaults():
    trained = StandardScaler().fit([[0.], [1.]])
    pipeline = Pipeline([('left', FrozenEstimator(trained)), ('right', FrozenEstimator(trained))])
    inner = GridSearchCV(pipeline, {'left': ['passthrough']}, cv=2)
    checkpoint._snapshot_inputs(inner)
    outer = GridSearchCV(inner, {'param_grid': [{}]}, cv=2)
    with pytest.raises(checkpoint.CheckpointError, match='shared across a pretrained snapshot boundary'):
        checkpoint._snapshot_inputs(outer)


@pytest.mark.parametrize('order', ['read-only', 'write-first', 'read-first'])
def test_prediction_phase_of_a_persistent_worker(order):
    frozen = checkpoint.checkpoint_frozen
    cache = checkpoint.checkpoint_pipeline_cache
    with frozen.candidate_clones(for_fit=True):
        head = clone(checkpoint._snapshot_inputs(FrozenEstimator(StandardScaler().fit([[1.], [2.]]))))
    worker = """
from concurrent.futures import ThreadPoolExecutor
import pickle, sys
from cv_checkpoint import CheckpointError
from sklearn.preprocessing import StandardScaler

head = pickle.load(sys.stdin.buffer)
head.set_params(estimator=StandardScaler(with_std=False).fit([[6.]]))
print('fit-ready', flush=True)
assert sys.stdin.buffer.read(1) == b'S'
order = sys.argv[1]
with ThreadPoolExecutor(1) as readers:
    try:
        if order == 'write-first':
            head.set_params(estimator=head.estimator)
        value = readers.submit(lambda: head.transform([[0.]])[0, 0]).result()
        if order == 'read-first':
            head.set_params(estimator=head.estimator)
    except CheckpointError:
        print('refused')
    else:
        print(value)
"""
    with subprocess.Popen([sys.executable, '-B', '-c', worker, order],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)}) as child:
        try:
            with cache.fit_context(head, 'test') as fitted:
                pickle.dump(head, child.stdin)
                child.stdin.flush()
                assert child.stdout.readline().strip() == b'fit-ready'

            def predict():
                with cache.scoring_context(fitted):
                    output, _ = child.communicate(b'S', timeout=30)
                    assert child.returncode == 0
                    return output.strip()

            if order == 'read-only':
                assert predict() == b'-6.0'
            else:
                with pytest.raises(checkpoint.CheckpointError, match='shared FrozenEstimator'):
                    predict()
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


@pytest.fixture
def observations():
    X = np.tile([[-3., 1.], [3., -1.]], (8, 1))
    y = np.tile([-1, 1], 8)
    return X, y


@pytest.fixture
def session(observations, tmp_path, monkeypatch):
    X, y = observations
    folds = list(KFold(2).split(X))
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())

    def open_session(name, estimator, *, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / name, estimator, X, y, folds,
                                         jobs=1, error_policy='raise', resume=resume,
                                         reuse_equivalent_folds=False)

    return open_session


def pretrained(X, y):
    # The frozen classifiers train on separate features with the same geometry.
    return FrozenEstimator(KernMD().fit(2 * X, y))


def assert_search(result, scores, ranks, *, winner, new, reused):
    for fold in range(2):
        np.testing.assert_array_equal(result.cv_results_[f'split{fold}_test_score'], scores)
    np.testing.assert_array_equal(result.cv_results_['mean_test_score'], scores)
    np.testing.assert_array_equal(result.cv_results_['rank_test_score'], ranks)
    assert result.best_index_ == winner
    assert result.best_score_ == scores[winner]
    assert result.checkpoint_summary_['new_folds'] == new
    assert result.checkpoint_summary_['reused_folds'] == reused


def test_nested_grid_distinguishes_fits_and_resumes_identical_learned_states(session, observations):
    X, y = observations
    good, opposite = pretrained(X, y), pretrained(X, -y)
    assert [model.score(X, y) for model in (good, opposite)] == [1., 0.]
    template = Pipeline([('inner', Pipeline([('leaf', KernMD())]))])
    key = 'inner__leaf'
    replacements = [opposite, good]
    with session('nested', template) as cv:
        first = cv.search({key: replacements})
        assert_search(first, [0., 1.], [2, 1], winner=1, new=4, reused=0)
        # The sklearn-facing result exposes the original parameter objects.
        field = 'estimator__' + key
        column = first.cv_results_['param_' + field]
        assert column.shape == (2,)
        for index, model in enumerate(replacements):
            assert first.cv_results_['params'][index][field] is model
            assert column[index] is model
        assert first.best_params_[field] is good
        repeated = cv.search({key: [good, opposite]})
        assert_search(repeated, [1., 0.], [1, 2], winner=0, new=0, reused=4)
    with session('nested', template, resume=True) as cv:
        # Reconstruct both objects as a new process would.
        same_states = [pretrained(X, y), pretrained(X, -y)]
        restored = cv.search({key: same_states})
        assert_search(restored, [1., 0.], [1, 2], winner=0, new=0, reused=4)


@pytest.mark.parametrize('resume', [False, True], ids=['later-stage', 'reopened'])
def test_opposite_pretraining_changes_winner_after_earlier_stage(session, observations, resume):
    X, y = observations
    template = Pipeline([('leaf', KernMD())])
    comparison = {'leaf': [pretrained(X, -y), KernMD()]}
    with session('clean', template) as cv:
        clean = cv.search(comparison)
    assert_search(clean, [0., 1.], [2, 1], winner=1, new=4, reused=0)

    with session('history', template) as cv:
        seed = cv.search({'leaf': [pretrained(X, y)]}, stage='first')
        assert_search(seed, [1.], [1], winner=0, new=2, reused=0)
        if not resume:
            compared = cv.search(comparison, stage='second')
    if resume:
        with session('history', template, resume=True) as cv:
            compared = cv.search(comparison, stage='second')
    assert_search(compared, [0., 1.], [2, 1], winner=1, new=4, reused=0)


def test_top_level_frozen_model_binds_completed_artifacts_and_folds(session, observations):
    X, y = observations
    with session('root', pretrained(X, y)) as cv:
        result = cv.search({})
        assert_search(result, [1.], [1], winner=0, new=2, reused=0)
        cv.write_artifact('completed', {'accuracy': result.best_score_})
    with pytest.raises(checkpoint.CheckpointError, match='identity'):
        with session('root', pretrained(X, -y), resume=True):
            pytest.fail('A changed root predictor opened the previous checkpoint')
    with session('root', pretrained(X, y), resume=True) as cv:
        assert cv.read_artifact('completed') == {'accuracy': 1.}
        assert_search(cv.search({}), [1.], [1], winner=0, new=0, reused=2)


def test_nested_setter_captures_the_selected_fitted_child(session, observations):
    X, y = observations
    original = pretrained(X, y)
    alternate = pretrained(X, -y).estimator
    good = original.estimator
    template = Pipeline([('leaf', original)])
    grid = {'leaf__estimator': [alternate, good]}
    with session('child', template) as cv:
        result = cv.search(grid)
        assert_search(result, [0., 1.], [2, 1], winner=1, new=4, reused=0)
        assert original.estimator is good
        assert_search(cv.search(grid), [0., 1.], [2, 1], winner=1, new=0, reused=4)
        assert_search(cv.search({}), [1.], [1], winner=0, new=2, reused=0)


def test_already_trained_child_with_default_seed_is_recorded_as_frozen(session, observations):
    X, y = observations
    template = Pipeline([('leaf', pretrained(X, y))])
    # The RNG policy for a fresh training call does not apply to this prediction-only child.
    fitted = LogisticRegression().fit(X, -y)
    grid = {'leaf__estimator': [fitted]}
    with session('pretrained', template) as cv:
        assert_search(cv.search(grid), [0.], [1], winner=0, new=2, reused=0)
    with session('pretrained', template, resume=True) as cv:
        assert_search(cv.search(grid), [0.], [1], winner=0, new=0, reused=2)


def test_grid_setter_refuses_bare_fitted_choice_with_a_lossy_registered_reducer(
        session, observations, monkeypatch):
    X, y = observations
    good, opposite = pretrained(X, y), pretrained(X, -y)
    monkeypatch.setitem(copyreg.dispatch_table, KernMD, lambda value: (KernMD, ()))
    model = Pipeline([('leaf', KernMD())])
    grid = {'leaf': [good], 'leaf__estimator': [opposite.estimator, good.estimator]}
    with session('registered', model) as cv:
        with pytest.raises(checkpoint.CheckpointError, match='reducer.*bare pretrained choice'):
            cv.search(grid)
        assert not list((cv.folder / 'folds').glob('*.json'))
        monkeypatch.delitem(copyreg.dispatch_table, KernMD)
        result = cv.search(grid)
        assert_search(result, [0., 1.], [2, 1], winner=1, new=4, reused=0)
        assert result.best_params_['estimator__leaf'] is good
        assert good.score(X, y) == 1.


def test_caller_refit_after_opening_session_keeps_original_predictor(session, observations):
    X, y = observations
    original = pretrained(X, y)
    with session('snapshot', original) as cv:
        original.estimator.fit(2 * X, -y)
        assert original.score(X, y) == 0.
        assert_search(cv.search({}), [1.], [1], winner=0, new=2, reused=0)
    with pytest.raises(checkpoint.CheckpointError, match='identity'):
        with session('snapshot', original, resume=True):
            pytest.fail('A refitted input opened the previous snapshot')


def test_worker_rejects_a_substituted_fitted_predictor(observations):
    X, y = observations
    intended = checkpoint._snapshot_inputs(pretrained(X, y))
    task = checkpoint._fold_task('run', checkpoint._stable(intended), 0, checkpoint._stable({}))
    replacement = checkpoint._snapshot_inputs(pretrained(X, -y))
    received = checkpoint._FrozenFold(replacement, {})
    with pytest.raises(checkpoint.CheckpointError, match='changed before fold execution'):
        received.checked_parameters('run', task, 0)


def test_ordinary_search_reuses_folds_without_serializing_any_model(session, monkeypatch):
    def unexpected(*args):
        pytest.fail('An ordinary estimator was serialized as a pretrained model')

    monkeypatch.setattr(checkpoint.checkpoint_frozen, '_capture', unexpected)
    with session('ordinary', KernMD()) as cv:
        assert_search(cv.search({}), [1.], [1], winner=0, new=2, reused=0)
        assert_search(cv.search({}), [1.], [1], winner=0, new=0, reused=2)


def test_shared_pretrained_grid_input_is_captured_once(session, observations, monkeypatch):
    X, _ = observations
    scaler = StandardScaler().fit(X)
    observed = []
    capture = checkpoint.checkpoint_frozen._capture

    def count(model):
        if model is scaler:
            observed.append(model)
        return capture(model)

    monkeypatch.setattr(checkpoint.checkpoint_frozen, '_capture', count)
    template = Pipeline([('scale', 'passthrough'), ('leaf', KernMD())])
    with session('shared-input', template) as cv:
        cv.search({'scale': [FrozenEstimator(scaler)], 'leaf__kernel': ['linear', 'rbf']})
    assert len(observed) == 1


@pytest.mark.parametrize('supplied_steps', [False, True], ids=['named', 'steps-list'])
def test_repeated_trainable_grid_values_match_gridsearchcv(tmp_path, monkeypatch, supplied_steps):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[7.], [9.], [11.], [13.]], (4, 1))
    y = np.tile([-1, -1, 1, 1], 4)
    folds = list(KFold(2).split(X))
    first = FrozenEstimator(KernMD().fit([[-1.], [1.]], [-1, 1]))
    second = FrozenEstimator(KernMD().fit([[8.], [9.]], [-1, 1]))
    shared = StandardScaler(with_std=False)
    prep = Pipeline([('one', 'passthrough'), ('two', 'passthrough')])
    model = Pipeline([('prep', prep), ('leaf', first)])
    fixed = ({'prep__steps': [[('one', shared), ('two', shared)]]} if supplied_steps else
             {'prep__one': [shared], 'prep__two': [shared]})
    grid = [{**fixed, 'prep__one__with_mean': [False]}, {'leaf': [second]}]
    reference = GridSearchCV(model, grid, cv=folds, scoring='accuracy', error_score='raise', refit=False).fit(X, y)
    assert reference.cv_results_['mean_test_score'].tolist() == [1., .75]
    for resume in (False, True):
        with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, resume=resume, error_policy='raise') as cv:
            result = cv.search(grid)
        assert_search(result, [1., .75], [1, 2], winner=reference.best_index_,
                      new=0 if resume else 4, reused=4 if resume else 0)
    assert shared.with_mean and not hasattr(shared, 'mean_')


@pytest.mark.parametrize('location', ['grid', 'nested-grid', 'template', 'template-and-grid'])
def test_shared_frozen_setter_matches_sklearn_and_binds_its_effective_state(
        tmp_path, monkeypatch, location):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[7.], [9.], [11.], [13.]], (4, 1))
    y = np.tile([-1, -1, 1, 1], 4)
    folds = list(KFold(2).split(X))

    def inputs(shared):
        def scaler(mean):
            return FrozenEstimator(StandardScaler(with_std=False).fit([[mean], [mean]]))
        first = scaler(0.)
        second = first if shared else scaler(0.)
        replacement = Pipeline([('fixed', scaler(5.))]).fit(X)
        terminal = FrozenEstimator(KernMD().fit([[-1.], [1.]], [-1, 1]))
        other = FrozenEstimator(KernMD().fit([[8.], [9.]], [-1, 1]))
        left, right = 'passthrough', 'passthrough'
        params = {'left__estimator': [replacement]}
        if location == 'nested-grid':
            params = {'left': [Pipeline([('s', first)])], 'right': [Pipeline([('s', second)])],
                      'left__s__estimator': [replacement]}
        elif location == 'template':
            left, right = first, second
        elif location == 'template-and-grid':
            left, params['right'] = first, [second]
        else:
            params.update(left=[first], right=[second])
        control = {'left': ['passthrough'], 'right': ['passthrough'], 'leaf': [other]}
        return Pipeline([('left', left), ('right', right), ('leaf', terminal)]), [params, control]

    for shared, scores in ((True, [1., .75]), (False, [.5, .75])):
        model, grid = inputs(shared)
        reference = GridSearchCV(model, grid, cv=folds, refit=False, scoring='accuracy', error_score='raise').fit(X, y)
        assert reference.cv_results_['mean_test_score'].tolist() == scores
        for resume in (False, True):
            model, grid = inputs(shared)
            with checkpoint.CheckpointedCV(tmp_path / str(shared), model, X, y, folds,
                                            resume=resume, error_policy='raise') as cv:
                result = cv.search(grid)
            assert_search(result, scores, [1, 2] if shared else [2, 1], winner=reference.best_index_,
                          new=0 if resume else 4, reused=4 if resume else 0)


@pytest.mark.parametrize('first_shared', [True, False])
def test_reopening_nested_search_distinguishes_shared_and_independent_frozen_steps(
        tmp_path, monkeypatch, first_shared):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[7.], [9.], [11.], [13.]], (6, 1))
    y = np.tile([-1, -1, 1, 1], 6)
    folds = list(KFold(2).split(X))
    leaf = FrozenEstimator(KernMD().fit([[-1.], [1.]], [-1, 1]))
    comparison = FrozenEstimator(KernMD().fit([[8.], [9.]], [-1, 1]))
    template = Pipeline([('model', leaf)])

    def grid(shared):
        def frozen_scaler(mean):
            return FrozenEstimator(StandardScaler(with_std=False).fit([[mean], [mean]]))
        left = frozen_scaler(0.)
        pipeline = Pipeline([('left', left), ('right', left if shared else frozen_scaler(0.)),
                             ('leaf', leaf)])
        replacement = Pipeline([('scale', frozen_scaler(5.))])
        inner = GridSearchCV(pipeline, {'left__estimator': [replacement]}, cv=2,
                             n_jobs=1, scoring='accuracy', error_score='raise')
        return {'model': [inner, comparison]}

    for run, shared in enumerate((first_shared, not first_shared, not first_shared)):
        reference = GridSearchCV(template, grid(shared), cv=folds, refit=False,
                                 scoring='accuracy', error_score='raise').fit(X, y)
        scores = [1., .75] if shared else [.5, .75]
        assert reference.cv_results_['mean_test_score'].tolist() == scores
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, jobs=1, resume=run > 0,
                                       error_policy='raise', reuse_equivalent_folds=False) as cv:
            result = cv.search(grid(shared))
        assert_search(result, scores, [1, 2] if shared else [2, 1], winner=reference.best_index_,
                      new=(4, 2, 0)[run], reused=(0, 2, 4)[run])


@pytest.mark.parametrize('location', ['template', 'grid', 'fitted-child'])
def test_frozen_scaler_shared_with_pretrained_pipeline_cannot_change_winner(
        tmp_path, monkeypatch, location):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[7.], [9.], [11.], [13.]], (4, 1))
    y = np.tile([-1, -1, 1, 1], 4)
    folds = list(KFold(2).split(X))

    def inputs(shared):
        def scale(center):
            return FrozenEstimator(StandardScaler(with_std=False).fit([[center], [center]]))
        left = scale(0.)
        inside = left if shared else scale(0.)
        terminal = SVC(kernel='linear', random_state=7).fit([[-1.], [1.]], [-1, 1])
        trained = Pipeline([('scale', inside), ('model', terminal)])
        replacement = Pipeline([('fixed', scale(5.))]).fit(X)
        grid = {'left__estimator': [replacement]}
        if location == 'fitted-child':
            # Every step remains fitted through sklearn.clone here.
            trained.steps[-1] = ('model', FrozenEstimator(terminal))
            last = FrozenEstimator(terminal)
            grid['terminal__estimator'] = [trained]
        else:
            last = FrozenEstimator(trained)
        if location == 'grid':
            grid['left'] = [left]
            left = 'passthrough'
        other = SVC(kernel='linear', random_state=7).fit([[8.], [9.]], [-1, 1])
        control = {'left': ['passthrough'], 'terminal': [FrozenEstimator(other)]}
        return Pipeline([('left', left), ('terminal', last)]), [grid, control]

    for shared, scores in ((False, [.5, .75]), (True, [1., .75])):
        model, grid = inputs(shared)
        direct = GridSearchCV(model, grid, cv=folds, refit=False, scoring='accuracy', error_score='raise').fit(X, y)
        assert direct.cv_results_['mean_test_score'].tolist() == scores
        for resume in (False, True):
            model, grid = inputs(shared)
            if shared:
                # On both a fresh run and a completed independent run, a
                # change to sharing must never return the independent winner.
                directory = tmp_path if resume else tmp_path / 'fresh-shared'
                with pytest.raises(checkpoint.CheckpointError, match='shared across a pretrained snapshot'):
                    with checkpoint.CheckpointedCV(directory, model, X, y, folds, resume=resume) as cv:
                        cv.search(grid)
                assert not list((tmp_path / 'fresh-shared/cv-checkpoints/folds').glob('*.json'))
            else:
                with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, resume=resume) as cv:
                    result = cv.search(grid)
                assert_search(result, scores, [2, 1], winner=direct.best_index_,
                              new=0 if resume else 4, reused=4 if resume else 0)


@pytest.mark.parametrize('calibrated', [False, True], ids=['pipeline', 'trained-calibrator-child'])
def test_returned_adaptive_fit_and_grid_choices_can_be_refit_and_resubmitted(
        tmp_path, monkeypatch, observations, session, calibrated):
    from test_final_thread_preflight import Workflow, adaptive_search

    X, y = observations
    folds = list(KFold(2).split(X))
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.X, workflow.y, workflow.test_X, workflow.test_y, workflow.folds = X, y, X, y, folds
    scaler = FrozenEstimator(StandardScaler(with_std=False).fit(np.zeros_like(X)))
    pipeline = Pipeline([('transform', 'passthrough'), ('ensemble', SVC(random_state=3))])
    workflow.pipeline = (Pipeline([('model', CalibratedClassifierCV(pipeline, cv=2, ensemble=False))])
                         if calibrated else pipeline)
    parent = 'model__estimator__' if calibrated else ''
    axes, transform = parent + 'ensemble__', parent + 'transform'
    workflow.grid = {axes + 'C': [1., 2.], axes + 'gamma': [.5], transform: [scaler]}
    workflow.config = adaptive_search.AdaptiveSearchConfig(regularization='C', prefix=axes, refine=False,
                                                           max_candidates=2)
    result = workflow.run()
    model = result['model']
    if calibrated:
        model = model['model'].calibrated_classifiers_[0].estimator
    selected = result['selection']['parameters'][transform]
    column = result['coarse_search'].cv_results_['param_estimator__' + transform]
    assert type(model['transform']) is type(selected) is FrozenEstimator
    assert np.ma.isMaskedArray(column) and all(value is selected for value in column)
    assert selected is not scaler and model['transform'] is not selected

    template = Pipeline([('model', KernMD())])
    for i, wrap in enumerate((FrozenEstimator, clone, lambda estimator: estimator)):
        model['transform'].estimator.fit(np.zeros_like(X))
        with session('resubmit-' + str(i), template) as cv:
            before = cv.search({'model': [wrap(model)]})
            model['transform'].estimator.fit(np.full_like(X, 20.))
            changed = wrap(model)
            expected = GridSearchCV(template, {'model': [changed]}, cv=folds, refit=False,
                                    scoring='accuracy', error_score='raise').fit(X, y)
            after = cv.search({'model': [changed]})
            assert after.frozen_candidate_sha256_ != before.frozen_candidate_sha256_
            assert_search(after, expected.cv_results_['mean_test_score'], [1], winner=0, new=2, reused=0)
            assert_search(cv.search({'model': [changed]}), expected.cv_results_['mean_test_score'], [1],
                          winner=0, new=0, reused=2)
            if wrap is FrozenEstimator:
                assert before.best_score_ == 1. and after.best_score_ == .5

    selected.estimator.fit(np.full_like(X, 35.))
    np.testing.assert_array_equal(clone(column[0]).estimator.mean_, [35., 35.])
    np.testing.assert_array_equal(scaler.estimator.mean_, [0., 0.])


@pytest.mark.parametrize('nested_setter', [False, True])
def test_adaptive_refuses_choice_hash_collision_that_changes_frozen_aliases(tmp_path, monkeypatch, nested_setter):
    from dataclasses import replace
    from test_final_thread_preflight import Workflow

    workflow = Workflow(tmp_path, monkeypatch)
    def fixed(mean):
        return FrozenEstimator(StandardScaler(with_std=False).fit(np.full_like(workflow.X, mean)))
    shared, independent = fixed(0), fixed(0)
    workflow.pipeline.steps = [('left', shared), ('right', 'passthrough'), workflow.pipeline.steps[-1]]
    if nested_setter:
        inner = GridSearchCV(workflow.pipeline, {'left__estimator': [fixed(5).estimator]}, cv=2)
        workflow.pipeline = Pipeline([('search', inner)])
        prefix = 'search__estimator__'
        workflow.grid = {prefix + key: values for key, values in workflow.grid.items()}
        workflow.grid[prefix + 'right'] = [independent, shared]
        workflow.config = replace(workflow.config, prefix=prefix + 'ensemble__')
    else:
        workflow.grid.update(right=[shared, independent], left__estimator=[fixed(5).estimator])
    with pytest.raises(checkpoint.CheckpointError, match='cannot distinguish shared frozen wrappers'):
        workflow.run()
    assert not (workflow.root / 'run/cv-checkpoints/identity.json').exists()


def test_adaptive_replay_checks_pretrained_aliases_before_reusing_completion(tmp_path, monkeypatch):
    from test_final_thread_preflight import Workflow

    workflow = Workflow(tmp_path, monkeypatch)
    def fixed():
        return FrozenEstimator(StandardScaler().fit(workflow.X))
    exposed = fixed()
    workflow.pipeline.steps = [('left', exposed), ('right', 'passthrough'), workflow.pipeline.steps[-1]]
    workflow.grid['right'] = [FrozenEstimator(Pipeline([('inside', fixed())]))]
    assert workflow.run()['model'] is not None
    assert workflow.run(resume=True)['resumed_completed']
    workflow.grid['right'] = [FrozenEstimator(Pipeline([('inside', exposed)]))]
    with pytest.raises(checkpoint.CheckpointError, match='shared across a pretrained snapshot'):
        workflow.run(resume=True)


def test_frozen_transformer_does_not_share_tuned_tree_between_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], (6, 1))
    y = np.tile([0, 1, 1, 0], 6)
    folds = list(KFold(2).split(X))
    prep = FrozenEstimator(StandardScaler().fit(X))
    template = Pipeline([('scale', prep), ('tree', DecisionTreeClassifier(random_state=42))])
    tree = DecisionTreeClassifier(random_state=1)
    options = {'tree': [tree], 'tree__max_depth': [1, 2]}
    for resume in (False, True):
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, resume=resume) as cv:
            result = cv.search(options)
        assert_search(result, [.5, 1.], [2, 1], winner=1, new=0 if resume else 4, reused=4 if resume else 0)
        assert tree.max_depth is None
        assert result.best_params_['estimator__tree'] is tree


def test_seed_preflight_preserves_shared_candidate_across_conditional_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], (8, 1))
    y = np.tile([0, 1, 1, 0], 8)
    folds = list(KFold(2).split(X))
    template = Pipeline([('scale', FrozenEstimator(StandardScaler().fit(X))),
                         ('quantiles', QuantileTransformer(n_quantiles=3, random_state=5)),
                         ('tree', DecisionTreeClassifier(random_state=7))])
    tree = DecisionTreeClassifier(random_state=7)
    grid = [{'tree': [tree]}, {'tree': [tree], 'tree__max_depth': [1]}]
    for resume in (False, True):
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, resume=resume,
                                       cv_seeds=[17, 18], seed_parameter='quantiles__random_state',
                                       error_policy='raise') as cv:
            result = cv.search(grid)
        assert_search(result, [1., .5], [1, 2], winner=0, new=0 if resume else 8,
                      reused=8 if resume else 0)
        np.testing.assert_array_equal(result.seed_results_['scores'],
                                      [[[1., 1.], [1., 1.]], [[.5, .5], [.5, .5]]])
        assert tree.max_depth is None


def test_trainable_sibling_retains_its_rng_in_template_and_grid(session, observations):
    X, _ = observations
    state = np.random.RandomState(1)
    choice = LogisticRegression(C=100., random_state=state)
    template = Pipeline([('scale', FrozenEstimator(StandardScaler().fit(X))), ('leaf', choice)])
    initial = state.get_state()
    for resume in (False, True):
        with session('rng', template, resume=resume) as cv:
            for grid in ({}, {'leaf': [choice]}):
                assert_search(cv.search(grid), [1.], [1], winner=0, new=0 if resume else 2,
                              reused=2 if resume else 0)
        current = state.get_state()
        assert initial[0] == current[0] and initial[2:] == current[2:]
        np.testing.assert_array_equal(initial[1], current[1])
        assert not hasattr(choice, 'classes_')


def test_discarded_frozen_step_keeps_distinct_receipts_and_equivalent_fit_reuse(
        tmp_path, monkeypatch):
    from test_equivalent_fold_reuse import binary_data, pipeline

    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X, y = binary_data()
    template = pipeline('svm')
    template.set_params(scale=FrozenEstimator(StandardScaler().fit(X)))
    grid = {'scale': [StandardScaler()]}
    explicit = dict(grid, scale__with_std=[True])
    with checkpoint.CheckpointedCV(tmp_path, template, X, y, list(KFold(2).split(X))) as cv:
        first = cv.search(grid)
        alias = cv.search(explicit)
        repeat = cv.search(explicit)
        assert first.best_score_ == alias.best_score_ == repeat.best_score_
        assert alias.checkpoint_summary_['equivalent_reused_folds'] == 2
        assert repeat.checkpoint_summary_['reused_folds'] == 2


def test_frozen_scaler_grid_values_use_their_learned_means(session, observations):
    X, y = observations
    good = pretrained(X, y)
    centered = FrozenEstimator(StandardScaler(with_std=False).fit(2 * X))
    shifted = FrozenEstimator(StandardScaler(with_std=False).fit(2 * X + [20., 0.]))
    # The fixed downstream predictor makes the learned translation observable.
    assert good.score(centered.transform(X), y) == 1.
    assert good.score(shifted.transform(X), y) == .5
    model = Pipeline([('scale', 'passthrough'), ('leaf', good)])
    with session('scaler', model) as cv:
        result = cv.search({'scale': [shifted, centered]})
        assert_search(result, [.5, 1.], [2, 1], winner=1, new=4, reused=0)
        assert result.best_params_['estimator__scale'] is centered


@pytest.mark.parametrize('multi_seed', [False, True])
@pytest.mark.parametrize('frozen_first', [False, True])
@pytest.mark.parametrize('ordinary_warmup', [False, True])
def test_mixed_grid_owns_shared_tree_before_first_setter(
        tmp_path, monkeypatch, multi_seed, frozen_first, ordinary_warmup):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], (8, 1))
    y = np.tile([0, 1, 1, 0], 8)
    folds = list(KFold(2).split(X))
    tree = DecisionTreeClassifier(random_state=7)
    model = Pipeline([('scale', StandardScaler()),
                      ('quantiles', QuantileTransformer(n_quantiles=3, random_state=5)),
                      ('model', Pipeline([('tree', DecisionTreeClassifier(random_state=7))]))])
    # Replacing a whole steps list places the same caller-owned tree under
    # different paths. Only the ordinary row limits its depth.
    steps = [[('tree', tree)]]
    ordinary = {'model__steps': steps, 'model__tree__max_depth': [1]}
    frozen = {'model__steps': steps, 'scale': [FrozenEstimator(StandardScaler().fit(X))]}
    grid = [frozen, ordinary] if frozen_first else [ordinary, frozen]
    cells = 4 if multi_seed else 2
    seeds = dict(cv_seeds=[17, 18], seed_parameter='quantiles__random_state') if multi_seed else {}
    with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, error_policy='raise', **seeds) as cv:
        if ordinary_warmup:
            assert_search(cv.search(ordinary), [.5], [1], winner=0, new=cells, reused=0)
            assert tree.max_depth is None
        result = cv.search(grid)
        scores = [1., .5] if frozen_first else [.5, 1.]
        ranks = [1, 2] if frozen_first else [2, 1]
        assert_search(result, scores, ranks, winner=scores.index(1.),
                      new=cells if ordinary_warmup else cells * 2,
                      reused=cells if ordinary_warmup else 0)
        assert_search(cv.search(ordinary), [.5], [1], winner=0, new=0, reused=cells)
        assert tree.max_depth is None
    with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, resume=True, error_policy='raise', **seeds) as cv:
        replay = cv.search(grid[::-1])
        assert_search(replay, scores[::-1], ranks[::-1], winner=scores[::-1].index(1.),
                      new=0, reused=cells * 2)
    assert tree.max_depth is None


def test_bare_trained_pipeline_keeps_original_nested_frozen_transformer(session, observations):
    X, y = observations
    scaler = FrozenEstimator(StandardScaler().fit(X))
    def train(labels):
        return Pipeline([('scale', scaler), ('model', LogisticRegression(C=100., random_state=1))]).fit(X, labels)
    good, opposite = train(y), train(-y)
    assert [model.score(X, y) for model in (good, opposite)] == [1., 0.]
    outer = FrozenEstimator(LogisticRegression(C=100., random_state=1).fit(X, y))
    for resume in (False, True):
        with session('trained-pipeline', outer, resume=resume) as cv:
            result = cv.search({'estimator': [opposite, good]})
            assert_search(result, [0., 1.], [2, 1], winner=1, new=0 if resume else 4, reused=4 if resume else 0)


@pytest.mark.parametrize('layout', ['frozen-root', 'frozen-terminal', 'frozen-pipeline',
                                    'nested-frozen-pipeline', 'trainable', 'frozen-preprocessing'])
def test_receipt_row_counts_use_only_the_labels_from_the_ensemble_fit(session, observations, layout):
    X, y = observations
    base = EnsembleKernelSVM(M=1, theta=.75, sv_selection_ratio=1., random_state=7)
    earlier_y = np.where(y[:8] < 0, 40, 50)
    pretrained = Pipeline([('scale', StandardScaler()), ('ensemble', clone(base))]).fit(2 * X[:8], earlier_y)
    earlier = pretrained['ensemble']
    if layout == 'frozen-root':
        model = FrozenEstimator(earlier)
    elif layout == 'frozen-pipeline':
        model = FrozenEstimator(pretrained)
    elif layout in ('frozen-terminal', 'nested-frozen-pipeline'):
        terminal = FrozenEstimator(earlier if layout == 'frozen-terminal' else pretrained)
        model = Pipeline([('outer', Pipeline([('inner', terminal)]))])
    elif layout == 'frozen-preprocessing':
        model = Pipeline([('inner', Pipeline([('scale', FrozenEstimator(pretrained['scale'])), ('ensemble', base)]))])
    else:
        model = base

    trained_in_fold = layout in ('trainable', 'frozen-preprocessing')
    with session('row-provenance', model) as cv:
        assert cv.search({}).best_score_ == (1. if trained_in_fold else 0.)
        receipts = [json.loads(path.read_bytes())['payload'] for path in (cv.folder / 'folds').glob('*.json')]
        assert len(receipts) == len(cv.folds) == 2
        for receipt in receipts:
            fit, labels = earlier, None
            if trained_in_fold:
                train, _ = cv.folds[receipt['fold']]
                labels = y[train]
                fit = clone(model).fit(X[train], labels)
                if layout == 'frozen-preprocessing':
                    fit = fit['inner']['ensemble']
            facts = receipt['diagnostics']
            assert facts['subset_sizes'] == list(map(len, fit.subset_indices_))
            assert facts['selected_size'] == len(fit.selected_indices_)
            assert facts['subset_rows'] == [checkpoint._row_diagnostics(rows, labels) for rows in fit.subset_indices_]
            assert facts['selected_rows'] == checkpoint._row_diagnostics(fit.selected_indices_, labels)
            for row in [*facts['subset_rows'], facts['selected_rows']]:
                assert ('class_counts' in row) == trained_in_fold


@pytest.mark.parametrize('multi_seed', [False, True])
def test_search_retains_frozen_keys_in_original_candidate_order(tmp_path, monkeypatch, multi_seed):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[1.], [3.]], (8, 1))
    y = np.tile([-1, 1], 8)
    folds = list(KFold(2).split(X))
    frozen = FrozenEstimator(StandardScaler(with_std=False).fit(X))
    template = Pipeline([('scale', 'passthrough'),
                         ('leaf', LogisticRegression(fit_intercept=False, C=100., random_state=23))])
    seeds = dict(cv_seeds=[3, 7], seed_parameter='leaf__random_state') if multi_seed else {}
    ordinary, pretrained = {'scale': ['passthrough']}, {'scale': [frozen]}
    configured, submitted = checkpoint._configured_candidate(template, {'scale': frozen}, False)
    expected = checkpoint._digest([checkpoint._stable(configured), submitted.frozen_parameter_identity()])
    with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, error_policy='raise', **seeds) as cv:
        original = cv.search([ordinary, pretrained])
        assert original.frozen_candidate_sha256_ == (None, expected)
        assert cv.search([pretrained, ordinary]).frozen_candidate_sha256_ == (expected, None)
        assert cv.search(ordinary).frozen_candidate_sha256_ == (None,)
        assert cv.search(pretrained).frozen_candidate_sha256_ == (expected,)
        assert original.cv_results_['params'][1]['estimator__scale'] is frozen
        np.testing.assert_array_equal(original.cv_results_['mean_test_score'], [.5, 1.])
        frozen.estimator.fit([[-1.], [1.]])
        changed = cv.search(pretrained)
    assert original.frozen_candidate_sha256_ == (None, expected)
    assert changed.frozen_candidate_sha256_[0] != expected
    np.testing.assert_array_equal(changed.cv_results_['mean_test_score'], [.5])


def test_multiseed_fits_use_the_frozen_model_bound_before_expansion(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X = np.tile([[1.], [3.]], (8, 1))
    y = np.tile([-1, 1], 8)
    frozen = FrozenEstimator(StandardScaler(with_std=False).fit(X))
    template = Pipeline([('scale', 'passthrough'),
                         ('leaf', LogisticRegression(fit_intercept=False, C=100., random_state=23))])
    configured, submitted = checkpoint._configured_candidate(template, {'scale': frozen}, False)
    expected = checkpoint._frozen_candidate_sha256(configured, submitted)
    with checkpoint.CheckpointedCV(tmp_path, template, X, y, list(KFold(2).split(X)),
                                   cv_seeds=[3, 7], seed_parameter='leaf__random_state') as cv:
        execute = cv._search_single_seed
        def refit_then_execute(*args, **kwargs):
            frozen.estimator.fit([[-1.], [1.]])
            return execute(*args, **kwargs)
        monkeypatch.setattr(cv, '_search_single_seed', refit_then_execute)
        result = cv.search({'scale': [frozen]})
    assert result.frozen_candidate_sha256_ == (expected,)
    np.testing.assert_array_equal(result.seed_results_['scores'], np.ones((1, 2, 2)))
