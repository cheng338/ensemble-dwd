"""The checkpoint captures stock fitted state independently of copyreg."""
import copyreg
from copy import copy, deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from dwd.gen_kern_dwd import KernGDWD
from dwd.kern_md import KernMD
from ensemble_dwd import EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
import checkpoint_frozen as frozen
import cv_checkpoint as checkpoint
from runtime_test_support import synthetic_runtime


def binary_rows():
    X = np.array([[-3., 1.], [3., -1.], [-2., 0.], [2., .5], [-1., .7], [1., -.2]])
    return X, np.tile([-1, 1], 3)


@pytest.mark.parametrize('for_fit', [False, True])
@pytest.mark.parametrize('head_first', [False, True])
def test_joint_python_copies_preserve_nested_fitted_members(for_fit, head_first):
    X, y = binary_rows()
    trained = LogisticRegression(random_state=23).fit(X, y)
    trained.set_params(class_weight={-1: 1., 1: 2.})
    source = FrozenEstimator(Pipeline([('model', FrozenEstimator(trained))]))
    prepared = frozen.snapshot_inputs(source)
    with frozen.candidate_clones(for_fit=for_fit):
        original = clone(prepared)
    shallow = copy(original)
    assert shallow is not original
    assert shallow.estimator is original.estimator
    inner = original.estimator['model']
    model = inner.estimator
    members = [inner, model, model.coef_, model.class_weight]
    graph = [original, shallow, *members] if head_first else [*members, original, shallow]
    copied = deepcopy(graph)
    left, right, nested, fitted, coef, costs = copied if head_first else copied[-2:] + copied[:-2]
    assert left is not right and left.estimator is right.estimator
    assert left.estimator is not original.estimator and left.estimator['model'] is nested
    assert nested.estimator is fitted and fitted.coef_ is coef and fitted.class_weight is costs
    assert coef.strides == deepcopy(trained.coef_).strides
    costs[1] = 37.
    coef *= -1.
    assert right.estimator['model'].estimator.class_weight[1] == 37.
    np.testing.assert_array_equal(model.coef_, trained.coef_)
    assert model.class_weight[1] == trained.class_weight[1] == 2.


@pytest.mark.parametrize('copier', [copy, deepcopy])
def test_fold_copies_keep_the_scoring_guard_and_release_public_outputs(copier):
    fitted = FrozenEstimator(StandardScaler().fit([[-1.], [1.]]))
    with frozen.publish_frozen_outputs():
        template = frozen.snapshot_inputs(fitted)
        with frozen.candidate_clones(for_fit=True):
            head = clone(template)
        with frozen.threaded_write_scope(head, []) as scope:
            copied = copier(head)
            assert copied in scope.wrappers
        with pytest.raises(checkpoint.CheckpointError, match='Concurrent inner fits'):
            with frozen.scoring_context(scope):
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(copied.set_params, estimator=fitted.estimator).result()
    assert type(copied) is FrozenEstimator and type(head) is FrozenEstimator
    assert (copied.estimator is head.estimator) == (copier is copy)


class CopyCalibratedMargin(ClassifierMixin, BaseEstimator):
    def __init__(self, head, method):
        self.head, self.method = head, method

    def fit(self, X, y):
        if self.method == 'coef-first':
            coefs, reader = deepcopy((self.head.estimator.coef_, self.head))
        elif self.method == 'head-first':
            reader, coefs = deepcopy((self.head, self.head.estimator.coef_))
        else:
            working = deepcopy(self.head)
            reader = copy(working) if self.method == 'shallow' else deepcopy(working)
            coefs = working.estimator.coef_
        if reader.score(X, y) < .5:
            coefs *= -1.
        self.reader_ = reader
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.reader_.predict(X)


@pytest.mark.parametrize('jobs', [1, 2])
def test_custom_copy_calibration_is_refused_before_scoring_or_replay(tmp_path, jobs):
    X = np.tile([[-1.], [1.]], (8, 1))
    y = (X[:, 0] > 0.).astype(int)
    folds = list(KFold(2).split(X))
    head = FrozenEstimator(LogisticRegression(random_state=31).fit(X, 1 - y))
    template = CopyCalibratedMargin(head, 'deep')
    grid = {'method': ['deep', 'coef-first', 'head-first', 'shallow']}
    standard = GridSearchCV(template, grid, cv=folds, scoring='accuracy', refit=False).fit(X, y)
    assert standard.cv_results_['mean_test_score'].tolist() == [0., 1., 1., 1.]
    for reopen in (False, True):
        with pytest.raises(checkpoint.CheckpointError, match='estimator.*CopyCalibratedMargin'):
            checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, jobs=jobs, resume=reopen)
        assert not (tmp_path / 'cv-checkpoints').exists()
    np.testing.assert_array_equal(head.predict(X), 1 - y)


class RetainingPickledMargin(ClassifierMixin, BaseEstimator):
    def __init__(self, head, reverse=False):
        self.head, self.reverse = head, reverse

    def __sklearn_clone__(self):
        return type(self)(self.head, self.reverse)

    def fit(self, X, y):
        head, coef = self.head, self.head.estimator.coef_
        pair = (coef, head) if self.reverse else (head, coef)
        copied = pickle.loads(pickle.dumps(pair, protocol=5))
        self.reader_, coef = copied[::-1] if self.reverse else copied
        if self.reader_.score(X, y) < .5:
            coef *= -1.
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.reader_.predict(X)


@pytest.mark.parametrize('jobs', [1, 2])
def test_custom_clone_retaining_frozen_head_is_refused_before_fit(tmp_path, jobs):
    from final_recovery import clone_selected_final_model

    X = np.tile([[-3.], [-1.], [1.], [3.]], (4, 1))
    y = (X[:, 0] > 0.).astype(int)
    folds = list(KFold(2).split(X))
    head = FrozenEstimator(LogisticRegression(random_state=31).fit(X, 1 - y))
    pipe = Pipeline([('model', RetainingPickledMargin(head))])
    baseline = FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=7).fit([[1.], [3.]], [0, 1]))
    grid = [{'model__reverse': [False, True]}, {'model': [baseline]}]
    direct = GridSearchCV(pipe, grid, cv=folds, scoring='accuracy', error_score='raise').fit(X, y)
    assert direct.cv_results_['mean_test_score'].tolist() == [1., 1., .75]
    for reopen in (False, True):
        with pytest.raises(checkpoint.CheckpointError, match=r'estimator\.model'):
            checkpoint.CheckpointedCV(tmp_path, pipe, X, y, folds, jobs=jobs, resume=reopen)
        assert not (tmp_path / 'cv-checkpoints').exists()
    for settings in (None, {'model__reverse': True}):
        risks = [['value', 'steps', 0, 1]]
        with pytest.raises(checkpoint.CheckpointError, match=r'estimator\.model'):
            clone_selected_final_model(clone, pipe, settings, original_risks=risks)
    np.testing.assert_array_equal(head.predict(X), 1 - y)


class RetainedSetting(BaseEstimator):
    def __init__(self, setting):
        self.setting = setting

    def __sklearn_clone__(self):
        return type(self)(self.setting)


class CalibratedCenter(ClassifierMixin, BaseEstimator):
    def __init__(self, calibration, frozen):
        self.calibration, self.frozen = calibration, frozen

    def fit(self, X, y):
        # Learn a private offset using a supplied calibration reference.
        calibration, predictor = deepcopy((self.calibration.setting, self.frozen))
        calibration[0] = float(np.max(X[:, 0]))
        self.threshold_ = predictor.estimator.mean_[0]
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.classes_[(X[:, 0] > self.threshold_).astype(int)]


class ClonedCalibratedCenter(CalibratedCenter):
    def __sklearn_clone__(self):
        return deepcopy(self)


@pytest.mark.parametrize('kind', ['model', 'array', 'view', 'rng', 'container', 'output'])
def test_custom_trainable_state_cannot_cross_a_frozen_snapshot(kind):
    model = StandardScaler().set_output(transform='default').fit([[-1.], [1.]])
    model.calibration_ = {'weights': np.arange(8.)}
    model.stream_ = np.random.default_rng(7)
    source = {'model': model, 'array': model.calibration_['weights'],
              'view': model.calibration_['weights'][3:0:-1], 'rng': model.stream_,
              'container': model.calibration_, 'output': model._sklearn_output_config}[kind]
    wrapped = FrozenEstimator(model)
    with pytest.raises(frozen.FrozenCheckpointError, match='shared with a frozen predictor'):
        frozen.snapshot_inputs(CalibratedCenter(RetainedSetting(source), wrapped))
    frozen.snapshot_inputs(CalibratedCenter(RetainedSetting(deepcopy(source)), wrapped))


@pytest.mark.parametrize('jobs', [1, 2])
def test_shared_calibration_checked_when_trainable_and_frozen_meet_at_setter(tmp_path, jobs):
    X = np.tile([[-1.], [1.]], (8, 1))
    y = (X[:, 0] > 0).astype(int)
    a, b = np.arange(8), np.arange(8, 16)
    folds = [(a, b), (b, a)]
    trained = StandardScaler().fit(X)
    wrapped = FrozenEstimator(trained)
    cases = [
        ('frozen-choice', CalibratedCenter(RetainedSetting(trained.mean_), None),
         {'frozen': [deepcopy(wrapped)]}, {'frozen': [wrapped]}),
        ('trainable-choice', CalibratedCenter(None, wrapped),
         {'calibration': [RetainedSetting(trained.mean_.copy())]}, {'calibration': [RetainedSetting(trained.mean_)]}),
    ]
    for folder, template, safe, tied in cases:
        for grid, score in [(tied, .5), (safe, 1.)]:
            search = GridSearchCV(template, grid, cv=folds, refit=False, scoring='accuracy', error_score='raise')
            assert search.fit(X, y).best_score_ == score
        for layout, grid in [('independent', safe), ('shared', tied)]:
            run = tmp_path / folder / layout
            with pytest.raises(checkpoint.CheckpointError, match='estimator.*CalibratedCenter'):
                with checkpoint.CheckpointedCV(run, template, X, y, folds, jobs=jobs,
                                               reuse_equivalent_folds=False, error_policy='raise') as cv:
                    cv.search(grid)
            assert not list((run / 'cv-checkpoints' / 'folds').glob('*.json'))
            np.testing.assert_array_equal(trained.mean_, [0.])


def test_adaptive_checks_all_calibration_choices_before_deduplicating_equal_values():
    from adaptive_search import _own_frozen_grid

    model = StandardScaler().fit([[-1.], [1.]])
    safe = RetainedSetting(model.mean_.copy())
    shared = RetainedSetting(model.mean_)
    template = CalibratedCenter(None, None)
    grid = {'calibration': [safe], 'frozen': [FrozenEstimator(model)]}
    _own_frozen_grid(template, grid)
    with pytest.raises(checkpoint.CheckpointError, match='shared with a frozen predictor'):
        _own_frozen_grid(template, dict(grid, calibration=[safe, shared]))

    # A separate stock setter gets its own copy even if one alternative
    # parent implements a custom clone. Only the ordinary parent is frozen.
    alternatives = [CalibratedCenter(None, FrozenEstimator(model)), ClonedCalibratedCenter(None, None)]
    _own_frozen_grid(Pipeline([('model', template)]),
                     {'model': alternatives, 'model__calibration': [model.mean_]})


class OrientedHead(ClassifierMixin, BaseEstimator):
    def __init__(self, head=None, orient=False, random_state=23):
        self.head, self.orient, self.random_state = head, orient, random_state

    def set_params(self, **params):
        super().set_params(**params)
        if params.get('orient'):
            if self.head is None:
                fit = LogisticRegression(random_state=23).fit([[-1.], [1.]], [1, 0])
                self.head = FrozenEstimator(fit)
            else:
                self.head = deepcopy(self.head)
            self.head.estimator.coef_ *= -1.
        return self

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.head.predict(X)


class CalibratedReaders(ClassifierMixin, BaseEstimator):
    def __init__(self, calibration, prediction, split=False):
        self.calibration, self.prediction, self.split = calibration, prediction, split

    def __sklearn_clone__(self):
        calibration, prediction = clone(self.calibration), clone(self.prediction)
        return type(self)(calibration, deepcopy(prediction) if self.split else prediction, self.split)

    def fit(self, X, y):
        calibration, self.reader_ = deepcopy((self.calibration, self.prediction))
        if calibration.score(X, y) < .5:
            calibration.estimator.coef_ *= -1.
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.reader_.predict(X)


class TunedLogistic(LogisticRegression):
    def set_params(self, **params):
        return super().set_params(**params)


@pytest.mark.parametrize('jobs', [1, 2])
def test_frozen_parameter_setters_and_configured_clone_order(tmp_path, jobs):
    X = np.tile([[-1.], [1.]], (8, 1))
    y = (X[:, 0] > 0.).astype(int)
    folds = list(KFold(2).split(X))
    head = FrozenEstimator(LogisticRegression(random_state=23).fit(X, 1 - y))
    cases = [('orient', OrientedHead(head)), ('split', CalibratedReaders(head, head))]
    for name, component in cases:
        pipe = Pipeline([('model', component)])
        grid = {'model__' + name: [True]}
        reference = GridSearchCV(pipe, grid, cv=folds, scoring='accuracy', refit=False)
        assert reference.fit(X, y).best_score_ == 1.
        for reopen in (False, True):
            with pytest.raises(checkpoint.CheckpointError, match=r'estimator\.model'):
                checkpoint.CheckpointedCV(tmp_path / name, pipe, X, y, folds, resume=reopen, jobs=jobs)
            assert not (tmp_path / name / 'cv-checkpoints').exists()
    independent = OrientedHead(head).set_params(orient=True)
    with pytest.raises(checkpoint.CheckpointError, match=r'estimator\.model'):
        checkpoint.CheckpointedCV(tmp_path / 'explicit', Pipeline([('model', independent)]),
                                  X, y, folds, jobs=jobs, error_policy='raise')
    # A native clone separates these two references before the first fit.
    split = Pipeline([('model', CalibratedReaders(head, head, split=True))])
    assert GridSearchCV(split, {}, cv=folds, scoring='accuracy', refit=False).fit(X, y).best_score_ == 0.
    with pytest.raises(checkpoint.CheckpointError, match=r'estimator\.model'):
        checkpoint.CheckpointedCV(tmp_path / 'copy', split, X, y, folds, jobs=jobs)
    # A separate trainable step's setter has no access to the frozen scaler.
    separate = Pipeline([('scale', FrozenEstimator(StandardScaler().fit(X))),
                         ('model', TunedLogistic(random_state=23))])
    with checkpoint.CheckpointedCV(tmp_path / 'separate', separate, X, y, folds, jobs=jobs) as cv:
        assert cv.search({'model__C': [2.]}).best_score_ == 1.
    np.testing.assert_array_equal(head.predict(X), 1 - y)


def test_frozen_setters_checked_at_seed_inner_search_and_final_entry(tmp_path):
    from adaptive_search import _own_frozen_grid
    from final_recovery import clone_selected_final_model

    X = np.tile([[-1.], [1.]], (8, 1))
    y = (X[:, 0] > 0.).astype(int)
    model = OrientedHead(FrozenEstimator(LogisticRegression(random_state=23).fit(X, y)))
    pipe = Pipeline([('model', model)])
    with pytest.raises(checkpoint.CheckpointError, match='custom parameter setter'):
        _own_frozen_grid(pipe, {}, seed_parameter='model__random_state')
    with pytest.raises(checkpoint.CheckpointError, match=r'estimator\.model'):
        checkpoint.CheckpointedCV(tmp_path, pipe, X, y, list(KFold(2).split(X)),
                                  cv_seeds=[11, 19], seed_parameter='model__random_state')
    assert not (tmp_path / 'cv-checkpoints').exists()
    inner = GridSearchCV(pipe, {'model__orient': [True]}, error_score=0.5)
    with pytest.raises(checkpoint.CheckpointError, match='custom parameter setter'):
        checkpoint._check_pipeline_cache(inner)
    with pytest.raises(checkpoint.CheckpointError, match=r'estimator\.model'):
        clone_selected_final_model(clone, pipe, {'model__orient': True})
    with pytest.raises(checkpoint.CheckpointError, match='created a new FrozenEstimator'):
        checkpoint._configured_candidate(OrientedHead(), {'orient': True}, False)
    with pytest.raises(checkpoint.CheckpointError, match='estimator.*OrientedHead'):
        clone_selected_final_model(clone, OrientedHead(), {'orient': True})


class SpawnDecision(ClassifierMixin, BaseEstimator):
    def __init__(self, rng):
        self.rng = rng

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        reference = np.random.default_rng(np.random.SeedSequence(3, spawn_key=(0,)))
        self.correct_ = self.rng.spawn(1)[0].integers(2**31) == reference.integers(2**31)
        return self

    def predict(self, X):
        signs = np.sign(X[:, 0]).astype(int)
        return signs if self.correct_ else -signs


def test_ordinary_generator_spawning_changes_checkpoint_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X, y = binary_rows()
    folds = list(KFold(2).split(X))

    def model(seed):
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = np.random.default_rng(12).bit_generator.state
        return Pipeline([('decision', SpawnDecision(rng))])

    def session(name, estimator, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / name, estimator, X, y, folds, resume=resume,
                                         error_policy='raise', reuse_equivalent_folds=False)

    def grid(seeds):
        return {'decision': [model(seed)['decision'] for seed in seeds]}

    direct = [np.mean(model(seed).fit(X, y).predict(X) == y) for seed in (7, 3)]
    assert direct == [0., 1.]
    assert checkpoint._stable(model(3)) != checkpoint._stable(model(7))
    template = Pipeline([('decision', SpawnDecision(None))])
    if clone(model(3))['decision'].rng.bit_generator.seed_seq.entropy != 3:
        with pytest.raises(checkpoint.CheckpointError, match='spawning seed'):
            session('fixed', model(3))
        with session('history', template) as cv, pytest.raises(checkpoint.CheckpointError, match='spawning seed'):
            cv.search(grid([7, 3]))
        assert not list((tmp_path / 'history/cv-checkpoints/folds').glob('*.json'))
        return

    with session('fixed', model(3)) as cv:
        assert cv.search({}).best_score_ == 1.
    with pytest.raises(checkpoint.CheckpointError), session('fixed', model(7), resume=True):
        pass
    with session('history', template) as cv:
        assert cv.search(grid([3])).best_score_ == 1.
    for name, resume in (('fresh', False), ('history', True)):
        with session(name, template, resume=resume) as cv:
            result = cv.search(grid([7, 3]))
        np.testing.assert_equal(result.cv_results_['mean_test_score'], direct)
        assert result.best_index_ == 1
        assert result.checkpoint_summary_['reused_folds'] == (2 if resume else 0)


def test_generator_key_includes_spawn_position_entropy_pool_and_draw_position():
    rng = np.random.default_rng([3, 7])
    seed = rng.bit_generator.seed_seq

    def key():
        return checkpoint._digest(checkpoint._stable(rng))

    keys = [key()]
    rng.spawn(1)
    keys.append(key())
    seed.entropy[0] += 1
    keys.append(key())
    seed.pool[0] ^= np.uint32(11)
    keys.append(key())
    rng.random()
    keys.append(key())
    assert len(set(keys)) == len(keys)


def test_generator_key_preserves_shared_entropy_in_subsequent_spawns():
    pair = [2, 3]
    shared, independent = (np.random.default_rng([2, 3]) for _ in range(2))
    shared.bit_generator.seed_seq.entropy[:] = [pair, pair]
    independent.bit_generator.seed_seq.entropy[:] = [pair.copy(), pair.copy()]
    assert checkpoint._stable(shared) != checkpoint._stable(independent)
    draws = []
    for rng in (shared, independent):
        entropy = rng.bit_generator.seed_seq.entropy
        entropy[0][0] = 7
        entropy[:] = [part[0] for part in entropy]
        draws.append(rng.spawn(1)[0].integers(2**31))
    assert draws[0] != draws[1]


@pytest.mark.parametrize('entropy', [range(3), np.array([2, 3], dtype=object)])
def test_generator_key_accepts_stock_integer_sequence_entropies(entropy):
    assert checkpoint._stable(np.random.default_rng(entropy)) == checkpoint._stable(np.random.default_rng(entropy))


@pytest.mark.parametrize('seed', [31, np.random.PCG64(31), np.random.MT19937(31)])
def test_random_state_checkpoint_keeps_public_draws_and_gaussian_cache(seed):
    rng = np.random.RandomState(seed)
    rng.normal()
    model = clone(LogisticRegression(random_state=rng))
    copied = model.random_state
    if type(seed) is not int and copied._bit_generator.seed_seq.state != seed.seed_seq.state:
        with pytest.raises(checkpoint.CheckpointError, match='spawning seed'):
            checkpoint.check_parameter_transport(rng)
    else:
        checkpoint.check_parameter_transport(rng)
    key = checkpoint._stable(rng)
    assert checkpoint._stable(copied) == key
    state = copied.get_state(legacy=False)
    assert state['has_gauss'] == 1
    copied.set_state(dict(state, gauss=state['gauss'] + 1.))
    assert checkpoint._stable(copied) != key
    copied.set_state(state)
    np.testing.assert_array_equal(rng.normal(size=8), copied.normal(size=8))


@pytest.mark.parametrize('engine', [np.random.MT19937, np.random.PCG64])
def test_supplied_random_state_with_frozen_sibling_and_reordered_grid(tmp_path, monkeypatch, engine):
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X, y = binary_rows()
    folds = list(KFold(2).split(X))
    template = Pipeline([('scale', FrozenEstimator(StandardScaler().fit(X))),
                         ('model', LogisticRegression(random_state=31))])
    legacy = LogisticRegression(random_state=np.random.RandomState(31))
    explicit = LogisticRegression(random_state=np.random.RandomState(engine(31)))
    lossy = clone(explicit).random_state._bit_generator.seed_seq.entropy != 31
    for resume in (False, True):
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, resume=resume, error_policy='raise') as cv:
            result = cv.search({'model': [legacy]})
            assert result.checkpoint_summary_['reused_folds'] == (2 if resume else 0)
            choices = [explicit, legacy] if resume else [legacy, explicit]
            if lossy:
                with pytest.raises(checkpoint.CheckpointError, match='spawning seed'):
                    cv.search({'model': choices})
                assert len(list(cv.folder.joinpath('folds').glob('*.json'))) == 2
            else:
                result = cv.search({'model': choices})
                assert result.checkpoint_summary_['reused_folds'] == (4 if resume else 2)


def test_legacy_rng_consumer_checked_after_grid_override_and_before_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, '_RANDOM_STATE_CLONES_KEEP_SEED', False)
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X, y = binary_rows()
    template = Pipeline([('model', SpawnDecision(np.random.RandomState(31)))])
    for resume in (False, True):
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, list(KFold(2).split(X)), resume=resume) as cv:
            safe = LogisticRegression(random_state=np.random.RandomState(31))
            result = cv.search({'model': [safe]})
            assert result.checkpoint_summary_['reused_folds'] == (2 if resume else 0)
            # An unverified parent can inspect the RNG of an otherwise verified child.
            for grid in ({}, {'model': [SpawnDecision(safe)]}):
                with pytest.raises(checkpoint.CheckpointError, match='verified RandomState consumer'):
                    cv.search(grid)
            assert len(list(cv.folder.joinpath('folds').glob('*.json'))) == 2


def test_final_fit_boundaries_refuse_unverified_legacy_rng_before_handoff_or_registration(tmp_path, monkeypatch):
    import adaptive_search
    from test_final_recovery import RecoveryFixture
    from test_final_thread_preflight import Workflow

    monkeypatch.setattr(checkpoint, '_RANDOM_STATE_CLONES_KEEP_SEED', False)
    workflow = Workflow(tmp_path, monkeypatch)
    model = Pipeline([('model', SpawnDecision(np.random.RandomState(31)))])
    with monkeypatch.context() as patch:
        patch.setattr(adaptive_search, 'clone_final_model', lambda *args, **kwargs: (model, False))
        with pytest.raises(checkpoint.CheckpointError, match='verified RandomState consumer'):
            workflow.run(name='adaptive')
    assert not (tmp_path / 'adaptive/cv-checkpoints/finalization/handoff.json').exists()
    workflow.interrupt_after_handoff()
    recovery = RecoveryFixture(workflow)
    with pytest.raises(checkpoint.CheckpointError, match='verified RandomState consumer'):
        recovery.recover(final_pipeline=model)
    assert not recovery.barrier.exists()
    assert not (recovery.finalization / 'attempts').exists()
    recovery.unchanged()


def test_numerical_confirmation_recognizes_parent_owned_integer_seeded_random_state(tmp_path, monkeypatch):
    from adaptive_search import AdaptiveSearchConfig
    from numerical_confirmation import NumericalConfirmationConfig, run_numerical_confirmation
    from search_support import bare_parameters
    from test_checkpoint_frozen_stages import split

    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    X, y, folds = split(np.linspace(-3., 3., 40))
    rng = np.random.RandomState(42)
    rng.normal()
    binary = EnsembleKernelDWD(M=1, theta=.5, lambd=.05, gamma=.5, random_state=rng,
                               max_iter=2, stopping='fixed', store_base_estimators=False)
    pipeline = Pipeline([('scale', FrozenEstimator(StandardScaler().fit(X))),
                         ('discarded', SpawnDecision({'states': (rng,)})), ('ensemble', binary)])
    with checkpoint.CheckpointedCV(tmp_path / 'parent', pipeline, X, y, folds, error_policy='raise') as parent:
        stage = parent.search({'discarded': ['passthrough'], 'ensemble__sv_selection_ratio': [.51, .525],
                               'ensemble__random_state': [rng]})
        stored_rng = parent.estimator['ensemble'].random_state
        assert stored_rng is not rng and stored_rng._bit_generator.seed_seq is None
        assert rng.get_state(legacy=False)['has_gauss'] == stored_rng.get_state(legacy=False)['has_gauss'] == 1
        params = [bare_parameters(p) for p in stage.cv_results_['params']]
        rows = [dict(stage='original', stage_index=i, params=p) for i, p in enumerate(params)]
        for resume in (False, True):
            report = run_numerical_confirmation(
                pipeline=parent.estimator, results={**stage.cv_results_, 'params': params}, rows=rows,
                searches={'original': stage}, folds=folds, X=X, y=y, run_dir=tmp_path / 'child',
                config=NumericalConfirmationConfig(max_iter=4, top_k=2),
                search_config=AdaptiveSearchConfig(regularization='lambd', refine=False, max_candidates=2),
                jobs=1, error_policy='raise', resume=resume, cv_seeds=None, seed_parameter=None,
                reuse_equivalent_folds=False, parent_identity=parent.identity_sha256)
            assert report['checkpoint_summary']['reused_folds'] == (4 if resume else 0)


def test_registered_external_reducer_cannot_erase_frozen_state(monkeypatch):
    X, y = binary_rows()
    positive = KernMD().fit(X, y)
    negative = KernMD().fit(X, -y)
    first = FrozenEstimator(positive)
    second = FrozenEstimator(negative)
    expected = [frozen.frozen_identity(item) for item in (first, second)]
    assert expected[0] != expected[1]

    def discard_state(model):
        raise AssertionError('Cannot delegate a pretrained snapshot to a copyreg reducer')

    monkeypatch.setitem(copyreg.dispatch_table, KernMD, discard_state)
    assert [frozen.frozen_identity(item) for item in (first, second)] == expected
    original = {'leaf': first, 'leaf__estimator': negative}
    parameters = frozen.snapshot_inputs(original)
    private = parameters['leaf'].set_params(estimator=parameters['leaf__estimator'])
    assert frozen.frozen_identity(private) == expected[1]
    np.testing.assert_array_equal(private.predict(X), -y)
    np.testing.assert_array_equal(first.predict(X), y)


def test_frozen_parent_is_rebuilt_without_a_registered_pipeline_reducer(monkeypatch):
    X, y = binary_rows()
    leaf = FrozenEstimator(KernMD().fit(X, -y))
    template = Pipeline([('inner', Pipeline([('leaf', leaf)]))])

    def discard_parent(model):
        raise AssertionError('Cannot use an ambient reducer on a parent of a frozen predictor')

    monkeypatch.setitem(copyreg.dispatch_table, Pipeline, discard_parent)
    captured = frozen.snapshot_inputs(template)
    assert captured is not template and captured['inner'] is not template['inner']
    assert captured['inner']['leaf'] is not leaf
    np.testing.assert_array_equal(captured.predict(X), -y)
    ordinary = Pipeline([('leaf', KernMD())])
    assert frozen.snapshot_inputs(ordinary) is ordinary


def test_nested_sharing_is_preserved_inside_one_fitted_pipeline_and_refused_across_two():
    X, _ = binary_rows()
    child = FrozenEstimator(StandardScaler().fit(X))
    first = FrozenEstimator(Pipeline([('left', child), ('right', child)]))
    stored = frozen.snapshot_inputs(first)
    assert stored.estimator['left'] is stored.estimator['right']
    second = FrozenEstimator(Pipeline([('other', child)]))
    with pytest.raises(frozen.FrozenCheckpointError, match='shared across a pretrained snapshot'):
        frozen.snapshot_inputs(Pipeline([('one', first), ('two', second)]))


def test_owned_grid_values_keep_sibling_setters_and_receipts_independent():
    X, y = binary_rows()
    caller = LogisticRegression(C=1., random_state=1)
    template = Pipeline([('scale', frozen.snapshot_inputs(FrozenEstimator(StandardScaler().fit(X)))),
                         ('model', LogisticRegression(random_state=3))])
    models, receipts = [], []
    for penalty in (2., 3.):
        original = {'model': caller, 'model__C': penalty}
        receipts.append(frozen.owned_candidate_parameters(original))
        params = frozen.owned_candidate_parameters(original)
        models.append(clone(template).set_params(**params))
    assert [model['model'].C for model in models] == [2., 3.]
    assert [receipt['model'].C for receipt in receipts] == [1., 1.]
    assert caller.C == 1.


def test_fresh_and_restored_bare_scalers_have_the_same_checkpoint_identity():
    rows = np.zeros((20, 2), dtype=int)
    scaler = StandardScaler(with_std=False).fit(rows)
    expected = frozen.frozen_identity(FrozenEstimator(scaler))
    wrapped = frozen.snapshot_inputs(FrozenEstimator(scaler))
    for _ in range(3):
        with frozen.owned_candidate_setters({'scale__estimator': scaler}) as values:
            wrapped.set_params(estimator=values['scale__estimator'])
        scaler = wrapped.estimator
        assert frozen.frozen_identity(FrozenEstimator(scaler)) == expected
        np.testing.assert_array_equal(scaler.transform(rows), np.zeros_like(rows))
    independent = StandardScaler(with_std=False).fit(rows)
    assert frozen.frozen_identity(FrozenEstimator(independent)) == expected


def test_selected_parent_decides_whether_bare_child_keeps_its_fit():
    X, y = binary_rows()
    trained = KernMD().fit(X, -y)
    wrapped = FrozenEstimator(KernMD().fit(X, y))
    template = Pipeline([('model', OneVsRestClassifier(KernMD()))])
    for parent in (OneVsRestClassifier(KernMD()), wrapped):
        values = {'model': parent, 'model__estimator': trained}
        model = clone(template)
        with frozen.owned_candidate_setters(values) as setters:
            model.set_params(**setters)
        if isinstance(parent, FrozenEstimator):
            np.testing.assert_array_equal(model.predict(X), -y)
        else:
            assert not hasattr(model['model'].estimator, 'classes_')
            np.testing.assert_array_equal(model.fit(X, y).predict(X), y)
    np.testing.assert_array_equal(trained.predict(X), -y)


def test_trainable_choices_discard_unrelated_learned_state_before_transport():
    X, y = binary_rows()
    trained = LogisticRegression(random_state=np.random.RandomState(1)).fit(X, y)
    trained.unrelated_state_ = object()
    for key in ('model', 'model__estimator'):
        with frozen.owned_candidate_setters({key: trained}) as params:
            ordinary = params[key]
            assert not hasattr(ordinary, 'classes_')
            assert not hasattr(ordinary, 'unrelated_state_')
            assert ordinary.random_state is not trained.random_state
            np.testing.assert_array_equal(ordinary.fit(X, y).predict(X), y)
    assert hasattr(trained, 'unrelated_state_')


@pytest.mark.parametrize('rng', [np.random.RandomState(1), np.random.default_rng(1)])
def test_frozen_stock_model_preserves_random_generator_state(rng):
    X, y = binary_rows()
    model = KernMD().fit(X, y)
    rng.normal()
    model.stored_rng_ = rng
    wrapped = FrozenEstimator(model)
    copied = frozen.snapshot_inputs(wrapped)
    assert frozen.frozen_identity(copied) == frozen.frozen_identity(wrapped)
    local_rng = copied.estimator.stored_rng_
    assert local_rng is not rng
    np.testing.assert_array_equal(local_rng.normal(size=7), rng.normal(size=7))


@pytest.mark.parametrize('code', ['i', 'I', 'l', 'q', 'g', 'G', 'U3', 'S3'])
@pytest.mark.parametrize('order', ['<', '>', '='])
def test_dtype_aliases_retain_their_scalar_class_width_and_byte_order(code, order):
    X, _ = binary_rows()
    model = StandardScaler().fit(X)
    dtype = np.dtype(code).newbyteorder(order)
    model.array_ = np.array([1, 2], dtype=dtype)
    model.scalar_ = model.array_[1]
    model.saved_dtype_ = dtype
    state = FrozenEstimator(model)
    key = frozen.frozen_identity(state)
    copy = clone(frozen.snapshot_inputs(state)).estimator
    for restored in (copy.array_.dtype, copy.saved_dtype_):
        assert restored.type is dtype.type
        assert restored.itemsize == dtype.itemsize
        assert restored.byteorder == dtype.byteorder
    assert type(copy.scalar_) is type(model.scalar_)
    np.testing.assert_array_equal(copy.array_, model.array_)
    canonical = np.dtype(dtype.str)
    if canonical.type is not dtype.type:
        model.array_ = model.array_.astype(canonical)
        model.scalar_ = model.array_[1]
        model.saved_dtype_ = canonical
        assert frozen.frozen_identity(state) != key


@pytest.mark.parametrize('template', [
    SVC(random_state=3), KernGDWD(max_iter=5, stopping='fixed'),
    EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., random_state=1,
                      max_iter=5, stopping='fixed', store_base_estimators=True),
    EnsembleKernelSVM(M=1, theta=1., sv_selection_ratio=1., random_state=1, store_base_estimators=True),
    OvOClassifier(KernMD()),
], ids=lambda model: type(model).__name__)
def test_supported_stock_predictors_keep_decisions_and_saved_state(template):
    X, y = binary_rows()
    if isinstance(template, OvOClassifier):
        X = np.vstack([X, [[0., 3.], [.1, 4.], [-.2, 3.5]]])
        y = np.r_[y, [2, 2, 2]]
    model = clone(template).fit(X, y)
    wrapped = FrozenEstimator(model)
    snapshot = frozen.snapshot_inputs(wrapped)
    identity = frozen.frozen_identity(wrapped)
    for restored in (snapshot, clone(snapshot), pickle.loads(pickle.dumps(snapshot))):
        assert frozen.frozen_identity(restored) == identity
        np.testing.assert_array_equal(restored.predict(X), model.predict(X))
        evidence = 'vote_counts' if isinstance(model, OvOClassifier) else 'decision_function'
        np.testing.assert_array_equal(getattr(restored, evidence)(X), getattr(model, evidence)(X))
