"""Learned preprocessors must follow the adaptive winner through refit and recovery."""
import copyreg
import pickle
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Barrier, Event

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from test_final_thread_preflight import Workflow, adaptive_search, cv_checkpoint
import checkpoint_frozen
import final_recovery
from path_support import extended_path
from search_support import json_safe


def fitted_scaler(X, mean):
    return StandardScaler(with_std=False).fit(np.full_like(X, mean))


class PredictionHeads(ClassifierMixin, BaseEstimator):
    """Score two batches with declared pretrained heads when the marker feature is set."""

    def __init__(self, first, second, learner, order):
        self.first = first
        self.second = second
        self.learner = learner
        self.order = order

    def fit(self, X, y):
        self.head_ = clone(self.first)
        self.learner_ = clone(self.learner).fit(X[:, :1], y)
        self.classes_ = self.learner_.classes_
        return self

    def predict(self, X):
        if not X[0, 1]:
            return self.learner_.predict(X[:, :1])
        left, right = np.array_split(X[:, :1], 2)
        original = self.head_.estimator
        blocked = (cv_checkpoint.CheckpointError, checkpoint_frozen.FrozenCheckpointError)
        read, replaced = Event(), Event()

        def predict_left():
            if self.order == 'write-first':
                assert replaced.wait(10)
            try:
                return self.head_.predict(left)
            except blocked:
                # A library may suppress a worker error and return a finite fallback.
                return np.full(len(left), self.classes_[0])
            finally:
                read.set()

        def replace(target):
            try:
                self.head_.set_params(estimator=target)
            except blocked:
                pass

        def predict_right():
            if self.order == 'independent':
                return self.second.predict(right)
            if self.order == 'read-first':
                assert read.wait(10)
            try:
                replace(self.second.estimator)
            finally:
                replaced.set()
            return self.head_.predict(right)

        try:
            if self.order == 'serial':
                return np.concatenate((predict_left(), predict_right()))
            with ThreadPoolExecutor(max_workers=1) as pool:
                first = pool.submit(predict_left)
                second = predict_right()
                return np.concatenate((first.result(), second))
        finally:
            if self.order != 'independent':
                replace(original)


def prediction_case(order):
    def tree(threshold):
        return FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=7).fit(
            [[threshold - 1.], [threshold + 1.]], [0, 1]))

    values = np.tile([-3., -1., 1., 3.], 8)
    X = np.column_stack((values, np.zeros(len(values))))
    marked = X.copy()
    marked[:, 1] = 1.
    model = Pipeline([('model', PredictionHeads(tree(0.), tree(100.), SVC(random_state=7), order))])
    return model, X, (values > 0).astype(int), marked, list(KFold(2).split(X))


@pytest.mark.parametrize('order', ['serial', 'independent', 'read-first', 'write-first'])
def test_unverified_prediction_workers_refused_before_cv(tmp_path, order):
    model, _, y, marked, folds = prediction_case(order)
    checkpoint_dir = Path(extended_path(tmp_path)) / 'cv-checkpoints'
    # The two forced orders alone move eight of the 32 raw predictions.
    raw = clone(model).fit(marked, y)
    assert raw.score(marked, y) == (.5 if order == 'write-first' else .75)
    for resume in (False, True):
        with pytest.raises(cv_checkpoint.CheckpointError, match=r'Frozen checkpoint policy refused estimator\.model'):
            with cv_checkpoint.CheckpointedCV(tmp_path, model, marked, y, folds, jobs=1, resume=resume) as cv:
                cv.search({})
        assert not checkpoint_dir.exists()


@pytest.mark.parametrize(('order', 'recover'), [('write-first', False), ('read-first', True),
                                               ('serial', True), ('independent', False)])
def test_unverified_prediction_workers_refused_before_held_out_scoring(tmp_path, monkeypatch, order, recover):
    workflow = Workflow(tmp_path, monkeypatch)
    model, X, y, marked, folds = prediction_case(order)
    workflow.X, workflow.y, workflow.test_X, workflow.test_y, workflow.folds = X, y, marked, y.copy(), folds
    prefix = 'model__' if recover else 'model__learner__'
    workflow.grid = {prefix + 'C': [1., 2.], prefix + 'gamma': [1.]}
    workflow.config = adaptive_search.AdaptiveSearchConfig(regularization='C', prefix=prefix,
                                                           refine=False, max_candidates=2)
    if recover:
        # Commit a valid stock handoff, then submit a custom predictor with
        # access to the frozen heads for the otherwise untouched final attempt.
        workflow.pipeline = Pipeline([('model', SVC(random_state=7))])
        workflow.interrupt_after_handoff()
        records = workflow.hashes()
        source = workflow.root / 'run'
        output = workflow.root / 'attempt'
        with pytest.raises(cv_checkpoint.CheckpointError, match=r'Frozen checkpoint policy refused estimator\.model'):
            final_recovery.recover_final_fit(model, X, y, marked, y, source, output, final_native_threads=1)
        assert workflow.hashes() == records
        assert not output.exists()
        assert not (source / 'cv-checkpoints/finalization/scoring-started.json').exists()
    else:
        workflow.pipeline = model
        with pytest.raises(cv_checkpoint.CheckpointError, match=r'Frozen checkpoint policy refused estimator\.model'):
            workflow.run()
        assert not workflow.hashes()


def _worker_result(wrapper, try_write):
    # A real nested estimator may catch its fit error and return a fallback.
    def use():
        if try_write:
            try:
                wrapper.set_params(estimator=StandardScaler().fit([[5.], [5.]]))
            except cv_checkpoint.CheckpointError:
                pass
        return wrapper.transform([[1.]]).tolist()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(use).result()


@pytest.mark.parametrize('owner_first', [False, True])
def test_foreign_reader_and_owner_replacement_refuse_in_either_order(owner_first):
    original = FrozenEstimator(StandardScaler(with_std=False).fit([[0.], [0.]]))
    replacement = StandardScaler(with_std=False).fit([[5.], [5.]])
    with checkpoint_frozen.candidate_clones(for_fit=True):
        owned = clone(checkpoint_frozen.snapshot_inputs(original))
    with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
        with checkpoint_frozen.threaded_write_scope(owned, []), ThreadPoolExecutor(max_workers=1) as pool:
            if owner_first:
                owned.set_params(estimator=replacement)
                with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
                    pool.submit(lambda: owned.transform([[1.]])).result()
            else:
                assert pool.submit(lambda: owned.estimator.transform([[1.]])).result().tolist() == [[1.]]
                with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
                    owned.set_params(estimator=replacement)
    assert original.transform([[1.]]).tolist() == [[1.]]


@pytest.mark.parametrize('worker_transport', [False, True])
def test_private_nested_fitted_members_keep_aliases_and_regain_stock_public_state(worker_transport):
    raw = FrozenEstimator(StandardScaler(with_std=False).fit([[0.], [0.]]))
    pipeline = Pipeline([('first', raw), ('second', raw)]).fit([[-1.], [1.]])
    pipeline.learned_ = {'member': raw}
    source = FrozenEstimator(pipeline)
    token = checkpoint_frozen.frozen_identity(source)
    with checkpoint_frozen.publish_frozen_outputs():
        template = checkpoint_frozen.snapshot_inputs(source)
        if worker_transport:
            template = pickle.loads(pickle.dumps(template))
        with checkpoint_frozen.candidate_clones(for_fit=True):
            owned = clone(template)
        step = owned.estimator['first']
        assert step is owned.estimator['second'] is owned.estimator.learned_['member']
        assert step is not raw and type(step) is checkpoint_frozen._CheckpointFrozen
        assert checkpoint_frozen.frozen_identity(owned) == token
        with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
            with checkpoint_frozen.threaded_write_scope(owned, []):
                assert _worker_result(step, True) == [[1.]]
    assert type(owned) is type(step) is FrozenEstimator
    assert vars(step).keys() == {'estimator'}
    assert step is owned.estimator.learned_['member'] is owned.estimator['second']
    assert checkpoint_frozen.frozen_identity(owned) == token


@pytest.mark.parametrize('transport', ['deepcopy', 'checked-cache', 'loky'])
def test_secondary_frozen_write_cannot_be_hidden_after_transport(transport):
    frozen = FrozenEstimator(StandardScaler(with_std=False).fit([[0.], [0.]]))
    with checkpoint_frozen.candidate_clones(for_fit=True):
        wrapper = clone(checkpoint_frozen.snapshot_inputs(frozen))
    failures = []

    def evaluate(try_write):
        if transport == 'loky':
            return Parallel(n_jobs=2, backend='loky')([delayed(_worker_result)(wrapper, try_write)])[0]
        if transport == 'checked-cache':
            # The scientific reduction carries no temporary transport token.
            restore, args = wrapper._scientific_reduction()

            def restore_in_worker():
                with checkpoint_frozen.bind_write_scope(failures):
                    return restore(*args)
            with ThreadPoolExecutor(max_workers=1) as pool:
                target = pool.submit(restore_in_worker).result()
        else:
            target = deepcopy(wrapper)
        return _worker_result(target, try_write)

    with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
        with checkpoint_frozen.threaded_write_scope(wrapper, failures):
            assert evaluate(False) == [[1.]]
            assert evaluate(True) == [[1.]]
            with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
                checkpoint_frozen.check_write_failures(failures)


def test_worker_frozen_permit_checks_the_actual_predictor():
    X = np.array([[-1.], [1.]])
    submitted = FrozenEstimator(fitted_scaler(X, 0.))
    permitted = FrozenEstimator(fitted_scaler(X, 5.))
    search = GridSearchCV(Pipeline([('scale', submitted)]),
                          {'scale__estimator': [permitted]}, n_jobs=2, cv=2, error_score=-1.)
    with checkpoint_frozen.candidate_clones(for_fit=True):
        owned = clone(checkpoint_frozen.snapshot_inputs(search))
    target = owned.estimator['scale']
    failures = []
    with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
        with checkpoint_frozen.threaded_write_scope(owned, failures), ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(target.set_params, estimator=owned.param_grid['scale__estimator'][0]).result()
            assert target.transform([[5.]]).tolist() == [[0.]]
            replacement = FrozenEstimator(fitted_scaler(X, 10.))
            with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
                pool.submit(setattr, target, 'estimator', replacement).result()


def test_overlapping_frozen_fits_keep_their_own_failures():
    raw = FrozenEstimator(StandardScaler(with_std=False).fit([[0.], [0.]]))
    overlap = Barrier(2)

    def fit(unsafe):
        with checkpoint_frozen.candidate_clones(for_fit=True):
            wrapper = clone(checkpoint_frozen.snapshot_inputs(raw))
        with checkpoint_frozen.threaded_write_scope(wrapper, []):
            overlap.wait(timeout=10)
            assert _worker_result(wrapper, unsafe) == [[1.]]
            if unsafe:
                # A copy restored outside either operation has no write
                # permit. Its error belongs solely to its caller.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    restore, args = wrapper._scientific_reduction()
                    detached = pool.submit(restore, *args).result()
                with pytest.raises(checkpoint_frozen.FrozenCheckpointError):
                    detached.set_params(estimator=StandardScaler())
            overlap.wait(timeout=10)
        return wrapper.transform([[1.]]).tolist()

    with ThreadPoolExecutor(max_workers=2) as pool:
        good, bad = pool.submit(fit, False), pool.submit(fit, True)
        assert good.result() == [[1.]]
        with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
            bad.result()


def test_read_only_frozen_voter_allows_tuning_nested_tree(tmp_path):
    X = np.tile([[-1.], [1.]], (12, 1))
    y = np.tile([0, 1], 12)
    direct = DecisionTreeClassifier(random_state=3).fit(X, y)
    inner = GridSearchCV(DecisionTreeClassifier(random_state=4), {}, cv=2, n_jobs=1, error_score='raise')
    voting = VotingClassifier([('study', inner), ('reference', FrozenEstimator(direct))], n_jobs=1)
    model = GridSearchCV(voting, {'study__estimator__max_depth': [1, 2]}, cv=2, n_jobs=1, error_score='raise')
    folds = list(KFold(2).split(X))
    expected = [clone(model).fit(X[t], y[t]).score(X[v], y[v]) for t, v in folds]
    assert expected == [1., 1.]
    for resume in (False, True):
        with cv_checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, jobs=1, resume=resume) as cv:
            result = cv.search({})
        assert [result.cv_results_[f'split{i}_test_score'][0] for i in range(2)] == expected


@pytest.mark.parametrize('write_to_frozen', [False, True])
def test_parallel_voting_distinguishes_fitted_and_trainable_owners(tmp_path, write_to_frozen):
    X = np.tile([[-1.], [1.]], (12, 1))
    y = np.tile([0, 1], 12)
    tree = DecisionTreeClassifier(random_state=3)
    frozen = FrozenEstimator(clone(tree).fit(X, y))
    bag = BaggingClassifier(n_estimators=1, random_state=4, n_jobs=1)
    model = VotingClassifier([('bag', bag), ('reference', frozen)], n_jobs=1)
    grid = ({'reference__estimator': [frozen, FrozenEstimator(clone(tree).fit(X, 1 - y))]}
            if write_to_frozen else {'bag__estimator': [tree]})
    search = GridSearchCV(model, grid, n_jobs=2, cv=2, error_score='raise')
    folds = list(KFold(2).split(X))
    if write_to_frozen:
        with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
            with cv_checkpoint.CheckpointedCV(tmp_path, search, X, y, folds) as cv:
                cv.search({})
        assert not list(tmp_path.rglob('folds/*.json'))
    else:
        with cv_checkpoint.CheckpointedCV(tmp_path, search, X, y, folds) as cv:
            result = cv.search({})
        assert result.cv_results_['mean_test_score'].tolist() == [1.]


@pytest.mark.parametrize(('keep_alias', 'layout'), [(False, list), (True, list), (False, tuple)])
def test_fixed_frozen_setter_and_named_step_replacement(tmp_path, keep_alias, layout):
    X = np.tile([[-1.], [1.]], (12, 1))
    y = np.tile([0, 1], 12)
    original = FrozenEstimator(fitted_scaler(X, 0.))
    steps = [('scale', original)]
    if keep_alias:
        steps.append(('also_scale', original))
    steps.append(('tree', DecisionTreeClassifier(random_state=4)))
    grid = [{'scale__estimator': [FrozenEstimator(fitted_scaler(X, 10.))]},
            {'scale': [FrozenEstimator(fitted_scaler(X, 0.))]}]
    model = GridSearchCV(Pipeline(layout(steps)), grid, n_jobs=2, cv=2, error_score='raise')
    folds = list(KFold(2).split(X))
    if keep_alias or layout is tuple:
        with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
            with cv_checkpoint.CheckpointedCV(tmp_path, model, X, y, folds) as cv:
                cv.search({})
        assert not list(tmp_path.rglob('folds/*.json'))
    else:
        with cv_checkpoint.CheckpointedCV(tmp_path, model, X, y, folds) as cv:
            result = cv.search({})
        assert [result.cv_results_[f'split{i}_test_score'][0] for i in range(2)] == [1., 1.]


def test_concurrent_frozen_folds_keep_callback_context_and_numerical_scores(monkeypatch):
    X = np.tile([[-1.], [1.]], (12, 1))
    y = np.tile([0, 1], 12)
    pipe = Pipeline([('scale', FrozenEstimator(fitted_scaler(X, 0.))),
                     ('tree', DecisionTreeClassifier(random_state=3))])
    with checkpoint_frozen.candidate_clones(for_fit=True):
        search = clone(checkpoint_frozen.snapshot_inputs(
            GridSearchCV(pipe, {}, n_jobs=2, cv=2, error_score=-1., refit=False)))
    shared = search.estimator['scale']
    original = FrozenEstimator.fit
    both = Barrier(2)
    observed = []

    def overlap(wrapper, *args, **kwargs):
        if wrapper is shared:
            parent = getattr(wrapper, '_parent_callback_ctx', None)
            both.wait(timeout=10)
            if parent is not None:
                assert wrapper._parent_callback_ctx is parent
                # A nested propagation for the very same frozen step restores
                # the active outer propagation when its context exits.
                with parent.propagate_callback_context(wrapper):
                    assert wrapper._parent_callback_ctx is parent
                assert wrapper._parent_callback_ctx is parent
            observed.append(parent)
        return original(wrapper, *args, **kwargs)

    monkeypatch.setattr(FrozenEstimator, 'fit', overlap)
    with parallel_config(backend='threading'):
        search.fit(X, y)
    assert len(observed) == 2
    if observed[0] is not None:
        assert observed[0] is not observed[1]
    assert not hasattr(shared, '_parent_callback_ctx')
    assert search.cv_results_['mean_test_score'].tolist() == [1.]


@pytest.mark.parametrize('layout', ['choices', 'conditional', 'parallel-parent', 'new-inner-grid', 'new-owner',
                                    'new-grandchild-grid', 'enable-grandchild-workers'])
def test_parallel_inner_search_cannot_mix_frozen_replacements(tmp_path, layout):
    X = np.tile([[-1.], [1.]], (12, 1))
    y = np.tile([0, 1], 12)
    a, b = [FrozenEstimator(fitted_scaler(X, mean)) for mean in (0., 10.)]
    predictor = FrozenEstimator(DecisionTreeClassifier(random_state=3).fit([[-1.], [1.]], [0, 1]))
    pipe = Pipeline([('x', FrozenEstimator(fitted_scaler(X, 0.))), ('tree', predictor)])
    grid = {'x__estimator': [a, b]} if layout != 'conditional' else [{}, {'x__estimator': [b]}]
    split = [(np.arange(12), np.arange(12, 24))]
    serial = GridSearchCV(pipe, grid, cv=split, n_jobs=1, scoring='accuracy', error_score=-1., refit=False)
    assert serial.fit(X, y).cv_results_['mean_test_score'].tolist() == [1., .5]
    pipe['x'].set_params(estimator=fitted_scaler(X, 0.))
    if layout == 'parallel-parent':
        submitted = CalibratedClassifierCV(estimator=serial, cv=2, n_jobs=2)
    elif layout == 'new-inner-grid':
        inner = GridSearchCV(pipe, {}, n_jobs=2, cv=2, error_score=-1.)
        submitted = GridSearchCV(inner, {'param_grid': [[{'x__estimator': [a, b]}]]}, n_jobs=1,
                                 error_score=-1.)
    elif layout == 'new-owner':
        inner = GridSearchCV(Pipeline([('x', StandardScaler()), ('tree', predictor)]), grid, n_jobs=2,
                             cv=2, error_score=-1.)
        submitted = GridSearchCV(inner, {'estimator__x': [pipe['x']]}, n_jobs=1, error_score=-1.)
    elif layout == 'enable-grandchild-workers':
        child = GridSearchCV(pipe, grid, n_jobs=1, cv=2, error_score=-1.)
        inner = GridSearchCV(child, {}, n_jobs=1, cv=2, error_score=-1.)
        submitted = GridSearchCV(inner, {'param_grid': [[{'n_jobs': [2]}]]}, n_jobs=1, error_score=-1.)
    elif layout == 'new-grandchild-grid':
        child = GridSearchCV(pipe, {}, n_jobs=2, cv=2, error_score=-1.)
        inner = GridSearchCV(child, {}, n_jobs=1, cv=2, error_score=-1.)
        proposed = {'param_grid': [[{'x__estimator': [a, b]}]]}
        submitted = GridSearchCV(inner, {'param_grid': [[proposed]]}, n_jobs=1, error_score=-1.)
    else:
        submitted = serial.set_params(n_jobs=2)
    # At the real checkpoint entry point, a finite sklearn error_score
    # cannot hide a refusal by substituting a score for one of the fits.
    with pytest.raises(cv_checkpoint.CheckpointError, match='Concurrent inner fits'):
        with cv_checkpoint.CheckpointedCV(tmp_path, submitted, X, y, list(KFold(2).split(X))) as cv:
            cv.search({})
    assert not list(tmp_path.rglob('folds/*.json'))


@pytest.mark.parametrize('inner_jobs', [1, 2])
def test_selected_nested_search_keeps_frozen_sharing_in_final_fit_and_recovery(
        tmp_path, monkeypatch, inner_jobs):
    workflow = Workflow(tmp_path, monkeypatch)
    X = np.tile([[7.], [9.], [11.], [13.]], (8, 1))
    y = np.tile([-1, -1, 1, 1], 8)
    folds = list(KFold(2).split(X))
    prefix = 'search__estimator__term__'

    def pipeline(shared):
        def frozen_scale(mean):
            return FrozenEstimator(fitted_scaler(X, mean))
        first = frozen_scale(0.)
        second = first if shared else frozen_scale(0.)
        trainable = Pipeline([('a', first), ('b', second), ('term', SVC(kernel='linear', random_state=7))])
        predictor = FrozenEstimator(SVC(kernel='linear', random_state=7).fit([[-1.], [1.]], [-1, 1]))
        grid = {'a__estimator': [Pipeline([('s', frozen_scale(5.))])], 'term': [predictor]}
        return Pipeline([('search', GridSearchCV(trainable, grid, cv=2, scoring='accuracy',
                                                 n_jobs=inner_jobs, error_score='raise'))])

    workflow.X, workflow.y, workflow.test_X, workflow.test_y, workflow.folds = X, y, X.copy(), y.copy(), folds
    workflow.pipeline = pipeline(True)
    workflow.grid = {prefix + 'C': [1., 2.], prefix + 'gamma': [4.]}
    workflow.config = adaptive_search.AdaptiveSearchConfig(regularization='C', prefix=prefix, refine=False,
                                                           max_candidates=2)
    normal = workflow.run(name='normal')
    parameters = normal['selection']['parameters']
    direct = pipeline(True).set_params(**parameters).fit(X, y)
    distinct = pipeline(False).set_params(**parameters).fit(X, y)
    assert direct.score(X, y) == 1. and distinct.score(X, y) == .5
    assert normal['selection']['mean_cv_accuracy'] == normal['completed']['held_out_accuracy'] == 1.
    assert workflow.run(name='normal', resume=True)['resumed_completed']

    workflow.interrupt_after_handoff()
    args = X, y, X.copy(), y.copy(), workflow.root / 'run', workflow.root / 'attempt'
    with pytest.raises(cv_checkpoint.CheckpointError, match='differs from the accepted final model'):
        final_recovery.recover_final_fit(pipeline(False).set_params(**parameters), *args, final_native_threads=1)
    selected = pipeline(True).set_params(**parameters)
    recovered = final_recovery.recover_final_fit(selected, *args, final_native_threads=1)
    assert recovered['completed']['cv_fits_performed'] == 0
    assert recovered['completed']['held_out_predict_calls'] == recovered['completed']['held_out_accuracy'] == 1
    assert final_recovery.recover_final_fit(selected, *args, final_native_threads=1, resume=True)['resumed_completed']

    for value in (normal, recovered):
        model = value['model']['search'].best_estimator_
        assert model['a'] is model['b'] and type(model['a']) is FrozenEstimator
        np.testing.assert_array_equal(model.predict(X), direct.predict(X))
        scaler = model['a'].estimator['s'].estimator
        scaler.fit(np.zeros_like(X))
        assert model.score(X, y) == .5
        with cv_checkpoint.CheckpointedCV(tmp_path / str(id(model)), FrozenEstimator(model), X, y, folds) as cv:
            assert cv.search({}).best_score_ == .5
    assert selected['search'].estimator['a'].estimator.mean_.tolist() == [0.]


def test_adaptive_search_refuses_ambiguous_bare_fitted_choices_before_cv(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    shifted, centered = [fitted_scaler(workflow.X, n) for n in (2, 0)]
    reduced = []

    def drop_fitted_state(scaler):
        reduced.append(id(scaler))
        return StandardScaler, ()

    monkeypatch.setitem(copyreg.dispatch_table, StandardScaler, drop_fitted_state)
    key = 'transform__estimator'
    fixed = {'ensemble__gamma': [4.], 'ensemble__lambd': [4.]}
    workflow.pipeline.set_params(transform=FrozenEstimator(centered))
    workflow.grid = {**fixed, key: [shifted, centered]}
    assert adaptive_search.parameter_hash({key: shifted}) == adaptive_search.parameter_hash({key: centered})
    assert reduced
    reduced.clear()
    counts = workflow.cv_count, workflow.final_count, workflow.held_out_count
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'transform\.estimator.*registered reducer'):
        workflow.run(name='ambiguous')
    assert not reduced
    assert (workflow.cv_count, workflow.final_count, workflow.held_out_count) == counts
    assert not (workflow.root / 'ambiguous/cv-checkpoints/identity.json').exists()

    # Whole-step replacement carries the immutable state through the same
    # adaptive planner even while the caller's lossy reducer is registered.
    workflow.grid = {**fixed, 'transform': [FrozenEstimator(shifted), FrozenEstimator(centered)]}
    result = workflow.run(name='explicit')
    assert result['coarse_search'].cv_results_['mean_test_score'].tolist() == [0., 1.]
    assert result['selection']['candidate_index'] == 1
    assert result['completed']['held_out_accuracy'] == 1.
    assert workflow.run(name='explicit', resume=True)['resumed_completed']
    assert not reduced


@pytest.mark.parametrize('layout', ['step', 'nested-step-list'])
@pytest.mark.parametrize('comparator', ['frozen', 'trainable-first', 'trainable-last'])
def test_adaptive_checks_nested_frozen_choices_against_an_ordinary_or_frozen_peer(
        tmp_path, monkeypatch, layout, comparator):
    workflow = Workflow(tmp_path, monkeypatch)
    shifted = Pipeline([('scale', FrozenEstimator(fitted_scaler(workflow.X, 2)))])
    other = (FrozenEstimator(fitted_scaler(workflow.X, 0)) if comparator == 'frozen'
             else StandardScaler(with_mean=False, with_std=False))
    centered = Pipeline([('scale', other)])
    options = [centered, shifted] if comparator == 'trainable-first' else [shifted, centered]
    if layout == 'step':
        name, choices = 'transform', options
    else:
        name = 'steps'
        choices = [[('transform', option), ('ensemble', workflow.pipeline['ensemble'])] for option in options]
    workflow.grid = {'ensemble__gamma': [4.], 'ensemble__lambd': [4.], name: choices}
    clean = workflow.run(name='clean')
    expected = [1., 0.] if comparator == 'trainable-first' else [0., 1.]
    assert clean['coarse_search'].cv_results_['mean_test_score'].tolist() == expected
    assert clean['selection']['candidate_index'] == expected.index(1.)
    assert clean['completed']['held_out_accuracy'] == 1.

    reduced = []

    def drop_steps(pipeline):
        reduced.append(id(pipeline))
        return Pipeline, ([],)

    monkeypatch.setitem(copyreg.dispatch_table, Pipeline, drop_steps)
    assert adaptive_search.parameter_hash({name: choices[0]}) == adaptive_search.parameter_hash({name: choices[1]})
    assert reduced
    reduced.clear()
    counts = workflow.cv_count, workflow.final_count, workflow.held_out_count
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'transform.*serialization'):
        workflow.run(name='ambiguous')
    assert not reduced
    assert (workflow.cv_count, workflow.final_count, workflow.held_out_count) == counts
    assert not (workflow.root / 'ambiguous/cv-checkpoints/identity.json').exists()


@pytest.mark.parametrize('frozen_sibling', [False, True])
def test_adaptive_refuses_trainable_choices_with_identical_hashes(tmp_path, monkeypatch, frozen_sibling):
    workflow = Workflow(tmp_path, monkeypatch)
    if frozen_sibling:
        workflow.pipeline.steps.insert(0, ('fixed', FrozenEstimator(fitted_scaler(workflow.X, 0))))
    workflow.grid['transform'] = [StandardScaler(with_mean=False), StandardScaler(with_mean=True)]
    monkeypatch.setitem(copyreg.dispatch_table, StandardScaler, lambda obj: (StandardScaler, ()))
    with pytest.raises(cv_checkpoint.CheckpointError, match="choices for 'transform'.*same joblib hash"):
        workflow.run()
    assert not (workflow.root / 'run/cv-checkpoints/identity.json').exists()


@pytest.mark.parametrize('choice', ['whole-step', 'child'])
def test_adaptive_refit_and_completed_replay_bind_the_selected_preprocessor(tmp_path, monkeypatch, choice):
    workflow = Workflow(tmp_path, monkeypatch)
    trained = fitted_scaler(workflow.X, 0)
    original = FrozenEstimator(fitted_scaler(workflow.X, 6))
    wrapper = FrozenEstimator(trained)
    if choice == 'whole-step':
        key = 'transform'
        workflow.grid[key] = [wrapper]
    else:
        key = 'transform__estimator'
        workflow.pipeline.set_params(transform=original)
        workflow.grid[key] = [trained]
    # A caller refits its object after CV has ranked the candidates.
    original_clone = adaptive_search.clone_final_model

    def change_input_before_final_clone(*args, **kwargs):
        trained.fit(np.full_like(workflow.X, 20))
        return original_clone(*args, **kwargs)

    monkeypatch.setattr(adaptive_search, 'clone_final_model', change_input_before_final_clone)
    result = workflow.run()
    transform = result['model']['transform']
    assert result['selection']['mean_cv_accuracy'] == result['completed']['held_out_accuracy'] == 1.
    assert transform is not wrapper and transform is not original and transform.estimator is not trained
    np.testing.assert_array_equal(transform.estimator.mean_, [0., 0.])
    np.testing.assert_array_equal(trained.mean_, [20., 20.])
    np.testing.assert_array_equal(original.estimator.mean_, [6., 6.])
    counts = workflow.cv_count, workflow.final_count, workflow.held_out_count
    with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
        workflow.run(resume=True)
    same = fitted_scaler(workflow.X, 0)
    workflow.grid[key] = [FrozenEstimator(same) if choice == 'whole-step' else same]
    replay = workflow.run(resume=True)
    assert replay['resumed_completed'] and json_safe(replay['completed']) == json_safe(result['completed'])
    assert counts == (workflow.cv_count, workflow.final_count, workflow.held_out_count)
    selected = replay['selection']['parameters'][key]
    scaler = selected.estimator if choice == 'whole-step' else selected
    assert type(scaler) is StandardScaler and scaler is not same
    np.testing.assert_array_equal(scaler.mean_, [0., 0.])
    rebuilt = clone(workflow.pipeline).set_params(**replay['selection']['parameters']).fit(workflow.X, workflow.y)
    np.testing.assert_array_equal(rebuilt.predict(workflow.test_X), result['model'].predict(workflow.test_X))


def test_independent_recovery_accepts_the_selected_fitted_child_only(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.pipeline.set_params(transform=FrozenEstimator(fitted_scaler(workflow.X, 6)))
    workflow.grid['transform__estimator'] = [fitted_scaler(workflow.X, 0)]
    workflow.interrupt_after_handoff()
    fits_after_cv = workflow.cv_count
    selected = Pipeline([('transform', FrozenEstimator(fitted_scaler(workflow.X, 20))),
                         ('ensemble', workflow.pipeline['ensemble'])])
    selected.set_params(ensemble__gamma=4., ensemble__lambd=4.)
    args = (selected, workflow.X, workflow.y, workflow.test_X, workflow.test_y,
            workflow.root / 'run', workflow.root / 'attempt')
    with pytest.raises(cv_checkpoint.CheckpointError, match='differs from the accepted final model'):
        final_recovery.recover_final_fit(*args, final_native_threads=1)
    supplied = FrozenEstimator(fitted_scaler(workflow.X, 0))
    selected.set_params(transform=supplied)
    recovered = final_recovery.recover_final_fit(*args, final_native_threads=1)
    assert recovered['completed']['held_out_accuracy'] == 1.
    assert recovered['completed']['cv_fits_performed'] == 0
    assert recovered['model']['transform'] is not supplied
    assert recovered['model']['transform'].estimator is not supplied.estimator
    replayed = final_recovery.recover_final_fit(*args, final_native_threads=1, resume=True)
    assert replayed['resumed_completed'] and workflow.cv_count == fits_after_cv


def test_adaptive_frozen_child_can_use_an_already_trained_unseeded_classifier(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    trained = LogisticRegression().fit(workflow.X * 2, workflow.y)
    other = LogisticRegression().fit(workflow.X * 2, 1 - workflow.y)
    selector = SelectFromModel(FrozenEstimator(other), threshold=0.)
    workflow.pipeline.set_params(transform=selector)
    workflow.grid['transform__estimator__estimator'] = [trained]
    result = workflow.run()
    assert result['completed']['held_out_accuracy'] == 1.
    actual = result['model']['transform'].estimator_.estimator
    np.testing.assert_array_equal(actual.coef_, trained.coef_)
    assert actual is not trained and selector.estimator.estimator is other
    assert workflow.run(resume=True)['resumed_completed']


def test_bare_trained_pipeline_keeps_learned_state_outside_its_nested_frozen_step(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)

    def trained(mean):
        fixed = FrozenEstimator(StandardScaler(with_std=False, with_mean=False).fit(workflow.X))
        return Pipeline([('fixed', fixed), ('center', StandardScaler(with_std=False))]).fit(
            np.full_like(workflow.X, mean))

    workflow.pipeline.set_params(transform=FrozenEstimator(trained(6)))
    workflow.grid = {'ensemble__gamma': [4.], 'ensemble__lambd': [4.],
                     'transform__estimator': [trained(2), trained(0)]}
    result = workflow.run()
    assert result['coarse_search'].cv_results_['mean_test_score'].tolist() == [0., 1.]
    assert result['selection']['candidate_index'] == 1
    assert result['completed']['held_out_accuracy'] == 1.
    np.testing.assert_array_equal(result['model']['transform'].estimator['center'].mean_, [0., 0.])
    workflow.grid['transform__estimator'] = [trained(2), trained(0)]
    assert workflow.run(resume=True)['resumed_completed']
    # The changed part belongs to the outer fitted Pipeline. Its nested frozen
    # step and every constructor parameter are unchanged.
    workflow.grid['transform__estimator'] = [trained(2), trained(3)]
    with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
        workflow.run(resume=True)


def test_frozen_grid_reaches_budget_check_without_expanding_its_product(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.config = adaptive_search.AdaptiveSearchConfig(refine=False, max_candidates=1)
    workflow.grid = {'ensemble__lambd': range(1, 22), 'ensemble__gamma': range(1, 22),
                     'transform__estimator': [fitted_scaler(workflow.X, 0)]}
    workflow.pipeline.set_params(transform=FrozenEstimator(fitted_scaler(workflow.X, 6)))
    planned = False
    plan = adaptive_search.next_search_stage
    iterate = adaptive_search.ParameterGrid.__iter__

    def planner(*args, **kwargs):
        nonlocal planned
        planned = True
        return plan(*args, **kwargs)

    def checked_iter(grid):
        assert planned, 'Expanding frozen candidates before the adaptive budget check'
        return iterate(grid)

    monkeypatch.setattr(adaptive_search, 'next_search_stage', planner)
    monkeypatch.setattr(adaptive_search.ParameterGrid, '__iter__', checked_iter)
    counts = workflow.cv_count, workflow.final_count, workflow.held_out_count
    result = workflow.run()
    assert result['review']['state'] == 'needs_review'
    assert 'candidate_budget' in result['review']['stopping_reason']
    assert counts == (workflow.cv_count, workflow.final_count, workflow.held_out_count)
