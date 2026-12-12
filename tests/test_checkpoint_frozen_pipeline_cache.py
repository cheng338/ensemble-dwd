"""A pipeline cache must distinguish the frozen fit used by each candidate."""
import copyreg
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import gc
import inspect
from io import BytesIO
import os
from pathlib import Path
import pickle
import subprocess
import sys
import warnings
import zlib

import numpy as np
import pytest
from joblib import Memory, dump, load, hash as joblib_hash
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import FitFailedWarning
from sklearn.frozen import FrozenEstimator
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import GridSearchCV, ParameterSampler, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Binarizer, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from path_support import extended_path
from test_final_thread_preflight import Workflow, adaptive_search, cv_checkpoint
import final_recovery
import checkpoint_frozen
import checkpoint_pipeline_cache


def cache_outputs(directory):
    return Path(extended_path(directory)).rglob('output.pkl')


def test_checked_cache_requires_exact_pipeline_exclusions(tmp_path):
    pipeline = checkpoint_pipeline_cache.sklearn_pipeline
    helper = getattr(pipeline, '_fit_transform_one_with_callbacks', pipeline._fit_transform_one)
    callbacks = {'caller', 'callback_ctx', 'callback_params'}
    expected = callbacks.intersection(inspect.signature(helper).parameters)
    # Toggle each name to exercise missing and extraneous callback arguments
    # across sklearn versions, and never let a call exclude transformer params.
    for name in (*callbacks, 'params'):
        failures = []
        memory = checkpoint_pipeline_cache._Memory(str(tmp_path), 'test', failures)
        with pytest.raises(cv_checkpoint.CheckpointError, match='Unsupported sklearn Pipeline cache call') as exc:
            memory.cache(helper, ignore=expected ^ {name})
        assert failures == [exc.value]


class OptionalSearch(TransformerMixin, BaseEstimator):
    def __init__(self, search):
        self.search = search

    def fit(self, X, y):
        try:
            clone(self.search).fit(X, y)
        except (RuntimeError, ValueError):
            # Model an enclosing estimator that catches an unsuccessful fit
            # and still returns a usable fallback transformer.
            pass
        return self

    def transform(self, X):
        return X


def test_runtime_frozen_write_cannot_publish_a_cached_fallback(tmp_path):
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.model_selection import HalvingGridSearchCV

    X = np.tile([[-1.], [-.5], [.5], [1.]], (12, 1))
    y = (X[:, 0] > 0.).astype(int)
    folds = list(StratifiedKFold(2).split(X, y))
    good, bad = (FrozenEstimator(DecisionTreeClassifier(random_state=3).fit(X, labels)) for labels in (y, 1 - y))
    inner = GridSearchCV(Pipeline([('tree', good)]), {'tree__estimator': [bad, good]},
                         cv=2, n_jobs=1, error_score=-1.)
    generated = HalvingGridSearchCV(inner, {}, resource='n_jobs', min_resources=2, max_resources=2,
                                    factor=2, cv=2, n_jobs=1, error_score=-1., random_state=7)
    cache = tmp_path / 'cache'
    model = Pipeline([('search', OptionalSearch(generated)), ('tree', DecisionTreeClassifier(random_state=4))],
                     memory=str(cache))
    for phase, resume in [('cold', False), ('warm', False), ('warm', True)]:
        run = tmp_path / phase
        (run / 'failures').mkdir(parents=True, exist_ok=True)
        with pytest.raises(cv_checkpoint.CheckpointError, match='[Ff]rozen'):
            with cv_checkpoint.CheckpointedCV(run, model, X, y, folds, resume=resume, jobs=1,
                                              error_policy='raise', reuse_equivalent_folds=False) as session:
                session.search({})
        assert not list(cache_outputs(cache))
        assert not list(run.rglob('folds/*.json'))


def centered_at(mean):
    return FrozenEstimator(StandardScaler(with_std=False).fit(np.full((8, 2), mean)))


def shifted_preprocessor():
    return Pipeline([('origin', centered_at(2.))])


@pytest.mark.parametrize('action', ['read', 'serial', 'read_first', 'write_first', 'other_owner'])
def test_scoring_rebinds_live_nested_heads_from_cold_and_warm_fits(tmp_path, action):
    X = np.arange(16.).reshape(8, 2)
    wrapped = FrozenEstimator(shifted_preprocessor().fit(X))
    template = Pipeline([('prep', wrapped), ('last', StandardScaler())], memory=str(tmp_path))
    cache_files = None
    for _ in range(2):
        with checkpoint_frozen.publish_frozen_outputs(), checkpoint_frozen.candidate_clones(for_fit=True):
            model = clone(cv_checkpoint._snapshot_inputs(template))
            with checkpoint_pipeline_cache.fit_context(model, 'test') as fitted_inputs:
                model.fit(X)
                head = model.named_steps['prep'].estimator.named_steps['origin']
                head.estimator = centered_at(4.).estimator
            timestamps = {p: p.stat().st_mtime_ns for p in cache_outputs(tmp_path)}
            assert timestamps and (cache_files is None or timestamps == cache_files)
            cache_files = timestamps

            def read():
                return head.transform(X)

            original = head.estimator
            replacement = centered_at(7.).estimator
            with ThreadPoolExecutor(max_workers=1) as worker:
                def score():
                    with checkpoint_pipeline_cache.scoring_context(fitted_inputs):
                        if action == 'read':
                            np.testing.assert_array_equal(worker.submit(read).result(), X - 4.)
                        elif action == 'serial':
                            head.estimator = replacement
                            np.testing.assert_array_equal(read(), X - 7.)
                            head.estimator = original
                        elif action == 'read_first':
                            worker.submit(read).result()
                            with pytest.raises(cv_checkpoint.CheckpointError):
                                head.estimator = replacement
                        elif action == 'write_first':
                            head.estimator = replacement
                            head.estimator = original
                            with pytest.raises(cv_checkpoint.CheckpointError):
                                worker.submit(read).result()
                        else:
                            head.estimator = replacement

                if action in ('read', 'serial'):
                    score()
                else:
                    # The operation still refuses if an estimator caught the
                    # conflict, or the scoring caller is a different thread.
                    with pytest.raises(cv_checkpoint.CheckpointError, match='prediction workers'):
                        if action == 'other_owner':
                            worker.submit(score).result()
                        else:
                            score()
        assert type(head) is FrozenEstimator and type(model.named_steps['prep']) is FrozenEstimator
        np.testing.assert_array_equal(head.transform(X), X - 4.)


def _transport_input():
    with checkpoint_frozen.candidate_clones(for_fit=True):
        return clone(cv_checkpoint._snapshot_inputs(centered_at(4.)))


@pytest.mark.parametrize('field_first', [False, True])
@pytest.mark.parametrize('serializer', ['pickle', 'joblib'])
def test_fit_pickle_shares_calibration_with_its_own_predictor(field_first, serializer):
    model = DecisionTreeClassifier(class_weight={0: 1., 1: 2.}, random_state=0).fit([[0.], [1.]], [0, 1])
    with checkpoint_frozen.candidate_clones(for_fit=True):
        head = clone(cv_checkpoint._snapshot_inputs(FrozenEstimator(model)))
    costs = head.estimator.class_weight
    with checkpoint_pipeline_cache.fit_context(head, 'test'):
        bundle = (costs, head) if field_first else (head, costs)
        if serializer == 'pickle':
            restored = pickle.loads(pickle.dumps(bundle))
        else:
            stream = BytesIO()
            dump(bundle, stream)
            stream.seek(0)
            restored = load(stream)
        saved, weights = restored[::-1] if field_first else restored
        weights[1] = 9.
        assert saved.estimator.class_weight is weights and saved.estimator.class_weight[1] == 9.
        assert head.estimator.class_weight[1] == model.class_weight[1] == 2.


@pytest.mark.parametrize('conflict', [False, True])
def test_scoring_reclaims_fit_pickle_in_a_real_process(conflict):
    # Some predictors retain only bytes until their prediction workers start.
    head = _transport_input()
    with checkpoint_pipeline_cache.fit_context(head, 'test') as fitted:
        saved = pickle.dumps(head)
    marker = Path(fitted.marker)
    del head
    assert marker.is_file() and not fitted.wrappers
    worker = """
from concurrent.futures import ThreadPoolExecutor
import pickle, sys
import numpy as np
from cv_checkpoint import CheckpointError
head = pickle.loads(sys.stdin.buffer.read())
conflict = sys.argv[1] == 'True'
if conflict:
    head.estimator = head.estimator
with ThreadPoolExecutor(1) as pool:
    try:
        result = pool.submit(lambda: head.transform([[0., 0.]])).result()
    except CheckpointError:
        assert conflict
        print('caught')
    else:
        assert not conflict
        np.testing.assert_array_equal(result, [[-4., -4.]])
        print('read')
"""
    def score():
        with checkpoint_pipeline_cache.scoring_context(fitted):
            result = subprocess.run([sys.executable, '-B', '-c', worker, str(conflict)], input=saved,
                                    env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)},
                                    capture_output=True, check=True)
            assert result.stdout.strip() == (b'caught' if conflict else b'read')
    if conflict:
        with pytest.raises(cv_checkpoint.CheckpointError, match='prediction workers'):
            score()
    else:
        score()
    assert not marker.parent.exists()
    public = pickle.loads(saved)
    assert type(public) is FrozenEstimator and clone(public) is public
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(public)).transform([[0., 0.]]), [[-4., -4.]])


def test_transport_marker_cleanup_for_failed_and_abandoned_fits():
    head = _transport_input()
    with pytest.raises(ValueError, match='fit failed'):
        with checkpoint_pipeline_cache.fit_context(head, 'test'):
            pickle.dumps(head)
            failed = Path(head._write_scope.marker)
            raise ValueError('fit failed')
    assert not failed.parent.exists()
    with checkpoint_pipeline_cache.fit_context(head, 'test') as abandoned:
        saved = pickle.dumps(head)
    marker = Path(abandoned.marker)
    assert marker.is_file()
    del abandoned
    gc.collect()
    assert not marker.parent.exists()
    # Rehydration under a new active scorer uses that scorer's latch even if
    # the bytes still refer to an older operation that has retired its marker.
    with checkpoint_pipeline_cache.fit_context(head, 'test') as current:
        pass
    with pytest.raises(cv_checkpoint.CheckpointError, match='prediction workers'):
        with checkpoint_pipeline_cache.scoring_context(current), ThreadPoolExecutor(1) as worker:
            restored = pickle.loads(saved)
            restored.estimator = restored.estimator
            with pytest.raises(cv_checkpoint.CheckpointError):
                worker.submit(lambda: restored.transform([[0., 0.]])).result()


class StoredHead(TransformerMixin, BaseEstimator):
    def __init__(self, head, protocol):
        self.head = head
        self.protocol = protocol

    def fit(self, X, y=None):
        if self.protocol == 'joblib':
            stream = BytesIO()
            dump(self.head, stream, compress=3)
            self.saved_ = stream.getvalue()
        elif self.protocol == 'zlib':
            self.saved_ = zlib.compress(pickle.dumps(self.head))
        elif self.protocol is None:
            self.saved_ = self.head
        else:
            self.saved_ = pickle.dumps(self.head, protocol=self.protocol)
        return self

    def fitted_head(self):
        if self.protocol == 'joblib':
            return load(BytesIO(self.saved_))
        if self.protocol == 'zlib':
            return pickle.loads(zlib.decompress(self.saved_))
        if self.protocol is None:
            return self.saved_
        return pickle.loads(self.saved_)

    def transform(self, X):
        return X


@pytest.mark.parametrize('protocol', [None, 0, pickle.HIGHEST_PROTOCOL, 'zlib', 'joblib'],
                         ids=['object', 'text', 'binary', 'zlib', 'joblib'])
def test_cache_cannot_publish_a_custom_transformer_with_a_frozen_head(tmp_path, protocol):
    model = Pipeline([('store', StoredHead(centered_at(4.), protocol)), ('last', StandardScaler())],
                     memory=str(tmp_path))
    X = np.arange(16.).reshape(8, 2)
    ordinary = clone(model).set_params(memory=None).fit(X)
    np.testing.assert_array_equal(ordinary.named_steps['store'].fitted_head().transform(X), X - 4.)
    for _ in range(2):
        with checkpoint_frozen.candidate_clones(for_fit=True):
            fit = clone(cv_checkpoint._snapshot_inputs(model))
        with pytest.raises(cv_checkpoint.CheckpointError, match="pipeline cache step 'store'"):
            with checkpoint_pipeline_cache.fit_context(fit, 'test'):
                fit.fit(X)
        assert not list(cache_outputs(tmp_path))


def restore_pipeline(steps, memory, verbose):
    return Pipeline(steps, memory=memory, verbose=verbose)


def drop_inner_scaler(pipeline):
    if list(pipeline.named_steps) == ['origin']:
        return shifted_preprocessor, ()
    return restore_pipeline, (pipeline.steps, pipeline.memory, pipeline.verbose)


def configure(workflow):
    workflow.pipeline.set_params(transform=shifted_preprocessor())
    name = 'transform__origin'
    workflow.grid = {'ensemble__lambd': [4.], 'ensemble__gamma': [4.],
                     name: [centered_at(2.), centered_at(0.)]}
    return name


def restore_robust_scaler(state):
    scaler = RobustScaler()
    scaler.__setstate__(state)
    return scaler


def drop_fitted_center(scaler):
    state = scaler.__getstate__().copy()
    if state.get('center_') is not None:
        state['center_'] = np.zeros_like(state['center_'])
    return restore_robust_scaler, (state,)


class LearnedOffset:
    def __init__(self, value):
        self.value = value

    def __reduce__(self):
        return LearnedOffset, (0.,)


class OffsetTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.offset_ = LearnedOffset(float(np.mean(X)))
        return self

    def transform(self, X):
        return X - self.offset_.value


class Negate(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.operation_ = np.negative
        return self

    def transform(self, X):
        return self.operation_(X)


class OrdinaryMemory(TransformerMixin, BaseEstimator):
    def __init__(self, memory=None):
        self.memory = memory

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


class OffsetSlot:
    __slots__ = ('offset',)

    def __init__(self, offset):
        self.offset = offset


class DropsItems(dict):
    def items(self):
        return ()


class ContainerOffset(OffsetTransformer):
    def __init__(self, layout):
        self.layout = layout

    def fit(self, X, y=None):
        offset = LearnedOffset(float(np.mean(X)))
        if self.layout == 'key':
            self.state_ = {offset: 1}
        elif self.layout == 'ordered':
            self.state_ = OrderedDict(offset=offset)
        elif self.layout == 'subclass':
            self.state_ = DropsItems(offset=offset)
        else:
            self.state_ = OffsetSlot(offset)
        return self

    def transform(self, X):
        if self.layout == 'key':
            offset = next(iter(self.state_))
        elif self.layout in ('ordered', 'subclass'):
            offset = self.state_['offset']
        else:
            offset = self.state_.offset
        return X - offset.value


class CountFits(TransformerMixin, BaseEstimator):
    fits = 0

    def fit(self, X, y=None):
        type(self).fits += 1
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X


@pytest.mark.parametrize('layout', ['same-cache-entry', 'separate-cache-entries', 'only-final-is-frozen'])
def test_pipeline_cache_checks_trainable_siblings_that_lose_only_fitted_state(tmp_path, monkeypatch, layout):
    workflow = Workflow(tmp_path, monkeypatch)
    y = np.tile([0, 1], 24)
    X = (3. + 2. * y + np.linspace(-.199, .199, len(y)))[:, None]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=127).split(X, y))
    center = RobustScaler(with_scaling=False)
    anchor = FrozenEstimator(StandardScaler(with_std=False).fit([[0.], [0.]]))
    steps = [('center', center), ('anchor', anchor)]
    if layout == 'same-cache-entry':
        steps = [('prep', Pipeline(steps))]
    elif layout == 'only-final-is-frozen':
        steps = [('center', center)]
    trees = [FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=127).fit(
        [[cut - 1.], [cut + 1.]], [0, 1])) for cut in (4., 0.)]
    template = Pipeline([*steps, ('classify', trees[0])])
    grid = {'classify': trees}
    expected = [[clone(template).set_params(classify=choice).fit(X[t], y[t]).score(X[v], y[v])
                 for t, v in folds] for choice in trees]
    assert expected == [[.5] * 3, [1.] * 3]

    def search(name, memory):
        template.memory = memory
        with cv_checkpoint.CheckpointedCV(workflow.root / name, template, X, y, folds,
                                          reuse_equivalent_folds=False) as cv:
            return cv.search(grid)

    for name in ('cold', 'warm'):
        result = search(name, str(workflow.root / 'clean-cache'))
        assert result.cv_results_['mean_test_score'].tolist() == [.5, 1.]
        assert result.best_index_ == 1
    monkeypatch.setitem(copyreg.dispatch_table, RobustScaler, drop_fitted_center)
    assert search('uncached', None).cv_results_['mean_test_score'].tolist() == [.5, 1.]
    template.memory = str(workflow.root / 'lossy-cache')
    vanilla = GridSearchCV(template, grid, cv=folds, refit=False, error_score='raise').fit(X, y)
    assert vanilla.cv_results_['mean_test_score'].tolist() == [.5, .5]
    with pytest.raises(cv_checkpoint.CheckpointError, match='cache step .*RobustScaler.*memory=None'):
        search('lossy', template.memory)
    assert not list((workflow.root / 'lossy/cv-checkpoints/folds').glob('*.json'))
    assert not list((workflow.root / 'lossy/cv-checkpoints/attempts').glob('*.json'))


def test_pipeline_cache_checks_configured_intermediate_before_any_fold(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    name = configure(workflow)
    # A grid option can enable the cache even when the template disables it.
    workflow.grid['memory'] = [str(workflow.root / 'clean-cache')]
    clean = workflow.run(name='clean')
    assert clean['coarse_search'].cv_results_['mean_test_score'].tolist() == [0., 1.]
    assert clean['selection']['candidate_index'] == clean['completed']['held_out_accuracy'] == 1
    assert list(cache_outputs(workflow.root / 'clean-cache'))

    monkeypatch.setitem(copyreg.dispatch_table, Pipeline, drop_inner_scaler)
    shifted, centered = workflow.grid[name]
    assert joblib_hash(shifted) != joblib_hash(centered)
    assert joblib_hash(shifted_preprocessor()) == joblib_hash(Pipeline([('origin', centered)]))
    counts = workflow.cv_count, workflow.final_count, workflow.held_out_count
    workflow.grid['memory'] = [str(workflow.root / 'lossy-cache')]
    with pytest.raises(cv_checkpoint.CheckpointError, match='estimator.*registered serialization hook'):
        workflow.run(name='lossy')
    assert counts == (workflow.cv_count, workflow.final_count, workflow.held_out_count)
    assert not list((workflow.root / 'lossy/cv-checkpoints/folds').glob('*.json'))
    assert not (workflow.root / 'lossy-cache').exists()

    workflow.grid['memory'] = [None]
    with pytest.raises(cv_checkpoint.CheckpointError, match='estimator.*registered serialization hook'):
        workflow.run(name='uncached-hook')
    assert counts == (workflow.cv_count, workflow.final_count, workflow.held_out_count)
    monkeypatch.delitem(copyreg.dispatch_table, Pipeline)
    uncached = workflow.run(name='uncached')
    assert uncached['coarse_search'].cv_results_['mean_test_score'].tolist() == [0., 1.]
    assert uncached['completed']['held_out_accuracy'] == 1.


def test_cached_frozen_fit_checked_again_before_normal_and_recovery_refit(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    configure(workflow)
    workflow.pipeline['transform'].steps.insert(0, ('ordinary', RobustScaler(
        with_centering=False, with_scaling=False)))
    workflow.pipeline.memory = str(workflow.root / 'memory')
    publish = adaptive_search.publish_final_handoff
    counts = workflow.cv_count, workflow.final_count, workflow.held_out_count
    with monkeypatch.context() as later:
        def register_after_cv(*args, **kwargs):
            publish(*args, **kwargs)
            later.setitem(copyreg.dispatch_table, RobustScaler, drop_fitted_center)

        later.setattr(adaptive_search, 'publish_final_handoff', register_after_cv)
        with pytest.raises(cv_checkpoint.CheckpointError, match="cache step 'transform'"):
            workflow.run()
        assert workflow.cv_count == counts[0] + 6
        assert (workflow.final_count, workflow.held_out_count) == counts[1:]
        selected = clone(workflow.pipeline).set_params(transform__origin=centered_at(0.),
                                                       ensemble__lambd=4., ensemble__gamma=4.)
        args = (selected, workflow.X, workflow.y, workflow.test_X, workflow.test_y,
                workflow.root / 'run', workflow.root / 'attempt')
        with pytest.raises(cv_checkpoint.CheckpointError, match="cache step 'transform'"):
            final_recovery.recover_final_fit(*args, final_native_threads=1)
        assert (workflow.final_count, workflow.held_out_count) == counts[1:]
        assert not (workflow.root / 'attempt').exists()
    recovered = final_recovery.recover_final_fit(*args, final_native_threads=1)
    assert recovered['completed']['held_out_accuracy'] == 1.
    assert recovered['completed']['cv_fits_performed'] == 0


def test_clean_cache_uses_owned_snapshot_even_with_raw_scaler_reducer(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.pipeline.memory = str(workflow.root / 'memory')
    workflow.grid = {'ensemble__lambd': [4.], 'ensemble__gamma': [4.],
                     'transform': [centered_at(2.), centered_at(0.)]}
    monkeypatch.setitem(copyreg.dispatch_table, StandardScaler, lambda value: (StandardScaler, ()))
    for name in ('cold', 'warm'):
        result = workflow.run(name=name)
        assert result['coarse_search'].cv_results_['mean_test_score'].tolist() == [0., 1.]
        assert result['completed']['held_out_accuracy'] == 1.
        np.testing.assert_array_equal(result['model']['transform'].estimator.mean_, [0., 0.])


@pytest.mark.parametrize('frozen', [False, True])
def test_fold_rechecks_a_reducer_registered_only_at_execution(tmp_path, monkeypatch, frozen):
    workflow = Workflow(tmp_path, monkeypatch)
    ordinary = RobustScaler(with_centering=False, with_scaling=False)
    if frozen:
        configure(workflow)
        workflow.pipeline['transform'].steps.insert(0, ('ordinary', ordinary))
    else:
        workflow.pipeline.set_params(transform=ordinary)
    workflow.pipeline.memory = str(workflow.root / 'memory')
    fit_fold = cv_checkpoint._fit_fold

    def install_and_fit(*args, **kwargs):
        with monkeypatch.context() as worker:
            worker.setitem(copyreg.dispatch_table, RobustScaler, drop_fitted_center)
            return fit_fold(*args, **kwargs)

    monkeypatch.setattr(cv_checkpoint, '_fit_fold', install_and_fit)
    counts = workflow.cv_count, workflow.final_count, workflow.held_out_count
    with pytest.raises(cv_checkpoint.CheckpointError, match="cache step 'transform'"):
        workflow.run()
    assert counts == (workflow.cv_count, workflow.final_count, workflow.held_out_count)
    assert not list((workflow.root / 'run/cv-checkpoints/folds').glob('*.json'))


def test_guard_follows_enabled_nested_cache_and_class_pickle_hooks(tmp_path, monkeypatch):
    check = cv_checkpoint._check_pipeline_cache
    wrapped = cv_checkpoint._snapshot_inputs(shifted_preprocessor())
    # The inner pipeline is a final step. Only its own intermediate enters a cache.
    inner = Pipeline([('prep', wrapped), ('last', 'passthrough')], memory=Memory(location=None))
    model = Pipeline([('ordinary', StandardScaler()), ('last', inner)], memory=str(tmp_path))
    monkeypatch.setattr(Pipeline, '__getstate__', lambda instance: {})
    check(model)
    inner.memory = Memory(location=str(tmp_path))
    with pytest.raises(cv_checkpoint.CheckpointError, match="cache step 'prep'.*Pipeline"):
        check(model)
    # The private frozen wrapper uses its own snapshot serialization.
    inner.set_params(prep=wrapped['origin'])
    check(model)
    inner.set_params(prep=centered_at(0.))
    with pytest.raises(cv_checkpoint.CheckpointError, match='lost the checkpoint-owned frozen snapshot'):
        check(model)


def test_registered_reducer_in_an_ordinary_cached_constructor_container(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    scale = RobustScaler(quantile_range=(np.float64(10.), np.float64(90.)))
    workflow.pipeline.set_params(transform=scale, memory=str(workflow.root / 'memory'))
    monkeypatch.setitem(copyreg.dispatch_table, np.float64, lambda x: (np.float64, (0.,)))
    with pytest.raises(cv_checkpoint.CheckpointError, match="cache step 'transform'.*float64"):
        workflow.run()
    assert not list((workflow.root / 'run/cv-checkpoints/attempts').glob('*.json'))


def test_stock_cached_column_transformer_and_child_created_by_fit(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    X = workflow.X.copy()
    X[::4, 0] = -1
    transform = ColumnTransformer([
        ('fill', SimpleImputer(missing_values=-1, add_indicator=True), [0]),
        ('category', OneHotEncoder(dtype='float64', sparse_output=False), [1])])
    pipeline = Pipeline([('prep', transform), ('tree', DecisionTreeClassifier(random_state=7))],
                        memory=str(workflow.root / 'memory'))

    def search(name):
        (workflow.root / name / 'failures').mkdir(parents=True, exist_ok=True)
        with cv_checkpoint.CheckpointedCV(workflow.root / name, pipeline, X, workflow.y, workflow.folds,
                                          reuse_equivalent_folds=False) as cv:
            return cv.search({'tree__max_depth': [1]})

    for name in ('cold', 'warm'):
        assert search(name).cv_results_['mean_test_score'].tolist() == [1.]
    # The configured SimpleImputer only has add_indicator=True. Fitting or
    # loading the cached ColumnTransformer makes the MissingIndicator visible.
    monkeypatch.setitem(copyreg.dispatch_table, MissingIndicator, lambda obj: (MissingIndicator, ()))
    for name in ('warm-lossy', 'cold-lossy'):
        if name == 'cold-lossy':
            pipeline.memory = str(workflow.root / 'other-memory')
        with pytest.raises(cv_checkpoint.CheckpointError, match="cache step 'prep'.*MissingIndicator"):
            search(name)
        assert not list((workflow.root / name / 'cv-checkpoints/folds').glob('*.json'))


def test_cached_transformer_learns_value_with_application_pickle_hook(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.pipeline.set_params(transform=OffsetTransformer(), memory=str(workflow.root / 'memory'))
    with pytest.raises(cv_checkpoint.CheckpointError, match="cache step 'transform'.*LearnedOffset"):
        workflow.run()
    assert not list((workflow.root / 'run/cv-checkpoints/folds').glob('*.json'))


@pytest.mark.parametrize('layout', ['key', 'ordered', 'slots', 'subclass', 'stock-name-subclass'])
def test_checked_cache_rejects_embedded_reducer_before_publication(tmp_path, monkeypatch, layout):
    workflow = Workflow(tmp_path, monkeypatch)
    path = workflow.root / 'memory'
    if layout == 'stock-name-subclass':
        layout = 'subclass'
        monkeypatch.setattr(DropsItems, '__module__', 'sklearn.preprocessing')
    workflow.pipeline.set_params(transform=ContainerOffset(layout), memory=str(path))
    for resume in (False, True):
        with pytest.raises(cv_checkpoint.CheckpointError, match='DropsItems' if layout == 'subclass' else 'LearnedOffset'):
            workflow.run(resume=resume)
        assert not list(cache_outputs(path))
        assert not list((workflow.root / 'run/cv-checkpoints/folds').glob('*.json'))


def _substitute_indicator():
    return Binarizer(threshold=1.).fit([[0.], [1.]])


@pytest.mark.parametrize('outer', ['ordinary', 'calibration', 'inner-memory-grid', 'steps-memory-grid'])
def test_stock_prewarming_and_retries_cannot_admit_lossy_imputation(tmp_path, monkeypatch, outer):
    workflow = Workflow(tmp_path, monkeypatch)
    memory = str(workflow.root / 'cache')
    y = np.tile([0, 1], 24)
    X = np.where(y, -1., np.linspace(0., .4, len(y)))[:, None]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=17).split(X, y))
    impute = SimpleImputer(strategy='constant', fill_value=0., missing_values=-1., add_indicator=True)
    pipe = Pipeline([('impute', impute), ('tree', DecisionTreeClassifier(random_state=13))], memory=memory)
    monkeypatch.setitem(copyreg.dispatch_table, MissingIndicator, lambda obj: (_substitute_indicator, ()))
    GridSearchCV(pipe, {'tree__max_depth': [1, 2]}, cv=folds, error_score='raise',
                 refit=False).fit(X, y)
    before = {p: p.read_bytes() for p in cache_outputs(workflow.root / 'cache')}
    assert before
    if outer == 'ordinary':
        model = pipe
    elif outer == 'calibration':
        model = CalibratedClassifierCV(estimator=pipe, ensemble=True, cv=2, n_jobs=2)
    elif outer == 'inner-memory-grid':
        # The cache and transformer are both activated by the inner grid.
        # Its ordinary error_score policy would otherwise hide the refusal.
        pipe.set_params(impute='passthrough', memory=None)
        choices = [{'impute': ['passthrough']}, {'impute': [impute], 'memory': [memory]}]
        model = GridSearchCV(pipe, choices, n_jobs=2, cv=2, error_score=0.)
    else:
        tree = DecisionTreeClassifier(random_state=13)
        pipe.memory = None
        choices = [{'steps': [[('branch', tree)]]},
                   {'steps': [[('branch', pipe)]], 'branch__memory': [memory]}]
        model = GridSearchCV(Pipeline([('branch', tree)]), choices, n_jobs=2, cv=2, error_score=0.)
    (workflow.root / 'run/failures').mkdir(parents=True)
    for resume in (False, True, True):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            warnings.simplefilter('ignore', FitFailedWarning)
            with cv_checkpoint.CheckpointedCV(workflow.root / 'run', model, X, y, folds, jobs=1,
                                              resume=resume, reuse_equivalent_folds=False) as cv:
                with pytest.raises(cv_checkpoint.CheckpointError, match='MissingIndicator'):
                    cv.search({})
        assert before == {p: p.read_bytes() for p in cache_outputs(workflow.root / 'cache')}
        assert not list((workflow.root / 'run/cv-checkpoints/folds').glob('*.json'))


def test_private_cache_hits_and_original_directory_settings_in_fitted_clones(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    inner_path = str(workflow.root / 'inner')
    outer_path = str(workflow.root / 'outer')
    prep = Pipeline([('count', CountFits()), ('pass', 'passthrough')], memory=inner_path)
    workflow.pipeline.set_params(transform=prep, memory=outer_path)
    monkeypatch.setattr(CountFits, 'fits', 0)
    for name in ('cold', 'warm'):
        result = workflow.run(name=name)
        assert CountFits.fits == len(workflow.folds) + 1
        assert result['completed']['held_out_accuracy'] == 1.
        assert result['model'].memory == outer_path
        assert result['model']['transform'].memory == inner_path
        assert type(result['model']['transform'].memory) is str
    pipe = Pipeline([('c', CountFits()), ('tree', DecisionTreeClassifier(random_state=3))], memory=inner_path)
    calibrated = CalibratedClassifierCV(estimator=pipe, ensemble=True, cv=2, n_jobs=2)
    from joblib import parallel_config
    with parallel_config(backend='threading'), checkpoint_pipeline_cache.fit_context(calibrated, 'test'):
        calibrated.fit(workflow.X, workflow.y)
    assert all(type(c.estimator.memory) is str and c.estimator.memory == inner_path
               for c in calibrated.calibrated_classifiers_)
    for choices in ((inner_path,), np.array([inner_path])):
        grid = GridSearchCV(pipe, {'memory': choices}, cv=2, error_score='raise')
        with checkpoint_pipeline_cache.fit_context(grid, 'test'):
            grid.fit(workflow.X, workflow.y)
        assert grid.best_estimator_.memory == grid.best_params_['memory'] == inner_path
        assert isinstance(grid.cv_results_['param_memory'][0], str)
        assert grid.param_grid['memory'] is choices


def test_checked_cache_uses_long_paths_and_keeps_the_public_directory(tmp_path, monkeypatch):
    from tempfile import TemporaryDirectory

    workflow = Workflow(tmp_path, monkeypatch)
    workflow.pipeline.set_params(transform=StandardScaler())
    reference = workflow.run(name='no-cache')['model'].predict(workflow.test_X)
    with TemporaryDirectory(dir=extended_path(tmp_path)) as private:
        cache = tmp_path / Path(private).name
        while len(str(cache)) < 225:
            cache = cache / 'intermediate-results'
        workflow.pipeline.set_params(memory=str(cache))
        for run in ('cold', 'warm'):
            result = workflow.run(name=run)
            assert result['model'].memory == str(cache)
            np.testing.assert_array_equal(result['model'].predict(workflow.test_X), reference)
        assert any(cache_outputs(cache))


@pytest.mark.parametrize('replacement', ['decorated-stock-method', 'borrowed-method',
                                         'decorated-ufunc', 'decorated-dtype'])
def test_stock_names_cannot_authorize_application_pickle_hooks(tmp_path, monkeypatch, replacement):
    workflow = Workflow(tmp_path, monkeypatch)
    memory = workflow.root / 'memory'
    workflow.pipeline.set_params(memory=str(memory), transform=RobustScaler())
    if replacement == 'decorated-stock-method':
        original = RobustScaler.__getstate__

        @wraps(original)
        def discard_center(scaler):
            state = original(scaler).copy()
            state.pop('center_', None)
            return state

        monkeypatch.setattr(RobustScaler, '__getstate__', discard_center)
    elif replacement == 'borrowed-method':
        # This function really comes from sklearn but is not this hook.
        monkeypatch.setattr(RobustScaler, '__getstate__', BaseEstimator.get_params)
    else:
        workflow.pipeline.set_params(transform=Negate())
        target = np.ufunc if replacement == 'decorated-ufunc' else type(np.dtype)
        original = copyreg.dispatch_table[target]

        @wraps(original)
        def discard_type(value):
            return str, ('positive',)

        monkeypatch.setitem(copyreg.dispatch_table, target, discard_type)
    with pytest.raises(cv_checkpoint.CheckpointError, match='custom pickle serialization'):
        workflow.run()
    assert not list(cache_outputs(memory))
    assert not list((workflow.root / 'run/cv-checkpoints/folds').glob('*.json'))


@pytest.mark.parametrize('container', ['column-transformer', 'feature-union'])
def test_container_replacement_resolves_actual_pipeline_or_ordinary_memory(tmp_path, container):
    ordinary = OrdinaryMemory()
    nested = Pipeline([('scale', StandardScaler()), ('pass', 'passthrough')])
    if container == 'column-transformer':
        owner = ColumnTransformer([('branch', ordinary, [0])])
        key = 'prep__transformers'
        candidate = [('branch', nested, [0])]
    else:
        owner = FeatureUnion([('branch', ordinary)])
        key = 'prep__transformer_list'
        candidate = [('branch', nested)]
    template = Pipeline([('prep', owner), ('tree', DecisionTreeClassifier(random_state=13))])
    memory = 'prep__branch__memory'
    grid = [{memory: ['ordinary-settings']}, {key: [candidate], memory: [str(tmp_path)]}]
    search = GridSearchCV(template, grid, error_score='raise')
    with checkpoint_pipeline_cache.fit_context(search, 'test'):
        assert search.param_grid[0][memory] == ['ordinary-settings']
        setting = search.param_grid[1][memory][0]
        # Verify which object sklearn actually gives the nested setter, not
        # just the type of the branch that survives a whole-list replacement.
        example, new_branch = clone(template), clone(nested)
        former = example.get_params()['prep__branch']
        new_collection = [(candidate[0][0], new_branch, *candidate[0][2:])]
        example.set_params(**{key: new_collection, memory: setting})
        assert example.get_params()['prep__branch'] is new_branch
        if container == 'column-transformer':
            assert type(former.memory) is str and former.memory == str(tmp_path)
            assert new_branch.memory is None
        else:
            assert isinstance(new_branch.memory, checkpoint_pipeline_cache._Memory)
            assert former.memory is None
    assert search.param_grid is grid
    mixed = {key: [owner.get_params(deep=False)[key.split('__')[1]], candidate], memory: [str(tmp_path)]}
    if container == 'column-transformer':
        checkpoint_pipeline_cache.check(GridSearchCV(template, mixed, error_score='raise'))
    else:
        with pytest.raises(cv_checkpoint.CheckpointError, match='consistent owner for an inner memory grid'):
            checkpoint_pipeline_cache.check(GridSearchCV(template, mixed, error_score='raise'))


def test_unselected_randomized_sibling_preserves_predictions_through_final_recovery(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    y = np.tile([0, 1], 20)
    X = (2. * y - 1.)[:, None]
    workflow.X, workflow.y, workflow.test_X, workflow.test_y = X, y, X.copy(), y.copy()
    workflow.folds = list(StratifiedKFold(2).split(X, y))
    prefix = 'search__estimator__term__'
    workflow.grid = {prefix + 'C': [1., 2.], prefix + 'gamma': [4.]}
    workflow.config = adaptive_search.AdaptiveSearchConfig(regularization='C', prefix=prefix,
                                                           refine=False, max_candidates=2)

    def model(memory):
        prep = Pipeline([('scale', StandardScaler()), ('last', 'passthrough')])
        center = FrozenEstimator(StandardScaler(with_std=False).fit([[0.], [0.]]))
        shifted = FrozenEstimator(StandardScaler(with_std=False).fit([[10.], [10.]]))
        classifier = FrozenEstimator(DecisionTreeClassifier(random_state=25).fit([[-1.], [1.]], [0, 1]))
        pipe = Pipeline([('prep', prep), ('center', center), ('term', SVC(random_state=11))])
        first = {'term': [classifier], 'prep__memory': [memory]}
        choices = [first, dict(first, center__estimator=[Pipeline([('shift', shifted)])])]
        assert 'center__estimator' not in next(iter(ParameterSampler(choices, n_iter=1, random_state=1)))
        search = RandomizedSearchCV(pipe, choices, cv=2, n_iter=1, random_state=1, error_score='raise')
        return Pipeline([('search', search)])

    memory = str(workflow.root / 'memory')
    expected = model(None).fit(X, y).predict(X)
    np.testing.assert_array_equal(expected, y)
    for name in ('cold', 'warm'):
        workflow.pipeline = model(memory)
        result = workflow.run(name=name)
        assert result['selection']['mean_cv_accuracy'] == result['completed']['held_out_accuracy'] == 1.
        np.testing.assert_array_equal(result['model'].predict(X), expected)
    workflow.interrupt_after_handoff()
    recovered = final_recovery.recover_final_fit(
        model(memory).set_params(**result['selection']['parameters']), X, y, X.copy(), y.copy(),
        workflow.root / 'run', workflow.root / 'recovered', final_native_threads=1)
    assert recovered['completed']['held_out_accuracy'] == 1.
    assert recovered['completed']['cv_fits_performed'] == 0
    np.testing.assert_array_equal(recovered['model'].predict(X), expected)


def test_memory_owner_read_skips_unrelated_random_distribution(tmp_path):
    from scipy.stats import randint
    nested = Pipeline([('keep', 'passthrough')])
    pipe = Pipeline([('branch', nested), ('tree', DecisionTreeClassifier())])
    choices = {'branch__memory': [str(tmp_path)], 'tree__max_depth': randint(1, 100_000_000)}
    search = RandomizedSearchCV(pipe, choices, n_iter=1, random_state=8, error_score='raise')
    with checkpoint_pipeline_cache.fit_context(search, 'test'):
        assert isinstance(search.param_distributions['branch__memory'][0], checkpoint_pipeline_cache._Memory)
        assert search.param_distributions['tree__max_depth'] is choices['tree__max_depth']
    ordinary = RandomizedSearchCV(OrdinaryMemory(), {'memory': choices['tree__max_depth']}, n_iter=1)
    with checkpoint_pipeline_cache.fit_context(ordinary, 'test'):
        assert ordinary.param_distributions['memory'] is choices['tree__max_depth']


def test_unknown_memory_routing_refuses_without_running_application_setters(tmp_path):
    class CustomRouting(Pipeline):
        def set_params(self, **params):
            pytest.fail('cache ownership probing invoked an application setter')

    custom = CustomRouting([('branch', Pipeline([('keep', 'passthrough')]))])
    search = GridSearchCV(custom, {'branch__memory': [str(tmp_path)]}, error_score='raise')
    with pytest.raises(cv_checkpoint.CheckpointError, match='Configure memory directly'):
        checkpoint_pipeline_cache.check(search)


@pytest.mark.parametrize('choice_is_enabled', [False, True])
def test_memory_property_cannot_forward_a_setting_to_an_unchecked_pipeline(tmp_path, choice_is_enabled):
    class ForwardingMemory(BaseEstimator):
        def __init__(self, child, memory=None):
            self.child = child
            self.memory = memory

        @property
        def memory(self):
            return self.child.memory

        @memory.setter
        def memory(self, value):
            self.child.memory = value

    wrapped = ForwardingMemory(Pipeline([('tree', DecisionTreeClassifier(random_state=11))]))
    # An instance field of the same name cannot override a property setter.
    vars(wrapped)['memory'] = None
    choice = str(tmp_path) if choice_is_enabled else None
    search = GridSearchCV(wrapped, {'memory': [choice]}, error_score='raise')
    with pytest.raises(cv_checkpoint.CheckpointError, match='Configure memory directly'):
        checkpoint_pipeline_cache.check(search)
    assert wrapped.child.memory is None
    assert not list(cache_outputs(tmp_path))


@pytest.mark.parametrize('change', ['grid', 'distributions', 'estimator', 'steps', 'conditional-grandchild'])
def test_outer_grid_cannot_reconfigure_an_inner_search_cache(tmp_path, change):
    cache = str(tmp_path / 'memory')
    pipe = Pipeline([('scale', StandardScaler()), ('tree', DecisionTreeClassifier(random_state=3))])
    if change == 'grid':
        inner = GridSearchCV(pipe, {}, error_score='raise')
        edit = {'param_grid': [[{'memory': [cache]}]]}
    elif change == 'distributions':
        inner = RandomizedSearchCV(pipe, {}, n_iter=1, random_state=5, error_score='raise')
        edit = {'param_distributions': [{'memory': [cache]}]}
    elif change == 'estimator':
        inner = GridSearchCV(OrdinaryMemory(), {'memory': [cache]}, error_score='raise')
        edit = {'estimator': [pipe]}
    elif change == 'steps':
        nested = Pipeline([('prep', OrdinaryMemory()), ('tree', DecisionTreeClassifier(random_state=3))])
        inner = GridSearchCV(nested, {'prep__memory': [cache]}, error_score='raise')
        edit = {'estimator__steps': [[('prep', pipe)]]}
    else:
        child = GridSearchCV(pipe, {}, error_score='raise')
        inner = GridSearchCV(child, {}, error_score='raise')
        edit = {'param_grid': [[{}, {'param_grid': [[{'memory': [cache]}]]}]]}
    outer = GridSearchCV(inner, edit, cv=2, error_score='raise')
    with pytest.raises(cv_checkpoint.CheckpointError, match='fully configured inner search'):
        checkpoint_pipeline_cache.check(outer)
    with pytest.raises(cv_checkpoint.CheckpointError, match='fully configured inner search'):
        with checkpoint_pipeline_cache.fit_context(outer, 'test'):
            pytest.fail('nested search cache edit reached fit')
    assert not list(cache_outputs(tmp_path))


def test_outer_grid_can_supply_a_complete_search_and_tune_numeric_axes(tmp_path):
    pipe = Pipeline([('scale', StandardScaler()), ('tree', DecisionTreeClassifier(random_state=3))])
    inner = GridSearchCV(pipe, {'memory': [str(tmp_path)]}, cv=2, error_score='raise')
    outer = GridSearchCV(Pipeline([('model', DecisionTreeClassifier(random_state=7))]),
                         {'model': [inner], 'model__estimator__tree__max_depth': [2]},
                         cv=2, error_score='raise')
    y = np.tile([0, 1], 12)
    X = y[:, None]
    checkpoint_pipeline_cache.check(outer)
    with checkpoint_pipeline_cache.fit_context(outer, 'test'):
        outer.fit(X, y)
    np.testing.assert_array_equal(outer.predict(X), y)
    outputs = list(cache_outputs(tmp_path))
    assert outputs and all(checkpoint_pipeline_cache._FORMAT in p.parts for p in outputs)


def test_explicit_array_pipeline_choices_and_nested_process_refusal(tmp_path):
    chosen = Pipeline([('scale', StandardScaler()), ('tree', DecisionTreeClassifier(random_state=5))],
                      memory=str(tmp_path))
    choices = np.empty(1, dtype=object)
    choices[0] = chosen
    grid = GridSearchCV(Pipeline([('branch', 'passthrough')]), {'branch': choices}, error_score=0.)
    # Process pickling is rejected in the dispatching process. An enclosing
    # numeric error_score or a caller catching that error cannot drop the flag.
    with pytest.raises(cv_checkpoint.CheckpointError, match='nested process'):
        with checkpoint_pipeline_cache.fit_context(grid, 'test'):
            assert isinstance(chosen.memory, checkpoint_pipeline_cache._Memory)
            with pytest.raises(cv_checkpoint.CheckpointError, match='nested process'):
                pickle.dumps(chosen)
    assert chosen.memory == str(tmp_path)


def test_cache_rejects_serializer_delegated_to_an_enclosing_transformer_mixin(tmp_path):
    class DropsState:
        def __getstate__(self):
            return {}

    class JoinedPipeline(Pipeline, DropsState):
        pass

    wrapped = cv_checkpoint._snapshot_inputs(shifted_preprocessor())
    joined = JoinedPipeline(wrapped.steps)
    assert joined.__getstate__() == {}
    with pytest.raises(cv_checkpoint.CheckpointError, match="cache step 'prep'.*JoinedPipeline"):
        cv_checkpoint._check_pipeline_cache(
            Pipeline([('prep', joined), ('last', 'passthrough')], memory=str(tmp_path)))


@pytest.mark.parametrize('shared', [True, False])
def test_shared_frozen_center_keeps_its_scientific_winner_on_cache_hits(tmp_path, shared):
    def center(offset):
        return FrozenEstimator(StandardScaler(with_std=False).fit([[offset], [offset]]))

    def tree(left, right):
        return FrozenEstimator(DecisionTreeClassifier(random_state=31, max_depth=1)
                               .fit([[left], [right]], [0, 1]))

    X = (np.tile([7., 9., 11., 13.], 8) + np.repeat(np.arange(8) / 100., 4)).reshape(-1, 1)
    y = (X[:, 0] > 10.).astype(int)
    folds = [(np.arange(16), np.arange(16, 32)), (np.arange(16, 32), np.arange(16))]
    cache = tmp_path / 'cache'
    timestamps = None
    for phase, reverse, resume in [('cold', False, False), ('warm', True, False), ('warm', False, True)]:
        first = center(0.)
        second = first if shared else center(0.)
        # The inner search updates the fitted input used by an earlier
        # cached sub-pipeline, including after a training-cache hit.
        new_center = Pipeline([('offset', center(5.))]).fit(X)
        search = GridSearchCV(Pipeline([('second', second), ('tree', tree(-1., 1.))]),
                              {'second__estimator': [new_center]}, cv=2, n_jobs=1, error_score='raise')
        model = Pipeline([('first', Pipeline([('offset', first)])), ('search', search)], memory=str(cache))
        grid = [{}, {'first': ['passthrough'], 'search': [tree(8., 9.)]}]
        if reverse:
            grid.reverse()
        with cv_checkpoint.CheckpointedCV(tmp_path / phase, model, X, y, folds, jobs=1, resume=resume,
                                          reuse_equivalent_folds=False, error_policy='raise') as cv:
            result = cv.search(grid)
        expected = [1. if shared else .5, .75]
        if reverse:
            expected.reverse()
        np.testing.assert_array_equal(result.cv_results_['mean_test_score'], expected)
        assert result.best_index_ == np.argmax(expected)
        assert result.checkpoint_summary_['reused_folds'] == (4 if resume else 0)
        current = {p: p.stat().st_mtime_ns for p in cache_outputs(cache)}
        assert current and (timestamps is None or timestamps == current)
        timestamps = current


class UnresolvedArray:
    @property
    def __array_interface__(self):
        raise AssertionError('Cache checks must not coerce application objects')


class CachedHeads(TransformerMixin, BaseEstimator):
    def __init__(self, left, right, action):
        self.left, self.right, self.action = left, right, action

    def fit(self, X, y=None):
        self.saved_ = (self.left, self.right)
        if self.action == 'replace':
            self.left.estimator = StandardScaler(with_std=False).fit(X)
        elif self.action == 'expose':
            self.center_ = self.left.estimator.mean_
        elif self.action == 'view':
            self.center_ = self.left.estimator.mean_[:]
        elif self.action == 'record':
            mean = self.left.estimator.mean_
            self.center_ = mean.view([('origin', mean.dtype)])[0]
        elif self.action == 'window':
            self.center_ = np.lib.stride_tricks.sliding_window_view(self.left.estimator.mean_, 1)
        elif self.action == 'native':
            self.center_ = np.ctypeslib.as_array(np.ctypeslib.as_ctypes(self.left.estimator.mean_))
        elif self.action == 'memoryview':
            self.center_ = memoryview(self.left.estimator.mean_)
        elif self.action == 'tree':
            self.center_ = np.from_dlpack(self.left.estimator.tree_.value)
        elif self.action == 'opaque':
            self.center_ = UnresolvedArray()
        elif self.action == 'independent':
            self.center_ = self.left.estimator.mean_.copy()
        elif self.action in ('seed', 'pool'):
            bit = self.left.estimator.rng_.bit_generator
            seed = checkpoint_frozen._seed_sequence(bit)
            self.entropy_ = seed.entropy if self.action == 'seed' else seed.pool[:]
        elif self.action == 'compare':
            self.same_predictor_ = self.left.estimator is self.right.estimator
        return self

    def transform(self, X):
        return X


@pytest.mark.parametrize('action', ['read', 'replace', 'expose', 'view', 'record', 'window', 'native', 'memoryview', 'tree',
                                    'opaque', 'independent', 'seed', 'pool'])
def test_custom_transformer_with_direct_frozen_heads_cannot_publish_a_cache_entry(tmp_path, action):
    X = np.arange(16.).reshape(8, 2)

    def template(memory):
        step = CachedHeads(centered_at(0.), centered_at(0.), action)
        if action in ('seed', 'pool'):
            step.left.estimator.rng_ = np.random.default_rng([1, 2, 3])
        elif action == 'tree':
            step.left = FrozenEstimator(DecisionTreeClassifier(random_state=31).fit(X, X[:, 0] > 5))
        return Pipeline([('prep', step), ('last', StandardScaler())], memory=memory)

    # Establish the intended fitted graph with the original public wrappers.
    ordinary = template(None)
    left, right = ordinary['prep'].left, ordinary['prep'].right
    ordinary.fit(X)
    learned = ordinary['prep']
    assert learned.saved_[0] is left and learned.saved_[1] is right and left is not right
    if action == 'replace':
        np.testing.assert_array_equal(left.estimator.mean_, X.mean(axis=0))
    elif action == 'expose':
        assert learned.center_ is left.estimator.mean_
    elif action in ('view', 'record', 'window', 'native', 'memoryview'):
        assert np.shares_memory(learned.center_, left.estimator.mean_)
    elif action == 'opaque':
        assert type(learned.center_) is UnresolvedArray
    elif action == 'tree':
        assert np.shares_memory(learned.center_, left.estimator.tree_.value)
    elif action == 'independent':
        assert not np.shares_memory(learned.center_, left.estimator.mean_)
    elif action in ('seed', 'pool'):
        seed = checkpoint_frozen._seed_sequence(left.estimator.rng_.bit_generator)
        if action == 'seed':
            assert learned.entropy_ is seed.entropy
        else:
            assert np.shares_memory(learned.entropy_, seed.pool)

    for _ in range(2):
        with checkpoint_frozen.candidate_clones(for_fit=True):
            model = clone(cv_checkpoint._snapshot_inputs(template(str(tmp_path))))
        with pytest.raises(cv_checkpoint.CheckpointError, match=r"pipeline cache step 'prep'\.left"):
            with checkpoint_pipeline_cache.fit_context(model, 'test'):
                model.fit(X)
        assert not list(cache_outputs(tmp_path))


def test_refused_cache_step_keeps_shared_and_distinct_frozen_heads_unpublished(tmp_path):
    X = np.arange(16.).reshape(8, 2)
    for shared in (False, True, False):
        step = CachedHeads(centered_at(0.), centered_at(0.), 'compare')
        if shared:
            step.right.estimator = step.left.estimator
        assert step.fit(X).same_predictor_ is shared

        template = Pipeline([('prep', CachedHeads(centered_at(0.), centered_at(0.), 'compare')),
                             ('last', StandardScaler())], memory=str(tmp_path))
        with checkpoint_frozen.candidate_clones(for_fit=True):
            model = clone(cv_checkpoint._snapshot_inputs(template))
        with pytest.raises(cv_checkpoint.CheckpointError, match=r"pipeline cache step 'prep'\.left"):
            with checkpoint_pipeline_cache.fit_context(model, 'test'):
                if shared:
                    model['prep'].right.estimator = model['prep'].left.estimator
                model.fit(X)
        assert not list(cache_outputs(tmp_path))


@pytest.mark.parametrize('bit_type', [np.random.MT19937, np.random.PCG64, np.random.PCG64DXSM,
                                      np.random.Philox, np.random.SFC64])
def test_frozen_rng_preserves_shared_bit_generator_draws_and_seed_stream(bit_type):
    seed = np.random.SeedSequence([1, 2, 3], spawn_key=(9,))
    seed.spawn(3)
    seed.entropy[1] = 97
    seed.pool[0] ^= np.uint32(109)
    bit = bit_type(seed)
    trained = centered_at(0.).estimator
    trained.generator_ = np.random.Generator(bit)
    trained.random_ = np.random.RandomState(bit)
    trained.random_.normal()  # Leaves a cached normal variate in RandomState.
    trained.seed_, trained.entropy_ = seed, seed.entropy
    trained.pool_ = seed.pool
    with checkpoint_frozen.candidate_clones(for_fit=True):
        restored = clone(cv_checkpoint._snapshot_inputs(FrozenEstimator(trained))).estimator
    actual = restored.generator_.bit_generator
    assert type(actual) is bit_type and actual is restored.random_._bit_generator
    assert checkpoint_frozen._seed_sequence(actual) is restored.seed_
    assert restored.seed_.entropy is restored.entropy_
    assert restored.seed_.pool is restored.pool_
    assert restored.seed_.state == seed.state
    np.testing.assert_array_equal(restored.seed_.generate_state(9), seed.generate_state(9))
    assert restored.random_.get_state(legacy=False)['has_gauss'] == 1
    np.testing.assert_array_equal(restored.random_.normal(size=5), trained.random_.normal(size=5))
    np.testing.assert_array_equal(actual.random_raw(16), bit.random_raw(16))
    for copy_seed, original_seed in zip(restored.seed_.spawn(2), seed.spawn(2)):
        np.testing.assert_array_equal(copy_seed.generate_state(8), original_seed.generate_state(8))


def test_legacy_frozen_random_state_preserves_absent_seed_and_cached_gaussian():
    trained = centered_at(0.).estimator
    trained.random_ = np.random.RandomState(31)
    trained.random_.normal()
    with checkpoint_frozen.candidate_clones(for_fit=True):
        restored = clone(cv_checkpoint._snapshot_inputs(FrozenEstimator(trained))).estimator
    assert checkpoint_frozen._seed_sequence(restored.random_._bit_generator) is None
    np.testing.assert_array_equal(restored.random_.normal(size=7), trained.random_.normal(size=7))


def test_frozen_seed_pool_view_requires_a_copy_and_pool_changes_alter_identity():
    trained = centered_at(0.).estimator
    trained.rng_ = np.random.default_rng([1, 2, 3])
    seed = checkpoint_frozen._seed_sequence(trained.rng_.bit_generator)
    before = checkpoint_frozen.frozen_identity(FrozenEstimator(trained))
    seed.pool[0] ^= np.uint32(37)
    assert checkpoint_frozen.frozen_identity(FrozenEstimator(trained)) != before
    trained.extra_ = seed.pool[1:]
    with pytest.raises(checkpoint_frozen.FrozenCheckpointError, match='Distinct arrays.*share storage'):
        checkpoint_frozen.snapshot_inputs(FrozenEstimator(trained))
    trained.extra_ = trained.extra_.copy()
    checkpoint_frozen.snapshot_inputs(FrozenEstimator(trained))


@pytest.mark.parametrize('source', ['scaler', 'entropy', 'tree'])
def test_frozen_snapshot_distinguishes_repeated_arrays_from_overlapping_views(source):
    trained = centered_at(0.).estimator
    original = trained.mean_
    if source == 'entropy':
        original = np.arange(5, dtype=np.uint32)
        trained.rng_ = np.random.default_rng(np.random.SeedSequence(original))
    elif source == 'tree':
        trained = DecisionTreeClassifier(random_state=31).fit([[0.], [1.]], [0, 1])
        original = trained.tree_.value
    trained.extra_ = original.reshape(-1)[1:]
    with pytest.raises(checkpoint_frozen.FrozenCheckpointError, match='Distinct arrays.*share storage'):
        checkpoint_frozen.snapshot_inputs(FrozenEstimator(trained))
    trained.extra_ = original.copy() if source == 'tree' else original
    with checkpoint_frozen.candidate_clones(for_fit=True):
        restored = clone(checkpoint_frozen.snapshot_inputs(FrozenEstimator(trained))).estimator
    if source == 'entropy':
        assert restored.extra_ is checkpoint_frozen._seed_sequence(restored.rng_.bit_generator).entropy
    elif source == 'scaler':
        assert restored.extra_ is restored.mean_
    else:
        np.testing.assert_array_equal(restored.extra_, restored.tree_.value)


def test_coexisting_frozen_roots_check_source_storage_across_template_and_choices():
    left, right = centered_at(0.), centered_at(0.)
    data = np.arange(4.)
    left.estimator.mean_ = data[:2]
    right.estimator.mean_ = data[1:3]
    baseline = Pipeline([('left', left), ('right', StandardScaler())])
    with pytest.raises(cv_checkpoint.CheckpointError, match='shared across a pretrained snapshot'):
        adaptive_search._own_frozen_grid(baseline, {'right': [right]})
    # The same sources are also disallowed when both arrive through grid axes.
    unused = Pipeline([('left', StandardScaler()), ('right', StandardScaler())])
    with pytest.raises(cv_checkpoint.CheckpointError, match='shared across a pretrained snapshot'):
        adaptive_search._own_frozen_grid(unused, {'left': [left], 'right': [right]})
    # This replacement removes the only conflicting template occurrence.
    adaptive_search._own_frozen_grid(baseline, {'left': [right]})
    adaptive_search._own_frozen_grid(baseline, {'right': [left]})
    right.estimator.mean_ = data[2:]
    adaptive_search._own_frozen_grid(baseline, {'right': [right]})


def test_exclusive_frozen_choices_can_contain_different_wrappers_of_the_same_fit():
    scale = centered_at(0.).estimator
    alternatives = [Pipeline([('head', FrozenEstimator(scale)), ('scale', StandardScaler(with_std=flag))])
                    for flag in (False, True)]
    model = Pipeline([('branch', StandardScaler())])
    adaptive_search._own_frozen_grid(model, {'branch': alternatives})
    cv_checkpoint._snapshot_inputs(GridSearchCV(model, {'branch': alternatives}, cv=2))
    # One conditional branch replaces the default source, and another keeps
    # that default. The replacement and original never train together.
    conditional = Pipeline([('branch', FrozenEstimator(scale)), ('last', StandardScaler())])
    grid = [{'branch': [FrozenEstimator(scale)]}, {'last__with_std': [False]}]
    cv_checkpoint._snapshot_inputs(GridSearchCV(conditional, grid, cv=2))


class SpawnProjection(TransformerMixin, BaseEstimator):
    def __init__(self, seed=4128):
        self.seed = seed

    def fit(self, X, y=None):
        self.engine_ = np.random.default_rng(self.seed)
        return self

    def transform(self, X):
        child = self.engine_.spawn(1)[0]
        key = checkpoint_frozen._seed_sequence(child.bit_generator).spawn_key
        expected = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=key))
        return X if np.array_equal(child.integers(2**30, size=6), expected.integers(2**30, size=6)) else -X


class CalibratedFeature(TransformerMixin, BaseEstimator):
    def __init__(self, layout='learned_views'):
        self.layout = layout

    def fit(self, X, y=None):
        offset = np.zeros(2)
        fields = {'offset': offset, 'read': offset[:1]}
        if self.layout == 'metadata':
            self.coordinates_ = np.dtype(float, metadata=fields)
        elif self.layout == 'method':
            fields['read'] = fields['read'].mean
            self.coordinates_ = fields
        elif self.layout in ('record', 'record_array'):
            record = np.empty(1, dtype=[('offset', object), ('read', object)])
            record[0] = (offset, fields['read'])
            self.coordinates_ = record[0] if self.layout == 'record' else record
        else:
            self.coordinates_ = fields
        return self

    def transform(self, X):
        fields = self.coordinates_
        if self.layout == 'metadata':
            fields = fields.metadata
        elif self.layout == 'record_array':
            fields = fields[0]
        fields['offset'][0] = 1.
        center = fields['read']() if self.layout == 'method' else fields['read'][0]
        sign = 2 * center - 1
        fields['offset'][0] = 0.
        return X * sign


class WorkingSetDecision(ClassifierMixin, BaseEstimator):
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def fit(self, X, y):
        work = X.copy()
        self.pipeline_ = clone(self.pipeline).fit(work, y)
        self.tree_ = DecisionTreeClassifier(max_depth=1, random_state=17).fit(work, y)
        self.classes_ = self.tree_.classes_
        return self

    def predict(self, X):
        return self.tree_.predict(self.pipeline_.transform(X.copy()))


@pytest.mark.parametrize('case', ['rng', 'learned_views', 'inplace', 'record', 'record_array', 'metadata', 'method'])
def test_checked_cache_keeps_nonreplayable_transforms_local(tmp_path, case):
    X = np.tile([[7.], [9.], [11.], [13.]], (4, 1))
    y = (X[:, 0] > 10.).astype(int)
    folds = list(StratifiedKFold(2).split(X, y))

    def threshold(cut):
        tree = DecisionTreeClassifier(max_depth=1, random_state=17).fit([[cut - 1], [cut + 1]], [0, 1])
        return FrozenEstimator(tree)

    cache = tmp_path / 'cache'
    if case == 'inplace':
        candidate = WorkingSetDecision(Pipeline([('center', StandardScaler(with_std=False, copy=False)),
                                                 ('end', 'passthrough')], memory=str(cache)))
        oracle = clone(candidate).set_params(pipeline__memory=None)
    else:
        feature = SpawnProjection() if case == 'rng' else CalibratedFeature(case)
        candidate = Pipeline([('feature', feature), ('tree', threshold(10.))], memory=str(cache))
        oracle = clone(candidate).set_params(memory=None)
    baseline = threshold(8.)
    template = Pipeline([('pick', baseline)])
    for train, test in folds:
        assert clone(oracle).fit(X[train], y[train]).score(X[test], y[test]) == 1.
        assert baseline.score(X[test], y[test]) == .75
    for path, resume, options in [('first', False, [baseline, candidate]), ('second', False, [candidate, baseline]),
                                  ('first', True, [candidate, baseline])]:
        with cv_checkpoint.CheckpointedCV(tmp_path / path, template, X, y, folds, jobs=1, resume=resume,
                                          error_policy='raise', reuse_equivalent_folds=False) as session:
            result = session.search({'pick': options})
        expected = [1. if value is candidate else .75 for value in options]
        np.testing.assert_array_equal(result.cv_results_['mean_test_score'], expected)
        assert options[result.best_index_] is candidate
        if resume:
            assert result.checkpoint_summary_['reused_folds'] == 4
        assert not list(cache_outputs(cache))


class PrecisionOffset(TransformerMixin, BaseEstimator):
    def __init__(self, precision=None, extended=False):
        self.precision = precision
        self.extended = extended

    def fit(self, X, y=None):
        self.prototype_ = self.precision
        if self.prototype_ is None:
            self.prototype_ = np.longdouble(0) if self.extended else np.float64(0)
        return self

    def transform(self, X):
        dtype = self.prototype_.dtype
        try:
            center = np.linalg.solve(np.array([[1]], dtype=dtype), np.array([10], dtype=dtype))[0]
        except TypeError:
            center = 8.5
        return X - float(center)


@pytest.mark.parametrize('parameter,options', [('precision', [np.longdouble(0), np.float64(0)]),
                                               ('extended', [True, False])])
def test_pipeline_cache_preserves_constructor_and_learned_precision(tmp_path, parameter, options):
    X = np.tile(np.array([[7], [9], [11], [13]], dtype='float32'), (4, 1))
    y = (X[:, 0] > 10).astype(int)
    folds = list(StratifiedKFold(2).split(X, y))
    head = FrozenEstimator(DecisionTreeClassifier(random_state=3).fit([[-1.], [1.]], [0, 1]))
    oracle = Pipeline([('prep', PrecisionOffset()), ('model', head)])
    key = 'prep__' + parameter
    direct = GridSearchCV(oracle, {key: options}, cv=folds, refit=False, error_score='raise').fit(X, y)
    expected = direct.cv_results_['mean_test_score']
    model = clone(oracle).set_params(memory=str(tmp_path / 'cache'))
    for path, order, resume in [('cold', [0, 1], False), ('warm', [1, 0], False), ('warm', [0, 1], True)]:
        with cv_checkpoint.CheckpointedCV(tmp_path / path, model, X, y, folds, jobs=1, resume=resume,
                                          error_policy='raise', reuse_equivalent_folds=False) as session:
            result = session.search({key: [options[i] for i in order]})
        np.testing.assert_array_equal(result.cv_results_['mean_test_score'], expected[order])
        assert result.best_index_ == np.argmax(expected[order])
        assert result.checkpoint_summary_['reused_folds'] == (4 if resume else 0)


class StoredTraining(TransformerMixin, BaseEstimator):
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y=None):
        if self.kind == 'view':
            self.training_ = X[:, 0]
        elif self.kind == 'copy':
            self.training_ = X.copy()
        else:
            self.training_ = X
        return self

    def transform(self, X):
        return X


@pytest.mark.parametrize('kind', ['exact', 'view', 'copy'])
def test_checked_cache_rebinds_exact_training_arrays_and_preserves_views(tmp_path, kind):
    cache_files = None
    for _ in range(2):
        X = np.arange(12.).reshape(6, 2)
        model = Pipeline([('saved', StoredTraining(kind)), ('scale', StandardScaler())], memory=str(tmp_path))
        with checkpoint_pipeline_cache.fit_context(model, 'test'):
            model.fit(X)
        saved = model['saved'].training_
        assert (saved is X) == (kind == 'exact')
        assert np.shares_memory(saved, X) == (kind != 'copy')
        files = {p: p.stat().st_mtime_ns for p in cache_outputs(tmp_path)}
        assert bool(files) == (kind != 'view')
        assert cache_files is None or cache_files == files
        cache_files = files


def format_header(kind, special):
    if kind == 'text':
        return np.str_('A\0' if special else 'A')
    if kind == 'bytes':
        return np.bytes_(b'A\0' if special else b'A')
    if kind == 'precision':
        return np.zeros(1, dtype=np.longdouble if special else np.float64)
    base = np.dtype('i2')
    if kind == 'builtin':
        return base if special else base.newbyteorder('=')
    descriptor = base.newbyteorder('<' if sys.byteorder == 'little' else '>') if special else base
    return np.zeros(1, dtype=descriptor) if kind == 'array_order' else descriptor


def header_calibration(header, kind):
    if kind in ('text', 'bytes'):
        return header.dtype.itemsize
    if kind == 'precision':
        return header.dtype.num
    if kind == 'builtin':
        return header.isbuiltin
    descriptor = header.dtype if kind == 'array_order' else header
    return int(descriptor.byteorder == '=')


class FormatCalibration(TransformerMixin, BaseEstimator):
    fits = 0

    def __init__(self, kind, learned=None):
        self.kind = kind
        self.learned = learned

    def fit(self, X, y=None):
        type(self).fits += 1
        if self.learned is None:
            self.code_ = header_calibration(X[0, 0], self.kind)
        else:
            self.header_ = format_header(self.kind, self.learned)
        return self

    def transform(self, X):
        code = self.code_ if self.learned is None else header_calibration(self.header_, self.kind)
        return np.full((len(X), 1), code)


@pytest.mark.parametrize('kind', ['text', 'bytes', 'dtype_order', 'array_order', 'precision', 'builtin'])
@pytest.mark.parametrize('learned', [False, True])
def test_cache_preserves_live_numpy_formats_and_reuses_canonical_entries(tmp_path, kind, learned):
    fits = FormatCalibration.fits
    for special in (False, True, True, False):
        header = format_header(kind, special)
        X = np.zeros((4, 1))
        if not learned:
            X = np.empty((4, 1), dtype=object)
            X[:, 0].fill(header)
        model = Pipeline([('calibration', FormatCalibration(kind, special if learned else None)),
                          ('end', 'passthrough')], memory=str(tmp_path))
        with checkpoint_pipeline_cache.fit_context(model, 'test'):
            transformed = model.fit_transform(X)
        np.testing.assert_array_equal(transformed, np.full((4, 1), header_calibration(header, kind)))
    # The ordinary representation must produce a real hit. Boxed padded text
    # may use the live fit each time because NumPy's stock reducer trims it.
    assert FormatCalibration.fits - fits in (2, 3)
