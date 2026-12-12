"""Checkpointed CV binds estimator settings before and after worker transport."""
import copyreg
from copy import copy, deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
from sklearn import config_context, get_config
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Binarizer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from runtime_test_support import synthetic_runtime

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
import cv_checkpoint as checkpoint
from checkpoint_admission import check_frozen_policy


class DataFormatDecision(ClassifierMixin, BaseEstimator):
    def __init__(self, axis, tagged=False):
        self.axis = axis
        self.tagged = tagged

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        dtype = (X if self.axis == 'X' else y).dtype
        calibrated = dtype.type is np.longdouble or (dtype.metadata or {}).get('polarity') == 1
        self.direction_ = 1 if self.tagged == calibrated else -1
        return self

    def predict(self, X):
        return np.sign(X[:, 0]) * self.direction_


@pytest.mark.parametrize('axis,dtype', [('X', np.dtype(np.longdouble)),
                                       ('y', np.dtype('d', metadata={'polarity': 1}))])
def test_worker_and_replay_preserve_scientific_data_format(tmp_path, axis, dtype):
    y = np.tile([-1., 1.], 12)
    X = y.reshape(-1, 1)
    rows = np.arange(12)
    folds = [(rows, rows + 12), (rows + 12, rows)]
    changed = (X.astype(dtype), y) if axis == 'X' else (X, y.astype(dtype))
    model = DataFormatDecision(axis)
    for name, data, resume in [('plain', (X, y), False), ('typed', changed, False), ('typed', changed, True)]:
        features, target = data
        direct = [[clone(model).set_params(tagged=flag).fit(features[t], target[t]).score(features[v], target[v])
                   for flag in (False, True)] for t, v in folds]
        with checkpoint.CheckpointedCV(tmp_path / name, model, features, target, folds, jobs=2,
                                       resume=resume, error_policy='raise', reuse_equivalent_folds=False) as session:
            result = session.search({'tagged': [False, True]})
        assert direct == ([[1., 0.]] * 2 if name == 'plain' else [[0., 1.]] * 2)
        for i, expected in enumerate(direct):
            np.testing.assert_array_equal(result.cv_results_[f'split{i}_test_score'], expected)
        assert result.checkpoint_summary_['reused_folds'] == (4 if resume else 0)
    with pytest.raises(checkpoint.CheckpointError, match='identity'):
        with checkpoint.CheckpointedCV(tmp_path / 'plain', model, *changed, folds, jobs=2, resume=True):
            pytest.fail('A changed scientific input reopened a completed run.')


def bag(request=...):
    tree = DecisionTreeClassifier(random_state=2, min_samples_leaf=2)
    if request is not ...:
        tree.set_fit_request(sample_weight=request)
    return BaggingClassifier(estimator=tree, n_estimators=1, n_jobs=1, random_state=3)


def test_nested_requests_distinguish_aliases_methods_and_router_self_requests():
    with config_context(enable_metadata_routing=True):
        def key(leaf_request=True, own_request=None):
            model = CalibratedClassifierCV(bag(leaf_request)).set_fit_request(sample_weight=own_request)
            return checkpoint._digest(checkpoint._stable(clone(model)))

        assert len({key(request) for request in (True, False, None, 'weights', 'other_weights')}) == 5
        # sklearn normalizes an alias equal to the parameter's own name to True.
        assert key('sample_weight') == key(True)
        assert key(own_request=True) != key(own_request=False)
        fit = DecisionTreeClassifier(random_state=2).set_fit_request(sample_weight=True)
        score = DecisionTreeClassifier(random_state=2).set_score_request(sample_weight=True)
        assert checkpoint._stable(fit) != checkpoint._stable(score)
        assert checkpoint._stable(fit) == checkpoint._stable(clone(fit))
        default = DecisionTreeClassifier(random_state=2)
        assert checkpoint._stable(default) == checkpoint._stable(clone(default))
        assert checkpoint._stable(default) != checkpoint._stable(fit)


def test_checkpoint_declines_unrecognized_local_request_state():
    tree = DecisionTreeClassifier(random_state=2)
    tree._metadata_request = object()
    with pytest.raises(checkpoint.CheckpointError, match='Unsupported estimator metadata request'):
        checkpoint._stable(tree)


def _check_stock_routing_history(folder, learner, resume):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import SGDClassifier

    X = np.tile([[-1.], [1.]], (12, 1))
    y = (X[:, 0] > 0).astype(int)
    a, b = np.arange(12), np.arange(12, 24)
    folds = [(a, b), (b, a)]
    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        if learner == 'sgd':
            model = SGDClassifier(random_state=42).set_fit_request(
                coef_init=False, intercept_init=False, sample_weight=True)
        else:
            model = HistGradientBoostingClassifier(random_state=1, max_iter=2, min_samples_leaf=2).set_fit_request(
                X_val=True, y_val=True, sample_weight_val=True, sample_weight=True)
        with patch.object(checkpoint, 'runtime_fingerprint', return_value=synthetic_runtime()):
            with checkpoint.CheckpointedCV(folder, model, X, y, folds, jobs=1, resume=resume,
                                           reuse_equivalent_folds=False, error_policy='raise') as cv:
                result = cv.search({})
        for i in range(len(folds)):
            np.testing.assert_array_equal(result.cv_results_[f'split{i}_test_score'], [1.])
        assert result.checkpoint_summary_['new_folds'] == (0 if resume else 2)
        assert result.checkpoint_summary_['reused_folds'] == (2 if resume else 0)


@pytest.mark.parametrize('learner,first_seed', [('sgd', 1), ('hist-gradient-boosting', 2)])
def test_unchanged_stock_routing_reuses_folds_across_process_hash_seeds(tmp_path, learner, first_seed):
    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('This sklearn version does not support metadata auto-requests')
    for seed, phase in ((first_seed, 'prime'), (3, 'resume')):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), PYTHONHASHSEED=str(seed), OMP_NUM_THREADS='1')
        subprocess.run([sys.executable, '-B', __file__, str(tmp_path), learner, phase],
                       env=env, check=True, timeout=120)


def test_request_set_order_follows_its_role_on_shared_owner_paths():
    from itertools import combinations
    from sklearn.metrics import get_scorer_names

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires local sklearn request membership sets')

    class Owner(BaseEstimator):
        def __init__(self, options):
            self.options = options

    def model(names, role, private_first, shared=True):
        method = checkpoint.MethodMetadataRequest(owner='leaf', method='fit')
        method._explicit_requests = names
        exposed = {'private': None, 'set': names, 'namespace': vars(method)}[role]
        if not shared:
            exposed = exposed.copy()
        options = [method, exposed] if private_first else [exposed, method]
        tree = DecisionTreeClassifier(random_state=1).set_fit_request(sample_weight=False)
        tree._metadata_request.owner = Owner(options)
        return tree

    with config_context(enable_metadata_routing=True):
        for a, b in combinations(sorted(get_scorer_names()), 2):
            first, second = set([a, b]), set([b, a])
            if repr(first) != repr(second):
                break
        else:
            pytest.skip('No differently displayed pair of scorer names')
        for private_first in (True, False):
            for role in ('private', 'set', 'namespace'):
                x, y = (model(names, role, private_first) for names in (first, second))
                # A diagnostic can expose the entire parameter. sklearn's
                # pretty printer can abbreviate it depending on line width.
                def displayed(model):
                    return repr(model._metadata_request.owner.get_params(deep=False)['options'])

                assert (displayed(x) == displayed(y)) == (role == 'private')
                assert (checkpoint._stable(x) == checkpoint._stable(y)) == (role == 'private')
                if role != 'private':
                    separate = model(first, role, private_first, shared=False)
                    assert checkpoint._stable(x) != checkpoint._stable(separate)


def test_auto_request_order_checks_insertions_in_active_and_owner_methods():
    from itertools import combinations
    from sklearn.metrics import get_scorer_names
    from sklearn.utils.metadata_routing import get_routing_for_object

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn automatic requests')

    def configured(names, existing_count, owner_only):
        original = DecisionTreeClassifier(random_state=1).set_score_request(sample_weight=True)
        model = clone(original)
        # The active record and the retained diagnostic owner's record differ.
        target = original if owner_only else model
        method = target._metadata_request.fit
        method.requests.update(dict.fromkeys(sorted(names)[:existing_count]))
        method._auto_requests = names
        return model, list(get_routing_for_object(target).fit.requests)

    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        for a, b in combinations(sorted(get_scorer_names()), 2):
            first, second = set([a, b]), set([b, a])
            if configured(first, 0, False)[1] != configured(second, 0, False)[1]:
                break
        else:
            pytest.skip('No pair inserted in different orders by sklearn')
        for owner_only in (False, True):
            for existing_count in (0, 1, 2):
                (x, keys_x), (y, keys_y) = (configured(names, existing_count, owner_only)
                                           for names in (first, second))
                assert (keys_x == keys_y) == bool(existing_count)
                if existing_count:
                    assert checkpoint._stable(x) == checkpoint._stable(y)
                else:
                    for model in (x, y):
                        with pytest.raises(checkpoint.CheckpointError, match='multiple new automatic requests'):
                            checkpoint._stable(model)


def test_histogram_boosting_inferred_auto_insertions_after_unused():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.metadata_routing import UNUSED, get_routing_for_object

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn automatic requests')
    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        model = HistGradientBoostingClassifier(random_state=1).set_fit_request(X_val=UNUSED)
        assert 'X_val' not in model._metadata_request.fit.requests
        assert get_routing_for_object(model).fit.requests['X_val'] is True
        assert checkpoint._stable(model) == checkpoint._stable(clone(model))
        model.set_fit_request(y_val=UNUSED)
        assert sum(name not in model._metadata_request.fit.requests for name in ('X_val', 'y_val')) == 2
        for candidate in (model, clone(model)):
            with pytest.raises(checkpoint.CheckpointError, match='multiple new automatic requests'):
                checkpoint._stable(candidate)


def test_disabled_histogram_auto_requests_on_standalone_stock_learners():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.utils.metadata_routing import UNUSED, get_routing_for_object

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn automatic metadata requests')

    class Consumer(BaseEstimator):
        def __init__(self, learner):
            self.learner = learner

        def fit(self, X, y):
            with config_context(enable_metadata_auto_requests=True):
                self.columns_ = tuple(get_routing_for_object(self.learner).fit.requests)
            return self

    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=False):
        for kind in (HistGradientBoostingClassifier, HistGradientBoostingRegressor):
            learner = kind(random_state=1).set_fit_request(X_val=UNUSED, y_val=UNUSED)
            assert 'X_val' not in get_routing_for_object(learner).fit.requests
            assert checkpoint._stable(learner) == checkpoint._stable(clone(learner))
            consumer = Consumer(learner)
            assert 'X_val' in consumer.fit(None, None).columns_
            with pytest.raises(checkpoint.CheckpointError, match='multiple new automatic requests'):
                checkpoint._stable(consumer)
            with config_context(enable_metadata_auto_requests=True):
                with pytest.raises(checkpoint.CheckpointError, match='multiple new automatic requests'):
                    checkpoint._stable(learner)


class RoutingPolarityClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        from sklearn.utils.metadata_routing import get_routing_for_object

        self.classes_ = np.unique(y)
        self.positive_ = get_routing_for_object(self).fit.requests['sample_weight'] is True
        return self

    def predict(self, X):
        return self.classes_[(X[:, 0] > 0 if self.positive_ else X[:, 0] < 0).astype(int)]


class PublicRoutingPolarity(RoutingPolarityClassifier):
    calls = 0

    def get_metadata_routing(self):
        type(self).calls += 1
        request = super().get_metadata_routing()
        request.fit.add_request(param='sample_weight', alias=True)
        return request


class DelegatedRoutingPolarity(RoutingPolarityClassifier):
    calls = 0

    def _get_metadata_request(self):
        type(self).calls += 1
        request = super()._get_metadata_request()
        request.fit.add_request(param='sample_weight', alias=True)
        return request


@pytest.mark.parametrize('cls', [PublicRoutingPolarity, DelegatedRoutingPolarity])
@pytest.mark.parametrize('stored', [False, True])
def test_checkpoint_declines_dynamic_routing_without_calling_getter(tmp_path, monkeypatch, cls, stored):
    X = np.tile([[-1.], [1.]], (8, 1))
    y = (X[:, 0] > 0).astype(int)
    a, b = np.arange(8), np.arange(8, 16)
    folds = [(a, b), (b, a)]
    template = Pipeline([('model', DummyClassifier(random_state=19))])
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    auto = {'enable_metadata_auto_requests': True} if 'enable_metadata_auto_requests' in get_config() else {}
    with config_context(enable_metadata_routing=True, **auto):
        dynamic = cls()
        if stored:
            dynamic.set_fit_request(sample_weight=False)
        assert ('_metadata_request' in vars(dynamic)) == stored
        inherited = RoutingPolarityClassifier().set_fit_request(sample_weight=False)
        grid = {'model': [inherited, dynamic]}
        cls.calls = 0
        stock = GridSearchCV(template, grid, cv=folds, scoring='accuracy', refit=False, error_score='raise').fit(X, y)
        assert cls.calls > 0
        for fold in range(2):
            np.testing.assert_array_equal(stock.cv_results_[f'split{fold}_test_score'], [0., 1.])
        assert stock.best_index_ == 1

        with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, jobs=1, error_policy='raise') as cv:
            calls = cls.calls
            with pytest.raises(checkpoint.CheckpointError, match='metadata routing|metadata request'):
                cv.search(grid)
            assert cls.calls == calls
            assert not list((cv.folder / 'folds').glob('*.json'))
            admitted = cv.search({'model': [inherited]})
            assert admitted.cv_results_['mean_test_score'].tolist() == [0.]
            assert admitted.checkpoint_summary_['new_folds'] == 2


def test_inherited_class_request_identity_preserves_order_aliases_and_unused():
    from sklearn.utils.metadata_routing import UNUSED, get_routing_for_object

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn automatic requests')

    class Parent(BaseEstimator):
        __metadata_request__fit = {'left': 'weight', 'right': 'label'}

        def fit(self, X, y, *, removed=None, **metadata):
            return self

    class Child(Parent):
        __metadata_request__fit = {'right': 'labels', 'removed': UNUSED}

    def observe(expected):
        model = Child()
        assert '_metadata_request' not in vars(model)
        assert list(get_routing_for_object(model).fit.requests.items()) == expected
        key = checkpoint._stable(model)
        assert key == checkpoint._stable(clone(model))
        return checkpoint._digest(key)

    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        first = observe([('left', 'weight'), ('right', 'labels')])
        Parent._Parent__metadata_request__fit = {'right': 'label', 'left': 'weight'}
        reordered = observe([('right', 'labels'), ('left', 'weight')])
        Child._Child__metadata_request__fit['right'] = 'targets'
        renamed = observe([('right', 'targets'), ('left', 'weight')])
        equal_token = UNUSED.encode().decode()
        assert equal_token == UNUSED and equal_token is not UNUSED
        Child._Child__metadata_request__fit['removed'] = equal_token
        retained = observe([('removed', equal_token), ('right', 'targets'), ('left', 'weight')])
        assert len({first, reordered, renamed, retained}) == 4


def test_histogram_subclass_class_defaults_can_remove_two_automatic_names():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.metadata_routing import UNUSED, get_routing_for_object

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn automatic requests')

    class ValidationRequests(HistGradientBoostingClassifier):
        __metadata_request__fit = {'X_val': UNUSED, 'y_val': UNUSED}

    model = ValidationRequests(random_state=1)
    assert '_metadata_request' not in vars(model)
    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=False):
        assert {'X_val', 'y_val'}.isdisjoint(get_routing_for_object(model).fit.requests)
    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        assert {'X_val', 'y_val'}.issubset(get_routing_for_object(model).fit.requests)
        with pytest.raises(checkpoint.CheckpointError, match='metadata routing|metadata request|automatic requests'):
            checkpoint._stable(model)


class PrefixedFeatureNames:
    def get_feature_names_out(self, input_features=None):
        return np.array(['scaled_' + name for name in super().get_feature_names_out(input_features)], dtype=object)


class NamedScaler(PrefixedFeatureNames, StandardScaler):
    pass


class NamedPipeline(PrefixedFeatureNames, Pipeline):
    pass


class NamedColumns(PrefixedFeatureNames, ColumnTransformer):
    pass


class NamedUnion(PrefixedFeatureNames, FeatureUnion):
    pass


@pytest.mark.parametrize('transformer', [
    NamedScaler(), NamedPipeline([('inner', StandardScaler())]),
    NamedColumns([('inner', StandardScaler(), [0])], verbose_feature_names_out=False),
    NamedUnion([('inner', StandardScaler())], verbose_feature_names_out=False),
], ids=['scaler', 'pipeline', 'columns', 'union'])
def test_scaler_feature_names_preserve_stock_scores_and_checkpoint_restart(tmp_path, transformer):
    X = np.tile([[-1.], [1.]], (8, 1))
    y = (X[:, 0] > 0).astype(int)
    a, b = np.arange(8), np.arange(8, 16)
    folds = [(a, b), (b, a)]
    assert clone(transformer).fit(X).get_feature_names_out().tolist() == ['scaled_x0']
    model = Pipeline([('features', transformer), ('clf', LogisticRegression(random_state=1))])
    with config_context(enable_metadata_routing=True):
        stock = GridSearchCV(model, {}, cv=folds, scoring='accuracy', refit=False, error_score='raise').fit(X, y)
        for resume in (False, True):
            with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, jobs=1, resume=resume,
                                           reuse_equivalent_folds=False, error_policy='raise') as cv:
                result = cv.search({})
            for field in ('split0_test_score', 'split1_test_score', 'rank_test_score'):
                np.testing.assert_array_equal(result.cv_results_[field], stock.cv_results_[field])
            assert result.checkpoint_summary_['new_folds'] == (0 if resume else 2)
            assert result.checkpoint_summary_['reused_folds'] == (2 if resume else 0)


def test_inherited_stock_getter_declines_custom_callback_delegate_without_calling_it():
    from sklearn.utils.metadata_routing import get_routing_for_object

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn callback routing')

    class PassiveScaler(StandardScaler):
        pass

    class CallbackScaler(StandardScaler):
        calls = 0

        def _add_callback_routing(self, router, callers=('fit',)):
            type(self).calls += 1
            request = self._get_metadata_request()
            request.fit.add_request(param='sample_weight', alias=True)
            return request

    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        safe = PassiveScaler().set_fit_request(sample_weight=False)
        assert checkpoint._stable(safe) == checkpoint._stable(clone(safe))
        for model in (CallbackScaler(), CallbackScaler().set_fit_request(sample_weight=False)):
            assert get_routing_for_object(model).consumes('fit', ['sample_weight']) == {'sample_weight'}
            calls = CallbackScaler.calls
            assert calls > 0
            with pytest.raises(checkpoint.CheckpointError, match='metadata routing'):
                checkpoint._stable(clone(model))
            assert CallbackScaler.calls == calls


@pytest.mark.parametrize('name', ['partial_fit', 'fit_transform'])
def test_routing_method_availability_is_checked_without_binding(name):
    class ConditionalScaler(StandardScaler):
        enabled = False

    calls = []

    def available(model):
        calls.append(model.enabled)
        if model.enabled:
            return getattr(super(ConditionalScaler, model), name)
        raise AttributeError(name)

    setattr(ConditionalScaler, name, property(available))
    with config_context(enable_metadata_routing=True):
        for model in (ConditionalScaler(), ConditionalScaler().set_fit_request(sample_weight=True)):
            for flag in (False, True):
                ConditionalScaler.enabled = flag
                assert hasattr(model, name) is flag
                count = len(calls)
                with pytest.raises(checkpoint.CheckpointError, match='method availability'):
                    checkpoint._stable(model)
                assert len(calls) == count
        shadow = StandardScaler()
        vars(shadow)[name] = None
        with pytest.raises(checkpoint.CheckpointError, match='method availability'):
            checkpoint._stable(shadow)


def test_inferred_request_identity_reads_only_plain_signature_inputs():
    import inspect
    from sklearn.utils.metadata_routing import get_routing_for_object

    class Consumer(BaseEstimator):
        def fit(self, X, y=None, **params):
            return self

    class ActiveSignature(inspect.Signature):
        @property
        def parameters(self):
            pytest.fail('Checkpoint preparation examined an application signature')

    model = Consumer()
    identities = []
    for name in ('groups', 'weights'):
        parameters = [inspect.Parameter(p, inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in ('self', 'X', name)]
        Consumer.fit.__signature__ = inspect.Signature(parameters)
        assert list(get_routing_for_object(model).fit.requests) == [name]
        identities.append(checkpoint._stable(model))
    assert identities[0] != identities[1]
    Consumer.fit.__signature__ = ActiveSignature()
    with pytest.raises(checkpoint.CheckpointError, match='method availability'):
        checkpoint._stable(model)


def test_pipeline_routing_cannot_depend_on_dynamic_fit_transform_lookup():
    from sklearn.utils.metadata_routing import get_routing_for_object

    class Child(BaseEstimator):
        enabled = False
        def __getattr__(self, name):
            if name == 'fit_transform' and self.enabled:
                return lambda X, *args, **kwargs: X
            raise AttributeError(name)

    pipe = Pipeline([('child', Child()), ('end', StandardScaler())])
    with config_context(enable_metadata_routing=True):
        routes = []
        for enabled in (False, True):
            Child.enabled = enabled
            routes.append(str(get_routing_for_object(pipe)))
            with pytest.raises(checkpoint.CheckpointError, match='metadata routing'):
                checkpoint._stable(pipe)
        assert routes[0] != routes[1]


def test_sklearn_wrapper_signature_stop_changes_inferred_requests(monkeypatch):
    from sklearn.utils.metadata_routing import get_routing_for_object

    model = DummyClassifier(random_state=1)
    method = DummyClassifier.fit
    assert hasattr(method, '__wrapped__')
    before = checkpoint._stable(model)
    assert 'sample_weight' in get_routing_for_object(model).fit.requests
    monkeypatch.setattr(method, '__signature__', None, raising=False)
    assert 'sample_weight' not in get_routing_for_object(model).fit.requests
    assert before != checkpoint._stable(model)


@pytest.mark.parametrize('reader_first', [False, True])
def test_retained_parameter_shared_with_inherited_request_declaration(reader_first):
    class DeclaringClassifier(RoutingPolarityClassifier):
        __metadata_request__fit = {'sample_weight': False}

    class Reader(DeclaringClassifier):
        pass

    declarations = DeclaringClassifier._DeclaringClassifier__metadata_request__fit
    X = np.array([[-1.], [1.]])
    y = np.array([0, 1])
    scores, keys = [], []
    with config_context(enable_metadata_routing=True):
        for shared in (False, True):
            writer = FoldTreeSettings(declarations if shared else declarations.copy())
            steps = [('writer', writer), ('reader', Reader())]
            pair = clone(Pipeline(steps[::-1] if reader_first else steps))
            keys.append(checkpoint._stable(pair))
            with patch.dict(pair['writer'].options, sample_weight=True):
                scores.append(pair['reader'].fit(X, y).score(X, y))
    assert scores == [0., 1.]
    assert keys[0] != keys[1]


def test_histogram_reconfiguration_requires_ordinary_cv_for_application_owners():
    from ensemble_dwd import OvOClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.utils.metadata_routing import UNUSED, get_routing_for_object

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn automatic requests')

    class Consumer(BaseEstimator):
        def __init__(self, child):
            self.child = child

        def fit(self, X, y):
            learner = clone(self.child).set_fit_request(X_val=UNUSED, y_val=UNUSED)
            self.names_ = list(get_routing_for_object(learner).fit.requests)
            return self

    class Transform(StandardScaler):
        def transform(self, X, copy=None):
            return super().transform(X, copy)

        def __call__(self, *args):
            raise AssertionError('A pipeline step must be called through its transformer methods')

    class CustomPredict(HistGradientBoostingClassifier):
        def predict(self, X):
            self.set_fit_request(X_val=UNUSED, y_val=UNUSED)
            return super().predict(X)

    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        for kind in (HistGradientBoostingClassifier, HistGradientBoostingRegressor):
            stock = kind(random_state=1)
            for model in (stock, kind(random_state=1).set_fit_request(sample_weight=False)):
                consumer = Consumer(model).fit(None, None)
                assert {'X_val', 'y_val'}.issubset(consumer.names_)
                with pytest.raises(checkpoint.CheckpointError, match='reconfigure a histogram'):
                    checkpoint._stable(clone(consumer))
                for candidate in (model, Pipeline([('features', Transform()), ('model', model)])):
                    assert checkpoint._stable(candidate) == checkpoint._stable(clone(candidate))
        booster = HistGradientBoostingClassifier(random_state=1)
        native = OvOClassifier(booster)
        assert checkpoint._stable(native) == checkpoint._stable(clone(native))
        for candidate in (CustomPredict(random_state=1),
                          CustomPredict(random_state=1).set_fit_request(sample_weight=False)):
            with pytest.raises(checkpoint.CheckpointError, match='reconfigure a histogram'):
                checkpoint._stable(candidate)
        replacements = GridSearchCV(Consumer(None), {'child': [booster]}, error_score='raise')
        with pytest.raises(checkpoint.CheckpointError, match='reconfigure a histogram'):
            checkpoint._stable(replacements)
        # A shared child is reachable from either visit order.
        shared = [booster]
        for pair in ([shared, Consumer(shared)], [Consumer(shared), shared]):
            with pytest.raises(checkpoint.CheckpointError, match='reconfigure a histogram'):
                checkpoint._stable(pair)


def test_histogram_access_through_stock_validation_callback():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RANSACRegressor
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.utils.metadata_routing import UNUSED, get_routing_for_object

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn automatic requests')

    class CheckModel(BaseEstimator):
        calls = 0

        def __call__(self, estimator, X, y):
            type(self).calls += 1
            estimator.set_fit_request(X_val=UNUSED, y_val=UNUSED)
            return {'X_val', 'y_val'}.issubset(get_routing_for_object(estimator).fit.requests)

    class Identity(BaseEstimator):
        def __call__(self, X):
            return X

    X = np.arange(24.).reshape(-1, 1)
    y = X[:, 0]
    booster = HistGradientBoostingRegressor(random_state=7, max_iter=2, min_samples_leaf=2)
    ransac = RANSACRegressor(booster, random_state=11, min_samples=12, residual_threshold=100.,
                            max_trials=2, max_skips=2, stop_n_inliers=1, stop_score=1.)
    pipeline = Pipeline([('features', FunctionTransformer(Identity())), ('model', ransac)])
    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        assert checkpoint._stable(pipeline) == checkpoint._stable(clone(pipeline))
        pipeline.set_params(model__is_model_valid=CheckModel())
        clone(pipeline).fit(X, y)
        calls = CheckModel.calls
        assert calls > 0
        for model in (ransac, pipeline):
            with pytest.raises(checkpoint.CheckpointError, match='reconfigure a histogram'):
                checkpoint._stable(clone(model))
        assert CheckModel.calls == calls


def _frozen_scale_pipeline(tree):
    scale = FrozenEstimator(StandardScaler().fit([[-1.], [1.]]))
    return Pipeline([('scale', scale), ('tree', tree)])


def test_stored_composite_auto_request_changes_identity_without_materializing_other_methods():
    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('This sklearn version does not support metadata auto-requests')
    from sklearn.utils.metadata_routing import get_routing_for_object

    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        tree = DecisionTreeClassifier(random_state=2).set_score_request(sample_weight=False)
        raw = tree._metadata_request
        pipeline = _frozen_scale_pipeline(tree)
        check_frozen_policy(pipeline)
        before = checkpoint._stable(tree)
        assert not raw._composite_requests
        raw.fit_predict.add_auto_request('extras')
        assert get_routing_for_object(tree).consumes('fit_predict', ['extras']) == {'extras'}
        check_frozen_policy(pipeline)
        assert checkpoint._stable(tree) != before
        assert checkpoint._stable(tree) == checkpoint._stable(clone(tree))
        assert list(raw._composite_requests) == ['fit_predict']


@pytest.mark.parametrize('field,value', [
    ('_requests', {np.str_('sample_weight'): True}),
    ('_requests', {'sample_weight': object()}),
    ('method', 'score'),
    ('extra', None),
])
def test_frozen_routing_rejects_unqualified_method_settings(field, value):
    with config_context(enable_metadata_routing=True):
        tree = DecisionTreeClassifier(random_state=2).set_fit_request(sample_weight=True)
        setattr(tree._metadata_request.fit, field, value)
        with pytest.raises(checkpoint.CheckpointError, match=r'tree\._metadata_request'):
            check_frozen_policy(_frozen_scale_pipeline(tree))


def test_frozen_routing_rejects_nonstock_composite_containers_and_names(monkeypatch):
    from collections import OrderedDict

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sklearn automatic requests')
    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        tree = DecisionTreeClassifier(random_state=2).set_score_request(sample_weight=False)
        pipeline = _frozen_scale_pipeline(tree)
        raw = tree._metadata_request
        raw.fit_predict.add_auto_request('extras')
        # Attribute access returns a freshly composed view each time.
        method = raw._composite_requests['fit_predict']
        for target, field, value in (
            (raw, '__dict__', OrderedDict(vars(raw))),
            (raw, '__dict__', {np.str_(key): value for key, value in vars(raw).items()}),
            (raw, '_composite_requests', OrderedDict(raw._composite_requests)),
            (raw, '_composite_requests', {'unknown': method}),
            (raw, '_composite_requests', {np.str_('fit_predict'): method}),
            (method, '__dict__', OrderedDict(vars(method))),
            (method, '__dict__', {np.str_(key): value for key, value in vars(method).items()}),
            (method, '_auto_requests', frozenset({'extras'})),
            (method, '_auto_requests', {np.str_('extras')}),
            (method, '_explicit_requests', []),
            (method, '_explicit_requests', {object()}),
            (method, 'owner', object()),
        ):
            with monkeypatch.context() as patcher:
                patcher.setattr(target, field, value)
                with pytest.raises(checkpoint.CheckpointError, match=r'tree\._metadata_request'):
                    check_frozen_policy(pipeline)


def test_custom_clone_shared_routing_settings_are_distinguishable():
    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('This sklearn version does not support metadata auto-requests')
    from sklearn.utils.metadata_routing import get_routing_for_object

    class Pair(BaseEstimator):
        def __init__(self, trees):
            self.trees = trees

        def __sklearn_clone__(self):
            return type(self)(deepcopy(self.trees))

    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        trees = [DecisionTreeClassifier(random_state=2).set_score_request(sample_weight=False) for _ in range(2)]
        independent = clone(Pair(trees))
        trees[1]._metadata_request.fit._explicit_requests = trees[0]._metadata_request.fit._explicit_requests
        shared = clone(Pair(trees))
        assert checkpoint._stable(independent) != checkpoint._stable(shared)
        for pair, expected in ((independent, {'sample_weight'}), (shared, set())):
            first, second = pair.trees
            first._metadata_request.fit.add_request(param='sample_weight', alias=None)
            assert get_routing_for_object(second).consumes('fit', ['sample_weight']) == expected


class CoordinatedBagging(ClassifierMixin, BaseEstimator):
    def __init__(self, first, second):
        self.first = first
        self.second = second

    def __sklearn_clone__(self):
        return type(self)(*deepcopy((self.first, self.second)))

    def fit(self, X, y):
        self.first._metadata_request.fit.add_request(param='sample_weight', alias=True)
        self.bag_ = BaggingClassifier(self.second, n_estimators=1, n_jobs=1, random_state=3).fit(X, y)
        self.classes_ = self.bag_.classes_
        return self

    def predict(self, X):
        return self.bag_.predict(X)


def test_shared_empty_fit_requests_select_the_stock_winner_after_reopening(tmp_path, monkeypatch):
    from sklearn.utils.metadata_routing import UNUSED

    X = np.random.RandomState(0).normal(size=(24, 2))
    y = np.tile([0, 1], 12)
    a, b = np.arange(12), np.arange(12, 24)
    folds = [(a, b), (b, a)]
    baseline = DummyClassifier(strategy='most_frequent', random_state=73)
    template = Pipeline([('model', baseline)])
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())

    def pair(shared):
        first, second = [DecisionTreeClassifier(random_state=2, min_samples_leaf=2)
                         .set_fit_request(sample_weight=UNUSED) for _ in range(2)]
        assert first._metadata_request.fit.requests == second._metadata_request.fit.requests == {}
        if shared:
            second._metadata_request.fit._requests = first._metadata_request.fit.requests
        return CoordinatedBagging(first, second)

    def session(resume=False):
        return checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, jobs=1, resume=resume,
                                         reuse_equivalent_folds=False, error_policy='raise')

    config = {'enable_metadata_auto_requests': False} if 'enable_metadata_auto_requests' in get_config() else {}
    with config_context(enable_metadata_routing=True, **config):
        prime, compare = {'model': [pair(True)]}, {'model': [pair(False), baseline]}
        stock_prime, stock_compare = [GridSearchCV(template, grid, cv=folds, refit=False,
                                                   error_score='raise').fit(X, y) for grid in (prime, compare)]
        independent_score, baseline_score = stock_compare.cv_results_['mean_test_score']
        assert stock_prime.best_score_ > baseline_score > independent_score

        with session() as cv:
            assert cv.search(prime).best_score_ == stock_prime.best_score_
        with session(resume=True) as cv:
            result = cv.search(compare)
            for field in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                np.testing.assert_array_equal(result.cv_results_[field], stock_compare.cv_results_[field])
            assert result.best_index_ == stock_compare.best_index_
            assert result.checkpoint_summary_['reused_folds'] == 0
            assert cv.search(compare).checkpoint_summary_['reused_folds'] == 4


@pytest.mark.parametrize('key,alias,delegate', [(np.str_('sample_weight'), 'weights', False),
                                               ('sample_weight', np.str_('weights'), False),
                                               ('sample_weight', 'weights', True)])
def test_public_routing_aliases_and_delegated_fit_methods(key, alias, delegate):
    from sklearn.utils.metadata_routing import UNUSED, get_routing_for_object

    with config_context(enable_metadata_routing=True):
        tree = DecisionTreeClassifier(random_state=2)
        owner = StandardScaler() if delegate else tree
        # Remove the default key so Python's dict stores the caller's actual key object.
        owner.set_fit_request(sample_weight=UNUSED).set_fit_request(**{key: alias})
        if delegate:
            tree.set_score_request(sample_weight=False)
            tree._metadata_request.fit = owner._metadata_request.fit
            assert tree._metadata_request.fit.owner != tree._metadata_request.owner
        fitted_route = get_routing_for_object(clone(tree))
        stored_key, = fitted_route.fit.requests
        assert type(stored_key) is type(key) and type(fitted_route.fit.requests[stored_key]) is type(alias)
        assert fitted_route.consumes('fit', ['weights']) == {'weights'}
        X = np.zeros((3, 1))
        y = [0, 0, 1]
        pipeline = Pipeline([('tree', clone(tree))])
        np.testing.assert_array_equal(pipeline.fit(X, y, weights=[1, 1, 3]).predict(X), [1, 1, 1])
        assert checkpoint._stable(tree) == checkpoint._stable(clone(tree))
        assert checkpoint._stable(tree) != checkpoint._stable(clone(tree).set_fit_request(sample_weight=False))


class FitTimeWarningBag(ClassifierMixin, BaseEstimator):
    def __init__(self, bag):
        self.bag = bag

    def fit(self, X, y):
        from sklearn.utils.metadata_routing import WARN

        self.bag_ = clone(self.bag)
        self.bag_.estimator['scale'].set_fit_request(sample_weight=WARN)
        self.bag_.fit(X, y)
        self.classes_ = self.bag_.classes_
        return self

    def predict(self, X):
        return self.bag_.predict(X)


@pytest.mark.parametrize('with_std,request_during_fit', [(False, False), (np.bool_(False), False), (False, True)],
                         ids=['bool', 'numpy-bool', 'during-fit'])
def test_warn_request_owner_selects_the_stock_winner_after_cache_reuse(tmp_path, monkeypatch, with_std, request_during_fit):
    import re
    import warnings

    from sklearn.compose import ColumnTransformer
    from sklearn.utils.metadata_routing import WARN

    X = np.tile([[0., -1.], [0., -1.], [1., 1.], [1., -1.]], (12, 1))
    y = np.tile([0, 0, 1, 1], 12)
    a, b = np.arange(24), np.arange(24, 48)
    folds = [(a, b), (b, a)]
    baseline = DummyClassifier(strategy='most_frequent', random_state=23)
    template = Pipeline([('model', baseline)])
    middle = Pipeline([('weak', ColumnTransformer([('keep', 'passthrough', [1])])),
                       ('tree', DecisionTreeClassifier(max_depth=1, random_state=19))])
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())

    def choice(source_with_std):
        initial_request = True if request_during_fit else WARN
        source = StandardScaler(with_std=source_with_std).set_fit_request(sample_weight=initial_request)
        # Both fitted pipelines use with_std=True. Their retained warning owners differ.
        scaler = clone(source).set_params(with_std=True)
        tree = DecisionTreeClassifier(random_state=2).set_fit_request(sample_weight=True)
        model = BaggingClassifier(Pipeline([('scale', scaler), ('tree', tree)]),
                                  n_estimators=1, n_jobs=1, random_state=3)
        if request_during_fit:
            model = FitTimeWarningBag(model)
        return GridSearchCV(Pipeline([('head', baseline)]), {'head': [model, baseline]},
                            scoring='accuracy', error_score=0., cv=2)

    def session(folder, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / folder, template, X, y, folds, jobs=1,
                                         error_policy='raise', reuse_equivalent_folds=False, resume=resume)

    with config_context(enable_metadata_routing=True), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        marker = f'with_std={with_std!r}'
        warnings.filterwarnings('error', message=r'Support for sample_weight.*' + re.escape(marker))
        prime = {'model': [choice(True)]}
        compare = {'model': [choice(with_std), middle]}
        stock_prime, stock_compare = [GridSearchCV(template, grid, cv=folds, scoring='accuracy',
                                                   error_score='raise', refit=False).fit(X, y)
                                      for grid in (prime, compare)]
        assert stock_prime.best_score_ == 1.
        # Earlier sklearn releases render the class name alone for both owners.
        owner = clone(StandardScaler(with_std=with_std).set_fit_request(sample_weight=WARN))
        distinguishes_owner = marker in str(owner._metadata_request.fit.owner)
        expected = [.5 if distinguishes_owner else 1., .75]
        np.testing.assert_array_equal(stock_compare.cv_results_['mean_test_score'], expected)

        def check(result):
            for field in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                np.testing.assert_array_equal(result.cv_results_[field], stock_compare.cv_results_[field])
            assert result.best_index_ == stock_compare.best_index_
            if distinguishes_owner:
                assert result.checkpoint_summary_['reused_folds'] == 0

        with session('fresh') as cv:
            check(cv.search(compare))
        with session('same-session') as cv:
            assert cv.search(prime).best_score_ == stock_prime.best_score_
            check(cv.search(compare))
        with session('reopened') as cv:
            assert cv.search(prime).best_score_ == stock_prime.best_score_
        with session('reopened', resume=True) as cv:
            check(cv.search(compare))


@pytest.mark.parametrize('other_owner', [False, True], ids=['retained-parameter', 'second-owner'])
def test_retained_constraints_shared_with_a_routing_owner(other_owner):
    import warnings

    from sklearn.utils.metadata_routing import WARN

    class FoldSettings(BaseEstimator):
        def __init__(self, constraints):
            self.constraints = constraints

        def __sklearn_clone__(self):
            return self

    def tree(constraints):
        return DecisionTreeClassifier(random_state=3, monotonic_cst=constraints).set_fit_request(sample_weight=True)

    def pair(shared):
        constraints = [0, 1]
        left = tree(constraints) if other_owner else FoldSettings(constraints)
        right = clone(tree(constraints if shared else constraints.copy())).set_params(monotonic_cst=None)
        return clone(Pipeline([('left', left), ('right', right)]))

    with config_context(enable_metadata_routing=True):
        separate, shared = pair(False), pair(True)
        if isinstance(shared['right'].get_metadata_routing().fit.owner, str):
            pytest.skip('This sklearn version uses only the owner class name in routing diagnostics')

        keys = [checkpoint._stable(model) for model in (separate, shared)]
        X = [[0., -1.], [0., 1.], [1., -1.], [1., 1.]]
        for model, expected in ((separate, '[0, 1]'), (shared, '[-1, 1]')):
            left = model['left']
            constraints = left.get_metadata_routing().fit.owner.monotonic_cst if other_owner else left.constraints
            constraints[0] = -1
            right = clone(model['right']).set_fit_request(sample_weight=WARN)
            scaler = StandardScaler().set_fit_request(sample_weight=True)
            bag = BaggingClassifier(Pipeline([('scale', scaler), ('tree', right)]),
                                    n_estimators=1, n_jobs=1, random_state=3)
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter('always')
                bag.fit(X, [0, 0, 1, 1])
            messages = [str(w.message) for w in observed if str(w.message).startswith('Support for sample_weight')]
            assert messages and all(f'monotonic_cst={expected}' in message for message in messages)

        assert keys == [checkpoint._stable(pair(shared)) for shared in (False, True)]
        assert keys[0] != keys[1]


class FoldTreeSettings(BaseEstimator):
    def __init__(self, options):
        self.options = options

    def __sklearn_clone__(self):
        return self

    def for_fit(self):
        return patch.dict(self.options, max_depth=2)


class FoldClassWeights(BaseEstimator):
    def __init__(self, positive=1):
        self.positive = positive

    def __sklearn_clone__(self):
        return self

    def for_fit(self):
        return patch.object(self, 'positive', 2)


@pytest.mark.parametrize('as_parameter', [False, True], ids=['second-estimator', 'constructor-parameter'])
@pytest.mark.parametrize('reader_first', [False, True])
def test_retained_instance_dictionary_alias_preserves_parameter_updates(as_parameter, reader_first):
    def case(shared):
        writer = FoldClassWeights()
        namespace = vars(writer) if shared else vars(writer).copy()
        if as_parameter:
            reader = FoldTreeSettings(namespace)
        else:
            reader = FoldClassWeights()
            reader.__dict__ = namespace
        steps = [('writer', writer), ('reader', reader)]
        model = clone(Pipeline(steps[::-1] if reader_first else steps))
        key = checkpoint._stable(model)
        model['writer'].set_params(positive=2)
        reader = model['reader']
        observed = reader.options['positive'] if as_parameter else reader.positive
        return key, observed

    separate, shared = (case(flag) for flag in (False, True))
    assert (separate[1], shared[1]) == (1, 2)
    assert separate[0] != shared[0]


class ConfigureBag(ClassifierMixin, BaseEstimator):
    def __init__(self, settings, estimator):
        self.settings = settings
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.utils.metadata_routing import WARN

        estimator = clone(self.estimator).set_fit_request(sample_weight=WARN)
        scale = StandardScaler().set_fit_request(sample_weight=True)
        with self.settings.for_fit():
            self.model_ = BaggingClassifier(Pipeline([('scale', scale), ('estimator', estimator)]),
                                            n_estimators=1, n_jobs=1, random_state=3).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


def test_request_created_during_fit_uses_effective_numpy_display_settings():
    import warnings
    from sklearn.naive_bayes import GaussianNB

    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('Requires sample-weight warnings with an estimator owner')
    X = np.tile([[-1.], [1.]], (12, 1))
    y = (X[:, 0] > 0).astype(int)
    model = ConfigureBag(FoldTreeSettings({}), GaussianNB(priors=np.array([.234567, .765433])))
    runtimes = []
    with config_context(enable_metadata_routing=True), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message=r'(?s)Support for sample_weight.*0\.234567')
        for precision in (2, 6):
            with np.printoptions(precision=precision):
                runtime = dict(synthetic_runtime(), numpy_print_options=checkpoint._checkpoint_print_options())
                runtimes.append(checkpoint._stable(runtime))
                if precision == 2:
                    assert clone(model).fit(X, y).score(X, y) == 1.
                else:
                    with pytest.raises(UserWarning, match='Support for sample_weight'):
                        clone(model).fit(X, y)
    with pytest.raises(checkpoint.CheckpointError, match='numpy_print_options'):
        checkpoint._require_execution_compatible(*runtimes)


def test_stock_checkpoint_reopens_with_unlimited_display_bounds_and_default_formatters(tmp_path):
    X = np.arange(16).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    a, b = np.arange(8), np.arange(8, 16)
    folds = [(a, b), (b, a)]
    model = DummyClassifier(strategy='most_frequent', random_state=1)
    with np.printoptions(threshold=np.inf, linewidth=np.float32(np.inf), formatter={'float_kind': None}):
        reference = GridSearchCV(model, {}, cv=folds, scoring='accuracy', refit=False).fit(X, y)
        for resume in (False, True):
            with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, jobs=1, resume=resume) as search:
                result = search.search({})
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                np.testing.assert_array_equal(result.cv_results_[key], reference.cv_results_[key])
            assert result.checkpoint_summary_['reused_folds'] == (2 if resume else 0)
    with pytest.raises(checkpoint.CheckpointError, match='identity|runtime|numpy_print_options'):
        with checkpoint.CheckpointedCV(tmp_path, model, X, y, folds, jobs=1, resume=True):
            pytest.fail('Changed display bounds reused the original checkpoint')


def test_stock_conditional_method_with_explicit_signature_stop(monkeypatch):
    import inspect

    descriptor = inspect.getattr_static(Pipeline, 'score')
    model = Pipeline([('model', DummyClassifier(random_state=1))])
    assert 'sample_weight' in inspect.signature(Pipeline.score).parameters
    monkeypatch.setattr(descriptor.fn, '__signature__', None, raising=False)
    assert 'sample_weight' not in inspect.signature(Pipeline.score).parameters
    with pytest.raises(checkpoint.CheckpointError, match='method availability'):
        checkpoint._stable(model)


def test_checkpoint_records_numpy_masked_display_separately_from_array_options():
    masked = np.ma.masked_print_option
    original = masked.display(), masked.enabled()
    options = np.get_printoptions()
    values = np.ma.array([.25, .75], mask=[True, False])
    try:
        masked.enable(True)
        masked.set_display('--')
        first = checkpoint._checkpoint_print_options()
        assert '--' in str(values)
        masked.set_display('missing')
        second = checkpoint._checkpoint_print_options()
        assert 'missing' in str(values)
        masked.enable(np.int64(0))
        third = checkpoint._checkpoint_print_options()
        assert 'missing' not in str(values)
        assert first != second and second != third
        assert options == np.get_printoptions()
    finally:
        masked.set_display(original[0])
        masked.enable(original[1])


def test_class_only_method_fields_cannot_supply_unidentified_prediction_behavior():
    class BySign:
        direction = 1

        def __call__(self, X):
            return self.direction * np.sign(X[:, 0])

    class Rule(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        predict = BySign()

    class WithDirection(Rule):
        transform = 1

        def predict(self, X):
            return self.transform * np.sign(X[:, 0])

    X = np.array([[-1.], [1.]])
    y = np.array([-1., 1.])
    for direction in (1, -1):
        Rule.predict.direction = WithDirection.transform = direction
        for rule in (Rule(), WithDirection()):
            assert clone(rule).fit(X, y).score(X, y) == (1. if direction == 1 else 0.)
            with pytest.raises(checkpoint.CheckpointError, match='method availability|stored method fields'):
                checkpoint._stable(rule)


@pytest.mark.parametrize('shared_dict', ['owner-estimator', 'class-weights'])
@pytest.mark.parametrize('history', ['fresh', 'primed', 'reopened'])
def test_routing_owner_instance_dict_selects_the_stock_winner(tmp_path, monkeypatch, shared_dict, history):
    import warnings
    from sklearn.compose import ColumnTransformer

    X = np.tile([[0., -1.], [0., -1.], [1., 1.], [1., -1.]], (12, 1))
    y = np.tile(['negative', 'negative', 'positive', 'positive'], 12)
    a, b = np.arange(24), np.arange(24, 48)
    folds = [(a, b), (b, a)]
    dummy = DummyClassifier(strategy='most_frequent', random_state=23)
    template = Pipeline([('head', dummy)])
    middle = Pipeline([('weak', ColumnTransformer([('keep', 'passthrough', [1])])),
                       ('tree', DecisionTreeClassifier(max_depth=1, random_state=19))])
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())

    def choice(shared):
        if shared_dict == 'owner-estimator':
            base_tree = DecisionTreeClassifier(random_state=3, max_depth=1)
            settings = FoldTreeSettings(vars(base_tree) if shared else vars(base_tree).copy())
            source = BaggingClassifier(estimator=base_tree, n_estimators=1, random_state=3)
            estimator = clone(source.set_fit_request(sample_weight=True))
            estimator.set_params(estimator=DecisionTreeClassifier(random_state=3))
        else:
            settings = FoldClassWeights()
            weights = vars(settings) if shared else vars(settings).copy()
            source = DecisionTreeClassifier(random_state=3, class_weight=weights)
            estimator = clone(source.set_fit_request(sample_weight=True)).set_params(class_weight=None)
        return GridSearchCV(template, {'head': [ConfigureBag(settings, estimator), dummy]},
                            scoring='accuracy', error_score=0., cv=2)

    def session(resume=False):
        return checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, jobs=1, resume=resume,
                                         reuse_equivalent_folds=False, error_policy='raise')

    def check(result, stock):
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
            np.testing.assert_array_equal(result.cv_results_[key], stock.cv_results_[key])
        assert result.best_index_ == stock.best_index_
        assert result.checkpoint_summary_['new_folds'] == len(folds) * len(stock.cv_results_['params'])
        assert result.checkpoint_summary_['reused_folds'] == 0

    with config_context(enable_metadata_routing=True), warnings.catch_warnings():
        if isinstance(StandardScaler().set_fit_request(sample_weight=True)._metadata_request.fit.owner, str):
            pytest.skip('This sklearn version stores only the owner class name')
        warnings.simplefilter('ignore')
        changed = r'max_depth=2' if shared_dict == 'owner-estimator' else r"class_weight=\{'positive': 2\}"
        warnings.filterwarnings('error', message=r'(?s)Support for sample_weight.*' + changed)
        prime = {'head': [choice(False)]}
        compare = {'head': [choice(True), middle]}
        stock_prime, stock_compare = [GridSearchCV(template, grid, cv=folds, scoring='accuracy', refit=False,
                                                   error_score='raise').fit(X, y) for grid in (prime, compare)]
        # Automatic routing forwards weights through the nested bag. Older
        # versions can select a different stock winner on the same folds.
        if 'enable_metadata_auto_requests' in get_config():
            np.testing.assert_array_equal(stock_prime.cv_results_['mean_test_score'], [1.])
            np.testing.assert_array_equal(stock_compare.cv_results_['mean_test_score'], [.5, .75])
        with session() as cv:
            if history != 'fresh':
                check(cv.search(prime), stock_prime)
            if history != 'reopened':
                check(cv.search(compare), stock_compare)
        if history == 'reopened':
            with session(resume=True) as cv:
                check(cv.search(compare), stock_compare)


def test_routing_warning_preserves_displayed_scorer_set_order():
    from itertools import combinations
    import warnings

    from sklearn.metrics import get_scorer_names
    from sklearn.utils.metadata_routing import WARN

    def configured(names, refit):
        search = GridSearchCV(DecisionTreeClassifier(random_state=2), {}, scoring=names,
                              refit=refit, error_score=0.)
        original = CalibratedClassifierCV(search).set_fit_request(sample_weight=WARN)
        tree = DecisionTreeClassifier(random_state=2).set_fit_request(sample_weight=True)
        return clone(original).set_params(estimator=tree, cv=2)

    with config_context(enable_metadata_routing=True):
        if isinstance(StandardScaler().set_fit_request(sample_weight=WARN)._metadata_request.fit.owner, str):
            pytest.skip('This sklearn version uses only the owner class name in routing diagnostics')
        # String hashes vary by process. Choose equal sets that actually display
        # differently in the original estimator's stock warning representation.
        for a, b in combinations(sorted(get_scorer_names(), key=lambda n: (len(n), n)), 2):
            first, second = set([a, b]), set([b, a])
            if repr(first) == repr(second):
                continue
            models = [configured(names, a) for names in (first, second)]
            if str(models[0]._metadata_request.fit.owner) != str(models[1]._metadata_request.fit.owner):
                break
        else:
            pytest.skip('This interpreter displays the available scorer pairs in a consistent order')

        X = np.tile([[0.], [1.]], (24, 1))
        y = np.tile([0, 1], 24)
        messages = []
        for model in models:
            scale = StandardScaler().set_fit_request(sample_weight=True)
            bag = BaggingClassifier(Pipeline([('scale', scale), ('model', model)]),
                                    n_estimators=1, n_jobs=1, random_state=3)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always')
                bag.fit(X, y)
            message, = {str(w.message) for w in seen if str(w.message).startswith('Support for sample_weight')}
            messages.append(message)
        assert messages[0] != messages[1]
        assert checkpoint._stable(models[0]) != checkpoint._stable(models[1])


def test_stock_warning_owner_with_array_priors_is_admitted():
    from sklearn.naive_bayes import GaussianNB
    from sklearn.utils.metadata_routing import WARN

    with config_context(enable_metadata_routing=True):
        model = GaussianNB(priors=np.array([.25, .75])).set_fit_request(sample_weight=WARN)
        assert checkpoint._stable(model) == checkpoint._stable(clone(model))


def test_stock_routing_owners_can_be_fitted_or_nested():
    with config_context(enable_metadata_routing=True):
        scaler = StandardScaler().fit([[1.], [2.]]).set_fit_request(sample_weight=True)
        model = Pipeline([('scale', scaler), ('tree', DecisionTreeClassifier(random_state=2))])
        model.set_score_request(sample_weight=True)
        assert checkpoint._stable(model) == checkpoint._stable(clone(model))


def test_unset_request_owner_selects_the_stock_winner_after_reopening(tmp_path, monkeypatch):
    import warnings

    from sklearn.compose import ColumnTransformer
    from sklearn.exceptions import FitFailedWarning

    X = np.tile([[0., -1.], [0., -1.], [1., 1.], [1., -1.]], (24, 1))
    y = np.tile([0, 0, 1, 1], 24)
    left, right = np.arange(48), np.arange(48, 96)
    folds = [(left, right), (right, left)]
    dummy = DummyClassifier(strategy='most_frequent', random_state=23)
    template = Pipeline([('head', dummy)])
    middle = Pipeline([('weak', ColumnTransformer([('keep', 'passthrough', [1])])),
                       ('tree', DecisionTreeClassifier(max_depth=1, random_state=19))])
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())

    def choice(delegate):
        scaler = StandardScaler().set_fit_request(sample_weight=True)
        tree = DecisionTreeClassifier(random_state=2).set_fit_request(sample_weight=None)
        if delegate:
            other = StandardScaler().set_fit_request(sample_weight=None)
            tree._metadata_request.fit = other._metadata_request.fit
        bag = BaggingClassifier(Pipeline([('scale', scaler), ('tree', tree)]),
                                n_estimators=1, n_jobs=1, random_state=3)
        inner = GridSearchCV(template, {'head': [bag, DecisionTreeClassifier(random_state=17)]},
                             cv=2, scoring='accuracy', error_score=0.)
        return GridSearchCV(template, {'head': [inner, dummy]}, cv=3, scoring='accuracy', error_score=0.)

    def session(folder, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / folder, template, X, y, folds, jobs=1,
                                         resume=resume, reuse_equivalent_folds=False, error_policy='raise')

    with config_context(enable_metadata_routing=True), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # Limit the filter to the inner two-fold search. The three-fold search
        # can score that failed search and fall back to its dummy candidate.
        warnings.filterwarnings('error', category=FitFailedWarning, message=(
            r'(?s)^\s*2 fits failed out of a total of 4.*are not explicitly set as requested'
            r' or not requested for StandardScaler\.fit'))
        prime = {'head': [choice(False)]}
        compare = {'head': [choice(True), middle]}
        stock_prime, stock_compare = [
            GridSearchCV(template, grid, cv=folds, scoring='accuracy', error_score='raise',
                         refit=False).fit(X, y) for grid in (prime, compare)]
        assert stock_prime.best_score_ == 1.
        np.testing.assert_array_equal(stock_compare.cv_results_['mean_test_score'], [.5, .75])

        def check(result):
            for field in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                np.testing.assert_array_equal(result.cv_results_[field], stock_compare.cv_results_[field])
            assert result.best_index_ == stock_compare.best_index_ == 1
            assert result.checkpoint_summary_['reused_folds'] == 0

        with session('fresh') as cv:
            check(cv.search(compare))
        with session('history') as cv:
            assert cv.search(prime).best_score_ == stock_prime.best_score_
        with session('history', resume=True) as cv:
            check(cv.search(compare))


def test_routing_diagnostic_identity_declines_custom_warning_format():
    from sklearn.utils.metadata_routing import WARN

    class ApplicationOwner:
        def __str__(self):
            pytest.fail('Checkpoint identity called application formatting')

    with config_context(enable_metadata_routing=True):
        tree = DecisionTreeClassifier(random_state=2).set_fit_request(sample_weight=WARN)
        tree._metadata_request.fit.owner = ApplicationOwner()
        with pytest.raises(checkpoint.CheckpointError, match='identifiable diagnostic message'):
            checkpoint._stable(tree)


def test_bagged_tree_bootstrap_routing_matches_direct_folds_after_reopening(tmp_path, monkeypatch):
    X = np.random.RandomState(0).normal(size=(24, 2))
    y = np.tile([0, 1], 12)
    a, b = np.arange(12), np.arange(12, 24)
    folds = [(a, b), (b, a)]
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    with config_context(enable_metadata_routing=True):
        template = Pipeline([('scale', FrozenEstimator(StandardScaler().fit(2 * X))),
                             ('model', DummyClassifier(random_state=3))])
        choices = [bag(True), bag(False), template['model']]
        def accuracy(model, tr, va):
            fitted = clone(template).set_params(model=clone(model)).fit(X[tr], y[tr])
            return np.mean(fitted.predict(X[va]) == y[va])

        direct = np.array([[accuracy(model, tr, va) for model in choices] for tr, va in folds])

        def search(folder, *, resume=False):
            return checkpoint.CheckpointedCV(tmp_path / folder, template, X, y, folds, jobs=1,
                                             error_policy='raise', reuse_equivalent_folds=False, resume=resume)

        def check(result, expected, new, reused):
            scores = result.cv_results_
            np.testing.assert_array_equal([scores[f'split{i}_test_score'] for i in range(2)], expected)
            np.testing.assert_array_equal(scores['mean_test_score'], expected.mean(axis=0))
            assert result.best_index_ == np.argmax(expected.mean(axis=0))
            assert result.checkpoint_summary_['new_folds'] == new
            assert result.checkpoint_summary_['reused_folds'] == reused

        grid = {'model': choices[1:]}
        with search('fresh') as cv:
            check(cv.search(grid), direct[:, 1:], new=4, reused=0)
        with search('history') as cv:
            primed = cv.search({'model': [choices[0]]})
            check(primed, direct[:, :1], new=2, reused=0)
        with search('history', resume=True) as cv:
            replay = cv.search(grid)
            check(replay, direct[:, 1:], new=4, reused=0)
            assert replay.frozen_candidate_sha256_[0] != primed.frozen_candidate_sha256_[0]
            repeated = cv.search({'model': [bag(True), bag(False)]})
            check(repeated, direct[:, :2], new=0, reused=4)


def test_bagging_automatic_and_explicit_weight_requests_select_the_stock_winner(tmp_path, monkeypatch):
    if 'enable_metadata_auto_requests' not in get_config():
        pytest.skip('This sklearn version does not support metadata auto-requests')
    X = np.random.RandomState(0).normal(size=(24, 2))
    y = np.tile([0, 1], 12)
    a, b = np.arange(12), np.arange(12, 24)
    folds = [(a, b), (b, a)]
    baseline = DummyClassifier(strategy='most_frequent', random_state=73)
    template = Pipeline([('model', baseline)])
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())

    def session(folder, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / folder, template, X, y, folds, jobs=1,
                                         resume=resume, error_policy='raise', reuse_equivalent_folds=False)

    def check(result, stock, new, reused):
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
            np.testing.assert_array_equal(result.cv_results_[field], stock.cv_results_[field])
        assert result.best_index_ == stock.best_index_
        assert result.checkpoint_summary_['new_folds'] == new
        assert result.checkpoint_summary_['reused_folds'] == reused

    with config_context(enable_metadata_routing=True, enable_metadata_auto_requests=True):
        implicit = bag()
        # Give both trees local request state. Only one overrides automatic fit routing.
        implicit.estimator.set_score_request(sample_weight=False)
        explicit = clone(implicit)
        explicit.estimator.set_fit_request(sample_weight=None)
        prime = {'model': [implicit]}
        compare = {'model': [explicit, baseline]}
        together = {'model': [implicit, explicit, baseline]}
        stock_prime, stock_compare, stock_together = [
            GridSearchCV(template, grid, cv=folds, error_score='raise', refit=False).fit(X, y)
            for grid in (prime, compare, together)]
        implicit_score, explicit_score, baseline_score = stock_together.cv_results_['mean_test_score']
        assert implicit_score > baseline_score > explicit_score

        with session('fresh') as cv:
            check(cv.search(together), stock_together, new=6, reused=0)
        with session('same-session') as cv:
            check(cv.search(prime), stock_prime, new=2, reused=0)
            check(cv.search(compare), stock_compare, new=4, reused=0)
        with session('reopened') as cv:
            check(cv.search(prime), stock_prime, new=2, reused=0)
        with session('reopened', resume=True) as cv:
            check(cv.search(compare), stock_compare, new=4, reused=0)
            check(cv.search(together), stock_together, new=0, reused=6)


def test_checkpoint_declines_fit_callbacks_preserved_on_ordinary_clones():
    if not hasattr(LogisticRegression, 'set_callbacks'):
        pytest.skip('This sklearn version does not support fit callbacks on LogisticRegression')
    from sklearn.callback import FitCallback

    class ExpiredFitBudget(FitCallback):
        def on_fit_task_begin(self, estimator, context):
            raise TimeoutError('fit budget expired')

    plain = LogisticRegression(random_state=1)
    candidate = clone(plain).set_callbacks(ExpiredFitBudget())
    X = np.arange(-10., 11.).reshape(-1, 1)
    y = X[:, 0] > 2
    assert clone(plain).fit(X, y).n_iter_[0] > 0
    with pytest.raises(TimeoutError, match='fit budget expired'):
        clone(candidate).fit(X, y)
    with pytest.raises(checkpoint.CheckpointError, match='callbacks'):
        checkpoint._stable(Pipeline([('model', clone(candidate))]))
    assert checkpoint._stable(candidate.set_callbacks()) == checkpoint._stable(plain)


@pytest.mark.parametrize('path', ['ordinary', 'group-representative', 'group-alias'])
def test_worker_checks_an_inherited_setting_before_fold_fit_or_alias(tmp_path, monkeypatch, path):
    from test_equivalent_fold_reuse import binary_data, pipeline

    X, y = binary_data()
    original = pipeline('svm').set_params(scale__with_mean=False)
    identity = 'a' * 64
    train, valid = np.arange(16), np.arange(16, 32)
    task = checkpoint._fold_task(identity, checkpoint._stable(original), 0)
    proof = checkpoint._fold_equivalence(original, identity, 0, y[train])
    assert proof is not None
    monkeypatch.setitem(copyreg.dispatch_table, StandardScaler, lambda scaler: (StandardScaler, ()))
    received = pickle.loads(pickle.dumps(original))
    assert received['scale'].with_mean is True
    with pytest.raises(checkpoint.CheckpointError, match='transport'):
        if path == 'ordinary':
            checkpoint._fit_fold(tmp_path, identity, {}, 'owner', task, received, {}, X, y,
                                 train, valid, 0, 'raise', None, check_transport=True)
        else:
            source = 'b' * 64 if path == 'group-alias' else None
            member = (0, 0, task, {}, train, valid, proof)
            checkpoint._fit_fold_group(tmp_path, identity, {}, 'owner', received, X, y, 'raise',
                                       None, [member], source, check_transport=True)
    assert not list(tmp_path.rglob('*.json'))


class ParameterFormatDecision(ClassifierMixin, BaseEstimator):
    def __init__(self, settings, choose_builtin=True):
        self.settings = settings
        self.choose_builtin = choose_builtin

    def fit(self, X, y):
        value, = self.settings['values']
        dtype = value.dtype
        builtin_double = dtype.type is np.float64 and dtype.isbuiltin == 1
        self.direction_ = 1 if builtin_double == self.choose_builtin else -1
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.sign(X[:, 0]) * self.direction_


@pytest.mark.parametrize('jobs', [1, 2])
def test_constructor_and_grid_arrays_keep_dtype_on_fit_and_resume(tmp_path, jobs):
    from sklearn.naive_bayes import GaussianNB

    y = np.tile([-1., 1.], 8)
    X = y.reshape(-1, 1)
    first = np.arange(8)
    folds = [(first, first + 8), (first + 8, first)]

    def session(path, model, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / path, model, X, y, folds, jobs=jobs,
                                         error_policy='raise', reuse_equivalent_folds=False, resume=resume)

    priors = np.array([.5, .5])
    gaussian = GaussianNB(priors=priors)
    direct = [clone(gaussian).fit(X[t], y[t]).score(X[v], y[v]) for t, v in folds]
    with session('gaussian', gaussian) as cv:
        result = cv.search({})
    assert [result.cv_results_[f'split{i}_test_score'][0] for i in range(2)] == direct

    def settings(value):
        return {'values': (value,)}

    model = ParameterFormatDecision(settings(np.ones(140003, dtype=np.longdouble)))
    arrays = [np.ones(4), np.ones(4, dtype=np.dtype('d').newbyteorder('=')), np.ones(4, dtype=np.longdouble),
              np.ones(140000), np.ones(140000, dtype=np.longdouble), np.float64(1), np.longdouble(1)]
    params = {'settings': [settings(a) for a in arrays], 'choose_builtin': [True, False]}
    expected = [float((a.dtype.type is np.float64 and a.dtype.isbuiltin == 1) == flag)
                for flag in params['choose_builtin'] for a in arrays]
    for resume in (False, True):
        with session('format', model, resume) as cv:
            fixed = cv.search({'choose_builtin': [True, False]})
            assert fixed.cv_results_['mean_test_score'].tolist() == [0., 1.]
            result = cv.search(params)
            pids = {json.loads(p.read_bytes())['payload']['pid'] for p in (cv.folder / 'folds').glob('*.json')}
        assert pids and (pids == {os.getpid()} if jobs == 1 else os.getpid() not in pids)
        for i in range(2):
            assert result.cv_results_[f'split{i}_test_score'].tolist() == expected
        assert result.best_index_ == expected.index(1.)
        assert result.checkpoint_summary_['reused_folds'] == (len(expected) * 2 if resume else 0)


def test_parameter_wire_preserves_shared_views_and_write_flags():
    owner = np.arange(16, dtype=np.float64)
    view = owner[8:1:-2]
    big_endian = owner[4:9].view('>f8')
    owner.setflags(write=False)
    values = [owner, view, big_endian, view, owner[1:4].view('>M8[us]'), owner[1:4].view('<m8[ns]')]
    received = pickle.loads(pickle.dumps(checkpoint._worker_parameters(values), protocol=5))
    assert checkpoint._stable(received) == checkpoint._stable(values)
    assert received[0].flags.owndata and received[1] is received[3]
    assert received[1].base is received[0] and received[2].base is received[0]
    assert [a.dtype.str for a in received[4:]] == [a.dtype.str for a in values[4:]]
    received[1][0] = -8
    assert received[0][8] == -8 and owner[8] == 8


def test_stock_string_category_grid_keeps_its_serial_score(tmp_path):
    from sklearn.preprocessing import OrdinalEncoder

    categories = np.array(['a', 'b'])
    X = np.tile(categories, 8).reshape(-1, 1)
    y = np.tile([-1, 1], 8)
    a, b = np.arange(8), np.arange(8, 16)
    encode = OrdinalEncoder(categories=[categories], dtype='float64', encoded_missing_value=-1)
    model = Pipeline([('encode', encode), ('tree', DecisionTreeClassifier(random_state=2))])
    direct = clone(model).fit(X[a], y[a]).score(X[b], y[b])
    with checkpoint.CheckpointedCV(tmp_path, model, X, y, [(a, b), (b, a)], jobs=2, error_policy='raise') as cv:
        result = cv.search({'encode__categories': [[categories]]})
    assert result.cv_results_['mean_test_score'].tolist() == [direct] == [1.]


@pytest.mark.parametrize('group', [False, True])
def test_parameter_wire_handles_inline_parallel_fallback(tmp_path, monkeypatch, group):
    parallel = checkpoint.Parallel
    monkeypatch.setattr(checkpoint, 'Parallel', lambda **options: parallel(**{**options, 'n_jobs': 1}))
    monkeypatch.setattr(checkpoint, 'runtime_fingerprint', lambda **kwargs: synthetic_runtime())
    model = ParameterFormatDecision({'values': (np.ones(3),)})
    y = np.tile([-1., 1.], 6)
    a, b = np.arange(6), np.arange(6, 12)
    with checkpoint.CheckpointedCV(tmp_path, model, y.reshape(-1, 1), y, [(a, b), (b, a)], jobs=2,
                                   error_policy='raise', reuse_equivalent_folds=group) as session:
        result = session.search({'settings': [{'values': (np.ones(4, dtype=np.longdouble),)}],
                                 'choose_builtin': [False, True]})
        pids = {json.loads(p.read_bytes())['payload']['pid'] for p in (session.folder / 'folds').glob('*.json')}
    assert pids == {os.getpid()}
    assert result.cv_results_['mean_test_score'].tolist() == [1., 0.]


class CalibrationStorageDecision(ClassifierMixin, BaseEstimator):
    def __init__(self, values, invert=False):
        self.values = values
        self.invert = invert

    def fit(self, X, y):
        first = self.values[0]
        if len(self.values) == 1:
            # A packed calibration vector has a leading intercept before its coefficients.
            positive = first.base is not None and first.base[0] > 0
        else:
            positive = np.shares_memory(first, self.values[1])
        self.direction_ = 1 if positive != self.invert else -1
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.direction_ * np.sign(X[:, 0])


class RetainedCalibrationStorage(CalibrationStorageDecision):
    def __sklearn_clone__(self):
        return type(self)(self.values, self.invert)


class PairedRandomFeatures(ClassifierMixin, BaseEstimator):
    def __init__(self, first_rng, second_rng):
        self.first_rng = first_rng
        self.second_rng = second_rng

    def __sklearn_clone__(self):
        return type(self)(*deepcopy((self.first_rng, self.second_rng)))

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.features_ = [rng.integers(X.shape[1]) for rng in (self.first_rng, self.second_rng)]
        return self

    def predict(self, X):
        return self.classes_[(X[:, self.features_].sum(axis=1) > 0).astype(int)]


class FeatureDrawCounter(BaseEstimator):
    def __init__(self, seed=1):
        self.seed = seed

    def draw(self, width):
        if not hasattr(self, 'stream_'):
            self.stream_ = np.random.default_rng(self.seed)
        return self.stream_.integers(width)


class RetainedDrawCounter(FeatureDrawCounter):
    def __sklearn_clone__(self):
        return self


class PrivatePairedDraws(ClassifierMixin, BaseEstimator):
    def __init__(self, first, second):
        self.first, self.second = first, second

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        counters = deepcopy((self.first, self.second))
        self.features_ = [counter.draw(X.shape[1]) for counter in counters]
        return self

    def predict(self, X):
        return self.classes_[(X[:, self.features_].sum(axis=1) > 0).astype(int)]


@pytest.mark.parametrize('jobs', [1, 2])
def test_ordinary_parent_replay_distinguishes_self_returning_children(tmp_path, jobs):
    X = np.tile([[0., -3.], [0., -1.], [0., 1.], [0., 3.]], (8, 1))
    y = (X[:, 1] > 0).astype(int)
    a, b = np.arange(16), np.arange(16, 32)
    baseline = FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=19)
                               .fit([[0., 1.], [0., 3.]], [0, 1]))

    def model(shared, cls=RetainedDrawCounter):
        first = cls()
        return PrivatePairedDraws(first, first if shared else cls())

    def session(folder, parent, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / str(folder), Pipeline([('m', parent)]), X, y,
                                         [(a, b), (b, a)], jobs=jobs, resume=resume,
                                         error_policy='raise', reuse_equivalent_folds=False)

    # A child with sklearn's default clone is copied on each visit.
    assert checkpoint._stable(clone(model(True, FeatureDrawCounter))) == checkpoint._stable(
        clone(model(False, FeatureDrawCounter)))
    for shared in (False, True):
        expected = [1. if shared else .5, .75]
        for resume in (False, True):
            parent = model(shared)
            for _ in range(2):
                assert [clone(m).fit(X[a], y[a]).score(X[b], y[b]) for m in (parent, baseline)] == expected
            with session(shared, parent, resume) as cp:
                result = cp.search([{}, {'m': [baseline]}])
                pids = {json.loads(p.read_bytes())['payload']['pid'] for p in (cp.folder / 'folds').glob('*.json')}
                assert pids and (pids == {os.getpid()} if jobs == 1 else os.getpid() not in pids)
            assert vars(parent.first) == vars(parent.second) == {'seed': 1}
            for i in range(2):
                assert result.cv_results_[f'split{i}_test_score'].tolist() == expected
            assert result.best_index_ == np.argmax(expected)
            assert result.checkpoint_summary_['reused_folds'] == (4 if resume else 0)
        with pytest.raises(checkpoint.CheckpointError, match='identity changed'):
            with session(shared, model(not shared), True):
                pytest.fail('Changed estimator sharing reopened the fixed history')


class ScheduledFeatures(PairedRandomFeatures):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.features_ = [counter.draw(X.shape[1]) for counter in (self.first_rng, self.second_rng)]
        return self


def paired_features(relationship):
    first = np.random.default_rng(1)
    second = {'same': first, 'same_bit': np.random.Generator(first.bit_generator),
              'separate': np.random.default_rng(1)}[relationship]
    return PairedRandomFeatures(first, second)


def test_joint_seed_entropy_and_mutable_settings_have_local_graph_identity():
    def pair(shared, *, same_sequence=False):
        entropy = [1, 2]
        left = np.random.SeedSequence(entropy)
        right = left if same_sequence else np.random.SeedSequence(entropy if shared else entropy.copy())
        return PairedRandomFeatures(np.random.default_rng(left), np.random.default_rng(right))

    keys = [checkpoint._stable(m) for m in (pair(False), pair(True), pair(True, same_sequence=True))]
    assert len({checkpoint._digest(key) for key in keys}) == 3
    draws = []
    for shared in (False, True):
        model = pair(shared)
        model.first_rng.bit_generator.seed_seq.entropy[0] = 9
        draws.append(model.second_rng.spawn(1)[0].integers(2**31))
    assert draws[0] != draws[1]
    for factory in (lambda: [1], lambda: {'position': 0}, FeatureDrawCounter):
        def make(shared):
            first = factory()
            return PairedRandomFeatures(first, first if shared else factory())
        separate, shared = [checkpoint._stable(make(flag)) for flag in (False, True)]
        assert shared != separate
        assert checkpoint._stable(clone(make(True))) == shared
        assert checkpoint._stable(clone(make(False))) == separate
    entropy = np.array([1, 2], dtype=np.uint32)
    rng = np.random.default_rng(entropy)
    for model in (PairedRandomFeatures(entropy, rng), PairedRandomFeatures(rng, entropy)):
        with pytest.raises(checkpoint.CheckpointError, match='independently owned'):
            checkpoint._stable(model)
    for wrap in (np.random.RandomState, np.random.Generator):
        bit = np.random.PCG64(1)
        linked = PairedRandomFeatures(wrap(bit), np.random.Generator(bit))
        independent = PairedRandomFeatures(wrap(np.random.PCG64(1)), np.random.default_rng(1))
        assert checkpoint._stable(linked) != checkpoint._stable(independent)


def test_joint_seeded_estimators_select_the_direct_winner_in_processes(tmp_path):
    X = np.tile([[0., -3.], [0., -1.], [0., 1.], [0., 3.]], (8, 1))
    y = (X[:, 1] > 0).astype(int)
    a, b = np.arange(16), np.arange(16, 32)
    template = Pipeline([('m', DummyClassifier(random_state=1))])
    for resume in (False, True):
        first = FeatureDrawCounter()
        choices = [ScheduledFeatures(FeatureDrawCounter(), FeatureDrawCounter()), ScheduledFeatures(first, first)]
        if resume:
            choices.reverse()
        expected = [clone(m).fit(X[a], y[a]).score(X[b], y[b]) for m in choices]
        assert expected == ([1., .5] if resume else [.5, 1.])
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, [(a, b), (b, a)], jobs=2,
                                       resume=resume, error_policy='raise', reuse_equivalent_folds=False) as cp:
            result = cp.search({'m': choices})
            pids = {json.loads(p.read_bytes())['payload']['pid'] for p in (cp.folder / 'folds').glob('*.json')}
        assert pids and os.getpid() not in pids
        assert result.cv_results_['mean_test_score'].tolist() == expected
        assert result.best_index_ == np.argmax(expected)
        assert result.checkpoint_summary_['reused_folds'] == (4 if resume else 0)


@pytest.mark.parametrize('jobs', [1, 2])
def test_joint_generator_draws_select_the_direct_winner_and_qualify_replay(tmp_path, jobs):
    X = np.tile([[0., -3.], [0., -1.], [0., 1.], [0., 3.]], (8, 1))
    y = (X[:, 1] > 0).astype(int)
    a, b = np.arange(16), np.arange(16, 32)
    folds = [(a, b), (b, a)]
    baseline = FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=19)
                               .fit([[0., 1.], [0., 3.]], [0, 1]))

    def session(folder, model, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / folder, Pipeline([('m', model)]), X, y, folds, jobs=jobs,
                                         resume=resume, error_policy='raise', reuse_equivalent_folds=False)

    def check(result, expected, reused):
        for i in range(2):
            assert result.cv_results_[f'split{i}_test_score'].tolist() == expected
        assert result.best_index_ == np.argmax(expected)
        assert result.checkpoint_summary_['reused_folds'] == reused

    lossy = deepcopy(np.random.default_rng(1)).bit_generator.seed_seq.entropy != 1
    for relationship in ('same', 'same_bit', 'separate'):
        learner = paired_features(relationship)
        expected = [0.5 if relationship == 'separate' else 1., 0.75]
        for train, valid in folds:
            raw = paired_features(relationship)
            assert raw.fit(X[train], y[train]).score(X[valid], y[valid]) == expected[0]
            accuracy = [clone(m).fit(X[train], y[train]).score(X[valid], y[valid]) for m in (learner, baseline)]
            # Older NumPy also splits distinct wrappers around the same bit
            # generator on deepcopy, so both cloned wrappers draw column zero.
            assert accuracy == ([.5, .75] if lossy and relationship == 'same_bit' else expected)
        if lossy:
            with pytest.raises(checkpoint.CheckpointError, match='spawning seed'):
                session(relationship, learner)
            with session('grid-' + relationship, DummyClassifier(random_state=1)) as cp:
                check(cp.search({'m': [baseline]}), [0.75], 0)
                with pytest.raises(checkpoint.CheckpointError, match='spawning seed'):
                    cp.search({'m': [learner, baseline]})
                assert len(list((cp.folder / 'folds').glob('*.json'))) == 2
            continue
        for resume in (False, True):
            with session(relationship, paired_features(relationship), resume) as cp:
                check(cp.search([{}, {'m': [baseline]}]), expected, 4 if resume else 0)
                pids = {json.loads(p.read_bytes())['payload']['pid'] for p in (cp.folder / 'folds').glob('*.json')}
                assert pids and (pids == {os.getpid()} if jobs == 1 else os.getpid() not in pids)
        for other in {'same', 'same_bit', 'separate'} - {relationship}:
            with pytest.raises(checkpoint.CheckpointError, match='identity changed'):
                with session(relationship, paired_features(other), True):
                    pytest.fail('A changed stream relationship reopened the fixed history')
    if not lossy:
        for start, end in (('same', 'separate'), ('separate', 'same_bit')):
            folder = 'grid-' + start
            with session(folder, DummyClassifier(random_state=1)) as cp:
                check(cp.search({'m': [paired_features(start), baseline]}), [0.5 if start == 'separate' else 1., .75], 0)
            with session(folder, DummyClassifier(random_state=1), True) as cp:
                expected = [.75, 0.5 if end == 'separate' else 1.]
                check(cp.search({'m': [baseline, paired_features(end)]}), expected, 2)
                check(cp.search({'m': [baseline, paired_features(end)]}), expected, 4)


@pytest.mark.parametrize('jobs', [1, 2])
def test_custom_clone_storage_admission_before_fit_and_replay(tmp_path, jobs):
    y = np.tile([-1., 1.], 6)
    X = y.reshape(-1, 1)
    a, b = np.arange(6), np.arange(6, 12)
    folds = [(a, b), (b, a)]
    grid = {'invert': [False, True]}
    owner = np.array([2., 3.])
    safe = (owner, owner.copy())
    unsafe = [(np.array([1., 2., 3.])[1:],), (owner, owner)]

    def scores(model):
        return [clone(model).set_params(invert=flag).fit(X[a], y[a]).score(X[b], y[b])
                for flag in grid['invert']]

    def session(folder, model, resume=False):
        return checkpoint.CheckpointedCV(tmp_path / folder, model, X, y, folds, jobs=jobs, resume=resume,
                                         reuse_equivalent_folds=False, error_policy='raise')

    assert scores(RetainedCalibrationStorage(safe)) == [0., 1.]
    for i, values in enumerate(unsafe):
        assert scores(RetainedCalibrationStorage(values)) == [1., 0.]
        ordinary = CalibrationStorageDecision(values)
        assert scores(ordinary) == [0., 1.]
        with session(f'ordinary-{i}', ordinary) as cv:
            fitted = cv.search({**grid, 'values': [values]})
        assert fitted.cv_results_['mean_test_score'].tolist() == [0., 1.]

    for resume in (False, True):
        with session('retained', RetainedCalibrationStorage(safe), resume) as cv:
            fitted = cv.search(grid)
            assert fitted.cv_results_['mean_test_score'].tolist() == [0., 1.]
            assert fitted.checkpoint_summary_['reused_folds'] == (4 if resume else 0)
            for values in unsafe:
                with pytest.raises(checkpoint.CheckpointError, match='independently owned'):
                    cv.search({**grid, 'values': [values]})
            assert len(list((cv.folder / 'folds').glob('*.json'))) == 4
        for i, values in enumerate(unsafe):
            folder = 'retained' if resume else f'refused-{i}'
            with pytest.raises(checkpoint.CheckpointError, match='independently owned'):
                with session(folder, RetainedCalibrationStorage(values), resume):
                    pytest.fail('Accepted a clone that retains unidentified calibration storage')


class CenteredPrefitMargin(ClassifierMixin, BaseEstimator):
    def __init__(self, predictor):
        self.predictor = predictor

    def __sklearn_clone__(self):
        return type(self)(deepcopy(self.predictor))

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.center_ = np.mean(self.predictor.decision_function(X))
        return self

    def predict(self, X):
        scores = self.predictor.decision_function(X)
        return self.classes_[(scores > self.center_).astype(int)]


@pytest.mark.parametrize('jobs', [1, 2])
def test_custom_clone_must_declare_retained_pretraining(tmp_path, jobs):
    X = np.tile([[0., -3.], [0., -1.], [0., 1.], [0., 3.]], (8, 1))
    y = (X[:, 1] > 0.).astype(int)
    a, b = np.arange(16), np.arange(16, 32)
    folds = [(a, b), (b, a)]
    template = Pipeline([('model', DummyClassifier(random_state=1))])
    reference = FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=3)
                                .fit([[0., 1.], [0., 3.]], [0, 1]))
    for reverse in (False, True):
        head = LogisticRegression(random_state=9).fit(2 * X, 1 - y if reverse else y)
        bare = CenteredPrefitMargin(head)
        explicit = CenteredPrefitMargin(FrozenEstimator(head))
        direct = float(clone(bare).fit(X[a], y[a]).score(X[b], y[b]))
        assert direct == (0. if reverse else 1.)
        assert clone(explicit).fit(X[a], y[a]).score(X[b], y[b]) == direct
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, jobs=jobs, resume=reverse,
                                       error_policy='raise', reuse_equivalent_folds=False) as cv:
            with pytest.raises(checkpoint.CheckpointError, match='state outside its declared parameters'):
                cv.search({'model': [bare]})
            # Ordinary CV can pass the frozen predictor to custom copying and
            # calibration code. The guarded search must refuse the whole grid.
            with pytest.raises(checkpoint.CheckpointError, match=r'estimator.model'):
                cv.search({'model': [explicit, reference]})
            result = cv.search({'model': [reference]})
            for i in range(len(folds)):
                assert result.cv_results_[f'split{i}_test_score'].tolist() == [.75]
            assert result.best_index_ == 0
            assert result.checkpoint_summary_['new_folds'] == (0 if reverse else 2)
            assert result.checkpoint_summary_['reused_folds'] == (2 if reverse else 0)


def test_custom_clone_checks_populated_slots():
    class SlotMargin(CenteredPrefitMargin):
        __slots__ = ('calibration_',)

    model = SlotMargin(1)
    checkpoint._stable(model)
    model.calibration_ = 2
    with pytest.raises(checkpoint.CheckpointError, match='state outside its declared parameters'):
        checkpoint._stable(model)

    class SlotPredictor(CenteredPrefitMargin):
        __slots__ = ('predictor',)

    stored = SlotPredictor(1)
    checkpoint._stable(stored)
    # The public slot and an entry in the inherited instance dictionary
    # can hold different values under the same name.
    vars(stored)['predictor'] = 2
    with pytest.raises(checkpoint.CheckpointError, match='state outside its declared parameters'):
        checkpoint._stable(stored)


def test_custom_clone_keys_optional_calibration_field():
    model = CenteredPrefitMargin(5.)
    learn_from_fold = checkpoint._stable(model)
    model._predictor = model.predictor
    assert checkpoint._stable(model) != learn_from_fold


class NamedFeatureScore(ClassifierMixin, BaseEstimator):
    def __init__(self, output, transform):
        self.output = output
        self.transform = transform

    def __sklearn_clone__(self):
        return type(self)(*deepcopy((self.output, self.transform)))

    def fit(self, X, y):
        import pandas as pd

        self.classes_ = np.unique(y)
        self.output.set_output(transform='pandas')
        self.transform.fit(pd.DataFrame(X, columns=['offset', 'signal']))
        return self

    def predict(self, X):
        import pandas as pd

        features = self.transform.transform(pd.DataFrame(X, columns=['offset', 'signal']))
        weights = pd.Series([1., 0.], index=['signal', 'offset'])
        return self.classes_[np.asarray(features.dot(weights) > 0.).astype(int)]


@dataclass(eq=False)
class DeclaredFeatureScore(NamedFeatureScore):
    output: object
    transform: object = None


@dataclass(eq=False, slots=True)
class SlottedFeatureScore(NamedFeatureScore):
    output: object
    transform: object = None

    def __reduce__(self):
        # BaseEstimator requires slotted estimators to supply their own pickle contract.
        return type(self), (self.output, self.transform), vars(self).copy()


@pytest.mark.parametrize('classifier', [NamedFeatureScore, DeclaredFeatureScore, SlottedFeatureScore])
@pytest.mark.parametrize('jobs', [1, 2])
def test_jointly_cloned_scalers_bind_output_settings(tmp_path, jobs, classifier):
    pytest.importorskip('pandas')
    X = np.column_stack((np.zeros(32), np.tile([-3., -1., 1., 3.], 8)))
    y = (X[:, 1] > 0.).astype(int)
    a, b = np.arange(16), np.arange(16, 32)
    folds = [(a, b), (b, a)]
    template = Pipeline([('model', DummyClassifier(random_state=1))])
    tree = DecisionTreeClassifier(max_depth=1, random_state=3)
    if classifier is NamedFeatureScore:
        reference = FrozenEstimator(tree.fit([[0., 1.], [0., 3.]], [0, 1]))
    else:
        reference = Pipeline([('threshold', Binarizer(threshold=2.)), ('tree', tree)])
    assert clone(reference).fit(X[a], y[a]).score(X[b], y[b]) == .75
    for step, shared in enumerate((False, True, True)):
        output = StandardScaler(with_mean=False, with_std=False).set_output(transform='default')
        model = classifier(output, copy(output) if shared else deepcopy(output))
        direct = clone(model).fit(X[a], y[a]).score(X[b], y[b])
        assert direct == (1. if shared else .5)
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, jobs=jobs, resume=step > 0,
                                       error_policy='raise', reuse_equivalent_folds=False) as cv:
            outcome = cv.search({'model': [model, reference]})
        assert outcome.cv_results_['mean_test_score'].tolist() == [direct, .75]
        assert outcome.best_index_ == (0 if shared else 1)
        assert outcome.checkpoint_summary_['reused_folds'] == 2 * step


if __name__ == '__main__':
    _check_stock_routing_history(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == 'resume')
