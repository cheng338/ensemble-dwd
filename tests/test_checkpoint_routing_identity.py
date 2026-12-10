"""Checkpointed CV binds estimator settings before and after worker transport."""
import copyreg
from copy import copy, deepcopy
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from runtime_test_support import synthetic_runtime

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
import cv_checkpoint as checkpoint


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


def bag(request):
    tree = DecisionTreeClassifier(random_state=2, min_samples_leaf=2)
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


@pytest.mark.parametrize('jobs', [1, 2])
def test_jointly_cloned_scalers_bind_output_settings(tmp_path, jobs):
    pytest.importorskip('pandas')
    X = np.column_stack((np.zeros(32), np.tile([-3., -1., 1., 3.], 8)))
    y = (X[:, 1] > 0.).astype(int)
    a, b = np.arange(16), np.arange(16, 32)
    folds = [(a, b), (b, a)]
    template = Pipeline([('model', DummyClassifier(random_state=1))])
    reference = FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=3)
                                .fit([[0., 1.], [0., 3.]], [0, 1]))
    for step, shared in enumerate((False, True, True)):
        output = StandardScaler(with_mean=False, with_std=False).set_output(transform='default')
        model = NamedFeatureScore(output, copy(output) if shared else deepcopy(output))
        direct = clone(model).fit(X[a], y[a]).score(X[b], y[b])
        assert direct == (1. if shared else .5)
        with checkpoint.CheckpointedCV(tmp_path, template, X, y, folds, jobs=jobs, resume=step > 0,
                                       error_policy='raise', reuse_equivalent_folds=False) as cv:
            outcome = cv.search({'model': [model, reference]})
        assert outcome.cv_results_['mean_test_score'].tolist() == [direct, .75]
        assert outcome.best_index_ == (0 if shared else 1)
        assert outcome.checkpoint_summary_['reused_folds'] == 2 * step
