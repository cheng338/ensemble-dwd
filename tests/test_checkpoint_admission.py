"""Admission is structural, including before sklearn clones the first candidate."""
import copyreg
from collections import deque
from pathlib import Path
import sys
import weakref

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from joblib.externals.loky.backend import reduction as loky_reduction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from checkpoint_admission import check_fitted_frozen_policy, check_frozen_policy, check_guarded_cache_output
from cv_checkpoint import CheckpointError


class Offset(TransformerMixin, BaseEstimator):
    def __init__(self, offset=0.):
        self.offset = offset

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X + self.offset


class ReceivesHead(BaseEstimator):
    def __init__(self, head):
        self.head = head

    def get_params(self, deep=True):
        raise AssertionError('user hook ran before admission')


@pytest.fixture
def training():
    x = np.array([[-3.], [-2.], [2.], [3.]] * 3)
    return x, (x[:, 0] > 0.).astype(int)


@pytest.fixture
def head(training):
    return FrozenEstimator(LogisticRegression(random_state=42).fit(*training))


def test_disjoint_numeric_step_and_nested_stock_grid(training, head):
    pipe = Pipeline([('offset', Offset()), ('model', head)])
    grid = GridSearchCV(pipe, {'offset__offset': [0., 1.]}, cv=2)
    vote = VotingClassifier([('study', grid), ('reference', head)])
    check_frozen_policy(vote, {'study__param_grid': [{'offset__offset': [0.]}]})
    check_frozen_policy(vote.fit(*training))


def test_stock_calibrated_pipeline_after_fit(training, head):
    model = CalibratedClassifierCV(estimator=Pipeline([('model', head)]), cv=2, ensemble=False)
    check_frozen_policy(model.fit(*training))


def test_unknown_consumer_refuses_before_custom_get_params(head):
    with pytest.raises(CheckpointError, match='estimator.reader.head'):
        check_frozen_policy(Pipeline([('reader', ReceivesHead(head))]))


def test_frozen_free_custom_graph_skips_admission():
    check_frozen_policy(ReceivesHead(123), {'head': range(3)}, scoring=lambda *_: 1.)


def test_nested_substituted_score_and_setter_are_checked_before_hooks(head):
    search = GridSearchCV(Pipeline([('offset', Offset()), ('head', head)]), {}, cv=2)
    with pytest.raises(CheckpointError, match='scoring'):
        check_frozen_policy(search, {'scoring': [lambda *_: 1.]})
    with pytest.raises(CheckpointError, match='offset.offset'):
        check_frozen_policy(search, {'param_grid': [{'offset__offset': [head]}]})


def test_pretrained_array_view_and_active_callback_are_refused(head):
    pipe = Pipeline([('offset', Offset(head.estimator.coef_.ravel())), ('model', head)])
    with pytest.raises(CheckpointError, match='offset.offset'):
        check_frozen_policy(pipe)
    pipe.steps[0] = ('offset', Offset())
    pipe._skl_callbacks = [object()]
    with pytest.raises(CheckpointError, match='active callbacks'):
        check_frozen_policy(pipe)


def test_instance_predict_override_and_registered_parent_reducer(monkeypatch, head):
    pipe = Pipeline([('head', head)])
    pipe.predict = lambda *_: 0
    with pytest.raises(CheckpointError, match='estimator.predict'):
        check_frozen_policy(pipe)
    del pipe.predict
    monkeypatch.setitem(copyreg.dispatch_table, Pipeline, lambda *_: pytest.fail('reducer executed'))
    with pytest.raises(CheckpointError, match='registered serialization'):
        check_frozen_policy(pipe)


def test_cache_checks_newly_fitted_state_before_serialization(training, head):
    rows, _ = training
    check_guarded_cache_output((rows, Offset().fit(rows)), (head,), 'offset')
    fitted = Offset()
    fitted.learned_ = head.estimator.coef_
    with pytest.raises(CheckpointError, match="offset.*learned_"):
        check_guarded_cache_output((rows, fitted), (head,), 'offset')


def test_fitted_bare_referent_remains_protected(head):
    fitted = Offset()
    fitted.weights_ = head.estimator.coef_
    with pytest.raises(CheckpointError, match='weights_'):
        check_fitted_frozen_policy(Pipeline([('numeric', fitted)]), (head,))


def test_loky_parent_registration_rejected_before_reduction(monkeypatch, head):
    monkeypatch.setitem(loky_reduction._dispatch_table, Pipeline, lambda *_: pytest.fail('reducer ran'))
    with pytest.raises(CheckpointError, match='registered serialization'):
        check_frozen_policy(Pipeline([('model', head)]))


def test_subclass_storage_scanned_before_parameter_hooks(head):
    class WithState(list):
        __slots__ = ('source',)

    setting = WithState()
    setting.source = head
    with pytest.raises(CheckpointError, match='ReceivesHead'):
        check_frozen_policy(ReceivesHead(setting))


def test_late_bare_replacement_exposes_an_earlier_numeric_view():
    first = StandardScaler().fit([[1.], [2.]])
    second = StandardScaler().fit([[3.], [4.]])
    pipe = Pipeline([('numeric', Offset(second.mean_[::-1])), ('fixed', FrozenEstimator(first))])
    with pytest.raises(CheckpointError, match='numeric.offset'):
        check_frozen_policy(pipe, {'fixed__estimator': [second]})


def test_stock_class_method_override_refused_without_calling_it(monkeypatch, head):
    monkeypatch.setattr(Pipeline, 'predict', lambda *_: pytest.fail('prediction hook ran'))
    with pytest.raises(CheckpointError, match='estimator.predict'):
        check_frozen_policy(Pipeline([('model', head)]))


def test_data_only_method_capturing_a_weak_reference_is_refused(head):
    reference = weakref.ref(head.estimator.coef_)

    class LinkedOffset(Offset):
        def transform(self, X):
            return X + reference().sum()

    with pytest.raises(CheckpointError, match='numeric.transform'):
        check_frozen_policy(Pipeline([('numeric', LinkedOffset()), ('model', head)]))


def test_weak_reference_does_not_hide_frozen_parameter_from_preflight(head):
    with pytest.raises(CheckpointError, match='ReceivesHead'):
        check_frozen_policy(ReceivesHead(weakref.ref(head)))


def test_function_defaults_closures_and_slot_checked_as_declared_numeric_state(head):
    source = head.estimator.coef_
    window = deque([source.copy()], maxlen=1)

    class WithWindow(Offset):
        __slots__ = ('weights',)

        def transform(self, X, *, recent=window):
            return X + recent[0] + self.weights

        def latest(self):
            return window[0]

    numeric = WithWindow()
    numeric.weights = source.copy()
    pipe = Pipeline([('numeric', numeric), ('fixed', head)])
    check_frozen_policy(pipe)
    numeric.weights = source[::-1]
    with pytest.raises(CheckpointError, match='numeric.weights'):
        check_frozen_policy(pipe)
    numeric.weights = source.copy()
    window.append(source)
    with pytest.raises(CheckpointError, match='numeric.(transform|latest)'):
        check_frozen_policy(pipe)


def test_opaque_class_binding_requires_ordinary_cv_even_with_empty_instance_fields(head):
    class WithHistory(Offset):
        history = iter([head.estimator.coef_])

    pipe = Pipeline([('numeric', WithHistory()), ('fixed', head)])
    with pytest.raises(CheckpointError, match=r'numeric\.history.*ordinary cross-validation.*checkpointing=False'):
        check_frozen_policy(pipe)
    assert next(WithHistory.history) is head.estimator.coef_
