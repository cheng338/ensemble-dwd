"""Admission, completed replay and the held-out barrier on synthetic inputs."""
from collections import deque
import copyreg
from contextlib import contextmanager
from io import BytesIO
import json
import pickle

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from test_final_thread_preflight import Workflow, adaptive_search, cv_checkpoint, new_run_directory
from test_phase_threads import PhaseSurface
import final_recovery


def _stock_encoding(wrapper):
    return int, (1,)


class HeldOutCodec(ClassifierMixin, BaseEstimator):
    events = []

    def __init__(self, head, lambd=4., gamma=4.):
        self.head = head
        self.lambd = lambd
        self.gamma = gamma

    def get_params(self, deep=True):
        self.events.append('get_params')
        return super().get_params(deep=deep)

    def fit(self, X, y):
        self.events.append('fit')
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        self.events.append('predict')
        outcome = self.head.predict(X[:, 1:2])
        if X[0, 0] >= 100:
            encoded = BytesIO()
            writer = pickle.Pickler(encoded, protocol=5)
            writer.dispatch_table = {**copyreg.dispatch_table, FrozenEstimator: _stock_encoding}
            writer.dump(self.head)
            if type(pickle.loads(encoded.getvalue())) is not int:
                outcome = 1 - outcome
        return outcome if self.lambd == 4. else 1 - outcome


def held_out_codec(workflow):
    head = DecisionTreeClassifier(max_depth=1, random_state=42).fit(workflow.X[:, 1:2], workflow.y)
    reader = HeldOutCodec(FrozenEstimator(head)).fit(workflow.X, workflow.y)
    np.testing.assert_array_equal(reader.predict(workflow.test_X), workflow.test_y)
    HeldOutCodec.events.clear()
    return reader


def guarded_reference(workflow):
    scaler = StandardScaler(with_mean=False, with_std=False).fit(workflow.X)
    workflow.pipeline.set_params(transform=FrozenEstimator(scaler))


class LearnsFrozenHead(PhaseSurface):
    def fit(self, X, y):
        head = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X[:, 1:2], y)
        self.predictor_ = HeldOutCodec(FrozenEstimator(head))
        return super().fit(X, y)


@pytest.fixture(autouse=True)
def reset_counters(monkeypatch):
    monkeypatch.setattr(PhaseSurface, 'fits', [])
    monkeypatch.setattr(PhaseSurface, 'predictions', [])
    monkeypatch.setattr(HeldOutCodec, 'events', [])


def test_frozen_free_workflow_can_create_a_fitted_head(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.pipeline.set_params(ensemble=LearnsFrozenHead())
    result = workflow.run()
    assert result['completed']['held_out_accuracy'] == 1.
    assert type(result['model']['ensemble'].predictor_.head) is FrozenEstimator
    assert workflow.run(resume=True)['resumed_completed']
    assert workflow.held_out_count == 1


@pytest.mark.parametrize('resume', [False, True])
def test_adaptive_guards_held_out_only_grid_before_hook_or_receipt(tmp_path, monkeypatch, resume):
    workflow = Workflow(tmp_path, monkeypatch)
    guarded_reference(workflow)
    if resume:
        result = workflow.run()
        assert result['completed']['held_out_accuracy'] == 1.
        assert workflow.held_out_count == 1
        assert workflow.run(resume=True)['resumed_completed']
        assert workflow.held_out_count == 1
    counts = workflow.cv_count, workflow.final_count, workflow.held_out_count
    records = workflow.hashes()
    workflow.grid['ensemble'] = [held_out_codec(workflow)]
    with pytest.raises(cv_checkpoint.CheckpointError, match='ensemble'):
        workflow.run(resume=resume)
    assert HeldOutCodec.events == []
    assert (workflow.cv_count, workflow.final_count, workflow.held_out_count) == counts
    assert workflow.hashes() == records


def test_final_only_guards_before_clone_and_preserves_one_prediction(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    guarded_reference(workflow)
    workflow.interrupt_after_handoff()
    source, attempt = workflow.root / 'run', workflow.root / 'attempt'
    records = workflow.hashes()
    folds = workflow.cv_count
    finalization = source / 'cv-checkpoints/finalization'
    handoff = json.loads((finalization / 'handoff.json').read_bytes())['payload']
    assert handoff['sources']['frozen_admission_sha256']
    selected = clone(workflow.pipeline).set_params(ensemble__lambd=4., ensemble__gamma=4.)
    options = (workflow.X, workflow.y, workflow.test_X, workflow.test_y, source, attempt)
    trial = clone(selected)
    trial.set_params(ensemble=held_out_codec(workflow))
    with pytest.raises(cv_checkpoint.CheckpointError, match='ensemble'):
        final_recovery.recover_final_fit(trial, *options, final_native_threads=1)
    assert HeldOutCodec.events == []
    assert not attempt.exists()
    assert not (finalization / 'scoring-started.json').exists()
    assert workflow.hashes() == records
    result = final_recovery.recover_final_fit(selected, *options, final_native_threads=1)
    assert result['completed']['held_out_accuracy'] == 1.
    assert result['completed']['cv_fits_performed'] == 0
    assert workflow.cv_count == folds and workflow.final_count == workflow.held_out_count == 1
    assert final_recovery.recover_final_fit(selected, *options, final_native_threads=1,
                                            resume=True)['resumed_completed']
    assert workflow.cv_count == folds and workflow.final_count == workflow.held_out_count == 1


@pytest.mark.parametrize('recovery', [False, True])
def test_actual_fitted_alias_refused_before_held_out_reservation(tmp_path, monkeypatch, recovery):
    workflow = Workflow(tmp_path, monkeypatch)
    frozen = FrozenEstimator(StandardScaler(with_mean=False).fit(workflow.X))
    workflow.pipeline.set_params(transform=frozen)
    source = workflow.root / 'run'
    if recovery:
        workflow.interrupt_after_handoff()
        selected = clone(workflow.pipeline).set_params(ensemble__lambd=4., ensemble__gamma=4.)
        target = final_recovery.phase_threads

        def run():
            return final_recovery.recover_final_fit(selected, workflow.X, workflow.y,
                workflow.test_X, workflow.test_y, source, workflow.root / 'attempt', final_native_threads=1)
    else:
        target = adaptive_search
        run = workflow.run
    actual = target.final_fit_threads

    @contextmanager
    def fitted_alias(value, model, receipt, **kwargs):
        with actual(value, model, receipt, **kwargs) as budget:
            yield budget
        # Exercise the fitted-output boundary independently of admission. Only
        # a view of the private predictor's variance survives on the final graph.
        model['ensemble'].observed_ = model['transform'].estimator.var_[::-1]
        model['transform'].set_params(estimator=StandardScaler().fit(workflow.X))
        model.set_params(transform='passthrough')

    monkeypatch.setattr(target, 'final_fit_threads', fitted_alias)
    with pytest.raises(cv_checkpoint.CheckpointError, match='observed_'):
        run()
    assert workflow.final_count == 1 and workflow.held_out_count == 0
    assert not (source / 'cv-checkpoints/finalization/scoring-started.json').exists()
    assert not ((workflow.root / 'attempt' if recovery else source) / 'completed.json').exists()


class MetadataObserver(BaseEstimator):
    inspections = []

    def __init__(self, sample):
        self.sample = sample

    def get_params(self, deep=True):
        self.inspections.append(type(self.sample))
        return super().get_params(deep=deep)


@pytest.mark.parametrize('storage', ['masked-data', 'masked-mask', 'subclass'])
def test_provenance_array_storage_checked_before_get_params(tmp_path, monkeypatch, storage):
    workflow = Workflow(tmp_path, monkeypatch)
    fitted = StandardScaler().fit(workflow.X)
    if storage == 'masked-data':
        sample = np.ma.array(fitted.mean_[::-1], mask=False, copy=False)
    elif storage == 'masked-mask':
        mask = fitted.mean_.view(np.bool_)[::-1]
        sample = np.ma.array(np.zeros(mask.shape), mask=mask, copy=False)
        assert np.shares_memory(sample.mask, fitted.mean_)
    else:
        class NamedArray(np.ndarray):
            pass

        sample = fitted.mean_.view(NamedArray)
    if storage != 'masked-mask':
        assert np.shares_memory(sample, fitted.mean_)
    monkeypatch.setattr(MetadataObserver, 'inspections', [])
    with pytest.raises(cv_checkpoint.CheckpointError, match='provenance.observer.sample'):
        cv_checkpoint.CheckpointedCV(workflow.root / 'run', FrozenEstimator(fitted),
            workflow.X, workflow.y, workflow.folds, provenance={'observer': MetadataObserver(sample)})
    assert not MetadataObserver.inspections and not workflow.hashes()


class WindowCalibration(TransformerMixin, BaseEstimator):
    def __init__(self, held_out=False, lambd=4., gamma=4.):
        self.held_out = held_out
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        self.visits.append(len(X))
        if not self.held_out:
            self.window[0][:] = -1.
        elif X[0, 0] >= 100:
            self.window[0][:] = [1, 0]
        rows = X[:, 1:2] - .5
        return rows if self.lambd == 4. else -rows


@pytest.mark.parametrize('held_out', [False, True], ids=['ranking', 'held-out-only'])
def test_class_deque_refused_before_transforms_and_completed_replay(tmp_path, monkeypatch, held_out):
    workflow = Workflow(tmp_path, monkeypatch)
    fixed = LogisticRegression(fit_intercept=False, random_state=42).fit(workflow.X[:, 1:2] - .5, workflow.y)
    weights = fixed.classes_ if held_out else fixed.coef_
    original = weights.copy()
    window = deque([weights], maxlen=1)
    visits = []
    monkeypatch.setattr(WindowCalibration, 'window', window, raising=False)
    monkeypatch.setattr(WindowCalibration, 'visits', visits, raising=False)
    workflow.pipeline = Pipeline([('ensemble', WindowCalibration(held_out)),
                                  ('fixed', FrozenEstimator(fixed))])
    ordinary = GridSearchCV(workflow.pipeline, workflow.grid, cv=workflow.folds,
                            scoring='accuracy', error_score='raise').fit(workflow.X, workflow.y)
    np.testing.assert_array_equal(ordinary.cv_results_['mean_test_score'], [0, 1] if held_out else [1, 0])
    assert ordinary.best_params_['ensemble__lambd'] == (4. if held_out else 1.)
    if held_out:
        np.testing.assert_array_equal(ordinary.predict(workflow.test_X), 1 - workflow.test_y)
        assert visits.count(len(workflow.test_X)) == 1
    weights[:] = original
    visits.clear()
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'estimator\.ensemble\.window'):
        workflow.run(name='cold')
    assert not visits and not (workflow.root / 'cold' / 'cv-checkpoints').exists()
    # The identical numeric step with an independently owned buffer is supported.
    window.append(original.copy())
    assert workflow.run()['completed']['held_out_accuracy'] == 1.
    assert visits.count(len(workflow.test_X)) == 1
    count = len(visits)
    assert workflow.run(resume=True)['resumed_completed']
    assert len(visits) == count
    files = workflow.hashes()
    window.append(weights)
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'estimator\.ensemble\.window'):
        workflow.run(resume=True)
    np.testing.assert_array_equal(weights, original)
    assert len(visits) == count and workflow.hashes() == files


@pytest.mark.parametrize('when', ['construction', 'entry', 'adaptive-grid', 'adaptive-bare'])
def test_provenance_cannot_observe_pretrained_alias_before_admission(tmp_path, monkeypatch, when):
    workflow = Workflow(tmp_path, monkeypatch)
    trained = StandardScaler().fit(workflow.X)
    head = FrozenEstimator(trained)
    metadata = {}
    observer = MetadataObserver(trained.mean_[::-1])
    monkeypatch.setattr(MetadataObserver, 'inspections', [])
    if when.startswith('adaptive'):
        # The observer has a bare buffer view of a grid choice. A setter can
        # supply the trained model separately from its configured wrapper.
        if when == 'adaptive-grid':
            workflow.grid['transform'] = [head]
        else:
            workflow.pipeline.set_params(transform=FrozenEstimator(StandardScaler().fit(workflow.X + 4.)))
            workflow.grid['transform__estimator'] = [trained]
        def reached_transport(*args):
            pytest.fail('Reached application parameter inspection with a pretrained metadata alias')

        monkeypatch.setattr(adaptive_search, 'check_parameter_transport', reached_transport)
        with pytest.raises(cv_checkpoint.CheckpointError, match=r'provenance\.observer'):
            adaptive_search.run_adaptive_search(
                workflow.pipeline, workflow.grid, workflow.X, workflow.y, workflow.test_X,
                workflow.test_y, workflow.folds, new_run_directory(workflow.root / 'run'),
                config=workflow.config, settings={'observer': observer})
    else:
        workflow.pipeline.set_params(transform=head)
        if when == 'construction':
            metadata['observer'] = observer
        with pytest.raises(cv_checkpoint.CheckpointError, match='provenance.observer'):
            cv = cv_checkpoint.CheckpointedCV(workflow.root / 'run', workflow.pipeline, workflow.X,
                                              workflow.y, workflow.folds, provenance=metadata)
            metadata['observer'] = observer
            with cv:
                pytest.fail('Entered the session with a pretrained metadata alias')
    assert not MetadataObserver.inspections
    assert not workflow.hashes()


def test_independent_numeric_provenance_retains_its_parameter_hook(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    trained = StandardScaler().fit(workflow.X)
    workflow.pipeline.set_params(transform=FrozenEstimator(trained))
    observer = MetadataObserver(trained.mean_.copy())
    monkeypatch.setattr(MetadataObserver, 'inspections', [])
    with cv_checkpoint.CheckpointedCV(workflow.root / 'run', workflow.pipeline, workflow.X,
                                      workflow.y, workflow.folds, provenance={'observer': observer}) as cv:
        assert cv.identity['frozen_policy'] == 'guarded-v1'
    assert MetadataObserver.inspections
