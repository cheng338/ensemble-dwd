"""Adaptive replay qualifies the choices obtained from a caller's iterable."""
from copy import deepcopy

import numpy as np
import pytest
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import _scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from test_final_thread_preflight import Workflow, adaptive_search, cv_checkpoint, new_run_directory
from test_guarded_final_workflow import MetadataObserver
from test_phase_threads import PhaseSurface


@pytest.mark.parametrize('frozen', [True, False])
def test_completed_replay_binds_nested_scorer_for_iterator_choice(tmp_path, monkeypatch, frozen):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.pipeline = Pipeline([
        ('transform', 'passthrough'),
        ('ensemble', GridSearchCV(PhaseSurface(), {'lambd': [1., 4.]}, cv=2,
                                  scoring='accuracy', error_score='raise')),
    ])
    prefix = 'ensemble__estimator__'
    workflow.config = adaptive_search.AdaptiveSearchConfig(prefix=prefix, refine=False, max_candidates=2)
    search = workflow.pipeline.named_steps['ensemble']
    if not frozen:
        workflow.pipeline.set_params(ensemble=PhaseSurface())

    def run(name='run', *, resume=False):
        scaler = StandardScaler(with_mean=False, with_std=False).fit(workflow.X)
        workflow.grid = {prefix + 'gamma': (1., 4.), prefix + 'lambd': range(4, 5),
                         'transform': iter([FrozenEstimator(scaler) if frozen else 'passthrough'])}
        if not frozen:
            workflow.grid['ensemble'] = iter([search])
        return workflow.run(name=name, resume=resume)

    original = run()
    assert original['selection']['parameters'][prefix + 'gamma'] == 4.
    assert original['completed']['held_out_accuracy'] == 1.
    assert run(resume=True)['resumed_completed']
    files = workflow.hashes()

    # Changing only the registered metric reverses the actual inner winner.
    changed = deepcopy(_scorer._SCORERS['accuracy'])
    changed._sign = -1
    monkeypatch.setitem(_scorer._SCORERS, 'accuracy', changed)
    current = run('current')
    assert current['selection']['parameters'][prefix + 'gamma'] == 1.
    assert current['completed']['held_out_accuracy'] == 0.
    with pytest.raises(cv_checkpoint.CheckpointError, match='Run identity changed'):
        run(resume=True)
    assert workflow.hashes() == files


@pytest.mark.parametrize('checkpointing', [True, False])
def test_numeric_choices_from_single_use_iterable(tmp_path, monkeypatch, checkpointing):
    class Choices:
        calls = 0

        def __iter__(self):
            self.calls += 1
            assert self.calls == 1
            return iter((1., 4.))

    workflow = Workflow(tmp_path, monkeypatch)
    choices = Choices()
    workflow.grid['ensemble__lambd'] = choices
    if not checkpointing:
        trained = StandardScaler(with_mean=False, with_std=False).fit(workflow.X)
        workflow.pipeline.set_params(transform=FrozenEstimator(trained))
    result = adaptive_search.run_adaptive_search(
        workflow.pipeline, workflow.grid, workflow.X, workflow.y, workflow.test_X, workflow.test_y,
        workflow.folds, new_run_directory(workflow.root / 'run'), config=workflow.config,
        checkpointing=checkpointing, reuse_equivalent_folds=False)
    assert choices.calls == 1
    assert result['selection']['parameters']['ensemble__lambd'] == 4.
    assert result['completed']['held_out_accuracy'] == 1.


@pytest.mark.parametrize('container', ['generator', 'object-array'])
def test_materialized_head_protects_metadata_before_parameter_inspection(tmp_path, monkeypatch, container):
    workflow = Workflow(tmp_path, monkeypatch)
    trained = StandardScaler().fit(workflow.X)
    head = FrozenEstimator(trained)
    choices = np.empty(1, dtype=object)
    choices[0] = head
    workflow.grid['transform'] = choices if container == 'object-array' else (value for value in choices)
    observer = MetadataObserver(trained.mean_[::-1])
    monkeypatch.setattr(MetadataObserver, 'inspections', [])
    monkeypatch.setattr(adaptive_search, 'check_parameter_transport',
                        lambda *_: pytest.fail('parameter inspection preceded metadata admission'))
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'provenance\.observer\.sample'):
        adaptive_search.run_adaptive_search(
            workflow.pipeline, workflow.grid, workflow.X, workflow.y, workflow.test_X, workflow.test_y,
            workflow.folds, new_run_directory(workflow.root / 'run'), config=workflow.config,
            settings={'observer': observer})
    assert not MetadataObserver.inspections
    assert not workflow.hashes()


def test_materialized_head_is_checked_before_axis_conversion(tmp_path, monkeypatch):
    class Axis(float):
        def __float__(self):
            pytest.fail('axis conversion preceded admission')

    workflow = Workflow(tmp_path, monkeypatch)
    workflow.grid.update(transform=iter([FrozenEstimator(StandardScaler().fit(workflow.X))]),
                         ensemble__gamma=[Axis(4.)])
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'estimator\.ensemble\.gamma'):
        workflow.run()
    assert not workflow.hashes()


@pytest.mark.parametrize('mapping', [True, False], ids=['custom-mapping', 'custom-choices'])
def test_visible_head_refuses_opaque_input_before_iteration(tmp_path, monkeypatch, mapping):
    class Grid(dict):
        def items(self):
            pytest.fail('grid iteration preceded admission')

    class Choices(list):
        def __iter__(self):
            pytest.fail('choice iteration preceded admission')

    workflow = Workflow(tmp_path, monkeypatch)
    workflow.pipeline.set_params(transform=FrozenEstimator(StandardScaler().fit(workflow.X)))
    if mapping:
        workflow.grid = Grid(workflow.grid)
    else:
        workflow.grid['ensemble__gamma'] = Choices([4.])
    with pytest.raises(cv_checkpoint.CheckpointError, match='plain parameter grid|explicit parameter choices'):
        workflow.run()
    assert not workflow.hashes()
