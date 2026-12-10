"""Checkpoint admission follows the adaptive controller executing this search."""
from pathlib import Path

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from path_support import extended_path
from runtime_test_support import synthetic_runtime
from test_selection_resume_process import saved_state


@pytest.fixture
def controller(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    # This public example adds the sibling script directory to sys.path.
    from examples import tune_mnist  # noqa: F401
    from examples import adaptive_search
    return adaptive_search


@pytest.fixture
def study(controller, tmp_path, monkeypatch):
    import cv_checkpoint
    from search_support import new_run_directory
    from test_adaptive_resume import InterruptibleSurface

    def runtime(**kwargs):
        # Keep the real source/selection check at each runtime boundary.
        cv_checkpoint._selection_source()
        return synthetic_runtime()

    monkeypatch.setattr(cv_checkpoint, 'runtime_fingerprint', runtime)
    for name, value in (('attempts', []), ('predictions', []), ('fail_at', None),
                        ('fail_final', False), ('on_first_fit', None)):
        monkeypatch.setattr(InterruptibleSurface, name, value)
    directory = Path(extended_path(tmp_path)) / 'run'
    new_run_directory(directory)
    ids = np.arange(12)
    X = np.column_stack((ids, ids % 2))
    held = np.column_stack((ids[:4] + 100, ids[:4] % 2))
    folds = [(ids[:6], ids[6:]), (ids[6:], ids[:6])]
    model = Pipeline([('ensemble', InterruptibleSurface())])
    grid = {'ensemble__lambd': [1., 4., 16.], 'ensemble__gamma': [1., 4., 16.]}

    def run(**options):
        return controller.run_adaptive_search(
            model, grid, X, X[:, 1], held, held[:, 1], folds, directory,
            config=controller.AdaptiveSearchConfig(refine=False, max_candidates=9), **options)

    return run, directory, InterruptibleSurface


@pytest.mark.parametrize('name', [
    'fully_valid_candidate_mask', 'ranked_valid_indices', 'score_value',
    'exact_accuracy_available', 'score_token', 'token_value', 'comparable_tokens',
    'equal_score_tokens', 'score_within_tolerance', 'score_nonimproving',
])
def test_active_alias_refused_before_first_fit_or_record(controller, study, monkeypatch, name):
    run, directory, surface = study
    monkeypatch.setattr(controller, name, object())
    with pytest.raises(controller.CheckpointError, match='changed in memory'):
        run()
    assert surface.attempts == surface.predictions == []
    assert saved_state(directory) == {}


@pytest.mark.parametrize('interrupted', [False, True], ids=['completed', 'interrupted'])
def test_changed_controller_refuses_resume_and_restored_controller_reuses_work(
        controller, study, monkeypatch, interrupted):
    run, directory, surface = study
    if interrupted:
        surface.fail_at = 2
        with pytest.raises(KeyboardInterrupt, match='controlled interruption'):
            run()
        assert len(list((directory / 'cv-checkpoints/folds').glob('*.json'))) == 1
        surface.fail_at = None
    else:
        first = run()
        assert first['completed']['held_out_accuracy'] == 1.

    records = saved_state(directory)
    counts = len(surface.attempts), len(surface.predictions)
    with monkeypatch.context() as changed:
        changed.setattr(controller, 'ranked_valid_indices', object())
        with pytest.raises(controller.CheckpointError, match='changed in memory'):
            run(resume=True)
    assert saved_state(directory) == records
    assert (len(surface.attempts), len(surface.predictions)) == counts

    restored = run(resume=True)
    if interrupted:
        assert surface.attempts.count(surface.attempts[0]) == 1
        assert restored['completed']['held_out_accuracy'] == 1.
    else:
        assert restored['resumed_completed'] and restored['completed'] == first['completed']
        assert (len(surface.attempts), len(surface.predictions)) == counts


def test_fresh_opt_out_uses_active_controller(controller, study, monkeypatch):
    run, directory, _ = study
    rank = controller.ranked_valid_indices
    calls = []

    def observed_rank(results):
        calls.append(len(results['params']))
        return rank(results)

    monkeypatch.setattr(controller, 'ranked_valid_indices', observed_rank)
    result = run(checkpointing=False)
    assert 9 in calls and result['completed']['held_out_accuracy'] == 1.
    assert not (directory / 'cv-checkpoints').exists()


def test_nested_controller_scope_restores_its_caller_on_exception(controller):
    import cv_checkpoint

    outer = vars(controller).copy()
    with cv_checkpoint._adaptive_selection_scope(outer):
        outer['ranked_valid_indices'] = object()
        with pytest.raises(KeyboardInterrupt):
            with cv_checkpoint._adaptive_selection_scope(None):
                cv_checkpoint.check_selection_state()
                raise KeyboardInterrupt
        with pytest.raises(cv_checkpoint.CheckpointError, match='changed in memory'):
            cv_checkpoint.check_selection_state()
    cv_checkpoint.check_selection_state()


@pytest.mark.parametrize('boundary', ['first-fit', 'after-search'])
def test_midrun_rebinding_refuses_before_publishing_affected_evidence(
        controller, study, monkeypatch, boundary):
    run, directory, surface = study

    def rebind():
        monkeypatch.setattr(controller, 'fully_valid_candidate_mask', object())

    if boundary == 'first-fit':
        surface.on_first_fit = rebind
    else:
        search = controller.CheckpointedCV.search

        def finish_search(*args, **kwargs):
            result = search(*args, **kwargs)
            rebind()
            return result

        monkeypatch.setattr(controller.CheckpointedCV, 'search', finish_search)

    with pytest.raises(controller.CheckpointError, match='changed in memory'):
        run()
    receipts = list((directory / 'cv-checkpoints/folds').glob('*.json'))
    assert len(receipts) == (0 if boundary == 'first-fit' else 18)
    assert not (directory / 'coarse-cv.json').exists()
    assert not (directory / 'accumulated-cv.json').exists()
    assert not (directory / 'cv-checkpoints/artifacts/completed.json').exists()
