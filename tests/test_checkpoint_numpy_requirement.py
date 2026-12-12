"""Saved folds require NumPy 2.1+, including replay and final-only recovery."""
import pickle

import numpy as np
import pytest

from test_final_thread_preflight import PhaseSurface, PhaseTransform, Workflow
from test_phase_threads import (adaptive_search, cv_checkpoint, new_run_directory,
                               tune_mnist, tune_mnist_multiclass, tune_mnist_svm)
from final_recovery import recover_final_fit


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(PhaseSurface, 'fits', [])
    monkeypatch.setattr(PhaseSurface, 'predictions', [])
    monkeypatch.setattr(PhaseSurface, 'fail_final', None)
    monkeypatch.setattr(PhaseTransform, 'fits', [])
    return Workflow(tmp_path, monkeypatch)


def run(study, folder, **options):
    return adaptive_search.run_adaptive_search(
        study.pipeline, study.grid, study.X, study.y, study.test_X, study.test_y,
        study.folds, folder, config=study.config, **options)


def contents(root):
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None
            for p in root.rglob('*')}


@pytest.mark.parametrize('version, accepted', [
    ('1.26.3', False), ('2.0.2+vendor', False), ('2.1.0rc1+vendor', False),
    ('2.1.0', True), ('2.1.0+vendor', True), ('2.1.0.post1', True), ('2.10.0', True),
])
def test_checkpoint_version_boundary(monkeypatch, version, accepted):
    monkeypatch.setattr(np, '__version__', version)
    if accepted:
        cv_checkpoint.require_checkpoint_numpy()
    else:
        with pytest.raises(cv_checkpoint.CheckpointError, match=r'NumPy.*2\.1') as rejected:
            cv_checkpoint.require_checkpoint_numpy()
        assert 'checkpointing=False' in str(rejected.value)


@pytest.mark.parametrize('options', [{}, {'checkpointing': True}], ids=['default', 'explicit'])
def test_old_numpy_refuses_new_adaptive_run_before_writes(study, monkeypatch, options):
    folder = new_run_directory(study.root / 'new')
    before = contents(folder)
    monkeypatch.setattr(np, '__version__', '2.0.2')
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'NumPy.*2\.1'):
        run(study, folder, **options)
    assert contents(folder) == before
    assert not PhaseTransform.fits and not PhaseSurface.fits and not PhaseSurface.predictions


def test_old_numpy_refuses_direct_session_and_worker_identity(tmp_path, monkeypatch):
    folder = tmp_path / 'absent'
    X = np.arange(8).reshape(-1, 1)
    y = np.arange(8) % 2
    a, b = np.arange(4), np.arange(4, 8)
    monkeypatch.setattr(np, '__version__', '1.26.3')
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'NumPy.*2\.1'):
        with cv_checkpoint.CheckpointedCV(folder, PhaseSurface(), X, y, [(a, b), (b, a)]):
            pytest.fail('opened a saved-fold session')
    assert not folder.exists()
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'NumPy.*2\.1'):
        cv_checkpoint.runtime_fingerprint(check_inventory=False)
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'NumPy.*2\.1'):
        cv_checkpoint._fit_fold(folder, 'identity', {}, 'owner', 'task', PhaseSurface(), {},
                                X, y, a, b, 0, 'raise', folder / 'failures')
    assert not folder.exists()


def test_restored_session_refuses_old_numpy_before_claiming_fresh_directory(study, monkeypatch):
    folder = new_run_directory(study.root / 'restored')
    before = contents(folder)
    monkeypatch.setattr(np, '__version__', '2.1.0')
    session = cv_checkpoint.CheckpointedCV(folder, study.pipeline, study.X, study.y, study.folds)
    payload = pickle.dumps(session)

    monkeypatch.setattr(np, '__version__', '2.0.0')
    restored = pickle.loads(payload)
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'NumPy.*2\.1'):
        with restored:
            pytest.fail('entered a restored session on unsupported NumPy')
    assert contents(folder) == before

    result = run(study, folder, checkpointing=False)
    assert result['completed']['held_out_accuracy'] == 1.
    assert not (folder / 'cv-checkpoints').exists()


@pytest.mark.parametrize('state', ['one-fold', 'handoff', 'completed'])
def test_old_numpy_leaves_existing_run_and_recovery_untouched(study, monkeypatch, state):
    try:
        cv_checkpoint.require_checkpoint_numpy()
    except cv_checkpoint.CheckpointError as error:
        pytest.skip(str(error))
    folder = study.root / 'run'
    folds = folder / 'cv-checkpoints' / 'folds'
    if state == 'one-fold':
        write = cv_checkpoint._write_receipt

        def stop_after_fold(path, payload):
            write(path, payload)
            if path.parent.name == 'folds':
                raise KeyboardInterrupt('first fold saved')

        with monkeypatch.context() as patch:
            patch.setattr(cv_checkpoint, '_write_receipt', stop_after_fold)
            with pytest.raises(KeyboardInterrupt, match='first fold saved'):
                study.run()
        assert len(list(folds.glob('*.json'))) == 1
    elif state == 'handoff':
        study.interrupt_after_handoff()
        assert (folder / 'cv-checkpoints' / 'finalization' / 'handoff.json').is_file()
    else:
        assert study.run()['completed']['held_out_accuracy'] == 1.

    before = contents(folder)
    counts = (len(PhaseSurface.fits), len(PhaseSurface.predictions))
    monkeypatch.setattr(np, '__version__', '2.0.2')
    with pytest.raises(cv_checkpoint.CheckpointError, match=r'NumPy.*2\.1'):
        study.run(resume=True)
    if state == 'handoff':
        attempt = study.root / 'recovery'
        with pytest.raises(cv_checkpoint.CheckpointError, match=r'NumPy.*2\.1'):
            recover_final_fit(study.pipeline, study.X, study.y, study.test_X,
                              study.test_y, folder, attempt, final_native_threads=1)
        assert not attempt.exists()
    assert (len(PhaseSurface.fits), len(PhaseSurface.predictions)) == counts
    assert contents(folder) == before


def test_old_numpy_explicit_fresh_run_refits_and_scores(study, monkeypatch):
    folder = new_run_directory(study.root / 'fresh')
    monkeypatch.setattr(np, '__version__', '1.26.3')
    result = run(study, folder, checkpointing=False)
    assert (study.cv_count, study.final_count, study.held_out_count) == (6, 1, 1)
    assert result['selection']['parameters'] == {'ensemble__gamma': 4., 'ensemble__lambd': 4.}
    assert result['completed']['held_out_accuracy'] == 1.
    assert not (folder / 'cv-checkpoints').exists()


@pytest.mark.parametrize('module', [tune_mnist, tune_mnist_svm, tune_mnist_multiclass],
                         ids=['binary', 'svm', 'multiclass'])
def test_old_numpy_cli_preview_and_run_before_loading_data(module, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(np, '__version__', '2.0.2')
    output = tmp_path / 'absent-output'
    arguments = ['--data', str(tmp_path / 'absent.npz'), '--output-dir', str(output)]
    module.main(arguments)
    assert 'Prepared only' in capsys.readouterr().out
    assert not output.exists()
    with pytest.raises((SystemExit, cv_checkpoint.CheckpointError)) as error:
        module.main([*arguments, '--run'])
    diagnostic = capsys.readouterr().err if isinstance(error.value, SystemExit) else str(error.value)
    assert 'NumPy' in diagnostic and '2.1' in diagnostic
    assert not output.exists()
