"""Preserve pandas feature values across search, scoring and replay."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC

from path_support import extended_path
from test_checkpoint_masked_inputs import Sensor
from test_final_recovery import RecoveryFixture, event_counts
from test_final_thread_preflight import Workflow, adaptive_search, new_run_directory


ORIGIN = 1_700_000_000_000_000_000


def saved_files(folder):
    return {path.relative_to(folder): path.read_bytes()
            for path in folder.rglob('*') if path.is_file()}


def test_mixed_frame_search_uses_original_codes_or_refuses_before_replay(tmp_path):
    rng = np.random.default_rng(1)
    modes = rng.integers(0, 6, 144, dtype=np.int64)
    margin = rng.normal(size=len(modes))
    signal = np.sin(1.6 * margin) + .72 * (-1) ** modes + .35 * rng.normal(size=len(modes))
    frame = pd.DataFrame({'code': ORIGIN + modes, 'margin': margin})
    y, truth = np.split(np.where(signal > 0, 'late', 'early'), [120])
    train, held = frame.iloc[:120], frame.iloc[120:]

    # Replacing six distinct instrument IDs by one exactly representable ID
    # leaves the entire dense projection (and formerly its fingerprint) equal.
    safe = frame.assign(code=np.full(len(frame), ORIGIN, dtype=np.int64))
    safe_train, safe_held = safe.iloc[:120], safe.iloc[120:]
    assert frame.dtypes.equals(safe.dtypes)
    for original, prepared in ((train, safe_train), (held, safe_held)):
        assert original['code'].nunique() > 1 and prepared['code'].nunique() == 1
        np.testing.assert_array_equal(original.to_numpy(), prepared.to_numpy())

    features = ColumnTransformer([
        ('code', OneHotEncoder(dtype='float64', handle_unknown='ignore', sparse_output=False), ['code']),
        ('margin', 'passthrough', ['margin']),
    ])
    model = Pipeline([('features', features), ('svc', SVC(random_state=63))])
    grid = {'svc__C': [.2, 1., 5.], 'svc__gamma': [.05, .2, 1., 5.]}
    folds = list(StratifiedKFold(3, shuffle=True, random_state=12).split(train, y))
    config = adaptive_search.AdaptiveSearchConfig(prefix='svc__', regularization='C', refine=False)
    root = Path(extended_path(tmp_path))

    def run(training, test, name, **options):
        folder = new_run_directory(root / name, resume=options.get('resume', False))
        return adaptive_search.run_adaptive_search(
            model, grid, training, y, test, truth, folds, folder, config=config,
            error_policy='raise', **options)

    def reference(training):
        return GridSearchCV(model, grid, cv=folds, scoring='accuracy', error_score='raise').fit(training, y)

    def check_result(result, oracle, test):
        assert result['selection']['parameters'] == oracle.best_params_
        assert result['selection']['mean_cv_accuracy'] == pytest.approx(oracle.best_score_)
        results = result['cv_results']
        indices = [oracle.cv_results_['params'].index(params) for params in results['params']]
        assert sorted(indices) == list(range(len(oracle.cv_results_['params'])))
        for fold in range(len(folds)):
            key = f'split{fold}_test_score'
            np.testing.assert_array_equal(results[key], oracle.cv_results_[key][indices])
        np.testing.assert_array_equal(result['model'].predict(test), oracle.predict(test))
        assert result['completed']['held_out_accuracy'] == oracle.score(test, truth)

    raw_oracle, safe_oracle = reference(train), reference(safe_train)
    assert raw_oracle.best_params_ != safe_oracle.best_params_
    assert raw_oracle.score(held, truth) > safe_oracle.score(safe_held, truth)
    check_result(run(train, held, 'fresh', checkpointing=False, jobs=2), raw_oracle, held)
    check_result(run(safe_train, safe_held, 'saved'), safe_oracle, safe_held)
    assert run(safe_train, safe_held, 'saved', resume=True)['resumed_completed']

    saved = saved_files(root / 'saved')
    for training, test, role in ((train, safe_held, 'training'), (safe_train, held, 'held')):
        with pytest.raises(ValueError, match='checkpointing=False'):
            run(training, test, role)
        assert not (root / role / 'cv-checkpoints').exists()
        with pytest.raises(ValueError, match='checkpointing=False'):
            run(training, test, 'saved', resume=True)
    assert saved_files(root / 'saved') == saved


def test_final_recovery_refuses_rounded_ids_before_fit_and_completed_replay(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)

    def prepare(X):
        return pd.DataFrame({'code': np.full(len(X), ORIGIN, dtype=np.int64),
                             'signal': X[:, 1].astype(float)})

    workflow.X, workflow.test_X = prepare(workflow.X), prepare(workflow.test_X)
    workflow.interrupt_after_handoff()
    parent = RecoveryFixture(workflow)
    attempt = workflow.root / 'attempt'
    for resume in (False, True):
        if resume:
            assert parent.recover()['completed']['held_out_accuracy'] == 1.
            assert parent.recover(resume=True)['resumed_completed']
        counts = event_counts(workflow)
        source = saved_files(parent.source)
        reports = saved_files(attempt)
        for name, original in (('X_train', workflow.X), ('X_test', workflow.test_X)):
            changed = original.assign(code=original['code'] + 1)
            assert (changed['code'] != original['code']).all()
            np.testing.assert_array_equal(original.to_numpy(), changed.to_numpy())
            with pytest.raises(ValueError, match='checkpointing=False'):
                parent.recover(resume=resume, **{name: changed})
        assert event_counts(workflow) == counts
        assert saved_files(parent.source) == source
        assert saved_files(attempt) == reports


class SparseSensor(Sensor):
    def predict(self, X):
        column = X.iloc[:, self.channel]
        readings = np.fromiter((column.iloc[i] for i in range(len(X))), dtype=float)
        cutoff = .25 + (self.lambd - 2.) ** 2 + (self.gamma - 2.) ** 2
        return (np.nan_to_num(readings, nan=.5) > cutoff).astype(int)


def test_sparse_integer_column_with_nan_fill_at_fit_and_replay(tmp_path):
    truth = np.tile([0, 1, 0, 1, 1, 0, 0, 1], 6)
    backup = truth.astype('int8')
    backup[::4] = 1 - backup[::4]
    readings = np.where(truth, np.nan, 0.)

    def measurements(subtype):
        primary = pd.arrays.SparseArray(readings.astype(object), dtype=pd.SparseDtype(subtype, np.nan))
        return pd.DataFrame({'primary': primary, 'backup': backup})

    lossy, lossless = measurements('int8'), measurements('float64')
    zeros = pd.DataFrame({'primary': np.zeros_like(backup), 'backup': backup})
    assert pd.isna(lossy['primary'].iloc[1])
    np.testing.assert_array_equal(lossless.to_numpy()[:, 0], readings)
    with np.errstate(invalid='ignore'):
        np.testing.assert_array_equal(lossy.to_numpy(), zeros.to_numpy())

    grid = dict(channel=[0, 1], gamma=[1., 2., 4.], lambd=[1., 2., 4.])
    y, held_truth = truth[:32], truth[32:]
    folds = list(StratifiedKFold(2, shuffle=True, random_state=61).split(y, y))
    oracle = GridSearchCV(SparseSensor(), grid, cv=folds, scoring='accuracy',
                          error_score='raise').fit(lossy.iloc[:32], y)
    assert oracle.best_params_['channel'] == 0 and oracle.score(lossy.iloc[32:], held_truth) == 1.
    root = Path(extended_path(tmp_path))

    def run(train, held, name, **options):
        folder = new_run_directory(root / name, resume=options.get('resume', False))
        return adaptive_search.run_adaptive_search(
            SparseSensor(), grid, train.iloc[:32], y, held.iloc[32:], held_truth, folds, folder,
            config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False),
            error_policy='raise', **options)

    fresh = run(lossy, lossy, 'fresh', checkpointing=False)
    preserved = run(lossless, lossless, 'preserved')
    for result in (fresh, preserved):
        assert result['selection']['parameters'] == oracle.best_params_
        assert result['completed']['held_out_accuracy'] == oracle.best_score_ == 1.
        for key in ('split0_test_score', 'split1_test_score'):
            np.testing.assert_array_equal(result['cv_results'][key], oracle.cv_results_[key])

    completed = run(zeros, zeros, 'saved')
    assert completed['selection']['parameters']['channel'] == 1
    assert completed['completed']['held_out_accuracy'] == .75
    saved = saved_files(root / 'saved')
    for train, held, role in ((lossy, zeros, 'training'), (zeros, lossy, 'held')):
        with pytest.raises(ValueError, match='checkpointing=False'):
            run(train, held, role)
        assert not (root / role / 'cv-checkpoints').exists()
        with pytest.raises(ValueError, match='checkpointing=False'):
            run(train, held, 'saved', resume=True)
    assert saved_files(root / 'saved') == saved
