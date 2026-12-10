"""Mask-sensitive public searches, checkpoint admission and final-only replay."""
from collections import deque
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, KFold

from test_final_recovery import RecoveryFixture, event_counts
from test_final_thread_preflight import Workflow, adaptive_search, cv_checkpoint, new_run_directory
from search_support import checkpoint_data_fingerprint, own_held_out_data


class Sensor(ClassifierMixin, BaseEstimator):
    def __init__(self, channel=0, lambd=2., gamma=2.):
        self.channel = channel
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        reading = np.ma.filled(X[:, self.channel], -1.)
        cutoff = 4. * (abs(self.lambd - 2.) + abs(self.gamma - 2.))
        return (reading > cutoff).astype(int)


def sensor_data():
    values = np.tile([[-1, -1], [-1, -1], [1, 1], [1, -1],
                      [1, -1], [1, -1], [1, 1], [1, 1]], (4, 1))
    mask = np.zeros_like(values, dtype=bool)
    mask[:, 0] = np.tile([0, 0, 1, 1, 1, 1, 0, 0], 4)
    X = np.ma.array(values, mask=mask)
    y = (X[:, 0].filled(-1) > 0).astype(int)
    return X, y


def fresh_sensor(tmp_path, X, y, truth, jobs):
    grid = dict(lambd=[1., 2., 4.], gamma=[1., 2., 4.], channel=[0, 1])
    folds = list(KFold(2).split(X))
    folder = new_run_directory(tmp_path / 'fresh')
    result = adaptive_search.run_adaptive_search(
        Sensor(), grid, X, y, X[:16], truth, folds, folder, jobs=jobs,
        checkpointing=False, config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False),
        error_policy='raise')
    return result, grid, folds


@pytest.mark.parametrize('jobs', [1, 2])
def test_fresh_sensor_reads_true_mask_in_folds_and_held_out(tmp_path, jobs):
    X, y = sensor_data()
    result, grid, folds = fresh_sensor(tmp_path, X, y, y[:16], jobs)
    oracle = GridSearchCV(Sensor(), grid, cv=folds, scoring='accuracy',
                          n_jobs=1, error_score='raise').fit(X, y)
    stripped = GridSearchCV(Sensor(), grid, cv=folds, scoring='accuracy',
                            n_jobs=1, error_score='raise').fit(X.data, y)
    assert stripped.best_params_['channel'] == 1 and stripped.best_score_ == .875
    assert result['selection']['parameters'] == oracle.best_params_
    assert oracle.best_params_['channel'] == 0 and oracle.best_score_ == 1.
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(result['cv_results'][key], oracle.cv_results_[key])
    assert result['completed']['held_out_accuracy'] == oracle.score(X[:16], y[:16]) == 1.


def test_fresh_held_out_masked_labels_follow_normal_accuracy(tmp_path):
    X, y = sensor_data()
    truth = np.ma.array(y[:16], mask=False)
    truth.mask[1] = True
    try:
        expected = accuracy_score(truth, y[:16])
    except (TypeError, ValueError) as error:
        with pytest.raises(type(error)):
            fresh_sensor(tmp_path, X, y, truth, 1)
        assert not (tmp_path / 'fresh/completed.json').exists()
    else:
        result, _, _ = fresh_sensor(tmp_path, X, y, truth, 1)
        assert result['completed']['held_out_accuracy'] == expected


def test_multilabel_frame_storage_at_held_out_scoring():
    from test_checkpoint_pandas_feature_storage import InstrumentColumn

    label = np.arange(12) % 2
    truth = np.column_stack((label, 1 - label))
    X = truth.astype(float)
    frame = pd.DataFrame({'first': InstrumentColumn(label, fill_value=0),
                          'second': pd.arrays.SparseArray(1 - label, fill_value=0)})
    InstrumentColumn.reads.clear()
    with pytest.raises(ValueError, match='held-out labels.*custom pandas extension storage'):
        own_held_out_data(X, frame, checkpointing=True)
    assert InstrumentColumn.reads == []
    _, fresh = own_held_out_data(X, frame, checkpointing=False)
    assert accuracy_score(fresh, truth) == accuracy_score(frame, truth) == 1.
    _, prepared = own_held_out_data(X, pd.DataFrame(truth), checkpointing=True)
    np.testing.assert_array_equal(prepared, truth)


def test_checkpoint_refuses_before_new_work_or_replaying_completed_results(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.run()
    reports = workflow.hashes()
    counts = event_counts(workflow)
    for field in ('X', 'y', 'test_X', 'test_y'):
        plain = getattr(workflow, field)
        for active in (True, False):
            masked = np.ma.array(plain, mask=False)
            if active:
                masked.mask.flat[0] = True
            setattr(workflow, field, masked)
            with pytest.raises(ValueError, match='Masked .*checkpointing=False'):
                workflow.run(resume=True)
            assert workflow.hashes() == reports
        with pytest.raises(ValueError, match='Masked'):
            workflow.run(name=field)
        assert not (workflow.root / field / 'cv-checkpoints').exists()
        assert not (workflow.root / field / 'status.json').exists()
        setattr(workflow, field, plain)
    assert event_counts(workflow) == counts
    assert workflow.run(resume=True)['resumed_completed']


def test_direct_checkpoint_checks_masked_targets_and_nested_rows_before_entry(tmp_path):
    X, y = sensor_data()
    args = (tmp_path, Sensor())
    folds = list(KFold(2).split(X))
    for features, labels in ((X, y), (list(X), y), (X.data, np.ma.array(y))):
        with pytest.raises(ValueError, match='Masked'):
            cv_checkpoint.CheckpointedCV(*args, features, labels, folds)
        assert checkpoint_data_fingerprint(features, labels, required=False) is None
    assert not (tmp_path / 'cv-checkpoints').exists()
    prepared = X.filled(-1)
    session = cv_checkpoint.CheckpointedCV(*args, prepared, y, folds)
    np.testing.assert_array_equal(session.X, prepared)


def test_recovery_checks_each_input_before_fitting_and_on_completed_replay(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.interrupt_after_handoff()
    parent = RecoveryFixture(workflow)
    inputs = dict(X_train=workflow.X, y_train=workflow.y, X_test=workflow.test_X, y_test=workflow.test_y)
    for resume in (False, True):
        if resume:
            assert parent.recover()['completed']['held_out_accuracy'] == 1.
        reports = workflow.hashes()
        attempt = workflow.root / 'attempt'
        saved = {p: p.read_bytes() for p in attempt.rglob('*') if p.is_file()}
        counts = event_counts(workflow)
        for key, value in inputs.items():
            masked = np.ma.array(value, mask=False)
            masked.mask.flat[-1] = True
            with pytest.raises(ValueError, match='Masked .*dense checkpoint'):
                parent.recover(resume=resume, **{key: masked})
        assert workflow.hashes() == reports
        assert {p: p.read_bytes() for p in attempt.rglob('*') if p.is_file()} == saved
        assert event_counts(workflow) == counts
    assert parent.recover(resume=True)['resumed_completed']


def test_pandas_masked_storage_and_dense_nan_are_distinct(tmp_path):
    X, y = sensor_data()
    folds = list(KFold(2).split(X))

    def session(features, labels=y):
        return cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), features, labels, folds)

    # The pandas wrapper can report a masked scalar while np.asarray reads
    # the finite backing value. The native nullable array can do the same.
    for array in (pd.arrays.NumpyExtensionArray(X[:, 0]),
                  pd.arrays.NumpyExtensionArray(X[:, 0].astype('U2')),
                  pd.arrays.NumpyExtensionArray(X[:, 0].astype(object)),
                  pd.arrays.IntegerArray(X[:, 0], np.zeros(len(X), dtype=bool))):
        with pytest.raises(ValueError, match='Masked training labels'):
            session(X.data, array)
    for dtype in ('Int64', 'Float64', 'boolean'):
        labels = pd.Series(y, dtype=dtype)
        frame = pd.DataFrame({'reading': labels})
        np.testing.assert_array_equal(session(frame, labels).y, y)
        frame.iloc[0, 0] = pd.NA
        labels.iloc[0] = pd.NA
        with pytest.raises(ValueError, match='Masked features'):
            session(frame)
        with pytest.raises(ValueError, match='Masked training labels'):
            session(X.data, labels)
    # pandas already materializes a conventional NumPy mask as explicit NaN
    # on frame construction; these values match an explicitly prepared matrix.
    frame = pd.DataFrame(X, columns=['a', 'b'])
    np.testing.assert_array_equal(session(frame).X.to_numpy(), X.astype(float).filled(np.nan))


class SensorWindow(Sensor):
    def predict(self, X):
        return super().predict(np.ma.vstack(X))


def test_deque_sensor_oracle_selection_and_replay(tmp_path):
    X, y = sensor_data()
    window = deque(X, maxlen=len(X))
    held = deque(X[:16])
    grid = dict(channel=[0, 1], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    folds = list(KFold(2).split(X))
    oracle = GridSearchCV(SensorWindow(), grid, cv=folds, scoring='accuracy',
                          n_jobs=1, error_score='raise').fit(window, y)

    def run(train, test, name, *, guarded=True, resume=False):
        return adaptive_search.run_adaptive_search(
            SensorWindow(), grid, train, y, test, y[:16], folds,
            new_run_directory(tmp_path / name, resume=resume), jobs=1, resume=resume,
            checkpointing=guarded, config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False),
            error_policy='raise')

    fresh = run(window, held, 'fresh', guarded=False)
    assert fresh['selection']['parameters'] == oracle.best_params_
    assert oracle.best_params_['channel'] == 0 and oracle.best_score_ == 1.
    np.testing.assert_array_equal(fresh['cv_results']['mean_test_score'], oracle.cv_results_['mean_test_score'])
    assert fresh['completed']['held_out_accuracy'] == oracle.score(held, y[:16]) == 1.
    with pytest.raises(ValueError, match='Masked features'):
        run(window, X.data[:16], 'new')
    assert not (tmp_path / 'new/cv-checkpoints').exists()
    plain = run(X.data, X.data[:16], 'plain')
    assert plain['selection']['parameters']['channel'] == 1 and plain['selection']['mean_cv_accuracy'] == .875
    folder = tmp_path / 'plain'
    saved = {p: p.read_bytes() for p in folder.rglob('*.json')}
    for train, test in ((window, X.data[:16]), (X.data, held)):
        with pytest.raises(ValueError, match='Masked features'):
            run(train, test, 'plain', resume=True)
    assert {p: p.read_bytes() for p in folder.rglob('*.json')} == saved


class IndexedReadings:
    def __init__(self, values):
        self.values = values
        self.reads = []

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        assert index not in self.reads, 'read the same observation twice'
        self.reads.append(index)
        return value


class ReadingSequence(IndexedReadings, Sequence):
    pass


class ReadingList(list):
    def __iter__(self):
        return iter(self[:])


@pytest.mark.parametrize('rows', [IndexedReadings, ReadingSequence, ReadingList])
def test_checkpoint_checks_selected_nested_rows_and_reads_producers_once(tmp_path, rows):
    X, y = sensor_data()
    folds = list(KFold(2).split(X))
    plain = X.filled(-1)
    row_sources = [IndexedReadings(row.tolist()) for row in plain]
    source = rows(row_sources)
    labels = IndexedReadings(y.tolist())
    session = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), source, labels, folds)
    np.testing.assert_array_equal(session.X, plain)
    np.testing.assert_array_equal(session.y, y)
    assert labels.reads == list(range(len(y)))
    assert all(row.reads == [0, 1] for row in row_sources)
    if isinstance(source, IndexedReadings):
        assert source.reads == list(range(len(X)))
    masked_cell = np.ma.array(plain[0, 0], mask=False)
    nested = rows([deque([masked_cell, plain[0, 1]]), *plain[1:]])
    with pytest.raises(ValueError, match='Masked features'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), nested, y, folds)
    cyclic = []
    cyclic.append(cyclic)
    assert checkpoint_data_fingerprint(rows([cyclic]), [0], required=False) is None


class ProjectedReadings(IndexedReadings):
    def __init__(self, projection, *, interface=False):
        super().__init__(projection)
        self.interface = interface
        self.bound = []

    def __getattr__(self, name):
        protocol = '__array_interface__' if self.interface else '__array__'
        if name != protocol:
            raise AttributeError(name)
        self.bound.append(name)
        assert self.bound == [name], 'looked up the projection twice'
        return self.values.__array_interface__ if self.interface else lambda dtype=None, copy=None: self.values

    def __iter__(self):
        raise AssertionError('an array provider was iterated')


def test_checkpoint_uses_explicit_dense_or_masked_projection_once(tmp_path):
    X, y = sensor_data()
    folds = list(KFold(2).split(X))
    dense = X.filled(-1)
    for interface in (False, True):
        provider = ProjectedReadings(dense, interface=interface)
        result = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), provider, y, folds)
        np.testing.assert_array_equal(result.X, dense)
        assert len(provider.bound) == 1
    nested = [ProjectedReadings(row) for row in dense]
    result = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), nested, y, folds)
    np.testing.assert_array_equal(result.X, dense)
    assert all(row.bound == ['__array__'] for row in nested)
    for supplied in (ProjectedReadings(X), [ProjectedReadings(X[0]), *dense[1:]]):
        with pytest.raises(ValueError, match='Masked features'):
            cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), supplied, y, folds)

    class DeclinesBuffer(ProjectedReadings):
        def __buffer__(self, flags):
            raise BufferError('use array protocol')

    provider = DeclinesBuffer(dense)
    result = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), provider, y, folds)
    np.testing.assert_array_equal(result.X, dense)
    assert provider.bound == ['__array__']


def test_checkpoint_checks_custom_pandas_projection_and_preserves_names(tmp_path):
    X, y = sensor_data()
    folds = list(KFold(2).split(X))
    calls = []

    class Measurements(pd.DataFrame):
        def __array__(self, dtype=None, copy=None):
            calls.append('features')
            return values

    class Outcomes(pd.Series):
        def __array__(self, dtype=None, copy=None):
            calls.append('labels')
            return target

    frame = Measurements({'left': pd.array(y, dtype='Float64'), 'right': pd.array(y, dtype='Float64')})
    labels = Outcomes(pd.array(y, dtype='Int64'))
    values, target = X.filled(-1), y
    result = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, labels, folds)
    assert calls == ['features', 'labels']
    np.testing.assert_array_equal(result.X, values)
    np.testing.assert_array_equal(result.y, y)
    assert result.X.columns.tolist() == ['left', 'right']
    assert checkpoint_data_fingerprint(frame, labels) == checkpoint_data_fingerprint(result.X, result.y)
    assert calls == ['features', 'labels'] * 2
    frame.columns = ['other', 'right']
    assert checkpoint_data_fingerprint(frame, labels)['X'] != checkpoint_data_fingerprint(result.X, result.y)['X']
    target = np.ma.array(y, mask=False)
    with pytest.raises(ValueError, match='Masked training labels'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, labels, folds)
    values = X
    with pytest.raises(ValueError, match='Masked features'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, y, folds)
    dense = X.filled(-1)
    instance = pd.DataFrame(dense)
    calls.clear()

    def project(dtype=None, copy=None):
        calls.append('instance')
        return values

    instance.__dict__['__array__'] = project
    with pytest.raises(ValueError, match='Masked features'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), instance, y, folds)
    values = dense
    np.testing.assert_array_equal(cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), instance, y, folds).X, dense)
    assert calls == ['instance'] * 2


class ValidityTable:
    def __init__(self, values, validity):
        self.values = values
        self.validity = validity
        self.shape = values.shape
        self.lookups = 0

    def __len__(self):
        return len(self.values)

    @property
    def __array_interface__(self):
        self.lookups += 1
        return {**self.values.__array_interface__, 'mask': self.validity}

    def __getitem__(self, rows):
        # Acquisition software exposes True for valid measurements.
        valid = self.__array_interface__['mask']
        return np.ma.array(self.values, mask=False if valid is None else ~valid)[rows]


def test_array_interface_validity_map_in_sensor_selection_and_completed_replay(tmp_path):
    X, y = sensor_data()
    valid = ~np.ma.getmaskarray(X)
    train = ValidityTable(X.data, valid)
    held = ValidityTable(X.data[:16], valid[:16])
    grid = dict(channel=[0, 1], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    folds = list(KFold(2).split(X))
    oracle = GridSearchCV(Sensor(), grid, cv=folds, scoring='accuracy', error_score='raise').fit(train, y)

    def run(features, test, name, *, checkpointing=True, resume=False):
        return adaptive_search.run_adaptive_search(
            Sensor(), grid, features, y, test, y[:16], folds,
            new_run_directory(tmp_path / name, resume=resume), checkpointing=checkpointing, resume=resume,
            config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False), error_policy='raise')

    fresh = run(train, held, 'fresh', checkpointing=False)
    assert oracle.best_params_['channel'] == 0 and oracle.best_score_ == 1.
    assert fresh['selection']['parameters'] == oracle.best_params_
    np.testing.assert_array_equal(fresh['cv_results']['mean_test_score'], oracle.cv_results_['mean_test_score'])
    assert fresh['completed']['held_out_accuracy'] == oracle.score(held, y[:16]) == 1.
    with pytest.raises(ValueError, match='Masked features'):
        run(train, X.data[:16], 'new')
    assert not (tmp_path / 'new/cv-checkpoints').exists()

    plain = run(ValidityTable(X.data, None), ValidityTable(X.data[:16], None), 'completed')
    assert plain['selection']['parameters']['channel'] == 1 and plain['selection']['mean_cv_accuracy'] == .875
    folder = tmp_path / 'completed'
    saved = {p: p.read_bytes() for p in folder.rglob('*.json')}
    for features, test in ((train, X.data[:16]), (X.data, held)):
        with pytest.raises(ValueError, match='Masked features'):
            run(features, test, 'completed', resume=True)
    assert {p: p.read_bytes() for p in folder.rglob('*.json')} == saved


def test_only_selected_interface_is_checked_and_its_dictionary_is_bound_once(tmp_path):
    X, y = sensor_data()
    folds = list(KFold(2).split(X))
    for validity in (np.array(True), np.array(False), ~X.mask):
        source = ValidityTable(X.data, validity)
        with pytest.raises(ValueError, match='Masked features'):
            cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), source, y, folds)
        assert source.lookups == 1
    row = ValidityTable(X.data[0], np.array(True))
    with pytest.raises(ValueError, match='Masked features'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), [row, *X.data[1:]], y, folds)
    assert row.lookups == 1
    labels = ValidityTable(y, np.ones(len(y), dtype=bool))
    with pytest.raises(ValueError, match='Masked training labels'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), X.data, labels, folds)
    assert labels.lookups == 1

    class StructFirst(ValidityTable):
        @property
        def __array_struct__(self):
            return self.values.__array_struct__

    class NativeBuffer(np.ndarray):
        @property
        def __array_interface__(self):
            raise AssertionError('inspected an unused interface')

    struct = StructFirst(X.data, ~X.mask)
    for source in (struct, X.data.view(NativeBuffer)):
        store = cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), source, y, folds)
        np.testing.assert_array_equal(store.X, X.data)
    assert struct.lookups == 0

    class Measurements(pd.DataFrame):
        @property
        def __array_interface__(self):
            return projected.__array_interface__

    frame = Measurements(X.data, columns=['a', 'b'])
    projected = ValidityTable(X.data, ~X.mask)
    with pytest.raises(ValueError, match='Masked features'):
        cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), frame, y, folds)
    assert projected.lookups == 1


class CategoryReadout(Sensor):
    def predict(self, X):
        column = X['sensor']
        # A recorded NaN marks an over-range reading. Missing readings use
        # the channel's fallback according to the pandas validity indicator.
        reading = np.nan_to_num(X[['sensor']].to_numpy()[:, 0], nan=1.)
        reading[column.isna()] = 1. if self.channel else -1.
        cutoff = 4. * (abs(self.lambd - 2.) + abs(self.gamma - 2.))
        return (reading > cutoff).astype(int)


def test_categorical_missing_code_and_observed_nan_in_public_search(tmp_path):
    levels = pd.Index(pd.arrays.FloatingArray(np.array([np.nan, -1., 1.]), np.zeros(3, dtype=bool)))
    codes = np.tile([0, 0, 0, -1, 1, 1, 2, 2], 4)
    column = pd.Categorical.from_codes(codes, categories=levels)
    table = pd.DataFrame({'sensor': column})
    dense = pd.DataFrame(table.to_numpy(), columns=table.columns)
    y = np.isin(codes, [0, 2]).astype(int)
    np.testing.assert_array_equal(table['sensor'].isna(), codes == -1)
    np.testing.assert_array_equal(dense['sensor'].isna(), codes <= 0)
    grid = dict(channel=[0, 1], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    folds = list(KFold(2).split(table))
    oracle = GridSearchCV(CategoryReadout(), grid, cv=folds, scoring='accuracy', error_score='raise').fit(table, y)

    def run(train, held, name, **kwargs):
        folder = new_run_directory(tmp_path / name, resume=kwargs.get('resume', False))
        return adaptive_search.run_adaptive_search(
            CategoryReadout(), grid, train, y, held, y[:16], folds, folder,
            config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False), error_policy='raise', **kwargs)

    fresh = run(table, table.iloc[:16], 'fresh', checkpointing=False)
    assert fresh['selection']['parameters'] == oracle.best_params_
    assert oracle.best_params_['channel'] == 0 and oracle.best_score_ == 1.
    np.testing.assert_array_equal(fresh['cv_results']['mean_test_score'], oracle.cv_results_['mean_test_score'])
    assert fresh['completed']['held_out_accuracy'] == 1.
    prepared = run(dense, dense.iloc[:16], 'prepared')
    assert prepared['selection']['parameters']['channel'] == 1
    assert prepared['selection']['mean_cv_accuracy'] == prepared['completed']['held_out_accuracy'] == .875
    with pytest.raises(ValueError, match='Masked features'):
        run(table, dense.iloc[:16], 'new')
    assert not (tmp_path / 'new/cv-checkpoints').exists()
    folder = tmp_path / 'prepared'
    receipts = {p: p.read_bytes() for p in folder.rglob('*.json')}
    for train, held in ((table, dense.iloc[:16]), (dense, table.iloc[:16])):
        with pytest.raises(ValueError, match='Masked features'):
            run(train, held, 'prepared', resume=True)
    assert {p: p.read_bytes() for p in folder.rglob('*.json')} == receipts


def test_categorical_numeric_labels_and_temporal_observation_domain(tmp_path):
    X = np.arange(8).reshape(-1, 1)
    codes = np.tile([0, 1, -1, 0], 2)
    folds = list(KFold(2).split(X))
    labels = pd.Categorical.from_codes(codes, categories=[3., 7.])
    for target in (labels, pd.Series(labels), pd.CategoricalIndex(labels)):
        with pytest.raises(ValueError, match='Masked training labels'):
            cv_checkpoint.CheckpointedCV(tmp_path, Sensor(), X, target, folds)
        with pytest.raises(ValueError, match='Masked held-out labels'):
            own_held_out_data(X, target, checkpointing=True)
    times = pd.Categorical.from_codes(codes, categories=pd.to_datetime(['2000-01-01', '2001-02-03']))
    _, observed = own_held_out_data(X, times, checkpointing=True)
    np.testing.assert_array_equal(observed, np.asarray(times))
    np.testing.assert_array_equal(np.isnat(observed), codes == -1)
