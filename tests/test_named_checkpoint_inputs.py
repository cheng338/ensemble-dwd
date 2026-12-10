"""Named dense feature matrices at the example CV and held-out boundaries."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn import config_context
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from test_final_thread_preflight import PhaseSurface, Workflow, cv_checkpoint
from search_support import (checkpoint_data_fingerprint as data_fingerprint, normalize_plain_frame,
                            report_json_dumps, report_json_loads)


@pytest.mark.skipif(np.dtype(np.longdouble).itemsize != 16 or np.finfo(np.longdouble).nmant != 63
                    or not np.little_endian, reason='requires padded little-endian x87 storage')
@pytest.mark.parametrize('code', ['<g', '>g', '<G', '>G'])
def test_x87_checkpoint_data_preserve_value_bits_and_initialize_padding(code):
    from final_recovery import _own_data

    dtype = np.dtype(code)
    padding = slice(10, 16) if dtype.isnative else slice(0, 6)
    value_bytes = slice(0, 10) if dtype.isnative else slice(6, 16)
    parts = np.array([0., -0., np.nextafter(np.longdouble(1), np.longdouble(2)), np.nan], dtype='g')
    X = np.empty((2, 2), dtype=dtype, order='F')
    X.real[:] = parts.reshape(2, 2)
    if dtype.kind == 'c':
        X.imag[:] = parts[::-1].reshape(2, 2)
    y = X[:, 0].copy()
    # Every component retains its sign bit, low significand bits and NaN payload.
    def octets(data):
        return data.ravel(order='K').view(np.uint8).reshape(-1, 16)

    for array in (X, y):
        octets(array)[:, padding] = 0x5a
    original = [octets(array).copy() for array in (X, y)]
    owned_X, owned_y, _, _ = _own_data(X, y, X, y)
    for source, owned, before in zip((X, y), (owned_X, owned_y), original):
        np.testing.assert_array_equal(octets(source), before)
        np.testing.assert_array_equal(octets(owned)[:, value_bytes], before[:, value_bytes])
        assert not octets(owned)[:, padding].any()
        assert source.dtype == owned.dtype and source.strides == owned.strides
    key = data_fingerprint(X, y)
    for array in (X, y):
        octets(array)[:, padding] = 0xa5
    assert data_fingerprint(X, y) == data_fingerprint(owned_X, owned_y) == key
    # A changed payload bit in the last component is still a different receipt.
    octets(X)[-1, 0 if dtype.isnative else 15] ^= 1
    changed = data_fingerprint(X, y)
    assert changed['X'] != key['X'] and changed['y'] == key['y']


def named_workflow(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    # Object Index keeps the NumPy label scalar on both supported pandas lines.
    columns = pd.Index([np.str_('row'), 'target'], dtype=object)
    workflow.X = pd.DataFrame(workflow.X, columns=columns, index=np.arange(20)[::-1] * 5)
    workflow.test_X = pd.DataFrame(workflow.test_X, columns=['row', 'target'])
    # This step uses actual names on every fit and transform. The controlled
    # classifier downstream expects the original two coordinates in order.
    selector = ColumnTransformer([('values', 'passthrough', ['row', 'target'])])
    workflow.pipeline.steps[0] = ('select', selector)
    return workflow


class _ExtendedClassSurface(PhaseSurface):
    def predict(self, X):
        return self.classes_[super().predict(X)]


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason='requires wider-than-binary64 labels')
def test_final_recovery_commits_distinct_extended_labels_and_replays(tmp_path, monkeypatch):
    from test_final_recovery import RecoveryFixture, event_counts

    workflow = Workflow(tmp_path, monkeypatch)
    workflow.pipeline.steps[-1] = ('ensemble', _ExtendedClassSurface())
    offset = np.longdouble(2**55)
    workflow.y = offset + workflow.y.astype(np.longdouble)
    workflow.test_y = offset + workflow.test_y.astype(np.longdouble)
    workflow.interrupt_after_handoff()
    parent = RecoveryFixture(workflow)
    result = parent.recover()
    receipt = result['completed']
    assert receipt['held_out_accuracy'] == 1. and receipt['cv_fits_performed'] == 0
    rows = receipt['held_out_classification']['per_class']
    assert [np.longdouble(row['label']) for row in rows] == [offset, offset + 1]
    assert [row['correct'] for row in rows] == [4, 4]
    counts = event_counts(workflow)
    replay = parent.recover(resume=True)
    assert replay['resumed_completed'] and replay['completed'] == receipt
    assert event_counts(workflow) == counts


def test_named_columns_reach_adaptive_folds_refit_prediction_and_replay(tmp_path, monkeypatch):
    workflow = named_workflow(tmp_path, monkeypatch)
    result = workflow.run()
    model = result['model']
    assert model.feature_names_in_.tolist() == ['row', 'target']
    assert result['completed']['held_out_accuracy'] == 1.
    assert workflow.run(resume=True)['resumed_completed'] is True
    workflow.X.columns = ['renamed', 'target']
    workflow.test_X.columns = workflow.X.columns
    with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
        workflow.run(resume=True)


def test_legacy_grid_search_preserves_numpy_and_python_column_names(tmp_path, monkeypatch):
    workflow = named_workflow(tmp_path, monkeypatch)
    result = workflow.run(legacy=True)
    assert result['model'].feature_names_in_.tolist() == ['row', 'target']
    assert result['completed']['held_out_accuracy'] == 1.


def test_legacy_parallel_subclass_keeps_exact_column_names(tmp_path):
    from tune_mnist import run_search_workflow

    class Measurements(pd.DataFrame):
        @property
        def _constructor(self):
            return Measurements

    target = np.tile([0, 1], 6)
    data = np.column_stack((np.zeros_like(target), target))
    names = pd.Index([np.str_('signal'), np.str_('signal\0')], dtype=object)
    train = Measurements(data, columns=names)
    folds = [(np.arange(6), np.arange(6, 12)), (np.arange(6, 12), np.arange(6))]
    model = Pipeline([('scale', StandardScaler()), ('tree', DecisionTreeClassifier(random_state=8))])

    def search(frame, workers, name):
        folder = tmp_path / name
        (folder / 'failures').mkdir(parents=True)
        return run_search_workflow(model, {}, frame, target, frame, target, folds,
                                   folder, jobs=workers, verbose=0)

    with pytest.raises(ValueError, match='training DataFrame subclass'):
        search(train, 2, 'unsafe')
    assert not (tmp_path / 'unsafe/run.json').exists()
    serial = search(train, 1, 'serial')
    train.columns = pd.Index([str.__str__(name) for name in train.columns], dtype=object)
    parallel = search(train, 2, 'parallel')
    for result in (serial, parallel):
        assert result['selection']['mean_cv_accuracy'] == 1.
        assert result['completed']['held_out_accuracy'] == 1.


@pytest.mark.parametrize('legacy', [False, True])
def test_changed_held_out_columns_fail_before_any_cv(tmp_path, monkeypatch, legacy):
    workflow = named_workflow(tmp_path, monkeypatch)
    workflow.test_X.columns = ['target', 'row']
    with pytest.raises(ValueError, match='same names in the same order'):
        workflow.run(legacy=legacy)
    assert not (workflow.root / 'run/cv-checkpoints').exists()
    assert not (workflow.root / 'run/coarse-cv.json').exists()


def test_checkpoint_owns_names_values_and_positional_rows(tmp_path, monkeypatch):
    workflow = named_workflow(tmp_path, monkeypatch)
    workflow.X.columns = pd.Index([np.str_('row\0'), 'target'], dtype=object)
    # StandardScaler reads the names itself when a frame reaches this boundary.
    pipeline = Pipeline([('scale', StandardScaler(with_mean=False, with_std=False)),
                         workflow.pipeline.steps[-1]])
    kwargs = dict(run_dir=tmp_path, estimator=pipeline, X=workflow.X,
                  y=workflow.y, folds=workflow.folds)
    session = cv_checkpoint.CheckpointedCV(**kwargs)
    reference = np.asarray(workflow.X).copy()
    workflow.X.iloc[:, :] = 999
    workflow.X.columns = ['changed', 'target']
    session.X.columns = ['transient', 'labels']
    assert session.X.columns.tolist() == ['row\0', 'target']
    assert all(type(name) is str for name in session.X.columns)
    np.testing.assert_array_equal(np.asarray(session.X), reference)
    with session:
        run = session.search({})
    assert run.cv_results_['mean_test_score'][0] == 1.
    with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
        with cv_checkpoint.CheckpointedCV(**{**kwargs, 'X': reference}, resume=True):
            pass


def test_snapshot_rejects_name_width_mismatch_before_creating_a_session(tmp_path, monkeypatch):
    class ExtraFeature(pd.DataFrame):
        def __array__(self, dtype=None, **kwargs):
            return np.column_stack((self.to_numpy(dtype=dtype), np.ones(len(self))))

    workflow = named_workflow(tmp_path, monkeypatch)
    workflow.X = ExtraFeature(workflow.X)
    with pytest.raises(ValueError, match='width'):
        workflow.run()
    assert not (workflow.root / 'run/cv-checkpoints').exists()


def test_schema_fingerprints_distinguish_order_and_text_without_changing_positional_inputs():
    values = np.ones((4, 2))
    y = np.array([0, 0, 1, 1])
    frames = [pd.DataFrame(values, columns=pd.Index(names, dtype=object)) for names in
              ([np.str_('a\0'), 'b'], ['a\0', 'b'], ['a', 'b'], ['b', 'a\0'])]
    identities = [data_fingerprint(X, y)['X']['sha256'] for X in frames]
    assert identities[0] == identities[1]
    assert len(set(identities[1:])) == 3
    plain = data_fingerprint(values, y)
    assert plain == data_fingerprint(pd.DataFrame(values, copy=False), y)
    assert plain != data_fingerprint(np.asfortranarray(values), y)
    assert plain['X']['sha256'] not in identities
    with pytest.raises(TypeError, match='all be strings'):
        data_fingerprint(pd.DataFrame(values, columns=['a', 2]), y)
    with pytest.raises(ValueError, match='unique'):
        data_fingerprint(pd.DataFrame(values, columns=pd.Index(['a', np.str_('a')], dtype=object)), y)
    separate = pd.DataFrame(values, columns=pd.Index(['\ud83d\ude00', 'b'], dtype=object))
    combined = pd.DataFrame(values, columns=pd.Index(['\U0001f600', 'b'], dtype=object))
    assert data_fingerprint(separate, y) != data_fingerprint(combined, y)


def test_named_replay_checks_pandas_version(tmp_path, monkeypatch):
    workflow = named_workflow(tmp_path, monkeypatch)
    workflow.run()
    positional = data_fingerprint(workflow.X.to_numpy(), workflow.y)
    monkeypatch.setattr(pd, '__version__', '0.test')
    assert data_fingerprint(workflow.X.to_numpy(), workflow.y) == positional
    with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
        workflow.run(resume=True)


def test_dtype_metadata_binds_exact_text_in_both_keys_and_values():
    scalar, separate = '\U0001d707', '\ud835\udf07'
    y = np.array([0, 1])
    def identity(metadata):
        X = np.ones((2, 1), dtype=np.dtype('f8', metadata=metadata))
        return data_fingerprint(X, y)['X']['sha256']
    assert identity({'channel': scalar}) != identity({'channel': separate})
    assert identity({scalar: 1}) != identity({separate: 1})


def test_diagnostic_nested_label_retains_its_published_value_hash():
    from search_support import data_fingerprint as report_fingerprint

    labels = np.empty(1, dtype=object)
    labels[0] = np.array([1, 2], dtype=np.uint8)
    digest = report_fingerprint([[1]], labels)['y']['sha256']
    assert digest == 'b08d83d65b11666181d89b434824850aab715d0eef88120422fdd3b97a6496dc'


def test_object_features_cannot_reopen_a_numeric_held_out_result(tmp_path, monkeypatch):
    workflow = named_workflow(tmp_path, monkeypatch)
    workflow.run()
    workflow.test_X = workflow.test_X.astype(object)
    with pytest.raises(ValueError, match='dense numeric X'):
        workflow.run(resume=True)


def test_distinct_unicode_selectors_never_share_a_fold(tmp_path, monkeypatch):
    separate, combined = '\ud83d\ude00', '\U0001f600'
    workflow = named_workflow(tmp_path, monkeypatch)
    y = np.repeat([0, 1], 4)
    X = pd.DataFrame(np.column_stack((y, np.zeros_like(y))),
                     columns=pd.Index([separate, combined], dtype=object))
    even, odd = np.arange(0, 8, 2), np.arange(1, 8, 2)
    pipeline = Pipeline([('select', ColumnTransformer([])),
                         ('model', DecisionTreeClassifier(random_state=31))])

    def session(folder, *, resume=False, provenance=None):
        return cv_checkpoint.CheckpointedCV(folder, pipeline, X, y, [(even, odd), (odd, even)],
                                            resume=resume, provenance=provenance, error_policy='raise')

    def grid(name):
        return {'select__transformers': [[('values', 'passthrough', [name])]]}

    original = {'initial_grid': grid(separate), 'weights': {separate: 1.}}
    folder = workflow.root / 'selectors'
    with session(folder, provenance=original) as store:
        first = store.search(grid(separate))
    assert first.cv_results_['mean_test_score'].tolist() == [1.]
    with session(folder, resume=True, provenance=original) as store:
        assert store.search(grid(separate)).checkpoint_summary_['reused_folds'] == 2
        second = store.search(grid(combined))
    assert second.checkpoint_summary_['new_folds'] == 2
    assert second.cv_results_['mean_test_score'].tolist() == [.5]
    with session(workflow.root / 'fresh') as store:
        fresh = store.search(grid(combined))
    np.testing.assert_array_equal(second.cv_results_['mean_test_score'], fresh.cv_results_['mean_test_score'])
    for changed in ({**original, 'initial_grid': grid(combined)},
                    {**original, 'weights': {combined: 1.}}):
        with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
            with session(folder, resume=True, provenance=changed):
                pass


def test_adaptive_completed_replay_preserves_literal_selector_text(tmp_path, monkeypatch):
    workflow = named_workflow(tmp_path, monkeypatch)
    names = ['\ud83d\ude00', '\U0001f600']
    workflow.X.columns = workflow.test_X.columns = pd.Index(names, dtype=object)
    workflow.grid['select__transformers'] = [[('values', 'passthrough', names)]]
    first = workflow.run()
    replay = workflow.run(resume=True)
    report = report_json_loads((workflow.root / 'run/selection.json').read_text(encoding='utf-8'))
    for selection in (first['selection'], replay['selection'], report):
        assert selection['parameters']['select__transformers'][0][2] == names
    assert first['completed']['held_out_accuracy'] == replay['completed']['held_out_accuracy'] == 1.


def test_report_text_encoding_is_injective_for_both_keys_and_values():
    literal, combined = '\ud83d\ude00', '\U0001f600'
    import json
    marker = json.loads(report_json_dumps(literal))
    values = {name: name for name in (literal, combined, marker, '~ensemble-dwd:utf8:', '\ud800')}
    assert report_json_loads(report_json_dumps(values)) == values
    assert cv_checkpoint._digest(literal) != cv_checkpoint._digest(combined)
    assert cv_checkpoint._digest(literal) != cv_checkpoint._digest(marker)


def test_plain_frame_normalization_retains_preprocessing_metadata():
    frame = pd.DataFrame([[1., 2.]], columns=pd.Index([np.str_('x'), 'y'], name='metric', dtype=object))
    frame.attrs['unit'] = 'mm'
    frame.flags.allows_duplicate_labels = False
    result = normalize_plain_frame(frame)
    assert result.columns.name == frame.columns.name
    assert result.attrs == frame.attrs
    assert result.flags.allows_duplicate_labels is False
    assert all(type(label) is str for label in result.columns)


@pytest.mark.parametrize('kind', ['f8', 'i4'])
def test_named_fold_selection_accepts_non_native_endian_buffers(tmp_path, kind):
    dtype = np.dtype(kind).newbyteorder('S')
    data = np.arange(16).reshape(8, 2).astype(dtype)
    frame = pd.DataFrame(data, columns=['one', 'two'])
    y = np.repeat([0, 1], 4)
    even, odd = np.arange(0, 8, 2), np.arange(1, 8, 2)
    for i, X in enumerate((data, frame)):
        step = (ColumnTransformer([('first', StandardScaler(), ['one'])])
                if i else StandardScaler())
        pipeline = Pipeline([('scale', step), ('model', DummyClassifier(random_state=31))])
        with cv_checkpoint.CheckpointedCV(tmp_path/str(i), pipeline, X, y,
                                          [(even, odd), (odd, even)], error_policy='raise') as session:
            assert session.search({}).cv_results_['mean_test_score'].tolist() == [.5]
            assert session.identity['data'] == data_fingerprint(X, y)
            assert session.identity['data']['X']['dtype'] == dtype.str


def test_non_native_named_features_reach_final_refit_and_held_out_scoring(tmp_path, monkeypatch):
    workflow = named_workflow(tmp_path, monkeypatch)
    dtype = np.dtype('f8').newbyteorder('S')
    workflow.X = workflow.X.astype(dtype)
    workflow.test_X = workflow.test_X.astype(dtype)
    assert workflow.run()['completed']['held_out_accuracy'] == 1.
    assert workflow.run(resume=True)['resumed_completed'] is True
    workflow.test_X = workflow.test_X.astype(dtype.newbyteorder('='))
    with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
        workflow.run(resume=True)


def test_named_column_selector_reaches_parallel_fold_workers(tmp_path):
    values = np.arange(16).reshape(8, 2)
    X = pd.DataFrame(values, columns=pd.Index([np.str_('row'), 'target'], dtype=object))
    y = np.repeat([0, 1], 4)
    even, odd = np.arange(0, 8, 2), np.arange(1, 8, 2)
    pipeline = Pipeline([('select', ColumnTransformer([('row', 'passthrough', ['row'])])),
                         ('model', DummyClassifier(random_state=31))])
    # Some pytest versions promote their own deprecations to errors only in
    # the test coordinator. Use the actual application policy in both roles.
    with warnings.catch_warnings():
        warnings.filters[:] = [rule for rule in warnings.filters if rule[2].__module__ != 'pytest']
        with cv_checkpoint.CheckpointedCV(tmp_path, pipeline, X, y, [(even, odd), (odd, even)],
                                          jobs=2, error_policy='raise') as session:
            result = session.search({})
    assert result.cv_results_['mean_test_score'].tolist() == [.5]
    assert result.checkpoint_summary_['new_folds'] == 2


def test_checkpoint_checks_local_transformer_output_on_resume_and_in_nested_grid(tmp_path, monkeypatch):
    workflow = named_workflow(tmp_path, monkeypatch)
    y = np.repeat([0, 1], 4)
    X = pd.DataFrame({'signal': y, 'noise': np.zeros_like(y)})
    even, odd = np.arange(0, 8, 2), np.arange(1, 8, 2)

    def pipeline(output):
        preprocessing = Pipeline([('scale', StandardScaler().set_output(transform=output))])
        select = ColumnTransformer([('column', 'passthrough', ['signal'])])
        return Pipeline([('prepare', preprocessing), ('select', select),
                         ('model', DecisionTreeClassifier(random_state=31))])

    def session(name, output, *, resume=False):
        folder = workflow.root / name
        (folder / 'failures').mkdir(parents=True, exist_ok=True)
        return cv_checkpoint.CheckpointedCV(folder, pipeline(output), X, y,
                                            [(even, odd), (odd, even)], resume=resume, error_policy='raise')

    with config_context(transform_output='default'):
        with session('run', 'pandas') as store:
            assert store.search({}).cv_results_['mean_test_score'].tolist() == [1.]
        with session('run', 'pandas', resume=True) as store:
            assert store.search({}).checkpoint_summary_['reused_folds'] == 2
        with pytest.raises(cv_checkpoint.CheckpointError, match='identity'):
            with session('run', 'default', resume=True):
                pass
        with session('fresh', 'default') as store:
            with pytest.raises(ValueError, match='(?i)dataframe'):
                store.search({})

        # Estimators supplied by a candidate grid are cloned independently of
        # the estimator that identifies the run. Bind their output settings too.
        def grid(output):
            return {'prepare__scale': [StandardScaler().set_output(transform=output)]}

        with session('grid', None) as store:
            assert store.search(grid('pandas')).cv_results_['mean_test_score'].tolist() == [1.]
        with session('grid', None, resume=True) as store:
            assert store.search(grid('pandas')).checkpoint_summary_['reused_folds'] == 2
            with pytest.raises(ValueError, match='(?i)dataframe'):
                store.search(grid('default'))
