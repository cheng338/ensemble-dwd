"""The fitted result's prediction helper uses its held-out input contract."""

import numpy as np
import pandas as pd
import pytest

from test_final_recovery import RecoveryFixture, protect_cv
from test_final_thread_preflight import Workflow
from test_phase_threads import PhaseSurface, new_run_directory
from adaptive_search import predict_adaptive_result, run_adaptive_search


class IndexSensitiveSurface(PhaseSurface):
    """Expose the actual scoring batch and a prediction sensitive to its index."""

    def predict(self, X):
        self.last_batch_ = X
        predictions = super().predict(X)
        if isinstance(X, pd.DataFrame) and X.index.name == 'observation':
            return 1 - predictions
        return predictions


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    workflow = Workflow(tmp_path, monkeypatch)
    monkeypatch.setattr(IndexSensitiveSurface, 'fits', [])
    monkeypatch.setattr(IndexSensitiveSurface, 'predictions', [])
    workflow.pipeline.set_params(transform='passthrough', ensemble=IndexSensitiveSurface())
    return workflow


@pytest.mark.parametrize('mode', ['checkpointed', 'fresh', 'final-only'])
def test_result_predicts_with_the_held_out_input_rules(workflow, monkeypatch, mode):
    checkpointing = mode != 'fresh'
    names = ['row', 'label']
    workflow.X = pd.DataFrame(workflow.X, columns=names, dtype='float64')
    index = pd.Index(range(40, 40 + len(workflow.test_X)), name='observation')
    held = workflow.test_X = pd.DataFrame(workflow.test_X, columns=names, index=index, dtype='float64')
    if mode == 'final-only':
        workflow.interrupt_after_handoff()
        recovery = RecoveryFixture(workflow)
        protect_cv(monkeypatch)
        result = recovery.recover()
    else:
        result = run_adaptive_search(
            workflow.pipeline, workflow.grid, workflow.X, workflow.y, held, workflow.test_y,
            workflow.folds, new_run_directory(workflow.root / 'run'), config=workflow.config,
            checkpointing=checkpointing, reuse_equivalent_folds=False)
    assert result['checkpointing'] is checkpointing
    assert result['training_feature_names'] == tuple(names)
    model = result['model']['ensemble']
    expected = workflow.test_y if checkpointing else 1 - workflow.test_y
    assert result['completed']['held_out_accuracy'] == np.mean(expected == workflow.test_y)
    scoring_batch = model.last_batch_
    np.testing.assert_array_equal(predict_adaptive_result(result, held), expected)
    pd.testing.assert_frame_equal(model.last_batch_, scoring_batch)
    if checkpointing:
        assert model.last_batch_.index.equals(pd.RangeIndex(len(held)))
        assert not np.shares_memory(model.last_batch_.to_numpy(), held.to_numpy())
    else:
        assert model.last_batch_ is scoring_batch is held

    # The query determines its common dtype independently of training and of
    # previous queries. Fresh mode retains both original column dtypes.
    narrow = held.astype('float32')
    mixed = held.astype({'row': 'int16', 'label': 'float32'})
    foreign = pd.DataFrame(held.to_numpy().astype(np.dtype('float32').newbyteorder('S')),
                           columns=names, index=index)
    for batch in (narrow, mixed, foreign):
        np.testing.assert_array_equal(predict_adaptive_result(result, batch), expected)
        if checkpointing:
            assert list(model.last_batch_.dtypes) == [np.dtype('float32')] * 2
        else:
            assert model.last_batch_ is batch
    with pytest.raises(ValueError, match='same names in the same order'):
        predict_adaptive_result(result, held.iloc[:, ::-1])

    positional = held.to_numpy()
    np.testing.assert_array_equal(predict_adaptive_result(result, positional), workflow.test_y)
    assert isinstance(model.last_batch_, np.ndarray)
    if checkpointing:
        lossy = pd.DataFrame({'row': [2**53 + 1], 'label': [1.]})
        with pytest.raises(ValueError, match='changes an observed value'):
            predict_adaptive_result(result, lossy)
        replay = recovery.recover(resume=True) if mode == 'final-only' else workflow.run(resume=True)
        assert replay['model'] is None and replay['resumed_completed']
        with pytest.raises(ValueError, match='fitted model'):
            predict_adaptive_result(replay, held)


def test_positional_training_accepts_named_query(workflow):
    result = workflow.run()
    assert result['training_feature_names'] is None
    query = pd.DataFrame(workflow.test_X, columns=['sensor', 'reading'])
    np.testing.assert_array_equal(predict_adaptive_result(result, query), workflow.test_y)
    assert list(result['model']['ensemble'].last_batch_.columns) == list(query.columns)


@pytest.mark.parametrize(('dtype', 'error'), [
    (np.dtype([('count', 'i4')]), 'plain NumPy dtype'),
    (np.dtype('f8', metadata={'units': ['kg']}), 'dtype metadata'),
])
def test_prediction_matches_held_out_feature_format_admission(workflow, dtype, error):
    fitted = workflow.run()
    original_batch = fitted['model']['ensemble'].last_batch_
    query = workflow.test_X.astype(dtype)
    with pytest.raises(ValueError, match=error):
        predict_adaptive_result(fitted, query)
    assert fitted['model']['ensemble'].last_batch_ is original_batch

    workflow.test_X = query
    with pytest.raises(ValueError, match=error):
        workflow.run(name='unsupported-holdout')
    fresh = run_adaptive_search(
        workflow.pipeline, workflow.grid, workflow.X, workflow.y, query, workflow.test_y,
        workflow.folds, new_run_directory(workflow.root / 'fresh'), config=workflow.config,
        checkpointing=False)
    np.testing.assert_array_equal(predict_adaptive_result(fresh, query), workflow.test_y)
    assert fresh['model']['ensemble'].last_batch_ is query
