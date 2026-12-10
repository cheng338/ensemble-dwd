"""A retained label mask can change model selection or the final full-data fit."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GridSearchCV, KFold

from test_final_recovery import RecoveryFixture, event_counts
from test_final_thread_preflight import Workflow, adaptive_search, new_run_directory
from search_support import checkpoint_data_fingerprint, checkpoint_input


def outcomes(codes, *, masked):
    data = np.array([0, 1], dtype=np.int64)
    if masked:
        data = np.ma.array(data, mask=[False, True])
    levels = pd.Index(pd.arrays.IntegerArray(data, np.zeros(2, dtype=bool)))
    return pd.Series(pd.Categorical.from_codes(codes, categories=levels))


class Delegated(pd.Series):
    @property
    def _constructor(self):
        return type(self)

    def __array__(self, dtype=None, copy=None):
        return super().__array__(dtype)


def nullable_outcomes(labels, *, masked):
    data = np.array(labels, dtype=np.int64)
    if masked:
        data = np.ma.array(data, mask=data != 0)
    return Delegated(pd.arrays.IntegerArray(data, np.zeros(len(data), dtype=bool)))


class CalibratedInstrument(ClassifierMixin, BaseEstimator):
    def __init__(self, channel=0, lambd=2., gamma=2.):
        self.channel, self.lambd, self.gamma = channel, lambd, gamma

    def fit(self, X, y):
        confirmed = np.ones(len(y), dtype=bool)
        if isinstance(y, pd.Series) and isinstance(y.dtype, pd.CategoricalDtype):
            levels = y.cat.categories.array.to_numpy(copy=False)
            confirmed = ~np.ma.getmaskarray(levels)[y.cat.codes.to_numpy()]
        elif isinstance(y, pd.Series):
            confirmed = ~np.ma.getmaskarray(y.array.to_numpy(copy=False))
        self.cutoff_ = X[confirmed, 0].mean() if self.channel == 0 else .2
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        penalty = 4. * (abs(self.lambd - 2.) + abs(self.gamma - 2.))
        return (X[:, 0] > self.cutoff_ + penalty).astype(np.int64)


@pytest.mark.parametrize('make_labels', [outcomes, nullable_outcomes])
def test_mask_on_confirmed_class_labels_changes_fit_and_refuses_checkpoint_replay(tmp_path, make_labels):
    block = np.array([-2., -2., -.1, -.1, .1, .6, .8, 2.])
    X = np.tile(block, 6)[:, None]
    held = (block + .002)[:, None]
    y, truth = (X[:, 0] > 0).astype(int), (held[:, 0] > 0).astype(int)
    masked, plain = (make_labels(y, masked=flag) for flag in (True, False))
    grid = dict(channel=[0, 1], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    folds = list(KFold(3).split(X))
    oracle = GridSearchCV(CalibratedInstrument(), grid, cv=folds, scoring='accuracy',
                          error_score='raise').fit(X, masked)

    def run(labels, test_labels, name, **kwargs):
        folder = new_run_directory(tmp_path / name, resume=kwargs.get('resume', False))
        return adaptive_search.run_adaptive_search(
            CalibratedInstrument(), grid, X, labels, held, test_labels, folds, folder,
            config=adaptive_search.AdaptiveSearchConfig(prefix='', refine=False),
            error_policy='raise', **kwargs)

    fresh = run(masked, truth, 'fresh', checkpointing=False)
    assert fresh['selection']['parameters'] == oracle.best_params_
    assert fresh['completed']['held_out_accuracy'] == oracle.score(held, truth) < 1.
    if make_labels is outcomes:
        assert oracle.best_params_['channel'] == 1 and oracle.best_score_ == .875
    for key in ('split0_test_score', 'split1_test_score', 'split2_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(fresh['cv_results'][key], oracle.cv_results_[key])
    complete = run(plain, make_labels(truth, masked=False), 'plain')
    assert complete['selection']['parameters']['channel'] == 0
    assert complete['selection']['mean_cv_accuracy'] == complete['completed']['held_out_accuracy'] == 1.
    folder = tmp_path / 'plain'
    saved = {p: p.read_bytes() for p in folder.rglob('*.json')}
    held_masked = make_labels(truth, masked=True)
    for name, train, test in (('bad-training', masked, truth), ('bad-held', plain, held_masked),
                              ('bad-held-rows', plain, [held_masked.iloc[i:i + 1] for i in range(len(truth))])):
        with pytest.raises(ValueError, match='Masked .*labels.*checkpointing=False'):
            run(train, test, name)
        assert not (tmp_path / name / 'completed.json').exists()
        assert not (tmp_path / name / 'cv-checkpoints').exists()
        with pytest.raises(ValueError, match='Masked .*labels.*checkpointing=False'):
            run(train, test, 'plain', resume=True)
    assert {p: p.read_bytes() for p in folder.rglob('*.json')} == saved


@pytest.mark.parametrize('make_labels', [outcomes, nullable_outcomes])
def test_masked_catalogue_refuses_fingerprints_and_final_only_recovery(tmp_path, monkeypatch, make_labels):
    workflow = Workflow(tmp_path, monkeypatch)
    workflow.interrupt_after_handoff()
    parent = RecoveryFixture(workflow)
    labels = make_labels(workflow.y, masked=True)
    for target in (labels, labels.array, pd.Index(labels), labels.to_frame(),
                   [labels.iloc[i:i + 1] for i in range(len(labels))]):
        assert checkpoint_data_fingerprint(workflow.X, target, required=False) is None
        with pytest.raises(ValueError, match='Masked labels'):
            checkpoint_data_fingerprint(workflow.X, target)
    for resume in (False, True):
        if resume:
            assert parent.recover()['completed']['held_out_accuracy'] == 1.
        before = event_counts(workflow)
        for key, source in (('y_train', workflow.y), ('y_test', workflow.test_y)):
            with pytest.raises(ValueError, match='Masked .*labels'):
                parent.recover(resume=resume, **{key: make_labels(source, masked=True)})
        assert event_counts(workflow) == before
        parent.unchanged()
    assert parent.recover(resume=True)['resumed_completed']


@pytest.mark.parametrize('make_labels', [outcomes, nullable_outcomes])
def test_masked_storage_follows_selected_target_projection(make_labels):
    labels = make_labels([0, 1, 0], masked=True)

    class Projected(pd.Series):
        @property
        def __array_interface__(self):
            reads.append('interface')
            return exported.__array_interface__

    class Delegating(pd.Series):
        def __array__(self, dtype=None, copy=None):
            reads.append('projection')
            return super().__array__(dtype)

    class Inherited(pd.Series):
        pass

    reads, exported = [], np.array([7, 9, 7])
    np.testing.assert_array_equal(checkpoint_input(Projected(labels), 'labels'), [7, 9, 7])
    for candidate in (Inherited(labels), Delegating(labels)):
        with pytest.raises(ValueError, match='Masked labels'):
            checkpoint_input(candidate, 'labels')
    assert reads == ['interface']


def test_delegated_vectors_refuse_retained_native_masks():
    from test_checkpoint_pandas_feature_storage import stock_sparse_column

    class Frame(pd.DataFrame):
        def __array__(self, dtype=None, copy=None):
            raise AssertionError('known physical validity must be checked first')

    data = np.ma.array([0, 1], mask=[False, True])
    bitmap = np.zeros(2, dtype=bool)
    for values in (pd.arrays.IntegerArray(data, bitmap), pd.arrays.FloatingArray(data.astype(float), bitmap),
                   pd.arrays.BooleanArray(data.astype(bool), bitmap), pd.array([0, None], dtype='Int64'),
                   stock_sparse_column(np.array([1, 99]))):
        for carrier in (values, pd.Series(values), Delegated(values), Frame({'outcome': values})):
            with pytest.raises(ValueError, match='Masked labels'):
                checkpoint_input(carrier, 'labels')
    with pytest.raises(ValueError, match='Masked labels'):
        checkpoint_input(pd.arrays.NumpyExtensionArray(data), 'labels')
    for masked in (False, True):
        levels = pd.Index(pd.arrays.IntegerArray(data if masked else data.data, bitmap))
        multiple = pd.MultiIndex(levels=[levels], codes=[[1, 0]])
        if masked:
            with pytest.raises(ValueError, match='Masked labels'):
                checkpoint_input(multiple, 'labels')
        else:
            assert checkpoint_input(multiple, 'labels').tolist() == [(1,), (0,)]

    class Selected(pd.Series):
        @property
        def _values(self):
            reads.append('values')
            return stored

    reads, stored = [], pd.arrays.IntegerArray(data, bitmap)
    with pytest.raises(ValueError, match='Masked labels'):
        checkpoint_input(Selected([0, 1]), 'labels')
    assert reads == ['values']


def test_custom_category_take_selects_its_own_level_validity():
    class ReplacedLevels(pd.arrays.IntegerArray):
        def take(self, indices, **kwargs):
            calls.append('take')
            return replacement[indices]

    categories = ReplacedLevels(np.array([0, 1]), np.zeros(2, dtype=bool))
    source = pd.Categorical.from_codes([1, 0, 1], categories=pd.Index(categories))
    calls = []
    replacement = np.array([3, 7])
    np.testing.assert_array_equal(checkpoint_input(source, 'labels'), [7, 3, 7])
    assert calls == ['take']
    replacement = np.ma.array(replacement, mask=False)
    with pytest.raises(ValueError, match='Masked labels'):
        checkpoint_input(source, 'labels')
    assert calls == ['take', 'take']

    class DelegatingTake(pd.arrays.IntegerArray):
        def take(self, indices, **kwargs):
            calls.append('delegating')
            return super().take(indices, **kwargs)

    source = pd.Categorical.from_codes([1, 0, 1], categories=pd.Index(
        DelegatingTake(np.ma.array([0, 1], mask=[False, True]), np.zeros(2, dtype=bool))))
    with pytest.raises(ValueError, match='Masked labels'):
        checkpoint_input(source, 'labels')
    assert calls == ['take', 'take']
