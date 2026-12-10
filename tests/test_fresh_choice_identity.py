"""Match ordinary CV when fixed choices affect numerical kernels or measurement formats."""
from decimal import Decimal
from pathlib import Path
import sys

from joblib import hash as joblib_hash
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GridSearchCV, KFold

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

from adaptive_search import AdaptiveSearchConfig, next_search_stage, run_adaptive_search
from planner_choices import fresh_planning, parameter_hash
from ratio_refinement import RatioRefinementConfig, next_ratio_stage
from search_support import new_run_directory


class TanhCalibration(ClassifierMixin, BaseEstimator):
    def __init__(self, scale=np.float64(1), lambd=2., gamma=2.):
        self.scale = scale
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        margin = np.tanh(np.asarray(X[:, 0], dtype=self.scale.dtype) * self.scale)
        cutoff = float.fromhex('0x1.ffa3c4d6ceea0p-1') + abs(self.lambd - 2.) + abs(self.gamma - 2.)
        return self.classes_[(margin > cutoff).astype(int)]


class SensorCalibration(ClassifierMixin, BaseEstimator):
    def __init__(self, reverse=False, lambd=2., gamma=2.):
        self.reverse = reverse
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        if self.lambd != 2. or self.gamma != 2.:
            return np.full(len(X), self.classes_[0])
        # The instrument writes its counts in network byte order.
        channel = X[:, 0]
        counts = np.asarray(channel).view('>i2')
        positive = np.logical_xor(counts > 10, self.reverse)
        if np.ma.isMaskedArray(channel):
            positive &= ~np.ma.getmaskarray(channel)
        return self.classes_[positive.astype(int)]


class ChannelCalibration(ClassifierMixin, BaseEstimator):
    def __init__(self, corrections=None, lambd=2., gamma=2.):
        self.corrections = corrections
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.offsets_ = self.corrections.astype(np.float32, copy=False).sum(axis=0)
        return self

    def predict(self, X):
        if self.lambd != 2. or self.gamma != 2.:
            return np.full(len(X), self.classes_[0])
        positive = (X - self.offsets_).mean(axis=1) > 0
        return self.classes_[positive.astype(int)]


class GroupCutoffs(ClassifierMixin, BaseEstimator):
    def __init__(self, lambd=.3, gamma=.6):
        self.lambd = lambd
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        group = X[:, 0].astype(np.dtypes.StringDType(na_object=None)).astype(object)
        missing = np.array([value is None for value in group])
        positive = X[:, 1].astype(float) > np.where(missing, self.gamma, self.lambd)
        return self.classes_[positive.astype(int)]


@pytest.mark.skipif(not hasattr(np.dtypes, 'StringDType'), reason='requires NumPy StringDType')
def test_group_cutoffs_keep_observed_code_equal_to_missing_sentinel(tmp_path):
    def measurements(repeats):
        dose = np.tile([.05, .15, .23, .27, .32, .38, .49, .55, .65, .71, .85], 5 * repeats)
        groups = np.tile(np.repeat(['literal', 'literal', 'literal', 'missing', 'known'], 11), repeats)
        first = {'literal': 'N', 'missing': 'M', 'known': 'K'}
        last = {'literal': 'A', 'missing': 'M', 'known': 'K'}
        dtype = np.dtypes.StringDType(na_object='NA')
        left = np.array([[first[group], str(value)] for group, value in zip(groups, dose)], dtype=dtype)
        right = np.array([[last[group], ''] for group in groups], dtype=dtype)
        X = np.strings.add(left, right)
        missing = groups == 'missing'
        X[missing, 0] = 'NA'
        return X, (dose > np.where(missing, .6, .3)).astype(int)

    X, y = measurements(3)
    held, truth = measurements(1)
    grid = dict(lambd=[.1, .3, .5], gamma=[.2, .35, .6, .8])
    folds = list(KFold(3).split(X))
    oracle = GridSearchCV(GroupCutoffs(), grid, cv=folds, scoring='accuracy',
                          n_jobs=1, error_score='raise').fit(X, y)
    result = run_adaptive_search(
        GroupCutoffs(), grid, X, y, held, truth, folds, new_run_directory(tmp_path / 'groups'),
        jobs=2, checkpointing=False, config=AdaptiveSearchConfig(prefix='', refine=False, max_expansions=0),
        error_policy='raise')
    assert result['selection']['parameters'] == oracle.best_params_ == dict(lambd=.3, gamma=.6)
    for fold in range(3):
        field = f'split{fold}_test_score'
        np.testing.assert_array_equal(result['cv_results'][field], oracle.cv_results_[field])
    np.testing.assert_array_equal(result['model'].predict(held), oracle.predict(held))
    assert result['completed']['held_out_accuracy'] == oracle.score(held, truth) == 1.


@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('readings', ['float32', 'decimal',
    pytest.param('string', marks=pytest.mark.skipif(not hasattr(np.dtypes, 'StringDType'),
                                                     reason='requires NumPy StringDType'))])
def test_fresh_strided_calibration_table_matches_serial_grid_search(tmp_path, jobs, readings):
    # Omitting alternate channels leaves gaps between contiguous sequences of
    # corrections. Packing in C order can change how the float32 sum cancels.
    if readings == 'string':
        dtype, convert = np.dtypes.StringDType(coerce=False), str
    else:
        dtype, convert = (object, Decimal) if readings == 'decimal' else (np.float32, float)
    raw = np.full((6, 1024), convert('.1'), dtype=dtype)
    raw[:, 0], raw[:, -1] = convert('1000000'), convert('-1000000')
    measured = raw.T[:, ::2]
    reference = np.full(measured.shape, convert(str(110. / 1024)), dtype=dtype)
    grid = dict(corrections=[measured, reference], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    X = np.repeat(np.tile([100, 105, 120, 130], 8).astype(np.float32)[:, None], 3, axis=1)
    y = np.tile([0, 1, 1, 1], 8)
    held = np.repeat(np.array([99, 104, 108, 111], dtype=np.float32)[:, None], 3, axis=1)
    truth = np.array([0, 1, 1, 1])
    folds = list(KFold(2).split(X))
    oracle = GridSearchCV(ChannelCalibration(), grid, cv=folds, scoring='accuracy',
                          n_jobs=1, error_score='raise').fit(X, y)
    result = run_adaptive_search(
        ChannelCalibration(), grid, X, y, held, truth, folds, new_run_directory(tmp_path / 'calibration'),
        jobs=jobs, config=AdaptiveSearchConfig(prefix='', refine=False), checkpointing=False,
        error_policy='raise')

    def labels(rows):
        return [(id(p['corrections']), p['gamma'], p['lambd']) for p in rows]

    actual = result['cv_results']
    assert labels(actual['params']) == labels(oracle.cv_results_['params'])
    for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(actual[field], oracle.cv_results_[field])
    assert labels([result['selection']['parameters']]) == labels([oracle.best_params_])
    assert result['selection']['mean_cv_accuracy'] == oracle.best_score_
    np.testing.assert_array_equal(result['model'].offsets_, oracle.best_estimator_.offsets_)
    np.testing.assert_array_equal(result['model'].predict(held), oracle.predict(held))
    assert result['completed']['held_out_accuracy'] == oracle.score(held, truth)


@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('masked', [False, True], ids=['array', 'masked'])
def test_fresh_sensor_calibration_preserves_measurement_format(tmp_path, jobs, masked):
    raw = np.zeros((32, 4), dtype=np.dtype('>i2', metadata={'unit': 'sensor_count'}))
    raw[:, 0] = np.tile([1, 256], 16)
    X = raw[:, ::2]
    if masked:
        mask = np.zeros(X.shape, dtype=bool)
        mask[3::8, 0] = True
        X = np.ma.array(X, mask=mask, copy=False)
    y = np.ma.filled(X[:, 0] > 10, False).astype(int)
    grid = dict(reverse=[False, True], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    train, held = slice(0, 24), slice(24, None)
    folds = list(KFold(2).split(X[train]))
    oracle = GridSearchCV(SensorCalibration(), grid, cv=folds, scoring='accuracy',
                          n_jobs=1, error_score='raise').fit(X[train], y[train])
    result = run_adaptive_search(
        SensorCalibration(), grid, X[train], y[train], X[held], y[held], folds,
        new_run_directory(tmp_path / 'sensor'), jobs=jobs,
        config=AdaptiveSearchConfig(prefix='', refine=False), checkpointing=False)
    assert result['selection']['parameters'] == oracle.best_params_ == dict(reverse=False, lambd=2., gamma=2.)
    for index in range(len(folds)):
        field = f'split{index}_test_score'
        np.testing.assert_array_equal(result['cv_results'][field], oracle.cv_results_[field])
    assert result['completed']['held_out_accuracy'] == 1.


@pytest.mark.parametrize('jobs', [1, 2])
def test_fresh_tanh_scalar_kernels_match_serial_grid_search(tmp_path, jobs):
    # At this boundary the Windows float64 and longdouble tanh kernels yield
    # .75 and 1.0 accuracy. Use the local oracle for platform-specific rounding.
    boundary = float.fromhex('0x1.fced916872b02p+1')
    X = np.tile([3.4, 3.4, boundary, 4.4], 16)[:, None]
    y = np.tile([0, 0, 1, 1], 16)
    held = np.tile([3.2, 3.5, boundary, 4.6], 3)[:, None]
    truth = np.tile([0, 0, 1, 1], 3)
    grid = dict(scale=[np.float64(1), np.longdouble(1)], lambd=[1., 2., 4.], gamma=[1., 2., 4.])
    folds = list(KFold(2).split(X))
    oracle = GridSearchCV(TanhCalibration(), grid, cv=folds, scoring='accuracy',
                          n_jobs=1, error_score='raise').fit(X, y)
    result = run_adaptive_search(
        TanhCalibration(), grid, X, y, held, truth, folds, new_run_directory(tmp_path / 'run'),
        jobs=jobs, config=AdaptiveSearchConfig(prefix='', refine=False), checkpointing=False)

    def labels(rows):
        return [(p['gamma'], p['lambd'], type(p['scale'])) for p in rows]

    actual = result['cv_results']
    assert len(actual['params']) == 18
    assert labels(actual['params']) == labels(oracle.cv_results_['params'])
    for field in ('mean_test_score', 'split0_test_score', 'split1_test_score'):
        np.testing.assert_array_equal(actual[field], oracle.cv_results_[field])
    assert result['review']['state'] == 'accepted'
    assert result['selection']['parameters']['scale'] is oracle.best_params_['scale']
    assert result['selection']['mean_cv_accuracy'] == oracle.best_score_
    assert type(result['model'].scale) is type(oracle.best_estimator_.scale)
    np.testing.assert_array_equal(result['model'].predict(held), oracle.predict(held))
    assert result['completed']['held_out_accuracy'] == np.mean(oracle.predict(held) == truth)


def test_fixed_scalar_identity_includes_type_units_and_exact_value():
    extended = np.longdouble(1)
    choices = [True, 1, 1., 1+0j, np.bool_(True), np.int64(1), np.float64(1), extended,
               np.complex128(1), np.clongdouble(1), np.float64(-0.), np.float64(0.),
               np.datetime64(1, 's'), np.datetime64(1, 'ms')]
    duplicate = np.longdouble(1)
    with fresh_planning({'choice': [*choices, duplicate]}, ()):
        keys = [parameter_hash({'choice': p}) for p in choices]
        assert len(set(keys)) == len(keys)
        assert parameter_hash({'choice': duplicate}) == parameter_hash({'choice': extended})
    assert all(parameter_hash(p) == joblib_hash(p) for p in choices)


def test_scalar_labels_survive_pending_coefficient_and_ratio_stages():
    plain, extended = np.float64(1), np.longdouble(1)
    grid = dict(scale=[plain, extended, np.longdouble(1)], lambd=[1., 2., 4.], gamma=[1., 2., 4.],
                sv_selection_ratio=[.25, .5, .75])
    config = AdaptiveSearchConfig(prefix='', top_k=1)
    empty = dict(params=[], mean_test_score=[], split0_test_score=[], split1_test_score=[])
    with fresh_planning(grid, config.axes):
        coarse = next_search_stage(empty, grid, config)
    with fresh_planning(grid, config.axes):
        candidates = next_search_stage(empty, grid, config, coarse['state'])['candidates']
        assert len(candidates) == 54
        assert {id(p['scale']) for p in candidates} == {id(plain), id(extended)}
        scores = [float(p['scale'] is extended and p['lambd'] == p['gamma'] == 2.
                        and p['sv_selection_ratio'] == .5) for p in candidates]
        results = dict(params=candidates, mean_test_score=scores, split0_test_score=scores,
                       split1_test_score=scores)
        ratio = next_ratio_stage(results, grid, config, RatioRefinementConfig())
    with fresh_planning(grid, config.axes):
        replay = next_ratio_stage(results, grid, config, RatioRefinementConfig(), ratio['state'])
        assert replay['candidates']
        assert replay['candidates'] == ratio['candidates']
        assert all(p['scale'] is extended for p in replay['candidates'])
