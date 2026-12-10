"""Fold fitting and scoring retain their joblib semantics when outer jobs change."""
from threading import get_ident
import warnings

import numpy as np
import pytest
from joblib import Parallel, cpu_count, delayed, effective_n_jobs, parallel_config
from joblib.parallel import SequentialBackend, ThreadingBackend
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from dwd.gen_kern_dwd import KernGDWD
from ensemble_dwd import EnsembleKernelDWD, OvOClassifier
from test_execution_runtime_roles import cp
from phase_threads import timed_model_phase


X = np.arange(12.)[:, None] * 1000.
Y = np.tile([0, 1], 6)
FOLDS = list(StratifiedKFold(2).split(X, Y))


def session(path, model, jobs, *, grouped=False, resume=False):
    return cp.CheckpointedCV(path, model, X, Y, FOLDS, jobs=jobs, resume=resume,
                            reuse_equivalent_folds=grouped, error_policy='raise')


def laplacian(gamma, **kernel_options):
    return KernGDWD(kernel='laplacian', kernel_kws={'gamma': gamma, **kernel_options},
                    stopping='fixed', max_iter=2, random_state=42)


@pytest.mark.parametrize('jobs,grouped,kernel_options', [
    (1, False, {}), (2, False, {}), (2, True, {'n_jobs': 2}),
])
def test_laplacian_underflow_is_observed_in_every_fold_role(tmp_path, jobs, grouped, kernel_options):
    model = Pipeline([('model', laplacian(1., **kernel_options))])
    with parallel_config(backend='threading', n_jobs=2), np.errstate(under='raise'):
        with session(tmp_path, model, jobs, grouped=grouped) as store:
            assert store.identity['fold_joblib'] == {'backend': 'sequential'}
            with pytest.raises(FloatingPointError, match='underflow'):
                store.search({})
            assert not list((store.folder / 'folds').glob('*.json'))
        assert effective_n_jobs(None) == 2


def test_successful_strict_folds_can_resume_with_more_outer_workers(tmp_path):
    model = laplacian(1e-4, n_jobs=2)
    with parallel_config(backend='threading', n_jobs=2), np.errstate(under='raise'):
        with session(tmp_path, model, 1, grouped=True) as store:
            first = store.search({})
            saved, missing = sorted((store.folder / 'folds').glob('*.json'))
            original = saved.read_bytes()
            missing.rename(tmp_path / 'omitted-fold.json')
        with session(tmp_path, model, 2, grouped=True, resume=True) as store:
            again = store.search({})
            assert again.checkpoint_summary_['new_folds'] == again.checkpoint_summary_['reused_folds'] == 1
            np.testing.assert_array_equal(first.cv_results_['mean_test_score'], again.cv_results_['mean_test_score'])
            assert saved.read_bytes() == original


def test_warning_promotion_blocks_saved_folds_and_fresh_fit_raises(tmp_path):
    model = laplacian(1.)
    with np.errstate(under='warn'), warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='underflow encountered in exp', category=RuntimeWarning)
        with session(tmp_path / 'saved', model, 1) as store:
            assert store.search({}).checkpoint_summary_['new_folds'] == 2
            saved = {p: p.read_bytes() for p in (store.folder / 'folds').glob('*.json')}
            assert len(saved) == 2
            with warnings.catch_warnings():
                warnings.filterwarnings('error', message='underflow encountered in exp', category=RuntimeWarning)
                with pytest.raises(cp.CheckpointError, match='warning_error_policy'):
                    store.search({})
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='underflow encountered in exp', category=RuntimeWarning)
            for jobs in (1, 2):
                with pytest.raises(cp.CheckpointError, match='warning_error_policy'):
                    with session(tmp_path / 'saved', model, jobs, resume=True):
                        pytest.fail('Resumed folds under a different warning policy')
            fresh = tmp_path / 'fresh'
            (fresh / 'failures').mkdir(parents=True)
            with session(fresh, model, 1) as store, pytest.raises(RuntimeWarning, match='underflow'):
                store.search({})
            assert not list((store.folder / 'folds').glob('*.json'))
        with session(tmp_path / 'saved', model, 1, resume=True) as store:
            assert store.search({}).checkpoint_summary_['reused_folds'] == 2
            assert saved == {p: p.read_bytes() for p in (store.folder / 'folds').glob('*.json')}


def test_process_folds_check_warning_promotion_before_publishing_identity(tmp_path):
    with warnings.catch_warnings(), np.errstate(under='warn'):
        # A filter installed in this process does not configure loky workers.
        warnings.filterwarnings('error', message='underflow encountered in exp', category=RuntimeWarning)
        with pytest.raises(cp.CheckpointError, match='warning_error_policy'):
            with session(tmp_path, laplacian(1.), 2):
                pytest.fail('Workers without the required promotion were admitted')
    assert not (tmp_path / 'cv-checkpoints' / 'identity.json').exists()
    assert not list((tmp_path / 'cv-checkpoints' / 'folds').glob('*.json'))


class FoldJobsClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, explicit_workers=True):
        self.explicit_workers = explicit_workers

    def check_jobs(self):
        caller = get_ident()
        assert Parallel()(delayed(get_ident)() for _ in range(2)) == [caller, caller]
        owners = Parallel(n_jobs=2)(delayed(get_ident)() for _ in range(2))
        assert all((owner != caller) == self.explicit_workers for owner in owners)

    def fit(self, X, y):
        self.check_jobs()
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        self.check_jobs()
        return np.repeat(self.classes_[0], len(X))


class TwoJobCap(ThreadingBackend):
    def effective_n_jobs(self, n_jobs):
        return min(2, super().effective_n_jobs(n_jobs))


def test_named_threading_registration_is_checked_for_new_and_replayed_folds(tmp_path, monkeypatch):
    with parallel_config(backend=ThreadingBackend(nesting_level=0), n_jobs=2):
        with session(tmp_path / 'saved', FoldJobsClassifier(), 1) as store:
            policy = store.identity['fold_joblib']
            assert policy['backend'] == 'threading'
            assert store.search({}).checkpoint_summary_['new_folds'] == 2
            monkeypatch.setitem(cp.BACKENDS, 'threading', TwoJobCap)
            with pytest.raises(cp.CheckpointError, match='Worker joblib threading backend'):
                cp._check_fold_capacity(policy)
            with pytest.raises(cp.CheckpointError, match='Fold joblib policy changed'):
                store.search({})
        with pytest.raises(cp.CheckpointError, match='identity changed'):
            with session(tmp_path / 'saved', FoldJobsClassifier(), 1, resume=True):
                pytest.fail('A changed named backend reused completed folds')
        with session(tmp_path / 'fresh', FoldJobsClassifier(explicit_workers=False), 1) as store:
            assert store.identity['fold_joblib'] == {'backend': 'sequential'}
            assert store.search({}).checkpoint_summary_['new_folds'] == 2


@pytest.mark.parametrize('backend,jobs', [
    ('threading', 1), ('threading', 2), ('sequential', 2), (TwoJobCap(), 1),
])
def test_default_modes_preserve_explicit_jobs_and_honor_sequential_caps(tmp_path, backend, jobs):
    model = FoldJobsClassifier(explicit_workers=backend == 'threading')
    with parallel_config(backend=backend, n_jobs=2):
        with session(tmp_path, model, jobs) as store:
            result = store.search({})
            assert result.cv_results_['mean_test_score'][0] == .5
            if backend == 'threading':
                with timed_model_phase():
                    store.check_runtime()
                    with pytest.raises(cp.CheckpointError, match='Fold joblib policy changed'):
                        store.search({})
                    store.identity['fold_joblib']['backend'] = 'sequential'
                    with pytest.raises(cp.CheckpointError, match='identity changed'):
                        store.search({})
    if backend == 'threading':
        with parallel_config(backend='sequential'), pytest.raises(cp.CheckpointError, match='identity changed'):
            with session(tmp_path, model, jobs, resume=True):
                pytest.fail('Different inner worker policy reused completed folds')


@pytest.mark.parametrize('provider_error', ['os', 'psutil'])
def test_unreadable_fold_cpu_count_keeps_inner_jobs_sequential(tmp_path, monkeypatch, provider_error):
    import psutil

    def denied():
        raise PermissionError() if provider_error == 'os' else psutil.AccessDenied()

    model = FoldJobsClassifier(explicit_workers=False)
    with parallel_config(backend='threading'), monkeypatch.context() as blocked:
        blocked.setattr(cp, 'cpu_count', denied)
        with session(tmp_path, model, 1) as store:
            assert store.identity['fold_joblib'] == {'backend': 'sequential'}
            assert store.search({}).checkpoint_summary_['new_folds'] == 2
            receipts = {p: p.read_bytes() for p in (store.folder / 'folds').glob('*.json')}
            assert len(receipts) == 2
        with session(tmp_path, model, 1, resume=True) as store:
            assert store.search({}).checkpoint_summary_['reused_folds'] == 2
            assert all(p.read_bytes() == content for p, content in receipts.items())
        with pytest.raises(cp.CheckpointError, match='Worker joblib CPU count could not be verified'):
            cp._check_fold_capacity({'backend': 'threading', 'cpu_count': 2})
    with parallel_config(backend='threading'), pytest.raises(cp.CheckpointError, match='identity changed'):
        with session(tmp_path, model, 1, resume=True):
            pytest.fail('Resumed sequential folds with a different inner worker policy')


def test_relative_worker_requests_bind_joblib_cpu_count(tmp_path, monkeypatch):
    if cpu_count() < 2:
        pytest.skip('Two visible CPUs are required to change joblib capacity')
    model = FoldJobsClassifier()
    with parallel_config(backend='threading'), session(tmp_path, model, 1) as store:
        policy = store.identity['fold_joblib']
        assert policy['backend'] == 'threading'
        assert policy['cpu_count'] == effective_n_jobs(-1)
        assert policy.get('pair_worker_cpus', policy['cpu_count']) == cp.available_worker_cpus()
        with monkeypatch.context() as limited:
            limited.setenv('LOKY_MAX_CPU_COUNT', '1')
            assert effective_n_jobs(-1) == 1
            with pytest.raises(cp.CheckpointError, match='Worker joblib CPU count'):
                cp._check_fold_capacity(policy)
            with pytest.raises(cp.CheckpointError, match='Fold joblib policy changed'):
                store.search({})
        assert store.search({}).checkpoint_summary_['new_folds'] == 2
    with monkeypatch.context() as denied:
        def unreadable():
            raise PermissionError

        denied.setattr(cp, 'cpu_count', unreadable)
        with parallel_config(backend='threading'), pytest.raises(cp.CheckpointError, match='identity changed'):
            with session(tmp_path, model, 1, resume=True):
                pytest.fail('Resumed threaded folds under an unreadable worker capacity')


def test_invalid_cpu_configuration_during_fold_policy_selection(monkeypatch):
    monkeypatch.setenv('LOKY_MAX_CPU_COUNT', 'invalid')
    with parallel_config(backend='threading'), pytest.raises(ValueError):
        cp._fold_joblib_policy()


def test_thread_lifecycle_hook_changes_policy_before_complete_or_partial_replay(tmp_path, monkeypatch):
    method = ThreadingBackend.start_call

    def forward(backend):
        return method(backend)

    model = FoldJobsClassifier()
    with session(tmp_path / 'ordinary', model, 1) as store:
        threaded = store.identity['fold_joblib']
        assert threaded['backend'] == 'threading'
        assert store.search({}).checkpoint_summary_['new_folds'] == 2
        saved = {p: p.read_bytes() for p in (store.folder / 'folds').glob('*.json')}
        with monkeypatch.context() as changed:
            changed.setattr(ThreadingBackend, 'start_call', forward)
            with pytest.raises(cp.CheckpointError, match='threading backend'):
                cp._check_fold_capacity(threaded)
            with pytest.raises(cp.CheckpointError, match='Fold joblib policy changed'):
                store.search({})
    with monkeypatch.context() as changed:
        changed.setattr(ThreadingBackend, 'start_call', forward)
        for complete in (True, False):
            if not complete:
                omitted = next(iter(saved))
                omitted.rename(tmp_path / 'omitted.json')
            with pytest.raises(cp.CheckpointError, match='identity changed'):
                with session(tmp_path / 'ordinary', model, 1, resume=True):
                    pytest.fail('Resumed after the threading policy changed')
            assert all(p.read_bytes() == data for p, data in saved.items() if p.exists())
        with session(tmp_path / 'inline', FoldJobsClassifier(explicit_workers=False), 1) as store:
            assert store.identity['fold_joblib'] == {'backend': 'sequential'}
            assert store.search({}).checkpoint_summary_['new_folds'] == 2
            assert store.search({}).checkpoint_summary_['reused_folds'] == 2


def test_modified_sequential_backend_cannot_admit_or_reuse_strict_kernel_folds(tmp_path, monkeypatch):
    original = SequentialBackend.effective_n_jobs

    def force_threads(backend, n_jobs):
        return 2 if n_jobs == 2 else original(backend, n_jobs)

    model = laplacian(1., n_jobs=2)
    threaded = cp._fold_joblib_policy()
    assert threaded['backend'] == 'threading'
    with monkeypatch.context() as changed:
        changed.setattr(SequentialBackend, 'effective_n_jobs', force_threads)
        with pytest.raises(cp.CheckpointError, match='standard sequential backend'):
            cp._fold_joblib_policy()
        with pytest.raises(cp.CheckpointError, match='standard sequential backend'):
            cp._check_fold_capacity(threaded)
    with np.errstate(under='raise'):
        policy = cp._fold_joblib_policy()
        assert policy == {'backend': 'sequential'}
        with monkeypatch.context() as changed:
            changed.setattr(SequentialBackend, 'effective_n_jobs', force_threads)
            with pytest.raises(cp.CheckpointError, match='standard sequential backend'):
                cp._check_fold_capacity(policy)
            with pytest.raises(cp.CheckpointError, match='standard sequential backend'):
                with session(tmp_path, model, 1) as store:
                    store.search({})
            assert not list(tmp_path.rglob('folds/*.json'))
        with session(tmp_path, model, 1) as store:
            with pytest.raises(FloatingPointError, match='underflow'):
                store.search({})


def test_changed_pair_capacity_blocks_fold_reuse_with_same_joblib_count(tmp_path, monkeypatch):
    import ensemble_dwd.multiclass as multiclass

    # A process affinity change can affect OvO while joblib observes the same count.
    capacity = 1
    monkeypatch.setattr(cp, 'cpu_count', lambda: 4)
    monkeypatch.setattr(cp, 'available_worker_cpus', lambda: capacity)
    monkeypatch.setattr(multiclass, 'available_worker_cpus', lambda: capacity)
    x = np.arange(72.).reshape(36, 2)
    y = np.repeat([0, 1, 2], [18, 12, 6])
    folds = list(StratifiedKFold(2).split(x, y))
    model = OvOClassifier(laplacian(1e-4), n_jobs=-1)

    with cp.CheckpointedCV(tmp_path, model, x, y, folds) as store:
        policy = store.identity['fold_joblib']
        assert policy == {'backend': 'threading', 'cpu_count': 4, 'pair_worker_cpus': 1}
        assert store.search({}).checkpoint_summary_['new_folds'] == 2
        saved = {p: p.read_bytes() for p in (store.folder / 'folds').glob('*.json')}
        assert len(saved) == 2
        assert store.search({}).checkpoint_summary_['reused_folds'] == 2
        capacity = 2
        with pytest.raises(cp.CheckpointError, match='pair fitting'):
            cp._check_fold_capacity(policy)
        with pytest.raises(cp.CheckpointError, match='Fold joblib policy changed'):
            store.search({})
    with pytest.raises(cp.CheckpointError, match='identity changed'):
        with cp.CheckpointedCV(tmp_path, model, x, y, folds, resume=True):
            pytest.fail('Reused folds with a different pair-fitting capacity')
    assert all(p.read_bytes() == data for p, data in saved.items())


def test_replaced_kernel_resolver_blocks_fresh_and_replayed_strict_folds(tmp_path, monkeypatch):
    from sklearn.metrics import pairwise

    model = laplacian(1., n_jobs=2)
    x = np.arange(8, dtype=float)[:, None] / 10
    folds = [(np.arange(4), [4, 5]), (np.arange(6), [6, 7])]
    y = np.tile([0, 1], 4)
    original = pairwise.effective_n_jobs
    def widen(n_jobs):
        return 2 if n_jobs == 2 else original(n_jobs)

    def open_run(name, data, resume=False):
        return cp.CheckpointedCV(tmp_path / name, model, data, y, folds,
                                 resume=resume, error_policy='raise')

    with np.errstate(under='raise'):
        with open_run('complete', x) as store:
            assert store.search({}).checkpoint_summary_['new_folds'] == 2
            completed = {p: p.read_bytes() for p in (store.folder / 'folds').glob('*.json')}
            with monkeypatch.context() as changed:
                changed.setattr(pairwise, 'effective_n_jobs', widen)
                with pytest.raises(cp.CheckpointError, match='sequential kernel dispatch'):
                    store.search({})
        far = x.copy()
        far[6:] += 1000.  # Only the second validation fold underflows.
        with open_run('partial', far) as store, pytest.raises(FloatingPointError, match='underflow'):
            store.search({})
        retained, = (store.folder / 'folds').glob('*.json')
        before = retained.read_bytes()
        with monkeypatch.context() as changed:
            changed.setattr(pairwise, 'effective_n_jobs', widen)
            for name, data, resume in [('fresh', far, False), ('complete', x, True), ('partial', far, True)]:
                with pytest.raises(cp.CheckpointError, match='sequential kernel dispatch'):
                    with open_run(name, data, resume) as run:
                        run.search({})
        assert not list((tmp_path / 'fresh').rglob('folds/*.json'))
        with open_run('partial', far, True) as store, pytest.raises(FloatingPointError, match='underflow'):
            store.search({})
        assert list((store.folder / 'folds').glob('*.json')) == [retained]
        assert retained.read_bytes() == before
        with open_run('complete', x, True) as store:
            assert store.search({}).checkpoint_summary_['reused_folds'] == 2
        assert all(p.read_bytes() == data for p, data in completed.items())


def test_opaque_named_thread_dispatch_allows_only_verified_inline_folds(tmp_path, monkeypatch):
    from sklearn.metrics import pairwise

    model = laplacian(1e-4, n_jobs=2)
    with session(tmp_path / 'saved', model, 1) as store:
        policy = dict(store.identity['fold_joblib'])
        assert policy['backend'] == 'threading'
        expected = store.search({}).cv_results_['mean_test_score']
        saved = {p: p.read_bytes() for p in (store.folder / 'folds').glob('*.json')}
        assert len(saved) == 2

    class DifferentExecutor(pairwise.Parallel):
        def __call__(self, tasks):
            raise RuntimeError('alternate sklearn kernel executor')

    with monkeypatch.context() as changed:
        changed.setattr(pairwise, 'Parallel', DifferentExecutor)
        with parallel_config(backend='threading'), pytest.raises(RuntimeError, match='alternate sklearn'):
            model.fit(X, Y)
        backend = ThreadingBackend(nesting_level=1)
        with parallel_config(backend=backend, n_jobs=1), pytest.raises(cp.CheckpointError, match='named-kernel dispatch'):
            cp._check_fold_capacity(policy, backend=backend)
        for complete in (True, False):
            if not complete:
                next(iter(saved)).rename(tmp_path / 'withheld.json')
            with pytest.raises(cp.CheckpointError, match='fold_joblib'):
                with session(tmp_path / 'saved', model, 1, resume=True):
                    pytest.fail('Replayed threaded folds under different kernel dispatch.')
            assert all(p.read_bytes() == data for p, data in saved.items() if p.exists())
        with session(tmp_path / 'inline', model, 1) as store:
            assert store.identity['fold_joblib'] == {'backend': 'sequential'}
            result = store.search({})
            np.testing.assert_array_equal(result.cv_results_['mean_test_score'], expected)
            assert store.search({}).checkpoint_summary_['reused_folds'] == 2
    with session(tmp_path / 'saved', model, 1, resume=True) as store:
        assert store.search({}).checkpoint_summary_['reused_folds'] == 1


class CreatesStockEnsemble(ClassifierMixin, BaseEstimator):
    """Construct the child inside fit so a fold cannot rewrite its parameters."""
    def __init__(self, kernel_jobs=2):
        self.kernel_jobs = kernel_jobs

    def fit(self, X, y):
        self.model_ = EnsembleKernelDWD(
            M=2, theta=.5, sv_selection_ratio=.35, kernel='laplacian', gamma=1.,
            kernel_kws={'n_jobs': self.kernel_jobs}, base_jobs=2, random_state=0, stopping='fixed', max_iter=2,
        ).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


@pytest.mark.parametrize('jobs,grouped', [(1, False), (2, True)])
def test_stock_base_workers_preserve_delegated_kernel_policy(tmp_path, jobs, grouped):
    x = np.array([0., 0., .1, .1, .2, .2, 1000., 1000., 0., 0., 0., 0.])[:, None]
    folds = [(np.arange(8), np.array(valid)) for valid in ([8, 9], [10, 11])]
    with parallel_config(backend='threading', n_jobs=2, require='sharedmem'), np.errstate(under='raise'):
        with cp.CheckpointedCV(tmp_path, CreatesStockEnsemble(), x, Y, folds, jobs=jobs,
                               reuse_equivalent_folds=grouped, error_policy='raise') as store:
            with pytest.raises(FloatingPointError, match='underflow'):
                store.search({})
            assert not list((store.folder / 'folds').glob('*.json'))


def test_explicit_parallel_kernel_and_base_counts_remain_usable_together():
    x = np.array([0., 0., .1, .1, .2, .2, 1000., 1000.])[:, None]
    with threadpool_limits(1), parallel_config(backend='threading', n_jobs=2), np.errstate(under='raise'):
        fitted = CreatesStockEnsemble().fit(x, Y[:8]).model_
        assert fitted.base_execution_['effective_jobs'] == 2
        # An implicit kernel width stays at one inside each private worker.
        with pytest.raises(FloatingPointError, match='underflow'):
            CreatesStockEnsemble(kernel_jobs=None).fit(x, Y[:8])


@pytest.mark.parametrize('kernel_options', [{}, {'n_jobs': 2}])
def test_cache_from_threaded_kernel_cannot_suppress_inline_error(tmp_path, kernel_options):
    x = np.array([0., .02, .04, .06, .08, .10, .12, .14, 1000., 1000.01, .05, .09])[:, None]
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1])
    train = np.arange(10)
    folds = [(rows, np.array([10, 11])) for rows in (train, train[:8])]
    model = EnsembleKernelDWD(
        M=1, theta=1., sv_selection_ratio=.6, kernel='laplacian', gamma=1.,
        kernel_kws=kernel_options, base_jobs=1, random_state=42, stopping='fixed', max_iter=2,
        cache_dir=str(tmp_path / 'cache'),
    )
    with threadpool_limits(1), np.errstate(under='raise'):
        with parallel_config(backend='threading', n_jobs=2):
            assert not model.fit(x[train], y[train]).cache_hit_
            assert model.fit(x[train], y[train]).cache_hit_
        with parallel_config(backend='sequential'), pytest.raises(FloatingPointError, match='underflow'):
            model.fit(x[train], y[train])
        with cp.CheckpointedCV(tmp_path / 'run', model, x, y, folds, jobs=1,
                               reuse_equivalent_folds=False, error_policy='raise') as store:
            with pytest.raises(FloatingPointError, match='underflow'):
                store.search({})
            assert not list((store.folder / 'folds').glob('*.json'))
