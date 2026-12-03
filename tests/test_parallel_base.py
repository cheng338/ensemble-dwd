import pickle,tempfile,threading,unittest,time,_thread
import os
from pathlib import Path
import signal
import subprocess
import sys
from unittest.mock import patch
import numpy as np
from joblib import effective_n_jobs, parallel_config
from sklearn import config_context, get_config, set_config
from sklearn.base import clone
from threadpoolctl import threadpool_limits,threadpool_info
from dwd.gen_kern_dwd import KernGDWD
from ensemble_dwd import EnsembleKernelDWD,OvOClassifier
from ensemble_dwd import profiling
from profiling_test_support import synthetic_fit_profile
from ensemble_dwd._failure_context import failure_context
import ensemble_dwd._parallel_base as parallel
import ensemble_dwd.estimator as estimator_module


def test_overflow_recovery_uses_private_base_width_and_restores_caller_for_final_fit():
    X = np.tile([[-.1], [.1]], (6, 1))
    y = np.tile([0, 1], 6)
    perm = np.random.RandomState(0).permutation(len(X))
    X[perm[:4], 0] = [-.1, .1, -.1, .1]
    y[perm[:4]] = [0, 1, 0, 1]
    options = dict(M=2, theta=.17, sv_selection_ratio=.8, random_state=0, max_iter=10,
                   kernel='linear', stopping='fixed', base_jobs=2, store_base_estimators=True)
    caller = threading.get_ident()
    recovery_widths, final_widths = [], []
    original_recovery, original_fit = estimator_module._overflow_safe_consensus, KernGDWD.fit

    def recover(*args):
        recovery_widths.append((threading.get_ident(), effective_n_jobs(None)))
        return original_recovery(*args)

    def fit(child, *args, **kwargs):
        if threading.get_ident() == caller:
            final_widths.append(effective_n_jobs(None))
        return original_fit(child, *args, **kwargs)

    with threadpool_limits(1), parallel_config(backend='threading', n_jobs=2):
        first = EnsembleKernelDWD(**options).fit(X, y).estimators_[0]
        scores = first.decision_function([[-.1], [.1]])
        slope = abs(float(scores[1] - scores[0])) / .2
        assert slope > 1.
        X[perm[-1], 0] = (.7 * np.finfo(float).max) / slope
        with patch.object(estimator_module, '_overflow_safe_consensus', recover), patch.object(KernGDWD, 'fit', fit):
            fitted = EnsembleKernelDWD(**options).fit(X, y)
        assert effective_n_jobs(None) == 2
    assert recovery_widths == [(caller, 1)]
    assert final_widths == [2]
    assert np.isfinite(fitted.consensus_scores_).all()
    assert abs(fitted.consensus_scores_[perm[-1]]) > .5 * np.finfo(float).max

def data(n=160,p=12):
    rng=np.random.RandomState(20261019);y=np.tile([0,1],n//2)
    return rng.normal(size=(n,p))*np.where(y[:,None]==0,.7,1.3),y
def model(**kw):
    args=dict(M=5,theta=.2,sv_selection_ratio=.6,lambd=.01,gamma=.05,random_state=51,
        max_iter=10000,stopping='optimality',acceleration='restart',base_jobs=4)
    args.update(kw);return EnsembleKernelDWD(**args)
def fitted_names(m):return [k for k in m.__dict__ if k.endswith('_')]

class ParallelBaseIntegrationTests(unittest.TestCase):
    def setUp(self):self.X,self.y=data();self.limiter=threadpool_limits(4);self.runtime=threadpool_info()
    def tearDown(self):self.assertEqual(threadpool_info(),self.runtime);self.limiter.restore_original_limits()
    def test_numerical_identity_clone_pickle_and_refit(self):
        m=model();fresh=clone(m);self.assertEqual(fresh.base_jobs,4)
        a=m.fit(self.X,self.y);b=model(base_jobs=1).fit(self.X,self.y)
        np.testing.assert_array_equal(a.selected_indices_,b.selected_indices_)
        np.testing.assert_array_equal(a.predict(self.X),b.predict(self.X))
        np.testing.assert_allclose(a.decision_function(self.X),b.decision_function(self.X),rtol=1e-10,atol=1e-10)
        self.assertTrue(all(a.converged_));self.assertEqual(a.base_execution_['effective_jobs'],4)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(a)).predict(self.X),a.predict(self.X))
        old=a.final_estimator_;a.fit(self.X,self.y);self.assertIsNot(old,a.final_estimator_)
        self.assertEqual(len(set(np.concatenate(a.subset_indices_))),len(np.concatenate(a.subset_indices_)))
    def test_old_unfitted_serialized_defaults(self):
        m=model();del m.base_jobs;m=pickle.loads(pickle.dumps(m));self.assertEqual(m.base_jobs,1)
        m.fit(self.X,self.y);self.assertEqual(m.base_execution_['effective_jobs'],1)
    def test_cache_miss_hit_separate_resource_key_fresh_final(self):
        with tempfile.TemporaryDirectory() as d:
            a=model(cache_dir=d).fit(self.X,self.y);self.assertFalse(a.cache_hit_)
            with synthetic_fit_profile() as profile:b=model(cache_dir=d).fit(self.X,self.y)
            self.assertTrue(b.cache_hit_);self.assertEqual(a.cache_key_,b.cache_key_)
            self.assertIsNot(a.final_estimator_,b.final_estimator_)
            self.assertEqual(profile.as_dict()['counts']['reused_base_learners'],5)
            self.assertEqual(profile.as_dict()['counts']['base_fit_completed'],0)
            c=model(cache_dir=d,base_jobs=1).fit(self.X,self.y)
            self.assertFalse(c.cache_hit_);self.assertNotEqual(c.cache_key_,a.cache_key_)
            np.testing.assert_array_equal(a.predict(self.X),b.predict(self.X))
    def test_profile_counts_wall_and_worker_time_are_separate(self):
        clock = profiling.perf_counter
        with synthetic_fit_profile() as p:
            model().fit(self.X, self.y)
        self.assertIs(profiling.perf_counter, clock)
        r=p.as_dict();self.assertEqual(r['counts']['base_fit_completed'],5)
        self.assertEqual(r['counts']['base_scoring_completed'],5);self.assertEqual(r['counts']['final_fit_completed'],1)
        self.assertEqual(len(r['parallel_worker_profiles']),5)
        self.assertNotIn('base_fit',r['stages'])
        self.assertIn('parallel_base_work',r['stages'])
        for profile in [r, *r['parallel_worker_profiles']]:
            elapsed = profile['context_wall_seconds']
            self.assertGreaterEqual(elapsed, 1)
            self.assertEqual(elapsed, int(elapsed))
        self.assertEqual(sum(s['self_seconds'] for s in r['stages'].values()),
                         r['stages']['fit']['inclusive_seconds'])
        self.assertLess(r['stages']['fit']['inclusive_seconds'], r['context_wall_seconds'])
    def test_storage_false_and_jobs_greater_than_M(self):
        m=model(base_jobs=12,store_base_estimators=False).fit(self.X,self.y)
        self.assertIsNone(m.estimators_);self.assertEqual(m.base_execution_['effective_jobs'],5)

    def test_base_workers_scope_configuration_through_fitting_and_scoring(self):
        original_fit = KernGDWD.fit
        original_scores = estimator_module._binary_scores
        caller = threading.get_ident()
        seen = []

        def fit(learner, *args, **kwargs):
            memory = get_config()['working_memory']
            result = original_fit(learner, *args, **kwargs)
            learner.observed_memory_ = memory
            if threading.get_ident() != caller:
                set_config(working_memory=learner.observed_memory_ + 1)
            return result

        def score(learner, *args, **kwargs):
            if threading.get_ident() != caller:
                seen.append((learner.observed_memory_, get_config()['working_memory']))
                set_config(working_memory=83)
            return original_scores(learner, *args, **kwargs)

        with (config_context(working_memory=37), patch.object(KernGDWD, 'fit', fit),
              patch.object(estimator_module, '_binary_scores', score)):
            fitted = model(M=4, base_jobs=2, stopping='fixed', max_iter=5).fit(self.X, self.y)
            self.assertEqual(seen, [(37, 38)] * 4)
            self.assertEqual(fitted.final_estimator_.observed_memory_, 37)
            self.assertEqual(get_config()['working_memory'], 37)
    def test_custom_factory_preserved_sequentially(self):
        calls=[]
        class Custom(EnsembleKernelDWD):
            def _make_estimator(self,kws):calls.append(threading.get_ident());return super()._make_estimator(kws)
        m=Custom(**model().get_params()).fit(self.X,self.y)
        self.assertEqual(m.base_execution_['effective_jobs'],1)
        self.assertEqual(calls,[threading.get_ident()]*6)
    def test_callable_kernel_preserved_sequentially(self):
        from sklearn.metrics.pairwise import rbf_kernel
        def kern(X,Y):return rbf_kernel(X,Y,gamma=.05)
        m=model(kernel=kern).fit(self.X,self.y);self.assertEqual(m.base_execution_['effective_jobs'],1)
    def test_background_outer_thread_preserves_caller_runtime(self):
        box=[]
        def work():
            # Native one is essential on the known AOCL foreign-thread path.
            limiter=threadpool_limits(1)
            try:box.append(model().fit(self.X,self.y))
            finally:limiter.restore_original_limits()
        t=threading.Thread(target=work);t.start();t.join()
        self.assertEqual(len(box),1);self.assertEqual(box[0].base_execution_['effective_jobs'],1)
    def test_multiclass_clones_and_refits(self):
        X,y=data(180);y=np.arange(180)%3
        m=OvOClassifier(model(sv_selection_ratio=1.),n_jobs=1).fit(X,y)
        self.assertEqual(len(m.estimators_),3)
        self.assertTrue(all(x.base_jobs==4 for x in m.estimators_))
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(X),m.predict(X))
    def test_worker_errors_interruptions_metadata_and_cleanup(self):
        original=KernGDWD.fit
        for typ in (ValueError,KeyboardInterrupt):
            counts=[0];lock=threading.Lock();before={t.ident for t in threading.enumerate()};err=None
            def failing(instance,X,y,*args,**kw):
                with lock:counts[0]+=1;number=counts[0]
                if number==1:raise typ('injected worker failure')
                return original(instance,X,y,*args,**kw)
            m=model()
            with synthetic_fit_profile() as p:
                try:
                    with patch.object(KernGDWD,'fit',failing):m.fit(self.X,self.y)
                except BaseException as e:err=e
            self.assertIsInstance(err,typ);self.assertEqual(fitted_names(m),[])
            self.assertEqual({t.ident for t in threading.enumerate()}-before,set())
            context=failure_context(err);self.assertEqual(context['stage'],'base_fit')
            self.assertGreaterEqual(context['base_position'],1);self.assertEqual(context['final_fit_calls_completed'],0)
            self.assertEqual(context['base_fit_calls_completed'],p.as_dict()['counts']['base_fit_completed'])
    def test_failed_cache_not_published(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(KernGDWD,'fit',side_effect=ValueError('fail')):
                with self.assertRaises(ValueError):model(cache_dir=d).fit(self.X,self.y)
            self.assertEqual(list(Path(d).rglob('*.joblib')),[])
    def test_parent_interruption_harvests_completed_workers(self):
        from concurrent.futures import Future
        original=Future.result;interrupted=[False];before={t.ident for t in threading.enumerate()}
        def stop_once(f,*a,**kw):
            if threading.current_thread() is threading.main_thread() and not interrupted[0]:
                interrupted[0]=True
                original(f,*a,**kw)
                raise KeyboardInterrupt('injected parent interruption')
            return original(f,*a,**kw)
        m=model();error=None
        with synthetic_fit_profile() as p:
            try:
                with patch.object(Future,'result',stop_once):m.fit(self.X,self.y)
            except KeyboardInterrupt as e:error=e
        self.assertIsNotNone(error);self.assertEqual(fitted_names(m),[])
        self.assertEqual({t.ident for t in threading.enumerate()}-before,set())
        context=failure_context(error);self.assertEqual(context['stage'],'base_work')
        self.assertEqual(context['base_fit_calls_completed'],p.as_dict()['counts']['base_fit_completed'])
        self.assertGreater(context['base_fit_calls_completed'],0)
    def test_runtime_drift_refuses_without_fitted_state(self):
        original=parallel._runtime;local=threading.local()
        def drift():
            answer=original()
            if threading.current_thread() is not threading.main_thread():
                local.n=getattr(local,'n',0)+1
                if local.n>1:answer[0]=dict(answer[0],version='injected mutation')
            return answer
        m=model()
        with patch.object(parallel,'_runtime',drift):
            with self.assertRaisesRegex(RuntimeError,'runtime changed'):m.fit(self.X,self.y)
        self.assertEqual(fitted_names(m),[])
    def test_bad_jobs_rejected(self):
        for jobs in (True,0,-1,1.5,None):
            with self.assertRaises(ValueError):model(base_jobs=jobs).fit(self.X,self.y)
    def test_real_pending_python_interrupt_cancels_queued_work(self):
        if signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
            # Keep the runner's handler in place while exercising Python's Ctrl-C behavior.
            from process_test_support import popen_python

            child = popen_python(
                ['-B', str(Path(__file__).resolve()), '--pending-interrupt-probe'],
                env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            try:
                output, _ = child.communicate(timeout=30)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate()
            self.assertEqual(child.returncode, 0, output)
            return
        started=threading.Event();lock=threading.Lock();count=[];old=KernGDWD.fit
        def slow(learner,*args,**kwargs):
            if threading.current_thread() is not threading.main_thread():
                with lock:
                    count.append(1)
                    if len(count)==4:started.set()
                time.sleep(.25)
            return old(learner,*args,**kwargs)
        def interrupt():
            if started.wait(timeout=5):_thread.interrupt_main()
        watcher=threading.Thread(target=interrupt);watcher.start();m=model()
        try:
            with patch.object(KernGDWD,'fit',slow),synthetic_fit_profile() as p:
                with self.assertRaises(KeyboardInterrupt) as got:m.fit(self.X,self.y)
        finally:watcher.join()
        self.assertEqual(fitted_names(m),[])
        self.assertEqual(len(count),4)
        self.assertEqual(p.as_dict()['counts']['base_fit_completed'],4)
        self.assertEqual(failure_context(got.exception)['base_fit_calls_completed'],4)
    def test_explicit_backends_and_alternative_kernels(self):
        for backend,kernel in [('cholesky','rbf'),('spectral','rbf'),('lbfgs','rbf'),('cholesky','linear'),('cholesky','poly')]:
            with self.subTest(backend=backend,kernel=kernel):
                settings=dict(backend=backend,kernel=kernel,stopping='fixed',max_iter=10,acceleration=None)
                a=model(**settings).fit(self.X,self.y)
                b=model(base_jobs=1,**settings).fit(self.X,self.y)
                np.testing.assert_array_equal(a.selected_indices_,b.selected_indices_)
                np.testing.assert_array_equal(a.predict(self.X),b.predict(self.X))
                np.testing.assert_allclose(a.consensus_scores_,b.consensus_scores_,atol=1e-9,rtol=1e-9)
                self.assertEqual(a.base_execution_['effective_jobs'],4)


if __name__ == '__main__' and sys.argv[1:] == ['--pending-interrupt-probe']:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    unittest.main(argv=[sys.argv[0]],
                  defaultTest='ParallelBaseIntegrationTests.test_real_pending_python_interrupt_cancels_queued_work')


