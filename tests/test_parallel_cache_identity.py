"""Cache identity follows the effective base execution policy."""

from collections import OrderedDict, defaultdict
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from joblib import Parallel, delayed, parallel_config
from joblib.parallel import ThreadingBackend
from threadpoolctl import threadpool_limits

from ensemble_dwd import EnsembleKernelDWD
from ensemble_dwd._cache import _cached_base_stage
from ensemble_dwd._parallel_base import eligibility, kernel_jobs


def _background(call):
    values, errors = [], []

    def run():
        try:
            values.append(call())
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join(timeout=60)
    if worker.is_alive():
        raise AssertionError("Background cache check did not finish.")
    if errors:
        raise errors[0]
    return values[0]


def _constant_kernel(X, Y):
    return np.ones((len(X), len(Y)))


class MisleadingOptions(dict):
    def get(self, key, default=None):
        return 1 if key == 'n_jobs' else super().get(key, default)


class ParallelCacheIdentityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.limiter = threadpool_limits(1)
        self.addCleanup(self.limiter.restore_original_limits)
        rng = np.random.RandomState(317)
        self.X = rng.normal(size=(120, 6))
        self.y = np.tile([0, 1], 60)
        self.subsets = [np.arange(start, start + 24) for start in (0, 24, 48, 72)]

    def model(self, **options):
        settings = dict(M=4, theta=.2, sv_selection_ratio=1., lambd=.05,
                        gamma=.1, random_state=17, max_iter=8, stopping="fixed",
                        base_jobs=4, cache_dir=self.directory.name)
        settings.update(options)
        return EnsembleKernelDWD(**settings)

    def background_fit(self, model):
        def fit():
            # AOCL foreign-thread numerical work is qualified only at native
            # one here. Native-N identity is tested separately without fits.
            with threadpool_limits(1):
                return model.fit(self.X, self.y)
        return _background(fit)

    def test_same_requested_jobs_separate_main_and_background_entries(self):
        main = self.model().fit(self.X, self.y)
        background = self.background_fit(self.model())
        self.assertFalse(main.cache_hit_)
        self.assertFalse(background.cache_hit_)
        self.assertNotEqual(main.cache_key_, background.cache_key_)
        self.assertEqual(main.base_execution_["effective_jobs"], 4)
        self.assertEqual(background.base_execution_["effective_jobs"], 1)
        main_again = self.model().fit(self.X, self.y)
        background_again = self.background_fit(self.model())
        self.assertTrue(main_again.cache_hit_)
        self.assertTrue(background_again.cache_hit_)
        self.assertEqual(main.cache_key_, main_again.cache_key_)
        self.assertEqual(background.cache_key_, background_again.cache_key_)
        for other in (background, main_again, background_again):
            np.testing.assert_array_equal(main.selected_indices_, other.selected_indices_)
            np.testing.assert_array_equal(main.predict(self.X), other.predict(self.X))
            np.testing.assert_allclose(main.consensus_scores_, other.consensus_scores_,
                                       rtol=1e-10, atol=1e-10)
        self.assertIsNot(main.final_estimator_, main_again.final_estimator_)

    def _base_result(self, model, kernel_kws=None):
        return model._base_result(self.X, self.y, np.array([0, 1]), self.subsets,
                                  {"gamma": .1} if kernel_kws is None else kernel_kws)

    def test_mocked_native_many_provenance_cannot_hide_execution_policy(self):
        observed, computed = [], []

        def capture(directory, key_data, compute, **kwargs):
            observed.append(key_data["parameters"].copy())
            return _cached_base_stage(directory, key_data, compute, **kwargs)

        def compute(model, *unused):
            origin = "main" if threading.current_thread() is threading.main_thread() else "background"
            computed.append(origin)
            return {"origin": origin}

        # Both callers report the same parent runtime. Only main-thread base
        # dispatch would reduce it to native one; no native-N child fit runs.
        provenance = {"pools": [{"num_threads": 8, "internal_api": "fixture"}]}
        with patch("ensemble_dwd.estimator._runtime_provenance", return_value=provenance), \
                patch("ensemble_dwd.estimator._cached_base_stage", side_effect=capture), \
                patch.object(EnsembleKernelDWD, "_base_stage", compute):
            main = self._base_result(self.model())
            background = _background(lambda: self._base_result(self.model()))
            main_again = self._base_result(self.model())
            background_again = _background(lambda: self._base_result(self.model()))
        self.assertEqual(computed, ["main", "background"])
        self.assertFalse(main[1])
        self.assertFalse(background[1])
        self.assertTrue(main_again[1])
        self.assertTrue(background_again[1])
        self.assertNotEqual(main[2], background[2])
        self.assertEqual(main[0], {"origin": "main"})
        self.assertEqual(background[0], {"origin": "background"})
        self.assertEqual(observed[0]["base_execution_resolved"], dict(
            policy="ordered-native-one-v1", effective_jobs=4, native_threads=1))
        self.assertEqual(observed[1]["base_execution_resolved"], dict(
            policy="sequential-caller-native-v1", effective_jobs=1, native_threads="caller"))

    def test_default_sequential_key_semantics_do_not_depend_on_python_thread(self):
        observed = []

        def capture(directory, key_data, compute, **kwargs):
            observed.append(key_data["parameters"].copy())
            return _cached_base_stage(directory, key_data, compute, **kwargs)

        with patch("ensemble_dwd.estimator._runtime_provenance", return_value={"native": 1}), \
                patch("ensemble_dwd.estimator._cached_base_stage", side_effect=capture), \
                patch.object(EnsembleKernelDWD, "_base_stage", return_value={"same": True}) as base:
            main = self._base_result(self.model(base_jobs=1))
            background = _background(lambda: self._base_result(self.model(base_jobs=1)))
        self.assertEqual(base.call_count, 1)
        self.assertFalse(main[1])
        self.assertTrue(background[1])
        self.assertEqual(main[2], background[2])
        self.assertTrue(all("base_execution_resolved" not in params for params in observed))

    def test_cache_records_actual_implicit_kernel_width_in_each_base_path(self):
        widths = []

        def capture(directory, key_data, compute, **kwargs):
            widths.append(key_data["provenance"]["kernel_jobs"])
            return _cached_base_stage(directory, key_data, compute, **kwargs)

        def fit(jobs):
            with parallel_config(backend='threading', n_jobs=jobs):
                return self._base_result(self.model())

        with patch("ensemble_dwd.estimator._runtime_provenance", return_value={"native": 1}), \
                patch("ensemble_dwd.estimator._cached_base_stage", side_effect=capture), \
                patch.object(EnsembleKernelDWD, "_base_stage", return_value={"value": 1}):
            main = fit(2)
            self.assertTrue(fit(3)[1])
            background = _background(lambda: fit(2))
            self.assertFalse(background[1])
            self.assertTrue(_background(lambda: fit(2))[1])
            self.assertNotEqual(main[2], background[2])
        self.assertEqual(widths, [1, 1, 2, 2])

    def test_custom_backend_keeps_its_dispatch_and_bypasses_cache(self):
        class CappedBackend(ThreadingBackend):
            def effective_n_jobs(self, n_jobs):
                return min(2, super().effective_n_jobs(n_jobs))

        model = self.model()
        with parallel_config(backend=CappedBackend(), n_jobs=4), \
                patch.object(EnsembleKernelDWD, "_base_stage", return_value={"value": 1}):
            self.assertFalse(eligibility(model, {}, EnsembleKernelDWD._make_estimator)[0])
            _, hit, key, reason = self._base_result(model)
            self.assertFalse(hit)
            self.assertIsNone(key)
            self.assertIn("custom kernel joblib dispatch", reason)

    def test_narrow_relative_kernel_request_resolves_two_actual_jobs(self):
        from dwd.gen_kern_dwd import KernGDWD

        caller = threading.get_ident()
        observed = []
        original = KernGDWD.fit
        count = np.int8(-128)
        model = self.model(M=1, theta=1., kernel='laplacian', kernel_kws={'n_jobs': count}, base_jobs=2)

        def fitted(child, *args, **kwargs):
            if threading.get_ident() != caller:
                width = kernel_jobs(child.kernel_kws)
                self.assertEqual(width, 2)
                barrier = threading.Barrier(2)

                def rendezvous():
                    barrier.wait(timeout=10)
                    return threading.get_ident()

                observed.extend(Parallel(n_jobs=width)(delayed(rendezvous)() for _ in range(2)))
            return original(child, *args, **kwargs)

        # 129 + 1 - 128 is two. Only the reported topology is synthetic.
        with patch('dwd.runtime._affinity_cpu_count', return_value=129), \
                patch('dwd.runtime._joblib_cpu_count', return_value=129), \
                parallel_config(backend='threading', n_jobs=count), patch.object(KernGDWD, 'fit', fitted):
            self.assertEqual(kernel_jobs({}), 2)
            self.assertEqual(kernel_jobs({}, private_base=True), 1)
            self.assertEqual(kernel_jobs({'n_jobs': count}, private_base=True), 2)
            self.assertFalse(model.fit(self.X, self.y).cache_hit_)
            self.assertTrue(model.fit(self.X, self.y).cache_hit_)
        self.assertEqual(len(observed), 2)
        self.assertEqual(len(set(observed)), 2)
        self.assertIs(type(model.kernel_kws['n_jobs']), np.int8)

    def test_relative_kernel_cache_tracks_the_process_cpu_budget(self):
        with parallel_config(backend='threading', n_jobs=-1), \
                patch.dict('os.environ', LOKY_MAX_CPU_COUNT='4'), \
                patch('dwd.runtime._joblib_cpu_count', return_value=4), \
                patch('dwd.runtime._affinity_cpu_count', return_value=1) as affinity:
            for bases in (1, 2):
                options = dict(kernel='laplacian', kernel_kws={'n_jobs': -1}, base_jobs=bases)
                with self.subTest(base_jobs=bases):
                    affinity.return_value = 1
                    self.assertEqual(kernel_jobs({}), 1)
                    single = self.model(**options).fit(self.X, self.y)
                    self.assertFalse(single.cache_hit_)
                    self.assertTrue(self.model(**options).fit(self.X, self.y).cache_hit_)
                    affinity.return_value = 2
                    self.assertEqual(kernel_jobs({}), 2)
                    self.assertEqual(kernel_jobs({}, private_base=True), 1)
                    wider = self.model(**options).fit(self.X, self.y)
                    self.assertFalse(wider.cache_hit_)
                    self.assertNotEqual(single.cache_key_, wider.cache_key_)
                    self.assertTrue(self.model(**options).fit(self.X, self.y).cache_hit_)

    def test_overridden_stock_backend_retains_its_own_integer_protocol(self):
        backend = ThreadingBackend()
        def custom_count(request):
            raise AssertionError("A custom resolver must not be probed for a cache or base worker")

        backend.effective_n_jobs = custom_count
        with parallel_config(backend=backend, n_jobs=np.int8(-128)):
            self.assertIsNone(kernel_jobs({}))
            self.assertIsNone(kernel_jobs({'n_jobs': np.int8(-128)}, private_base=True))

    def test_custom_mapping_cannot_reuse_threaded_laplacian_scores_inline(self):
        X = np.array([0., .02, .04, .06, .08, .10, .12, .14, 1000., 1000.01])[:, None]
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 0])
        for options in (MisleadingOptions(n_jobs=2), MisleadingOptions()):
            with self.subTest(options=options), np.errstate(under='raise'):
                model = self.model(M=1, theta=1., sv_selection_ratio=.6, kernel='laplacian',
                                   gamma=1., kernel_kws=options, base_jobs=1, random_state=42, max_iter=2)
                with parallel_config(backend='sequential'), self.assertRaisesRegex(FloatingPointError, 'underflow'):
                    model.fit(X, y)
                with parallel_config(backend='threading', n_jobs=2):
                    for _ in range(2):
                        model.fit(X, y)
                        self.assertFalse(model.cache_hit_)
                        self.assertIsNone(model.cache_key_)
                        self.assertIn('custom kernel keyword mapping', model.cache_status_)
                with parallel_config(backend='sequential'), self.assertRaisesRegex(FloatingPointError, 'underflow'):
                    model.fit(X, y)
        self.assertFalse(list(Path(self.directory.name).rglob('*.joblib')))

    def test_custom_kernel_mapping_keeps_uncached_base_fits_on_caller(self):
        X = np.array([0., 0., .1, .1, .2, .2, 1000., 1000.])[:, None]
        y = np.tile([0, 1], 4)
        model = self.model(M=2, theta=.5, sv_selection_ratio=.35, kernel='laplacian',
                           gamma=1., kernel_kws=MisleadingOptions(n_jobs=2), base_jobs=2,
                           random_state=0, max_iter=2, cache_dir=None)
        with parallel_config(backend='threading', n_jobs=2), np.errstate(under='raise'):
            model.fit(X, y)
            self.assertEqual(model.base_execution_['effective_jobs'], 1)

    def test_only_recognized_maps_with_plain_keys_are_inspected_for_dispatch(self):
        class UnreadableOptions(dict):
            def get(self, *args):
                raise AssertionError("custom lookup")
            def values(self):
                raise AssertionError("custom values")
            def __iter__(self):
                raise AssertionError("custom iteration")

        class CustomKey(str):
            pass

        model = self.model()
        customized = OrderedDict(n_jobs=2)
        customized.get = UnreadableOptions().get
        for options in (UnreadableOptions(n_jobs=1), {CustomKey('n_jobs'): 1}, customized):
            self.assertIsNone(kernel_jobs(options))
            self.assertFalse(eligibility(model, options, EnsembleKernelDWD._make_estimator)[0])
            with patch.object(EnsembleKernelDWD, "_base_stage", return_value={"value": 1}):
                _, hit, key, reason = self._base_result(model, options)
            self.assertFalse(hit)
            self.assertIsNone(key)
            self.assertIn('custom kernel keyword mapping', reason)
        for options in (dict(n_jobs=1), OrderedDict(n_jobs=1), defaultdict(int, n_jobs=1)):
            self.assertEqual(kernel_jobs(options), 1)
            self.assertTrue(eligibility(model, options, EnsembleKernelDWD._make_estimator)[0])

    def test_instance_custom_factory_bypasses_cache(self):
        model = self.model()
        model._make_estimator = lambda kws: None
        self.assertEqual(eligibility(model, {}, EnsembleKernelDWD._make_estimator),
                         (False, "custom learner factory"))
        with patch.object(EnsembleKernelDWD, "_base_stage", return_value={"custom": True}) as base, \
                patch("ensemble_dwd.estimator._runtime_provenance") as provenance:
            for unused in range(2):
                result, hit, key, status = self._base_result(model)
                self.assertEqual(result, {"custom": True})
                self.assertFalse(hit)
                self.assertIsNone(key)
                self.assertEqual(status, "bypassed: custom learner factory")
        self.assertEqual(base.call_count, 2)
        provenance.assert_not_called()

    def test_subclass_and_callable_fallbacks_still_bypass_cache(self):
        class Custom(EnsembleKernelDWD):
            pass

        cases = [
            (Custom(**self.model().get_params()), {}, "bypassed: custom estimator subclass"),
            (self.model(kernel=_constant_kernel), {}, "bypassed: callable kernel or keyword"),
            (self.model(), {"callback": _constant_kernel}, "bypassed: callable kernel or keyword"),
        ]
        with patch.object(EnsembleKernelDWD, "_base_stage", return_value={"fallback": True}), \
                patch("ensemble_dwd.estimator._runtime_provenance") as provenance:
            for model, kernel_kws, expected in cases:
                with self.subTest(reason=expected):
                    result, hit, key, status = self._base_result(model, kernel_kws)
                    self.assertEqual(result, {"fallback": True})
                    self.assertFalse(hit)
                    self.assertIsNone(key)
                    self.assertEqual(status, expected)
        provenance.assert_not_called()


if __name__ == "__main__":
    unittest.main()
