"""Final prediction follows the wrapper's current memory bound without mutation."""

import pickle
from functools import wraps
from importlib.util import module_from_spec
import sys
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone

from dwd.gen_kern_dwd import KernGDWD
from ensemble_dwd import EnsembleKernelDWD
import ensemble_dwd.estimator as estimator_module


class OlderChild:
    def __init__(self):
        self.prediction_batch_size = 1
        self.calls = []

    def decision_function(self, X):
        self.calls.append(len(X))
        return X[:, 0]


class OverrideChild(OlderChild):
    def decision_function(self, X, *, prediction_batch_size="omitted"):
        self.calls.append((len(X), prediction_batch_size))
        return X[:, 0]


def wrapper(child, batch_size):
    model = EnsembleKernelDWD(prediction_batch_size=batch_size)
    model.classes_ = np.array(["a", "b"])
    model.n_features_in_ = 1
    model.final_estimator_ = child
    return model


class PredictionBatchControlTests(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(7, dtype=float).reshape(-1, 1) - 3

    def test_batch_only_hook_present_before_import_receives_its_declared_keywords(self):
        calls = []

        @wraps(KernGDWD.decision_function)
        def batch_only(self, X, *, prediction_batch_size):
            calls.append(prediction_batch_size)
            return X[:, 0]

        spec = estimator_module.__spec__
        with patch.object(KernGDWD, "decision_function", batch_only):
            fresh = module_from_spec(spec)
            spec.loader.exec_module(fresh)
            model = fresh.EnsembleKernelDWD(prediction_batch_size=3, prediction_jobs=2)
            model.n_features_in_ = 1
            model.final_estimator_ = KernGDWD()
            assert_array_equal(model.decision_function(self.X), self.X[:, 0])
        self.assertEqual(calls, [3])

    def test_explicit_override_and_none_do_not_modify_child_setting(self):
        child = OverrideChild()
        model = wrapper(child, 3)
        assert_array_equal(model.decision_function(self.X), self.X[:, 0])
        model.set_params(prediction_batch_size=None)
        assert_array_equal(model.decision_function(self.X), self.X[:, 0])
        model.set_params(prediction_batch_size=2)
        assert_array_equal(model.predict(self.X), np.where(self.X[:, 0] > 0, "b", "a"))
        self.assertEqual(child.calls, [(7, 3), (7, None), (7, 2)])
        self.assertEqual(child.prediction_batch_size, 1)

    def test_older_or_custom_child_receives_bounded_rows_without_new_keyword(self):
        child = OlderChild()
        model = wrapper(child, 3)
        assert_array_equal(model.decision_function(self.X), self.X[:, 0])
        self.assertEqual(child.calls, [3, 3, 1])
        self.assertEqual(child.prediction_batch_size, 1)
        child.calls.clear()
        model.set_params(prediction_batch_size=None)
        assert_array_equal(model.decision_function(self.X), self.X[:, 0])
        self.assertEqual(child.calls, [7])
        self.assertEqual(child.prediction_batch_size, 1)

    def test_invalid_postfit_setting_is_rejected_before_any_child_call(self):
        for child in (OlderChild(), OverrideChild()):
            model = wrapper(child, 3)
            for invalid in (0, -1, True, np.bool_(False), 1.5, "2", []):
                with self.subTest(child=type(child).__name__, invalid=invalid):
                    model.prediction_batch_size = invalid
                    with self.assertRaisesRegex(ValueError, "prediction_batch_size"):
                        model.decision_function(self.X)
                    self.assertEqual(child.calls, [])

    def test_numpy_integer_size_bounds_each_compatibility_call(self):
        query = np.arange(300, dtype=float).reshape(-1, 1)
        for size in (np.int8(64), np.uint8(64)):
            with self.subTest(dtype=size.dtype):
                child = OlderChild()
                assert_array_equal(wrapper(child, size).decision_function(query), query[:, 0])
                self.assertEqual(child.calls, [64, 64, 64, 64, 44])

    def test_real_child_typeerror_is_not_retried_as_an_older_interface(self):
        class FailingChild(OverrideChild):
            def decision_function(self, X, *, prediction_batch_size=None):
                self.calls.append(prediction_batch_size)
                raise TypeError("intentional scoring error")
        child = FailingChild()
        with self.assertRaisesRegex(TypeError, "intentional scoring error"):
            wrapper(child, 3).decision_function(self.X)
        self.assertEqual(child.calls, [3])
        self.assertEqual(child.prediction_batch_size, 1)

    def test_invalid_child_scores_remain_rejected_in_compatibility_batches(self):
        class InvalidChild(OlderChild):
            def decision_function(self, X):
                return np.full(len(X), np.nan)
        with self.assertRaisesRegex(FloatingPointError, "finite decision"):
            wrapper(InvalidChild(), 3).decision_function(self.X)

    def test_real_final_model_uses_updated_batching_and_preserves_fitted_state(self):
        model = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., lambd=.1,
            gamma=.5, max_iter=3, stopping="fixed", prediction_batch_size=1,
            random_state=7).fit(self.X, np.where(self.X[:, 0] > 0, 1, -1))
        child = model.final_estimator_
        before = pickle.dumps(child)
        reference = model.decision_function(self.X)
        for setting, expected in ((3, [3, 3, 1]), (None, [7]), (2, [2, 2, 2, 1])):
            model.prediction_batch_size = setting
            calls = []
            original = child._compute_kernel

            def capture(X):
                calls.append(len(X))
                return original(X)

            with patch.object(child, "_compute_kernel", side_effect=capture):
                actual = model.decision_function(self.X)
            self.assertEqual(calls, expected)
            assert_allclose(actual, reference, atol=1e-14, rtol=1e-14)
            self.assertEqual(pickle.dumps(child), before)
            self.assertEqual(child.prediction_batch_size, 1)

    def test_worker_budget_applies_only_to_final_prediction_without_mutation(self):
        model = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., lambd=.1,
            gamma=.5, max_iter=3, stopping="fixed", prediction_batch_size=2,
            prediction_jobs=np.int64(2)).fit(self.X, np.where(self.X[:, 0] > 0, 1, -1))
        self.assertEqual(clone(model).get_params()["prediction_jobs"], 2)
        child = model.final_estimator_
        self.assertEqual(child.prediction_jobs, 1)
        self.assertEqual(model.estimators_[0].prediction_jobs, 1)
        before = pickle.dumps(child)
        calls = []
        code = child.decision_function.__code__

        def observe(frame, event, arg):
            if event == "call" and frame.f_code is code:
                calls.append((frame.f_locals["prediction_batch_size"],
                              frame.f_locals["prediction_jobs"]))

        previous = sys.getprofile()
        sys.setprofile(observe)
        try:
            scores = model.decision_function(self.X, prediction_jobs=1)
            assert_array_equal(model.decision_function(self.X), scores)
            assert_array_equal(model.predict(self.X), model.classes_[(scores > 0).astype(int)])
            model.set_params(prediction_jobs=1)
            model.predict(self.X, prediction_jobs=2)
            model.predict(self.X)
        finally:
            sys.setprofile(previous)
        self.assertEqual(calls, [(2, jobs) for jobs in (1, 2, 2, 2, 1)])
        self.assertEqual(pickle.dumps(child), before)

    def test_legacy_wrapper_and_children_keep_existing_prediction_interfaces(self):
        for child in (OlderChild(), OverrideChild()):
            model = wrapper(child, 3)
            del model.prediction_jobs
            restored = pickle.loads(pickle.dumps(model))
            self.assertEqual(clone(restored).prediction_jobs, 1)
            assert_array_equal(restored.decision_function(self.X), self.X[:, 0])
            restored.set_params(prediction_jobs=2)
            assert_array_equal(restored.decision_function(self.X), self.X[:, 0])
            expected = [(7, 3)] if isinstance(child, OverrideChild) else [3, 3, 1]
            self.assertEqual(restored.final_estimator_.calls, expected * 2)

    def test_worker_override_with_custom_decision_function(self):
        model = wrapper(OverrideChild(), 3)
        calls = []
        def decide(X):
            calls.append(len(X))
            return X[:, 0]
        model.decision_function = decide
        expected = model.predict(self.X)
        np.testing.assert_array_equal(model.predict(self.X, prediction_jobs=2), expected)
        with self.assertRaisesRegex(ValueError, "prediction_jobs"):
            model.predict(self.X, prediction_jobs=0)
        self.assertEqual(calls, [len(self.X)] * 2)

    def test_invalid_worker_limits_raise_at_fit_and_prediction(self):
        for invalid in (0, 3, -1, True, np.bool_(False), 1.0, "2", None, [],
                        np.timedelta64(2, "ns"), np.timedelta64(2, "D")):
            with self.subTest(invalid=invalid):
                model = EnsembleKernelDWD(prediction_jobs=invalid)
                with self.assertRaisesRegex(ValueError, "prediction_jobs"):
                    model.fit(self.X, self.X[:, 0] > 0)
                child = OverrideChild()
                model = wrapper(child, 3).set_params(prediction_jobs=invalid)
                for method in (model.predict, model.decision_function):
                    with self.assertRaisesRegex(ValueError, "prediction_jobs"):
                        method(self.X)
                    with self.assertRaisesRegex(ValueError, "prediction_jobs"):
                        method(self.X, prediction_jobs=invalid)
                self.assertEqual(child.calls, [])


if __name__ == "__main__":
    unittest.main()
