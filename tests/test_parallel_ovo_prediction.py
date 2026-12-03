"""Public OvO prediction-worker behavior and backward compatibility."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import pickle
import sys
import sysconfig
import threading

import numpy as np
from numpy.testing import assert_array_equal
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from dwd import _aligned_prediction, kernel_utils
from dwd.gen_kern_dwd import KernGDWD
from ensemble_dwd import EnsembleKernelDWD, OvOClassifier
from ensemble_dwd import _pair_prediction, estimator
from test_multiclass import RecordingBinary, pair_data


def _kernel_model():
    return KernGDWD(kernel="rbf", kernel_kws={"gamma": 0.5},
                    max_iter=5, stopping="fixed")


@pytest.mark.parametrize("jobs", [2, 16])
def test_prediction_budget_preserves_votes_labels_and_batching(jobs):
    labels = np.array([2**63 + 1, 2**63 + 4, 2**63 + 9], dtype=np.uint64)
    X, y = pair_data(labels=labels)
    model = OvOClassifier(_kernel_model(), prediction_batch_size=5).fit(X, y)
    query = X[:17][::-1]
    counts, labels = model.vote_counts(query), model.predict(query)
    model.set_params(prediction_jobs=jobs)
    assert model.n_jobs == 1
    assert clone(model).get_params()["prediction_jobs"] == jobs
    actual = model.vote_counts(query)
    predicted = model.predict(query)
    assert actual.dtype == np.int64
    assert predicted.dtype == y.dtype
    assert_array_equal(actual, counts)
    assert_array_equal(actual.sum(axis=1), np.full(len(query), 3))
    assert_array_equal(predicted, labels)
    assert_array_equal(predicted, model.classes_[actual.argmax(axis=1)])

    # Reusing the estimator with a different class set must score the new pairs.
    model.fit(X[8:], y[8:])
    new_reference = OvOClassifier(_kernel_model(), prediction_batch_size=5).fit(X[8:], y[8:])
    assert len(model.estimators_) == 1
    assert_array_equal(model.vote_counts(query), new_reference.vote_counts(query))
    assert_array_equal(model.predict(query), new_reference.predict(query))


def test_legacy_pickle_defaults_to_one_prediction_worker():
    X, y = pair_data()
    model = OvOClassifier(_kernel_model()).fit(X, y)
    expected = model.predict(X)
    del model.prediction_jobs
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params()["prediction_jobs"] == 1
    assert_array_equal(restored.predict(X), expected)
    assert_array_equal(restored.set_params(prediction_jobs=2).predict(X), expected)


@pytest.fixture
def binary_scoring_threads(monkeypatch):
    # Admit the standalone positive control under pytest's warning recorder.
    monkeypatch.setattr(_aligned_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_aligned_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_aligned_prediction, "cpu_count", lambda: 2)
    seen = []
    code = KernGDWD._kernel_decision_product.__code__

    def observe(frame, event, arg):
        if event == "call" and frame.f_code is code:
            seen.append(threading.get_ident())

    previous, previous_workers = sys.getprofile(), threading.getprofile()
    with threadpool_limits(limits=1):
        threading.setprofile(observe)
        sys.setprofile(observe)
        try:
            yield seen
        finally:
            sys.setprofile(previous)
            threading.setprofile(previous_workers)


class InheritedEnsemble(EnsembleKernelDWD):
    pass


class ForwardingEnsemble(EnsembleKernelDWD):
    def predict(self, X):
        return super().predict(X, prediction_jobs=2)


@pytest.mark.parametrize("child_type", [KernGDWD, EnsembleKernelDWD, InheritedEnsemble,
                                         ForwardingEnsemble, Pipeline])
def test_ovo_budget_applies_to_opted_in_binary_children(child_type, binary_scoring_threads):
    X, y = pair_data()
    X = X.astype(np.float64)
    base = _kernel_model().set_params(prediction_batch_size=2, prediction_jobs=2)
    if child_type is Pipeline:
        binary = Pipeline([("dwd", base)])
    elif child_type is KernGDWD:
        binary = base
    else:
        binary = child_type(M=1, theta=1., sv_selection_ratio=1., lambd=.1,
                            gamma=.5, max_iter=3, stopping="fixed", prediction_jobs=2,
                            prediction_batch_size=2)
    model = OvOClassifier(binary, prediction_jobs=1, prediction_batch_size=5).fit(X, y)
    votes = np.zeros((len(X), len(model.classes_)), dtype=np.int64)
    seen = binary_scoring_threads
    seen.clear()
    for child, (first, second) in zip(model.estimators_, model.class_pair_indices_):
        predictions = child.predict(X)
        votes[:, first] += predictions == 1
        votes[:, second] += predictions == -1
    caller = threading.get_ident()
    assert any(thread != caller for thread in seen)
    seen.clear()
    assert_array_equal(model.vote_counts(X), votes)
    assert_array_equal(model.predict(X), model.classes_[votes.argmax(axis=1)])
    assert set(seen) == {caller}


def test_single_worker_override_caps_custom_score_forwarding(binary_scoring_threads):
    class ForwardingScore(EnsembleKernelDWD):
        def decision_function(self, X):
            return super().decision_function(X)

    X, y = pair_data(n_classes=2)
    X = X.astype(np.float64)
    model = ForwardingScore(M=1, theta=1., sv_selection_ratio=1., gamma=.5,
                            max_iter=3, stopping="fixed", prediction_jobs=2,
                            prediction_batch_size=2).fit(X, y)
    seen = binary_scoring_threads
    caller = threading.get_ident()
    seen.clear()
    reference = model.final_estimator_.decision_function(X, prediction_jobs=2)
    labels = model.classes_[(reference > 0).astype(int)]
    assert any(thread != caller for thread in seen)
    seen.clear()
    assert_array_equal(model.predict(X), labels)
    assert set(seen) == {caller}
    seen.clear()
    assert_array_equal(model.predict(X, prediction_jobs=1), labels)
    assert set(seen) == {caller}

    child = model.final_estimator_.set_params(prediction_jobs=2)
    class ForwardingChild:
        def decision_function(self, X, *, prediction_batch_size):
            return child.decision_function(X, prediction_batch_size=prediction_batch_size)

    model.final_estimator_ = ForwardingChild()
    seen.clear()
    assert_array_equal(model.predict(X), labels)
    assert set(seen) == {caller}


@pytest.mark.parametrize("bad", [True, np.bool_(False), 0, -1, 1.5, None, "2"])
def test_invalid_prediction_budget_is_rejected_at_fit_and_prediction(bad):
    X, y = pair_data()
    model = OvOClassifier(RecordingBinary(), prediction_jobs=bad)
    with pytest.raises(ValueError, match="prediction_jobs"):
        model.fit(X, y)
    model.set_params(prediction_jobs=np.int64(2)).fit(X, y)
    model.set_params(prediction_jobs=bad)
    for method in (model.predict, model.vote_counts):
        with pytest.raises(ValueError, match="prediction_jobs"):
            method(X)


@pytest.mark.parametrize("second_width", [1, 2], ids=["admitted", "mixed-fallback"])
@pytest.mark.parametrize("method_name", ["predict", "vote_counts"])
def test_worker_capacity_controls_where_stock_pairs_score(monkeypatch, second_width, method_name):
    X, y = pair_data()
    model = OvOClassifier(_kernel_model(), prediction_batch_size=5).fit(X, y)
    query = X[:12]
    method = getattr(model, method_name)
    expected = method(query)
    caller = threading.get_ident()
    widths = {}
    lock = threading.Lock()

    class SyntheticBLAS:
        user_api = "blas"
        internal_api = "openblas"

        def get_num_threads(self):
            tid = threading.get_ident()
            if tid == caller:
                return 1
            with lock:
                return widths.setdefault(tid, second_width if widths else 1)

    class Controller:
        lib_controllers = [SyntheticBLAS()]

    submitted = []
    child_code = KernGDWD.predict.__code__
    first_calls = threading.Barrier(2)
    worker_calls = {}

    def observe_child(frame, event, arg):
        if event == "call" and frame.f_code is child_code:
            tid = threading.get_ident()
            with lock:
                calls = worker_calls.setdefault(tid, [])
                calls.append((id(frame.f_locals["self"]), len(frame.f_locals["X"])))
                first_call = len(calls) == 1
            if first_call:
                # Require independent workers at entry to their first stock
                # prediction, even when CI is scheduled on one physical core.
                first_calls.wait(timeout=10)

    class ObservedExecutor(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, initializer=sys.setprofile, initargs=(observe_child,), **kwargs)

        def submit(self, fn, *args, **kwargs):
            submitted.append(fn)
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(_pair_prediction, "ThreadpoolController", Controller)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "ThreadPoolExecutor", ObservedExecutor)
    monkeypatch.setattr(_pair_prediction, "cpu_count", lambda: 2)
    # The synthetic preflight represents an ordinary call outside pytest's
    # own warning recorder, which independently requests serial execution.
    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    model.set_params(prediction_jobs=2)
    assert_array_equal(method(query), expected)
    assert sorted(widths.values()) == [1, second_width]
    if second_width == 1:
        assert set(worker_calls) == set(widths)
        expected_calls = [(id(child), n) for child in model.estimators_ for n in (5, 5, 2)]
        assert sorted(call for calls in worker_calls.values() for call in calls) == sorted(expected_calls)
    else:
        assert submitted == [_pair_prediction._worker_ready] * 2
        assert not worker_calls


@pytest.mark.skipif(sysconfig.get_platform() != "win-amd64", reason="Requires x64 Windows UCRT")
@pytest.mark.parametrize("mode", [0x100, 0x01000000], ids=["round-down", "flush-denormals"])
def test_windows_nondefault_arithmetic_keeps_public_prediction_on_caller(monkeypatch, mode):
    control = ctypes.CDLL("ucrtbase.dll", winmode=0x800)._controlfp_s
    control.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_uint, ctypes.c_uint]
    control.restype = ctypes.c_int

    def word(value=0, mask=0):
        current = ctypes.c_uint()
        assert control(ctypes.byref(current), value, mask) == 0
        return current.value

    X, y = pair_data()
    model = OvOClassifier(_kernel_model(), prediction_batch_size=5).fit(X, y)
    arithmetic_ok = _pair_prediction._arithmetic_ok
    checks = []

    def check_arithmetic():
        accepted = arithmetic_ok()
        checks.append(accepted)
        return accepted

    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", check_arithmetic)
    monkeypatch.setattr(_pair_prediction, "ThreadPoolExecutor",
                        lambda **kw: pytest.fail("Started a pool with nondefault caller arithmetic"))
    mask = 0x03000300  # _MCW_DN | _MCW_RC
    saved = word()
    try:
        assert word(mode, mask) & mask == mode
        for method in (model.predict, model.vote_counts):
            model.set_params(prediction_jobs=1)
            try:
                expected = method(X)
            except FloatingPointError as serial_error:
                # Arithmetic requiring gradual underflow can reject FTZ.
                model.set_params(prediction_jobs=2)
                with pytest.raises(type(serial_error)) as error:
                    method(X)
                assert str(error.value) == str(serial_error)
                assert error.value.__notes__ == serial_error.__notes__
            else:
                model.set_params(prediction_jobs=2)
                assert_array_equal(method(X), expected)
            assert word() & mask == mode
        assert checks == [False, False]
    finally:
        assert word(saved, mask) == saved


def test_custom_children_execute_on_caller_and_preserve_exact_ties(monkeypatch):
    X, y = pair_data(labels=[-91, 3, 187])
    model = OvOClassifier(RecordingBinary(prediction="cycle"), prediction_batch_size=5,
                          prediction_jobs=2).fit(X, y)
    caller = threading.get_ident()
    calls = []
    for pair, child in enumerate(model.estimators_):
        original = child.predict

        def predict(block, original=original, pair=pair):
            calls.append((threading.get_ident(), pair, len(block)))
            return original(block)

        monkeypatch.setattr(child, "predict", predict)

    query = X[:17]
    assert_array_equal(model.vote_counts(query), np.ones((17, 3), dtype=np.int64))
    assert_array_equal(model.predict(query), np.full(17, -91, dtype=y.dtype))
    assert calls == [(caller, pair, size) for size in [5, 5, 5, 2] * 2 for pair in range(3)]


@pytest.mark.parametrize(("child_type", "module", "name"), [
    (KernGDWD, kernel_utils, "check_array"),
    (KernGDWD, kernel_utils, "check_is_fitted"),
    (EnsembleKernelDWD, kernel_utils, "check_array"),
    (EnsembleKernelDWD, kernel_utils, "check_is_fitted"),
    (EnsembleKernelDWD, estimator, "check_is_fitted"),
    (EnsembleKernelDWD, estimator, "validate_data"),
])
def test_replaced_prediction_validator_runs_on_caller(monkeypatch, child_type, module, name):
    X, y = pair_data()
    binary = (_kernel_model() if child_type is KernGDWD else
              EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., gamma=.5,
                                max_iter=5, stopping="fixed"))
    model = OvOClassifier(binary, prediction_batch_size=5).fit(X, y)
    query = X[:12]
    original = getattr(module, name)
    caller = threading.get_ident()
    calls = []

    def caller_only(*args, **kwargs):
        assert threading.get_ident() == caller
        inputs = tuple(arg.tobytes() if isinstance(arg, np.ndarray) else arg for arg in args)
        calls.append((inputs, kwargs))
        return original(*args, **kwargs)

    # Exercise pair eligibility even under pytest's warning capture or a one-CPU runner.
    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "cpu_count", lambda: 2)
    monkeypatch.setattr(_pair_prediction, "ThreadpoolController",
                        lambda: pytest.fail("Reached worker preflight with a replaced validator"))
    monkeypatch.setattr(module, name, caller_only)

    for method in (model.predict, model.vote_counts):
        model.set_params(prediction_jobs=1)
        calls.clear()
        expected = method(query)
        serial_calls = calls.copy()
        assert serial_calls
        model.set_params(prediction_jobs=2)
        calls.clear()
        assert_array_equal(method(query), expected)
        assert calls == serial_calls


def test_reused_child_and_mixed_warning_policy_stay_serial(monkeypatch):
    X, y = pair_data()
    model = OvOClassifier(_kernel_model(), prediction_jobs=2).fit(X, y)
    monkeypatch.setattr(_pair_prediction, "_standard_warning_output", lambda: True)
    monkeypatch.setattr(_pair_prediction, "_arithmetic_ok", lambda: True)
    monkeypatch.setattr(_pair_prediction, "cpu_count", lambda: 2)
    monkeypatch.setattr(_pair_prediction, "ThreadpoolController",
                        lambda: pytest.fail("Native preflight reached for a serial-only call"))
    with np.errstate(over="raise", under="warn"):
        expected = model.set_params(prediction_jobs=1).vote_counts(X)
        assert_array_equal(model.set_params(prediction_jobs=2).vote_counts(X), expected)
    model.estimators_[1] = model.estimators_[0]
    expected = model.set_params(prediction_jobs=1).predict(X)
    assert_array_equal(model.set_params(prediction_jobs=2).predict(X), expected)


def test_concurrent_callers_keep_numpy_policy_and_first_pair_error():
    X = np.arange(6.0).reshape(-1, 1)
    model = OvOClassifier(_kernel_model(), prediction_jobs=2, prediction_batch_size=2)
    model.fit(X, np.tile([1, 3, 5], 2))
    query = np.full((5, 1), 10000.0)

    def run(jobs_model, under):
        with np.errstate(under=under):
            if under == "ignore":
                return jobs_model.predict(query)
            with pytest.raises(FloatingPointError) as caught:
                jobs_model.vote_counts(query)
            return str(caught.value), caught.value.__notes__

    serial = clone(model).set_params(prediction_jobs=1).fit(X, np.tile([1, 3, 5], 2))
    expected_error = run(serial, "raise")
    assert expected_error[1] == ["While predicting OVO pair (1, 3)."]
    expected_labels = run(serial, "ignore")
    with ThreadPoolExecutor(2) as pool:
        labels, error = [pool.submit(run, model, policy) for policy in ("ignore", "raise")]
        assert_array_equal(labels.result(), expected_labels)
        assert error.result() == expected_error
