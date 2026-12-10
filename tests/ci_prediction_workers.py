"""Exercise real OvO prediction workers in the isolated installed-wheel CI job."""

from collections import Counter
import threading

import numpy as np
from threadpoolctl import ThreadpoolController

from dwd.gen_kern_dwd import KernGDWD
from dwd.prediction import supports_threaded_prediction_v1
from dwd.runtime import available_worker_cpus
from ensemble_dwd import EnsembleKernelDWD, OvOClassifier


def check_workers(model, query, method_name, expected):
    """Observe original DWD scoring on the fitted pairs, including wrapper finals."""
    description = f"{type(model.estimator).__name__} / {method_name}"
    children = [
        item.final_estimator_ if type(item) is EnsembleKernelDWD else item
        for item in model.estimators_
    ]
    assert all(supports_threaded_prediction_v1(child) for child in children), description
    pair_index = {id(child): i for i, child in enumerate(children)}
    score_code = KernGDWD.decision_function.__code__
    controller = ThreadpoolController()
    caller = threading.get_native_id()
    first_scores = threading.Barrier(2, timeout=20)
    widths = {}
    calls = []

    def observe(frame, event, arg):
        if event != "call" or frame.f_code is not score_code:
            return
        pair = pair_index[id(frame.f_locals["self"])]
        worker = threading.get_native_id()
        calls.append((pair, len(frame.f_locals["X"])))
        if worker in widths:
            return
        # Query the runtime on the scoring thread because OpenMP width may
        # differ from the caller's. Require overlap at actual child entries.
        widths[worker] = [(lib.user_api, lib.internal_api, lib.get_num_threads())
                          for lib in controller.lib_controllers]
        if worker != caller:
            try:
                first_scores.wait()
            except threading.BrokenBarrierError as error:
                raise AssertionError(f"{description}: only one scoring worker reached the barrier") from error

    # Observe helpers without turning the caller into a profiled prediction.
    # The call counter below covers every expected pair in every query batch.
    previous_workers = threading.getprofile()
    try:
        threading.setprofile(observe)
        actual = getattr(model, method_name)(query)
    finally:
        threading.setprofile(previous_workers)

    assert len(widths) == 2 and caller not in widths, (description, caller, widths)
    for libraries in widths.values():
        assert any(api == "blas" for api, _, _ in libraries), (description, widths)
        assert all(n == 1 for _, _, n in libraries), (description, widths)
    step = model.prediction_batch_size
    expected_calls = Counter((i, min(step, len(query) - start)) for i in range(len(children))
                             for start in range(0, len(query), step))
    assert Counter(calls) == expected_calls, (description, calls, expected_calls)
    np.testing.assert_array_equal(actual, expected, strict=True)
    print(f"{description} passed on two scoring threads: {widths}", flush=True)


def main():
    if available_worker_cpus() < 2:
        raise RuntimeError("The installed-wheel prediction smoke requires two available CPUs.")
    # 2,419 query rows against three 82-row bases exercise two actual scoring workers.
    offsets = np.linspace(-0.3, 0.3, 41)
    X = np.vstack([np.column_stack((center + offsets, offsets**2)) for center in (-3, 0, 3)])
    y = np.repeat(np.array([2**63 + 1, 2**63 + 4, 2**63 + 9], dtype=np.uint64), len(offsets))
    query = np.tile(X[::3], (59, 1))[::-1]
    options = dict(kernel="rbf", lambd=0.05, stopping="fixed", max_iter=5)
    for estimator in (
        KernGDWD(kernel_kws={"gamma": 0.5}, **options),
        EnsembleKernelDWD(M=1, theta=1.0, sv_selection_ratio=1.0, gamma=0.5, **options),
    ):
        model = OvOClassifier(estimator, prediction_batch_size=303, prediction_jobs=1).fit(X, y)
        labels = model.predict(query)
        votes = model.vote_counts(query)
        np.testing.assert_array_equal(labels, np.tile(y[::3], 59)[::-1], strict=True)
        np.testing.assert_array_equal(labels, model.classes_[votes.argmax(axis=1)], strict=True)
        np.testing.assert_array_equal(votes.sum(axis=1), np.full(len(query), 3, dtype=np.int64),
                                      strict=True)
        model.set_params(prediction_jobs=2)
        check_workers(model, query, "predict", labels)
        check_workers(model, query, "vote_counts", votes)


if __name__ == "__main__":
    main()
