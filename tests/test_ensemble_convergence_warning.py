"""A binary fit reports missed stopping criteria once, including on cache hits."""

import gc
import warnings
import weakref

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.utils.validation import check_is_fitted

from ensemble_dwd import EnsembleKernelDWD
from ensemble_dwd import estimator
from test_cache import CacheProbeDWD


@pytest.fixture
def binary_data():
    X = np.column_stack((np.arange(24) - 11.5, np.arange(24) % 3)) / 6.
    y = np.zeros(len(X), dtype=int)
    y[[10, 23]] = 1  # One positive per disjoint seed-17 block.
    return X, y


def binary_model(*, max_iter=1, **parameters):
    return EnsembleKernelDWD(M=2, theta=.5, sv_selection_ratio=1., lambd=.05,
                             gamma=.2, max_iter=max_iter, random_state=17, **parameters)


def install_reports(monkeypatch, *reports):
    class ReportedDWD(CacheProbeDWD):
        fits = []

        def fit(self, X, y):
            super().fit(X, y)
            self.n_iter_ = self.params["max_iter"]
            self.converged_ = False
            vars(self).update(reports[self.fit_number])
            return self

    monkeypatch.setattr(estimator, "KernGDWD", ReportedDWD)
    return ReportedDWD.fits


def fit_warning(model, data):
    with pytest.warns(ConvergenceWarning) as caught:
        model.fit(*data)
    messages = [str(item.message) for item in caught
                if issubclass(item.category, ConvergenceWarning)]
    assert len(messages) == 1
    return messages[0].lower()


@pytest.mark.parametrize("stopping,obj_tol,tol", [
    ("objective", 0., 1.e6),
    ("optimality", 1.e6, 1.e-14),
])
def test_cap_warning_uses_the_requested_criterion(binary_data, stopping, obj_tol, tol):
    model = binary_model(stopping=stopping, obj_tol=obj_tol, tol=tol)
    message = fit_warning(model, binary_data)
    assert "2 of 2 base learners" in message
    assert "final learner" in message and stopping in message
    for learner in [*model.estimators_, model.final_estimator_]:
        assert learner.termination_reason_ == "max_iter"
        assert learner.optimality_met_ == (stopping == "objective")
        assert learner.objective_tolerance_met_ == (stopping == "optimality")


@pytest.mark.parametrize("stopping,obj_tol,reason", [
    ("fixed", 0., "max_iter"),
    ("objective", 1.e6, "objective_tolerance"),
])
def test_deliberate_budget_or_goal_met_on_last_update_is_quiet(
        binary_data, stopping, obj_tol, reason):
    model = binary_model(stopping=stopping, obj_tol=obj_tol, tol=1.e-14)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(*binary_data)
    for learner in [*model.estimators_, model.final_estimator_]:
        assert learner.n_iter_ == model.max_iter
        assert learner.termination_reason_ == reason
        assert not learner.converged_


def test_legacy_or_missing_evidence_does_not_infer_a_budget_exit(binary_data, monkeypatch):
    # The first two learners report n_iter_ == max_iter and converged_ == False.
    install_reports(monkeypatch, {}, {"termination_reason_": None},
                    {"termination_reason_": "optimizer_stagnation", "n_iter_": 0})
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        binary_model(stopping="optimality").fit(*binary_data)


@pytest.mark.parametrize("stopping", ["objective", "optimality"])
def test_explicit_stagnation_is_reported_separately_from_a_cap(
        binary_data, monkeypatch, stopping):
    stalled = dict(termination_reason_="optimizer_stagnation", optimality_met_=False,
                   objective_tolerance_met_=(stopping == "optimality"), n_iter_=1)
    met = dict(termination_reason_=stopping + "_tolerance", optimality_met_=True,
               objective_tolerance_met_=True, converged_=True)
    install_reports(monkeypatch, met, stalled, stalled)
    message = fit_warning(binary_model(stopping=stopping, max_iter=3), binary_data)
    assert "0 of 2 base learners reported exhausting max_iter" in message
    assert "1 base learner" in message and "optimizer stagnation" in message
    assert "final learner stopped at optimizer stagnation" in message


def test_fixed_budget_stagnation_is_quiet(binary_data, monkeypatch):
    stalled = dict(termination_reason_="optimizer_stagnation", optimality_met_=False,
                   objective_tolerance_met_=False, n_iter_=0)
    install_reports(monkeypatch, stalled, stalled, stalled)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        binary_model(stopping="fixed").fit(*binary_data)


def test_warning_does_not_read_optional_final_diagnostic_properties(binary_data, monkeypatch):
    class CappedDWD(CacheProbeDWD):
        fits = []
        termination_reason_ = "max_iter"
        objective_tolerance_met_ = False

    class FinalDWD(CappedDWD):
        @property
        def termination_reason_(self):
            raise AssertionError("ran caller code to read the final termination reason")

        @property
        def objective_tolerance_met_(self):
            raise AssertionError("ran caller code to read the final objective flag")

    model = binary_model()
    learners = iter([CappedDWD(), CappedDWD(), FinalDWD()])
    monkeypatch.setattr(model, "_make_estimator", lambda kernel_kws: next(learners))
    message = fit_warning(model, binary_data)
    assert "2 of 2 base learners" in message
    assert "final learner has an unknown stopping outcome" in message


@pytest.mark.parametrize("stopping, field", [
    ("objective", "objective_tolerance_met_"), ("optimality", "optimality_met_"),
])
def test_expired_final_flag_preserves_warning_and_prediction(
        binary_data, monkeypatch, stopping, field):
    class Diagnostic:
        pass

    flag = Diagnostic()
    expired = weakref.proxy(flag)
    del flag
    gc.collect()
    capped = {"termination_reason_": "max_iter", field: False}
    met = {"termination_reason_": stopping + "_tolerance", field: True}
    install_reports(monkeypatch, capped, met, {"termination_reason_": "max_iter", field: expired})
    model = binary_model(stopping=stopping)
    message = fit_warning(model, binary_data)
    assert "1 of 2 base learners" in message
    assert "final learner has an unknown stopping outcome" in message
    X, _ = binary_data
    np.testing.assert_array_equal(model.predict(X), model.classes_[(X[:, 0] > 0).astype(int)])


def test_custom_string_reason_is_unknown_for_base_and_final(binary_data, monkeypatch):
    class CustomReason(str):
        def __eq__(self, other):
            raise AssertionError("ran caller code to compare a termination reason")

    cap = dict(termination_reason_="max_iter", objective_tolerance_met_=False)
    opaque = dict(termination_reason_=CustomReason("max_iter"), objective_tolerance_met_=False)
    install_reports(monkeypatch, opaque, cap, opaque)
    message = fit_warning(binary_model(), binary_data)
    assert "1 of 2 base learners" in message
    assert "final learner has an unknown stopping outcome" in message


def test_cap_reported_only_by_a_slotted_final_learner(binary_data, monkeypatch):
    class FinalDWD(CacheProbeDWD):
        __slots__ = ("termination_reason_", "objective_tolerance_met_")

        def fit(self, X, y):
            super().fit(X, y)
            self.termination_reason_ = "max_iter"
            self.objective_tolerance_met_ = np.bool_(False)
            return self

    model = binary_model()
    learners = iter([CacheProbeDWD(), CacheProbeDWD(), FinalDWD()])
    monkeypatch.setattr(model, "_make_estimator", lambda kernel_kws: next(learners))
    message = fit_warning(model, binary_data)
    assert "0 of 2 base learners reported exhausting max_iter" in message
    assert "final learner exhausted max_iter" in message


def test_only_the_final_learner_exhausts_its_optimality_budget(binary_data, monkeypatch):
    met = dict(termination_reason_="optimality_tolerance", optimality_met_=True,
               converged_=True)
    cap = dict(termination_reason_="max_iter", optimality_met_=False)
    install_reports(monkeypatch, met, met, cap)
    message = fit_warning(binary_model(stopping="optimality"), binary_data)
    assert "0 of 2 base learners" in message
    assert "final learner" in message and "optimality" in message


def test_cached_base_warnings_combine_with_the_current_final_fit(
        binary_data, monkeypatch, tmp_path):
    cap = dict(termination_reason_="max_iter", objective_tolerance_met_=False)
    met = dict(termination_reason_="objective_tolerance", objective_tolerance_met_=True)
    fits = install_reports(monkeypatch, cap, met, met, cap, {})
    monkeypatch.setattr(estimator, "_runtime_provenance", lambda learner: {"fixture": "cap"})
    model = binary_model(cache_dir=tmp_path, store_base_estimators=False)
    messages = []
    for cache_hit in (False, True, True):
        message = fit_warning(model, binary_data)
        assert model.cache_hit_ is cache_hit
        assert model.estimators_ is None
        assert "1 of 2 base learners" in message and "final learner" in message
        messages.append(message)
    assert len(set(messages)) == 3  # Final criterion met, cap exhausted, then unknown.
    assert len(fits) == 5


def test_warning_promoted_to_error_clears_prior_fit(binary_data):
    model = binary_model(stopping="fixed").fit(*binary_data)
    check_is_fitted(model)
    model.set_params(stopping="objective", obj_tol=0.)
    with warnings.catch_warnings(), pytest.raises(ConvergenceWarning):
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(*binary_data)
    with pytest.raises(NotFittedError):
        model.predict(binary_data[0])
    assert not hasattr(model, "base_diagnostics_")
