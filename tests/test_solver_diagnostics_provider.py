"""Exercise v1 selection at the installed Ensemble estimator's import boundary."""

from importlib.util import module_from_spec, spec_from_loader
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from ensemble_dwd import estimator


def fresh_estimator():
    # Execute the installed module without replacing the estimator classes used
    # by the rest of the suite. Relative imports still resolve in ensemble_dwd.
    spec = estimator.__spec__
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_base_record_delegates_to_public_v1_and_propagates_call_errors(monkeypatch):
    provider = ModuleType("dwd.diagnostics")
    project = Mock(return_value={"provider_fact": 7})
    provider.compact_solver_diagnostics_v1 = project
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    report = fresh_estimator()._base_diagnostics
    raw = {"solver_input": object()}
    model = SimpleNamespace(n_iter_=2, diagnostics_=raw)
    assert report(model) == {"n_iter": 2, "solver_diagnostics": {"provider_fact": 7}}
    project.assert_called_once_with(raw)
    # Even a missing-module error from the projection is a provider failure.
    error = ModuleNotFoundError("projection failed", name="dwd.diagnostics")
    project.side_effect = error
    with pytest.raises(ModuleNotFoundError) as caught:
        report(model)
    assert caught.value is error


def test_installed_diagnostics_omit_unknown_fields_and_retain_explicit_nulls():
    class ClaimsInt(type):
        def __eq__(cls, other):
            return other is int

    class Custom(metaclass=ClaimsInt):
        pass

    raw = {
        "auto_fallback": False,
        "setup_seconds": Custom(),
        "spectral_restart": {
            "failed_attempt": {"failed_backend": None, "factorization_history": [1, 2]},
        },
        "objective_history": [1.0],
    }
    report = estimator._base_diagnostics
    assert report(SimpleNamespace(diagnostics_=raw)) == {
        "solver_diagnostics": {
            "auto_fallback": False,
            "spectral_restart": {"failed_attempt": {"failed_backend": None}},
        },
    }
    assert report(SimpleNamespace()) == {}


def test_final_policies_use_fitted_attributes_and_project_missing_history_once(monkeypatch):
    class Fitted:
        acceleration_ = None
        residual_check_order_ = "adaptive"

        @property
        def diagnostics_(self):
            raise AssertionError("current fitted controls need no history")

    assert estimator._final_solver_policies(Fitted()) == (None, "adaptive")
    project = Mock(return_value={"acceleration": "restart", "residual_check_order": None})
    monkeypatch.setattr(estimator, "_compact_solver_diagnostics", project)
    raw = {"opaque_provider_history": object()}
    older = SimpleNamespace(diagnostics_=raw, acceleration_=None)
    assert estimator._final_solver_policies(older) == (None, None)
    project.assert_called_once_with(raw)
    del older.acceleration_
    assert estimator._final_solver_policies(older) == ("restart", None)
    project.return_value = {}
    assert estimator._final_solver_policies(SimpleNamespace()) == (None, "refinement_first")


def test_installed_diagnostics_module_without_v1_is_an_error(monkeypatch):
    provider = ModuleType("dwd.diagnostics")
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    with pytest.raises(ImportError, match="compact_solver_diagnostics_v1"):
        fresh_estimator()


def test_dependency_missing_during_provider_import_propagates(monkeypatch):
    error = ModuleNotFoundError("required projection dependency", name="dwd._missing_dependency")

    class BrokenProvider:
        def find_spec(self, fullname, path, target=None):
            if fullname == "dwd.diagnostics":
                raise error
            return None

    monkeypatch.delitem(sys.modules, "dwd.diagnostics", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenProvider(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError) as caught:
        fresh_estimator()
    assert caught.value is error


def test_diagnostics_initialization_error_propagates(monkeypatch):
    name = "dwd.diagnostics"
    error = ModuleNotFoundError("cannot initialize installed provider", name=name)

    class BrokenProvider:
        def find_spec(self, fullname, path, target=None):
            return spec_from_loader(fullname, self) if fullname == name else None

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            raise error

    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenProvider(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError) as caught:
        fresh_estimator()
    assert caught.value is error
