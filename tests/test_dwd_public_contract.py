"""Ensemble requires the public DWD interfaces it imports."""
from importlib.util import module_from_spec
import sys

import pytest
from ensemble_dwd import _parallel_base, _validation, estimator


@pytest.mark.parametrize("consumer, provider", [
    (_validation, "dwd.labels"),
    (_validation, "dwd.preprocessing"),
    (estimator, "dwd.diagnostics"),
    (_parallel_base, "dwd.reporting"),
])
def test_ensemble_requires_public_provider(monkeypatch, consumer, provider):
    monkeypatch.setitem(sys.modules, provider, None)
    spec = consumer.__spec__
    with pytest.raises(ModuleNotFoundError) as exc:
        spec.loader.exec_module(module_from_spec(spec))
    assert exc.value.name == provider
