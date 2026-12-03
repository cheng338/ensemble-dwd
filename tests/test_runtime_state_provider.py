"""Public DWD observations used for cache provenance and trusted pair recovery."""
from importlib.util import module_from_spec
from pathlib import Path
import pickle
import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest

from dwd.gen_kern_dwd import KernGDWD
from ensemble_dwd import EnsembleKernelDWD
from ensemble_dwd import _cache_identity as identity

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
import pair_recovery
import cv_checkpoint
import _pair_store as storage
from test_cache import CacheProbeDWD


def fresh_recovery():
    spec = pair_recovery.__spec__
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_runtime_observation_and_broken_providers(monkeypatch):
    provider = ModuleType("dwd.runtime")
    observe = Mock(return_value=(None, True, ()))
    provider.residual_runtime_observation_v1 = observe
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    assert identity._residual_observation() == (None, True, ())
    observe.assert_called_once_with()
    error = ModuleNotFoundError("provider failed", name=provider.__name__)
    observe.side_effect = error
    with pytest.raises(ModuleNotFoundError) as caught:
        identity._residual_observation()
    assert caught.value is error
    del provider.residual_runtime_observation_v1
    with pytest.raises(ImportError, match="residual_runtime_observation_v1"):
        identity._residual_observation()


@pytest.mark.parametrize("observation", (None, ("x", True), (None, 1, ()),
                                          (None, True, (object(),)), ("", True, ()),
                                          ("x", False, ()), ("x", True, [])))
def test_malformed_public_observation_fails_closed(monkeypatch, observation):
    provider = ModuleType("dwd.runtime")
    provider.residual_runtime_observation_v1 = lambda: observation
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    with pytest.raises(identity._CacheIdentityError, match="malformed"):
        identity._residual_observation()


def test_cache_and_pair_recovery_require_public_observations(monkeypatch):
    monkeypatch.setitem(sys.modules, "dwd.runtime", None)
    monkeypatch.setitem(sys.modules, "dwd.kernel_state", None)
    with pytest.raises(ModuleNotFoundError) as missing:
        identity._residual_observation()
    assert missing.value.name == "dwd.runtime"
    with pytest.raises(ModuleNotFoundError) as missing:
        fresh_recovery()
    assert missing.value.name == "dwd.kernel_state"


def test_pair_validation_observes_provider_and_retains_coefficient_checks(monkeypatch):
    provider = ModuleType("dwd.kernel_state")
    matches = Mock(return_value=True)
    provider.dense_training_basis_matches_v1 = matches
    provider.kernel_fit_comparison_sha256_v1 = Mock(return_value="a" * 64)
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    recovery = fresh_recovery()
    X = np.arange(16, dtype=float).reshape(8, 2)
    y = np.tile([-1, 1], 4)
    model = KernGDWD(kernel="linear", stopping="fixed", max_iter=1).fit(X, y)
    assert recovery.snapshot(model)[recovery.KERNEL_COMPARISON] == "a" * 64
    provider.kernel_fit_comparison_sha256_v1.assert_called_once_with(model)
    provider.kernel_fit_comparison_sha256_v1.return_value = "invalid"
    with pytest.raises(recovery.StoreMismatch, match="comparison digest"):
        recovery.snapshot(model)
    recovery.validate_model(model, model, X, y)
    matches.assert_called_once_with(model, X)
    class UnknownMatch:
        def __bool__(self):
            raise AssertionError("an unknown result cannot authorize restored state")

    for result in (False, (False,), 1, np.bool_(True), UnknownMatch()):
        matches.return_value = result
        with pytest.raises(recovery.StoreMismatch, match="training state"):
            recovery.validate_model(model, model, X[::-1], y)
    matches.return_value = True
    model.intercept_[0] = np.nan
    with pytest.raises(recovery.StoreMismatch, match="Nonfinite"):
        recovery.validate_model(model, model, X, y)
    model.intercept_ = np.zeros(2)
    with pytest.raises(recovery.StoreMismatch, match="training state"):
        recovery.validate_model(model, model, X, y)
    del provider.dense_training_basis_matches_v1
    with pytest.raises(ImportError, match="dense_training_basis_matches_v1"):
        fresh_recovery()


class InvalidPath:
    def __fspath__(self):
        return None


@pytest.mark.parametrize("fault", ("screen", "embedded_nul", "invalid_pathlike"))
def test_bad_runtime_bypasses_fit_cache_and_refuses_checkpoint(monkeypatch, tmp_path, fault):
    from dwd import _compiled_residual, _native_residual
    from ensemble_dwd import estimator

    monkeypatch.setattr(identity, "_PROCESS_IDENTITY", identity._ProcessIdentity())
    monkeypatch.setattr(cv_checkpoint, "_RUNTIME_NATIVE", None)
    monkeypatch.setattr(cv_checkpoint, "_RUNTIME_ACCELERATOR", None)
    monkeypatch.setattr(estimator, "KernGDWD", CacheProbeDWD)
    with monkeypatch.context() as bad:
        bad.setattr(_native_residual, "_native_supported", lambda: "False" if fault == "screen" else True)
        module = ModuleType("fixture")
        module.evaluate = lambda: None
        module.__file__ = "bad\x00file" if fault == "embedded_nul" else InvalidPath()
        bad.setattr(_compiled_residual, "_ACCEL", None if fault == "screen" else module)
        reason = "screen capability" if fault == "screen" else "accelerator origin"
        model = EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1., gamma=.1,
                                  random_state=0, cache_dir=str(tmp_path))
        X = np.arange(16, dtype=float).reshape(8, 2)
        model.fit(X, np.tile([-1, 1], 4))
        assert model.cache_status_.startswith("bypassed:") and reason in model.cache_status_
        assert not model.cache_hit_ and model.cache_key_ is None and not list(tmp_path.iterdir())
    # Even after the fault is removed, the original process cannot reuse or
    # publish entries, and checkpoint initialization rejects that provenance.
    with pytest.raises(identity._CacheIdentityError, match=reason):
        identity._package_identity()
    with pytest.raises(cv_checkpoint.CheckpointError, match=reason):
        cv_checkpoint.runtime_fingerprint()


def test_dense_basis_observation_refuses_numeric_aliases_and_custom_arrays():
    matches = pair_recovery.dense_training_basis_matches_v1
    model = KernGDWD()
    for dtype in (np.int64, np.uint64):
        for value in (0, (1 << 53) - 1, 1 << 53, 1 << 62):
            X = np.full((2, 1), value, dtype=dtype)
            model._Xfit = X.astype(np.float64)
            assert matches(model, X)
        for value in ((1 << 53) + 1, np.iinfo(dtype).max):
            X = np.full((2, 1), value, dtype=dtype)
            model._Xfit = X.astype(np.float64)
            assert not matches(model, X)
    for value, expected in ((-(1 << 53) - 1, False), (-(1 << 63), True)):
        X = np.full((2, 1), value, dtype=np.int64)
        model._Xfit = X.astype(np.float64)
        assert matches(model, X) is expected

    class CustomArray(np.ndarray):
        def __array_function__(self, *args, **kwargs):
            raise AssertionError("unsupported subclasses must not participate in comparisons")

    X = np.ones((2, 1))
    model._Xfit = X.copy()
    for dtype in (bool, np.int16, np.float32, np.float64):
        assert matches(model, X.astype(dtype))
    for invalid in (X.astype(complex), X.astype(object), X.view(CustomArray), X.ravel()):
        assert not matches(model, invalid)
    model._Xfit = X.view(CustomArray)
    assert not matches(model, X)
    for shape in ((0, 1), (1, 1), (2, 0)):
        model._Xfit = np.empty(shape)
        assert not matches(model, model._Xfit.copy())


@pytest.mark.parametrize("change", ("coefficient", "kernel", "diagnostic", "prediction_dtype",
                                    "prediction_method", "old_schema"))
def test_pair_store_rejects_changed_fit_even_with_valid_pickle_checksum(tmp_path, change):
    X = np.arange(16, dtype=float).reshape(8, 2)
    y = np.tile([-1, 1], 4)
    estimator = KernGDWD(kernel="rbf", kernel_kws={"gamma": .1}, stopping="fixed", max_iter=2)
    model = estimator.fit(X, y)
    store = storage.PairStore(tmp_path, {"config": {"kernel_comparison": pair_recovery.KERNEL_COMPARISON}},
                              max_bytes=None, snapshot=pair_recovery.snapshot, assert_owner=lambda: None)

    def validate(restored):
        pair_recovery.validate_model(restored, estimator, X, y)

    with store.session() as session:
        _, event = session.get_or_compute({"pair": 1}, lambda: model, validate)
    receipt = store.root / (event["key"] + ".json")
    saved, _ = storage._read_envelope(receipt)
    payload = store.root / saved["model_file"]
    if change == "coefficient":
        model.dual_coef_[0, 0] = np.nextafter(model.dual_coef_[0, 0], np.inf)
    elif change == "kernel":
        model.kernel_kws_["gamma"] = .2
    elif change == "diagnostic":
        model.diagnostics_["effective_backend"] = "changed"
    elif change == "prediction_dtype":
        model._prediction_input_dtype = "float32"
    elif change == "prediction_method":
        model.predict = np.negative
    else:
        saved["mathematical_state"] = {"class": "dwd.gen_kern_dwd.KernGDWD", "state": {}}
    data = pickle.dumps(model, protocol=5)
    payload.write_bytes(data)
    saved.update(model_bytes=len(data), model_sha256=storage.digest(data))
    receipt.write_bytes(storage._envelope(saved))
    with store.session() as session, pytest.raises(storage.StoreMismatch, match="mathematical state"):
        session.get_or_compute({"pair": 1}, Mock(side_effect=AssertionError("unexpected refit")), validate)


def test_comparison_schema_binds_configuration_and_public_fit_digest():
    config = pair_recovery.normalize_config(True, None)
    assert config["kernel_comparison"] == pair_recovery.KERNEL_COMPARISON
    del config["kernel_comparison"]
    with pytest.raises(cv_checkpoint.CheckpointError, match="comparison schema"):
        pair_recovery.check_source_hashes(config)

    X = np.arange(16, dtype=float).reshape(8, 2)
    model = KernGDWD(kernel="rbf", kernel_kws={"gamma": .1}, stopping="fixed",
                     max_iter=2).fit(X, np.tile([-1, 1], 4))
    expected = pair_recovery.kernel_fit_comparison_sha256_v1(model)
    model._unknown_private = slice(1)
    model.diagnostics_["unknown_diagnostic"] = slice(2)
    model.diagnostics_.setdefault("spectral_restart", {})["successful_attempt_timing"] = {
        "total_seconds": 1.0}
    assert pair_recovery.kernel_fit_comparison_sha256_v1(model) == expected
    model.diagnostics_["effective_backend"] = "changed"
    assert pair_recovery.kernel_fit_comparison_sha256_v1(model) != expected
