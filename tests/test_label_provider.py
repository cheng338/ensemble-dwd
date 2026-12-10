"""Exercise the installed label provider at the Ensemble import and fit boundaries."""

from importlib.util import module_from_spec, spec_from_loader
import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from dwd.kern_md import KernMD
from dwd.labels import preserve_class_labels
from ensemble_dwd import _validation, estimator, multiclass, svm


def fresh(module):
    # Use the installed module's loader and keep the suite's classes intact.
    spec = module.__spec__
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def provider(monkeypatch):
    module = ModuleType("dwd.labels")
    module.ExactLabelClassifierMixin = type("ProviderMixin", (ClassifierMixin,), {})
    module.prepare_classification_target = Mock()
    module.validate_dense_classification_data = Mock()
    module.comparison_labels = Mock()
    module.preserve_class_labels = preserve_class_labels
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.mark.parametrize("implementation, name, args", [
    (estimator, "EnsembleKernelDWD", ()), (svm, "EnsembleKernelSVM", ()),
    (multiclass, "OvOClassifier", (KernMD(),)),
])
@pytest.mark.parametrize("named", [False, True], ids=["array-like", "named-frame"])
def test_classifier_fit_uses_public_provider(monkeypatch, provider, implementation, name, args, named):
    monkeypatch.setitem(sys.modules, _validation.__name__, fresh(_validation))
    model = getattr(fresh(implementation), name)(*args)
    assert isinstance(model, provider.ExactLabelClassifierMixin)
    X, source = [[0], [1]], object()
    if named:
        pd = pytest.importorskip("pandas")
        X = pd.DataFrame(X, columns=pd.Index([np.str_("signal")], dtype=object))
    prepared, checked = np.array([3, 4]), np.array([5, 6])
    provider.prepare_classification_target.return_value = prepared
    provider.validate_dense_classification_data.return_value = np.asarray(X, dtype=float), checked
    error = ModuleNotFoundError("provider comparison failed", name="dwd.labels")
    provider.comparison_labels.side_effect = error
    with pytest.raises(ModuleNotFoundError) as raised:
        model.fit(X, source)
    assert raised.value is error
    provider.prepare_classification_target.assert_called_once_with(source)
    provider.validate_dense_classification_data.assert_called_once_with(model, X, prepared)
    provider.comparison_labels.assert_called_once_with(checked)


def test_complex_guards_surround_preparation(provider):
    validate = fresh(_validation)._validate_training_data
    source = object()
    with pytest.raises(ValueError, match="Features"):
        validate(BaseEstimator(), [[1j]], source)
    provider.prepare_classification_target.assert_not_called()
    provider.prepare_classification_target.return_value = np.array([1j], dtype=object)
    with pytest.raises(ValueError, match="Labels"):
        validate(BaseEstimator(), [[0]], source)
    provider.prepare_classification_target.assert_called_once_with(source)
    provider.validate_dense_classification_data.assert_not_called()


def test_installed_labels_preserve_discrete_targets_and_require_both_inputs():
    validate = _validation._validate_training_data
    rows = [np.float64(2**53), np.uint64(2**53 + 1)]
    model = BaseEstimator()
    X, y = validate(model, [[0], [1]], rows)
    assert X.dtype == np.float64
    assert model.n_features_in_ == 1
    assert list(map(int, y)) == [2**53, 2**53 + 1]
    with pytest.raises(ValueError):
        validate(model, X, [0.25, 1.75])
    with pytest.raises(ValueError):
        validate(model, [[1, 2], [3, 4]], None)


def test_incomplete_public_module_is_an_error(provider):
    del provider.validate_dense_classification_data
    with pytest.raises(ImportError, match="validate_dense_classification_data"):
        fresh(_validation)


@pytest.mark.parametrize("missing", ["dwd.labels", "dwd._missing_dependency"])
def test_installed_provider_import_error_propagates(monkeypatch, missing):
    error = ModuleNotFoundError("provider initialization failed", name=missing)

    class BrokenProvider:
        def find_spec(self, fullname, path, target=None):
            if fullname == "dwd.labels":
                return spec_from_loader(fullname, self)

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            raise error

    monkeypatch.delitem(sys.modules, "dwd.labels", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenProvider(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError) as raised:
        fresh(_validation)
    assert raised.value is error
