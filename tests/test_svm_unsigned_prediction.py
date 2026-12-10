"""Binary SVM prediction with nonnative unsigned class IDs."""
from functools import partial

import numpy as np
import pytest

from ensemble_dwd import EnsembleKernelSVM


@pytest.fixture
def fitted(request):
    dtype = np.dtype(np.uint64).newbyteorder(getattr(request, "param", "S"))
    ids = [2**64 - 3, 2**64 - 1]
    X = np.tile([[-1.], [1.]], (120, 1))
    y = np.asarray(ids * 120, dtype=dtype)
    model = EnsembleKernelSVM().fit(X, y)
    assert model.classes_.dtype == dtype
    return model, X, y


@pytest.mark.parametrize("batch", [None, 7])
@pytest.mark.parametrize("fitted", ["=", "S"], indirect=True)
def test_high_unsigned_labels_match_final_svc(fitted, batch):
    model, X, y = fitted
    model.prediction_batch_size = batch
    actual = model.predict(X)
    assert actual.dtype == y.dtype
    assert actual.tobytes() == y.tobytes() == model.final_estimator_.predict(X).tobytes()


def test_unsigned_label_between_fitted_ids_is_rejected(fitted, monkeypatch):
    model, X, _ = fitted
    model.prediction_batch_size = 7
    predict = model.final_estimator_.predict
    def wrong_last_label(rows):
        values = predict(rows).astype(np.uint64)
        if len(rows) < 7:
            values[-1] = 2**64 - 2
        return values
    monkeypatch.setattr(model.final_estimator_, "predict", wrong_last_label)
    with pytest.raises(ValueError, match="one valid class label"):
        model.predict(X)


def test_two_argument_callback_sees_live_classes(fitted, monkeypatch):
    model, X, _ = fitted
    model.prediction_batch_size = 6
    calls = []
    def membership(values, classes):
        assert classes is model.classes_
        calls.append((len(values), int(classes[0])))
        classes[0] = int(classes[0]) - 1
        return np.full(len(values), len(calls) < 3)
    monkeypatch.setattr(np, "isin", membership)
    with pytest.raises(ValueError, match="one valid class label"):
        model.predict(X[:14])
    assert calls == [(6, 2**64 - 3), (6, 2**64 - 4), (2, 2**64 - 5)]


@pytest.mark.parametrize("hook", ["isin", "all"])
def test_callback_type_error_propagates(fitted, monkeypatch, hook):
    model, X, _ = fitted
    failure = TypeError("The `dtype` and `signature` arguments to ufuncs only select the general DType")
    def fail(*args, **kwargs):
        raise failure
    if hook == "all":
        class Mask:
            all = staticmethod(fail)
        monkeypatch.setattr(np, "isin", lambda values, classes: Mask())
    else:
        monkeypatch.setattr(np, "isin", fail)
    with pytest.raises(TypeError) as caught:
        model.predict(X)
    assert caught.value is failure


@pytest.mark.parametrize("hook", ["min", "subtract"])
def test_numpy_callback_failure_matches_direct_membership(fitted, monkeypatch, hook):
    model, X, _ = fitted
    labels = model.final_estimator_.predict(X)
    # A ufunc or partial can raise inside NumPy without a Python callback frame.
    replacement = (partial(np.minimum.reduce, dtype=model.classes_.dtype)
                   if hook == "min" else np.add)
    monkeypatch.setattr(np, hook, replacement)
    try:
        mask = np.isin(labels, model.classes_)
    except (TypeError, OverflowError) as expected:
        with pytest.raises(type(expected)) as caught:
            model.predict(X)
        assert caught.value.args == expected.args
    else:
        # Other NumPy releases can choose a different membership algorithm.
        if mask.all():
            assert model.predict(X).tobytes() == labels.tobytes()
        else:
            with pytest.raises(ValueError, match="one valid class label"):
                model.predict(X)
