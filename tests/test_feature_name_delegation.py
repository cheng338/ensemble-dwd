"""The public wrapper owns its column contract when delegating predictions."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dwd.preprocessing import NamedColumns
from ensemble_dwd import EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier
from test_multiclass import pair_data

pytestmark = pytest.mark.filterwarnings("error:.*feature names.*:UserWarning")


def test_public_integer_guard_checks_columns_before_ensemble_scaling():
    model, X, y = classifier_data(EnsembleKernelDWD)
    X = X.set_axis([2**63, 2**63 + 1], axis=1)
    guarded = make_pipeline(NamedColumns(labels="integer"), StandardScaler(), clone(model)).fit(X, y)
    baseline = make_pipeline(StandardScaler(), clone(model)).fit(X.to_numpy(), y)
    np.testing.assert_array_equal(guarded.predict(X), baseline.predict(X.to_numpy()))
    np.testing.assert_allclose(guarded.decision_function(X), baseline.decision_function(X.to_numpy()))
    swapped = X.iloc[:, ::-1]
    with pytest.raises(ValueError):
        guarded.predict(swapped)
    model.fit(X, y)
    assert not hasattr(model, "feature_names_in_")
    np.testing.assert_array_equal(model.predict(swapped), model.predict(swapped.to_numpy()))


def classifier_data(cls):
    X, y = pair_data(n_classes=3 if cls is OvOClassifier else 2)
    X = pd.DataFrame(X, columns=pd.Index([np.str_("position"), "row_id"], dtype=object))
    if cls is OvOClassifier:
        return OvOClassifier(SVC(kernel="linear")), X, y
    options = dict(M=1, theta=1., sv_selection_ratio=1., random_state=7)
    if cls is EnsembleKernelDWD:
        options.update(max_iter=3, stopping="fixed")
    return cls(**options), X, y


@pytest.mark.parametrize("cls", [EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier])
@pytest.mark.parametrize("columns, query_columns", [
    (["position", "row_id"], [np.str_("position"), np.str_("row_id")]),
    ([np.str_("position"), np.str_("row_id")], ["position", "row_id"]),
    (["position", np.str_("position\0")], [np.str_("position"), "position\0"]),
], ids=["python-to-numpy", "numpy-to-python", "mixed-trailing-nul"])
def test_public_methods_compare_python_and_numpy_string_columns(cls, columns, query_columns):
    model, X, y = classifier_data(cls)
    X = X.set_axis(pd.Index(columns, dtype=object), axis=1)
    query = X.set_axis(pd.Index(query_columns, dtype=object), axis=1)
    model.fit(X, y)
    assert list(model.feature_names_in_) == query_columns
    scores = model.vote_counts if cls is OvOClassifier else model.decision_function
    renamed = query.set_axis(["replacement", query_columns[1]], axis=1)
    for method, args in ((model.predict, ()), (scores, ()), (model.score, (y,))):
        expected = method(X, *args)
        np.testing.assert_array_equal(method(query, *args), expected)
        with pytest.warns(UserWarning, match="does not have valid feature names") as emitted:
            np.testing.assert_array_equal(method(query.to_numpy(), *args), expected)
        assert len(emitted) == 1
        with pytest.raises(ValueError, match="same order"):
            method(query.iloc[:, ::-1], *args)
        with pytest.raises(ValueError, match="feature names"):
            method(renamed, *args)

    for frame, labels in ((X, columns), (query, query_columns)):
        assert list(frame.columns) == labels
        assert list(map(type, frame.columns)) == list(map(type, labels))


@pytest.mark.parametrize("cls", [EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier])
def test_refits_replace_or_clear_string_names(cls):
    model, X, y = classifier_data(cls)
    model.fit(X, y)
    renamed = X.set_axis(pd.Index([np.str_("new"), np.str_("names")], dtype=object), axis=1)
    model.fit(renamed, y)
    assert list(model.feature_names_in_) == list(renamed.columns)
    with pytest.raises(ValueError, match="feature names"):
        model.predict(X)
    integer_columns = X.set_axis([10, 20], axis=1)
    model.fit(integer_columns, y)
    assert not hasattr(model, "feature_names_in_")
    with pytest.warns(UserWarning, match="X has feature names"):
        np.testing.assert_array_equal(model.predict(X), model.predict(integer_columns))

    model.fit(X, y)
    with pytest.raises(TypeError, match="(feature|column) names"):
        model.fit(X.set_axis([np.str_("position"), 1], axis=1), y)
    assert not hasattr(model, "feature_names_in_")
    with pytest.raises(NotFittedError):
        model.predict(X)


@pytest.mark.parametrize("cls", [EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier])
def test_caller_mutating_column_array_cannot_change_fitted_order(cls):
    model, X, y = classifier_data(cls)
    names = np.array(["position", "row_id"], dtype=object)
    values = X.to_numpy()
    model.fit(pd.DataFrame(values, columns=names), y)
    names[:] = names[::-1].copy()
    assert list(model.feature_names_in_) == ["position", "row_id"]
    with pytest.raises(ValueError, match="same order"):
        model.predict(pd.DataFrame(values[:, ::-1], columns=names))


@pytest.mark.parametrize("cls", [EnsembleKernelDWD, EnsembleKernelSVM, OvOClassifier])
def test_public_score_checks_columns_before_custom_or_borrowed_predict(cls, monkeypatch):
    model, X, y = classifier_data(cls)
    values = X.to_numpy()
    for train, query in ((values, X), (X, values)):
        model.fit(train, y)
        expected = model.score(train, y)
        with pytest.warns(UserWarning, match="feature names") as emitted:
            assert model.score(query, y) == expected
        assert len(emitted) == 1

    swapped = X.iloc[:, ::-1]
    calls = []

    def labels(query):
        calls.append(query)
        return np.asarray(query)[:, 0]

    monkeypatch.setattr(model, "predict", labels)
    with pytest.raises(ValueError, match="same order"):
        model.score(swapped, y)
    assert not calls
    assert model.score(X, y) == 1.
    assert len(calls) == 1 and calls[0] is X

    donor = clone(model).fit(swapped, y)
    monkeypatch.setattr(model, "predict", donor.predict)
    with pytest.raises(ValueError, match="same order"):
        model.score(swapped, y)


def test_ensemble_dwd_checks_columns_before_custom_or_borrowed_margin(monkeypatch):
    model, X, y = classifier_data(EnsembleKernelDWD)
    model.fit(X, y)
    swapped = X.iloc[:, ::-1]
    calls = []

    def margin(query):
        calls.append(query)
        return np.asarray(query)[:, 0] - .5

    monkeypatch.setattr(model, "decision_function", margin)
    for method, args, expected in ((model.predict, (), y), (model.score, (y,), 1.)):
        calls.clear()
        with pytest.raises(ValueError, match="same order"):
            method(swapped, *args)
        assert not calls
        np.testing.assert_array_equal(method(X, *args), expected)
        assert len(calls) == 1 and calls[0] is X

    donor = clone(model).fit(swapped, y)
    monkeypatch.setattr(model, "decision_function", donor.decision_function)
    for method, args in ((model.predict, ()), (model.score, (y,))):
        with pytest.raises(ValueError, match="same order"):
            method(swapped, *args)
