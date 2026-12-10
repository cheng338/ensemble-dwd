"""Ensemble fitting preserves the represented values of extreme discrete class IDs."""
from functools import wraps
import json
import pickle
import subprocess
import sys
import warnings

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.svm import SVC

from dwd.labels import label_accuracy_score


def binary_model(kind):
    from ensemble_dwd import EnsembleKernelDWD, EnsembleKernelSVM

    options = dict(M=1, theta=1., sv_selection_ratio=1., random_state=4,
                   kernel="linear")
    if kind == "dwd":
        return EnsembleKernelDWD(max_iter=8, stopping="fixed", **options)
    return EnsembleKernelSVM(**options)


@pytest.mark.parametrize("kind", ["dwd", "svm"])
@pytest.mark.parametrize("dtype,policy", [(np.float32, "warn"), (np.float64, "raise")])
@pytest.mark.parametrize("adjacent", [False, True])
def test_binary_extreme_labels_match_integer_relabeling(kind, dtype, policy, adjacent):
    X = np.array([[-3.], [-2.], [-1.5], [-1.], [-.75], [-.5], [1.], [2.]])
    ids = np.array([0] * 6 + [1] * 2)
    maximum = dtype(np.finfo(dtype).max)
    lower = np.nextafter(maximum, dtype(0)) if adjacent else -maximum
    classes = np.array([lower, maximum], dtype=dtype)
    y = classes[ids]
    arithmetic = {"all": "raise"} if policy == "raise" else {"invalid": "warn", "over": "warn"}
    with warnings.catch_warnings(), np.errstate(**arithmetic):
        warnings.simplefilter("error", RuntimeWarning)
        reference = binary_model(kind).fit(X, ids)
        model = binary_model(kind).fit(X, y)
        np.testing.assert_array_equal(model.selected_indices_, reference.selected_indices_)
        np.testing.assert_array_equal(model.consensus_scores_, reference.consensus_scores_)
        for actual, ordinary in zip([model, *model.estimators_, model.final_estimator_],
                                    [reference, *reference.estimators_, reference.final_estimator_]):
            np.testing.assert_array_equal(actual.classes_, classes)
            assert actual.classes_.dtype == y.dtype
            np.testing.assert_array_equal(actual.decision_function(X), ordinary.decision_function(X))
            pred = actual.predict(X)
            assert pred.dtype == y.dtype
            np.testing.assert_array_equal(pred, classes[ordinary.predict(X)])
            if kind == "svm" and actual is not model:
                assert type(actual) is SVC
                held = pred.copy()
                held[:3] = np.where(held[:3] == classes[0], classes[1], classes[0])
                assert label_accuracy_score(held, pred, sample_weight=np.arange(1, 9)) == 30 / 36
        # The first three observations receive weights 1, 2, and 3.
        held = model.predict(X)
        held[:3] = np.where(held[:3] == classes[0], classes[1], classes[0])
        assert model.score(X, held, sample_weight=np.arange(1, 9)) == 30 / 36
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.predict(X), model.predict(X))


@pytest.mark.parametrize("child", ["ensemble-dwd", "svc"])
def test_ovo_maps_extreme_original_ids_to_signed_child_labels(child):
    from ensemble_dwd import OvOClassifier

    def fresh():
        base = SVC(kernel="linear") if child == "svc" else binary_model("dwd")
        return OvOClassifier(base)

    X = np.array([[-3.], [0.], [3.], [-2.], [.2], [2.],
                  [-2.5], [-.2], [2.5]])
    ids = np.tile(np.arange(3), 3)
    maximum = np.finfo(float).max
    classes = np.array([-maximum, np.nextafter(maximum, 0.), maximum])
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error", RuntimeWarning)
        reference = fresh().fit(X, ids)
        model = fresh().fit(X, classes[ids])
        np.testing.assert_array_equal(model.classes_, classes)
        assert model.classes_.dtype == classes.dtype
        np.testing.assert_array_equal(model.pairs_, classes[reference.class_pair_indices_])
        np.testing.assert_array_equal(model.vote_counts(X), reference.vote_counts(X))
        pred = model.predict(X)
        np.testing.assert_array_equal(pred, classes[reference.predict(X)])
        assert pred.dtype == classes.dtype
        for i, binary in enumerate(model.estimators_):
            np.testing.assert_array_equal(model.pair_indices_[i], reference.pair_indices_[i])
            np.testing.assert_array_equal(binary.classes_, [-1, 1])
            np.testing.assert_array_equal(binary.predict(X), reference.estimators_[i].predict(X))


@pytest.mark.parametrize("kind", ["dwd", "svm", "ovo"])
def test_failed_extreme_refit_drops_previous_model(kind):
    from ensemble_dwd import OvOClassifier

    X = np.arange(8.).reshape(-1, 1)
    maximum = np.finfo(float).max
    y = np.array([-maximum] * 6 + [maximum] * 2)
    model = OvOClassifier(SVC()) if kind == "ovo" else binary_model(kind)
    with np.errstate(all="raise"):
        model.fit(X, y)
        y[-1] = np.nan
        with pytest.raises(ValueError):
            model.fit(X, y)
        with pytest.raises(NotFittedError):
            model.predict(X)


@pytest.mark.parametrize("jobs", [1, 2])
def test_ovo_wide_projected_labels_preserve_ineligible_refit(jobs):
    import pandas as pd
    from ensemble_dwd import EnsembleKernelSVM, IneligibleSubsetError, OvOClassifier
    from joblib import parallel_config

    # Linux longdouble can represent this integral label. Its exact Python
    # integer projection also lets narrower platforms exercise the same case.
    large = np.ldexp(np.longdouble(1), 15999) if np.finfo(np.longdouble).maxexp > 15999 else 1 << 15999
    classes = np.array([0, large, -large])
    codes = np.repeat(np.arange(3), 4)
    X = codes.astype(float)[:, None]

    class Projected(pd.Series):
        def __array__(self, dtype=None, copy=None):
            return classes[codes]

    y = Projected(codes)
    model = OvOClassifier(EnsembleKernelSVM(M=1, theta=1., sv_selection_ratio=1.,
                                            random_state=3), n_jobs=jobs)
    with np.errstate(all="raise"), parallel_config(backend="threading"):
        model.fit(X, y)
        assert model.score(X, y) == 1.
        model.set_params(estimator__theta=.25)
        with pytest.raises(IneligibleSubsetError, match="OVO pair") as caught:
            model.fit(X, y)
        assert "single-class base subsets" in str(caught.value)
        with pytest.raises(NotFittedError):
            model.predict(X)


def test_svm_subclass_can_interpret_the_original_training_ids():
    from ensemble_dwd import EnsembleKernelSVM

    class RecordingSVC(SVC):
        def fit(self, X, y):
            classes, codes = np.unique(y, return_inverse=True)
            self.seen_y_ = y.copy()
            super().fit(X, codes)
            self.classes_ = classes
            return self

    class CustomEnsemble(EnsembleKernelSVM):
        def _make_estimator(self, gamma):
            return RecordingSVC(kernel="linear")

    maximum = np.finfo(float).max
    y = np.array([-maximum, maximum] * 4)
    X = np.where(y < 0, -1., 1.)[:, None]
    with np.errstate(all="raise"):
        model = CustomEnsemble(M=1, theta=1., sv_selection_ratio=1.).fit(X, y)
    np.testing.assert_array_equal(model.estimators_[0].seen_y_, y[model.subset_indices_[0]])
    np.testing.assert_array_equal(model.final_estimator_.seen_y_, y[model.selected_indices_])
    np.testing.assert_array_equal(model.predict(X), y)


def check_svc_hook(monkeypatch, method, on_base=False):
    stock = getattr(SVC, method)

    # Both hooks deliberately interpret labels supplied by the ensemble.
    def custom_fit(self, X, y):
        self.seen_y_ = y.copy()
        classes, codes = np.unique(y, return_inverse=True)
        fitted = stock(self, X, codes)
        fitted.classes_ = classes
        return fitted

    def custom_targets(self, y):
        self.seen_y_ = y.copy()
        classes, codes = np.unique(y, return_inverse=True)
        result = stock(self, codes)
        self.classes_ = classes
        return result

    owner = next(cls for cls in SVC.__mro__ if method in vars(cls)) if on_base else SVC
    replacement = custom_fit if method == "fit" else custom_targets
    monkeypatch.setattr(owner, method, wraps(stock)(replacement))
    maximum = np.finfo(float).max
    classes = np.array([np.nextafter(maximum, 0.), maximum])
    ids = np.tile([0, 1], 4)
    y = classes[ids]
    X = ids.astype(float)[:, None]
    with np.errstate(all="raise"):
        model = binary_model("svm").fit(X, y)
    np.testing.assert_array_equal(model.estimators_[0].seen_y_, y[model.subset_indices_[0]])
    np.testing.assert_array_equal(model.final_estimator_.seen_y_, y[model.selected_indices_])
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize("method", ["fit", "_validate_targets"])
def test_stock_svc_with_replaced_method_receives_original_ids(monkeypatch, method):
    check_svc_hook(monkeypatch, method)


@pytest.mark.parametrize("method", ["fit", "_validate_targets"])
@pytest.mark.parametrize("owner", ["SVC", "base"])
def test_svc_hook_before_ensemble_import(method, owner):
    script = """
import json, runpy, sys
sys.path[:] = json.loads(sys.argv[1])
case = runpy.run_path(sys.argv[2])
assert 'ensemble_dwd.svm' not in sys.modules
with case['pytest'].MonkeyPatch.context() as patch:
    case['check_svc_hook'](patch, sys.argv[3], on_base=sys.argv[4] == 'base')
"""
    subprocess.run([sys.executable, "-IB", "-c", script, json.dumps(sys.path),
                    __file__, method, owner], check=True, timeout=120)
