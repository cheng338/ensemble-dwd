"""Contracts for example workflows using DWD's label reporting API."""

from importlib.util import module_from_spec, spec_from_file_location, spec_from_loader
from pathlib import Path
import sys
from types import ModuleType

from dwd import label_reporting
import numpy as np
import pytest


def load_reporting_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "evaluation_reporting.py"
    spec = spec_from_file_location("evaluation_reporting", path)
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)


def test_installed_provider_serves_search_hashes_scores_and_report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from evaluation_reporting import classification_report
    from search_support import data_fingerprint, label_accuracy_score

    values = np.array([2**53, 2**53 + 1], dtype=np.uint64)
    rounded = values.astype(float)
    assert label_accuracy_score(values, rounded) == .5
    report = classification_report(values, rounded)
    assert [row["label"] for row in report["per_class"]] == values.tolist()
    assert [row["correct"] for row in report["per_class"]] == [1, 0]
    features = np.array([[0], [1]], dtype=np.uint8)
    target = np.array(["word", "word\0"], dtype=object)
    assert data_fingerprint(features, target)["y"]["sha256"] == "236dac3a7b21f17ce673690a4635abf9b8c294d56a18ddf73aded64f97ecd66c"


@pytest.mark.parametrize("missing", ["dwd.label_reporting", "dwd._missing_dependency"])
def test_broken_installed_provider_import_propagates(monkeypatch, missing):
    error = ModuleNotFoundError("provider initialization failed", name=missing)

    class BrokenProvider:
        def find_spec(self, fullname, path, target=None):
            if fullname == "dwd.label_reporting":
                return spec_from_loader(fullname, self)

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            raise error

    monkeypatch.delitem(sys.modules, "dwd.label_reporting", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenProvider(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError) as raised:
        load_reporting_example()
    assert raised.value is error


def test_reporting_example_requires_complete_public_provider(monkeypatch):
    name = "dwd.label_reporting"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    with pytest.raises(ImportError, match="comparison_witnesses"):
        load_reporting_example()
    monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ModuleNotFoundError) as raised:
        load_reporting_example()
    assert raised.value.name == name


def test_provider_checks_source_lengths_and_broadcasts_one_representative():
    matches = label_reporting.exact_label_matches
    assert matches(["one", "two"], ["one"]).tolist() == [True, False]
    class Source:
        def __array__(self, dtype=None, copy=None):
            calls.append("project")
            return np.array(["a", "b"], dtype=object)

    calls = []
    source = Source()
    assert matches([1, 2], [1], value_source=source).tolist() == [True, False]
    assert calls == []
    assert matches(["x", "x"], ["x", "x"], value_source=source,
                   label_source=["a", "c"]).tolist() == [True, False]
    assert calls == ["project"]
    for values, labels in (([1], [1, 2]), ([1, 2, 3], [1, 2])):
        with pytest.raises(ValueError, match="number of values"):
            matches(values, labels)
    with pytest.raises(ValueError, match="value source"):
        matches(["x", "y"], ["x"], value_source=["x"])
    with pytest.raises(ValueError, match="label source"):
        matches(["x", "y"], ["x"], label_source=["x", "y"])


@pytest.mark.parametrize("base", [str, bytes, np.str_, np.bytes_])
def test_fingerprint_uses_the_actual_text_base_without_instance_class_lookup(monkeypatch, base):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from search_support import data_fingerprint

    class Text(base):
        @property
        def __class__(self):
            raise AssertionError("a label's __class__ descriptor was called")

    class Opaque:
        @property
        def __class__(self):
            raise AssertionError("an opaque label's __class__ descriptor was called")

    rows = np.empty(1, dtype=object)
    first, second = (("a", "b") if issubclass(base, str) else (b"a", b"b"))
    rows[0] = Text(first)
    assert label_reporting.text_label_base(rows[0]) is base
    fingerprint = data_fingerprint([[0]], rows)
    rows[0] = Text(second)
    assert data_fingerprint([[0]], rows) != fingerprint
    rows[0] = Opaque()
    assert data_fingerprint([[0]], rows, required=False) is None
