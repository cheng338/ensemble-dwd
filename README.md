# Overview

`ensemble-dwd` implements Chang Cheng's ensemble kernel Distance Weighted
Discrimination (DWD) method for binary and multiclass classification.
The package grew out of the research scripts for Chapter 5 of his Purdue dissertation.

The package includes two ensemble DWD classifiers and an SVM comparator.

- **Binary ensemble kernel DWD** (`EnsembleKernelDWD`) fits kernel DWD models
  on disjoint subsets. For each training row, it averages the models' raw signed
  scores. It selects the rows with the smallest absolute mean scores and fits
  a fresh kernel DWD model on those rows to predict new observations.
- **Multiclass ensemble kernel DWD**
  (`OvOClassifier(EnsembleKernelDWD(...))`) fits one binary ensemble per class
  pair and predicts by a one-versus-one maximum-wins vote.
- **Ensemble kernel SVM comparator** (`EnsembleKernelSVM`) averages decision
  scores from SVMs fitted on disjoint subsets. It selects training rows whose
  signed margins are closest to one and fits a final SVC on those rows.

Chapter 5 describes the four-stage ensemble DWD method.

> Cheng, Chang (2026). *Ensemble Kernel Distance-Weighted Discrimination and
> Supervised Nonnegative Matrix Factorization for Classification* [Doctoral
> dissertation, Purdue University]. Purdue University Graduate School.
> [https://doi.org/10.25394/PGS.34548831.v1](https://doi.org/10.25394/PGS.34548831.v1)

See [CITATION.cff](CITATION.cff) for citation details.

Copyright 2026 Chang Cheng. **All Rights
Reserved.** A software license has not yet been selected or granted. See
[LICENSE](LICENSE).

## Installation

Use Python 3.11 or later and the maintained `cheng338/dwd` fork. Public PyPI's
`dwd` distribution is the upstream project. If you need only DWD, its GitHub
release provides standalone wheels. [DWD 2.0.2 wheels](https://github.com/cheng338/dwd/releases/tag/v2.0.2) · [Upstream DWD](https://pypi.org/project/dwd/).

### Install the 0.4.1 release

For the published Ensemble 0.4.1 and DWD 2.0.2 pair, extract the **0.4.1
source archive**. In its root, next to `requirements-dwd.txt`, run these
commands in POSIX shell, PowerShell, or Command Prompt. The first reinstalls
the DWD wheel after checking its SHA-256 against the release lock. The second
installs Ensemble and its remaining dependencies. [Ensemble 0.4.1 source archive](https://github.com/cheng338/ensemble-dwd/releases/download/v0.4.1/ensemble_dwd-0.4.1.tar.gz).

```shell
python -m pip install --no-index --find-links https://github.com/cheng338/dwd/releases/expanded_assets/v2.0.2 --no-deps --force-reinstall --require-hashes -r requirements-dwd.txt
python -m pip install .
```

The DWD release has a native wheel for standard x86-64 Windows CPython 3.12
and a portable wheel for Python 3.11+. For a staged install or a local wheel
build, see [the release recipes in `docs/dwd-compatibility.md`](docs/dwd-compatibility.md#staged-release-installation).

### Install the tagged development pair

Download [requirements-dev3.txt](docs/requirements-dev3.txt) and run this
command from the directory containing the file in a fresh Python environment.

```shell
python -m pip install -r requirements-dev3.txt
```

Pip fetches DWD 2.0.3.dev3 and Ensemble 0.4.2.dev3 from their exact GitHub
commits. The default DWD build requires a C compiler and linker. For a portable
build, set `DWD_BUILD_ACCEL=0` in your environment before running pip.

### Install this checkout

Development Ensemble 0.4.2.dev3 requires `dwd>=2.0.3.dev3,<2.1`. Place the
matching DWD 2.0.3.dev3 checkout at `../dwd`. Run **one** of the following
from the Ensemble checkout root in your intended Python environment.

The default DWD build needs a C compiler and linker (POSIX shell, PowerShell,
or Command Prompt).

```shell
python -m pip install ../dwd .
```

For a portable build without a compiler, use this command in a POSIX shell.

```sh
DWD_BUILD_ACCEL=0 python -m pip install ../dwd .
```

For a portable build in Windows PowerShell or Command Prompt, use this command.

```bat
cmd.exe /d /c "set DWD_BUILD_ACCEL=0&& python -m pip install ../dwd ."
```

When switching build modes, start with a clean DWD source tree and add
`--no-cache-dir` to pip. The **Building and installing** section of
`docs/compiled_residual.md` in the matching DWD checkout covers both build modes.

## Basic use

Run this Python example from any directory after installation. Scikit-learn
bundles the handwritten digits data. The split reserves a quarter of the 7s
and 9s for testing, and the pipeline fits its scaler on the training rows.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ensemble_dwd import EnsembleKernelDWD

digits = load_digits()
keep = (digits.target == 7) | (digits.target == 9)
X_train, X_test, y_train, y_test = train_test_split(
    digits.data[keep], digits.target[keep],
    test_size=0.25, stratify=digits.target[keep], random_state=42,
)
model = Pipeline([("scale", StandardScaler()), ("ensemble", EnsembleKernelDWD())])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
fitted = model.named_steps["ensemble"]
print("Held-out accuracy:", model.score(X_test, y_test))
print("Stationarity target met (bases, then final):", fitted.converged_)
```

`predictions` contains one original digit label per held-out row. Accuracy
is the fraction classified correctly. The first `M` flags in `converged_`
report whether each base fit met its stationarity tolerance. The last flag
describes the final fit. A model can classify a digit correctly with that flag
false. To see why a learner stopped, read its reported `termination_reason_`,
for example `fitted.final_estimator_.termination_reason_`.

## Choosing parameters

Tune predictive settings by cross-validation on the training partition. Fit
any learned preprocessing inside each training fold. Reserve the held-out
partition for evaluating the selected pipeline.

| Parameter (default) | When to change it |
| --- | --- |
| `M=5`, `theta=0.1` | Increase `M` to average more learners or `theta` to give each learner more training rows. The `M` disjoint blocks of `max(2, int(n * float(theta)))` rows must fit in each training fold, and every block must contain both labels. |
| `sv_selection_ratio=0.3` | Increase the retained fraction to train the final model on more rows. The retained set must contain at least two rows and both labels. |
| `lambd=1e-6` | Increase the coefficient to penalize the squared kernel norm more strongly. All learners share it. |
| `q=1.0` | Use 1 for the ordinary DWD loss in Cheng's ensemble. Choose another positive exponent to study a generalized DWD loss. |
| `kernel="rbf"`, `gamma="scale"` | Use `"linear"` for a linear decision boundary. For RBF, a larger numeric `gamma` narrows each observation's influence. Set it on the Ensemble estimator. The default resolves one value from the binary training input for all its learners. |
| `stopping="objective"`, `max_iter=100` | The default checks successive objective change. Use `"optimality"` when you require the stationarity target (`tol`). Increase the per-attempt cap if a fit reaches it before meeting that target. Use `"fixed"` for an update-budget comparison. |

## Guides and attribution

The following paths are in the matching Ensemble 0.4.2.dev3 source checkout
or source distribution. When reading a detached wheel description, open the
named files there, including the root `LICENSE` and `CITATION.cff`.

- [Binary fitting, regularization and tuning in `docs/method.md`](docs/method.md) · [Numerical, resource and storage choices in `docs/choosing_options.md`](docs/choosing_options.md).
- [One-versus-one voting in `docs/multiclass.md`](docs/multiclass.md) · [Cheng's SVM comparator, adapted from Mao et al.'s support vector identification method, in `docs/ensemble-svm.md`](docs/ensemble-svm.md).
- [Dependency qualification in `docs/dwd-compatibility.md`](docs/dwd-compatibility.md) · [Testing the installed wheels in `docs/installed-tests.md`](docs/installed-tests.md).
- [MNIST and TCGA comparisons in `docs/ensemble-svm.md`](docs/ensemble-svm.md#reporting-comparisons-with-ensemble-svm).
- [Release history in `CHANGELOG.md`](CHANGELOG.md) · [Study results and limitations in `VALIDATION.md`](VALIDATION.md).

Kernel DWD fitting comes from Chang Cheng's fork of `slicersalt/dwd`, originally
authored by Iain Carmichael with upstream maintenance by David Allemang and
Kitware. The DWD dependency has separate licenses for its project code and
bundled material. [Maintained fork](https://github.com/cheng338/dwd) · [Upstream source](https://github.com/slicersalt/dwd).
