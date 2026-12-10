# DWD dependency compatibility

Ensemble DWD 0.4.2.dev13 requires `dwd>=2.0.3.dev13`. Its fresh adaptive
search uses `dwd.label_reporting.snapshot_scoring_target` to preserve the
original class-label comparisons in held-out accuracy. It uses
`dwd.model_selection.process_fold_calls` for process-parallel cross-validation.
DWD also checks frozen classifiers inside the example
search adapter during process CV. Ensemble uses
`dwd.labels.preserve_class_labels`, which preserves fitted class representatives
during model and prediction transfers. Ensemble also uses
`dwd.runtime.prediction_backend_allows_workers_v1` to check whether
package-managed scoring threads can run in the current joblib context.
Ensemble uses `dwd.runtime.named_kernel_worker_count_v1` to determine the
effective named-kernel worker count for private base fits and persistent
cache identity. Binary and OvO prediction use
`dwd.runtime.available_worker_cpus()` to apply the same joblib and
process-affinity limits when starting workers.
The minimum version provides the public DWD operations used for learner construction
and prediction, feature-name validation, label preparation, classification
reports, solver diagnostics, parallel reporting, cache identity and fitted
state inspection. DWD also owns the decision about eligible prediction
implementations through `dwd.prediction.supports_threaded_prediction_v1(model)`.
Ensemble checks its own fitted wrappers and the calling environment, assigns
the class pairs to workers and combines their integer votes.
The binary ensemble's optional second prediction worker uses the public
`prediction_jobs` keyword on the final DWD child's `decision_function`.
Each new DWD release is accompanied by an Ensemble DWD release that raises
its minimum to that DWD version. Later DWD versions are eligible for
installation.

The published DWD 2.0.2 wheels predate several required interfaces and
belong to the earlier Ensemble DWD 0.4.1 release. A missing or broken
public interface can raise during package import or when a feature first
loads it. An unsupported numerical option raises when the estimator uses
it. A versioned operation such as
`compact_solver_diagnostics_v1` must retain its documented behavior for
Ensemble versions that call it. A separately named operation allows a new
paired release to adopt changed behavior.

For partial pair recovery, DWD defines which fitted kernel values enter
the comparison between two fits. Adding a private DWD attribute or a
diagnostic outside that comparison does not invalidate a pair. Ensemble
also checks the stored model bytes, fit parameters and ordered training
rows. A pair recorded under an incompatible comparison policy cannot
authorize reuse under the current policy.

## Install and reproduce a pair

For a fresh installation, supply both local wheel paths to pip together or
install from the two project source directories. Build the development wheels
from the paired project sources and record their SHA-256 digests. Supplying
the wheel paths selects the intended DWD project when a package index carries
another project under the same distribution name. See the
[installation instructions](../README.md#installation).

To reproduce Ensemble 0.4.1, follow the [staged release installation](#staged-release-installation)
with the lock from its matching archive. Development CI selects a
specific DWD source commit, builds it and records the artifact digest. Those
identities still matter when two builds share a version. The native tests
inspect individual compiled calls so the release checks can verify which
implementation actually ran.

The runtime requires NumPy 1.26.3+, SciPy 1.11.4+, scikit-learn 1.6.1+,
joblib 1.6.0+ and threadpoolctl 3.7.0+. See [package metadata](../pyproject.toml).
On some non-UTF-8 runtimes scikit-learn 1.9.1 can raise `UnicodeDecodeError`
when displaying an estimator or pipeline as HTML. Fitting and text display
remain available. [scikit-learn display guide](https://github.com/cheng338/dwd/blob/v2.0.2/docs/dependency_display.md).

## Staged release installation

The published Ensemble 0.4.1 wheel requires exactly `dwd==2.0.2`. For either
recipe below, extract the [0.4.1 source archive](https://github.com/cheng338/ensemble-dwd/releases/download/v0.4.1/ensemble_dwd-0.4.1.tar.gz) and
run the commands from its root in a POSIX shell, PowerShell, or Command Prompt.
Use the archive's `requirements-dwd.txt`, which lists the SHA-256 hashes for
the Windows native and portable DWD wheels.

For a staged or local installation, place the matching DWD wheel or wheels
in a `wheels` directory beside `pyproject.toml` and run the following commands.

```shell
python -m pip install --no-index --find-links wheels --no-deps --force-reinstall --require-hashes -r requirements-dwd.txt
python -m pip install .
```

To build an Ensemble wheel locally after installing the locked DWD
dependency, run these commands from the same 0.4.1 source directory.

```shell
python -m pip install build
python -m build
python -m pip install dist/ensemble_dwd-0.4.1-py3-none-any.whl
```

The hash-checked pip command reinstalls DWD even when a copy was already
present. Other dependencies must be installed or available to pip. To
force the portable build, place only that wheel in `wheels`. The native
release wheel targets standard x86-64 Windows CPython 3.12. Linux users can
also build native helpers from DWD's matching sources. [DWD compiled-helper guide](https://github.com/cheng338/dwd/blob/v2.0.2/docs/compiled_residual.md).

## Qualify a new DWD release

1. Build the new DWD wheel and the candidate Ensemble wheel. Retain their
   source identities, versions and SHA-256 digests. Verify the Ensemble
   wheel and sdist declare the same DWD minimum.
2. In a fresh environment, let pip resolve and install the two artifacts.
   Run `python -m pip check` and confirm the two imports come from the
   installed wheels. When qualifying an Ensemble wheel with a later DWD
   version, also check it with its declared DWD minimum.
3. Exercise the public interfaces with the installed tests for labels
   and scoring, diagnostics, cache reuse, checkpoint recovery and final
   fitting. Use the candidate source's native or portable route checks for
   the build being qualified. The [installed-wheel procedure](installed-tests.md)
   gives the commands and the supported complete-suite matrix.

Report the actual DWD versions and artifacts tested. A locally versioned
development build can exercise the resolver and the public interfaces before a
second release is available. Qualification of a published release requires
testing its actual distribution artifacts.
