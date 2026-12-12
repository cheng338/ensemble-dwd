# Ensemble kernel SVM comparator

`EnsembleKernelSVM` provides a binary kernel SVM comparison method alongside Chang
Cheng's ensemble kernel DWD. It uses scikit-learn's compiled LIBSVM `SVC`
implementation for every base learner and the final fit. No new numerical
dependency is required.

See [Choosing Ensemble options](choosing_options.md#svm-specific-choices) for
when to change shrinking, solver budgets, caching or prediction allocation, and
for the separate shared search/recovery controls.

`OvOClassifier(EnsembleKernelSVM(...))` provides multiclass classification:
each class pair trains its own binary ensemble, and the pair's final SVC
casts one vote. The maximum-wins rule matches the ensemble DWD wrapper.
See [multiclass use](#multiclass-use) for an example and
[the ensemble DWD multiclass guide](multiclass.md) for the shared voting design.

## Method

1. Shuffle the training rows once and divide the first
   `M * max(2, floor(theta * n))` indices into `M` disjoint subsets of equal
   size. This is the same label-independent sampler as ensemble DWD. Every
   block must contain both classes; an ineligible draw is reported without
   resampling. See [sampling constraints](method.md#sampling-and-invalid-selections).
2. Fit one SVC to each subset using the chosen kernel and calculate their arithmetic mean raw
   decision value g on every row supplied to this fit.
3. Encode the ordered binary labels as -1 and +1 and rank by
   `abs(y_signed * g - 1)`. Keep `floor(sv_selection_ratio * n)` observations,
   resolving exact ties by input row order.
4. Fit a fresh SVC with the same kernel on the selected observations. Its predictions are the
   ensemble's predictions; the base models are used for selection only.

Finite, integer-valued floating-point class IDs can exceed the signed integer
range. The ensemble and its retained SVCs predict the original IDs.
Use `model.score(X, y, sample_weight=weights)` to score the ensemble. To score
an individual SVC on those IDs, use the same label-aware accuracy calculation.
Scikit-learn's own `SVC.score` can reject these labels during target validation.

```python
from dwd.labels import label_accuracy_score

learner = model.final_estimator_
accuracy = label_accuracy_score(y, learner.predict(X), sample_weight=weights)
```

The signed score implements a ranking around Mao et al.'s condition
`y * g ≈ 1`. Mao's paper instead uses a squared-loss kernel coefficient fit
after selection. This package follows Mao's disjoint-subset sampling and
uses a hinge-loss SVC refit. It is an SVI-inspired comparison variant, not
an exact reproduction of Mao's algorithm. The paper does not
specify the retained-fraction grid used here. [Mao et al., *Fast Kernel SVM
Training via Support Vector Identification*, ICPR 2016, Eqs. 1–9](https://projet.liris.cnrs.fr/imagine/pub/proceedings/ICPR-2016/media/files/0649.pdf).

Version 1 of Cheng's October 2026 Purdue dissertation describes the signed
condition `y * g ≈ 1` in §4.2.1 (p. 51). In §5.2.2 (p. 58) the practical
comparator ranks observations by `abs(y_signed * g - 1)` and fits a new kernel
SVM. This package uses that selection rule and a final hinge-loss SVC.
[Deposited dissertation, version 1](https://doi.org/10.25394/PGS.34548831.v1).

Earlier dissertation wording used the unsigned score `abs(abs(g) - 1)`.
It agrees with the signed score on correctly classified observations and can
differ on misclassified observations. Historical results obtained with that
unsigned rule must retain that label. The saved 0.3.0 MNIST study used signed
ranking. Ensemble DWD uses `abs(g)`. [0.3.0 study record](mnist-validation-0.3.0.md).

Neither rule is an exact detector of the full-data SVM's support vectors.
Accuracy and time advantages require measurement. Both ensemble methods
fit base classifiers, select rows, and fit a final classifier of the same family.

## Defaults and regularization

| Parameter | SVM default | Relationship to ensemble DWD |
|---|---:|---|
| M | 5 | Same |
| theta | 0.1 | Same |
| sv_selection_ratio | 0.3 | Same |
| random_state | 42 | Same sampler and repeatable subsets |
| kernel | `"rbf"` | Explicit alternatives: `"linear"` and `"poly"` |
| degree | 3 | Positive integer polynomial degree; ignored by other kernels |
| coef0 | 0.0 | Nonnegative polynomial constant; ignored by other kernels |
| gamma | `"scale"` | Resolve once from this fit's input, then share |
| prediction_batch_size | None | One native call for the supplied rows; explicit batching remains available |
| store_base_estimators | True | Same inspectable default |
| cache_dir | None | Optional reuse of deterministic base fits |
| C | 1.0 | Native SVC convention; independently tuned |
| tol | 1e-3 | LIBSVM stopping tolerance |
| max_iter | -1 | No iteration cap; standard SVC default |
| shrinking | True | LIBSVM optimization heuristic |
| cache_size | 1024 MiB | Temporary per-active-SVC kernel-cache capacity |

SVC minimizes `0.5 * ||f||_H**2 + C * sum(hinge_loss)`, with a separate,
unregularized intercept. Ensemble SVM passes the same native `C` to each
base learner and the final SVC. On `s` training rows the equivalent
mean-hinge-loss objective has squared-norm coefficient `1 / (2 * C * s)`.
Ensemble DWD uses the same `lambd` as the squared-norm coefficient of its
mean-loss objective at both stages. [SVC formulation](https://scikit-learn.org/stable/modules/svm.html#svc) · [DWD objective](method.md#shared-parameters-and-regularization).

Both ensemble classes evaluate `gamma="scale"` as
`1.0 / (n_features * variance)`, with `variance = X.var()` on float64
training input and gamma 1 for constant data. This follows scikit-learn
SVC's evaluation order; it does not promise identical variance reductions
across data types or runtimes. All learners within a binary fit receive
exactly the same resolved coefficient. Pass an explicit numeric gamma when
the coefficient must be shared across implementations. Existing variance
and gamma range checks remain in force.

`gamma="scale"` is calculated from the full input of the current binary fit,
which must be a training fold during CV. It is not recalculated on the sampled
or selected subsets. In OvO, it resolves separately in each binary pair;
specify a numerical gamma to share it across pairs. The linear kernel ignores
gamma; its internal placeholder is 1. The polynomial kernel is
`(gamma * dot(x, z) + coef0)**degree`, with positive gamma, positive integer
degree, and nonnegative coef0. Every base and final learner uses the same
resolved kernel settings. These restrictions retain positive-semidefinite
named kernels. Callable, precomputed, and sigmoid kernels are unsupported.
Feature inputs remain dense. RBF remains the default, and the MNIST examples
and parameter grids continue to use RBF.

Kernel, degree, and coef0 are part of base-cache and CV-checkpoint identities.
Changing them requires new fits. Previously saved RBF models remain readable;
missing polynomial settings receive their ignored RBF defaults on loading.

## Reporting comparisons with Ensemble SVM

Report the row count `b` of **one** SVM base learner and the row count
`f` of the final SVC. On a fitted binary ensemble these are
`len(model.subset_indices_[0])` and `len(model.selected_indices_)`.
With shared native `C`, the base learner's
mean-loss squared-norm coefficient is `f / b` times the final learner's
coefficient. For fixed row counts, tuning `C` changes both coefficients
and preserves their ratio. Ensemble DWD's coefficient ratio is one.
These ratios describe the objectives. Predictive accuracy compares the
complete selection and refitting procedures under the stated tuning policy.

| October 2026 study | Rows per SVM base | Rows in final SVC | Base coefficient / final coefficient |
|---|---:|---:|---:|
| MNIST 2 vs 3 | 241 | 725 | 3.008 |
| MNIST 4 vs 9 | 235 | 707 | 3.009 |
| MNIST 3 vs 8 | 239 | 718 | 3.004 |
| Ten-digit MNIST, per one-versus-one pair | 112–130 | 337–390 | 3.000–3.018 |
| TCGA breast miRNA, 60% retention | 122 | 366 | 3.000 |

These are counts from the final training fits for the comparisons in
Tables 5.3, 5.9 and 5.13. For multiclass fits, compute each ratio from
the two counts for the same binary pair. For cross-validation, use the
sizes inside the training fold. For example, the TCGA base and final
counts were 97 and 292 inside a fold, giving a ratio of 3.010.
[Dissertation, chapter 5, pp. 58, 60, 65 and 70](https://doi.org/10.25394/PGS.34548831.v1)

When reporting a size-adjusted sensitivity analysis, identify which
penalty was held fixed and which parameters were retuned. For example,
holding the final SVC's `C` fixed and multiplying base `C` by the final-to-base
row-count ratio gives equal coefficients within that fit. Such a study
must recompute the base scores, repeat row selection and refit the final SVC.
Holding one mean-loss coefficient `a` across folds and refits requires
`C_s = 1 / (2 * a * s)` at each fitted size `s`.

### Sampling seeds and exclusions in the reported studies

For Ensemble DWD and Ensemble SVM, each fraction gives exclusions over the
number recorded. Count each setting once within its method, task or patient
split, and stage. An evaluation is one setting on one fold with one ensemble
seed. Final training fits are separate.

| Study and CV stage | DWD settings | DWD evaluations | SVM settings | SVM evaluations |
|---|---:|---:|---:|---:|
| September binary MNIST, full grid | 366/2,430 | 1,429/12,150 | 1,352/2,700 | 6,642/13,500 |
| October binary MNIST, base search at all retention ratios | 87/2,955 | 89/14,459 | 232/4,465 | 235/21,409 |
| Same base search, 30% retention only | 4/591 | 4/2,939 | 40/893 | 41/4,307 |
| October binary MNIST, initial confirmation at 30% | 0/137 | 0/2,055 | 0/20 | 0/300 |
| October binary MNIST, final adaptive table at 30% | 0/93 | 0/1,395 | 0/110 | 0/1,665 |
| October ten-digit MNIST, base search | 0/79 | 0/395 | 1/73 | 1/365 |
| October ten-digit MNIST, final comparable candidates | 0/180 | 0/2,700 | 0/131 | 0/1,965 |
| October TCGA, 60% retention across ten splits | 0/416 | 0/2,080 | 141/416 | 643/2,080 |

**September MNIST.** Seed 42 fixed the training draw, five common folds and
ensemble sampling. Version 0.3.0 allowed overlapping base subsets. Every
September exclusion came from a one-class final selection. Six preliminary
screening failures preceded the grid. Each method had one final fit per pair.
[Three-pair MNIST validation](mnist-validation-0.3.0.md)

**October MNIST.** Both studies used seed 42 for the development rows, folds
and base search. Confirmation used ensemble seeds 42, 1729 and 2026 on the
same five folds. The binary base search stopped some settings after a failure.
The final adaptive SVM table at 30% includes 15 fold-seed records outside
complete setting summaries. Stages reused evidence, so their totals overlap.
The 30% binary refresh ran final fits only, using saved CV including 15 scores
for its separately selected 2-vs-3 DWD setting. Each method had ten final
results per binary pair and ten in the ten-digit study. Seeds 20261001–20261010
(binary) and 20261007–20261016 (ten-digit) varied both the training rows and
ensemble draws. The spread reflects both sources on shared official test images.

The locked ten-digit configurations also show the effect of changing only the
ensemble seed. Each column uses the same five folds and the same 6,000
development images. All 15 fold-and-seed evaluations per method were eligible.

| Ten-digit validation accuracy | Seed 42 | Seed 1729 | Seed 2026 | Three-seed mean |
|---|---:|---:|---:|---:|
| Ensemble DWD | 93.2833% | 93.1833% | 93.2833% | 93.2500% |
| Ensemble SVM | 89.1167% | 88.8333% | 88.7000% | 88.8833% |

**TCGA.** Split seeds 20261012–20261021 varied the patient partitions.
The five-fold splitter and ensemble both used 20261012 within every split.
All 643 ineligible SVM fold evaluations arose at final row selection. Settings
carried across rounds count once within each split. All ten final fits per
method succeeded. The reported dispersion measures variation across splits at
a fixed ensemble seed.

## External tuning and matched budgets

`mnist_svm_param_grid(prefix="")` returns fresh lists:

| Parameter | Candidates | Count |
|---|---|---:|
| C | `10**e`, e = -4, -2, 0, 2, 4 | 5 |
| gamma | `10**e`, e = -8, -6, -4, -2, 0 | 5 |
| theta | 0.1 (fixed) | 1 |
| sv_selection_ratio | 0.1, 0.15, 0.2, 0.25, 0.3 | 5 |

M remains fixed at the estimator default 5 unless explicitly changed. Both
presets have 125 coarse candidates and 625 ensemble fits with five-fold CV.
`broad=True` restores the historical 405-candidate grid: every integer C
exponent from -4 through 4 and gamma exponent from -8 through 0, with the
same fractions and outer endpoints. These are starting grids, not universal
optima or runtime guarantees. C and DWD lambda need separate tuning; equal
candidate counts do not imply equal regularization or wall-clock cost.

The following MNIST example assumes training and test pixels are already
floating-point values in `[0, 1]`: divide raw `0-255` pixels by 255 once and
leave already scaled pixels unchanged. The pipeline applies no further
pixel transformation.

```python
from joblib import parallel_config
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from ensemble_dwd import EnsembleKernelSVM, mnist_svm_param_grid

pipeline = Pipeline([
    ("ensemble", EnsembleKernelSVM(
        cache_dir=".ensemble-svm-cache", store_base_estimators=False,
    )),
])
search = GridSearchCV(
    pipeline, mnist_svm_param_grid("ensemble__"),
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring="accuracy", n_jobs=2, pre_dispatch=2, error_score="raise",
)
# Supply only training data. Keep the final test set held out.
# with parallel_config(n_jobs=1), threadpool_limits(limits=1):
#     search.fit(X_train_unit, y_train)
#     search.score(X_test_unit, y_test)  # Evaluate only after tuning is complete.
```

The two CV workers evaluate folds. Scikit-learn then times the full-training
refit in the calling process with one job and one native thread.

This example stops on all fit errors. A broad grid may contain
ineligible single-class selections; the checkpointed example below can
exclude those specific candidates while allowing unexpected errors to stop
the run. Setting ordinary GridSearchCV's `error_score` to NaN alone would
also hide unrelated fit errors, so it is not the same policy.

The helper and estimator never run internal CV. The default CLI in
`examples/tune_mnist_svm.py` uses the shared external adaptive controller and
`CheckpointedCV`, with `regularization='C'` and prefix `ensemble__`. It expands
best/tied-best C/gamma boundaries, including new cross-combinations. Each
outward step is at most a factor of 10 or the smaller adjacent logarithmic
spacing. Repeated joint local refinement targets the top three distinct
C/gamma pairs within the explored bounds. All stages use the same five folds
and preserve earlier results. Sampling stays at 10% and M at five. Retention
stays on its five choices unless optional ratio refinement is enabled.

The initial grid remains 125 candidates, with three expansion rounds and
500 total unique candidates by default. Refinement requires valid bilateral
conditional neighbors within a factor of two and two completed stable local
rounds. Missing or invalid support cannot establish an interior winner.
Existing-coordinate repairs earn no stable-round credit. The full-strip
plateau rule can waive a distant tied outer edge after two complete
nonimproving outward levels with valid same-slice evidence; it cannot waive
the selected candidate's own bracket and is not a global-optimum certificate.
Improvement tolerance remains zero and boundary tie tolerance `1e-12`.

Use `--max-expansions`, `--max-candidates`, or `--broad-grid` explicitly.
`--no-refine` skips local rounds and factor-two tightening but still requires
valid conditional neighbors; `--refine` remains accepted. If a complete
proposed stage exceeds the remaining budget, none of that stage is evaluated.
An unresolved search records `needs_review` and preserves CV evidence without
final fitting or test scoring. These rules do not change SVC's objective
or its numerical controls.

`--refine-ratio` optionally follows the accepted C/gamma search with bounded
local retention-ratio refinement. The same complete-candidate, conditional
neighbor and budget checks apply; the SVM signed-margin selection rule and
final SVC fit remain unchanged. Defaults are three ratio rounds, two stable
rounds, an absolute ratio tolerance of `0.01`, and the initial ratio range
`[0.1, 0.3]`. Use `--ratio-bounds LOW HIGH`, `--max-ratio-rounds N`, and
`--ratio-tol X` to change those limits. These flags require `--refine-ratio`,
which is incompatible with `--no-refine`. See
[selection-ratio refinement](method.md#selection-ratio-refinement) for the
acceptance and resume rules, including acceptance restricted to the declared
range when a selected ratio is at an endpoint.

The default invocation previews costs without loading data. Starting or
resuming a search with `--run` requires NumPy 2.1 or later for saved-fold
checkpoints. After checking this requirement, the script loads a
local archive while preserving a supplied test split. Final fitting follows
an accepted saved review, then held-out scoring. Each completed fold fit and
the final refit save compact diagnostics. Use `--resume --run` with the same
output directory, settings (including policy, budgets and jobs), data, folds
and immutable numerical runtime to reuse completed folds. Unfinished fits,
including an interrupted final fit, restart. If the completion receipt has
already been committed, a verified resume performs no fitting or scoring and
returns `model=None`. A crash before that receipt is committed can require
the final fit and scoring again. `--no-cache` disables base-fit reuse, not
fold checkpoints. See the
[shared workflow and records](method.md#validation-and-proposed-search-space).

The binary tuning CLI permits moving or renaming the input archive when the
decoded training/held-out arrays and all other identity settings match.
`archive-location.json` records the original input location separately from
checkpoint identity; it is not replaced on resume. The CLI prints its current
input path before starting the workflow. The original run/cache locations and code/runtime requirements
still apply, and older path-bearing checkpoint identities are not migrated.

`work-summary.json` separates this invocation's new CV evaluations,
equivalent-ratio reuse and checkpoint replay, plus final fitting and scoring.
It reports observed base-cache outcomes separately from missing metadata and
keeps worker timing sums distinct from elapsed time and stored receipt timings.
See [work and timing summaries](method.md#work-and-timing-summaries) for the
completed-replay and interruption rules.

Eligible completed CV results are automatically shared between retention
ratios that select identical rows. Use `--no-reuse-equivalent-folds` to disable
reuse. It preserves every candidate
and the separate full-training refit; see the
[reuse conditions](method.md#equivalent-fold-reuse).

Use `--cv-seeds 42 43 44` to evaluate each candidate over the same prescribed
ensemble sampling seeds. Scores are averaged across seeds within each fold,
then across folds; all required scores must be valid. The single-seed default
and SVC settings remain unchanged. The seed count multiplies CV work, while
the candidate budget still counts parameter sets. Final fitting uses one
separate prescribed seed, set by `--refit-seed` or the configured default, 42.
See [multiple CV seeds](method.md#multiple-cv-seeds) for checkpoint, timing and
resume rules.

## Multiclass use

`OvOClassifier(EnsembleKernelSVM(...))` applies the same pairwise training and
maximum-wins voting to Chang Cheng's SVM implementation, which adapts the
support-vector-identification idea of Mao et al. (2016). Each pair selects
rows by `abs(y_signed * mean_score - 1)` and fits a final hinge-loss `SVC`.
The base subsets are disjoint within each pair. The final SVC distinguishes
the implementation from Mao's squared-loss kernel-coefficient refit; see
[the method and attribution above](#method).

Only each pair's final SVC votes, using SVC's native `predict` behavior.
The DWD-specific exactly-zero-margin convention should not be applied to
SVC. Equal total vote counts still select the smallest sorted class label.
For `M=5`, an uncached ten-class SVM fit likewise comprises 45 ensembles and
270 SVC fits. SVM uses native `C`, `tol` and `max_iter` conventions; it does
not use DWD's `lambd`, loss power or MM stopping policies.

One external CV candidate shares its parameter configuration across all
class pairs. Within each pair, the same numerical `C` is passed to all base
and final learners without sample-size rescaling. A numerical `gamma` gives
a common coefficient across pairs; `gamma="scale"` resolves separately for
each pair before sampling.

Use `mnist_svm_param_grid(prefix='ovo__estimator__')` for the nested estimator.
This constructs a training-only search; it does not launch it. Supply training
and test pixels already in `[0, 1]`, dividing raw `0-255` values by 255 once
and leaving already scaled values unchanged. No further pixel transformation
is applied.

```python
from joblib import parallel_config
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from ensemble_dwd import EnsembleKernelSVM, OvOClassifier, mnist_svm_param_grid

pipeline = Pipeline([
    ('ovo', OvOClassifier(EnsembleKernelSVM(
        M=5, random_state=42, store_base_estimators=False,
        cache_dir='.ensemble-svm-cache',
    ), n_jobs=1)),
])
search = GridSearchCV(
    pipeline, mnist_svm_param_grid(prefix='ovo__estimator__'),
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring='accuracy', n_jobs=1, pre_dispatch=1, error_score='raise',
)
# with parallel_config(n_jobs=1), threadpool_limits(limits=1):
#     search.fit(X_train_unit, y_train)  # Keep the final test set held out.
#     search.score(X_test_unit, y_test)  # Evaluate only after tuning is complete.
```

The default preset has 125 candidates; `broad=True` restores 405. Either can
be expensive across all class pairs. This example stops on any fit error.
As with DWD, an ineligible pair selection invalidates the complete multiclass
candidate.
Parameter tuning and any search-boundary review remain external to the
estimators. The checkpointed multiclass command-line example currently
demonstrates DWD; the code above shows the SVM composition.

## Parallel work, caching and diagnostics

Base fits are sequential inside one binary estimator. Parallelize external
GridSearchCV candidates/folds, or use `OvOClassifier(..., n_jobs=...)` for
pair-level parallelism in a standalone multiclass fit. Avoid running both
levels with unrestricted worker counts. A single LIBSVM SVC does not expose
an n_jobs setting; additional BLAS threads do not parallelize that solver.

The tuning command uses one estimator worker and one native thread during
the selected full-training fit and held-out prediction. The optional
`--final-native-threads` argument accepts only 1. `--jobs` controls concurrent
CV work and defaults to 1. See [native threads by phase](method.md#native-threads-by-phase).

Changing only the selection ratio can reuse the same base models and margins
through the process-safe disk cache. The final SVC is always fitted anew.
Cache identity includes the training rows/labels, sampled rows, SVM settings
and runtime/source identity; it cannot share DWD results or results from a
different CV fold. A custom subclass or random_state=None bypasses caching.
The optional disk cache and SVC's in-memory `cache_size` are distinct.

The MNIST command defaults to `--preprocessing unit`: divide raw `0-255`
pixels by 255. Omitting `--pixel-input-range` declares that raw range; the
command does not infer it. Pass `--pixel-input-range 0-1` for already scaled
pixels to avoid dividing again. Explicit `--preprocessing standard` instead
uses fold-local `StandardScaler`; the two transforms are not combined.
Changing preprocessing or its declared range requires new tuning and a
fresh run directory. See
[MNIST pixel preprocessing](method.md#mnist-pixel-preprocessing).

The tuning command exposes SVC's in-memory cache as `--cache-size MIB`, with the
same default as the estimator: 1024 MiB per active SVC. LIBSVM allocates cache
entries as needed using this capacity target, and releases them after each fit.
Metadata and LIBSVM's minimum two-column cache prevent a strict byte cap. The
cache is not retained in a fitted or serialized model. For example, `--jobs 4 --cache-size 1024`
configures about 4096 MiB of kernel-cache capacity across four concurrent CV fits.
The example prints this allowance before loading data; it does not enforce
cache-aware memory admission. Bases and the final SVC
fit sequentially within each ensemble, so the cache allowance is not multiplied
by `M + 1`. This is not a total-memory bound: data copies, models, scoring
buffers and other processes require additional memory. Choose worker count and
cache size together. A larger cache may help repeated kernel access, but is not
guaranteed to improve every dataset and can reduce feasible concurrency.

The option changes neither the parameter grid nor solver tolerance. Its value
is stored in the estimator and workflow settings and is therefore checked on
resume; changing it requires a new run directory. `--no-cache` only disables
base-fit reuse on disk and does not disable libsvm's kernel cache.

Budget worker memory for feature copies, retained models, scoring buffers
and each active SVC's cache. `store_base_estimators=False` reduces retained
models while preserving selection and diagnostic arrays.

`prediction_batch_size=None` is the SVM default: consensus scoring and final
prediction send all supplied rows to each native call. The supported named
kernels do not allocate a full query-by-support Gram matrix during prediction.
Validation still converts the complete query to float64 if needed, and SVC can
copy a noncontiguous or Fortran-ordered query into C order. Thus an unbatched
call can need a temporary `8 * n_query * n_features` bytes for this copy, in
addition to the wrapper's conversion, outputs and native workspace. Supplying
C-contiguous float64 input avoids that layout conversion. An explicit positive
batch size bounds the per-call layout copy, but does not avoid the wrapper's
full-query float64 validation or result allocation. Batching can add native
call overhead; choose it for a specific workload rather than assuming a speedup.
The outer `OvOClassifier` retains its independent vote-batching setting.

`prediction_batch_size` accepts `None` or a positive integer and can be changed
after fitting. Both `predict` and
`decision_function` revalidate it before allocating output or calling the
final SVC. Invalid values raise `ValueError` without invalidating the fitted
model; set a valid value to resume prediction.

Explicit `cache_size=200` and `prediction_batch_size=1024` retain their meanings.
Loading an older pickle preserves its stored settings rather than adopting the
new constructor defaults. Cache capacity and prediction batching are included
in base-cache and workflow-checkpoint identity; a changed fitting configuration
requires fresh compatible cache entries and a new workflow run directory.

`n_iter_`, `fit_status_` and `converged_` record each of the M base fits and
the final fit, with the final fit last. `support_counts_` and `n_support_`
record support-vector counts. Standard SVC convergence warnings remain
visible. A user-specified iteration cap may return an unconverged classifier;
it must not be reported as a converged result. Cached unconverged base fits
must retain their diagnostics and warnings.

An insufficient or single-class final selection raises `IneligibleSelectionError`,
as it does for DWD. An infeasible disjoint allocation or a one-class base block
raises its subclass `IneligibleSubsetError` before base fitting. No extra points are silently inserted and no different
classifier is substituted. Failed refits clear the fitted state. The final
SVC's own predict method is used, including its behavior at an exact zero
decision value.
