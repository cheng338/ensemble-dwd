# Binary ensemble kernel DWD

The estimator implements the four stages in Section 5.1.1 of Chang Cheng's
dissertation, *Ensemble Kernel Distance-Weighted Discrimination and Supervised
Nonnegative Matrix Factorization for Classification* (Purdue University, 2026).
[Purdue dissertation record](https://doi.org/10.25394/PGS.34548831.v1)
`EnsembleKernelDWD` supports binary classification. `OvOClassifier` uses it
for each class pair, as described in [the multiclass method](multiclass.md).

For practical reasons to select an optional route, including its cost and
limitations, start with [Choosing Ensemble options](choosing_options.md).
This page gives the detailed mathematical, numerical and workflow contracts.

## Fit and prediction

For training rows `(X, y)` of size `n`:

1. Permute the training-row indices uniformly once. Split the first
   `M * max(2, floor(theta * n))` indices into `M` disjoint base subsets of
   equal size. Validate every subset before fitting any learner.
2. Fit an optimized kernel DWD model on every subset.
3. Evaluate each base learner's raw decision function on every training row.
   Average across learners and rank rows by the absolute average. Break ties
   by original row order. Keep exactly `floor(sv_selection_ratio * n)` rows.
4. Fit one optimized kernel DWD on these retained rows. Use this final
   classifier to predict new observations.

For both ensemble DWD and the SVM comparator, the `floor` notation above means
`int(n * float(ratio))`: validate the original ratio in `(0, 1]`, calculate the
product in Python-float precision, then round that nonnegative product down.
It does not mean exact multiplication of the represented binary ratio. For
example, Python `0.3 * 10` produces a count of three. Normalizing a NumPy scalar
does not recover precision already lost when it was constructed. A positive
wider-precision value can underflow to zero on conversion; the existing subset
minimum and selected-count eligibility checks still apply. Parameter objects
are retained unchanged for cloning and checkpoint identity.
Unsupported scalar types, including `fractions.Fraction` and
`decimal.Decimal`, are rejected with a parameter-named `ValueError`;
they are not silently converted to floats. Booleans are also rejected.

For base decision functions `f_1, ..., f_M`, the selection score is
`g(x) = sum(f_m(x) for m in range(M)) / M`. The selected rows minimize
`abs(g(x))`. There is no per-learner score normalization or probability
conversion. Selecting by the average of absolute scores would be a different
rule.

The retained rows are a consensus training subset. The term "support vectors"
here describes the selection procedure; it does not imply an exact sparse
support representation of the full-data DWD optimum.

## Sampling and invalid selections

Sampling follows the disjoint-subset rule in Mao et al. (2016), Section III-A,
for both ensemble DWD and the SVM comparator. With `N` input rows and
`k = max(2, floor(theta * N))`, the required capacity is `M * k <= N`.
One uniform random permutation supplies all blocks; the remaining rows are
unused by the base learners but remain available for scoring and final selection.
Disjointness applies within one binary fit, including each OvO class pair.
The final selected set is drawn from that fit's complete training set.

With the same ordered rows, block size, `M` and integer seed, Ensemble DWD
and Ensemble SVM draw the same blocks. This pairs comparisons of parameters
or methods on a fold. Changing row order can put different observations in
those blocks. A supplied NumPy `RandomState` is copied at its current state.
`None` starts a fresh private generator on each fit.

The permutation does not use the labels. There is no class conditioning,
stratification, redraw, or replacement of rows after sampling. Both binary
classes must appear in every sampled block. `IneligibleSubsetError` is raised
before any learner fit or base-cache lookup when the capacity is insufficient,
a class has fewer than `M` observations, or a sampled block has only one class.
It subclasses `IneligibleSelectionError`, so existing handlers continue to
recognize an ineligible candidate. An external search can report and exclude
it; `--error-score raise` retains the original exception for inspection.

The minimum block size of two is an explicit finite-data rule. The presets
fix the sampling rate at 0.1 (10%) and the examples use `M=5`. Increasing `M` requires checking the capacity on every CV
training fold and every OvO pair. Independent subset draws in older versions
could overlap; their predictions and accuracy results are historical results
for that sampling scheme and do not establish disjoint-sampling performance.

Final consensus selection follows the ranking exactly. A retained count below
two, or a selected set containing only one class, raises an error. No minority
rows are inserted afterward and no full-data or first-base-model fallback is
used. A different retention fraction is a new parameter choice to evaluate
through cross-validation.

## Shared parameters and regularization

Each base model and the final model receives the same kernel, resolved gamma,
`lambd`, `q`, stopping controls, acceleration choice, and backend. Fitted coefficients
and intercepts are learned separately. Every DWD fit uses the public optimized
solver of the paired dependency without an `implementation` selector. Its intercept remains
unregularized.
All DWD models use zero initialization. `random_state` controls subset
sampling; no random coefficient initialization is performed by the learners.

For ordinary DWD, `q=1`, the package objective is

```text
mean(V_1(y * (K @ alpha + b))) + lambd * (alpha.T @ K @ alpha)
```

with `V_1(u) = 1-u` for `u <= 1/2`, and `V_1(u) = 1/(4*u)` otherwise.
Equation 3.11 of the dissertation writes the penalty as
`lambda_dissertation / 2 * ||h||_H**2`. Consequently,
`lambda_dissertation = 2 * lambd` for the same loss and kernel. Both objectives
use the mean loss, so changing a subset's size does not introduce another
sample-count conversion. Search-grid values in this package always mean
literal package `lambd` values.

The theoretical augmented-kernel treatment of the intercept is separate from
this practical free-intercept objective. The implementation does not add a
constant kernel term or an intercept penalty to reproduce that proxy.

The free intercept of a generalized DWD learner need not be unique, even at a
global optimum. With balanced labels, an interval can keep all margins in the
linear part of the DWD loss; if the coefficients are jointly optimal, every
intercept in that interval is optimal too. Balance alone does not imply this
condition. Different optimal intercepts can produce different decision scores
and labels. In this ensemble, base-score changes can also change absolute-score
rankings and the rows retained for the final fit; a different final intercept
can change final predictions. Equal base or final training objectives alone
therefore do not prove equivalent ensembles or CV scores.

The fixed zero initialization, raw-score aggregation and row-index tie rule
remain unchanged. No intercept centering, extra penalty or canonical optimum
selection is applied. Retain score, label, selected-row and reproducibility
checks; non-uniqueness must be established for a particular discrepancy, not
assumed as its cause. The paired DWD guide's section "The free intercept need
not be unique" provides an exact example and distinguishes this property from
MM equation-residual refinement.

The default `q=1` matches the dissertation's stated loss. Generalized positive
`q` values, when requested, describe an extension of that method.

### Fitting and scoring weights

`EnsembleKernelDWD`, `EnsembleKernelSVM` and `OvOClassifier` do not accept
training `sample_weight`, including an explicit `None`. Their inherited
`score(X, y, sample_weight=weights)` still supports weighted accuracy. These
estimators cannot be used as AdaBoost base estimators requiring weighted fits.

DWD 2.0.0 removed its formerly unsupported weight
arguments. Direct users of its base estimators or standalone solvers must omit
the argument and use the documented keyword boundaries for other controls.
Saved DWD metadata requests are not rewritten, and cloning retains stale
requests; construct a fresh estimator from its parameters and reapply only
supported requests before refitting. See DWD's
[argument and metadata migration](https://github.com/cheng338/dwd/blob/v2.0.2/docs/fitting_and_conic_persistence.md#fitting-arguments-and-metadata).

DWD's separate conic DWD/SVM persistence and margin-expression repairs do not
change this package's kernel ensemble algorithms. `EnsembleKernelSVM` uses
scikit-learn's SVC, not `dwd.svm.SVM`; conic timings are not ensemble timings.

### Public solver API upgrade

Ensemble DWD 0.4.0 introduced this migration with DWD 2.0.1. DWD 2.0.0
removed the public `implementation` and `solver_mode` selectors and `implicit_P`
from `KernGDWD`. `KernGDWDCV` already omitted that argument, and the
linear estimators continue to accept it.
Ensemble DWD calls the optimized solver directly. An older Ensemble that
forwards `implementation` cannot construct learners with this API.

Removing that forwarded keyword preserves the ensemble's zero initialization,
sampling, selection and regularization. Separately, new DWD fits require a
concrete affine policy. Replace any explicit `affine_computation='auto'` with
`'joint'` in estimators, pipelines and grids. Keep `residual_check_order='auto'`
for route-specific residual ordering. See [joint affine scoring](#joint-affine-scoring)
and the [numerical controls](#numerical-controls).

Persistent base-cache identity includes package sources, so the source upgrade
creates a miss/new entry rather than promoting an old entry. Checkpoint resume
rejects changed source/runtime identity. Start a new run directory instead of
rewriting provenance to force continuation. Old serialized objects have no
arbitrary cross-version compatibility guarantee; loading one does not correct
its learned coefficients or historical fitting algebra. Retain original
artifacts/environments to reproduce historical fits. Refitting an upgraded
model is new computation on the original training data, not an automatic
conversion of a saved model.

For callers using DWD directly, dropping a former reference request can select
different initialization and automatic solver policies and change finite-budget
scores or labels. See the [DWD kernel migration guide](https://github.com/cheng338/dwd/blob/v2.0.1/docs/kernel_dwd.md). Ensemble has
always selected the optimized route and zero initialization, so it does not
introduce that reference-to-auto policy switch.

## Kernel and gamma

For the RBF kernel, the convention is

```text
K(x, z) = exp(-gamma * ||x-z||**2)
```

Thus gamma multiplies squared distance; it is not a standard-deviation
bandwidth. If a bandwidth `sigma` is defined by
`exp(-||x-z||**2 / (2*sigma**2))`, then `gamma = 1/(2*sigma**2)`.

`gamma='scale'` is resolved from the complete current training input and reused
for all subset models and the final refit. Numeric gamma values are also
shared. With external preprocessing in a cross-validation pipeline, this is
the transformed training fold, not the held-out fold. The shared value is
available as `gamma_` after fitting.

For `gamma="scale"` the implementation evaluates `1.0 / (n_features * X.var())`
on the float64 input. If the computed variance is zero, constant input uses
1 and nonconstant input raises an error. A nonfinite variance or computed
gamma requires rescaling or an explicit numeric gamma. The order of operations can
give different last bits from the earlier `(1.0 / n_features) / variance`.
For `gamma="auto"` the coefficient is `1 / n_features`. Supply the same
numeric coefficient to share it across implementations or class pairs.

For kernels that do not use top-level gamma, including linear and callable
kernels, `gamma_` is `None`. A callable receives its explicit `kernel_kws`
only; the estimator does not inject top-level gamma into that callable.

For built-in kernels, gamma belongs in the estimator's `gamma` parameter and
must not also appear in `kernel_kws`. Other supported kernel keywords belong
in `kernel_kws`. A precomputed training kernel is unsupported because subset
fitting and subsequent query evaluation require explicit row correspondence.

## Numerical controls

`stopping='objective'` uses the DWD dependency's successive-objective rule with
`obj_tol=1e-5` and at most `max_iter=100` updates by default. `stopping='fixed'`
and `stopping='optimality'` are explicit alternatives; `tol` controls the latter.
There is no automatic validation split or validation-based early stopping.

The default `acceleration='auto'` resolves to restarted MM on compatible MM
backends and to ordinary updates for L-BFGS. Resolution does not depend on the
data or stopping policy. `acceleration=None` retains ordinary MM updates.
The constructor keeps the requested policy; `requested_acceleration_` and
`acceleration_` report its fitted request and effective value. Each learner
receives the concrete effective policy, which is also retained as bounded
scalar metadata in lean and cached base diagnostics. Missing requested
acceleration uses auto for cloning and new fits; explicit None retains ordinary
MM. Changing stopping or
acceleration can change raw decision values and therefore the consensus set,
even when base classification signs agree. Evaluate such changes through the
complete estimator. `converged_` reports the dependency's checked numerical
criterion separately from iteration counts and stopping policy.

`backend='auto'` retains the optimized DWD dependency's default backend.
Use `backend='spectral'` or `backend='cholesky'` to select an MM representation,
or `backend='lbfgs'` for the dependency's alternative optimizer. The choice is
shared across every base and final fit, including each multiclass pair, and
forms part of the base-cache key. Runtime depends on the data and parameters;
no backend is uniformly faster. Finite-budget scores and selected rows can
differ, so validate an explicit backend through the complete estimator.

The explicit option `residual_check_order='adaptive'` changes the order of
existing residual checks in optimized Cholesky MM. It requires
`backend='auto'` or `'cholesky'`; both `acceleration=None` and `'restart'`
are supported. New ensembles default to `'auto'`, resolving to adaptive for
eligible auto/Cholesky learners and `refinement_first` for spectral/L-BFGS.
Explicit settings remain available. Automatic spectral recovery uses the original check
order, and anchor recovery retains its original checks. After fitting,
`requested_residual_check_order_` records the ensemble request and
`residual_check_order_` the final learner's effective policy. Each
`base_diagnostics_` entry preserves its own reported request and orders,
including recovery on a different backend. The option does not
loosen tolerances or recovery limits, but a different accepted coefficient
state can change finite-iteration scores, selected rows and predictions.
Validate it through the complete ensemble before relying on its results.
The rules for restart proposals, objective-descent checks and restart decisions are unchanged.
The policy can avoid repeated speculative corrections that fail their checks;
it does not omit the accurate assessment needed to accept the original state.

Prediction is evaluated in batches to limit query-kernel allocations.
Training still uses dense kernel matrices. At `M=5`, an uncached successful fit
consists of six DWD fits. The default `base_jobs=1` trains them sequentially;
optional [parallel base fitting](parallel-base-fitting.md) can run eligible
base learners concurrently, followed by the final refit. Parallelize outer
cross-validation jobs within an explicit memory budget. A single largest
training kernel needs at least
`8 * max(floor(theta*n), floor(sv_selection_ratio*n), 2)**2` bytes in float64;
factorization, recovery, feature storage and other workers require additional
memory. This formula is a lower bound, not an estimate of peak RAM.

### Factor and inverse actions

`linear_action="factor"` is the default for the DWD shifted system.
An explicit `"inverse"` constructs the inverse once per eligible solve for
repeated matrix-vector actions. The kernel acceptance and recovery checks
still apply. Each active fit adds `8*n*n` bytes for the inverse, and setup
can hold three arrays of that size plus native workspace. Budget for each
concurrent learner. The inverse is discarded after the solve. The
fitted ensemble reports `requested_linear_action_` and the final learner's
effective `linear_action_`. The base policies remain available in lean and
cached diagnostics.
Short fits may not amortize setup. A paired dependency that cannot honor
the explicit option raises `ImportError`.

### Choosing optimality stopping

Keep `stopping='objective'` as the practical default when its returned-model
quality and diagnostics are adequate. Opt into `stopping='optimality'` when
your application requires a numerical stationarity target, when comparing
workflows at a common achieved optimization tolerance, or when the default's
reported residuals are too large for the precision needed downstream.
Tighter optimization alone does not guarantee better predictive accuracy.

The option is shared by **all `M` base learners and the final learner**. It can
require substantially more updates and increase full ensemble/CV time, even on
ordinary workloads. It can also change decision scores, consensus ordering and
selected rows. Evaluate the complete ensemble with training-fold validation
when selecting this policy; do not tune it on the heldout test set. The estimator
does not silently use one stopping policy for the bases and another for the final
learner.

Choose `tol` in the numerical scale of the problem and an explicit `max_iter`
budget appropriate to that target. Selecting optimality with the default 100
updates can still return an unconverged learner. Increasing the budget does not
guarantee convergence. The kernel budget is per attempt; a permitted automatic
spectral restart can add work. A successful `fit` call alone is not proof that
every learner met the tolerance.

```python
from ensemble_dwd import EnsembleKernelDWD

model = EnsembleKernelDWD(
    stopping='optimality', tol=1e-6, max_iter=1000,
).fit(X_train, y_train)

# Entries are the M base learners, followed by the final learner.
print(model.n_iter_, model.converged_)
print('Final residual:', model.final_estimator_.stationarity_residual_)
if not bool(model.converged_.all()):
    raise RuntimeError('At least one learner did not meet the stationarity target.')
```

The budget of 1000 is illustrative, not a universal recommendation. Inspect
`base_diagnostics_` for each base's `converged`, `stationarity_residual` and
`termination_reason`, and `final_estimator_` for the final model's diagnostics.
Base diagnostic dictionaries remain available when `store_base_estimators=False`;
use `.get(...)` for fields that may be absent in older cached records and treat
missing information as unknown. There is no single aggregate ensemble
`stationarity_residual_`. These checks assess numerical stationarity, not a
general prediction-error or global-accuracy certificate. The objective default
already performs terminal checks and reports a missed target as nonconvergence.

### Optional direct RBF computation

`EnsembleKernelDWD(rbf_computation='direct')` selects direct coordinate
differences for every kernel pair in each base model and the final refit.
For eligible new fits, the default `'standard'` selectively recomputes
cancellation-sensitive distances using coordinate differences while retaining
the original arithmetic for unflagged pairs. Other standard routes retain
their existing construction. Neither policy guarantees universally correct
rounding or identical predictions for every batch shape. The paired DWD dependency provides both policies.
[Development dependency range and released-pair instructions](dwd-compatibility.md).

Direct computation supports the named `kernel='rbf'` with the corrected Schur
solver used by this estimator. Set gamma through the usual top-level `gamma`
parameter and leave `kernel_kws` empty or `None`; extra kernel keywords are
unsupported for this option. The resolved gamma is shared by every learner.
Other kernels retain their existing behavior with the standard policy; asking
for direct computation with an unsupported configuration raises.

The option changes finite-precision evaluation of
`exp(-gamma * ||x-z||**2)`, with range-safe handling of exceptional distances.
It addresses the demonstrated RBF self/equal-copy discrepancy and cancellation
between nearby large vectors. It leaves the DWD objective, free intercept,
solver acceptance checks, disjoint sampling, averaging of raw base scores,
ranking by absolute consensus score and fresh final refit unchanged. More
accurate rounded kernel entries can nevertheless change close score rankings,
selected rows and predictions. Sequential distance sums are not universally
correctly rounded, and ordinary score/intercept rounding remains possible
with the default affine computation policy.

Direct computation can improve sensitive kernel calculations at a cost. In a
historical comparison with standard arithmetic before selective distance repair
was added, ten paired MNIST 2-vs-3 prediction measurements per estimator used
one native thread. Direct computation took about 6 times as long for the
complete ensemble prediction pipeline and 18 times as long for standalone
full-kernel DWD. Four pairs had background-CPU flags; the unflagged results
retained the same conclusion. These ratios describe that earlier build and
those workloads, not the current selective policy. Six saved MNIST fits retained
test labels and accuracies and the three ensembles retained selected rows;
sensitive synthetic cases did change selections and labels.

The option is included in cache and checkpoint identity. Old fitted models
retain their original kernel policy; changing the constructor parameter
affects the next fit. Configure `ensemble__rbf_computation='direct'` in the
binary [search pipeline](#binary-grid-search), or
`ovo__estimator__rbf_computation='direct'` in the [multiclass pipeline](multiclass.md#multiclass-grid-search). The
existing parameter grids and command-line defaults remain unchanged. This
option applies to ensemble DWD, not `EnsembleKernelSVM`.

<a id="optional-joint-affine-scoring"></a>

### Joint affine scoring

`EnsembleKernelDWD(affine_computation='joint')` forwards the same numerical
policy to every base learner and the fresh final DWD fit, including each
pair inside `OvOClassifier`. New ensembles default explicitly to `'joint'`;
the former affine `'auto'` alias is rejected. Replace it with `'joint'` in
constructor settings, `set_params` requests and nested search grids.
The supported package pair already used joint scoring by default, so the
change adds no numerical work. Both `'joint'` and `'standard'` are forwarded
explicitly, including through wrappers that hide their constructor signature.
An incompatible dependency raises a chained error without downgrade or retry.

The policy evaluates the unchanged decision expression `K @ alpha + b`,
including the intercept in the rounding check and, when needed, in joint
compensated summation. Exceptional overflow or unresolved near-zero cases
use exact arithmetic on the represented floating-point inputs before
rounding the result to float64. It addresses cases where rounding the dot
product before adding the intercept loses a small residual. It does not
change the kernel or modify coefficients while scoring. The free-intercept
objective, solver acceptance tests and strictly positive decision rule are
unchanged; a represented zero
still selects the first class. The ordinary accepted path is not universally
correctly rounded or bitwise invariant across numerical backends and batches.

Disjoint sampling, averaging raw base scores, stable ranking by absolute
consensus score and fresh final fitting are unchanged. Corrected scores can
nevertheless change close rankings, retained rows and predictions. The
consensus mean itself uses the existing arithmetic. Joint scoring can be
combined with `rbf_computation='direct'`: the two options address different
rounding stages. The ensemble does not provide per-learner validation
stopping, so that separate DWD capability remains unsupported here.

These measurements predate the guarded exact-zero shortcut and the automatic
affine policy used in Ensemble DWD 0.3.13. Ten paired saved MNIST
2-vs-3 ensemble prediction measurements, with one native thread, took about
9% longer using joint scoring. Two pairs had background-CPU flags; the
eight unflagged pairs showed about the same overhead. Standalone full-kernel
prediction in the corresponding test was approximately unchanged. Constructed
exact-tie inputs were substantially more expensive because many rows entered
exact arithmetic. These measurements do not establish a universal cost or
training-speed improvement.

Fresh ensemble refits on three saved MNIST cases, each with standard and
direct RBF, retained all selection rankings, selected rows, test labels and
accuracies. Two cases had small score differences. A separate two-row fitted
linear example changed an incorrectly rounded zero into a positive residual
and corrected its predicted label. These checks show why the option is useful
for sensitive cases without establishing a general accuracy improvement.

The fitted policy is recorded as `affine_computation_`, including in the
fitted child models. Changing the constructor parameter affects the next
fit; it does not alter an existing predictor. Missing fitted affine metadata
retains standard scoring, while missing requested policy uses joint for new
fits. Base-cache and example CV identities distinguish requested
policies; base caches also bind the concrete policy forwarded to the dependency. In the [binary pipeline](#binary-grid-search) use
`ensemble__affine_computation='joint'`, or
`ovo__estimator__affine_computation='joint'` in the [multiclass pipeline](multiclass.md#multiclass-grid-search).
The commands inherit the estimator default while retaining their search
grids. This scoring policy applies to ensemble DWD, not `EnsembleKernelSVM`.

### Optional extended exact recovery

`EnsembleKernelDWD(exact_recovery='extended')` gives every base learner and
the fresh final model the DWD dependency's extended exact-recovery budget.
`OvOClassifier` clones the setting into every class pair. The default remains
`'standard'`. Both recovery profiles are provided by the paired DWD dependency.

The standard limits are exact rank 16 and 4096-bit rational arithmetic.
Extended recovery raises those limits to 32 and 8192 bits for both exact
kernel-factor preparation and the associated MM recovery. Both profiles
retain the 65,536-entry and one-million-operation limits. The entry limit
restricts a square kernel to at most 256 rows; the other bounds may still
refuse a smaller matrix. Each later MM recovery step has a separate operation
budget. These bounds do not guarantee whole-fit wall time or peak memory.

All limits apply together. An exact rank at or below 16 (standard) or 32
(extended) does not guarantee successful recovery: the bit or operation budget
can be exhausted during certification, MM preparation or a later recovery step.
Rank is distinct from row count; low-rank kernels can have more rows than the
rank cap while remaining subject to the entry and arithmetic limits.

The option changes capacity, not the mathematical method. It retains the
original represented kernel, exact PSD/rank certificate, MM equations, free
intercept, DWD objective and acceptance tolerances. It adds no jitter or rank
truncation and does not change the sampler, consensus averaging, row-selection
rule or final-refit procedure. Healthy fits continue through their existing
route. A fit that becomes possible can naturally supply scores and selections
where the standard profile raised an error. The budget governs MM recovery;
`backend='lbfgs'` does not use it.

In the isolated trial, three of nine saved historical difficult RBF fits
completed five fixed updates with the extended profile. The same three also
completed 100 updates with objective stopping, but reached the iteration cap
with `converged=False` and no reached stopping criterion. This demonstrates
additional recovery coverage, not convergence or improved prediction accuracy.
The other six fits still exhausted the rank-32 budget. Further independent
exact checks found that their two stored kernel matrices were indefinite:
larger resources cannot supply an exact PSD certificate for those unchanged
matrices. That diagnosis concerns rounded stored entries, not the mathematical
Gaussian kernel. The selected profile's actual refusal remains the rank limit;
it does not reach those later negative witnesses itself.

Extended recovery can cost more and is not intended as a speed optimization
or a solution for large full-MNIST kernels. It is independent of the direct-RBF
and joint-affine options. Different requested profiles have different base-cache
and example CV identities. `exact_recovery_` records fitted provenance on the
ensemble and its learners; compact base diagnostics retain it when base models
are discarded. Changing the constructor setting affects the next fit and does
not modify an existing predictor. Old serialized models retain the standard
constructor setting.

In the [binary](#binary-grid-search) and [multiclass](multiclass.md#multiclass-grid-search) pipelines use `ensemble__exact_recovery='extended'` or
`ovo__estimator__exact_recovery='extended'`. Search grids and command-line
defaults remain unchanged. This option applies to ensemble DWD, not
`EnsembleKernelSVM`.

## Optional fit profiling

The package offers an opt-in context for measuring ensemble-DWD
work without adding an estimator parameter:

```python
from joblib import parallel_config
from threadpoolctl import threadpool_limits
from ensemble_dwd import EnsembleKernelDWD
from ensemble_dwd.profiling import fit_profile

model = EnsembleKernelDWD(base_jobs=1)
with (
    parallel_config(backend="sequential", n_jobs=1),
    threadpool_limits(limits=1),
    fit_profile() as profile,
):
    model.fit(X_train, y_train)

observations = profile.as_dict()
```

The built-in binary DWD ensemble records validation, kernel settings,
sampling, base fitting and scoring, consensus and sorting, selection, cache
work and the final fit. Completed and aborted calls are separate. A cache hit
reports reused base learners and does not invent fresh base-fit or scoring
time. The final learner still fits normally. No profiling record is attached
to the model or saved as a cached base result.
`base_scoring` covers the initial scoring and accumulation passes. Additional
scoring after an overflow is included in `base_consensus_recovery`.

Inclusive stage times contain nested child stages. Self times exclude those
children; adding all inclusive times would count some work more than once.
The measured fit stages cover binary ensemble-DWD calls, not external
preprocessing, arbitrary pipeline steps, SVM fitting or prediction. A profile
around a sequential `OvOClassifier` aggregates its binary ensemble-DWD calls.
The surrounding context can include other work, so its elapsed time is not
automatically the estimator's fit time.

Each context collects independently in its own thread and asyncio task.
Nested contexts have separate records, and the outer context resumes after
the inner one exits. Parallel workers need their own contexts and explicit
aggregation; an empty parent profile does not describe their work. Exceptions
propagate normally and aborted stages retain their observed work.

Profiling has measurement overhead. It leaves the objective, sampling,
selection, numerical checks, cache parameters and estimator defaults intact.
Outside an active context, the instrumentation reads no clocks. Installing
changed package sources still changes the existing cache provenance; enabling
or disabling the context within the same installation does not.

For native DWD residual dispatch, use the separate optional
`dwd.profiling.residual_profile()` context in the paired DWD dependency.
The contexts can be combined, but their nested times
must not be added to ensemble stage times.

## Optional base-stage cache and retained models

`cache_dir=None` disables caching by default. A supplied local directory can
reuse the same base stage across candidates with different retention fractions.
The cache identifies the actual current training fold after preprocessing,
including feature values, labels and row order, sampled subsets, kernel and
solver parameters, and numerical runtime settings. Sampling and DWD parameters
remain shared across the base and final learners. The retention fraction is
excluded from the base-stage key; selection and the final DWD fit still run for
every candidate. In particular, retention equal to one preserves the consensus
ordering of the final training rows.

An operating-system lock serializes work for a given key. Payload and metadata
files are published through separate atomic replacements; readers hold that
key lock and require matching metadata and a payload checksum before reuse.
A stop between replacements leaves a cache miss when the published pair is
incomplete or mismatched. Different keys can be computed independently.
`random_state=None`, callable kernels or callable kernel keywords, and custom
estimator subclasses bypass caching because their behavior is not identified
safely for this reuse. `cache_hit_`, `cache_key_`, and `cache_status_` report the
outcome. Cached state is an optimization of external CV execution; it does not
introduce internal parameter tuning.

A local cache accepts strings and path-like objects, including long Windows
paths. Where processes contend on POSIX, each waits for the same exclusive
lock by polling at 50 ms intervals. For `ENOLCK` or unsupported locking on a
network mount, select a trusted private directory on a filesystem that supports
process locks or ask its administrator to restore locking. Same-host workers
can share a local scratch directory. The package raises before computing
under an unavailable lock.

The key includes the calling thread's four NumPy error modes. Active `call` or
`log` modes bypass caching because the handler may change state. An inactive
registered handler permits reuse. The package rechecks the error policy
before admitting or publishing entries. On a cache hit, `base_execution_`
describes the worker and runtime policy that produced the bases. Check
`cache_hit_` and `subset_indices_` to distinguish restored and newly fitted
bases. [Parallel base diagnostics](parallel-base-fitting.md#caching-diagnostics-and-interruption).

Each cache observation checks source, native libraries, loaded modules and
runtime identity. Importing an additional native module can change a key.
Repeated inexpensive fits can cost less than provenance checks, locks and I/O.
The detailed [cache identity](candidate_changes.md#cache-identity) and
[observation notes](candidate_changes.md#040-base-cache-observations)
cover inventory changes, bypass conditions and measured costs.

The DWD and SVM base caches also bypass reuse whenever a Python warning
filter or the default warning action specifies `error`. Each base fit then
runs under the caller's warning policy, including when the error rule targets
an unrelated warning or an earlier rule takes precedence.

Forced termination can leave unpublished `<key>.<random>.joblib.tmp` or
`.json.tmp` files. Cache lookups ignore these temporary names; they do not
promote them into entries. A normal miss recomputes the base result, and a
matching committed pair remains reusable. Stable `<key>.lock` files may
remain after their owners exit; the operating-system lock, not file
existence, controls access. Leave those lock files in place. Optional scratch
cleanup requires every process using the cache to have stopped; do not
scavenge by file age or while another key may still be active. If ownership
is uncertain, leave the directory intact. This publication protocol is not
a guarantee of persistence across a power failure.

`store_base_estimators=True` retains the fitted base learners by default. With
False, `estimators_` is None, while the final estimator, consensus scores,
subset/selection indices, update counts and convergence flags remain available.
Dropping the base models after scoring reduces retained feature copies and
serialized model size. It does not alter the selected rows or the final model.
The tuning example discards these base models and uses a shared cache within
its separate run output directory.

Cache entries use trusted local pickle-based serialization. Keep the directory
private; loading a modified or untrusted entry is unsafe. Entries without
retained base models do not directly serialize the source feature matrix, but
their scores and index diagnostics may still be sensitive. Entries retaining
models include those models' training feature rows. Kernel and solver parameter
changes take effect on a subsequent fit; they do not modify already fitted child
models. The prediction allocation control `prediction_batch_size` takes effect
immediately. The wrapper passes the current limit to children supporting a
per-call override, without mutating their parameters. With older or custom
children it batches calls externally; a tighter internal child limit can remain
in effect, including when the wrapper limit is `None`.

After a successful fit, `training_class_counts_` and `selected_class_counts_`
give the counts in `classes_` order. `selection_composition_` records each label,
its original and selected fractions, its retention fraction, and the realized
overall selection ratio. These remain available without retained base models
and after serialization. They describe the selected rows; they do not impose
class quotas, redraw subsets or change the absolute-consensus selection rule.
An unsuccessful refit clears these learned attributes with the other fitted state.

## MNIST pixel preprocessing

The binary DWD, binary SVM and ten-digit tuning commands all accept
`--preprocessing standard|unit`. The default is `unit`: divide raw pixels
by 255 to produce features in `[0, 1]`. Omitting `--pixel-input-range`
declares `0-255` input under this default policy. It does not ask the command
to infer the range from the data.

The equivalent explicit declaration and the option for already scaled data
are:

```text
--preprocessing unit --pixel-input-range 0-255
--preprocessing unit --pixel-input-range 0-1
```

The first divides pixels by 255. The second leaves already scaled pixel
values unchanged. Both return float64 features in `[0, 1]`, without estimating
a range from training or test values. Out-of-range values raise an error;
they are not clipped. Use `--pixel-input-range 0-1` for already scaled data
to avoid dividing again. Values in `[0, 1]` also fall within the raw range,
so they cannot establish the intended range automatically.

When the example's `UnitPixelScaler` fits a pandas DataFrame with string
column names, it records their exact text and order. Python and NumPy strings
with the same text identify the same pixel. Use distinct names to identify
each pixel. Reordered or renamed columns raise an error before scaling.
The default output is a separate C-contiguous float64 array. With
`.set_output(transform="pandas")`, the output carries the fitted names
and the input row index. Arrays and frames with integer columns use positions.
When only one side supplies feature names, scikit-learn warns and scaling
uses the supplied order. A scaler saved without fitted names needs a refit on
named columns to verify their order.

Explicit `--preprocessing standard` opts into `StandardScaler`. Each CV
training fold fits its own means and variances and applies them to that
fold's validation rows. The separate final fit learns its scaler from the
complete training partition. Test rows never set the scaling statistics.
`--pixel-input-range` is rejected with `standard`.

Unit scaling replaces variance standardization. Dividing by 255 and then
applying `StandardScaler` would restore the same inverse-variance weighting
on nonconstant training features, apart from rounding. The unit option keeps
rare pixels from receiving that additional weight. The commands apply only
the chosen transformation. This choice changes feature geometry and can
change selected rows and predictions; it is not a numerical repair to DWD
or SVM or a universal requirement for MNIST.

The pipeline retains its `scale` step. The declared mode and input range are
saved in workflow settings and distinguish checkpoint identities. Changing
either requires a fresh run directory and new training-only tuning. The
standardized and unit-pixel geometries have no universal conversion for
gamma, lambda or C. Solver defaults, sampling and search defaults remain
unchanged, and neither preprocessing choice guarantees improved accuracy or
speed. The choice belongs to the examples; the estimators still accept
caller-prepared features.

## Validation and proposed search space

For MNIST, the default pipeline applies the declared fixed pixel range
transformation throughout. Unit scaling learns no training-fold statistics.
If you choose variance standardization, fit one scaler on each complete CV
training fold and apply it to that fold's validation rows. All base learners
and the final learner in a fold share the same transformed feature space.
Each training fold supplies its own subsets, resolved gamma, retained rows
and final model. Only the scoring step sees validation rows.

`mnist_param_grid(prefix='')` returns five lambda values, five gamma values,
one fixed 10% sampling rate and five retention fractions: 125 candidates.
`broad=True` restores the historical nine-by-nine coefficient grid with the
same outer endpoints, for 405 candidates. The default uses `2**e` for `lambd`
with `e` in `[-30, -22, -14, -6, 0]` and `10**e` for `gamma` with `e` in
`[-8, -6, -4, -2, 0]`. The broad grid uses lambda exponents
`[-30, -26, -22, -18, -14, -10, -6, -2, 0]` and every integer gamma
exponent from -8 through 0. Both grids use `theta=0.1`
and `sv_selection_ratio` in `[0.1, 0.15, 0.2, 0.25, 0.3]`. With five folds,
one seed and `M=5`, the initial stage costs up to 3,750 or 12,150 DWD fits,
respectively, before base-cache reuse. See the [binary grid search](#binary-grid-search). The prefix is the literal sklearn
parameter prefix, such as `ensemble__`; configure `M=5`, `q=1`, the RBF kernel
and stopping controls on the estimator. The helper only returns fresh lists.

The command-line examples call `run_adaptive_search` from
`examples/adaptive_search.py`. Its external `CheckpointedCV` runner scores
accuracy on fixed stratified training folds, with fold-local preprocessing
and no automatic refit. Only parameter combinations not yet evaluated are
proposed. Earlier candidates remain eligible, and verified completed fold
records can be reused across an explicit resume. This is separate from
optional reuse of the classifier's cached base fits.

Creating or resuming saved-fold checkpoints requires NumPy 2.1 or later,
including replay of a completed search and final-only recovery. Earlier NumPy
versions allow an application to replace array formatting without exposing the
active formatter. This can change which warnings become fit failures and which
candidate wins. On those versions, run a fresh search with
`run_adaptive_search(..., checkpointing=False)` in a new directory. After a
NumPy upgrade, start a new checkpointed run because each checkpoint records
the runtime that produced its folds.

### Choosing inputs for adaptive search

Choose the input representation before starting a Python study. With
`checkpointing=True`, the runner snapshots numeric features into a dense
matrix, retains ordered string column names where available and numbers rows
by position. With `checkpointing=False`, estimators can use the original
per-column dtypes and sample index. This fresh mode also supports custom
pipelines that recalibrate a frozen predictor with a fold-local copy.

For example, a scaler that processes a `float32` sensor can round differently
when a second `float64` column gives the checkpoint matrix a common
`float64` dtype. A later threshold can then change a prediction or the winning
grid setting even though the original numbers survived conversion exactly.
For one public release, a new run issues one `FutureWarning` if the keyword
is omitted and checkpoint preparation changes a pandas feature dtype or
cannot verify it. The warning names the training or held-out input for each
reason. For example, a frame may supply an independent dense export and
calculate a column's native dtype in application code. The runner skips
that calculation and reports the uncertainty, even if the two dtypes might
match. A positional frame whose own export changes the number of columns
also lacks a one-to-one dtype comparison. The dtype check never inspects
the keys or values of ordinary metadata in `DataFrame.attrs`. If a subclass
stores keys with application-defined equality
directly in the same dictionary as pandas’ internal fields, the check may
report an unverified dtype to avoid calling those comparisons.
The following public release will
require an explicit choice for either a confirmed change or an unverified dtype.
This applies to newly started pair-recovery and equivalent-fold-reuse runs.
A verified resume uses the recorded representation. The warning compares
stored pandas column dtypes. A pipeline that depends on the row index, the
target container, or a DataFrame subclass that transforms a column when it
is selected may need fresh mode even when all stored dtypes are preserved.

```python
from adaptive_search import predict_adaptive_result, run_adaptive_search
from search_support import new_run_directory

result = run_adaptive_search(
    pipeline, grid, X_train, y_train, X_test, y_test, folds,
    new_run_directory("results/sensors"), checkpointing=True,
)
if result["model"] is not None:
    predictions = predict_adaptive_result(result, X_new)
```

The helper uses the fitted result's mode and the column-order check from
held-out scoring. Each checkpointed prediction batch gets its own common
dtype. Calling `result["model"].predict(X_new)` directly passes `X_new` to
the fitted pipeline as supplied. Use the helper for the same input handling
after an ordinary fit or a final-only recovery fit. Completed replay returns
the recorded reports without a fitted model.

### Adaptive grid settings and scoring

On the adaptive `gamma` and regularization (`lambd` or `C`) axes, the estimator
receives each supplied Python or NumPy integer or floating-point scalar in its
original type. For example, a `numpy.float16` coefficient can change the
precision of a custom estimator's exponential. The planner orders coordinates
and computes new midpoints and extensions in binary64. Each supplied coordinate
must be finite, positive and exactly representable in binary64. Use one scalar
type per coordinate on an axis. Repeated values of that type share one grid
entry. The `initial_coefficient_types` field in `run.json` lists the scalar
classes in grid order for axes containing values other than Python floats.

For a choice that JSON represents incompletely, such as a NumPy scalar, tuple,
array or estimator, the stage and selection reports include `grid_choice_indices`.
Each index is zero-based within that parameter's choices in `run.json`. For
example, `[np.float16(1), 1.0]` displays as two equal JSON numbers. Index 0
identifies the binary16 choice and index 1 identifies the Python float.
`initial_grid_choice_types` gives their classes in that order. A fresh run can
report the position of an opaque choice such as a callable from the supplied grid.

Completed checkpoint replay verifies the grid and resolves those positions
against its scientific values, including the contents of nested settings.
The returned parameter dictionaries can configure a model using the original
grid choices. The final-only handoff records the selected positions and verifies
the caller-supplied estimator before fitting. Keep the original estimator and
grid when reproducing a run with fitted components or other scientific objects.

For a precomputed kernel, similarity or distance matrix, the checkpoint
runner reads scikit-learn's pairwise input tag on the configured candidate.
Supply a square training matrix in sample order. Both axes of the fit
matrix follow the fold's training indices. Validation rows use those same
training columns in that order. Named matrices retain the corresponding
column names. Final refitting uses the full training matrix, and held-out
rows must have one column per original training sample in the same order.

An inner search or feature selector can use a named scikit-learn scoring
rule to choose the model that reaches the outer accuracy evaluation.
Checkpoints bind the registered metric, its sign, response method and
options for declared `scoring` settings and explicit grid choices.
Worker fits and final-only recovery verify those rules. A grid that
replaces components can bind rules for several possible owners, including
losing candidates. Use a fresh search for application-defined metric
implementations that the checkpoint cannot identify.

When an estimator configures metadata routing, a checkpoint distinguishes
automatic requests, explicit overrides and aliases. The owner named in a
routing warning or error also matters when warning filters can turn its
message into a fit failure. A checkpoint also records the original owner
when a request can change during fit, including settings it shares with a
custom clone. Class-level request declarations retain their order and any
dictionary they share with a fit parameter. A Python restart can change the
iteration order of scikit-learn's internal request-name sets. Checkpoints
compare those flags by membership and preserve order for displayed estimator
parameters, such as a set of scorers. A fit can create its first metadata
request after the search starts. NumPy's array display settings can then
change which routing warnings match a warning-as-error filter. A checkpoint
verifies these settings in the caller and each worker and when reopening
saved results. Process workers can start with NumPy's default display
settings. Use a serial checkpoint for caller-only display settings or
configure the same settings in the workers. Use `checkpointing=False`
with an application-defined NumPy formatter. Masked arrays also have a
separate display marker. A checkpoint records that string and whether NumPy
displays it.

If automatic routing can append two or more new names to one method, successive
clones can expose them in different orders. Use `checkpointing=False` for
these requests. A standalone stock histogram gradient booster with scalar
settings and loss scoring can still checkpoint with automatic requests disabled.

An application-defined estimator or callback with access to a histogram
booster or its live fit settings can change those requests during fitting or
prediction. Use `checkpointing=False` for these estimators and callbacks. A
nested parameter search that replaces estimators can also expose the booster
to application code. A stock pipeline can checkpoint a stock booster
alongside an independent custom transformer.

Custom estimators can use checkpointing with inherited scikit-learn routing
and ordinary declarative requests. For example, a `StandardScaler` subclass
can customize `get_feature_names_out` and resume a checkpointed pipeline.
Use `checkpointing=False` for application-defined routing getters or routing helpers whose behavior the checkpoint cannot
verify. A property that conditionally exposes `partial_fit` or an
application-defined `__getattr__` that supplies `fit_transform` also
requires a fresh search. The checkpoint cannot infer that routing decision
from the estimator's parameters. A fresh search also supports
custom diagnostic formatting and owner state such as a fitted decision tree.
To reuse saved folds, computations created inside application code must give
repeatable results for the same declared inputs. For example, a custom
`fit` can construct a pandas Series that appears in a routing warning. If
the displayed precision affects whether that warning becomes an error, give
the estimator a precision parameter and apply it with `pandas.option_context`
around the entire operation that emits the warning in each worker. Use
`checkpointing=False` when the fit must use whichever pandas display
settings are active in the caller or worker.

For a fresh adaptive run, pass `checkpointing=False` to the Python function.
This uses scikit-learn's ordinary cloning during cross-validation and final
refitting. For example, a custom calibration step receives a genuine
`FrozenEstimator` on every fold. A calibrator that adjusts pretrained
coefficients should make a fold-local copy before editing them, since
scikit-learn can share the frozen predictor across clones.
Use this mode for `CalibratedClassifierCV(method='isotonic')` around a frozen
predictor. Its fitted isotonic model falls outside the checkpoint policy.

When the target is a pandas Series, the fold estimator receives the selected
rows with their original index, name and, for a categorical Series, category
order. The final fit receives the full training target. This lets a calibrator
use sample IDs or a declared category order during tuning and refitting.

The default checkpointed workflow fits and scores folds on its owned dense
target. For example, an ordinary list of Python integers becomes a NumPy
integer array. A custom class identifier can compare differently with a Python
integer and a NumPy integer. Use the fresh workflow when that distinction,
the pandas index, or the target container is part of the estimator's behavior.

```python
from adaptive_search import run_adaptive_search
from search_support import new_run_directory

result = run_adaptive_search(
    pipeline, grid, X_train, y_train, X_test, y_test, folds,
    new_run_directory("results/fresh-calibration"), checkpointing=False,
)
```

Both modes use the same fixed training folds, adaptive candidate policy and
acceptance rules before the final fit and held-out evaluation. A fresh run
writes the stage scores, selection and review to its output directory. After
an interruption, start again in a new directory. Resuming completed folds,
recovering individual class pairs and reusing equivalent folds require the
default `checkpointing=True`.

Fresh search captures held-out labels before fitting. When a prediction
compares class IDs by scalar type, the accuracy calculation retains the
original operands, including Python integers supplied in a list. Temporal
observations can use different resolutions even when converting them all to
one NumPy datetime unit would overflow.

The Python checkpoint runner accepts dense numeric pandas DataFrames with
distinct string column names. Each fold, the adaptive final fit and held-out
prediction receive those names in order, including NumPy string labels
converted to their full Python text. The checkpoint owns a dense NumPy
snapshot, so the pipeline receives a common matrix dtype and positional row
numbers. Named estimator inputs use the machine's native byte order for
pandas indexing. The checkpoint fingerprint retains the snapshot's original
dtype and byte order. A caller's row index, individual column dtypes and
DataFrame subclass methods are outside that snapshot.

When a checkpoint combines integer and floating-point features into one
matrix, the common dtype must preserve each observed integer exactly. For
example, the IDs `2**53` and `2**53 + 1` become the same `float64` value.
Use `checkpointing=False` to fit on the original input if the conversion
would lose precision, or prepare exact values first, such as integer offsets
from a fixed reference time. This applies to mixed numeric DataFrames,
positional rows and Arrow tables during training, held-out scoring and recovery.
For a pandas sparse column, its fill value also has to survive conversion if
any row uses it. For example, a sparse integer column can use NaN to record a
missing measurement. A dense integer matrix that replaces that NaN with zero
would change the input to the estimator.

Arrays and frames with entirely non-string labels use positional features.
Mixed string and non-string column labels raise an error.
If integer IDs identify features in a checkpointed search, convert each
frame's own integer column labels to distinct strings before starting the
search or supplying held-out data. This records the IDs in the checkpoint.

Checkpointed CV, held-out scoring and final-only recovery require explicit
values for masked features and class labels. A NumPy `MaskedArray`, even
with an empty mask, can change how an estimator reads a row. The runner
refuses it before copying the backing values. For positional collections,
including lists, deques and custom indexed sequences, it captures rows once
and checks nested observations before constructing the matrix. An explicit
buffer or NumPy array protocol supplies the values of a provider in preference
to iteration. A selected `__array_interface__` dictionary must omit `mask`
or set it to `None`. Any validity map, including an all-valid map, requires
explicit preparation because dense conversion discards it. A provider
returning a NumPy masked array also requires explicit values. The runner
checks pandas nullable integer, floating
and Boolean arrays with missing entries, and NumPy masks retained by those
arrays or a pandas `NumpyExtensionArray`. For categorical class labels,
this includes the selected level catalogue. A nullable integer level can
retain a NumPy mask even when its pandas bitmap marks every level as valid.
The same storage checks apply to a vector of nullable outcomes directly.
A custom `__array__` or categorical level `take` can delegate to pandas
and discard a mask from the stored outcomes. Checkpointing then requires
explicitly prepared labels or a separate outer buffer, C array structure
or unmasked array-interface export. This applies to pandas label rows
inside positional collections as well.
Fully observed nullable numeric
columns whose values retain their validity and plain floating-point columns
containing explicit NaNs can use the usual dense snapshot. A pandas validity mask can mark a
floating-point NaN or a temporal NaT as observed even when every mask bit
is valid. Dense pandas columns report that same value as missing. If a
selected row has this disagreement, checkpointing requires explicit values
for the matrix. This includes selected categorical and Arrow dictionary
levels. Unused NaN levels do not change a row's validity.
For checkpointing, prepare the intended values
before starting the study, for example with `X.filled(fill_value)` when that
replacement is appropriate for the sensor. For an estimator that reads the
feature mask itself, run `run_adaptive_search(..., checkpointing=False)`
in a fresh directory. Class labels must still be valid for the estimator
and the accuracy scorer.

For pandas features and multi-column held-out labels, the checkpoint inspects
the stored columns before pandas assembles a dense matrix. Built-in numeric,
fully observed nullable and ordinary numeric sparse columns use the usual
snapshot. A custom extension array, including a subclass of a pandas array
or a custom array behind categorical levels, may expose additional validity
information to the estimator. This also applies to a Series supplied as a row,
custom NumPy storage inside a pandas column, and extension instances with
custom conversion methods. An unrecognized pandas storage format follows
the same rule. Such storage requires a separately selected
outer buffer, C array structure, or array-interface dictionary with explicit
dense values. The same requirement applies to known masked storage, including
a NumPy mask in a nullable column, categorical codes, or string storage,
and nulls in Arrow numeric columns. For example, `SparseArray.from_spmatrix`
can retain a mask on the explicitly stored values even when the dense
matrix shows only the underlying readings. An outer `__array__` method can
delegate to pandas and lose column validity. When an independent export is
unavailable, prepare the intended dense values with their original column
names, or run the mask-aware estimator with `checkpointing=False`.

For Arrow arrays, chunked arrays, tables, record batches and Arrow-backed
pandas columns, the checkpoint checks each column's validity before dense
conversion. Fully observed primitive, decimal, text and binary values follow
the usual feature or label rules. Native Arrow input can carry an explicit
floating-point NaN. Pandas matrix columns also undergo the row-validity
check described above.
For dictionary-encoded values, every chunk must have valid indices and a
fully observed dictionary, including unused entries. To use nested,
run-end encoded, union or extension values, prepare explicit dense values
or use `checkpointing=False` with an estimator that accepts them.

For both features and targets, the checkpoint fingerprints the memory layout,
scalar type, byte order and dtype metadata as well as the data bytes. For example, a change
from double to long double can change the estimator's numerical method even
on a platform where the two types have the same width. Metadata can use text
keys and values of type string, bytes, integer, float, bool or `None`. A dtype
with other metadata needs an explicit conversion before checkpointing.
On little-endian systems that store an 80-bit x87 value in 16 bytes, the
checkpoint sets the six padding bytes to zero in its owned data, including
each component of a complex number. This makes independently reconstructed
inputs replayable while preserving every bit of the numerical representation.
Object-typed feature matrices require conversion to the intended numerical
dtype for both training and held-out scoring.
Parallel folds share the dense storage through joblib and reconstruct its
original dtype in each worker. The same data identities protect held-out
scoring and final-only recovery.

When training and held-out inputs are both named, the adaptive and legacy
Python search workflows check their complete column order before CV. An
unnamed array supplies values in the caller's feature order. Checkpoint
and final-only recovery identities bind each named input's values to its
ordered labels and pandas version. A renamed frame or its positional array copy therefore
requires a fresh run. For predictions from a fitted adaptive search, use
`predict_adaptive_result` as shown above. For calls directly to a returned
pipeline, the `NamedColumns` first step checks column order as described in the
[named DataFrame example](../README.md). Legacy grid search also passes
DataFrame subclasses to the supplied pipeline. Put this guard before
`StandardScaler` when the subclass uses NumPy string labels.
For legacy CV with multiple workers, convert any NumPy column name ending
in NUL on a training DataFrame subclass to its full Python string with
`str.__str__(name)`. NumPy can truncate that label during transfer to a
worker. Single-worker CV accepts it directly.
In legacy process CV, direct file-backed NumPy object features and labels
travel by value. The DWD search helper preserves private edits and the row
order of supported numeric mappings, including mapped fold indices.
The parent fits the selected model on the full training data and evaluates it
on the held-out data after the workflow's usual label and column normalization.
For DataFrame subclasses, a training frame with mapped dense NumPy storage
must support a deep copy that retains its class and owns the copied buffers.
Custom subclass state and frame attributes must be suitable for joblib
process transfer.
The MNIST archive readers flatten
image coordinates into positional features.

Take care with a scikit-learn `ColumnTransformer` if two names differ only
by a trailing NUL. For example, with columns `["a", "a\0"]`, the list
selector `["a\0"]` can select the first column during fitting and the second
during prediction. Use distinct names without trailing NULs, or put
`NamedColumns` first and select the second column by position with `[1]`.
If you supply a custom callable selector to legacy CV, its selection rule
must survive scikit-learn cloning and joblib serialization.

When a Python column selector contains two literal surrogate code points
that JSON would combine into one character, the example reports encode
that text as a string beginning with `~ensemble-dwd:utf8:`, followed by
hexadecimal UTF-8 bytes using Python's `surrogatepass` handler. Keys and
values originally starting with this prefix use the same encoding. Read a
report with `report_json_loads(path.read_text(encoding="utf-8"))` from
`examples/search_support.py` to restore the exact selector text.

Omit `verbose` when calling `run_adaptive_search`. The keyword is deprecated
and has been ignored since v0.3.4. Existing calls, including those that pass
`verbose=0`, still work and print the same stage progress. The separate
`run_search_workflow` helper forwards its `verbose` setting to `GridSearchCV`.

Best or tied-best lambda/gamma endpoints request outward extensions. When
both axes extend, the stage includes new cross-combinations, with the same
fixed sampling and retention choices. Each outward step is at most one decade
(a factor of 10), or the smaller adjacent logarithmic spacing. Conditional
neighbors must have valid scores at the same values of the other parameters;
invalid or missing neighbors cannot establish an interior optimum. Gaps at
existing coordinates are repaired before additional outward expansion.

Repeated local refinement proposes joint logarithmic midpoints around the
top three distinct lambda/gamma pairs, within the explored bounds, crossed
with all fixed fraction choices. With refinement enabled, the selected
candidate must have a valid lower and upper conditional neighbor in each
axis, each within a factor of two. Two completed local-refinement rounds
must then show no improvement or change of winning region. Repairs at
existing coordinates do not earn this credit. Improvement, changed prior
evidence or departure from the established region reopens review. These are
external search rules: the objective, subset sampler and final-refit method
remain unchanged.

If logarithm/exponential rounding loses an interior coefficient midpoint,
the example uses exact comparisons to round the geometric midpoint to a
floating-point value. Existing successful midpoint calculations are preserved.
Adjacent floats still have no interior point. This applies to coefficient
refinement, including coefficient axes in optional selection-ratio refinement;
ratio midpoints remain arithmetic. It does not merge nearby parameters or
reuse their fitted results. Correcting a premature refusal can require more
evaluations before the unchanged stopping and budget rules are satisfied.

Boundary expansion has the same protection, introduced in the version 0.3.8 examples.
If the ordinary logarithm/exponential calculation refuses a positive finite
exterior point, exact rational arithmetic evaluates the requested geometric
extension, capped at a factor of ten, before one conversion to a float.
Previously successful outward values are preserved. A true limit, such as
underflow to zero or overflow beyond finite floats, remains a refusal. This
also covers coefficient boundaries in optional ratio refinement. It does not
replace the requested extension with an arbitrary neighboring float or merge
different parameter values. Existing checkpoint source-identity checks require
a fresh run directory when these workflow sources change.

`AdaptiveSearchConfig` defaults to `max_expansions=3`, `max_candidates=500`,
`top_k=3`, `plateau_rounds=2`, `improvement_tol=0.0`, `tie_tol=1e-12`,
`refine=True`, `bracket_factor=2.0`, and `stable_refinement_rounds=2`.
The CLI exposes `--max-expansions`, `--max-candidates`, `--no-refine`, and
`--broad-grid`; `--refine` is retained. Disabling refinement skips local
rounds and factor-two tightening, but still requires valid conditional
neighbors. A full proposed stage must fit the remaining budget. Unresolved
expansion, support or refinement limits produce `needs_review` and hold
final fitting and test scoring.

The enabled full-strip plateau rule can waive a distant tied outer edge
only after two completed nonimproving outward levels with valid same-slice
evidence. It never waives the selected candidate's own bracket or uses
invalid/missing neighbors as plateau evidence. This stopping rule is based
on the evaluated range; it does not prove global optimality or exclude
improvement farther away.

The default `--error-score nan` excludes only `IneligibleSelectionError`,
including `IneligibleSubsetError`. A candidate needs finite scores on every
fold and a finite mean to be ranked. Unexpected exceptions are recorded and
propagated; an all-invalid search stops. `--error-score raise` also stops on
ineligible candidates. Failed fits receive neither zero accuracy nor a
substitute classifier. Compact diagnostics accompany each completed fold fit
and the final refit. Objective stopping, an iteration cap and an optimality
check are reported separately; default DWD objective tolerance `1e-5` and
`max_iter=100` are unchanged.

Failure records also retain existing string exception notes in
`exception_notes`, including the class pair attached to generic OvO fit or
prediction errors. This records context already present on the exception;
it does not change its type, message, cause or propagation. At most the first
eight note entries are examined, with up to 1024 characters saved per valid
string. `exception_notes_truncated` is true when a count or length limit removes
data. Missing, unreadable or malformed notes are not coerced into strings.
The notes field is absent when no valid notes are available. Earlier records
without it remain readable; missing historical notes are not reconstructed.

### Binary grid search

Use scikit-learn's ordinary `GridSearchCV` to tune the complete ensemble and
score predictions from its final refitted model. DWD's optional shared-fold
search applies to its standalone `KernMD` estimator. This MNIST example assumes training and test pixels are already
floating-point values in `[0, 1]`: divide raw `0-255` pixels by 255 once, and
leave already scaled pixels unchanged. The pipeline applies no further
pixel transformation. Any learned preprocessing belongs inside the CV pipeline.

```python
from joblib import parallel_config
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from ensemble_dwd import EnsembleKernelDWD, mnist_param_grid

pipeline = Pipeline([
    ('ensemble', EnsembleKernelDWD(
        cache_dir='.ensemble-dwd-cache', store_base_estimators=False, base_jobs=1,
    )),
])
search = GridSearchCV(
    pipeline,
    mnist_param_grid(prefix='ensemble__'),
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring='accuracy', n_jobs=1, error_score='raise',
)
# Run explicitly when the data and computational budget are ready:
# with parallel_config(n_jobs=1), threadpool_limits(limits=1):
#     search.fit(X_train_unit, y_train)
#     search.score(X_test_unit, y_test)  # Evaluate only after tuning is complete.
```

The search's `n_jobs` sets the number of CV workers. Its timed full-training
refit runs in the calling process, where the scope sets one job and one
native thread and the ensemble uses one base worker.

For this binary pipeline, scikit-learn can also record how many base learners
met the stationarity target and whether the final learner met it. Configure
these scorers before fitting. The `refit` setting selects by accuracy.

```python
def stationary_bases(fitted, X, y):
    return int(fitted.named_steps['ensemble'].converged_[:-1].sum())

def stationary_final(fitted, X, y):
    return int(fitted.named_steps['ensemble'].converged_[-1])

search.set_params(scoring={'accuracy': 'accuracy', 'bases_met': stationary_bases,
                           'final_met': stationary_final}, refit='accuracy')
```

Read `split0_test_accuracy`, `split0_test_bases_met` and `split0_test_final_met`
in `cv_results_` for the first fold, and the corresponding columns for the
other folds. The checkpointed binary and multiclass commands summarize all
candidates and roles in `accumulated-cv.json`.

This example stops on every fit error, including an expected
single-class selection. For a broad search, the [checkpointed MNIST command](#running-the-mnist-commands)
excludes `IneligibleSelectionError` and its `IneligibleSubsetError`
subclass while still stopping on unexpected failures.

### Running the MNIST commands

From the Ensemble checkout root, run the following commands in POSIX shell,
PowerShell, or Command Prompt. Previewing a budget requires no data. To fit,
supply a local NumPy archive with `x_train/y_train/x_test/y_test`, their
`X_train/X_test` equivalents, or `X/y`. The command preserves supplied
training and test splits. With `X/y` it sets aside a stratified 25% test
partition before tuning.

```shell
python examples/tune_mnist.py
python examples/tune_mnist.py --data mnist.npz --jobs 2 --output-dir results/mnist-search --run
python examples/tune_mnist.py --data mnist.npz --jobs 2 --output-dir results/mnist-search --run --resume
python examples/tune_mnist.py --broad-grid --max-candidates 1000 --no-refine
python examples/tune_mnist.py --refine-ratio --max-ratio-rounds 3 --ratio-tol 0.01
python examples/tune_mnist.py --confirm-max-iter 300 --confirm-top-k 3
```

### Counting excluded candidates

The three adaptive tuning commands write `eligibility-summary.json`.
Its `sampling` section identifies the training data and folds, CV ensemble
seed policy and final-refit seed policy. In `original_search.candidates`,
`fully_eligible` counts distinct settings that scored on every required fold
and seed. `excluded` counts settings with at least one ineligible evaluation.
If one setting fails on three fold-seed combinations, it contributes one to
`candidates.excluded` and three to `evaluations.ineligible`.

In each `by_cause` field, `ineligible_subset` means the disjoint base blocks
could not be formed or a sampled block lacked a class. `ineligible_selection`
means the final ranked selection had too few rows or only one class. One
candidate can appear under both causes on different draws. A failed OvO pair
explains one whole-model evaluation. An equivalent
fold supplies one outcome for its destination setting. A replay counts that
outcome once. The larger-budget DWD shortlist has separate counts in
`numerical_confirmation`.

Read `original_search.coverage` before quoting a denominator. A stage held
before dispatch has zero evaluations. For an unfinished stage,
`committed_evaluations: null` means the totals cover completed stages only.
Individual fold receipts may exist, and a fail-fast exception can occur
before the first fold score is saved. A completed stage with every setting
excluded retains its counts even when there is no winner.

### Ensemble failure evidence

Binary ensemble DWD and the ensemble SVM comparator attach a small
`ensemble_failure_context` record to fit exceptions when available. The examples
preserve it in ordinary failure records and checkpoint attempt or ineligible-fold
receipts. It describes the current binary fit: stage, one-based base position
when applicable, completed calls, and class counts for the input, failing subset
or selected rows. A failed call is not counted as completed. Completion means a
call returned, not that its optimizer converged or that the learner passed later
validation. The original exception type, message, chaining and cleanup remain
in effect, including the existing OvO wrappers for ineligible selections.

`base_fit_calls_completed` and `final_fit_calls_completed` count fit returns in
the current invocation. `base_score_calls_completed` counts completed initial
whole-input scoring helpers, one per base. It does not count underlying scoring
batches or extra predictions during overflow recovery. `cached_base_learners`
describes restored bases separately; a cache hit reports zero current base-fit
and initial-scoring calls. A cache write failure after successful base work
retains the known current counts. Unobserved or custom stage implementations
leave counts unknown instead of inferring successful work from a planned `M`.

Class-count lists align with `classes` in the record, including zero counts for
a missing selected class. At most two primitive label descriptions are retained;
unsupported or oversized descriptions are `null`. In OvO, these are the binary
encoded labels: `+1` denotes the first original pair class and `-1` the second.
The existing pair message or note gives the original class pair. These counts
do not aggregate other pairs or concurrent workers.

Only bounded primitive metadata is retained, with no observations, row indices,
models, scores or trajectories. Class-count scans occur only after an error and
scale with the number of rows. Successful fits perform small scalar bookkeeping;
this feature makes no zero-overhead or speed claim. Metadata or logging failure
does not replace the original error. A new fit invocation starts fresh failure
evidence even if a custom learner raises the same exception object again.
Older failures without these fields remain readable and unknown facts are not
reconstructed. No retry, redraw, eligibility relaxation or fitted-state recovery
is introduced by these records.

Checkpointed accuracy folds record `correct` and `n_validation` from the
existing prediction. Candidate comparisons use exact fractions, with equal
seed weights within each fold and equal weights across folds. They do not pool
unequal folds by row count. Public scores remain floats, rounded once from the
exact mean; `accuracy_evidence` retains the counts and exact mean. Exact ties
keep the original candidate order. The example reconstructs the overall mean
from the counts and checks it against the supplied score. For the standard
records produced by the example, it also checks the numerator and denominator
of every fold mean. These comparisons use Python integer precision for signed
and unsigned NumPy integers in scores, historical score tokens, and tie and
improvement tolerances.

Callers supplying their own evidence can use ordinary dictionaries and lists.
Use standard string field names for independent verification of each fold.
For custom container comparisons or keys that define their own equality or
hash, the example honors the native comparison. A custom comparison can
consume a field on its first read, so it determines whether those fold values
agree. A read-only mapping proxy also uses its native comparison when the
Python runtime reports no unique backing mapping. The overall score is still
checked against the original counts.

Older records do not acquire inferred counts. If a supplied result collection
contains a valid candidate without count evidence, comparisons for that
collection use the reported scalar scores. Numerical confirmation uses this
same fallback jointly for both budgets. Arbitrary scorer results retain their
existing scalar behavior. The updated accuracy aggregation and source identity
require a new checkpoint directory; an old run is not silently upgraded.

Compact diagnostics preserve separately reported objective stopping,
`criterion_reached`, `optimality_met` and `converged` facts. A missing flag is
unknown, not false. Base and final learner summaries include reported objective,
iteration and selected solver/recovery facts without full traces. Sampled and
selected rows have separate set and order hashes, relative to each binary
model's training data. Class counts are included when those training labels
are available; OvO uses its fitted pair's `+1`/`-1` coding. Within the same
training-data identity, equal set hashes with different order hashes distinguish
the same empirical rows from a changed row order. None of these facts alone
establishes convergence or makes objective
values comparable when the selected rows differ.

`run.json` records data, folds, estimator settings and policy. Stage CV files,
including repeated local and conditional-repair stages, and
`accumulated-cv.json` preserve evidence. `selection.json` and `review.json`
are saved before the explicit final fit; `refit.json`, `status.json` and
`failures/failure-*.json` record later outcomes. An accepted search fits all
training rows, then scores the separate held-out set.

Refit reports use stored diagnostic values. A custom classifier can expose
an expensive or randomized calculation through a property such as
`diagnostics_`. The search skips those calculations so that collecting a
report preserves the fitted state used for prediction. Final-only recovery
uses the same rule.

No data are loaded without `--run`. The preview reports initial costs and
total candidate budget separately. The default output is a unique
`results/mnist-*` directory. `--cache-dir` selects a trusted base cache and
`--no-cache` disables that cache, not completed-fold checkpoints. Choose
`--jobs` for the available RAM; it defaults to 1. Dispatched work is bounded by that count and
each outer worker uses one native thread.

New runs require a fresh `--output-dir`. Explicit `--resume --run` reuses
checksummed completed folds only when data, folds, estimator parameters,
policy and budgets, job count, and CV-worker runtime match. Common sources and
libraries must remain unchanged. The coordinator is checked separately under
[checkpoint runtime identity](#checkpoint-runtime-identity); mismatched identity
or live ownership blocks reuse.

In the Python example API, `CheckpointedCV` also identifies the trained state
inside a supported scikit-learn `FrozenEstimator`. For example, two frozen
`KernMD` classifiers trained on different labels can share constructor
parameters and give opposite predictions. They receive separate fold records.
The checkpoint checks which components can access a supplied frozen predictor.
For example, a stock pipeline may use a frozen scaler followed by a classifier
that sees only its numeric output. If application code can access the scaler
itself through an unverified path, the checkpoint raises an error naming that
path. The error stops the requested search, including when a grid alternative
would introduce the component. Use ordinary scikit-learn cross-validation
for that pipeline. Its interrupted fits will need to be repeated.
The coordinator captures the pretrained model and gives each fold its own
copy. The receipt records a SHA-256 digest. Repeating a search with identical
snapshot bytes can reuse its folds. Independent fits that serialize differently
can require new folds even when their predictions agree.
If you refit a transformer inside a returned model or selected parameter
and submit it to a later search, the later search captures its current fit.
When a grid uses one trainable estimator in two places, scikit-learn clones
each occurrence independently so each can receive its own settings.
For supported NumPy random generators in a pretrained model, the snapshot
includes the current draw state and the seed sequence used to spawn child streams.
Repeated references to the same fitted array remain shared. If two distinct
array views in one snapshot overlap, the checkpoint raises an error before
using that model. Use the same array object where appropriate, or use
ordinary cross-validation if the model relies on distinct overlapping views.
If two pipeline steps or grid parameters reference the same `FrozenEstimator`,
they share one wrapper within a candidate. Replacing its `estimator` updates
both positions. An inner grid search can make that replacement during its
own fit. Fold records distinguish the shared wrapper from two independently
wrapped models with identical fitted values. Sharing inside one pretrained
pipeline is also preserved.
The checkpoint rejects a wrapper shared between a pretrained snapshot and an
exposed step or another pretrained snapshot. For example, a scaler used in
both a frozen classifier's fitted pipeline and a separately tuned step crosses
this boundary. Use distinct wrappers if the two positions should be configured
independently, or use ordinary cross-validation when they must change together.
Two separately wrapped models used in the same candidate must also have
independent mutable fitted state. For example, wrapping the same fitted
scaler twice, or giving two scalers views of the same fitted mean, would
split a calibration across two private copies. Use one shared wrapper when
the steps need the same predictor. For distinct wrappers that must share
fitted storage, use ordinary cross-validation. Alternatives in the outer
checkpoint grid run in separate fits. A nested scikit-learn search can fit
several alternatives in sequence inside a single checkpoint fold. An early
candidate can change a fitted scaler that a later candidate reads. Supply
independently fitted inputs to that inner search when its distinct frozen
snapshots would share state. An enclosing search that replaces an inner
grid can make the active scaler ambiguous. The checkpoint can refuse such
a configuration even when a particular replacement gives the same scores.
Tuning the inner grid directly or supplying independent fitted scalers
avoids that ambiguity.
Adaptive search checks the template and potential grid combinations before
replaying a completed run. A bare fitted choice for an `estimator` parameter
can become a pretrained snapshot when the grid also replaces its parent.
Keep its nested wrappers independent of wrappers supplied elsewhere in the
same search.
For a frozen terminal model, row hashes and sizes refer to pretraining, and
the example omits class counts it cannot infer from that training set.

For trainable components, checkpoint identity includes local `set_output`
settings and scikit-learn metadata requests made with methods such as
`set_fit_request`. Changing a nested request or its alias can change which
training data reach that step. NumPy arrays supplied to an estimator with
a custom scikit-learn clone must own their storage independently. A clone
that retains a slice can read coefficients outside it, and two parameters
that share storage can affect one another during fitting. Supply the complete
calibration array as a parameter when the estimator needs those coefficients.
Ordinary scikit-learn estimators can use array-valued parameters such as
`GaussianNB(priors=...)` in serial or process-based CV.

A custom clone can copy several parameters together and preserve their
shared state. A random-feature classifier that draws twice from one
generator receives successive feature indices. Two independently seeded
generators can each return the first index. The checkpoint records which
declared lists, dictionaries, trainable estimators and random streams the
clone shares, including shared bit generators, spawning sequences and
mutable seed entropy. An ordinary parent can also retain a shared child
when the child's clone returns itself. Changing that relationship changes
the configured candidate's identity. Two distinct transformers can also
share their output configuration. For example, one call to `set_output`
can then change whether the other returns a DataFrame with named columns.
The checkpoint records that relationship when the clone preserves it.
When a custom clone can retain mutable state shared with a
`FrozenEstimator`, taking a private snapshot can change a fold's predictions.
For example, changing a trainable transformer's output format can also
change the output of a pretrained scaler if both use the same configuration
dictionary. The checkpoint refuses overlapping trainable and pretrained
inputs, including shared coefficient arrays and random streams. Supply
independent inputs or use ordinary cross-validation to preserve the sharing.

A custom classifier might copy a pretrained logistic model's coefficients to
calibrate its margins on each fold. A serializer that handles the exact
scikit-learn wrapper type can change how that copy shares coefficients with
the predictor. The choice can matter only during prediction, even when every
validation score agrees. Use `run_adaptive_search(..., checkpointing=False)`
for adaptive tuning with this calibration. The resumable example refuses
the wrapper-visible custom component before it can produce a score. Changing the outer worker count
does not make that component eligible.

For trainable estimators reached by a
custom clone, the checkpoint requires retained instance fields to be
represented by constructor parameters or the supported scikit-learn
configuration. A custom wrapper that deep-copies an unfitted random
forest can retain its internal tree prototype. Use scikit-learn's default
cloning for a wrapper that refits the forest on each fold, or use ordinary
cross-validation when the wrapper must preserve additional private state.

A supplied NumPy `Generator`, or a
`RandomState` constructed with a seeded bit generator, contributes both
its draw state and its spawning seed. The checkpoint checks that cloning
preserves them. If the installed NumPy loses the spawning seed during
cloning, supply an integer seed when the estimator accepts one, or construct
the generator from a declared seed inside `fit`. An integer-seeded
`RandomState` supports legacy draws, including a cached Gaussian. On NumPy
builds where cloning it creates a new spawning seed, the checkpoint admits
its use for verified estimators that use those legacy draws. For a custom
estimator on such a build, pass an integer seed and construct its random
state inside `fit`. Use a generator with an explicit spawning seed for
methods that create child streams.
Estimators with active scikit-learn callbacks
require removing those callbacks with `set_callbacks()` before checkpointed CV.
During concurrent fits, private frozen wrappers keep scikit-learn's temporary
callback context local to the calling thread. Independent outer CV workers
and inner fits that only read frozen predictors can run in parallel. If an
inner grid changes the same frozen wrapper to different predictors, use
`n_jobs=1` for that search and its enclosing meta-estimators, or supply the
different whole frozen steps as choices. With serial enclosing meta-estimators,
a threaded search can apply a fixed replacement when the checkpoint can verify
that every branch retaining the wrapper makes that same assignment. A Pipeline
with list-valued `steps` can remove the wrapper by replacing a named step.
For a tuple, replace the full collection. If the declared configuration does
not establish which object receives a replacement, supply whole steps or use
a serial inner search. When parallel inner fits and frozen setters occur in the
same nested search, supply fully configured search objects as choices. Changing
an inner grid during fitting can otherwise introduce competing writes several
levels below it.

A search can also choose a worker count during fitting, for example when
successive halving uses `resource="n_jobs"`. The checkpoint checks actual
access to the supplied frozen predictors. This includes a frozen step obtained
from a supplied pretrained pipeline. If one thread replaces a predictor and
another reads it, the fold requires a verified fixed replacement. Otherwise
the fit stops, including when the calling thread makes the change or an
enclosing search assigns a finite score to failed fits. The rejected result is
excluded from both the fold records and the pipeline cache. Using separate
whole frozen steps lets workers evaluate the alternatives independently.
The same check applies when scoring a validation fold or the held-out set,
including final-only recovery. Scoring starts a fresh check, so a predictor
configured serially during fitting can be read by several prediction workers.
This also applies to a process that keeps the fitted predictor alive between
the training and prediction calls.
If prediction needs different heads for different rows, give each worker
its own frozen predictor. A conflicting prediction cannot supply a fold
score or a completed held-out result.
The check covers replacements made through the supplied frozen wrappers in
admitted configurations. An independent custom step must produce reproducible
outputs from its declared settings and inputs.

With multiple CV workers, each process checks its configured model against
the expected fold identity before fitting or recording equivalent-fold reuse.
For example, if a custom serializer drops a scaler's centering setting during
transport, a row that inherits that setting can fail this check. Use
`jobs=1` or a serializer that preserves the setting.

Adaptive search compares grid choices that have the same joblib hash. A
custom pickle reducer on a model or its enclosing pipeline can hide distinct
constructor settings, different pretrained states, or the difference between
a trainable and a frozen choice. When that happens, the search raises a
checkpoint error before CV. Supply choices with distinct joblib hashes.
For example, a grid for the `scale` step can pass
`{'scale': [FrozenEstimator(first), FrozenEstimator(second)]}` directly when
a reducer discards the fitted state of the bare transformers.

An inner search can also change a frozen wrapper that an outer grid choice
shares with the pipeline template or another grid dimension. When two choices
have the same joblib hash and differ in that sharing, the adaptive search
refuses them before scoring. Evaluate the two layouts in separate runs.

A scikit-learn `Pipeline(memory=...)` caches both the transformed training
rows and the fitted intermediate transformer. For example, a reducer can
preserve a trainable scaler's settings while dropping the center it learned.
Later candidates can then score validation rows with the wrong center, even
when their checkpoint keys distinguish every frozen component.

For checkpointed CV, final refit and final-only recovery, pass a trusted
directory string, for example `Pipeline(steps, memory='run/pipeline-cache')`.
The first checkpoint fit starts cold even if ordinary scikit-learn has
populated that directory. The example uses the `checkpoint-pipeline-v6`
joblib subdirectory. Later checkpoint runs can reuse entries for the same
transformer, input data, settings, source and numerical runtime. The fitted
model retains the public directory setting.

The cache fingerprints the actual fit arguments and checks the transformed
rows and fitted transformer together. Before joblib can publish an entry,
both must serialize and restore successfully. Checked serialization visits
dictionary keys, mapping contents, slot values and children created by the
fit. Application-defined container subclasses, custom state-access or pickle
hooks, and custom registered reducers on those values raise a checkpoint
error. Use `memory=None` when a cached component stores an application-defined
Python function. The check identifies stock Python hooks by their defining
class, globals and installed code, including when an application wrapper
copies a stock function's name and module. Every hit verifies the entry key, payload checksum,
source and restored state before returning it. A checkpoint-owned frozen step
carries the pretrained state as checked bytes. These checks add hashing,
serialization and temporary memory proportional to the data being cached.

On a verified cache hit, a reference to a supplied frozen predictor
points to that fit's own wrapper. For example, if an earlier scaler and a
later search share one wrapper, the earlier step sees the later search's
replacement. Separately fitted predictors with independent state remain independent.
When a transformer changes the supplied predictor or retains a view of its
fitted storage, the checkpoint uses that fit's result locally. For example,
a sliding window over a scaler's fitted mean must still see a later
calibration of that mean. The same rule applies to overlapping array views
created by the transformer itself. Structured NumPy records and dtype
metadata can also contain fitted objects. A stored method such as
`array.mean` keeps a reference to its array. Steps with these values use
their actual fit for the current call. The cache preserves the NumPy scalar
type, byte order and builtin dtype status, including when double and long
double have the same width. A fitted boxed text or bytes scalar ending in NUL
stays local when ordinary serialization would truncate its value. The cache
compares input buffers before and after a cache miss so that an in-place transform, such as
`StandardScaler(copy=False)`, runs again when its input must be changed.
An exact reference to a training array can be rebound on a cache hit.
A transformer that stores an independent copy can reuse its cache entry
when its other inputs and settings match.

A transform that receives or creates a NumPy random generator runs locally
when restoring the transform from the cache could change its random stream.
For example, a scoring transform that calls `Generator.spawn` needs the
fitted generator's child stream as well as its next ordinary draw.

If an admitted operation exports a live frozen predictor during a fit, its
serialized state may depend on that fit's worker coordination. Affected
transformer results stay local to that fit and scoring call.

The adapter supports configured scikit-learn pipelines, their clones, and
explicit directory choices for an inner search. To identify the recipient
of a nested `__memory` choice, it reads the supplied estimator path and any
explicit replacements along that path. This leaves unrelated grid choices and
random distributions to scikit-learn. Supported paths use standard constructor
parameters of stock estimators or named branches in `Pipeline`, `FeatureUnion` and
`ColumnTransformer`. A non-pipeline estimator's `memory` grid setting must be
a plain constructor field. A property's setter can interpret even `None` as
a default directory and enable caching on a different pipeline. Omit this
grid setting when the wrapper already has the intended configuration.
If the path depends on custom parameter routing, a
distribution of possible owners or a mixture of Pipeline and ordinary
owners, configure the cache on the supplied pipelines directly. When one
scikit-learn search configures another, supply a fully configured inner search
as an estimator choice if its parameter grid or pipeline cache owner needs
to change. The outer grid can still tune ordinary numerical settings.
Outer process workers each open their own checked cache. Within a
fold, use the standard sequential or threaded backend so that an inner
search can report cache failures to the checkpoint. Sending an active cache
adapter to a nested process pool raises a checkpoint error. Application
code that creates or enables another cache internally must validate that cache itself. Cached
components must have self-contained predictive state that survives standard
Python serialization. External resources and behavior tied to object identity
require `memory=None`. Cache files contain pickles and require a trusted
directory.

Coefficient and retention-ratio proposals keep estimator-valued choices
fixed as they vary numerical parameters. Numerical confirmation uses the
same pretrained predictors at the higher iteration cap and includes their
identities in its own checkpoint. It verifies each shortlisted predictor
against the digest recorded when the original search evaluated that
candidate. Refitting a caller-owned estimator between stages can change that
digest and prevent confirmation, including after a partial higher-budget run.

This applies to frozen templates, pipeline steps and grid replacements.
Supported stock models include `KernMD`, `KernGDWD`, `EnsembleKernelDWD`,
`EnsembleKernelSVM`, `OvOClassifier`, `StandardScaler`, `LogisticRegression`,
`LinearSVC`, `SVC`, `DecisionTreeClassifier`, and pipelines of supported
components. Fitted arrays must have supported plain dtypes and contiguous,
aligned storage. Custom predictors, callable kernels, sparse fitted state
and other unsupported state raise an error. Conventional
cross-validation remains available for those inputs. Checkpoints created
before the fitted-state correction require a fresh run directory with the
updated examples.

The input archive can move or be repackaged when its decoded training and
held-out arrays match. The original path remains in `archive-location.json`
for the binary commands and `data-selection.json` for multiclass. Each
invocation prints the current path. Multiclass also checks full source-split
fingerprints, archive keys and selected row indices. The original output
and cache locations still apply. Older path-bearing identities require the
frozen workflow or a fresh run directory.

A checksum failure calls for preserving the record and investigating its
integrity. For an authenticated manifest with changed settings, the error
can name a bounded set of differing top-level fields without printing their
values. A mismatched fold or other receipt establishes only that it has a
different stored identity.

Unfinished fits restart by default; supported multiclass runs can enable
[completed-pair recovery](multiclass.md#completed-pair-recovery).
Interruptions retain completed evidence and record
an interrupted status when possible. The legacy `run_search_workflow` helper
remains nonresumable and retains its explicit coarse/local procedure. Its
local stage preserves parent parameters and cannot discard a better coarse
candidate.

### Abrupt termination and leftover files

Forced termination bypasses Python exception handling and cleanup. For example,
`SIGKILL` on Linux or forced termination on Windows can leave `.record-*.tmp`
files and an auxiliary CV attempt whose last saved state is `running`.
That state records an unfinished reporting transition; it does not prove that
a process is still alive, that no fitting occurred, or that a result completed.
A validated fold receipt may already have been published before its attempt
record was updated.

Ordinary resume checks the committed fold receipts, their identity and
integrity, and current ownership. It reuses valid completed folds and runs
unfinished CV work under the existing policy. Unpublished temporary names and
an auxiliary `running` attempt are not completion authority. A dead coordinator
does not prove its workers are dead: a surviving worker's operating-system
lease blocks takeover, and a replaced generation prevents old queued work
from acquiring new ownership. Keep attempts as historical evidence; some
completed attempts also support authenticated recovery of equivalent-fold
source receipts.

Leave stable lock files in place. Their presence or age does not establish
owner liveness, and deleting one while processes may use it can split locking
across different files. No manual cleanup is needed merely to remove ignored
scratch. If disk reclamation is necessary, first establish that all processes
using the run or cache have stopped, then inspect only recognized unpublished
scratch. Preserve attempts, committed results, owner/generation records, and
scoring claims. Do not sweep by age, rewrite `running` to `complete`, or delete
records to bypass a resume refusal. Cleanup of pair-recovery artifacts remains
the responsibility of its existing ownership-checked recovery path.

These statements describe process-stop recovery, not guaranteed durability
through a power failure. They also do not relax the held-out scoring boundary:
an existing scoring claim without verified completion still refuses an
automatic retry, as described next.

The final-refit predictor and unfinished optimizer state are not serialized.
Optional multiclass recovery saves only completed CV pair models. An
interrupted final refit can restart before held-out scoring is reserved.
Adaptive runs reserve scoring before calling `predict`. A shared scoring claim
without a committed completion blocks automatic fitting and scoring retries,
even if interruption occurred before prediction actually started. This
conservative refusal avoids repeating an ambiguous held-out evaluation.
Once completion is committed, verified replay restores saved summaries
without fitting or scoring, with `model=None` and `resumed_completed=True`.
`completed.json` is the public mirror of the original workflow outcome.
[Explicit final-only recovery](#explicit-final-only-recovery) records its own
completion without rewriting the original workflow identity.

The dissertation uses the symbol theta for both subset sampling and, in its
OVO experiment, a retained fraction of 0.3. This API deliberately exposes
`theta` and `sv_selection_ratio` separately. The numerical learner count and
the broader search grid are software settings; they are not claimed to be
universally optimal or mandated by the dissertation.

### Checkpoint runtime identity

Keep package sources and libraries immutable during a run. A filesystem
observation is not an atomic snapshot of concurrent edits. For the scope of
source checks and the Python 3.11 fallback, see the [inventory notes](candidate_changes.md#040-checkpoint-inventory).

Checkpoint identity includes the selector source in `tune_mnist.py`. Before
reuse and adaptive selection, the workflow also checks a finite reviewed set
of selector and exact-accuracy helpers and their dependencies against
the adjacent sources and initially verified state. The checkpoint checks the
adaptive helper bindings in the module running the search, including when it
was imported as `examples.adaptive_search` from a source checkout. Initial
verification checks source declarations, loaded function bodies and evaluated defaults,
rejecting stale bytecode whose defaults disagree with source. Changes to the
reviewed helpers require reviewing guard coverage and updating release tests.
These are consistency checks in a trusted Python
process, not protection against arbitrary concurrent code modification.
Changes to the selector file conservatively invalidate reuse, including edits
outside the selector functions. For an older checkpoint, use a separately
verified original frozen workflow with its matching runtime, or start a new
run directory; missing historical selector identity cannot be reconstructed
or silently migrated.

The `execution-role-v3` policy records the caller's scikit-learn configuration
and NumPy floating-point error modes for the coordinator and fold workers.
Resume requires matching settings. Checkpointing requires the default
NumPy error handler (`np.geterrcall() is None`), because a custom estimator
can activate a handler whose state belongs to the caller.
When Python promotes warnings to exceptions, the checkpoint also records the
ordered filters that decide which warnings raise. Filters used for this check
must use warning categories accessible by their qualified module names and
ordinary message and module patterns. Configure matching promotion rules in
each worker process, or use `jobs=1` for filters installed only in the caller.
Changing the recorded rules requires a new run directory, even for a fully
completed search. With no promotion rules, ordinary warning display settings
can change between sessions.
During checkpointed fitting and scoring, implicit joblib requests use one job
in both serial and dispatched folds. With NumPy's default error modes, an
estimator can explicitly request threads, for example with `OvOClassifier(n_jobs=2)`.
When NumPy error modes differ from their defaults, ordinary delegated joblib
calls execute on the fold's thread so a kernel observes the same modes as the
estimator that called it. An enclosing sequential or custom backend, an
already nested caller, or a custom registration for joblib's named
`threading` backend also keeps inner joblib work sequential. Application hooks
on the built-in threading backend select this same policy. Both policies
require the standard sequential backend for inline work, including work
nested inside a threaded pair. If an OS
access error prevents joblib from reading its CPU count, a fresh run selects
this sequential inner policy. An explicit outer process pool still needs
the OS access required by joblib. The checkpoint records which
inner backend was selected and checks it on resume. With the threading backend
it records the CPU count joblib uses for relative requests such as `n_jobs=-1`.
It also records a differing process CPU budget used by OvO pair fitting.
Each executing fold checks both capacities before and after model work.
Estimators that explicitly
choose another backend or create private pools control their own workers.
Runs recorded with the earlier policy can be continued with their original source.
The policy separates common source/library identity, the
exact CV-worker runtime saved in the checkpoint, and the full coordinator
runtime recorded for each invocation. Runtime artifact paths are resolved to
physical files with content and raw-path checks. Alternate spellings of the
same file can agree; retargeting an alias or changing a source or binary cannot
be used to bypass those checks. This is not permission to relocate an installation.

For installed wheels, the identity includes the contents of each tracked
distribution's `.dist-info/METADATA`. A rebuild that changes that metadata
can prevent resume even with the same version number. To finish the original
run, use its original installation. Use a fresh run directory with the rebuilt
wheels.

Package inventories exclude `__pycache__` paths before querying whether they
are files. This avoids redundant file-type metadata queries and their possible
errors on paths already excluded from the inventory. Every non-cache path,
including ordinary directories, retains the same checks and failure behavior.
Selected source/native hashing, live mutation checks and physical-file guards
are unchanged. Because helper source is part of checkpoint identity, this
update still refuses checkpoints created with older helper bytes. Continue
those with the original frozen workflow or start a new run directory; saved
identities are not migrated.

Before publishing each new parallel checkpoint identity, one zero-fit,
estimator-bearing task observes the worker runtime through the actual
estimator-deserialization and one-native-thread execution path. The same
awaited dispatch includes `jobs - 1` import-only tasks that prepare the
checkpoint module's imports. They carry no estimator and create no runtime
record or fitting work. The real probe remains authoritative; result count
and the import tasks' `None` results are checked before identity publication.
Joblib may run multiple tasks in one process, so these tasks do not guarantee
distinct-worker coverage or that every worker is ready. Every fold and reused
worker must still match the full runtime record before and after execution.

Equivalent-fold and completed-pair recovery use the same saved worker
identity. An authenticated complete or partial resume validates its saved
record without another probe or import tasks; serial entry uses the coordinator
as its execution runtime. Repeated searches within one live checkpoint context
add no import tasks. A fresh independent parallel context submits them again,
even with a reusable worker pool, although modules may already be cached.
There is no public switch for this preparation. It can add unused startup work
and earlier worker memory residency in empty contexts; an import-task failure
can refuse entry before identity publication. Tuning workflows still keep
`--jobs` in their saved settings.

A compatible parallel coordinator may have additional detected native pools
that are absent from the worker. Common sources/libraries and every worker pool,
including metadata, content and native count, must still agree. The complete
coordinator record is frozen and checked within each invocation, so changes
during that invocation refuse further work. A later clean session can reuse
the checkpoint if these role checks pass. Missing or older runtime-policy
records are not upgraded: use the original frozen workflow or a new run directory.
Fresh native-pool discovery at runtime checks detects newly visible libraries;
this is not a guarantee about unobserved transitive libraries or arbitrary
concurrent modification.

This policy has a measured cost. Against an intermediate implementation with
physical-path handling but strict coordinator/worker equality, a tiny 32×3
workflow with two candidates, two folds, two workers and three fixed updates
per fit added a paired median **3.435 s on Windows AOCL** and **6.241 s on Linux MKL**
for a new checkpoint, about **46%** and **58%** of the respective baseline
whole-call times. The probe runs once per new parallel identity; completed
fresh-process resume ran no fits or probes and added about **73 ms** on each
host. Recurring shallow runtime checks added **4.883 ms** and **9.552 ms**.
These are descriptive results from two balanced blocks per host, with matching
inputs and outputs within each comparison. They are not universal overhead
bounds; the Linux MKL resume range included both faster and slower blocks.
Whole-call timings include checkpoint entry, CV and exit, excluding imports,
input/model construction and process cleanup. Moving worker setup into entry
does not establish a solver speedup from a shorter search stage.

A later bounded comparison of the cache-directory short-circuit used a small
two-candidate, three-fold workload on one Windows system, with two fresh
processes per variant and execution mode. Median whole-call time for checkpoint
creation and six fits fell by **9.5% serially** and **2.4% with six workers**;
immediate same-process completed replay fell by **23.3%** and **21.4%**,
respectively, with no new fits or predictions. These are descriptive results,
not a general fitting-speed guarantee. Separate native-Linux measurements
showed lower inventory traversal cost; they did not measure whole checkpoint
startup. The initial worker probe and required runtime verification still
dominated fresh parallel startup in the observed workload.

A follow-up comparison of import preparation on one Windows environment and
one Linux environment supported lower complete checkpoint-call times for the
tested fitting workloads. An empty Windows context instead added about
**0.3 s**. These bounded results do not establish a universal speedup or a
solver improvement. The clocks covered checkpoint entry, requested searches
and exit, excluding initial imports, input preparation and an earlier fixed
native-dependency initialization; they were not untouched process-cold startup
measurements. Serial entry and authenticated resumes add no import tasks.

If a concrete workload exposes substantial remaining setup cost, distinguish
checkpoint entry and runtime verification from fitting and completed replay.
Further scheduling or caching changes should target the measured costly
component while preserving the identity and worker checks above.

### Native threads by phase

The tuning presets use one estimator worker and one native thread for the
selected full-training fit and held-out prediction. The optional CLI
argument `--final-native-threads` and the Python parameter `final_native_threads`
accept only 1. The helpers use joblib's sequential backend and limit loaded
BLAS/OpenMP pools. They set the owned final clone's exposed `n_jobs` and
`base_jobs` to 1 for supported compositions. These include a pipeline,
the package's OvO wrapper and scikit-learn's `SelectFromModel`. The scopes
restore the caller's active backend and pool limits on exit.

When the paired package's CVXPY DWD or SVM participates in fitting, the
helpers bound explicit Clarabel through `max_threads=1` if it supports that
option and compilation uses SciPy or a CPP compiler already set to one
thread. Other solver configurations still fit and score. A null fit duration
and its receipt reason identify the unavailable comparison. Prediction with
fitted conic coefficients can still be timed independently.

Nested scikit-learn searches can replace estimator options during fitting.
Custom cloning can share fitted state, and other meta-estimators may manage
their children independently. The helpers preserve those models' options and
omit comparable fit and prediction times. Accuracy and whole-invocation
accounting continue. Callers supplying third-party code that starts private
worker pools must configure those pools for their measurements.

`--jobs` controls concurrent CV candidates, folds or equivalent-fold groups.
The run records retain the CV configuration and the selected parameters.
The refit receipt records the effective worker settings. Adaptive checkpoints
also bind the selected estimator and its single-worker final configuration
in the accepted handoff. Source and runtime checks still apply on recovery.

The following measurements describe earlier versions that supported wider
final-fit budgets.

Fixed paired comparisons on 8 November 2026 measured the new noncheckpoint
policy against the previous complete-fingerprint implementation at the same
requested final budgets: 16 on the tested Windows AOCL environment and 20 on
the tested Linux MKL environment. For an ordinary 96-by-8 synthetic workflow,
the paired geometric new/previous whole-workflow time ratios were 0.0701
(five eligible pairs) and 0.1108 (six eligible pairs), respectively. These
descriptive reductions include guard and selection work; they are not pure-fit
improvements, native-library upgrade effects or universal speedups.

Larger 384-by-32 workflows retained matching scientific results. A separate
prospective six-pair comparison per host produced no eligible timing pair
under the declared CPU-noise policy, so larger-workload performance benefit
remains unquantified. Excluded observations remain excluded; neither a larger
speedup nor a no-slowdown guarantee follows from these checks.

Earlier comparisons of the strict preflight optimization supported reduced
setup cost on the tested Windows system and with an already-frozen runtime
on the tested Linux system. The setup measurements included a checkpoint-style
CV-entry fingerprint and an empty final guard, rather than a literal breakdown
of every example. Larger-workflow results in that earlier cohort included
slowdowns and did not establish an advantage. Those results remain separate
from the new noncheckpoint comparisons; neither optimization eliminates
process-startup costs.

Ordinary `--resume` still requires the original budget and identity. Changed
helper sources, common libraries or the saved worker runtime invalidate reuse;
use a fresh run after such a change. Coordinator-only pool differences remain
subject to the runtime-role checks above. The current timing policy applies
to both ordinary resume and explicit final-only attempts.

### Explicit final-only recovery

The resumable adaptive workflow commits an accepted handoff before the final
fit, after coefficient, ratio and any configured confirmation checks have
authorized the selected model. `examples/final_recovery.py` provides
`recover_final_fit` for an explicit final fit using that handoff.
It does no CV search and does not activate completed-pair recovery for the
final fit. The legacy nonresumable `run_search_workflow` has no such handoff.

Supply the original training and held-out arrays and an unfitted pipeline
configured exactly as selected, including the original preprocessing, concrete
parameter types and declared final refit seed. The held-out labels use the
same rules as the original adaptive score. For example, an object array of
Python strings can be supplied again, and a single-column target must retain
its shape. A one-dimensional target also supports the per-class report.
Common sources/libraries and
the saved CV-worker identity must still match under the runtime-role checks.
Recovery checks both the supplied selected pipeline and the single-worker
clone used for timing. Public `selection.json` or
`review.json` reports do not replace the checksummed accepted handoff; older
runs without it cannot be migrated by this API.

With the repository `examples` directory available on the Python import path,
the call is:

```python
from pathlib import Path
from sklearn.base import clone
from final_recovery import recover_final_fit

# Retain these objects/values from the original workflow configuration.
final_pipeline = clone(original_pipeline).set_params(**accepted_parameters)
if cv_seeds is not None:
    final_pipeline.set_params(**{seed_parameter: refit_seed})

source_run = Path("results/mnist-search").resolve()
attempt_dir = source_run.with_name(source_run.name + "-final-retry")
result = recover_final_fit(
    final_pipeline, X_train, y_train, X_test, y_test,
    source_run, attempt_dir, final_native_threads=1,
)
```

The attempt directory must be new and must not equal, contain, or lie inside
the source run directory; a sibling is suitable. The helper validates the
typed pipeline against the handoff and applies the saved execution policy
to an owned clone.

Use `resume=True` with the same attempt directory to continue an unscored
failed attempt or replay its completed result. Each attempt keeps its own
immutable identity and receipts. A source
lease excludes competing final jobs, and ordinary resume cannot ignore a
registered final-only attempt.

Each new attempt freezes the full current one-thread coordinator runtime as its
final-execution identity, then checks the requested fit scope and restoration.
An unfinished same-attempt resume requires that exact final runtime. Verified
completed replay instead retains the historical final-runtime record, validates
current compatibility with the saved CV-worker identity, and performs no new
fit or prediction. Normal final fitting remains guarded by its current
coordinator session; neither path substitutes a reduced worker record for
checks on a fit that actually executes in the coordinator.

Normal and recovered final fits share the source run's scoring claim. Once
scoring has been reserved, a missing completion blocks automatic retries
through the same attempt, a new directory or ordinary resume. This includes
the ambiguous interval between reserving scoring and actually starting
prediction. A verified completed attempt returns saved reports with
`model=None` and `resumed_completed=True`; the successful original call returns
its fitted model, but the model is not persisted for later restoration.

The prospective handoff and scoring reservation add management work to an
accepted adaptive run, including with final budget 1. Before the execution-role
runtime changes above, a bounded study with three fresh processes for each of
two fixed input sizes measured the combined complete helper calls at **0.72–0.76 s on Windows AOCL** and **1.39–1.86 s on Linux MKL**. Inputs
were 32×4 training/16×4 held-out and 4096×784 training/1024×784 held-out arrays.
These descriptive ranges include JSON publication, runtime checks and data
hashing after the existing workflow boundaries. The fixtures performed no
CV, fitting or prediction. This cost is separate from the earlier nondefault
budget preflight; it is not a per-fit slowdown, whole-CV benchmark or guarantee
about future runtime availability.

### Work and timing summaries

Before each adaptive coefficient or ratio stage, `<stage>-plan.json` records
the remaining unique-candidate allowance and the proposed CV workload. For
supported estimators, it counts binary models, ensemble bases, ensemble finals
and full-model learners using each candidate's effective `M`, the classes
present in each training fold, and the requested CV seeds. Unknown estimator
structures retain unknown learner counts. These are nominal counts for one
successful pass before cache hits, checkpoint replay, equivalent-fold reuse,
completed-pair recovery or early failure. They do not measure executed work,
solver iterations, retries, CPU time, elapsed time or an ETA. Optional
numerical confirmation and final full-training refitting remain separate
phases and are not included in an original-stage plan.

The plan's `near_coordinates` section reports close but distinct positive
coordinates introduced by that stage. It uses the configured regularization
and gamma axes, plus the selection-ratio axis throughout a search when ratio
refinement is enabled. Relative separation is `(upper-lower)/upper <= 1e-14`,
tested exactly on represented binary64 values. This threshold describes an
observation; intentionally close inputs remain valid separate candidates.

The report separates unique coordinate pairs across the stage and history,
coordinate pairs with identical other settings, and whole-candidate pairs
that can differ on several close axes. Counts exclude pairs already present
in earlier stages. Details retain at most six examples per category. Axis
and conditional counts use sorted windows; whole-candidate comparison is
limited to 250,000 pairs involving a new candidate identity. Above that limit
the whole-candidate count is explicitly unknown. Input processing still scales
with the number of candidates; these are reporting limits, not search limits.

A brief notice appears when newly introduced close pairs are found. Reading
the previous stage report suppresses a repeated notice on replay when its
report-input identity matches. Missing or unreadable supplementary reports
may allow another notice; they cannot change recovery or fitting. No values
are rounded or merged, no nearby candidate is skipped, and no fit is reused
because of these observations. Coordinate ancestry is not inferred.

When search stops for review, `coefficient-refused-stage.json` or
`ratio-refused-stage.json` preserves the reason and any generated proposal.
Fully representable, fully enumerated proposals have exact counts. For very large coefficient grids, at
most 2,048 additional Cartesian entries are examined; the report keeps the
generating grid and excluded identities, and labels the distinct candidate
count as a lower bound when enumeration is incomplete. Encoding that input
description still scales with its size. A round limit reached before proposal
generation has no new candidate count to infer. Refusal never launches a
partial stage or certifies optimal parameters.

These supplementary reports are enabled by default. Ordinary reporting
failures do not change fitting, candidate identity, ranking or search
acceptance, and the reports are not inputs to recovery. Interruptions still
propagate. Workflow source identity remains strict: use the original frozen
workflow to resume its run, or start a new run with revised sources.

All three adaptive tuning commands write `work-summary.json` automatically;
there is no additional option or model evaluation. The summary describes the
current invocation, with separate original-search stages, optional numerical
confirmation, final refitting and held-out scoring. Numerical confirmation
itself remains disabled unless requested. Existing timing fields keep their
names and meanings.

For a newly completed final fit, `refit.json` and `completed.json` also report
`pipeline_fit_seconds`: the interval around `model.fit` alone, including any
pipeline preprocessing and the complete ensemble procedure. The original
`wall_seconds` and `refit_seconds` still include cloning, thread management and
runtime verification. `fit_management_seconds` is their difference from the
pipeline fit interval. It does not include later diagnostic construction or
file publication. Compare like intervals when assessing small, fast fits.

The held-out result records `held_out_prediction_seconds` around the existing
single `model.predict` call, including pipeline query preprocessing, and
`held_out_accuracy_scoring_seconds` for the subsequent accuracy calculation.
`held_out_classification` records balanced accuracy and per-class support,
prediction counts and recall from those same predictions. Balanced accuracy is
the mean recall over classes present in the held-out labels; recall for a class
absent from those labels is unknown. For custom scalar comparisons, including
case-insensitive instrument names, the report checks that equality defines
disjoint classes and lists the classes in observation order. Distinct classes
with the same published value also include the scalar's type where needed.
The observed and predicted counts must each cover every held-out row, and the
correct counts must agree with the held-out accuracy. If class membership or
its published labels are ambiguous, the secondary report records its
unavailability. These are descriptive metrics: ordinary
accuracy remains the CV selection criterion. The work summary separates the
secondary metric reporting interval from its existing held-out scoring interval.
None of these intervals includes result-file publication. A completed replay
restores the saved metrics and timings without predicting again.

Final `selection_composition` reports each class's training and selected counts,
their proportions in those two sets, and the fraction of that class retained.
For multiclass OvO, these records use each binary pair's training population and
include the mapping back to the original labels. A changed selected class
mixture can help explain an accuracy result; the report does not balance the
classes, change the selection ratio, or replace the original ranking. Missing
historical class counts remain unavailable.

For each completed CV stage, fold-and-seed evaluations fall into three
separate groups: newly executed evaluations (including recorded ineligible
results), newly created equivalent-ratio receipts, and previously existing
receipts read from checkpoints. An equivalent-ratio receipt read on a later
invocation belongs to checkpoint replay. Reuse preserves the candidate's
score; it does not show that model training became faster.

CV base-cache outcomes count only observations from newly executed
evaluations. Multiclass records count the observed binary pairs. The summary
distinguishes hits, misses, disabled or bypassed caching, and non-hits with
an unknown reason. A false cache-hit flag alone does not establish a miss.
Missing cache metadata is unknown; replayed diagnostics do not count as new
cache activity. With optional multiclass pair recovery, cache observations
from restored children also remain historical. These counts describe the
base stage and do not count the
separate final model fitted on the selected rows. Full-training refitting
reports its own base-cache observations separately.

`numerical_checks` visits every recorded base learner and the final learner,
including each OvO pair. Per-learner final-fit details appear in `refit.json`;
CV work summaries aggregate the same counters and timing fields. Cached base
diagnostics, recovered pairs and replayed folds are historical references,
separate from current fitting. Those references can describe the same cached
fit more than once, so their sum is not unique historical work. Equivalent-ratio
aliases do not add their source diagnostics again. Missing cache-origin facts
remain `unknown_origin`; missing counter or timer values remain null with
explicit coverage counts. A partial sum is not a complete total.

The reported `refinement_and_compensated_seconds` subtotal adds only native
refinement and compensated residual checking for learners reporting both.
`native_residual_seconds` can overlap compensated checking and is displayed
separately, never added to that subtotal. These timers are components of fitting,
not additional time to add to the pipeline interval. Without applicable solver
diagnostics, including SVM-only fits, this report cannot infer numerical costs.

Current worker fit and score times are sums of measured worker intervals.
They are neither CPU time nor elapsed parallel-run time. Timings stored in
replayed receipts are reported separately; they can describe work from an
earlier invocation. Alias references to source fit and score timings are not
added to totals. Do not add overlapping worker, stage and whole-invocation
timers, or interpret reuse as a measured training speedup. Equivalent-ratio
reuse timing retains the existing convention of excluding atomic receipt
publication. Invocation elapsed time starts at entry to the adaptive workflow
and ends at the named report snapshot. It includes checkpoint verification
and earlier report writes, but excludes command-line data loading and the
summary's own publication and final context cleanup. Replay verification is
not a new fit.

With [completed-pair recovery](multiclass.md#completed-pair-recovery), the
optional `pair_recovery` report separates current fitted/restored pairs
from pair evidence in replayed fold receipts. Current pair fit, load and
save intervals are components of the enclosing fold fit interval; do not
add them to that interval again. Historical reused-pair fit times are
separate from current work. Failed or interrupted attempts retain available
pair evidence, without making an incomplete fold a valid CV score. The
default report is unchanged when pair recovery is disabled.

Confirmation has its own work summary. Copies of original-search scores kept
for comparison do not add original work a second time. Final fitting and
held-out scoring have separate elapsed intervals rather than being folded
into CV costs.

The authoritative completion artifact preserves `completion_work_summary`,
a snapshot taken before that artifact is published. The returned result and
`work-summary.json` describe the latest invocation, using a later snapshot
after the ordinary result files have been written. A verified replay of an
already completed result therefore reports zero new CV, final fitting and
held-out scoring, while still spending time verifying and restoring records.
Failure to publish this auxiliary report does not replace a fit outcome or
mask an exception from the workflow.

An interrupted stage may have work that was not measured completely. The
summary marks that limitation and treats its completed-stage measurements
as a lower bound, rather than reconstructing exact cumulative work or time
across crashes and downtime. A missing stage summary also leaves totals
incomplete; it is not evidence of zero work. The report changes no solver
mathematics, sampling, candidate selection or numerical defaults, and does
not establish a speed improvement or zero reporting overhead.

### Selection-ratio refinement

The initial presets and the default adaptive search keep their five retention
fractions. Enable `--refine-ratio` in any of the three tuning commands to
search between nearby fractions after the coefficient search meets its
existing acceptance requirements. Sampling fraction `theta`, learner count
`M`, the scoring and row-selection rules, and each estimator's numerical
controls are unchanged.

The extra search targets complete parameter sets among the best valid results,
using the existing `top_k` limit (three by default). It proposes local joint
combinations of arithmetic ratio midpoints and logarithmic coefficient
midpoints. A new ratio is not crossed with every earlier coefficient choice.
Previously evaluated candidates remain eligible, and only new complete
parameter sets use the remaining candidate budget. The initial grid is not
expanded by this option. If a parent lacks a conditional coefficient neighbor,
the search first tests a nearby coordinate already explored in the same fixed
parameter context. If none exists on that side, it can extend that coefficient
by at most a factor of 10, using the earlier search's outward-step rule. These
local support checks count toward the ratio rounds and total candidate budget;
`--max-expansions` controls only the preceding coefficient-search stage.

`--ratio-bounds LOW HIGH` declares the permitted range. It must satisfy
`0 < LOW < HIGH <= 1` and contain every initial ratio. Without explicit
bounds, the minimum and maximum initial ratios define the range, `[0.1, 0.3]`
for the MNIST presets. At least two distinct initial ratios are required.
For this optional policy, initial ratios and bounds must be ordinary Python
`int` or `float` values, excluding booleans. The resolved bounds are reported
and saved. If a parent has no ratio neighbor on a required side, the declared
endpoint is tested before narrowing that gap.
Refinement stays inside the bounds; it does not claim to find an optimum
outside that range.

`--max-ratio-rounds` defaults to three complete rounds. `--ratio-tol` defaults
to `0.01`, an absolute ratio difference of one percentage point. Acceptance
requires two completed stable rounds and valid conditional neighbors around
the selected candidate: coefficient neighbors within the existing factor-two
limit and ratio neighbors within the configured absolute tolerance. A
candidate exactly at a declared ratio bound needs support only toward the
interior on that axis; the review records this range restriction. Stable
rounds must preserve the winning complete parameter set and score, with valid
results for every proposed candidate. A changed winner or score restarts the
stability count. Missing or invalid support does not count as evidence of a
bracket.

All added parameter sets count toward the same `--max-candidates` total as
the earlier coefficient search. The controller holds a proposed stage when
it cannot fit the remaining budget; it does not evaluate part of that stage.
Unresolved support or exhausted round/candidate limits produce `needs_review`,
with no final fit or held-out score. This is a bounded search procedure, not
a guarantee of higher accuracy or of a global optimum. Finer search does not
increase a learner's iteration budget or establish solver convergence.

`--ratio-bounds`, `--max-ratio-rounds` and `--ratio-tol` require
`--refine-ratio`. Ratio refinement cannot be combined with `--no-refine` or
multiclass `--smoke-grid`. The Python helper accepts
`run_adaptive_search(..., ratio_refinement=RatioRefinementConfig(...))`;
`RatioRefinementConfig` is available from `examples/adaptive_search.py`, with
`bounds=None`, `max_rounds=3`, `ratio_tol=0.01`, and `stable_rounds=2` by
default. Omit `ratio_refinement` to preserve the original workflow. The saved
policy includes these settings, so changing them requires a fresh run.

Every stage uses the same folds and prescribed CV seeds. Each candidate
keeps its original ratio parameter; row counts use `int(n * float(ratio))`
after original-domain validation. This preserves the multiplication and
truncation rule for the built-in ratios supported by ratio refinement. Eligible equivalent-fold reuse still requires the same
seed and all existing identity and selected-row checks. It preserves each
candidate label rather than rounding ratios together. The selected candidate
receives a separate fresh fit on all training rows with the declared final
seed. Completed fold-seed records can be reused on a verified resume;
unfinished evaluations restart by default. Supported single-seed multiclass
runs can retain completed pairs with the optional recovery setting.

### Numerical-budget confirmation

The binary and multiclass DWD tuning commands apply `--stopping`, `--max-iter`
and `--tol` to every base and final learner throughout CV and the full-training
refit. The defaults are `objective`, 100 updates per solver attempt and a
stationarity tolerance of `1e-6`. For example, `--stopping optimality --max-iter
2000 --tol 1e-6` checks stationarity during each fit. Use `--stopping fixed`
to request a fixed update budget. Inspect each learner's `converged_` flag
to see whether its returned fit met the target.

For every evaluated candidate, `accumulated-cv.json` places `stationarity`
beside `params`, `mean_test_score`, `accuracy_evidence`, and `rank_test_score`
in the same candidate order. Each stationarity entry records the effective
stopping rule, iteration cap, objective-change tolerance and stationarity
tolerance. Single-seed runs identify the ensemble's seed or a fingerprint of
its supplied `RandomState`. Multi-seed runs record the CV seeds and the
parameter they vary. Extended-precision numeric settings that binary64 cannot
represent exactly use round-trip decimal strings in the JSON records.
The `bases` and `finals` summaries give counts that met or missed
the stationarity target or have unknown status, actual termination reasons,
and the maximum available residual. A model can stop for small objective
change with its stationarity target still unmet.

The `evaluations` list retains each sampling seed, fold, accuracy, available
correct/total counts, and both learner summaries. OvO summaries include all
binary pairs. Ineligible evaluations have a failure category and contribute
no successful learner assessments. Replayed and equivalent-fold records
describe the learners supporting that candidate's predictions. For newly
executed work, consult the separate work summary. The selected index and
all exactly tied best indices are recorded in `selection.json`. The separate
full-training assessment is in `refit.json` under `stationarity`.

For a separate shortlist diagnostic, supply `--confirm-max-iter N` with a
positive integer greater than the chosen `--max-iter`.
`--confirm-top-k K` limits the shortlist to `K` candidates, with a default of
three and a minimum of two; it requires `--confirm-max-iter`. The SVM tuning
command does not expose this DWD option.

Confirmation starts only after the coefficient search and any requested
ratio refinement meet their acceptance rules. It freezes the original winner
and the highest-ranked eligible competitors, up to the shortlist limit, from
the completed search. At least two eligible candidates are required. Every
shortlisted candidate is then evaluated at the declared larger cap on the
same training folds and prescribed sampling seeds. Preprocessing remains
fold-local. The held-out test set plays no role in this diagnostic.

Only the iteration cap changes. The objective, stopping mode, tolerances,
backend, subset sampler, row-selection rule and predictions are computed by
the same estimator. Allowing more updates can change fitted scores and the
selected training rows, so mathematical equality between the two budgets is
not assumed. In particular, an objective-tolerance stop before the original
cap may leave no additional updates to run. The report retains learner
stopping diagnostics so this case is distinguished from use of the larger
budget. Stable CV scores do not establish solver convergence or optimality.

For each budget, `iteration_cap_reached` counts learners whose reported
iteration count reached or exceeded that cap. Read it alongside
`iteration_counts_reported` and `learner_records` to see how many learners
had usable iteration evidence. A learner that meets its stopping criterion
on the last permitted update counts as reaching the cap and retains its
actual termination reason.

The original and confirmation scores remain separate. Confirmation compares
the relative ranking and exact score ties among the frozen candidates, matching
the original candidate-ranking rule. The search's boundary tie tolerance does
not merge ranking ties. An altered ranking or exact tie requires review before
any final fit or held-out scoring. An invalid confirmation result or fewer than two eligible
candidates also produces `needs_review`. Unexpected fit errors continue to
stop the run. There is no automatic replacement of the original winner by a
confirmation winner, and this bounded shortlist does not repeat the original
search or certify its parameter brackets at the larger budget.

When the ranking is unchanged and every confirmation result is valid, final
fitting uses the original selected parameter set, original solver cap and
prescribed final seed. The larger cap is confined to the diagnostic. Both
the default search and ordinary estimator fits remain unchanged when the
option is omitted.

The shortlist has a separate, explicit cost. With `K` shortlisted candidates,
`F` folds and `S` CV seeds, confirmation requires `K * F * S` complete ensemble
fits before reuse. Each binary fit has `M` base learners and one final learner;
multiclass confirmation repeats that work for every class pair. The original
`--max-candidates` limit still bounds the search's distinct parameter sets;
these declared confirmation repetitions are additional work. No runtime or
accuracy improvement is implied.

The baseline solver settings and the confirmation settings are part of the
saved run identity. Resume with the original settings and workflow source,
including the original checkout for a run started with an earlier release.
`numerical-confirmation.json` preserves the shortlist,
original and confirmation scores, ranking changes, timing and stopping
diagnostics, including multiclass pair details. A separate checkpoint context
under `numerical-confirmation/` stores its completed fold-seed evaluations. Verified completed work can be reused after interruption;
unfinished fits restart by default. Optional completed-pair recovery can
retain pairs inside supported multiclass confirmation folds. Original-budget
records cannot substitute for
larger-budget evaluations. Eligible equivalent-ratio reuse still requires all
existing identity and row-equivalence checks within the confirmation context.

The Python example API accepts
`run_adaptive_search(..., numerical_confirmation=NumericalConfirmationConfig(max_iter=300, top_k=3))`.
For nested scikit-learn pipelines, set `AdaptiveSearchConfig.prefix` to the
full parameter path of the terminal ensemble. For example, a pipeline whose
last step is `inner`, ending in a binary classifier named `dwd`, uses
`inner__dwd__`. An OvO step named `ovo` with a binary pipeline ending in
`dwd` uses `ovo__estimator__dwd__`. Fold diagnostics, the two confirmation
budgets and the full-training refit all report that learner or its fitted
OvO pairs. A DWD used for preprocessing has a separate budget and cannot
serve as the target of this confirmation. Use step names that the scikit-learn
`__` parameter separator resolves unambiguously to the intended learner.
`NumericalConfirmationConfig` is available from `examples/adaptive_search.py`.
Its `max_iter` is required; `top_k` defaults to three. Omit
`numerical_confirmation` to retain the workflow without this diagnostic.

### Multiple CV seeds

The three tuning commands use ensemble seed 42 by default. To measure
variation from ensemble sampling alone, hold the ordered training rows,
validation rows and parameters fixed and vary `--cv-seeds`, for example
`--cv-seeds 42 43 44`. Each candidate uses the same ordered seed list and
folds. Seeds must be distinct integers from 0 through 4294967295. Selection
averages seed accuracies within each fold, then averages the fold scores.
A single ineligible draw excludes the candidate, so additional seeds can
expose a failure missed by the first draw. Unexpected failures stop the run.

`--max-candidates` continues to count parameter sets. With `S` seeds and `F`
folds, each candidate requires `S * F` ensemble fits before reuse. Seeds
change the ensemble's sampling, not the folds or the number of base learners.
For multiclass DWD, each seed evaluates a complete OvO model, and the existing
pairwise sampling and voting rules remain unchanged. Repeating sampling on
the same folds does not create independent validation folds; the reported
fold variation is not a standard error based on `S * F` independent observations.

Each completed fold and seed has its own checkpoint, score and diagnostics.
Interrupted work resumes at that level; a partial collection cannot enter
candidate ranking. Equivalent-ratio reuse, when enabled, requires the same
seed as well as the other existing identity checks. The ordered CV seed list
and effective final-refit seed are part of the saved policy. Changing either requires
a fresh output directory.

After selection, the workflow fits once on all training rows using a
separately prescribed seed. `--refit-seed` requires `--cv-seeds`; when omitted,
the final fit retains the estimator's configured seed, 42 in the commands.
It does not choose the best-performing CV seed or combine the fitted models.
The effective final seed is recorded before fitting.

On an unfinished run, omitting `--refit-seed` and explicitly supplying the
estimator's configured seed are interchangeable for resume. For example, if
the first command omits the flag and the resume command supplies
`--refit-seed 42`, both use 42. In `eligibility-summary.json`,
`sampling.final_refit.policy` records the resume command's choice as
`explicit_refit_seed`. Omitting the flag on resume records
`original_estimator_seed`. Replaying a completed run restores the policy
saved when the run completed.

The Python example API accepts
`run_adaptive_search(..., cv_seeds=[42, 43, 44], refit_seed=42)`. It identifies
the seed parameter from the configured estimator prefix. Direct use of
`CheckpointedCV` additionally specifies `seed_parameter`, such as
`'ensemble__random_state'` or `'ovo__estimator__random_state'`. Leave
`cv_seeds=None` to retain the existing single-seed workflow. With multiple
seeds, the estimator's configured seed must also be an integer, even when
an explicit final-refit seed is supplied.

For multiple seeds, candidate fold-fit and score times sum the seed work
within each fold, then average across folds. Per-seed records preserve their
individual times, and the stage reports elapsed time separately. These
quantities differ when work runs in parallel or a completed result is reused.

### Equivalent-fold reuse

All three tuning commands automatically reuse eligible equivalent folds.
The example APIs default to `reuse_equivalent_folds='auto'`. Use
`--no-reuse-equivalent-folds`, or `reuse_equivalent_folds=False` in the API,
to disable reuse. The existing `--reuse-equivalent-folds` flag explicitly
enables the same qualified mechanism. Keep the setting unchanged when
resuming: automatic and explicit enablement have distinct recorded identities.

Two retention ratios can produce the same integer number of selected rows.
When every other setting and the training fold match, the built-in ensemble
has the same base fits, deterministic ranking and selected rows. The option
reuses one completed fold's score and diagnostics for the other ratio. For
OvO, the retained count must match separately in every original class pair.
Equal accuracies alone never establish equivalence.

Reuse is restricted to supported built-in ensembles with fixed integer seeds
and known deterministic preprocessing, including exact `StandardScaler` and
the examples' exact `UnitPixelScaler` with its declared range. Supported Python parameter types are
required throughout the estimator, including nested kernel and preprocessing
options. NumPy scalars or arrays and custom estimators or transformers do not
gain equivalent-fold reuse; they use ordinary fitting when their exact
checkpoint identity is supported. Custom scalar/container subclasses and
object, structured, or metadata-bearing array parameters are rejected by the
checkpoint helper. For an estimator or grid parameter containing NumPy text
with a trailing NUL, pass the equivalent Python string with `str.__str__(value)`.
Cloning or sending the NumPy scalar to a fold worker can truncate its text.
Schema 2 distinguishes parameter types, and earlier
checkpoint formats require a new run directory.
Invalid options still fail validation. A failed or ineligible fold does not
supply a reusable result. Existing completed-fold identity and integrity checks
remain required.

Each candidate retains its parameter label, score, rank and place in the
candidate budget. Reuse records identify the original completed source and
distinguish its fitting and scoring times from the work performed for reuse.
`reuse_seconds` includes verification before publishing the record; the atomic
write is included in the enclosing stage's wall time.
Interrupted searches retain committed sources; unfinished work is evaluated
on resume. Full-training fitting remains separate: two ratios with equal CV
fold counts can retain different numbers of rows on the complete training
set, so the selected original ratio is always fitted there.

If a source receipt is missing, the coordinator can restore it from an exact
completed attempt copy retained in the same checkpoint. The copy must be a
regular, singly linked file and satisfy the original identity, fold, accuracy,
equivalence and alias checks, including the full source digest pinned by every
dependent alias. Failed attempts, alias chains, altered scores and merely
equivalent new fits cannot supply that evidence. Existing source files,
including damaged ones, are not overwritten. Healthy searches do not scan
attempt files for this recovery.

Restoration copies the verified completed attempt's receipt bytes and preserves
the original source payload. It performs no new fit or scoring and does not
change the candidate grid, source attribution or historical timings. The
checkpoint summary reports `restored_source_receipts`
when restoration occurs. Publication requires same-directory hard-link support
so that a complete file can be published atomically without replacing an
existing destination. If the filesystem cannot provide that operation, the
source remains refused; there is no overwrite fallback. Each successfully
published source is complete even if a later source cannot be restored.

Missing, invalid or conflicting evidence remains an error. Keep the original
source/runtime identity and reuse setting when resuming; this is not a
cross-version checkpoint migration. See
[manual recovery limits](multiclass.md#when-automatic-recovery-refuses) for
trusted backup restoration or starting a separately identified run when the
original source cannot be recovered.

Equivalent-fold reuse also works with optional completed-pair recovery. Each
candidate retains its own recovery identity. When an equivalence group contains
partial pair work, its representative prefers that store. A verified completed
equivalent fold can supply another candidate's receipt. An alias's obsolete
partial store is reclaimed only after its authoritative receipt is committed.
Alias records report zero new fit and score time, with the source's historical
times recorded separately. Higher-budget numerical confirmation uses its own
identity and cannot reuse original-budget results.

This option complements the base-stage cache, which already reuses base
models across ratios. It can avoid the remaining duplicate final fold fits
and validation predictions when supplied ratios are sufficiently close.
The default MNIST grids keep five well-spaced retention fractions, so this
option does not imply a speed improvement for their usual training sizes.

### Missing numerical settings on loaded estimators

For objects missing requested `affine_computation`, `acceleration` or
`residual_check_order` fields, parameter inspection, cloning and new fits use
the current defaults: `'joint'`, `'auto'` and `'auto'`. This also covers objects
already in memory; no reload or deserialization rewrite is required. Backend
and supplied-eigenbasis restrictions still govern automatic policy resolution.

Explicit stored choices are preserved, including `'standard'`, `None` and
`'refinement_first'`. Values already materialized by an earlier clone cannot be
distinguished from intentional choices and are not guessed or rewritten.
An explicit removed affine `'auto'` value still requires caller migration to
`'joint'` before a new fit; it is not a missing field.

Existing prediction uses fitted scoring metadata and the stored fitted model.
Missing fitted affine metadata still denotes standard scoring. This preserves
the interpretation of existing coefficients; it does not endorse their original
fitting algebra. A new fit uses current solver mathematics and requested
policies. It may produce different trajectories, scores, selection and costs.

Prepared state and caches must match the newly effective requests and their
existing source/geometry identity. Incompatible state is rebuilt or refused;
historical cache or checkpoint provenance is never rewritten to force reuse.
These rules cover the documented missing settings, not arbitrary damaged or
cross-version serialized objects. Incompatible states may still require a new
estimator fitted from the original training data.
