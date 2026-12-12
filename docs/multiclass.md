# Multiclass ensemble kernel DWD

`OvOClassifier(EnsembleKernelDWD(...))` provides one-versus-one multiclass
classification using the binary ensemble DWD estimator for each class pair.

See [Choosing Ensemble options](choosing_options.md) for pair/CV parallelism,
prediction batching, search controls and when completed-pair recovery is useful.

## Method

Chapter 5's multiclass experiment in Chang Cheng's dissertation trains one
binary classifier for each unordered class pair. With ten classes there are
45 pairs. Each pair uses its own training rows and the four-stage binary
ensemble: sample `M` subsets, fit their kernel DWD models, select the rows
with smallest absolute mean raw score, and fit one final kernel DWD.
The final classifier of each pair casts one vote. The class with the most
votes is predicted. There is no vote among the base learners at test time.

`OvOClassifier(EnsembleKernelDWD(...))` preserves the binary estimator's
objective, including its unregularized intercept, sampling distribution,
selection rule and stopping controls.
The wrapper does not change or reimplement the DWD solver. For `M=5`, a
successful uncached ten-class fit comprises 45 ensembles and 270 DWD fits.

For each sorted pair `(a, b)`, encode `a` as `+1` and `b` as `-1`. DWD predicts
its negative encoded class at an exactly zero margin, so an exact zero votes
for `b`. Equal total win counts select the smallest sorted original class label.
This makes the dissertation's maximum-wins rule explicit. scikit-learn's standard
`OneVsOneClassifier` uses confidence to break vote ties and therefore has
different tie behavior.

## Shared parameters and preprocessing

One external CV candidate supplies shared binary parameters to
all class pairs. It is scored on the complete multiclass prediction. Individual
pairs do not run separate searches. Within each pair, all `M` base models
and the final refit share their DWD parameters. The parameters `theta` and
`sv_selection_ratio` denote the base sampling fraction and final retention
fraction respectively; both fractions are applied to that pair's row count.
For each pair, one permutation supplies `M` disjoint blocks of size
`k = max(2, floor(theta * N_pair))`, requiring `M * k <= N_pair`.
Every block must contain both pair labels; the sampler does not redraw an
ineligible allocation. Disjointness is enforced within each pair. The same
observation can participate in other class pairs and in the final selected set.

If a binary ensemble fit fails, bounded stage and learner-progress details
survive OvO wrapping and example checkpoint reporting. The failure record's
class counts use the pair's encoded labels, while the existing pair message
or note identifies the original classes. Restored bases are reported separately
from current work; see [failure evidence](method.md#ensemble-failure-evidence).

The MNIST command defaults to fixed unit-pixel scaling before the OVO
estimator inside a sklearn `Pipeline`. An omitted `--pixel-input-range`
declares raw `0-255` pixels, which are divided by 255; use
`--pixel-input-range 0-1` for already scaled pixels. The range is not inferred.
Explicit `--preprocessing standard` instead fits one `StandardScaler` on
each CV training fold's multiclass rows. All pairs within the fold share
the chosen transformation. Validation and test rows do not participate in
fitting the scaler or choosing subsets. See
[MNIST pixel preprocessing](method.md#mnist-pixel-preprocessing) for the
options and the requirements for retuning and fresh checkpoint directories.

Use a numeric `gamma` for a common RBF coefficient across pairs. With
`gamma='scale'`, the binary estimator resolves it on each pair's transformed
rows, then shares it within that pair. The configured
binary random state is cloned for each pair without using global randomness.
As in the binary API, `lambda_dissertation = 2 * lambd` under the practical
mean-loss objective with the dissertation's one-half penalty convention.

The optional RBF calculation is also shared through cloning:
`OvOClassifier(EnsembleKernelDWD(rbf_computation='direct'))`. In the [multiclass grid-search pipeline](#multiclass-grid-search) its parameter name is `ovo__estimator__rbf_computation`. For eligible
new fits, the default `'standard'` selectively repairs cancellation-sensitive
distances; `'direct'` uses coordinate differences for every pair. Both policies
are supplied by the paired DWD dependency. Direct computation can change
rounded scores and selected rows, and can cost more.
See [supported settings and costs](method.md#optional-direct-rbf-computation).

The default grid is `mnist_param_grid(prefix='ovo__estimator__')`, with
125 candidates. Passing `broad=True` restores the historical 405 candidates.
The four-candidate `--smoke-grid` remains an execution and integration check,
not a claim of optimal parameters.
The theoretical augmented-norm treatment in the dissertation remains distinct
from its practical unregularized-intercept implementation; this integration
does not supply a new justification for applying those bounds.

For an optional SVM comparison, the same wrapper accepts
`EnsembleKernelSVM`; use `mnist_svm_param_grid` with the
`ovo__estimator__` prefix. Its distinct method, attribution and usage example
are documented in [the SVM comparator guide](ensemble-svm.md#multiclass-use).

## Multiclass grid search

The following example tunes multiclass ensemble DWD. Each candidate uses
one parameter configuration across all class pairs. Supply training and test
pixels already in `[0, 1]`, dividing raw `0-255` values by 255 once and leaving
already scaled values unchanged. No further pixel transformation is applied.

```python
from joblib import parallel_config
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from ensemble_dwd import EnsembleKernelDWD, OvOClassifier, mnist_param_grid

pipeline = Pipeline([
    ('ovo', OvOClassifier(EnsembleKernelDWD(
        M=5, random_state=42, store_base_estimators=False,
        cache_dir='.ensemble-dwd-cache', base_jobs=1,
    ), n_jobs=1)),
])
# A single candidate's parameters are shared across all class pairs.
search = GridSearchCV(
    pipeline, mnist_param_grid(prefix='ovo__estimator__'),
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring='accuracy', n_jobs=1, error_score='raise',
)
# with parallel_config(n_jobs=1), threadpool_limits(limits=1):
#     search.fit(X_train_unit, y_train)
#     search.score(X_test_unit, y_test)  # Evaluate only after tuning is complete.
```

`vote_counts(X)` returns integer votes in `classes_` order. See the
[resource and diagnostics guide](#resource-use-and-diagnostics) to locate
a pair's sampled and selected rows in the complete training data.

Direct fits and accuracy scoring preserve large class IDs
from pandas sparse `uint64` arrays, nullable integer arrays, and categoricals
with sparse integer categories. When scikit-learn splits the data outside the estimator,
prepare large integer targets before calling the search. For a zero-filled
sparse Series, `y.to_numpy(dtype="uint64", copy=True)` preserves adjacent
IDs above `2**53`. Use the original Series before any lossy row selection.

`OvOClassifier.fit` preserves the feature layout of contiguous transposes
of NumPy memory maps. Before sending pairs to process workers, it copies
features or labels backed by a copy-on-write
map (mode `'c'`) so workers see the parent's private edits. It also copies
mapped features or labels that reverse an axis of length greater than one,
such as `X_map[::-1]` or `X_map[:, ::-1]`. Each affected input is copied
once per fit. Serial and threaded pair fits use the parent-visible arrays
directly.

With the earlier `0.4.0` release, make an owning copy of each affected
input before calling `OvOClassifier.fit` with process workers. This applies
to contiguous transposes whose order differs from the backing map, privately
edited features or labels, and reversed mapped views. Use
`X = np.array(X, order='K', copy=True)` or `y = np.array(y, copy=True)` as
appropriate.

Make the same copies before calling an outer process-parallel
`GridSearchCV.fit`. The outer search sends inputs to workers before the
classifier receives them.

## Validation behavior

Preprocessing is fitted within each CV training fold. Each class pair trains
exactly `M` base learners, including when `M=1`. Selected sets must be large
enough and contain both classes; an ineligible pair fails the complete candidate.
When fitted classes include boxed NumPy text with a trailing NUL, the class
and prediction arrays preserve the full labels during pickle, joblib and
process transfers. A fitted model may also use labels that compare by identity
or carry mutable application data. Saving an ensemble and its prediction array
together preserves references to those labels shared by its fitted learners,
its class pairs and its predictions. Explicit conversion to a base ndarray
gives the result NumPy's usual serialization behavior.

The wrapper preserves original labels, clears fitted state after a failed fit,
and accumulates votes in batches. The supplied tuning example preserves separate
training and test arrays, limits dispatched work, and saves completed CV selection
before one explicit final refit. Compare historical dissertation results only
after matching data, parameter search, selection rules, and stopping settings.

## Adaptive command-line search

`examples/tune_mnist_multiclass.py` uses the same external adaptive controller
as the binary examples, with prefix `ovo__estimator__` and regularization
`lambd`. One complete candidate is shared across all 45 pairs. Every stage
uses the same stratified folds and evaluates only new complete candidates.
The defaults are five folds, a stratified 6,000-row training subset and
all supplied test rows.

Normal search starts at 125 candidates, expands best/tied-best lambda/gamma
boundaries with all cross-combinations, and repeatedly refines joint
logarithmic midpoints around the top three distinct coefficient pairs.
Each outward step is at most a factor of 10 or the smaller adjacent
logarithmic spacing. Sampling stays at 10% and M at five. Retention stays on
its five choices unless optional ratio refinement is enabled. Defaults remain
three expansion rounds and 500 unique candidates total, zero improvement
tolerance and tie tolerance `1e-12`.
With refinement enabled, the selected candidate needs valid bilateral
conditional neighbors within a factor of two and two completed stable local
rounds. Existing-coordinate repairs do not earn stable-round credit.

The full-strip plateau rule may waive a distant tied outer edge after two
completed nonimproving outward levels with valid same-slice evidence. It
cannot waive the selected candidate's bracket or treat invalid/missing
support as interior; it is empirical evidence, not proof of global optimality.
`--broad-grid` starts at 405 candidates. `--no-refine` skips local refinement
and factor-two tightening but still requires valid conditional neighbors.
`--max-expansions`/`--max-candidates` set explicit limits, and `--refine`
remains accepted. The DWD objective tolerance and iteration cap do not change.

`--refine-ratio` optionally adds bounded local ratio refinement after the
coefficient search meets its existing acceptance rules. A proposed ratio is
shared by every class pair in the complete OvO candidate; it is not chosen
separately for each pair. Defaults are three ratio rounds, two stable rounds,
an absolute ratio tolerance of `0.01`, and the initial range `[0.1, 0.3]`.
`--ratio-bounds LOW HIGH`, `--max-ratio-rounds N`, and `--ratio-tol X` require
this option. All candidates count toward the existing total budget. See
[selection-ratio refinement](method.md#selection-ratio-refinement) for the
conditional-neighbor requirements and restricted-range endpoint acceptance.
The option cannot be combined with `--no-refine` or `--smoke-grid`.

`--confirm-max-iter N` optionally repeats a fixed shortlist of complete OvO
candidates at a larger DWD iteration cap after search acceptance. It is
disabled by default; the cap must exceed the original cap, 100 by default.
`--confirm-top-k K` requires that cap and limits the shortlist to at least two
candidates, three by default. All pairs share the candidate's declared cap,
and every repetition uses the original folds and prescribed sampling seeds.
The shortlist adds work outside `--max-candidates`: up to `K * folds * seeds`
complete OvO fits, each comprising all class pairs and their base and final
learners before reuse.

Confirmation records scores and learner diagnostics separately. A changed
ranking or tie, invalid result, or fewer than two eligible candidates holds
final fitting and test scoring for review. Otherwise the original winner is
fitted with its original solver cap and prescribed final seed. A larger cap
may have no effect when objective-tolerance stopping occurs earlier; stable
scores do not establish convergence. See
[numerical-budget confirmation](method.md#numerical-budget-confirmation)
for shortlist, stopping, checkpoint and resume rules.

With one seed, ten classes and five folds, the initial 125-candidate stage
permits up to 168,750 DWD learner fits before caching; the 405-candidate stage
permits up to 546,750. Adaptive stages are additional work within the total
candidate budget.
The preview prints these separately. The selected full-training fit and
held-out prediction use one worker and one native thread, including every
class pair and base learner. The optional `--final-native-threads` argument
accepts only 1. Outer CV `--jobs` defaults to 1 and controls independent CV
tasks. See [native threads by phase](method.md#native-threads-by-phase).

Pair fits stay sequential within each outer CV worker. The preview loads no
data. Starting or resuming a search with `--run` requires NumPy 2.1 or later
for saved-fold checkpoints. From the Ensemble checkout root, use these examples
in POSIX shell, PowerShell, or Command Prompt with a local split MNIST archive.

```shell
python examples/tune_mnist_multiclass.py --smoke-grid
python examples/tune_mnist_multiclass.py --data mnist.npz --train-size 6000 --jobs 8 --smoke-grid --run
```

`--smoke-grid` overrides the adaptive budget to four total candidates, zero
expansions and no refinement, even if other limit/refinement flags were supplied.
It cannot be combined with `--broad-grid` or `--refine-ratio`. All four smoke
candidates lie at endpoints of their two-point coefficient axes, so the search remains
unresolved and does not proceed to final fitting or test scoring. Use it to
check CV execution and records; it is not a completed accuracy search. Normal
searches also hold when a complete required stage cannot fit the budget. The
review decision is saved before the final refit and separate test evaluation,
which proceed only when the neighbor and configured refinement requirements
are met.

Completed fold fits and the final refit save compact diagnostics. To resume,
use `--resume --run` with the original output directory and identical data,
folds, estimator settings, policy/budgets, jobs and immutable numerical
runtime. Verified completed folds are reused; unfinished fits restart by
default. The option below can retain completed pairs inside those folds. An
interrupted final fit has no optimizer checkpoint. If the completion receipt
has already been committed, a verified resume performs no fitting or scoring
and returns `model=None`. If a scoring claim exists without committed
completion, automatic recovery refuses another fit or held-out score.
See the
[shared workflow](method.md#validation-and-proposed-search-space) for records,
ownership checks and failure handling.

The input archive may move or be renamed without changing resume identity.
Full decoded source-split fingerprints, archive keys, subsampling indices and
selected data still have to match. `data-selection.json` keeps the original
archive location as an observation and is not rewritten on resume; the current
location is printed. This does not migrate older checkpoints or permit changes
to the run/cache locations, code, runtime or search settings.

`work-summary.json` separates this invocation's new CV evaluations,
equivalent-ratio reuse and checkpoint replay, optional confirmation, final
fitting and scoring. Cache observations count reported binary pairs; missing
metadata is unknown. Worker timing sums, elapsed time and stored receipt
timings remain distinct. See
[work and timing summaries](method.md#work-and-timing-summaries) for the
completed-replay and interruption rules.

Each adaptive stage also writes `<stage>-plan.json` before dispatch. Counts
use the classes present in each training fold and each candidate's `M`, then
include the requested CV seeds. They separate binary models, ensemble bases,
ensemble finals, and full-model learners. These are planned counts before
reuse or failure, not observed fitting or an ETA. Unknown estimator structures
have unknown learner counts. Refused stages preserve any generated proposal and
stopping reason in `coefficient-refused-stage.json` or `ratio-refused-stage.json`;
no partial stage is launched to fill the remaining allowance.

The same stage plans disclose newly introduced close but distinct coordinates
with bounded detail samples. Coordinate closeness alone does not establish
equivalent multiclass fits. All candidates and checkpoint identities remain
separate; see [reporting details](method.md#work-and-timing-summaries).

Eligible completed CV results are automatically shared between retention
ratios only when the retained count agrees for every class pair. Use
`--no-reuse-equivalent-folds` to disable this reuse.
Candidate labels and full-training refitting remain unchanged. See the
[reuse conditions](method.md#equivalent-fold-reuse).

Use `--cv-seeds 42 43 44` to repeat every complete OvO candidate with the same
prescribed sampling seeds and fixed folds. Average seed scores within each
fold, then average folds. Every seed must yield a valid complete multiclass
result; an ineligible class pair invalidates that candidate. The seed count
multiplies CV work, while the candidate budget still counts parameter sets.
Final fitting uses one separate prescribed seed, set by `--refit-seed` or the
configured default, 42. The default remains a single seed. See
[multiple CV seeds](method.md#multiple-cv-seeds) for checkpoint, timing and
resume rules.

## Completed-pair recovery

`--pair-recovery --no-cache` enables optional recovery of completed binary
pairs inside an unfinished CV fold. It is off by default. For example:

```shell
python examples/tune_mnist_multiclass.py --data mnist.npz --output-dir results/pair-search --pair-recovery --no-cache --run
python examples/tune_mnist_multiclass.py --data mnist.npz --output-dir results/pair-search --pair-recovery --no-cache --run --resume
```

The example API exposes `CheckpointedCV(..., pair_recovery=True,
pair_recovery_max_bytes=None)`. The adaptive controller and optional
numerical confirmation forward the same settings. Confirmation has a
separate checkpoint identity; original-budget pairs cannot replace its fits.

Recovery currently supports an exact two-step `Pipeline` containing
`StandardScaler` or the examples' `UnitPixelScaler`, followed by
`OvOClassifier`, with exact `KernGDWD` or
`EnsembleKernelDWD` children. The Pipeline must have no memory cache or
metadata routing and must use `verbose=False`. Inputs and labels must be
dense, finite numeric arrays. Each evaluated candidate must use a named RBF kernel, a positive
gamma supplied as a plain Python `int` or `float`, a Python integer random
seed, and `OvOClassifier.n_jobs=1`.
Both retained and discarded ensemble base models are supported. Custom
subclasses, mutable random generators, the separate ensemble base-fit cache
and multiple CV seeds are not supported together with this option.
Equivalent-fold reuse is supported with the identity and partial-work checks
described in [equivalent-fold reuse](method.md#equivalent-fold-reuse).
Ordinary fitting retains its existing supported settings.

Completed models are saved as trusted local pickle files. Only reuse files
created by a trusted run: checksums detect corruption but do not make an
untrusted pickle safe. Resume verifies the data and row order, scaler,
candidate, pair labels, fitted state, source files and numerical runtime.
A changed preprocessing mode or declared pixel range changes that identity
and requires a new run directory. The existing fold lease
and coordinator generation guard also protect the pair files.

`--pair-recovery-max-bytes N` limits committed pair payloads and manifests
per candidate/fold store. It is not a total disk or temporary-write limit.
The default has no byte limit; zero skips saving new models. Quota or
optional storage failures leave successful computations usable, while
identity or ownership failures stop reuse. An unfinished binary fit still
restarts from the beginning. Once the authoritative fold receipt is
committed and verified, pair payloads can be removed; interrupted cleanup
can finish on resume without refitting the completed fold. Cleanup status
is recorded separately without rewriting the authoritative receipt.

If an unfinished fold has a valid parent identity and a valid matching pair
manifest, a missing model payload, an unreadable verified regular payload,
or a payload byte-count/checksum mismatch causes that pair to be fitted again.
The failed payload is not unpickled. Other healthy pairs remain reusable.
The newly fitted model must pass the usual validation and is used without
overwriting that cached entry. Existing damaged bytes and their manifest
remain until the ordinary cleanup after an authoritative fold is committed.
If the fold is interrupted again before that commit, the damaged pair may
need another fit on the next attempt.

This fallback does not cover an invalid manifest, changed parent or pair
identity, an unsafe or unverifiable file namespace, failed deserialization
of an otherwise verified payload, or a model/fitted-state disagreement.
Those conditions still refuse reuse. Numerical fitting and model-validation
errors also propagate; they do not become cache misses. Neither this recovery
nor [missing equivalent-source recovery](method.md#equivalent-fold-reuse)
changes an old run's source identity. Updating the package is not permission
to adopt checkpoints from different source or runtime versions.

Recovery uses the existing pair fitting, candidate failure handling and
multiclass prediction. It does not change the solver, sampling, row
selection, CV candidate ranking or votes. It does not save a final
full-training refit or checkpoint the binary optimizer. Saving, checking
and loading models costs time and disk space; enable it when avoiding
repeated completed pairs after interruption is worth those costs.

Reports distinguish newly fitted pairs, restored pairs and completed-fold
replay. A failed optional-payload load is reported separately from successful
model loading, and its replacement is a newly fitted, unsaved pair rather
than restored work. Current pair fit/load/save and failed-load times are
components of the enclosing fold fit time, not additional time to add to it.
Replaying a completed fold keeps these observations in historical receipt
accounting instead of counting them again as current work. Historical fit times and
cache observations of restored children are not counted as new work. See
[work and timing summaries](method.md#work-and-timing-summaries).

### When automatic recovery refuses

Keep a complete backup of the run before any manual recovery, and verify that
its coordinator and workers have stopped. Do not change source/runtime hashes,
checkpoint identities, completed scores or alias references to make validation
pass. Correct an access or storage problem, or restore the exact original
artifact from a trusted backup whose identity and checksum match the run.

If deliberately abandoning one optional cached pair in an unfinished fold,
first independently verify its parent, candidate, fold and pair key. Archive
only that key's matching `.json` manifest and `.pkl` payload outside the active
store, preserving `identity.json`, healthy pairs, attempts and completed-fold
receipts. A normal resume then fits that uncached pair under the original
checks. This is not a remedy for a parent/key/source mismatch or uncertain
ownership; do not discard the whole checkpoint directory to force reuse.

A missing equivalent-fold source needs an exact valid completed copy; a new
fit is not a replacement for its original receipt. If automatic restoration
cannot find such a copy, an exact trusted backup may supply it. Without valid
original evidence, preserve the old run and start a separately identified run
in a new directory. Do not delete dependent aliases or edit their checksums to
keep historical scores while changing their source. This may repeat work, but
it does not mislabel a new computation as continuation of the old one.

## Resource use and diagnostics

Pair fitting is sequential by default. Set `OvOClassifier.n_jobs` for a
standalone parallel fit, or leave it at 1 while parallelizing CV candidates.
With a fresh built-in joblib threading backend and standard settings,
`n_jobs=-1` uses the CPUs available under process affinity and joblib limits.
`n_jobs=-2` leaves one of those CPUs free, with a minimum of one worker.
These limits also apply when `n_jobs=None` inherits a negative request.
If the affinity check denies access, a relative request uses the caller.
The pair pool requests at most `max(2, number of pairs)` threads. For example,
three classes use at most three pair workers. With two classes, two threads
are enough to run the sole pair on a worker and preserve joblib's nested
backend for the child estimator. A request that resolves to one worker still
runs on the caller. Each capped fit uses its own pool at the inherited nesting
level, so repeated fits can use the same enclosing configuration.

Custom backends, previously configured backend instances, and process pools
use the width selected by joblib. A built-in threading backend with
application-defined dispatch hooks also retains its selected instance and request.
OvO prepares private or reversed memory mappings for the backend that joblib
actually enters. A process backend can change its worker count at dispatch, so
its inputs must preserve the caller's values at either width.
For object targets containing NumPy text scalars, the caller encodes the binary
labels for each pair before process dispatch. This preserves distinctions such
as `"a"` and `"a\0"` across serialization. For other object targets backed by a
valid memory map, the caller copies the labels so workers receive their values.
Threaded fits share the original labels.
Loky derives implicit native thread limits
from that width. Even with an explicit inner thread limit, resizing its reusable
pool can wait for other jobs and discard workers needed by later calls. For
repeated loky fits, choose a fixed width appropriate for the sequence.
Multiprocessing pools can run a caller-supplied initializer for each process.
For a standalone fit whose pairs can run in a multiprocessing pool, choose
the process count for the available pairs. For example, inside
`parallel_config(backend="multiprocessing")`, set `OvOClassifier(base, n_jobs=2)`
to allow the sole pair of a two-class problem to run on a worker, or use `n_jobs=3`
for the three pairs in a three-class fit. Use `n_jobs=1` to fit on the caller.
Each process that starts can run application startup code, even for a fit
with only one pair.

When a previous job in the same threading context has finished, its backend
can still belong to another managed joblib call. OvO leaves that backend's
configuration to joblib. If you control the sequence, know the class count and
have no active enclosing `Parallel` call, set the width on the next fit.
For example, `OvOClassifier(base, n_jobs=2)`
allows the sole pair of a two-class problem to run on a worker, and
`OvOClassifier(base, n_jobs=3)` permits one worker for each of three pairs
in a three-class problem. Use `n_jobs=1` for a caller-thread fit.

Budget CV workers, pair workers, ensemble base learners (`base_jobs`), and
native numerical threads together. Pair and base workers inherit the caller's
scikit-learn configuration and NumPy floating-point error modes. An installed
NumPy error handler or a `print` error mode keeps the pair loop on the caller.
Each binary child controls its base fits and may delegate kernel evaluation to
another library. For caller-thread NumPy handling throughout a stock fit, use
one pair worker, `base_jobs=1` for an ensemble child, and one job for any
delegated kernel. An enclosing sequential joblib context also caps supported
delegated kernels that would otherwise inherit a higher job count.
The tuning example bounds dispatched jobs and limits native library work to
one thread per outer CV worker. Pair feature matrices are formed inside their
worker, rather than constructing all pair matrices before dispatch.

`prediction_jobs` sets a separate maximum for `predict` and `vote_counts`.
The default of 1 evaluates each pair on the caller's thread. For example,
on a fitted classifier with standard dense Gaussian DWD pairs, a standalone
program can request two shared-memory workers for its next prediction.

```python
from threadpoolctl import threadpool_limits

model.set_params(prediction_jobs=2)
with threadpool_limits(limits=1):
    labels = model.predict(X)
```

Each worker evaluates a group of fitted pairs on the same rows. The caller
adds their integer votes and returns one label per observation in input order.
When looking up the current joblib context would activate a registered
application factory, the wrapper leaves the factory idle and scores on the caller.
With multiple pairs, DWD scores each binary model on the thread evaluating
its pair. This also applies inside pipelines and custom wrappers that call DWD.
With two classes, one fitted pair does all the work. When the wrapper permits
at least two workers and its stock Gaussian DWD child has `prediction_jobs=2`, the child may
score separate existing binary batches concurrently within an outer batch.
The same applies to a stock `EnsembleKernelDWD` child. The wrapper considers
outer batches with at least four full child batches, 2,097,152 query–basis
entries, and 134,217,728 feature coordinates across those entries. The binary scheduler
checks the query, numerical settings and native threads before starting workers.

With multiple fitted Gaussian DWD pairs, the scheduler counts query–basis
entries across the entire call by multiplying the number of query rows by the
sum of the fitted pair basis sizes. Multiplying that total by the number of
features gives the feature-coordinate count. For stock Gaussian `KernGDWD`
pairs, including those fitted inside `EnsembleKernelDWD`, the caller scores
up to 589,824 entries and 3,145,728 feature coordinates. When both totals
fit, `predict` and `vote_counts` use the original batches on
the caller. Larger eligible calls start and join a pool within each public call.
Some larger calls still run faster with `prediction_jobs=1`. Compare settings
on representative inputs when prediction time matters.
Worker counts also respect joblib's CPU budget and process affinity on Windows
and Linux. With one available CPU or an OS access error reading the limit,
the caller scores all pairs. The scheduler checks the native libraries on
the caller and on the candidate workers before evaluating pairs. If a library still uses multiple threads,
the caller evaluates the pairs serially. The same applies to unsupported
children, nested calls and order-sensitive numerical callbacks. The scheduler
admits Linux and 64-bit x86 Windows. On Windows it also checks that the caller
and each worker use the standard floating-point control word, including
round-to-nearest and gradual underflow. Other modes use the caller's thread.
NumPy policies that mix warnings and exceptions, request underflow warnings
or use a callback also select the caller thread. An installed NumPy error handler
keeps prediction on the caller even when the current policy leaves it idle.
Warning filters that can invoke application code also keep scoring on the caller.
With ordinary warning output,
messages from concurrent pairs can appear in a different order.
In a multibatch `predict`, the caller selects classes after each batch. If
class selection uses a custom NumPy hook, later batches honor changes to
the fitted pairs, voting logic and numerical settings. During ordinary
execution these later batches run on the caller. With a caller-side Python
profiler or tracer, or a registered Python monitoring tool, both `predict`
and `vote_counts` recheck the model, numerical settings and worker limit before
each batch and start fresh workers when eligible. This can increase profiling
time. Keep the model and its inputs stable during worker admission and scoring
for each batch. Checking ordinary NumPy class
selection for worker reuse adds a one-time cost for a stable configuration
on the first eligible multibatch prediction. The default one-worker path and
`vote_counts` skip this check.
In applications with other active numerical work, configure native limits at process startup
because threadpoolctl can change process-wide BLAS settings. Study examples always
set `prediction_jobs=1` for their timed final model.

`predict` accumulates votes in batches. `vote_counts` returns all class vote
counts when requested. These counts are not probabilities or decision margins.
To discard fitted base models, set the binary estimator's
`store_base_estimators=False`. Training still uses dense kernel matrices;
these controls do not guarantee that a fit will stay within available memory.

After fitting, `pairs_` identifies each child in `estimators_`. To locate a
child's selected rows in the original multiclass training input, use
`model.pair_indices_[p][model.estimators_[p].selected_indices_]`.
Each child's `n_iter_` and `converged_` cover its `M` base fits followed by
its final fit. An objective-change stopping event does not certify optimality.
Ineligible base subsets or final selections invalidate the complete candidate and are reported with
the responsible pair. Changing the retention ratio is a new CV candidate,
not an automatic recovery action.
