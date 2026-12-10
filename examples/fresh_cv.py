"""Ordinary, in-memory fixed-fold evaluation for the adaptive examples."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.utils.metaestimators import _safe_split
from sklearn.utils.parallel import Parallel, delayed

from dwd.gen_kern_dwd import KernGDWD
from dwd.labels import classification_accuracy_targets
from ensemble_dwd import EnsembleKernelDWD, EnsembleKernelSVM, IneligibleSelectionError
from evaluation_reporting import (candidate_stationarity, dwd_stopping_profile, ensemble_parameter_path,
                                  ensemble_sampling_seed, summarize_eligibility)
from search_support import (accuracy_evidence, apply_accuracy_evidence, normalize_plain_frame,
                            record_failure, score_ranks)
from tune_mnist import _legacy_cv_input
from work_reporting import summarize_records


def _fold(X, y, model, parameters, train, validation, error_policy, failure_dir, seeds, seed_parameter):
    # Mirror sklearn's parameter handling, including registered clone hooks and
    # the genuine FrozenEstimator shared across clones in the current process.
    if parameters:
        model = model.set_params(**clone(parameters, safe=False))
    X_fit, y_fit = _safe_split(model, X, y, train)
    X_val, y_val = _safe_split(model, X, y, validation, train)
    start = perf_counter()
    try:
        model.fit(X_fit, y_fit)
    except Exception as error:
        failure = record_failure(failure_dir, error, phase='cv_fit', estimator=model, training_data=None)
        if error_policy != 'nan' or not isinstance(error, IneligibleSelectionError):
            raise
        record = dict(state='ineligible', score=None, accuracy_counts=None, failure=failure,
                      fit_time=perf_counter() - start, score_time=0.)
    else:
        fit_time = perf_counter() - start
        start = perf_counter()
        try:
            actual, predicted = classification_accuracy_targets(y_val, model.predict(X_val))
            score = float(accuracy_score(actual, predicted))
            if not np.isfinite(score):
                raise FloatingPointError('An eligible fold returned a nonfinite accuracy.')
            actual, predicted = np.asarray(actual), np.asarray(predicted)
            counts = None
            if actual.ndim == 1 and actual.shape == predicted.shape and len(actual):
                correct = int(np.count_nonzero(actual == predicted))
                if correct / len(actual) == score:
                    counts = {'correct': correct, 'n_validation': len(actual)}
        except Exception as error:
            record_failure(failure_dir, error, phase='cv_scoring', estimator=model, training_data=None)
            raise
        record = dict(state='complete', score=score, accuracy_counts=counts, failure=None,
                      fit_time=fit_time, score_time=perf_counter() - start)

    # Read diagnostics from known learners only. A custom calibrated predictor
    # can expose arbitrary descriptors or share its fitted state with the caller.
    record.update(diagnostics={}, profile=None, sampling_seed=None, pair_count=0)
    try:
        binary, _, ovo = ensemble_parameter_path(model)
        if type(binary) in (KernGDWD, SVC, EnsembleKernelDWD, EnsembleKernelSVM):
            from cv_checkpoint import diagnostics
            record['profile'] = dwd_stopping_profile(model, seeds=seeds, seed_parameter=seed_parameter)
            record['sampling_seed'] = ensemble_sampling_seed(model, stopping_profile=record['profile'])
            if record['state'] == 'complete':
                if ovo is not None:
                    record['pair_count'] = len(ovo.pairs_)
                record['diagnostics'] = diagnostics(binary if ovo is None else ovo, y_fit)
    except Exception as error:
        record['diagnostics'] = {'reporting_status': 'unavailable', 'error_type': type(error).__name__}
    return record


def fresh_stage_search(pipeline, candidates, X, y, folds, *, jobs=1, error_policy='nan',
                       cv_seeds=None, seed_parameter=None, failure_dir=None):
    """Fit all candidate/seed/fold combinations once, with no durable fold state.

    The adaptive controller supplies validated fixed folds, seeds and candidate
    dictionaries. Results retain the parameter objects supplied by that caller.
    """
    started = perf_counter()
    seeds = (None,) if cv_seeds is None else cv_seeds
    n_candidates, n_seeds, n_folds = len(candidates), len(seeds), len(folds)
    X = normalize_plain_frame(X, to_workers=jobs > 1)
    if jobs > 1:
        X, y = _legacy_cv_input(X, objects_only=True), _legacy_cv_input(y, objects_only=True)
    fold_args = (
        (clone(pipeline), parameters if cv_seeds is None else {**parameters, seed_parameter: seed},
         train, validation, error_policy, failure_dir, cv_seeds, seed_parameter)
        for parameters in candidates for seed in seeds for train, validation in folds)
    if jobs > 1:
        from dwd.model_selection import process_fold_calls
        tasks = process_fold_calls(_fold, X, y, fold_args)
    else:
        tasks = (delayed(_fold)(X, y, *args) for args in fold_args)
    finished = Parallel(n_jobs=jobs, pre_dispatch=jobs)(tasks)
    records = {divmod(index, n_folds): (record, False) for index, record in enumerate(finished)}
    cells = np.asarray(finished, dtype=object).reshape(n_candidates, n_seeds, n_folds)

    def field(name):
        return [[[cell[name] for cell in draw] for draw in candidate] for candidate in cells]

    scores = np.asarray(field('score'), dtype=float)
    fold_scores = np.mean(scores, axis=1)  # A missing draw excludes this fold and candidate.
    counts = field('accuracy_counts')
    results = {'params': [{'estimator__' + k: v for k, v in p.items()} for p in candidates],
               'mean_test_score': fold_scores.mean(axis=1), 'std_test_score': fold_scores.std(axis=1)}
    for fi in range(n_folds):
        results[f'split{fi}_test_score'] = fold_scores[:, fi]
    apply_accuracy_evidence(results, [accuracy_evidence(candidate) for candidate in counts])
    results['rank_test_score'] = score_ranks(results)
    for name in sorted(set().union(*(p.keys() for p in candidates))):
        values = np.fromiter((p.get(name) for p in candidates), dtype=object, count=n_candidates)
        results['param_estimator__' + name] = np.ma.array(values, mask=[name not in p for p in candidates])
    details = dict(scores=scores, accuracy_counts=counts, states=field('state'),
                   failures=field('failure'), diagnostics=field('diagnostics'))
    for name in ('fit_time', 'score_time'):
        details[name + 's'] = np.asarray(field(name), dtype=float)
        times = details[name + 's'].sum(axis=1)
        results['mean_' + name], results['std_' + name] = times.mean(axis=1), times.std(axis=1)

    profiles = [candidate[0, 0]['profile'] for candidate in cells]
    if any(profiles):
        coverage = []
        for ci, profile in enumerate(profiles):
            if profile is None:
                coverage.append(None)
                continue
            draws = [profile['seed']] if cv_seeds is None else cv_seeds
            # A successful OvO fit exposes the class pairs for this fixed
            # training fold. No class inference on the caller's labels is needed.
            pairs = [max(cell['pair_count'] for cell in fold) for fold in cells[ci].T]
            evaluations = ((seed, fi, records[ci * n_seeds + si, fi])
                           for si, seed in enumerate(draws) for fi in range(n_folds))
            coverage.append(candidate_stationarity(profile, pairs, evaluations))
        results['stationarity'] = coverage

    work = summarize_records(records)
    work.update(search_call_count=1, search_call_wall_seconds=perf_counter() - started)
    summary = dict(candidate_count=n_candidates, seed_count=n_seeds, fold_count=n_folds,
                   evaluation_count=len(finished), executed_folds=len(finished),
                   wall_seconds=work['search_call_wall_seconds'], work_summary=work,
                   eligibility=summarize_eligibility(records, candidate_count=n_candidates, seed_count=n_seeds),
                   candidate_sampling_seeds=[candidate[0, 0]['sampling_seed'] for candidate in cells])
    search = SimpleNamespace(cv_results_=results, n_splits_=n_folds, stage_summary_=summary, work_summary_=work)
    if cv_seeds is None:
        summary.update({name: [candidate[0] for candidate in values] for name, values in details.items()})
    else:
        details.update(axes=['candidate', 'seed', 'fold'], candidate_params=candidates,
                       seeds=list(cv_seeds), seed_parameter=seed_parameter,
                       aggregation_policy='mean-seeds-within-fold-v1')
        summary.update(diagnostics=details['diagnostics'], seed_results=details)
        search.seed_results_ = details
    eligible = np.flatnonzero(np.isfinite(results['mean_test_score']))
    if len(eligible):
        best = int(eligible[np.argmin(results['rank_test_score'][eligible])])
        search.best_index_, search.best_params_ = best, results['params'][best]
        search.best_score_ = float(results['mean_test_score'][best])
    return search
