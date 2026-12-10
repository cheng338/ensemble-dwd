"""Read-only evaluation summaries; none of these values selects a candidate.

Use the predictions already obtained for ordinary accuracy. Numerical counters
describe observed learner records, not a replacement for measured pipeline time.
"""
from collections import Counter
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from inspect import getattr_static
from itertools import chain, repeat
import json
import math
from numbers import Real
from operator import is_
from sys import modules

import numpy as np
from joblib import hash as parameter_hash

from dwd.label_reporting import (
    comparison_witnesses, exact_label_matches, exact_numeric_operands, is_numeric_label,
    reporting_label_views, temporal_class_key, text_label_base,
)
from dwd.labels import comparison_labels, prepare_classification_target
from ensemble_dwd._validation import _class_mask, _label_value


def aggregate_eligibility(summaries):
    """Add completed stages whose candidate sets are disjoint and share a protocol."""
    causes = {'ineligible_subset': 0, 'ineligible_selection': 0}
    result = {'schema': 1,
              'candidates': {'evaluated': 0, 'fully_eligible': 0, 'excluded': 0,
                             'by_cause': causes.copy()},
              'evaluations': {'committed': 0, 'eligible': 0, 'ineligible': 0,
                              'by_cause': causes.copy()}}
    for summary in summaries:
        if summary['schema'] != result['schema']:
            raise ValueError('Unsupported eligibility summary schema')
        for group in ('candidates', 'evaluations'):
            counts = result[group]
            for key in counts:
                if key == 'by_cause':
                    for cause in causes:
                        counts[key][cause] += summary[group][key][cause]
                else:
                    counts[key] += summary[group][key]
    return result


def summarize_eligibility(records, *, candidate_count, seed_count):
    """Count logical outcomes of a completed search from its validated fold records.

    Expanded rows are candidate-major, then seed-major. Every candidate/seed/fold
    has one record even when its score came from an equivalent fit or a replay.
    A failed OvO pair supplies the cause of that evaluation.
    """
    result = aggregate_eligibility(())
    candidates, evaluations = result['candidates'], result['evaluations']
    affected = {cause: set() for cause in evaluations['by_cause']}
    for (seed_row, _fold), (record, _replayed) in records.items():
        if record['state'] == 'ineligible':
            cause = record['failure']['category']
            evaluations['by_cause'][cause] += 1
            affected[cause].add(seed_row // seed_count)
    excluded = len(set().union(*affected.values()))
    candidates.update(evaluated=candidate_count, fully_eligible=candidate_count - excluded,
                      excluded=excluded, by_cause={cause: len(indices) for cause, indices in affected.items()})
    ineligible = sum(evaluations['by_cause'].values())
    evaluations.update(committed=len(records), eligible=len(records) - ineligible, ineligible=ineligible)
    return result


def plain_final_step(steps):
    """Inspect a plain steps sequence without calling fitted accessors or container hooks."""
    if (type(steps) is list or type(steps) is tuple) and steps:
        step = steps[-1]
        if (type(step) is list or type(step) is tuple) and len(step) == 2 and type(step[0]) is str:
            return step
    return None


def pipeline_terminal(estimator):
    """Follow the final steps of sklearn pipelines and retain their parameter path."""
    from sklearn.pipeline import Pipeline

    path = []
    visited = set()
    while issubclass(type(estimator), Pipeline):
        step = plain_final_step(getattr_static(estimator, 'steps', None))
        if step is None:
            break
        if id(estimator) in visited:
            raise ValueError('A pipeline contains itself in its final-step chain.')
        visited.add(id(estimator))
        name, estimator = step
        path.append(name)
    return estimator, path


def ensemble_parameter_path(estimator):
    """Resolve the terminal binary estimator and its sklearn parameter names."""
    from ensemble_dwd import OvOClassifier

    terminal, path = pipeline_terminal(estimator)
    if type(terminal) is OvOClassifier:
        binary, pair_path = pipeline_terminal(getattr_static(terminal, 'estimator', None))
        return binary, [*path, 'estimator', *pair_path], terminal
    return terminal, path, None


def sampling_seed_value(seed):
    """Describe the supplied seed, identifying a RandomState by its current state."""
    from search_support import json_safe

    if isinstance(seed, np.random.RandomState):
        return {'type': 'numpy.random.RandomState', 'state_hash': parameter_hash(seed.get_state())}
    return json_safe(seed)


def ensemble_sampling_seed(estimator, *, stopping_profile=None):
    """Read the configured binary ensemble's seed through pipeline and OvO wrappers."""
    from ensemble_dwd import EnsembleKernelDWD, EnsembleKernelSVM

    binary, _, _ = ensemble_parameter_path(estimator)
    if type(binary) not in (EnsembleKernelDWD, EnsembleKernelSVM):
        return None
    if binary.random_state is None:
        return {'type': 'fresh_private_draw_per_fit'}
    if stopping_profile is not None and 'seed' in stopping_profile:
        return stopping_profile['seed']
    return sampling_seed_value(binary.random_state)


def dwd_stopping_profile(estimator, *, seeds=None, seed_parameter=None):
    """Effective controls for an ensemble DWD fit, including its OvO wrapper."""
    from ensemble_dwd import EnsembleKernelDWD
    from search_support import json_safe

    binary, seed_path, ovo = ensemble_parameter_path(estimator)
    if type(binary) is not EnsembleKernelDWD:
        return None
    profile = dict(ovo=ovo is not None, M=binary.M, stopping=binary.stopping, max_iter=binary.max_iter,
                   tol=binary.tol, obj_tol=binary.obj_tol)
    if seeds is not None:
        profile.update(cv_seeds=list(seeds), seed_parameter=seed_parameter)
    if (seeds is None or not isinstance(seed_parameter, str)
            or seed_parameter.split('__') != [*seed_path, 'random_state']):
        profile['seed'] = sampling_seed_value(binary.random_state)
    return json_safe(profile)


def _stationarity_counts():
    return dict(met=0, missed=0, unknown=0, termination_reasons=Counter(),
                residuals_reported=0, max_residual=None)


def _add_learner(counts, record, wrapper_flag=None):
    record = record if isinstance(record, dict) else {}
    flag = record.get('converged_', record.get('converged'))
    if not isinstance(flag, (bool, np.bool_)):
        flag = wrapper_flag
    checked = record.get('stationarity_checked_', record.get('stationarity_checked'))
    if (isinstance(checked, (bool, np.bool_)) and not checked) or not isinstance(flag, (bool, np.bool_)):
        counts['unknown'] += 1
    else:
        counts['met' if flag else 'missed'] += 1
    reason = record.get('termination_reason_', record.get('termination_reason'))
    counts['termination_reasons'][reason if isinstance(reason, str) else 'unknown'] += 1
    residual = _number(record.get('stationarity_residual_', record.get('stationarity_residual')))
    if residual is not None:
        counts['residuals_reported'] += 1
        maximum = counts['max_residual']
        counts['max_residual'] = residual if maximum is None else max(maximum, residual)


def _add_counts(total, counts):
    for field in ('met', 'missed', 'unknown', 'residuals_reported'):
        total[field] += counts[field]
    total['termination_reasons'].update(counts['termination_reasons'])
    maximum = counts['max_residual']
    if maximum is not None and (total['max_residual'] is None or maximum > total['max_residual']):
        total['max_residual'] = maximum


def _wrapper_flags(flags, count):
    if (isinstance(flags, (list, tuple)) and len(flags) == count + 1
            and all(isinstance(flag, (bool, np.bool_)) for flag in flags)):
        return flags
    return None


def base_stationarity(bases, flags, count):
    """Summarize expected base learners once, using intact wrapper flags when needed."""
    counts = _stationarity_counts()
    flags = _wrapper_flags(flags, count)
    for index in range(count):
        _add_learner(counts, bases[index] if index < len(bases) else {}, flags[index] if flags else None)
    return counts


def fitted_stationarity(diagnostics, profile, pair_count):
    """Scientific coverage of a successful fit, including reused learners."""
    totals = {'bases': _stationarity_counts(), 'finals': _stationarity_counts()}
    if profile['ovo']:
        pairs = [pair.get('diagnostics', {}) for pair in diagnostics.get('pairwise_estimators', [])]
    else:
        pairs = [diagnostics]
    m = profile['M']
    for index in range(pair_count):
        facts = pairs[index] if index < len(pairs) else {}
        compact = facts.get('base_stationarity')
        if compact is None:
            compact = base_stationarity(facts.get('base_diagnostics_', []), facts.get('converged_'), m)
        _add_counts(totals['bases'], compact)
        flags = _wrapper_flags(facts.get('converged_'), m)
        _add_learner(totals['finals'], facts.get('final_estimator'), flags[-1] if flags else None)
    return totals


def candidate_stationarity(profile, pairs_per_fold, evaluations):
    """Accumulate coverage across candidate/seed/fold slots, separate from execution counts."""
    total = {'bases': _stationarity_counts(), 'finals': _stationarity_counts()}
    cells = []
    ineligible = 0
    for seed, fold, (record, reused) in evaluations:
        cell = dict(seed=seed, fold=fold, state=record['state'], accuracy=record['score'],
                    accuracy_counts=record.get('accuracy_counts'), replayed=bool(reused),
                    equivalent_fold='equivalent_reuse' in record)
        if record['state'] == 'ineligible':
            cell['failure_category'] = record['failure']['category']
            ineligible += 1
        else:
            coverage = fitted_stationarity(record.get('diagnostics', {}), profile,
                                          pairs_per_fold[fold] if profile['ovo'] else 1)
            for role, counts in coverage.items():
                _add_counts(total[role], counts)
            cell.update(coverage)
        cells.append(cell)
    return dict(settings=profile, ineligible_evaluations=ineligible, evaluations=cells, **total)


def refit_stationarity(model, diagnostics):
    """Summarize the actual full-training refit independently of validation folds."""
    terminal, _ = pipeline_terminal(model)
    profile = dwd_stopping_profile(terminal)
    if profile is None:
        return None
    pairs = len(terminal.pairs_) if profile['ovo'] else 1
    return dict(settings=profile, **fitted_stationarity(diagnostics, profile, pairs))


def _report_input(value):
    if type(value) is np.ndarray:
        if value.dtype.kind != 'O':
            # StringDType can expose a custom scalar as its missing marker.
            target = comparison_labels(value)
            return target, value.ravel, *_label_families(target)
        if value.ndim == 1 and value.size and isinstance(value[0], (str, bytes)):
            families, custom_text = _label_families(value)
            if families <= {'bytes', 'text'}:
                return value, value.ravel, families, custom_text
    target, original_rows = reporting_label_views(value)
    target = comparison_labels(target)
    return target, original_rows, *_label_families(target)


def _label_families(values):
    kind = values.dtype.kind
    if kind != 'O':
        if kind in 'UT':
            return {'text'}, False
        if kind == 'S':
            return {'bytes'}, False
        if kind in 'Mm':
            return {'native time'}, False
        return ({'number'} if kind in 'biuf' else {'other'}), False
    # Boxed Python strings are common. A type-identity scan avoids running
    # scalar hooks or building the same family set for every row.
    if values.size and type(values.flat[0]) is str and all(map(is_, map(type, values.flat), repeat(str))):
        return {'text'}, False
    families = set()
    custom_text = False
    temporal_types = {id(date), id(datetime), id(timedelta)}
    pd = modules.get('pandas')
    if pd is not None:
        temporal_types.update((id(pd.Timestamp), id(pd.Timedelta), id(type(pd.NaT))))
    for value in values.flat:
        if value is None:
            families.add('none')
        elif isinstance(value, (str, bytes)):
            families.add('text' if isinstance(value, str) else 'bytes')
            custom_text = custom_text or text_label_base(value) is None
        elif type(value) is np.datetime64 or type(value) is np.timedelta64:
            families.add('native time')
        elif id(type(value)) in temporal_types:
            families.add('Python time')
        elif isinstance(value, (date, timedelta, np.datetime64, np.timedelta64)):
            # Keep a temporal subclass's public equality and ordering.
            families.add('custom time')
        elif is_numeric_label(value):
            families.add('number')
        else:
            families.add('other')
    return families, custom_text


def _mixed_report_classes(actual, predicted, *, compare=exact_label_matches, identify=None):
    """Group unlike label families by scalar equality, in first-observed order."""
    values, identify = comparison_witnesses([*actual, *predicted], identify=identify)
    codes = np.full(len(values), -1, dtype=np.intp)
    labels, witnesses = [], []
    conflict = 'Mixed labels compare inconsistently and do not define disjoint report classes.'
    for i, value in enumerate(values):
        group = codes[i]
        witness = identify(value)
        if group >= 0 and witness in witnesses[group]:
            continue
        # In particular a bytes subclass can equal a NumPy integer but differ
        # from the equal-valued Python int. Check each represented scalar type
        # within a class against the full observed membership of that class.
        matches = compare(values, [value])
        if not matches[i] or not np.array_equal(matches, compare([value] * len(values), values)):
            raise ValueError(conflict)
        if group < 0:
            if np.any(codes[matches] >= 0):
                raise ValueError(conflict)
            group = len(labels)
            labels.append(value)
            witnesses.append(set())
            codes[matches] = group
        elif not np.array_equal(matches, codes == group):
            raise ValueError(conflict)
        witnesses[group].add(witness)
    truth, guesses = codes[:len(actual)], codes[len(actual):]
    if not np.array_equal(compare(actual, predicted), truth == guesses):
        raise ValueError(conflict)
    return labels, truth, guesses


def _temporal_report_classes(actual, predicted, families):
    """Encode exact instants or durations before comparing or counting rows."""
    pd = modules.get('pandas')
    display_families = families
    if actual.dtype.kind in 'Mm' and predicted.dtype.kind in 'Mm' and actual.dtype.kind != predicted.dtype.kind:
        raise ValueError('Temporal observations and predictions have incompatible units.')
    if actual.dtype == predicted.dtype and actual.dtype.kind in 'Mm':
        labels, codes = np.unique(np.concatenate((actual, predicted)), return_inverse=True)
    elif families == {'native time'}:
        # Different native units can round or overflow on promotion. Use the
        # same arbitrary-precision instant/duration keys as estimator scoring.
        representatives = {}
        keys = []
        for value in chain(actual, predicted):
            key = temporal_class_key(value)
            keys.append(key)
            representatives.setdefault(key, value)
        ordered = sorted(key for key in representatives if key is not None)
        if ordered and ordered[0][0] != ordered[-1][0]:
            raise ValueError('Temporal observations and predictions have incompatible units.')
        if None in representatives:
            ordered.append(None)
        labels = [representatives[key] for key in ordered]
        positions = {key: i for i, key in enumerate(ordered)}
        codes = np.fromiter(map(positions.__getitem__, keys), dtype=np.intp, count=len(keys))
    else:
        labels, codes, missing_class, display_families = _object_temporal_classes(actual, predicted, families, pd)
    if families == {'native time'}:
        missing_class = len(labels) - 1 if np.isnat(labels[-1]) else None
    displayed = _temporal_report_labels(labels, display_families, missing_class)
    return displayed, codes[:len(actual)], codes[len(actual):], missing_class


def _object_temporal_classes(actual, predicted, families, pd):
    left, right = list(actual), list(predicted)
    rows = left + right
    first = rows[0]
    nat_type = type(pd.NaT) if pd is not None else None
    if families == {'Python time'} and type(first) is not nat_type and all(
            type(v) is type(first) and getattr(v, 'tzinfo', None) is getattr(first, 'tzinfo', None) for v in rows):
        # One concrete scalar type and timezone has a common equality/hash
        # contract. Python and pandas can disagree within a repeated hour.
        labels = sorted(dict.fromkeys(rows))
        positions = {v: i for i, v in enumerate(labels)}
        codes = np.fromiter(map(positions.__getitem__, rows), dtype=np.intp, count=len(rows))
        return labels, codes, None, families
    # Dates denote civil days when meeting a native instant. Python's own
    # date/datetime equality still distinguishes the two Python types.
    domains = set()
    keys = {}
    for value in rows:
        if id(value) in keys:
            continue
        key = temporal_class_key(value)
        if key is not NotImplemented:
            keys[id(value)] = key
            if key is not None:
                domains.add(key[0])
    if len(domains) > 1:
        raise ValueError('Temporal observations and predictions have incompatible units.')

    def native(value):
        return type(value) is np.datetime64 or type(value) is np.timedelta64

    def missing(value):
        return id(value) in keys and keys[id(value)] is None

    def equal(a, b):
        if missing(a) or missing(b):
            return missing(a) and missing(b)
        if id(a) in keys and id(b) in keys and (native(a) or native(b)):
            return keys[id(a)] == keys[id(b)]
        return a == b

    def compare(a, b):
        others = repeat(b[0]) if len(b) == 1 else b
        return np.fromiter((equal(x, y) for x, y in zip(a, others)), dtype=bool, count=len(a))

    def identity(value):
        if missing(value):
            return None
        if id(value) not in keys:
            return id(value)
        if native(value):
            return (value.dtype, int(value.view('i8')))
        # Equal civil times in a repeated hour can have different behavior
        # against another timezone. Keep these comparison witnesses distinct.
        return (id(type(value)), value, getattr(value, 'fold', 0), id(getattr(value, 'tzinfo', None)))

    labels, truth, guesses = _mixed_report_classes(left, right, compare=compare, identify=identity)
    order = [i for i, v in enumerate(labels) if not missing(v)]
    missing_class = len(order) if len(order) < len(labels) else None
    display_families = families
    if missing_class is not None:
        # Ignore the missing marker's type. Keep types of all finite values,
        # including aliases whose class representative has a different type.
        samples = {id(type(v)): v for v in rows if not missing(v)}
        display_families, _ = _label_families(np.fromiter(samples.values(), dtype=object, count=len(samples)))
    if all(id(labels[i]) in keys for i in order):
        order.sort(key=lambda i: keys[id(labels[i])])
    elif 'custom time' in display_families and display_families <= {'Python time', 'custom time'}:
        order.sort(key=labels.__getitem__)
    order.extend(i for i, v in enumerate(labels) if missing(v))
    codes = np.argsort(order)[np.concatenate((truth, guesses))]
    return [labels[i] for i in order], codes, missing_class, display_families


def _temporal_report_label(value):
    if isinstance(value, (np.datetime64, np.timedelta64)):
        # .item() discards units for sub-microsecond and out-of-range labels.
        return {'dtype': str(value.dtype), 'ticks': int(value.view('i8'))}
    if isinstance(value, date):
        return value.isoformat()
    return str(value) if isinstance(value, timedelta) else _label_value(value)


def _temporal_report_labels(values, families, missing_class):
    def temporal_value(i):
        return None if i == missing_class else _temporal_report_label(values[i])

    if 'custom time' in families and 'native time' not in families:
        # Preserve the representative of a user-defined class where the
        # workflow can publish it distinctly.
        labels = [None if i == missing_class else _label_value(v) for i, v in enumerate(values)]
    else:
        labels = [temporal_value(i) for i in range(len(values))]
    if families == {'native time'} or len(labels) < 2:
        return labels
    return _distinct_report_labels(values, labels, 'temporal', typed_value=temporal_value)


def _distinct_report_labels(values, labels, domain, *, typed_value=None):
    """Disambiguate JSON labels only when different comparison classes require it."""
    from search_support import json_safe

    def encoded(value):
        return json.dumps(json_safe(value), sort_keys=True, allow_nan=False)

    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(encoded(label), []).append(i)
    collisions = [indices for indices in groups.values() if len(indices) > 1]
    for indices in collisions:
        for i in indices:
            value = values[i]
            payload = labels[i] if typed_value is None else typed_value(i)
            if isinstance(payload, bytes):
                payload = {'hex': bytes.__getitem__(payload, slice(None)).hex()}
            labels[i] = {'type': type(value).__module__ + '.' + type(value).__qualname__,
                         'value': payload}
    if collisions and len(set(map(encoded, labels))) != len(labels):
        raise ValueError(f'Distinct {domain} classes cannot be represented by distinct published report labels.')
    return labels


def classification_report(actual, predicted, *, expected_accuracy=None):
    """Compute secondary metrics from one existing set of class predictions.

    Balanced accuracy is the mean recall over classes present in ``actual``.
    A predicted-only class has no observed recall and is recorded with null.
    Mixed numeric, byte and text classes have no shared sorting order and
    are listed in their first-observed order, starting with the actual labels.
    Native temporal units are compared exactly. Python temporal objects keep
    their scalar equality, including daylight-saving folds. Mixed custom and
    native time labels must define disjoint classes. When both occur among the
    nonmissing observations or predictions, the report sorts by exact time if
    every chosen representative has a time key. Otherwise it uses first-observed
    order. Python-only time labels can retain custom scalar ordering. Missing
    times come last and receive zero credit. Matching Python None labels receive credit.
    NumPy temporal labels retain their dtype and tick count. If two classes
    have identical JSON labels even after including their type and temporal
    value, the report raises ValueError.
    """
    same_input = actual is predicted
    actual_input = _report_input(actual)
    actual, actual_rows, actual_families, actual_custom_text = actual_input
    predicted, predicted_rows, predicted_families, predicted_custom_text = (
        actual_input if same_input else _report_input(predicted))
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError('Classification reporting requires equal nonempty 1D labels.')
    families = actual_families | predicted_families
    missing_class = None
    temporal = {'native time', 'Python time', 'custom time'}
    custom_time = bool(families & {'custom time', 'other', 'none'})
    if (families & temporal and families <= temporal | {'none'}
            or 'native time' in families and custom_time):
        labels, actual, predicted, missing_class = _temporal_report_classes(actual, predicted, families)
        class_operands = np.arange(len(labels))
    elif len(families) > 1 and families <= {'text', 'bytes', 'number'}:
        truth = actual_rows()
        guesses = truth if same_input else predicted_rows()
        labels, actual, predicted = _mixed_report_classes(truth, guesses)
        class_operands = np.arange(len(labels))
    else:
        if families & temporal and families - temporal and not custom_time:
            raise ValueError('Temporal reporting requires temporal labels on both sides.')
        labels, class_operands, actual, predicted = _ordered_report_classes(
            actual, predicted, actual_rows, predicted_rows, families, actual_custom_text or predicted_custom_text)
    rows = []
    for i, label in enumerate(labels):
        representative = class_operands[i:i + 1]
        actual_mask = actual == representative
        predicted_mask = predicted == representative
        support = int(np.count_nonzero(actual_mask))
        true_positive = 0 if i == missing_class else int(np.count_nonzero(actual_mask & predicted_mask))
        rows.append({'label': _label_value(label), 'support': support,
                     'predicted_count': int(np.count_nonzero(predicted_mask)),
                     'correct': true_positive,
                     'recall': true_positive / support if support else None})
    matches = actual == predicted
    if missing_class is not None:
        matches &= actual != missing_class
    n = len(actual)
    correct = int(np.count_nonzero(matches))
    if (sum(r['support'] for r in rows) != n or sum(r['predicted_count'] for r in rows) != n
            or sum(r['correct'] for r in rows) != correct):
        raise ValueError('Per-class counts do not partition the observed and predicted labels.')
    accuracy = correct / n
    if expected_accuracy is not None and accuracy != expected_accuracy:
        raise ValueError('Per-class membership disagrees with the held-out accuracy scorer.')
    return {'schema': 1, 'n_samples': len(actual),
            'accuracy': accuracy,
            'balanced_accuracy': float(np.mean([row['recall'] for row in rows if row['support']])),
            'per_class': rows, 'role': 'descriptive_only; ordinary accuracy selects candidates'}


def _ordered_report_classes(actual, predicted, actual_rows, predicted_rows, families, custom_text):
    dtype = np.result_type(actual.dtype, predicted.dtype)
    if dtype.kind == 'f' and any(v.dtype.kind in 'iu' and
            np.iinfo(v.dtype).bits > np.finfo(dtype).nmant + 1 for v in (actual, predicted)):
        # The common float cannot represent every integer in the source dtype.
        dtype = object
    joined = np.concatenate((actual, predicted), dtype=dtype)
    if joined.dtype.kind == 'O' and families == {'number'}:
        exact = exact_numeric_operands(joined)
        if exact is not None:
            joined = exact
            actual, predicted = joined[:len(actual)], joined[len(actual):]
        else:
            # Concatenation into object storage boxes native integers as
            # Python ints, which can change a custom class ID's equality.
            # Compare the original operands before assigning any class codes.
            truth = actual_rows()
            guesses = truth if actual_rows is predicted_rows else predicted_rows()
            representatives, actual, predicted = _mixed_report_classes(truth, guesses)
            labels = _distinct_report_labels(
                representatives, list(map(_label_value, representatives)), 'numeric')
            return labels, np.arange(len(labels)), actual, predicted
    elif joined.dtype.kind == 'O' and (custom_text or not families <= {'text', 'bytes'}):
        # Object comparison against a native text array boxes its elements.
        # Use those represented scalar operands for both class membership and
        # the paired comparison, independently of their sorting methods.
        n = len(actual)
        representatives, truth, guesses = _mixed_report_classes(joined[:n], joined[n:])
        if not np.array_equal(truth == guesses, actual == predicted):
            raise ValueError('The paired comparisons do not agree with disjoint report classes.')
        labels = _distinct_report_labels(representatives, list(map(_label_value, representatives)), 'scalar')
        return labels, np.arange(len(labels)), truth, guesses
    labels = np.unique(joined)
    return labels, labels, actual, predicted


def selection_composition(diagnostics, y):
    """Compare training and selected class mixtures using recorded row counts.

    OvO diagnostics use the estimator's binary remapping: the first pair label
    maps to +1 and the second to -1. Both original and encoded labels are kept.
    Missing counts remain unavailable; absent classes count as zero only when
    the complete recorded selected counts agree with the recorded set size.
    """
    facts = diagnostics if isinstance(diagnostics, Mapping) else {}
    labels = comparison_labels(np.asarray(prepare_classification_target(y)))
    if labels.ndim != 1 or not labels.size:
        return {'available': False, 'reason': 'training labels unavailable'}
    if 'pairwise_estimators' in facts:
        pairs = facts['pairwise_estimators']
        if not isinstance(pairs, list):
            return {'available': False, 'reason': 'pair diagnostics unavailable'}
        result = []
        for row in pairs:
            pair = row.get('pair') if isinstance(row, Mapping) else None
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                result.append({'available': False, 'reason': 'pair labels unavailable'})
                continue
            first = _class_mask(labels, pair[0])
            included = first | _class_mask(labels, pair[1])
            pair_y = np.where(first[included], 1, -1)
            summary = selection_composition(row.get('diagnostics'), pair_y)
            summary.update(pair=list(pair), label_mapping=[
                {'encoded': 1, 'original': pair[0]}, {'encoded': -1, 'original': pair[1]}])
            result.append(summary)
        return {'pairwise': result}
    selected = facts.get('selected_rows')
    if not isinstance(selected, Mapping) or not isinstance(selected.get('class_counts'), list):
        return {'available': False, 'reason': 'selected class counts unavailable'}
    size = selected.get('size')
    if type(size) is not int or size < 0 or size > len(labels):
        return {'available': False, 'reason': 'selected size unavailable or invalid'}
    classes, counts = np.unique(labels, return_counts=True)
    recorded = selected['class_counts']
    if any(not isinstance(row, Mapping) or type(row.get('count')) is not int
           or row['count'] < 0 or 'label' not in row for row in recorded):
        return {'available': False, 'reason': 'selected class counts invalid'}
    selected_counts = []
    used = 0
    for label, count in zip(classes, counts):
        matches = [row['count'] for row in recorded if row['label'] == _label_value(label)]
        if len(matches) > 1:
            return {'available': False, 'reason': 'duplicate selected class labels'}
        selected_count = matches[0] if matches else 0
        if selected_count > count:
            return {'available': False, 'reason': 'selected count exceeds training count'}
        used += len(matches)
        selected_counts.append(selected_count)
    if used != len(recorded) or sum(selected_counts) != size:
        return {'available': False, 'reason': 'selected class counts do not cover the selected set'}
    return {'available': True, 'training_size': len(labels), 'selected_size': size,
            'selection_ratio_realized': size / len(labels),
            'classes': [{'label': _label_value(label), 'training_count': int(count),
                         'training_fraction': int(count) / len(labels),
                         'selected_count': retained,
                         'selected_fraction': retained / size if size else None,
                         'class_retention_fraction': retained / int(count)}
                        for label, count, retained in zip(classes, counts, selected_counts)],
            'interpretation': 'Observed selection composition; no class balancing or ratio adjustment is performed.'}


CHECK_FIELDS = ('native_refinement_trials', 'native_refinement_discarded',
                'native_refinement_acceptances', 'native_refinement_seconds',
                'compensated_residual_checks', 'compensated_residual_seconds',
                'native_residual_checks', 'native_residual_seconds',
                'adaptive_residual_probes', 'adaptive_residual_probe_errors',
                'adaptive_residual_probe_invalidations', 'adaptive_residual_probe_acceptances',
                'adaptive_native_trials_skipped', 'adaptive_residual_probe_fallbacks',
                'adaptive_residual_probe_reuses', 'adaptive_residual_history_resets')
CHECK_SUBTOTAL = 'refinement_and_compensated_seconds'


def _number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    try:
        return _label_value(value) if math.isfinite(value) and value >= 0 else None
    except (OverflowError, TypeError, ValueError):
        return None


def _learner(node, path, origin):
    node = node if isinstance(node, Mapping) else {}
    solver = node.get('solver_diagnostics', node.get('diagnostics', {}))
    linear = solver.get('linear_system_diagnostics', {}) if isinstance(solver, Mapping) else {}
    linear = linear if isinstance(linear, Mapping) else {}
    values = {field: _number(linear.get(field)) for field in CHECK_FIELDS}
    first, second = values['native_refinement_seconds'], values['compensated_residual_seconds']
    values[CHECK_SUBTOTAL] = first + second if first is not None and second is not None else None
    return {'learner': path, 'work_origin': origin, 'values': values}


def _learners(facts, path='model', origin='current_fit'):
    if not isinstance(facts, Mapping):
        return [_learner(None, path, origin)], True
    if 'pairwise_estimators' in facts:
        pairs = facts['pairwise_estimators']
        if not isinstance(pairs, list) or not pairs:
            return [], True
        rows, incomplete = [], False
        for index, pair in enumerate(pairs):
            pair = pair if isinstance(pair, Mapping) else {}
            pair_origin = 'historical_reference' if pair.get('work_origin') == 'recovered' else origin
            children, missing = _learners(pair.get('diagnostics'), f'{path}/pair-{index}', pair_origin)
            rows.extend(children)
            incomplete |= missing
        return rows, incomplete
    ensemble = any(name in facts for name in ('base_diagnostics_', 'subset_sizes', 'selected_rows', 'final_estimator'))
    if not ensemble:
        return [_learner(facts, path, origin)], False
    bases = facts.get('base_diagnostics_')
    bases = bases if isinstance(bases, list) else []
    sizes = facts.get('subset_sizes')
    expected = len(sizes) if isinstance(sizes, list) else len(bases)
    incomplete = not expected or len(bases) != expected or 'final_estimator' not in facts
    expected = max(expected, len(bases))
    base_origin = origin
    if origin == 'current_fit':
        flag, status = facts.get('cache_hit_'), facts.get('cache_status_')
        if flag is True and (status is None or status == 'hit'):
            base_origin = 'historical_reference'
        elif flag is not False or status == 'hit':
            base_origin = 'unknown_origin'
    rows = [_learner(bases[index] if index < len(bases) else None,
                     f'{path}/base-{index}', base_origin) for index in range(expected)]
    rows.append(_learner(facts.get('final_estimator'), f'{path}/final', origin))
    return rows, incomplete


def _totals(rows):
    result = {}
    for field in (*CHECK_FIELDS, CHECK_SUBTOTAL):
        known = [row['values'][field] for row in rows if row['values'][field] is not None]
        result[field] = {'sum': sum(known) if known else None,
                         'reported_learners': len(known), 'unknown_learners': len(rows) - len(known)}
    return result


def numerical_check_summary(diagnostics, *, historical=False):
    """Visit every base and final learner exactly once, retaining work origin.

    ``native_residual_seconds`` can overlap compensated residual time and is
    never added to the refinement-plus-compensated subtotal. The adaptive probe
    timer also overlaps compensated checks and is excluded from this summary.
    Historical values
    are references, possibly repeated across cache hits, not new or unique work.
    Missing counters/timers stay null and carry explicit coverage counts.
    """
    rows, incomplete = _learners(diagnostics, origin='historical_reference' if historical else 'current_fit')
    groups = {}
    for origin in ('current_fit', 'historical_reference', 'unknown_origin'):
        children = [row for row in rows if row['work_origin'] == origin]
        groups[origin] = {'learner_records': len(children), 'fields': _totals(children)}
    return {'schema': 1, 'learners': rows, 'learner_inventory_incomplete': incomplete,
            'by_origin': groups,
            'interpretation': 'Diagnostic counters are observed records. Missing values are unknown. Historical references may repeat cached fits. Timers are components of fitting, not additional wall time; native residual time is not added to compensated residual time.'}
