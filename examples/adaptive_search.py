"""Bounded, training-only adaptive grids with optional fixed-fold checkpoints.

Completed candidates are reused within one run. The original search retains its
estimator and numerical controls. Optional numerical confirmation uses a separate
iteration-cap context without replacing original scores or final-fit settings.
A plateau is a search stopping decision, not a certificate of optimal parameters.
"""
from dataclasses import asdict, dataclass
from copy import deepcopy
from contextlib import contextmanager, nullcontext
from fractions import Fraction
import hashlib
import math
import struct
import uuid
import warnings
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

import checkpoint_admission
import checkpoint_pipeline_cache
import numpy as np
from joblib import parallel_config
from planner_choices import GridChoiceReferences, fresh_planning, parameter_hash, positive_binary64
from sklearn.base import BaseEstimator, clone
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import ParameterGrid
from sklearn.utils import indexable
from sklearn.utils.validation import _num_samples, check_consistent_length
from threadpoolctl import threadpool_limits
from checkpoint_frozen import (FrozenCheckpointError, check_fitted_aliases, check_setter_routes,
                               publish_frozen_outputs, supplies_estimator)
from cv_checkpoint import (CheckpointError, CheckpointedCV, _Lease, _check_legacy_rng_fit, _check_pipeline_cache, _digest, _frozen_alias_identity,
                           _snapshot_inputs, _stable, check_parameter_transport, require_checkpoint_numpy,
                           validate_cv_seeds, validate_seed, validate_seed_parameters, check_selection_state,
                           _adaptive_selection_scope, diagnostics)

from search_support import (_io_path, _resolved_public_path, bare_parameters, checkpoint_feature_dtype_status,
                            checkpoint_data_fingerprint as data_fingerprint,
                            check_feature_order, feature_view, normalize_plain_frame, own_held_out_data,
                            pandas_feature_dtypes,
                            predict_adaptive_result,
                            exception_details, exception_message, parameter_snapshot,
                            NoFullyEligibleCandidateError, record_failure, write_failure_json,
                            write_json_atomic)
from tune_mnist import fully_valid_candidate_mask, ranked_valid_indices
from search_support import (copy_search_record, score_value, score_token, token_value, comparable_tokens, equal_score_tokens,
                            exact_accuracy_available)
from search_support import score_nonimproving, score_within_tolerance
from search_support import label_accuracy_score as accuracy_score
from ratio_refinement import (RatioRefinementConfig, next_ratio_stage,
                              validate_ratio_grid)
from numerical_confirmation import (NumericalConfirmationConfig, validate_confirmation,
                                    run_numerical_confirmation)
from work_reporting import (aggregate_work_summaries, summarize_cache_diagnostics)
from evaluation_reporting import (aggregate_eligibility, classification_report, ensemble_parameter_path,
                                  ensemble_sampling_seed, numerical_check_summary, refit_stationarity,
                                  sampling_seed_value, selection_composition)
from stage_reporting import (candidate_budget, grid_proposal, publish_report,
                             safe_report, warn_reporting_failure, workload_plan)
from near_coordinates import disclose
from phase_threads import (clone_risk_paths, configure_final_model,
                           clone_final_model as clone_ordinary_final_model,
                           _noncheckpoint_preflight_final_native_threads, _noncheckpoint_final_fit_threads,
                           final_fit_threads, final_thread_policy_sha256,
                           timed_model_phase, validate_timed_native_threads, preflight_final_native_threads)
from final_recovery import (assert_normal_final_allowed, clone_selected_final_model as clone_final_model, publish_final_handoff,
                            reserve_normal_scoring)


@dataclass(frozen=True)
class AdaptiveSearchConfig:
    regularization: str = 'lambd'
    prefix: str = 'ensemble__'
    max_expansions: int = 3
    max_candidates: int = 500
    top_k: int = 3
    plateau_rounds: int = 2
    improvement_tol: float = 0.0
    tie_tol: float = 1e-12
    refine: bool = True
    bracket_factor: float = 2.0
    stable_refinement_rounds: int = 2
    allow_boundary_plateau: bool = True

    def __post_init__(self):
        if self.regularization not in ('lambd', 'C') or not isinstance(self.prefix, str):
            raise ValueError('Use regularization lambd or C and a string prefix.')
        for name in ('max_expansions', 'max_candidates', 'top_k', 'plateau_rounds',
                     'stable_refinement_rounds'):
            value = getattr(self, name)
            minimum = 0 if name == 'max_expansions' else 1
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}.')
        for name in ('improvement_tol', 'tie_tol'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative.')
        if not isinstance(self.refine, (bool, np.bool_)):
            raise ValueError('refine must be boolean.')
        if not isinstance(self.allow_boundary_plateau, (bool, np.bool_)):
            raise ValueError('allow_boundary_plateau must be boolean.')
        if (isinstance(self.bracket_factor, (bool, np.bool_))
                or not isinstance(self.bracket_factor, Real)
                or not math.isfinite(self.bracket_factor) or self.bracket_factor <= 1):
            raise ValueError('bracket_factor must be finite and greater than one.')

    @property
    def axes(self):
        return (self.prefix + self.regularization, self.prefix + 'gamma')


def _materialize_grid(grid):
    if not isinstance(grid, dict):
        raise ValueError('The initial adaptive grid must be one parameter dictionary.')
    return {name: list(values) for name, values in grid.items()}


def _plain_choices(values):
    # Exact one-dimensional arrays with a builtin dtype expose the same
    # elements to structural inspection and ordinary iteration.
    return type(values) in (list, tuple, range) or (
        type(values) is np.ndarray and values.ndim == 1 and values.dtype.isbuiltin == 1)


def _normalize_initial_grid(result, config):
    # Let sklearn validate empty lists and unsupported grid shapes before work.
    ParameterGrid(result)
    for name in config.axes:
        if name not in result:
            raise ValueError(f'The initial grid must contain {name}.')
        choices = {}
        for value in result[name]:
            cls = type(value)
            dtype = np.generic.dtype.__get__(value) if isinstance(value, np.generic) else None
            if cls not in (int, float) and not (dtype is not None and cls is dtype.type and dtype.kind in 'iuf'):
                raise ValueError(f'{name} requires Python or NumPy integer or floating-point scalars.')
            coordinate = positive_binary64(value)
            previous = choices.setdefault(coordinate, value)
            if type(previous) is not cls:
                raise ValueError(f'{name} has multiple scalar types at coordinate {coordinate!r}. '
                                 'Use one type per coordinate or run the grids separately.')
        result[name] = [choices[key] for key in sorted(choices)]
    return result


def _supplied_coefficients(grid, axes):
    # Geometry uses binary64. At a supplied coordinate, every estimator
    # receives the original scalar, including when revisiting another slice.
    return {axis: {float(v): v for v in grid[axis]} for axis in axes}


def _bind_coefficients(parameters, supplied):
    for axis, choices in supplied.items():
        if axis in parameters:
            coordinate = float(parameters[axis])
            parameters[axis] = choices.get(coordinate, coordinate)
    return parameters


def _coefficient_types(grid, axes):
    # The NumPy scalar class can differ even when storage and pickle agree.
    return {axis: [type(v).__module__ + '.' + type(v).__qualname__ for v in grid[axis]]
            for axis in axes if any(type(v) is not float for v in grid[axis])}


def _initial_grid(grid, config):
    return _normalize_initial_grid(_materialize_grid(grid), config)


def _admit_initial_grid(pipeline, grid, settings):
    scores = checkpoint_admission.check_frozen_policy(pipeline, grid)
    checkpoint_admission.check_guarded_provenance(pipeline, settings, grid=grid)
    return scores


def _check_choice_hashes(name, choices, identities):
    if len(choices) < 2 or all(type(value) in (str, int, float, bool, bytes, type(None)) for value in choices):
        return
    by_hash = {}
    for choice, identity in zip(choices, identities):
        # A reducer can discard either constructor settings or fitted state.
        # Compare scientific identities only when the planner's keys collide.
        key = parameter_hash({name: choice})
        first = by_hash.setdefault(key, identity)
        if first is not identity and _stable(first) != _stable(identity):
            raise CheckpointError(f'Adaptive choices for {name!r} have different constructor settings or '
                                  'fitted states but the same joblib hash. Evaluate them in separate runs '
                                  'or use choices with distinct hashes.')


def _own_frozen_grid(pipeline, grid, *, seed_parameter=None):
    """Bind pretrained inputs before replay without expanding the candidate grid."""
    template = _snapshot_inputs(pipeline)
    owned = _snapshot_inputs(grid)
    if template is pipeline and owned is grid:
        for name, choices in grid.items():
            _check_choice_hashes(name, choices, choices)
        return pipeline, grid, grid
    owned = dict(owned)
    provenance = dict(owned)
    for name, values in owned.items():
        if name.rsplit('__', 1)[-1] == 'estimator':
            choices, identities = list(values), list(values)
            for i, raw in enumerate(grid[name]):
                if not isinstance(raw, BaseEstimator) or isinstance(raw, FrozenEstimator):
                    continue
                # Capture the original fitted graph before replacing nested
                # wrappers. Keep the choice bare so a trainable parent can fit it.
                try:
                    frozen = _snapshot_inputs(FrozenEstimator(raw))
                except CheckpointError:
                    # An ordinary estimator can be a valid choice. An actual
                    # frozen setter checks its new child before dispatching a fit.
                    continue
                choices[i], identities[i] = frozen.estimator, frozen
            owned[name], provenance[name] = choices, identities
        _check_choice_hashes(name, owned[name], provenance[name])
    try:
        # Expanded CV draws pass a seed through the same configured setter.
        # Qualify it before a completed adaptive run can return.
        routes = owned if seed_parameter is None else {**owned, seed_parameter: [0]}
        check_setter_routes(template, routes)
        check_fitted_aliases([template], *provenance.values(), replaced=tuple(grid.items()))
    except FrozenCheckpointError as exc:
        raise CheckpointError(str(exc)) from exc
    return template, owned, provenance


def _results(rows, n_folds):
    keys = ['mean_test_score', 'std_test_score', 'mean_fit_time', 'std_fit_time',
            'mean_score_time', 'std_score_time']
    keys += [f'split{fold}_test_score' for fold in range(n_folds)]
    results = {'params': [row['params'] for row in rows],
               'accuracy_evidence': [row.get('accuracy_evidence') for row in rows],
               **{key: np.asarray([row[key] for row in rows], dtype=float) for key in keys}}
    if any('stationarity' in row for row in rows):
        results['stationarity'] = [row.get('stationarity') for row in rows]
    return results


def _reported_ranks(results, ranked):
    """Assign competition ranks from the selection policy's ordered eligible indices."""
    ranks = np.full(len(results['params']), len(ranked) + 1, dtype=np.int32)
    exact = exact_accuracy_available(results)
    previous = None
    for position, index in enumerate(ranked, start=1):
        value = score_value(results, index, exact=exact)
        if value != previous:
            rank = position
            previous = value
        ranks[index] = rank
    return ranks


def _rounded_geometric_extension(ordered, side):
    """Round the capped geometric extension once, without logarithm loss."""
    edge = ordered[0] if side == 'low' else ordered[-1]
    exact_edge = Fraction(edge)
    if len(ordered) == 1:
        factor = Fraction(10)
    else:
        neighbor = Fraction(ordered[1] if side == 'low' else ordered[-2])
        factor = neighbor / exact_edge if side == 'low' else exact_edge / neighbor
        factor = min(factor, Fraction(10))
    exact_value = exact_edge / factor if side == 'low' else exact_edge * factor
    try:
        value = float(exact_value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value) or value <= 0 or not (value < edge if side == 'low' else value > edge):
        raise ValueError('Further boundary values are outside representable positive arithmetic.')
    return value


def _outside(values, side):
    ordered = sorted(values)
    edge = ordered[0] if side == 'low' else ordered[-1]
    if len(ordered) == 1:
        step = math.log(10.)
    elif side == 'low':
        step = math.log(ordered[1]) - math.log(edge)
    else:
        step = math.log(edge) - math.log(ordered[-2])
    # Sparse initial grids can have multi-decade gaps. Extend by at most one
    # decade so a coarse grid does not force an unnecessary extreme jump.
    step = min(step, math.log(10.))
    try:
        value = math.exp(math.log(edge) + (-step if side == 'low' else step))
    except OverflowError:
        value = math.inf
    if not math.isfinite(value) or value <= 0 or not (value < edge if side == 'low' else value > edge):
        # Nearby floats can have identical logarithms. Preserve every existing
        # successful coordinate; recover only a false arithmetic refusal using
        # the same geometric rule, rather than selecting an arbitrary neighbor.
        return _rounded_geometric_extension(ordered, side)
    return value


def _neighbors(value, values):
    value = float(value)
    ordered = sorted(values)
    position = ordered.index(value)
    result = [value]
    for adjacent in (position - 1, position + 1):
        if 0 <= adjacent < len(ordered):
            midpoint = _midpoint(value, ordered[adjacent])
            if midpoint is not None:
                result.append(midpoint)
    return sorted(set(result))


def _refinement_grid(results, fixed, config):
    parents, grids = set(), []
    first, second = config.axes
    for index in ranked_valid_indices(results):
        parameters = results['params'][int(index)]
        parent = (parameters[first], parameters[second])
        if parent in parents:
            continue
        parents.add(parent)
        # Coordinates from another conditional slice do not establish support.
        grids.append({**fixed,
                      first: _neighbors(parent[0], _conditional_values(results, parameters, first)),
                      second: _neighbors(parent[1], _conditional_values(results, parameters, second))})
        if len(parents) == config.top_k:
            break
    return grids


def _new_candidates(grids, seen, limit):
    """Return a complete new stage or None when its whole stage exceeds budget."""
    pending, keys = [], set()
    for parameters in ParameterGrid(grids):
        key = parameter_hash(parameters)
        if key in seen or key in keys:
            continue
        keys.add(key)
        pending.append(parameters)
        if len(pending) > limit:
            return None
    return pending


def _context(parameters, excluded):
    return {name: value for name, value in parameters.items() if name not in excluded}


def _conditional_values(results, anchor, axis):
    signature = parameter_hash(_context(anchor, (axis,)))
    index = results.get('_conditional_indexes', {}).get(axis)
    if index is not None:
        return index.get(signature, {})
    return {float(parameters[axis]): index
            for index, parameters in enumerate(results['params'])
            if parameter_hash(_context(parameters, (axis,))) == signature}


def _adjacent(value, values):
    value = float(value)
    lower = [point for point in values if point < value]
    upper = [point for point in values if point > value]
    return max(lower) if lower else None, min(upper) if upper else None


def _rounded_geometric_midpoint(lower, upper):
    """Round sqrt(lower * upper) to binary64 using exact comparisons.

    Positive finite float bit patterns are ordered like their values. At most
    63 bisections find the neighboring floats around the exact root without
    overflowing or underflowing the product. This is only a fallback when
    log/exp rounding loses an available interior coordinate.
    """
    target = Fraction(lower) * Fraction(upper)
    low = struct.unpack('>Q', struct.pack('>d', lower))[0]
    high = struct.unpack('>Q', struct.pack('>d', upper))[0]

    def value(bits):
        return struct.unpack('>d', struct.pack('>Q', bits))[0]

    while high - low > 1:
        middle = (low + high) // 2
        if Fraction(value(middle)) ** 2 <= target:
            low = middle
        else:
            high = middle
    below, above = value(low), value(high)
    threshold = ((Fraction(below) + Fraction(above)) / 2) ** 2
    if target < threshold or (target == threshold and low % 2 == 0):
        return below
    return above


def _midpoint(first, second):
    lower, upper = sorted((float(first), float(second)))
    value = math.exp((math.log(lower) + math.log(upper)) / 2.)
    if lower < value < upper:
        return value
    if not lower < math.nextafter(lower, upper) < upper:
        return None
    value = _rounded_geometric_midpoint(lower, upper)
    return value if lower < value < upper else None


def _policy_records(results):
    keys = sorted(name for name in results if name.startswith('split') and name.endswith('_test_score'))
    return {parameter_hash(parameters):
            (parameters, float(results['mean_test_score'][index]),
             tuple(float(results[name][index]) for name in keys),
             results.get('accuracy_evidence', [None] * len(results['params']))[index])
            for index, parameters in enumerate(results['params'])}


def _evidence(records, keys=None):
    keys = sorted(records) if keys is None else sorted(keys)
    return parameter_hash([(key, records.get(key)) for key in keys])


def _bracket(results, anchor, config):
    valid = fully_valid_candidate_mask(results)
    details = {}
    for axis in config.axes:
        conditional = _conditional_values(results, anchor, axis)
        lower, upper = _adjacent(anchor[axis], conditional)
        lower_valid = lower is not None and bool(valid[conditional[lower]])
        upper_valid = upper is not None and bool(valid[conditional[upper]])
        coordinate = float(anchor[axis])
        narrow = (lower_valid and upper_valid
                  and coordinate / lower <= config.bracket_factor * (1 + 1e-14)
                  and upper / coordinate <= config.bracket_factor * (1 + 1e-14))
        details[axis] = {'lower': lower, 'upper': upper, 'lower_valid': lower_valid,
                         'upper_valid': upper_valid, 'within_factor': bool(narrow)}
    return all(item['within_factor'] for item in details.values()), details


def _in_region(parameters, region, config):
    return (region is not None
            and parameter_hash(_context(parameters, config.axes)) == region['context']
            and all(lower <= float(parameters[axis]) <= upper
                    for axis, (lower, upper) in region['bounds'].items()))


def _slice_key(anchor, axis, side):
    return parameter_hash((axis, side, _context(anchor, (axis,))))


def _full_strip_certificates(results, anchors, records, stages, leader, best, config):
    """Check actual current slices against two completed outward grid levels.

    A new corner slice may have been evaluated together in the later full strip.
    Its scores are checked here, never inferred from another gamma or fraction.
    """
    valid = fully_valid_candidate_mask(results)
    leader_index = next(index for index, parameters in enumerate(results['params'])
                        if parameter_hash(parameters) == parameter_hash(leader))
    best_value = score_value(results, leader_index)
    best_token = score_token(results, leader_index)
    certificates = []
    for anchor in anchors:
        for axis in config.axes:
            conditional = _conditional_values(results, anchor, axis)
            for side in ('low', 'high'):
                levels = [(stage['label'], item) for stage in stages
                          if equal_score_tokens(best_token, stage.get('score_token'), best, stage['mean_score'])
                          and stage['leader_key'] == parameter_hash(leader)
                          for item in stage['levels'] if item['axis'] == axis and item['side'] == side]
                levels = levels[-config.plateau_rounds:]
                if (len(levels) < config.plateau_rounds or levels[-1][1]['to'] != float(anchor[axis])
                        or any(left[1]['to'] != right[1]['from'] for left, right in zip(levels, levels[1:]))):
                    continue
                start, end = levels[0][1]['from'], levels[-1][1]['to']
                required = {start, *(item['to'] for _, item in levels)}
                if not required.issubset(conditional):
                    continue
                points = sorted((value for value in conditional if min(start, end) <= value <= max(start, end)),
                                reverse=side == 'low')
                indices = [conditional[value] for value in points]
                means = [float(results['mean_test_score'][index]) for index in indices]
                values = [score_value(results, index) for index in indices]
                if (not all(valid[index] for index in indices)
                        or any(not score_nonimproving(after, before, config.improvement_tol)
                               for before, after in zip(values, values[1:]))
                        or any(not score_nonimproving(score, best_value, config.improvement_tol) for score in values)):
                    continue
                keys = [parameter_hash(results['params'][index]) for index in indices]
                certificates.append({'slice_key': _slice_key(anchor, axis, side), 'axis': axis, 'side': side,
                    'edge_key': parameter_hash(anchor), 'leader_key': parameter_hash(leader),
                    'conditional_parameters': _context(anchor, (axis,)), 'mean_score': best,
                    'completed_outward_rounds': len(levels), 'stage_labels': [label for label, _ in levels],
                    'coordinates': points, 'conditional_mean_scores': means,
                    'evidence_keys': keys, 'evidence': _evidence(records, keys),
                    'basis': 'full_strip_plateau: completed outward stages and valid nonimproving same-slice evidence'})
    return certificates


def _conditional_repairs(results, anchors, axes, config, certificates=()):
    """Resolve each winning slice; invalid attempts never become valid support."""
    valid = fully_valid_candidate_mask(results)
    issues, waivers = [], []
    for anchor in anchors:
        for axis in config.axes:
            conditional = _conditional_values(results, anchor, axis)
            neighbors = _adjacent(anchor[axis], conditional)
            global_neighbors = _adjacent(anchor[axis], axes[axis])
            for side, neighbor, global_neighbor in zip(('low', 'high'), neighbors, global_neighbors):
                if neighbor is not None and valid[conditional[neighbor]]:
                    continue
                if neighbor is not None:
                    point = _midpoint(anchor[axis], neighbor)
                    issue = 'invalid_conditional_neighbor'
                elif global_neighbor is not None:
                    point = global_neighbor
                    issue = 'missing_conditional_neighbor'
                else:
                    certificate = next((item for item in certificates
                                        if item['slice_key'] == _slice_key(anchor, axis, side)
                                        and item['edge_key'] == parameter_hash(anchor)), None)
                    if certificate is not None:
                        waivers.append(certificate)
                        continue
                    try:
                        point = _outside(conditional, side)
                    except ValueError:
                        point = None
                    issue = 'winning_boundary'
                candidate = None if point is None else {**anchor, axis: point}
                issues.append({'parameters': dict(anchor), 'axis': axis, 'side': side,
                               'issue': issue, 'representable': point is not None,
                               'candidate': candidate})
    return issues, waivers


def _copy_policy_state(state):
    """Retain array choices only in the fields that describe actual candidates."""
    if state is None:
        return {}
    pending = state.get('pending') or {}
    parameters = [state.get('best_parameters'), pending.get('candidates')]
    for issues in (state.get('boundary_issues', ()), pending.get('outward_probes', ())):
        for issue in issues:
            parameters.extend((issue.get('parameters'), issue.get('candidate')))
    parameters.extend(item.get('conditional_parameters') for item in state.get('boundary_plateau_evidence', ()))
    return copy_search_record(state, parameter_records=parameters)


def next_search_stage(results, initial_grid, config, state=None):
    """Pure, bounded training-only policy over completed candidate evidence.

    A pending stage earns credit only after all its candidates have records.
    Repairs at existing coordinates are finite and do not earn refinement credit.
    A documented empirical plateau may waive a remote outer edge only after
    repeated valid outward trials in exactly that conditional slice. It never
    waives the canonical winner's bilateral bracket or invalid/missing evidence.
    """
    grid = _initial_grid(initial_grid, config)
    supplied = _supplied_coefficients(grid, config.axes)
    # Build each conditional index once; a flat surface can have many ties.
    indexes = {axis: {} for axis in config.axes}
    for row, parameters in enumerate(results['params']):
        for axis in config.axes:
            signature = parameter_hash(_context(parameters, (axis,)))
            indexes[axis].setdefault(signature, {})[float(parameters[axis])] = row
    results = {**results, '_conditional_indexes': indexes}
    state = _copy_policy_state(state)
    if state.get('schema_version', 1) != 1:
        raise ValueError('Unsupported search policy state schema.')
    state['schema_version'] = 1
    identity = parameter_hash((asdict(config), grid, _coefficient_types(grid, config.axes)))
    if state.get('identity', identity) != identity:
        raise ValueError('Search policy state belongs to different settings or initial grid.')
    state.setdefault('identity', identity)
    state.setdefault('expansion_rounds', 0)
    state.setdefault('refinement_rounds', 0)
    state.setdefault('repair_rounds', 0)
    state.setdefault('stable_rounds', 0)
    state.setdefault('stalled_expansions', 0)
    state.setdefault('full_strip_stages', [])
    records = _policy_records(results)
    seen = set(records)
    ranked = ranked_valid_indices(results) if records else []
    best = None if not len(ranked) else float(results['mean_test_score'][ranked[0]])
    best_token = None if not len(ranked) else score_token(results, ranked[0])
    best_value = token_value(best_token, best)
    leader = None if not len(ranked) else results['params'][int(ranked[0])]
    valid_keys = {parameter_hash(results['params'][int(index)]) for index in ranked}

    def finish(reason, accepted=False):
        review = {'state': 'accepted' if accepted else 'needs_review',
                  'reasons': [] if accepted else [reason],
                  'stopping_reason': reason,
                  'plateau_is_optimality_certificate': False,
                  'plateau_observed': state['stalled_expansions'] >= config.plateau_rounds,
                  'final_refit_performed': False, 'held_out_scored': False}
        state['last_reason'] = reason
        return {'state': state, 'phase': None, 'candidates': [], 'review': review}

    pending = state.get('pending')
    if pending:
        for parameters in pending['candidates']:
            _bind_coefficients(parameters, supplied)
        missing = [p for p in pending['candidates'] if parameter_hash(p) not in seen]
        if missing:
            return {'state': state, 'phase': pending['label'], 'candidates': missing, 'review': None}
        unchanged = _evidence(records, pending['baseline_keys']) == pending['baseline_evidence']
        current, previous = comparable_tokens(best_token, pending.get('baseline_score_token'),
                                               best, pending['baseline_best'])
        same_score = current == previous
        local_evidence = [parameter_hash(p) for p in pending['candidates']
                          if _in_region(p, pending.get('region'), config)]
        steady = (unchanged and same_score and leader is not None
                  and _in_region(leader, pending.get('region'), config))
        if pending['kind'] == 'refinement':
            if steady and local_evidence and all(key in valid_keys for key in local_evidence):
                state['stable_rounds'] += 1
            else:
                state['stable_rounds'] = 0
                state.pop('stability_region', None)
        elif not (pending['kind'] == 'conditional_repair' and steady):
            state['stable_rounds'] = 0
            state.pop('stability_region', None)
        if pending['kind'] == 'expansion':
            all_valid = all(parameter_hash(p) in valid_keys for p in pending['candidates'])
            if unchanged and all_valid and score_nonimproving(current, previous, config.improvement_tol):
                state['stalled_expansions'] += 1
            else:
                state['stalled_expansions'] = 0
        elif not unchanged or not same_score:
            state['stalled_expansions'] = 0
        if not unchanged or not same_score:
            state['full_strip_stages'] = []
        elif pending['kind'] == 'expansion':
            state['full_strip_stages'].append({'label': pending['label'],
                'mean_score': best, 'score_token': best_token, 'leader_key': parameter_hash(leader),
                'levels': pending.get('outward_levels', [])})
        state['pending'] = None
    elif state.get('observed_evidence') not in (None, _evidence(records)):
        state['stable_rounds'] = 0
        state['stalled_expansions'] = 0
        state['full_strip_stages'] = []
        state.pop('stability_region', None)
    state['observed_evidence'] = _evidence(records)

    def schedule(grids, kind):
        grids = [grids] if isinstance(grids, dict) else grids
        grids = [{**proposal, **{axis: [choices.get(x, x) for x in map(float, proposal[axis])]
                                 for axis, choices in supplied.items()}} for proposal in grids]
        candidates = _new_candidates(grids, seen, config.max_candidates - len(records))

        def reported(answer):
            # Supplementary metadata never enters policy state or its identity.
            # Scheduled/pending answers retain their original replay contract;
            # their workload is reported separately just before dispatch.
            if answer['review'] is None:
                return answer
            def describe():
                proposal = grid_proposal(grids, seen, config.max_candidates - len(records), candidates)
                return {'proposal': proposal,
                        'budget': candidate_budget(config.max_candidates, len(records),
                                                   proposal['new_candidate_count'], False)}
            answer['proposal_report'] = {'kind': kind, 'decision': 'refused',
                'stopping_reason': answer['review']['stopping_reason'], **safe_report(describe)}
            return answer

        if candidates is None:
            return reported(finish('candidate_budget: the complete ' + kind + ' stage exceeds max_candidates'))
        if not candidates:
            return reported(finish('parameter_limit: no new representable point resolves ' + kind))
        if kind == 'expansion':
            if state['expansion_rounds'] >= config.max_expansions:
                return reported(finish('expansion_budget: a best or tied-best conditional boundary remains unresolved'))
            state['expansion_rounds'] += 1
            label = 'expansion-' + str(state['expansion_rounds'])
        elif kind == 'refinement':
            state['refinement_rounds'] += 1
            label = 'local' if state['refinement_rounds'] == 1 else 'local-' + str(state['refinement_rounds'])
        elif kind == 'coarse':
            label = 'coarse'
        else:
            state['repair_rounds'] += 1
            label = 'conditional-repair-' + str(state['repair_rounds'])
        state['pending'] = {'kind': kind, 'label': label, 'candidates': candidates,
                            'baseline_keys': sorted(records), 'baseline_evidence': _evidence(records),
                            'baseline_best': best, 'baseline_score_token': best_token,
                            'region': copy_search_record(state.get('stability_region')),
                            'outward_probes': [
                                copy_search_record(item, parameter_records=(item['parameters'], item['candidate']))
                                for item in state.get('boundary_issues', [])
                                if kind == 'expansion' and item['issue'] == 'winning_boundary'
                                and item['candidate'] is not None],
                            'outward_levels': []}
        if kind == 'expansion':
            for axis in config.axes:
                for side, select in (('low', min), ('high', max)):
                    probes = [item for item in state['pending']['outward_probes']
                              if item['axis'] == axis and item['side'] == side]
                    if probes:
                        state['pending']['outward_levels'].append({'axis': axis, 'side': side,
                            'from': select(float(p[axis]) for p in results['params']),
                            'to': select(float(item['candidate'][axis]) for item in probes)})
        state['last_reason'] = kind
        return reported({'state': state, 'phase': label, 'candidates': candidates, 'review': None})

    if not records:
        return schedule(grid, 'coarse')
    if not len(ranked):
        return finish('ineligible: no candidate has finite scores on every validation fold')
    axes = {axis: sorted({float(p[axis]) for p in results['params']}) for axis in config.axes}
    fixed = {name: values for name, values in grid.items() if name not in config.axes}
    tied = [results['params'][int(index)] for index in ranked
            if score_within_tolerance(best_value - score_value(results, index), config.tie_tol)]
    certificates = []
    if config.allow_boundary_plateau:
        certificates = _full_strip_certificates(results, tied, records, state['full_strip_stages'],
                                                leader, best, config)
    certificates = [item for item in certificates if item['edge_key'] != parameter_hash(leader)]
    issues, waivers = _conditional_repairs(results, tied, axes, config, certificates)
    for issue in issues:
        if issue['candidate'] is not None:
            _bind_coefficients(issue['candidate'], supplied)
    bracketed, bracket = _bracket(results, leader, config)
    state['winner_bracket'] = bracket
    state['winner_bracket_resolved'] = bracketed
    state['boundary_issues'] = issues
    state['boundary_plateau_evidence'] = waivers
    state['best_parameters'] = dict(leader)
    state['best_mean_score'] = best
    repair_only = bool(issues) and all(item['issue'] == 'missing_conditional_neighbor' for item in issues)
    if state.get('stability_region') is not None and not _in_region(leader, state['stability_region'], config):
        state['stable_rounds'] = 0
        state.pop('stability_region', None)
    if bracketed and (not issues or repair_only) and state.get('stability_region') is None:
        state['stability_region'] = {'context': parameter_hash(_context(leader, config.axes)),
                                     'bounds': {axis: [item['lower'], item['upper']]
                                                for axis, item in bracket.items()}}
    if issues:
        if not repair_only:
            state['stable_rounds'] = 0
            state.pop('stability_region', None)
        # Fill existing-coordinate gaps before extending either axis. Otherwise
        # new coordinates can continually create more missing cross-combinations.
        gaps = [item for item in issues if item['issue'] != 'winning_boundary']
        if gaps:
            repair_grids = [{**fixed, **{axis: [item['candidate'][axis]] for axis in config.axes}}
                            for item in gaps if item['candidate'] is not None]
            return schedule(repair_grids, 'conditional_repair')
        added = {axis: set() for axis in config.axes}
        for item in issues:
            if item['candidate'] is not None:
                added[item['axis']].add(float(item['candidate'][item['axis']]))
        first, second = config.axes
        expansion_grids = []
        if added[first]:
            expansion_grids.append({**fixed, first: sorted(added[first]),
                                    second: sorted(set(axes[second]) | added[second])})
        if added[second]:
            expansion_grids.append({**fixed, first: axes[first], second: sorted(added[second])})
        return schedule(expansion_grids, 'expansion')
    if not config.refine:
        reason = 'valid canonical conditional neighbors; refinement disabled'
        if waivers:
            reason += '; empirical boundary plateau (not an optimality certificate)'
        return finish(reason, accepted=True)
    if bracketed and state['stable_rounds'] >= config.stable_refinement_rounds:
        reason = 'valid conditional bracket and stable completed local rounds'
        if waivers:
            reason += '; empirical boundary plateau (not an optimality certificate)'
        return finish(reason, accepted=True)
    return schedule(_refinement_grid(results, fixed, config), 'refinement')


def _check_folds(folds, n_rows):
    materialized = []
    for train, validation in folds:
        pair = []
        for indices in (train, validation):
            indices = np.asarray(indices)
            if indices.ndim != 1 or indices.dtype.kind not in 'iu' or not len(indices):
                raise ValueError('CV folds must contain nonempty integer index vectors.')
            if np.any(indices < 0) or np.any(indices >= n_rows) or len(np.unique(indices)) != len(indices):
                raise ValueError('CV indices must be unique and inside the training set.')
            pair.append(indices.astype(np.int64, copy=True))
        if np.intersect1d(*pair).size:
            raise ValueError('CV training and validation rows must be disjoint.')
        materialized.append(tuple(pair))
    if len(materialized) < 2:
        raise ValueError('At least two fixed CV folds are required.')
    return materialized


def _sampling_protocol(estimator, grid, controlled_parameter, cv_seeds, refit_seed, explicit_refit_seed,
                       *, training_data, folds, stage_field='checkpoint'):
    """Describe the planned draws separately from the frozen row partitions."""
    _, terminal_path, _ = ensemble_parameter_path(estimator)
    parameter_path = [*terminal_path, 'random_state']
    parameter = '__'.join(parameter_path)
    initial_seed = ensemble_sampling_seed(estimator)
    controls_ensemble = (cv_seeds is not None and initial_seed is not None
                         and controlled_parameter.split('__') == parameter_path)
    if controls_ensemble:
        cv = {'policy': 'ordered_seeds', 'seeds': list(cv_seeds),
              'aggregation': 'mean_seeds_within_fold_then_mean_folds'}
        refit = {'policy': 'explicit_refit_seed' if explicit_refit_seed else 'original_estimator_seed',
                 'seed': refit_seed}
    else:
        # Single-draw searches may tune random_state or replace its containing
        # pipeline step. Completed stages record the effective value per candidate.
        # Compare components the way sklearn routes set_params. A step name
        # ending in an underscore can otherwise alias a different joined path.
        paths = [name.split('__') for name in grid]
        if any(path == parameter_path[:len(path)] or
               (path[-1] == 'steps' and path[:-1] == parameter_path[:len(path) - 1]) for path in paths):
            cv = {'policy': 'candidate_parameter', 'seeds_per_candidate': 1,
                  'stage_seed_field': stage_field + '.candidate_sampling_seeds'}
            if parameter_path in paths:
                cv['configured_seeds'] = [sampling_seed_value(value) for value in grid[parameter]]
            refit = {'policy': 'selected_candidate_seed'}
        else:
            cv = ({'policy': 'estimator_seed', 'seeds': [initial_seed]} if initial_seed is not None
                  else {'policy': 'unavailable'})
            refit = {'policy': cv['policy'], 'seed': initial_seed}
    if cv['policy'] == 'unavailable':
        parameter, parameter_path = None, None
    protocol = {'seed_parameter': parameter, 'terminal_seed_path': parameter_path, 'cv': cv, 'final_refit': refit,
                'training_data': training_data, 'folds': folds}
    if cv_seeds is not None and not controls_ensemble:
        protocol['other_seed_parameter'] = {
            'parameter': controlled_parameter, 'path': controlled_parameter.split('__'), 'cv_seeds': list(cv_seeds),
            'refit_seed': refit_seed, 'aggregation': 'mean_seeds_within_fold_then_mean_folds'}
    return protocol


def _refused_stage(proposal):
    detail = proposal.get('proposal_report') or {}
    counts = detail.get('proposal') or {}
    reason = proposal['review']['stopping_reason']
    if detail.get('decision') != 'refused':
        return None
    return {'stage': detail.get('kind'), 'reason': reason,
            'proposed_candidates': counts.get('new_candidate_count'),
            'proposed_candidates_lower_bound': counts.get('new_candidate_count_lower_bound'),
            'dispatched_evaluations': 0}


@contextmanager
def _adaptive_session(run_dir, session):
    """Claim the report directory before either mode starts writing to it."""
    output = _io_path(run_dir)

    def check_mode():
        checkpoints = (output / 'cv-checkpoints').exists()
        reports = (output / 'run.json').exists() or (output / 'status.json').exists()
        if session is None and (reports or checkpoints):
            raise FileExistsError(f'A fresh adaptive search requires a new run directory: {run_dir}')
        if session is not None and reports and not checkpoints:
            raise CheckpointError('This report directory has no adaptive CV checkpoint. Use a new run directory.')

    check_mode()
    with _Lease(output / 'adaptive.lock'):
        check_mode()
        with (session if session is not None else nullcontext()) as active:
            yield active


_CHECKPOINTING_UNSET = object()


@publish_frozen_outputs()
def run_adaptive_search(pipeline, grid, X_train, y_train, X_test, y_test, folds,
                        run_dir, *, config=None, jobs=1, error_policy='nan',
                        settings=None, verbose=0, resume=False,
                        reuse_equivalent_folds='auto', cv_seeds=None, refit_seed=None,
                        ratio_refinement=None, numerical_confirmation=None, final_native_threads=1,
                        pair_recovery=False, pair_recovery_max_bytes=None, checkpointing=_CHECKPOINTING_UNSET):
    """Evaluate only new candidates on fixed training folds, then refit once.

    The candidate/expansion budgets hold final fitting and held-out scoring if
    review remains unfinished. A documented same-slice empirical plateau may
    end outward checks at a tied edge; local bracketing and stability still
    apply. The default saved-fold mode requires NumPy 2.1 or later. On older
    NumPy, use ``checkpointing=False`` in a new directory for a fresh search.
    Explicit resume reuses only completed, verified candidate/fold fits
    under the same data, folds, parameters, policy and runtime identity.
    Checkpointing owns dense features and array targets. Each pandas feature
    frame uses its own common dtype and positional row index. Supported text
    column names retain their order as built-in strings; positional columns
    become an array. Supported frozen predictors use checkpoint-owned copies.
    Use checkpointing=True to choose these semantics explicitly. Omitting it
    on a new study warns for one public release if preparation changes a pandas
    feature dtype or cannot verify a physical column dtype in training or
    held-out data. The warning identifies each affected split and distinguishes
    confirmed changes from unverified dtypes. The following release will
    require an explicit choice for those studies, including new studies with
    pair recovery or equivalent-fold reuse. A verified resume retains its mode.
    With checkpointing=False, fresh training uses native estimator-facing
    inputs, including pandas column dtypes, row indices and training target
    containers. It normalizes supported text feature names, snapshots held-out
    labels for scoring, and uses ordinary scikit-learn clones. A custom step
    that mutates shared FrozenEstimator state must isolate its changes per fold.
    Choose fresh mode, for example, when a column selector routes integer and
    floating columns separately. Choose a mode explicitly for custom indexing
    even when all column dtypes are preserved.
    Fresh runs write stage reports and require a new directory for each search.
    Automatic equivalent-fold reuse shares completed results between
    supported selection ratios that retain exactly the same training rows.
    Explicit reuse_equivalent_folds=False disables this optimization.
    All candidate labels remain visible, and final fitting uses the selected
    original ratio on the complete training set.
    Optional cv_seeds repeat each candidate on the same folds with the specified
    sampling seeds. Scores are averaged across seeds within each fold, then
    across folds; every requested fit must be valid. Seeds are not ranked.
    The final refit uses refit_seed, or the pipeline's original integer seed.
    These options are recorded in the run identity and cannot change on resume.
    Optional pair_recovery restores completed binary pair models inside an
    unfinished multiclass CV fold. It requires the supported deterministic DWD
    pipeline without a base-stage cache. Equivalent-fold reuse preserves
    pair recovery; multi-seed CV is not supported together with it. The optional per-fold byte quota
    limits committed pair payloads and metadata, not transient memory. Final
    refitting is unaffected. Pair recovery is disabled by default.
    Optional ratio_refinement adds bounded joint local rounds after the original
    coefficient policy accepts. It shares the total candidate budget and never
    widens the initial grid. Unresolved follow-up work holds the final fit.
    Optional numerical_confirmation repeats a frozen ranked shortlist with a
    higher iteration cap in a separate CV context. A changed ranking or an
    invalid confirmation holds final fitting. Original scores, selection and
    final-fit settings are retained; stability does not certify convergence.
    An interrupted final refit restarts; it does not use pair-model persistence.
    final_native_threads accepts only 1. jobs controls CV. The final scope sets
    one job and one thread for loaded native pools. Receipts identify phases
    whose private worker settings prevent a comparable timing.
    Accepted selection and the configured final model are committed before
    fitting. A separate recover_final_fit attempt uses the same timing policy
    and verified CV evidence. Once held-out scoring is reserved,
    an incomplete scoring attempt is not automatically repeated.
    Use predict_adaptive_result(result, X) to apply the fitted run's held-out
    feature preparation to each new batch. result['model'] is the raw fitted
    pipeline. Completed checkpoint replay returns reports with model=None.
    """
    final_native_threads = validate_timed_native_threads(final_native_threads)
    invocation_started = perf_counter()
    invocation_id = uuid.uuid4().hex
    config = AdaptiveSearchConfig() if config is None else config
    if not isinstance(config, AdaptiveSearchConfig):
        raise TypeError('config must be AdaptiveSearchConfig.')
    if isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, Integral) or jobs < 1:
        raise ValueError('jobs must be a positive integer.')
    if error_policy not in ('nan', 'raise'):
        raise ValueError('error_policy must be nan or raise.')
    implicit_checkpointing = checkpointing is _CHECKPOINTING_UNSET
    if implicit_checkpointing:
        checkpointing = True
    elif not isinstance(checkpointing, (bool, np.bool_)):
        raise ValueError('checkpointing must be boolean.')
    checkpointing = bool(checkpointing)
    if checkpointing:
        require_checkpoint_numpy()
    if type(reuse_equivalent_folds) is str and reuse_equivalent_folds == 'auto':
        pass
    elif isinstance(reuse_equivalent_folds, (bool, np.bool_)):
        reuse_equivalent_folds = bool(reuse_equivalent_folds)
    else:
        raise ValueError('reuse_equivalent_folds must be boolean or auto.')
    if type(pair_recovery) is not bool:
        raise ValueError('pair_recovery must be boolean.')
    if not checkpointing:
        if resume or pair_recovery or reuse_equivalent_folds is True:
            raise ValueError('resume=True, pair_recovery=True and reuse_equivalent_folds=True require checkpointing=True.')
        reuse_equivalent_folds = False
    if pair_recovery_max_bytes is not None:
        if not pair_recovery:
            raise ValueError('pair_recovery_max_bytes requires pair_recovery.')
        if (isinstance(pair_recovery_max_bytes, (bool, np.bool_))
                or not isinstance(pair_recovery_max_bytes, Integral) or pair_recovery_max_bytes < 0):
            raise ValueError('pair_recovery_max_bytes must be a nonnegative integer or None.')
        pair_recovery_max_bytes = int(pair_recovery_max_bytes)
    if pair_recovery and cv_seeds is not None:
        raise ValueError('Pair recovery does not support multi-seed CV.')
    pair_options = ({'pair_recovery': True, 'pair_recovery_max_bytes': pair_recovery_max_bytes}
                    if pair_recovery else {})
    if checkpointing and (type(grid) is not dict or any(
            type(name) is not str or not _plain_choices(values)
            for name, values in grid.items())):
        # Inspect visible frozen inputs before calling a supplied iterator,
        # mapping hook, or key's hash. It can yield different choices.
        _admit_initial_grid(pipeline, grid, settings)
    grid = _materialize_grid(grid)
    # Bind the choices we will actually use, before numeric conversions,
    # parameter hooks, or replay of a completed selection.
    named_scores = _admit_initial_grid(pipeline, grid, settings) if checkpointing else None
    grid = _normalize_initial_grid(grid, config)
    declared_grid = grid
    original_pipeline = pipeline
    identity_grid = grid
    if checkpointing:
        check_parameter_transport((pipeline, grid))
        pipeline, grid, identity_grid = _own_frozen_grid(pipeline, grid, seed_parameter=(
            config.prefix + 'random_state' if cv_seeds is not None else None))
        named_scores = {**(named_scores or {}), **checkpoint_admission.declared_score_rules(pipeline, grid)}
    ratio_bounds = None
    if ratio_refinement is not None:
        if not isinstance(ratio_refinement, RatioRefinementConfig):
            raise TypeError('ratio_refinement must be RatioRefinementConfig or None.')
        if not config.refine:
            raise ValueError('Ratio refinement requires coefficient refinement.')
        ratio_bounds = validate_ratio_grid(grid, config, ratio_refinement)
    confirmation_profile = None
    if numerical_confirmation is not None:
        if not isinstance(numerical_confirmation, NumericalConfirmationConfig):
            raise TypeError('numerical_confirmation must be NumericalConfirmationConfig or None.')
        confirmation_profile = validate_confirmation(
            pipeline, grid, config, numerical_confirmation)
    cv_seeds = validate_cv_seeds(cv_seeds)
    explicit_refit_seed = refit_seed is not None
    seed_parameter = None
    if cv_seeds is None:
        if refit_seed is not None:
            raise ValueError('refit_seed requires cv_seeds.')
    else:
        seed_parameter = config.prefix + 'random_state'
        parameters = pipeline.get_params(deep=True)
        if seed_parameter not in parameters:
            raise ValueError(f'The pipeline must expose {seed_parameter} for multi-seed CV.')
        original_seed = validate_seed(parameters[seed_parameter], name=seed_parameter)
        refit_seed = original_seed if refit_seed is None else validate_seed(refit_seed, name='refit_seed')
        validate_seed_parameters(grid, seed_parameter)
    run_dir = _resolved_public_path(run_dir)
    failure_dir = _io_path(run_dir / 'failures')
    if not failure_dir.is_dir():
        raise ValueError('Create a fresh run directory with new_run_directory first.')
    if not checkpointing:
        # Match GridSearchCV's estimator-facing containers in both CV and refit.
        X_train, y_train = indexable(X_train, y_train)
        check_consistent_length(X_test, y_test)
    folds = _check_folds(folds, len(X_train) if checkpointing else _num_samples(y_train))
    if not checkpointing:
        native_preflight = _noncheckpoint_preflight_final_native_threads(final_native_threads, pipeline)
    elif not resume:
        preflight_final_native_threads(final_native_threads, pipeline)
    if not checkpointing:
        X_train = normalize_plain_frame(X_train, to_workers=jobs > 1)
    # A resume without an existing, matching identity is rejected by CheckpointedCV.
    check_implicit_dtypes = implicit_checkpointing and not resume
    if check_implicit_dtypes:
        # Either frame can project through application code that mutates its
        # own columns or another reference to the training or held-out frame.
        train_dtypes = pandas_feature_dtypes(X_train)
        test_dtypes = train_dtypes if X_test is X_train else pandas_feature_dtypes(X_test)
    X_test, y_test = own_held_out_data(X_test, y_test, checkpointing=checkpointing)
    identity = {}
    metadata = {'schema_version': 1, 'policy': asdict(config), 'initial_grid': grid,
                'data': identity, 'folds': [{'train': t, 'validation': v} for t, v in folds],
                'settings': {'jobs': jobs, 'native_threads': 1, 'scoring': 'accuracy',
                             'final_native_threads': final_native_threads, 'held_out_native_threads': 1,
                             'error_policy': error_policy, 'parameters': (parameter_snapshot(pipeline) if checkpointing
                                                                         else safe_report(lambda: parameter_snapshot(pipeline))),
                             'user': {} if settings is None else settings}}
    references = GridChoiceReferences(grid, config.axes, scientific_key=(
        (lambda value: _digest(_stable(value))) if checkpointing else None))
    if coefficient_types := _coefficient_types(grid, config.axes):
        metadata['initial_coefficient_types'] = coefficient_types
    if references.choices:
        metadata['initial_grid_choice_types'] = references.types(declared_grid)
    if checkpointing:
        metadata.update({
                'workflow_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'planner_choices_sha256': hashlib.sha256(Path(__file__).with_name('planner_choices.py').read_bytes()).hexdigest(),
                'frozen_admission_sha256': hashlib.sha256(Path(checkpoint_admission.__file__).read_bytes()).hexdigest(),
                'preprocessing_sha256': hashlib.sha256(Path(__file__).with_name('mnist_preprocessing.py').read_bytes()).hexdigest(),
                'reporting_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                     for name in ('evaluation_reporting.py', 'work_reporting.py')},
                'final_thread_policy_sha256': final_thread_policy_sha256(),
                'final_recovery_sha256': hashlib.sha256(Path(__file__).with_name('final_recovery.py').read_bytes()).hexdigest()})
    else:
        metadata['settings']['checkpointing'] = False
    if named_scores:
        # A nested scoring rule may be introduced only by the outer grid. A
        # completed adaptive replay returns before fitting its candidates.
        metadata['named_scores'] = named_scores
    if identity_grid is not grid and (aliases := _frozen_alias_identity((pipeline, grid))):
        metadata['frozen_alias_paths'] = aliases
        # An inner search can change a wrapper shared with a grid choice even
        # when no outer key names the wrapper's estimator. A per-choice joblib
        # hash omits that relationship to the template or another dimension.
        for name, choices in grid.items():
            seen_choices = {}
            others = {key: values for key, values in grid.items() if key != name}
            for choice in choices:
                if not supplies_estimator(choice):
                    continue
                first = seen_choices.setdefault(parameter_hash({name: choice}), choice)
                if first is not choice and (_frozen_alias_identity((pipeline, others, first))
                                            != _frozen_alias_identity((pipeline, others, choice))):
                    raise CheckpointError(f'Adaptive search cannot distinguish shared frozen wrappers '
                                          f'for {name!r}. Use distinct grid choices or separate runs.')
    original_risks = clone_risk_paths(original_pipeline)
    if original_risks:
        metadata['settings']['clone_risk_paths'] = original_risks
    if reuse_equivalent_folds:
        metadata['settings']['reuse_equivalent_folds'] = reuse_equivalent_folds
    if pair_recovery:
        metadata['settings']['pair_recovery'] = {'enabled': True, 'max_bytes': pair_recovery_max_bytes,
                                                'scope': 'unfinished_cv_folds'}
    if cv_seeds is not None:
        metadata['settings']['sampling'] = {
            'cv_seeds': list(cv_seeds), 'seed_parameter': seed_parameter,
            'refit_seed': refit_seed, 'aggregation': 'mean_seeds_within_fold_then_mean_folds'}
    if ratio_refinement is not None:
        metadata['ratio_refinement'] = {
            'config': asdict(ratio_refinement), 'bounds': list(ratio_bounds),
            'policy_sha256': hashlib.sha256(Path(__file__).with_name('ratio_refinement.py').read_bytes()).hexdigest()}
    if numerical_confirmation is not None:
        metadata['numerical_confirmation'] = {
            'config': asdict(numerical_confirmation), 'profile': confirmation_profile,
            'policy_sha256': hashlib.sha256(Path(__file__).with_name('numerical_confirmation.py').read_bytes()).hexdigest()}
    def planning_choices():
        return nullcontext() if checkpointing else fresh_planning(grid, config.axes)

    rows, stages = [], []
    accumulated = _results(rows, len(folds))
    ranked = []
    searches = {}
    policy_state = {}
    ratio_policy_state = {}
    final_runtime = None
    phase = 'coarse_cv'
    last_search = None
    review = None

    work_stages = []
    confirmation_work = {'state': 'not_requested' if numerical_confirmation is None else 'not_started',
                         'wall_seconds': 0.0, 'work_summary': None}
    refit_work = {'state': 'not_started', 'attempted': False, 'wall_seconds': 0.0}
    scoring_work = {'state': 'not_started', 'attempted': False, 'wall_seconds': 0.0}
    active_work = None
    historical_work = None
    refused_stage = None
    original_finished = False
    selected_index = None
    confirmation_eligibility = None

    def eligibility_snapshot(state, reason):
        # The adaptive proposal excludes every previously admitted parameter
        # identity. Rebuilding stages on resume therefore counts each once.
        finished = [stage for stage in work_stages if stage.get('eligibility') is not None]
        original = aggregate_eligibility(stage['eligibility'] for stage in finished)
        missing = [stage['name'] for stage in work_stages if stage.get('eligibility') is None]
        original.update(coverage='complete', completed_stages=[stage['name'] for stage in finished],
                        stages_without_counts=missing, refused_stage=refused_stage, incomplete_stage=None)
        if refused_stage is not None:
            original['coverage'] = 'refused_before_dispatch'
        if missing or not original_finished:
            original['coverage'] = 'completed_stages_only'
        child = aggregate_eligibility([confirmation_eligibility] if confirmation_eligibility is not None else [])
        child.update(state=confirmation_work['state'], coverage=confirmation_work['state'],
                     profile=confirmation_profile, incomplete_stage=None)
        if confirmation_eligibility is not None:
            child['coverage'] = 'complete'
        elif confirmation_work['state'] in ('stable', 'needs_review'):
            child['coverage'] = ('not_dispatched' if confirmation_work.get('candidate_count', 0) < 2
                                 else 'completed_stages_only')
        if active_work is not None and active_work['kind'] in ('original_search', 'numerical_confirmation'):
            scope = original if active_work['kind'] == 'original_search' else child
            scope.update(coverage='completed_stages_only', incomplete_stage={
                'stage': active_work['name'], 'planned_candidates': active_work['planned_candidates'],
                'planned_evaluations': active_work['planned_candidates'] * len(folds) * (len(cv_seeds) if cv_seeds else 1),
                'committed_evaluations': None})
            if scope is child:
                child['state'] = state
        return {'schema': 1, 'state': state, 'phase': phase, 'stopping_reason': reason,
                'best_candidate_index': int(ranked[0]) if len(ranked) else None,
                'selected_candidate_index': selected_index, 'sampling': sampling,
                'original_search': original, 'numerical_confirmation': child,
                'interpretation': ('Totals cover completed logical stages. A candidate is excluded once if any '
                                   'required fold or seed is ineligible. Candidate causes can overlap. '
                                   'Each logical evaluation contributes once, including reuse and replay.')}

    def publish_eligibility(summary):
        path = run_dir / 'eligibility-summary.json'
        publish_report(path, lambda: summary)
        try:
            protocol = summary.get('sampling', {})
            if 'cv' in protocol:
                cv, final = protocol['cv'], protocol['final_refit']
                print(f"Sampling on {len(protocol['folds'])} fixed folds: CV {cv.get('seeds', cv['policy'])}, "
                      f"final refit {final.get('seed', final['policy'])} ({final['policy']}).", flush=True)
                other = protocol.get('other_seed_parameter')
                if other is not None:
                    print(f"Repeated CV varies {other['parameter']} over {other['cv_seeds']}, "
                          f"with refit value {other['refit_seed']}.", flush=True)
            for scope in ('original_search', 'numerical_confirmation'):
                counts = summary.get(scope)
                if counts is None or counts['coverage'] in ('not_requested', 'not_started'):
                    continue
                c, e = counts['candidates'], counts['evaluations']
                print(f"{scope} eligibility ({counts['coverage']}): {c['excluded']}/{c['evaluated']} "
                      f"candidates excluded, {e['ineligible']}/{e['committed']} fold/seed evaluations "
                      f"ineligible. Report: {path}", flush=True)
        except Exception as error:
            warn_reporting_failure(error)

    def publish_failure_eligibility(state, reason):
        # A primary exception is already unwinding. Even a reporting error's
        # __str__ or warning sink can raise KeyboardInterrupt or SystemExit.
        try:
            publish_eligibility(safe_report(lambda: eligibility_snapshot(state, reason)))
        except BaseException:
            pass

    def work_snapshot(state, *, snapshot_point='before_summary_publication'):
        now = perf_counter()
        incomplete = None
        confirmation = deepcopy(confirmation_work)
        refit, scoring = deepcopy(refit_work), deepcopy(scoring_work)
        if active_work is not None:
            kind = active_work['kind']
            if kind in ('original_search', 'numerical_confirmation'):
                incomplete = {key: value for key, value in active_work.items() if key != 'started'}
                incomplete['elapsed_seconds'] = now - active_work['started']
                incomplete['unmeasured_evaluations'] = True
                if kind == 'numerical_confirmation':
                    confirmation.update(state=state, wall_seconds=incomplete['elapsed_seconds'])
            elif kind in ('final_refit', 'held_out_scoring'):
                target = refit if kind == 'final_refit' else scoring
                start = active_work['started']
                target.update(state=state, wall_seconds=None if start is None else now - start)
        known = [stage['work_summary'] for stage in work_stages if stage['work_summary'] is not None]
        missing = [stage['name'] for stage in work_stages if stage['work_summary'] is None]
        original = aggregate_work_summaries(known)
        if confirmation['work_summary'] is not None:
            known.append(confirmation['work_summary'])
        elif confirmation['state'] in ('stable', 'needs_review') and confirmation.get('candidate_count', 0) >= 2:
            missing.append('numerical_confirmation')
        return {
            'schema': 1, 'scope': 'current_invocation', 'state': state,
            'invocation_id': invocation_id, 'elapsed_seconds': now - invocation_started,
            'snapshot_point': snapshot_point,
            'elapsed_boundary': 'run_adaptive_search entry through this snapshot; excludes subsequent summary publication and context teardown, and excludes caller data loading',
            'coverage': 'completed_stages_only' if incomplete is not None or missing else 'complete',
            'incomplete_phase': incomplete, 'stages_without_work_details': missing,
            'original_search': {'stages': deepcopy(work_stages), 'work_summary': original},
            'numerical_confirmation': confirmation, 'cv_totals': aggregate_work_summaries(known),
            'final_refit': refit, 'held_out_scoring': scoring,
            'historical_completion_summary_available': historical_work is not None,
            'interpretation': 'Worker durations are summed elapsed work, not CPU or wall time. Historical receipt times are not current fitting. Incomplete-stage work and cumulative elapsed time across interruptions are not inferred.'}

    def unavailable_report(error, *, message_errors=Exception):
        message = exception_message(error, catch=message_errors)
        try:
            warnings.warn('Could not publish the work summary: ' + message, RuntimeWarning)
        except Exception:
            pass
        return {'reporting_error': message, 'coverage': 'unavailable'}

    def safe_work_snapshot(state, *, message_errors=Exception, **kwargs):
        # Reporting cannot turn a successful fit into a failure or hide the
        # original exception, including before the authoritative commit.
        try:
            return work_snapshot(state, **kwargs)
        except Exception as error:
            return {'schema': 1, 'scope': 'current_invocation', 'state': state,
                    **unavailable_report(error, message_errors=message_errors)}

    def publish_work(state, *, message_errors=Exception):
        summary = safe_work_snapshot(state, message_errors=message_errors)
        try:
            write_json_atomic(run_dir / 'work-summary.json', summary, replace=True)
        except Exception as error:
            unavailable_report(error, message_errors=message_errors)
        return summary

    def near_coordinates(candidates):
        axes = config.axes + ((config.prefix + 'sv_selection_ratio',) if ratio_refinement is not None else ())
        with planning_choices():
            return disclose(candidates, axes, previous=[row['params'] for row in rows])

    def evaluate(label, candidates, proposal_report=None):
        nonlocal phase, last_search, active_work, accumulated, ranked, original_finished
        phase = label + '_cv'
        active_work = {'kind': 'original_search', 'name': label, 'started': perf_counter(),
                       'planned_candidates': len(candidates)}
        write_json_atomic(run_dir / 'status.json', {
            'state': 'running', 'phase': phase, 'new_candidates': len(candidates),
            'completed_candidates': len(rows)}, replace=True)
        seed_note = '' if cv_seeds is None else f' and {len(cv_seeds)} sampling seeds'
        print(f'{label}: checking {len(candidates)} candidates on {len(folds)} fixed folds{seed_note}.', flush=True)
        publish_report(run_dir / (label + '-plan.json'), lambda: {
            'schema': 1, 'scope': 'original_search_stage', 'stage': label,
            'budget': candidate_budget(config.max_candidates, len(rows), len(candidates), True),
            'proposal_report': proposal_report,
            'near_coordinates': safe_report(lambda: near_coordinates(candidates)),
            'workload_plan': workload_plan(template, candidates, target, folds,
                seeds=cv_seeds, checkpointing=checkpointing,
                reuse={'completed_fold_receipts': resume,
                                      'equivalent_folds': reuse_equivalent_folds,
                                      'completed_pairs': pair_recovery}),
        }, announce=True)
        started = perf_counter()
        active_work['started'] = started
        if checkpointing:
            candidate_grid = [{name: [value] for name, value in parameters.items()}
                              for parameters in candidates]
            search = checkpoint.search(candidate_grid, stage=label)
            check_selection_state()
            summary = search.checkpoint_summary_
        else:
            from fresh_cv import fresh_stage_search
            search = fresh_stage_search(template, candidates, training, target, folds,
                                        jobs=jobs, error_policy=error_policy, cv_seeds=cv_seeds,
                                        seed_parameter=seed_parameter, failure_dir=failure_dir)
            summary = search.stage_summary_
        elapsed = perf_counter() - started
        work_stages.append({'name': label, 'wall_seconds': elapsed,
                            'eligibility': summary.get('eligibility'),
                            'work_summary': deepcopy(summary.get('work_summary'))})
        active_work = None
        current = search.cv_results_
        keys = [key for key in _results([], len(folds)) if key not in ('params', 'accuracy_evidence')]
        for index, parameters in enumerate(current['params']):
            bare = bare_parameters(parameters)
            rows.append({'params': bare, 'stage': label, 'stage_index': index,
                         'accuracy_evidence': deepcopy(current.get('accuracy_evidence', [None] * len(current['params']))[index]),
                         **{key: float(current[key][index]) for key in keys}})
            if 'stationarity' in current:
                rows[-1]['stationarity'] = current['stationarity'][index]
        stage = {'name': label, 'new_candidates': len(candidates),
                 'total_candidates': len(rows), 'wall_seconds': elapsed,
                 'parameters': candidates, stage_field: summary}
        if references.choices:
            stage['grid_choice_indices'] = [references.indices(p) for p in candidates]
        stages.append(stage)
        write_json_atomic(run_dir / (label + '-cv.json'), {
            **stage, 'cv_results': {**current, 'params': [bare_parameters(p) for p in current['params']]},
            'fully_valid': fully_valid_candidate_mask(current)}, replace=resume)
        accumulated = _results(rows, len(folds))
        ranked = ranked_valid_indices(accumulated)
        if 'stationarity' in accumulated:
            accumulated['rank_test_score'] = _reported_ranks(accumulated, ranked)
        write_json_atomic(run_dir / 'accumulated-cv.json', {
            'cv_results': accumulated, 'stages': stages}, replace=True)
        last_search = search
        searches[label] = search
        if not len(ranked):
            original_finished = True
            raise NoFullyEligibleCandidateError('No candidate has finite scores on every validation fold.')
        print(f'{label}: best accumulated CV accuracy {rows[int(ranked[0])]["mean_test_score"]:.6f}; '
              f'{elapsed:.3f} seconds.', flush=True)

    def execute():
        nonlocal phase, policy_state, ratio_policy_state, review, active_work, historical_work, final_runtime
        nonlocal refused_stage, selected_index, confirmation_eligibility, original_finished
        if resume:
            phase = 'final_thread_preflight'
            preflight_final_native_threads(final_native_threads, pipeline,
                                           frozen_runtime=checkpoint.runtime)
            phase = 'coarse_cv'
        with parallel_config(backend='loky', inner_max_num_threads=1), threadpool_limits(limits=1):
            while review is None:
                results = _results(rows, len(folds))
                if checkpointing:
                    check_selection_state()
                with planning_choices():
                    proposal = next_search_stage(results, grid, config, policy_state)
                policy_state = proposal['state']
                review = proposal['review']
                if review is None:
                    evaluate(proposal['phase'], proposal['candidates'], proposal.get('proposal_report'))
                elif review['state'] != 'accepted':
                    refused_stage = _refused_stage(proposal)
                    publish_report(run_dir / 'coefficient-refused-stage.json', lambda: {
                        'schema': 1, 'scope': 'refused_coefficient_stage',
                        'decision': review['state'], 'stopping_reason': review['stopping_reason'],
                        'budget': (proposal.get('proposal_report') or {}).get('budget')
                                  or candidate_budget(config.max_candidates, len(rows), None, False),
                        'proposal_report': proposal.get('proposal_report'), 'refused_stage_fits_dispatched': 0,
                    }, announce=True)

            with planning_choices():
                coefficient_review = copy_search_record(review)
            ratio_started = ratio_refinement is not None and review['state'] == 'accepted'
            if ratio_started:
                while True:
                    if checkpointing:
                        check_selection_state()
                    with planning_choices():
                        proposal = next_ratio_stage(_results(rows, len(folds)), grid, config,
                                                    ratio_refinement, ratio_policy_state)
                    ratio_policy_state = proposal['state']
                    review = proposal['review']
                    if review is not None:
                        if review['state'] != 'accepted':
                            refused_stage = _refused_stage(proposal)
                            publish_report(run_dir / 'ratio-refused-stage.json', lambda: {
                                'schema': 1, 'scope': 'refused_ratio_stage',
                                'decision': review['state'], 'stopping_reason': review['stopping_reason'],
                                'budget': (proposal.get('proposal_report') or {}).get('budget')
                                          or candidate_budget(config.max_candidates, len(rows), None, False),
                                'proposal_report': proposal.get('proposal_report'), 'refused_stage_fits_dispatched': 0,
                            }, announce=True)
                        break
                    evaluate(proposal['phase'], proposal['candidates'], proposal.get('proposal_report'))

            original_finished = True
            results = accumulated
            if checkpointing:
                check_selection_state()
            index = int(ranked[0]) if len(ranked) else None
            selection = None if index is None else {
                'candidate_index': index, 'parameters': rows[index]['params'],
                'source_stage': rows[index]['stage'],
                'mean_cv_accuracy': rows[index]['mean_test_score']}
            if selection is not None and references.choices:
                selection['grid_choice_indices'] = references.indices(selection['parameters'])
            if selection is not None and 'stationarity' in results:
                ties = [int(i) for i in ranked if results['rank_test_score'][i] == 1]
                selection['tied_best_candidate_indices'] = ties
                print(f'Best CV candidate {index}; tied best indices {ties}. '
                      f'Per-candidate scores and stationarity: {run_dir / "accumulated-cv.json"}', flush=True)
            if selection is not None and cv_seeds is not None:
                selection.update(cv_seeds=list(cv_seeds), seed_parameter=seed_parameter,
                                 refit_seed=refit_seed)
            boundary_evidence = (policy_state.get('boundary_issues', [])
                                 + policy_state.get('boundary_plateau_evidence', []))
            review.update({'evaluated_candidates': len(rows),
                           'expansion_rounds': policy_state.get('expansion_rounds', 0),
                           'refinement_completed': policy_state.get('refinement_rounds', 0) > 0,
                           'refinement_rounds': policy_state.get('refinement_rounds', 0),
                           'stable_refinement_rounds': policy_state.get('stable_rounds', 0),
                           'winner_bracket': policy_state.get('winner_bracket'),
                           'boundary_plateau_evidence': policy_state.get('boundary_plateau_evidence', []),
                           'boundary_directions': sorted({(item['axis'], item['side'])
                                                          for item in boundary_evidence})})
            ratio_payload = {}
            if ratio_refinement is not None:
                review['coefficient_search'] = {'review': coefficient_review,
                                               'winner_bracket': policy_state.get('winner_bracket'),
                                               'boundary_plateau_evidence': policy_state.get('boundary_plateau_evidence', [])}
                review['ratio_refinement'] = {
                    'config': asdict(ratio_refinement), 'bounds': list(ratio_bounds),
                    'started': ratio_started, 'completed_rounds': ratio_policy_state.get('rounds', 0),
                    'stable_rounds': ratio_policy_state.get('stable_rounds', 0)}
                if ratio_started:
                    if 'best_candidate_index' in ratio_policy_state:
                        # The resumable ratio state has a JSON display of the
                        # leader. Return the corresponding scientific CV row.
                        ratio_index = ratio_policy_state['best_candidate_index']
                        ratio_policy_state['best_parameters'] = dict(results['params'][ratio_index])
                    # The earlier coefficient bracket describes its old winner.
                    # Report the follow-up winner's actual conditional evidence.
                    review['winner_bracket'] = ratio_policy_state.get('winner_bracket')
                    review['boundary_directions'] = sorted({(item['axis'], item['side'])
                        for item in ratio_policy_state.get('boundary_directions', [])})
                    review['boundary_plateau_evidence'] = []
                ratio_payload = {'ratio_policy_state': ratio_policy_state}
                write_json_atomic(run_dir / 'ratio-refinement.json', {
                    **review['ratio_refinement'], 'state': ratio_policy_state,
                    'review_state': review['state'], 'stopping_reason': review['stopping_reason']}, replace=resume)
            confirmation_payload = {}
            if numerical_confirmation is not None:
                with planning_choices():
                    search_review = copy_search_record(review)
                if review['state'] == 'accepted':
                    phase = 'numerical_confirmation_cv'
                    write_json_atomic(run_dir / 'status.json', {
                        'state': 'running', 'phase': phase,
                        'max_confirmation_candidates': numerical_confirmation.top_k,
                        'confirmation_max_iter': numerical_confirmation.max_iter}, replace=True)
                    active_work = {'kind': 'numerical_confirmation', 'name': 'numerical_confirmation',
                                   'started': perf_counter(),
                                   'planned_candidates': min(len(ranked), numerical_confirmation.top_k)}
                    if checkpointing:
                        check_selection_state()
                    confirmation_report = run_numerical_confirmation(
                        pipeline=template, results=results, rows=rows, searches=searches,
                        folds=folds, X=training, y=target, run_dir=run_dir,
                        config=numerical_confirmation, search_config=config, jobs=jobs,
                        error_policy=error_policy, resume=resume, cv_seeds=cv_seeds,
                        seed_parameter=seed_parameter, reuse_equivalent_folds=reuse_equivalent_folds,
                        parent_identity=checkpoint.identity_sha256 if checkpointing else None,
                        checkpointing=checkpointing, **pair_options)
                    confirmation_summary = confirmation_report.get('checkpoint_summary' if checkpointing else 'stage_summary', {})
                    confirmation_eligibility = confirmation_summary.get('eligibility')
                    confirmation_work.update(
                        state=confirmation_report['state'], candidate_count=confirmation_report['candidate_count'],
                        wall_seconds=perf_counter() - active_work['started'],
                        work_summary=deepcopy(confirmation_summary.get('work_summary')))
                    active_work = None
                    if confirmation_report['state'] not in ('stable', 'needs_review'):
                        raise ValueError('Unexpected numerical confirmation state.')
                else:
                    confirmation_report = {
                        'state': 'not_started', 'reasons': ['Original parameter search requires review.'],
                        'stopping_reason': 'original_search_requires_review',
                        'candidate_count': 0, 'profile': confirmation_profile,
                        'config': asdict(numerical_confirmation)}
                if confirmation_report['state'] == 'needs_review':
                    review.update(state='needs_review', reasons=list(confirmation_report['reasons']),
                                  stopping_reason='numerical_confirmation: ' + confirmation_report['stopping_reason'])
                review['search_review'] = search_review
                review['winner_bracket_context'] = 'original_search_budget'
                review['numerical_confirmation'] = {
                    key: confirmation_report[key] for key in
                    ('state', 'reasons', 'stopping_reason', 'candidate_count', 'profile')}
                review['numerical_confirmation']['stability_is_convergence_certificate'] = False
                confirmation_payload = {'numerical_confirmation': confirmation_report}
                write_json_atomic(run_dir / 'numerical-confirmation.json', confirmation_report, replace=resume)
            write_json_atomic(run_dir / 'selection.json', selection, replace=resume)
            write_json_atomic(run_dir / 'review.json', review, replace=resume)
            result = {'model': None, 'completed': None, 'selection': selection,
                      'review': review, 'run_dir': run_dir, 'cv_results': results,
                      'policy_state': policy_state,
                      'stages': stages,
                      'coarse_search': searches.get('coarse'),
                      'selected_search': None if selection is None else searches[selection['source_stage']],
                      'last_search': last_search, **ratio_payload, **confirmation_payload}
            if review['state'] == 'needs_review':
                phase = 'parameter_review'
                write_json_atomic(run_dir / 'status.json', {**review, 'phase': 'parameter_review'}, replace=True)
                print('Search held: ' + '; '.join(review['reasons']), flush=True)
                result['eligibility_summary'] = safe_report(lambda: eligibility_snapshot('needs_review', review['stopping_reason']))
                publish_eligibility(result['eligibility_summary'])
                result['work_summary'] = publish_work('needs_review')
                return result
            phase = 'final_refit'
            selected_index = index
            if sampling.get('final_refit', {}).get('policy') == 'selected_candidate_seed':
                stage_summary = next(stage[stage_field] for stage in stages if stage['name'] == selection['source_stage'])
                stage_seeds = stage_summary.get('candidate_sampling_seeds')
                if stage_seeds is not None:
                    sampling['final_refit']['seed'] = stage_seeds[rows[index]['stage_index']]
            write_json_atomic(run_dir / 'status.json', {'state': 'running', 'phase': phase}, replace=True)
            refit_work.update(state='running', attempted=True)
            started = perf_counter()
            active_work = {'kind': 'final_refit', 'started': started}
            refit_parameters = dict(selection['parameters'])
            if cv_seeds is not None:
                refit_parameters[seed_parameter] = refit_seed
            pipeline_fit_seconds = None
            try:
                clone_selected = clone_final_model if checkpointing else clone_ordinary_final_model
                model, source_may_share = clone_selected(clone, template, refit_parameters, original_risks=original_risks)
                if checkpointing:
                    _check_legacy_rng_fit(model)
                final_runtime = configure_final_model(model, source_may_share=source_may_share)
                if 'timing_unavailable' in final_runtime:
                    started = active_work['started'] = None
                    refit_work['timing_unavailable'] = final_runtime['timing_unavailable']
                if checkpointing:
                    publish_final_handoff(checkpoint, model, X_test, y_test, selection, review,
                                          source_may_share=source_may_share)
                    _check_pipeline_cache(model)
                    fit_threads = final_fit_threads(final_native_threads, model, final_runtime, frozen_runtime=checkpoint.runtime)
                    fit_inputs = checkpoint_pipeline_cache.fit_context(model, checkpoint.runtime, final_native_threads)
                else:
                    fit_threads = _noncheckpoint_final_fit_threads(final_native_threads, model, final_runtime,
                                                                 preflight=native_preflight)
                    fit_inputs = nullcontext()
                with timed_model_phase(), fit_threads:
                    training_view = feature_view(checkpoint.X, for_estimator=True) if checkpointing else training
                    pipeline_started = None if started is None else perf_counter()
                    with fit_inputs as fitted_inputs:
                        model.fit(training_view, target)
                    if pipeline_started is not None:
                        pipeline_fit_seconds = perf_counter() - pipeline_started
                    del training_view
            except Exception as error:
                write_failure_json(run_dir / 'refit.json', {'state': 'failed', **selection,
                    'wall_seconds': None if started is None else perf_counter() - started,
                    'failure': exception_details(error),
                    'native_runtime': final_runtime}, replace=True)
                raise
            refit_seconds = None if started is None else perf_counter() - started
            management_seconds = None if started is None else refit_seconds - pipeline_fit_seconds
            if checkpointing:
                fitted_inputs.check_model(model)
            refit = {'state': 'completed', **selection, 'wall_seconds': refit_seconds,
                     'pipeline_fit_seconds': pipeline_fit_seconds,
                     'fit_management_seconds': management_seconds,
                     'diagnostics': (checkpoint.diagnostics(model, target) if checkpointing else
                                     safe_report(lambda: diagnostics(model, target))), 'native_runtime': final_runtime}
            refit_work.update(state='completed', wall_seconds=refit_seconds,
                              pipeline_fit_seconds=pipeline_fit_seconds,
                              fit_management_seconds=management_seconds)
            try:
                refit_work['base_cache'] = summarize_cache_diagnostics(refit['diagnostics'])
            except Exception as error:
                refit_work['base_cache'] = unavailable_report(error)
            for name, reporter in (
                    ('numerical_checks', lambda: numerical_check_summary(refit['diagnostics'])),
                    ('selection_composition', lambda: selection_composition(refit['diagnostics'], target))):
                try:
                    refit[name] = reporter()
                except Exception as error:
                    refit[name] = unavailable_report(error)
            try:
                final_coverage = refit_stationarity(model, refit['diagnostics'])
            except Exception as error:
                final_coverage = unavailable_report(error)
            if final_coverage is not None:
                refit['stationarity'] = final_coverage
            refit_work['numerical_checks'] = refit['numerical_checks']
            active_work = None
            if cv_seeds is not None:
                refit['refit_parameters'] = refit_parameters
            write_json_atomic(run_dir / 'refit.json', refit, replace=resume)
            review.update(final_refit_performed=True)
            write_json_atomic(run_dir / 'review.json', review, replace=True)
            phase = 'held_out_scoring'
            write_json_atomic(run_dir / 'status.json', {'state': 'running', 'phase': phase}, replace=True)
            if checkpointing:
                checkpoint.check_runtime()
            scoring_work.update(state='running', attempted=True)
            active_work = {'kind': 'held_out_scoring', 'started': perf_counter()}
            if 'prediction_timing_unavailable' in final_runtime:
                active_work['started'] = None
                scoring_work['timing_unavailable'] = final_runtime['prediction_timing_unavailable']
            test_view = feature_view(X_test, for_estimator=True) if checkpointing else X_test
            with timed_model_phase():
                with (checkpoint_pipeline_cache.scoring_context(fitted_inputs) if checkpointing else nullcontext()):
                    if checkpointing:
                        fitted_inputs.check_model(model)
                        reserve_normal_scoring(checkpoint)
                    prediction_started = None if active_work['started'] is None else perf_counter()
                    predictions = model.predict(test_view)
                    prediction_finished = perf_counter()
                    accuracy = float(accuracy_score(y_test, predictions))
                scoring_finished = perf_counter()
            prediction_seconds = None if prediction_started is None else prediction_finished - prediction_started
            accuracy_scoring_seconds = scoring_finished - prediction_finished
            scoring_seconds = None if active_work['started'] is None else scoring_finished - active_work['started']
            scoring_work.update(state='completed', wall_seconds=scoring_seconds,
                                prediction_seconds=prediction_seconds,
                                accuracy_scoring_seconds=accuracy_scoring_seconds)
            active_work = None
            completed = {**selection, 'refit_seconds': refit_seconds, 'held_out_accuracy': accuracy,
                         'pipeline_fit_seconds': pipeline_fit_seconds,
                         'held_out_prediction_seconds': prediction_seconds,
                         'held_out_accuracy_scoring_seconds': accuracy_scoring_seconds,
                         'final_native_threads': None if refit_seconds is None else final_native_threads}
            for key in ('timing_unavailable', 'prediction_timing_unavailable'):
                if key in final_runtime:
                    completed[key] = final_runtime[key]
            reporting_started = perf_counter()
            try:
                completed['held_out_classification'] = classification_report(
                    y_test, predictions, expected_accuracy=accuracy)
            except Exception as error:
                completed['held_out_classification'] = unavailable_report(error)
            scoring_work['secondary_metric_reporting_seconds'] = perf_counter() - reporting_started
            review.update(final_refit_performed=True, held_out_scored=True)
            # Commit the authoritative completion receipt before public mirrors.
            # A verified completed resume never fits or scores the test set again.
            completion_work = safe_work_snapshot('completed', snapshot_point='before_completion_receipt')
            eligibility = safe_report(lambda: eligibility_snapshot('completed', review['stopping_reason']))
            if checkpointing:
                checkpoint.write_artifact('completed', references.record({
                    'completion_work_summary': completion_work,
                    'eligibility_summary': eligibility,
                    'completed': completed, 'review': review, 'selection': selection,
                    'refit': refit, 'cv_results': results, 'policy_state': policy_state,
                    'stages': stages, **ratio_payload, **confirmation_payload}))
            write_json_atomic(run_dir / 'review.json', review, replace=True)
            write_json_atomic(run_dir / 'completed.json', completed, replace=resume)
            write_json_atomic(run_dir / 'status.json', {'state': 'completed', 'phase': phase,
                                                       'stopping_reason': review['stopping_reason']}, replace=True)
            if checkpointing:
                historical_work = completion_work
            publish_eligibility(eligibility)
            result.update(model=model, checkpointing=checkpointing, training_feature_names=training_feature_names,
                          completed=completed, refit=refit,
                          eligibility_summary=eligibility, completion_work_summary=completion_work,
                          work_summary=publish_work('completed'))
            return result
    # Acquire exclusive ownership and verify identity before changing run/status
    # files. A mismatch or another live coordinator leaves their state untouched.
    if checkpointing:
        session = CheckpointedCV(run_dir, pipeline, X_train, y_train, folds, jobs=jobs,
                            error_policy=error_policy, resume=resume,
                            provenance=metadata if identity_grid is grid else {**metadata, 'initial_grid': identity_grid},
                            reuse_equivalent_folds=reuse_equivalent_folds,
                            cv_seeds=cv_seeds, seed_parameter=seed_parameter, **pair_options)
        template, training, target = session.estimator, session.X, session.y
        # Fingerprint the snapshots actually passed to the estimators.
        identity.update(training=data_fingerprint(training, target), held_out=data_fingerprint(X_test, y_test))
    else:
        session = None
        template, training, target = pipeline, X_train, y_train
        identity.update(training={'n_samples': _num_samples(target)}, held_out={'n_samples': _num_samples(y_test)})
    training_feature_names = check_feature_order(training, X_test)
    if check_implicit_dtypes:
        changed_inputs, unverified_inputs = [], []
        for role, dtypes, prepared in (('training (X_train)', train_dtypes, training),
                                       ('held-out (X_test)', test_dtypes, X_test)):
            changed, unverified = checkpoint_feature_dtype_status(dtypes, prepared)
            if changed:
                changed_inputs.append(role)
            if unverified:
                unverified_inputs.append(role)
        reasons = []
        if changed_inputs:
            reasons.append('changes at least one pandas feature column dtype in ' + ' and '.join(changed_inputs))
        if unverified_inputs:
            reasons.append('cannot verify all pandas feature column dtypes in ' + ' and '.join(unverified_inputs))
        if reasons:
            warnings.warn(
                'Checkpoint preparation ' + ' and '.join(reasons)
                + '. Pass checkpointing=True to use the prepared representation and enable recovery, or '
                  'checkpointing=False to use native inputs in a fresh search. The next public release '
                  'will require this choice for new searches on affected data.',
                FutureWarning, stacklevel=3)  # run_adaptive_search has a contextmanager decorator.
    stage_field = 'checkpoint' if checkpointing else 'fresh_cv'
    with (_adaptive_selection_scope(globals() if checkpointing else None),
          _adaptive_session(run_dir, session) as checkpoint):
        saved = checkpoint.read_artifact('completed') if checkpointing else None
        if saved is not None:
            references.restore(saved)
            historical_work = saved.get('completion_work_summary')
            refit_work['state'] = scoring_work['state'] = 'not_performed_replay'
            confirmation_work['state'] = 'not_performed_replay'
            for name in ('selection', 'review', 'refit', 'completed'):
                write_json_atomic(run_dir / (name + '.json'), saved[name], replace=True)
            if 'stationarity' in saved.get('cv_results', {}):
                write_json_atomic(run_dir / 'accumulated-cv.json', {
                    'cv_results': saved['cv_results'], 'stages': saved['stages']}, replace=True)
            if 'numerical_confirmation' in saved:
                write_json_atomic(run_dir / 'numerical-confirmation.json',
                                  saved['numerical_confirmation'], replace=True)
            if 'ratio_policy_state' in saved:
                write_json_atomic(run_dir / 'ratio-refinement.json', {
                    **saved['review']['ratio_refinement'], 'state': saved['ratio_policy_state'],
                    'review_state': saved['review']['state'],
                    'stopping_reason': saved['review']['stopping_reason']}, replace=True)
            write_json_atomic(run_dir / 'status.json', {
                'state': 'completed', 'phase': 'held_out_scoring',
                'stopping_reason': saved['review']['stopping_reason']}, replace=True)
            if 'eligibility_summary' in saved:
                publish_eligibility(saved['eligibility_summary'])
            return {**saved, 'model': None, 'run_dir': run_dir, 'resumed_completed': True,
                    'work_summary': publish_work('completed_replay'),
                    'selected_search': None, 'coarse_search': None, 'last_search': None}
        if checkpointing:
            assert_normal_final_allowed(checkpoint)
        sampling = safe_report(lambda: _sampling_protocol(template, grid, seed_parameter,
            cv_seeds, refit_seed, explicit_refit_seed, stage_field=stage_field,
            training_data=checkpoint.identity['data'] if checkpointing else identity['training'],
            folds=checkpoint.identity['folds'] if checkpointing else metadata['folds']))
        write_json_atomic(run_dir / 'run.json', {
            **metadata, 'sampling': sampling,
            **({'checkpoint_identity_sha256': checkpoint.identity_sha256} if checkpointing else {})}, replace=resume)
        try:
            return execute()
        except (KeyboardInterrupt, SystemExit) as error:
            write_failure_json(run_dir / 'status.json', {
                'state': 'interrupted', 'phase': phase,
                'failure': exception_details(error), 'final_runtime': final_runtime,
                'recovery': ('Resume with the same settings and output directory; completed folds are retained.'
                             if checkpointing else 'Start a fresh search in a new output directory.')},
                replace=True)
            publish_work('interrupted', message_errors=BaseException)
            publish_failure_eligibility('interrupted', 'interrupted')
            raise
        except Exception as error:
            record_failure(failure_dir, error, phase=phase, estimator=pipeline,
                           training_data=identity['training'])
            failure = exception_details(error)
            write_failure_json(run_dir / 'status.json', {'state': 'failed', 'phase': phase,
                'failure': failure, 'stopping_reason': failure['category']}, replace=True)
            publish_work('failed', message_errors=BaseException)
            publish_failure_eligibility('failed', failure['category'])
            raise
