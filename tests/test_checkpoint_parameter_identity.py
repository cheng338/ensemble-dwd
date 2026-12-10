"""Type-preserving checkpoint identities and real subset-rounding regressions."""
from collections.abc import Sequence
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pytest
from runtime_test_support import synthetic_runtime
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ensemble_dwd import EnsembleKernelSVM

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
import cv_checkpoint as checkpoint


@pytest.mark.parametrize('container', ['array', 'index', 'series', 'categorical-index', 'extension'])
def test_legacy_column_selector_transport(container, tmp_path):
    import tune_mnist
    pd = pytest.importorskip('pandas')
    make = {'array': lambda v: np.array([v], dtype=object),
            'index': lambda v: pd.Index([v], dtype=object),
            'series': lambda v: pd.Series([v], dtype=object),
            'categorical-index': lambda v: pd.CategoricalIndex(pd.Index([v], dtype=object)),
            'extension': lambda v: pd.array([v], dtype=object)}[container]
    y = np.tile([0, 1], 6)
    X = pd.DataFrame(np.column_stack((y, np.zeros_like(y))), columns=['signal\0', 'signal'])
    folds = [(np.arange(6), np.arange(6, 12)), (np.arange(6, 12), np.arange(6))]

    def run(value, directory):
        (directory / 'failures').mkdir(parents=True)
        select = ColumnTransformer([('values', 'passthrough', make(value))])
        model = Pipeline([('select', select), ('model', DecisionTreeClassifier(random_state=3))])
        return tune_mnist.run_search_workflow(model, {}, X, y, X, y, folds, directory, jobs=2,
                                              verbose=0, selection_review=lambda p: ['CV control'])

    with pytest.raises(ValueError, match='trailing NUL'):
        run(np.str_('signal\0'), tmp_path / 'bad')
    assert not (tmp_path / 'bad' / 'run.json').exists()
    # Older sklearn versions reject some pandas extension dtypes as selectors
    # even when the scalar is a built-in string. Preserve the provider's result.
    direct = ColumnTransformer([('values', 'passthrough', make('signal\0'))])
    try:
        direct.fit_transform(X)
    except TypeError as provider_error:
        with pytest.raises(TypeError) as workflow_error:
            run('signal\0', tmp_path / 'valid')
        assert str(workflow_error.value) == str(provider_error)
    else:
        valid = run('signal\0', tmp_path / 'valid')
        assert valid['selection']['mean_cv_accuracy'] == 1.


@pytest.mark.parametrize('compile_pattern', [False, True], ids=['literal', 'compiled'])
@pytest.mark.parametrize('jobs', [1, 2])
def test_legacy_builtin_selector_validates_the_original_pattern(tmp_path, compile_pattern, jobs):
    import tune_mnist
    pd = pytest.importorskip('pandas')
    y = np.tile([0, 1], 6)
    columns = pd.Index(['signal_noise', 'signal\0target'], dtype=object)
    X = pd.DataFrame(np.column_stack((np.zeros_like(y), y)), columns=columns)
    folds = [(np.arange(6), np.arange(6, 12)), (np.arange(6, 12), np.arange(6))]

    def run(pattern, name):
        folder = tmp_path / name
        (folder / 'failures').mkdir(parents=True)
        selector = make_column_selector(re.compile(pattern) if compile_pattern else pattern)
        # Truncating the pattern admits the constant column ahead of the signal.
        model = Pipeline([('match', ColumnTransformer([('cols', 'passthrough', selector)])),
                          ('first', ColumnTransformer([('col', 'passthrough', [0])])),
                          ('model', DecisionTreeClassifier(random_state=3))])
        return tune_mnist.run_search_workflow(model, {}, X, y, X, y, folds, folder, jobs=jobs,
                                              verbose=0, selection_review=lambda p: ['CV control'])

    unsafe = np.str_('signal\0')
    with pytest.raises(ValueError, match='trailing NUL'):
        run(unsafe, 'rejected')
    assert not (tmp_path / 'rejected' / 'run.json').exists()
    assert run(str.__str__(unsafe), 'valid')['selection']['mean_cv_accuracy'] == 1.


def test_transport_checks_builtin_selector_dtype_filters_and_slice_bounds():
    unsafe = np.str_('int64\0')
    for selector in (make_column_selector(dtype_include=[unsafe]),
                     make_column_selector(dtype_exclude={unsafe}), slice(unsafe, None)):
        with pytest.raises(checkpoint.CheckpointError, match='trailing NUL'):
            checkpoint.check_parameter_transport(selector)
    checkpoint.check_parameter_transport(make_column_selector(dtype_include=['int64']))
    checkpoint.check_parameter_transport(slice('label\0', None))


class CustomFloat(float):
    pass


class CustomInteger(int):
    pass


class CustomString(str):
    pass


class CustomList(list):
    pass


class CustomTuple(tuple):
    pass


class CustomDictionary(dict):
    pass


class CustomArray(np.ndarray):
    pass


class CustomNumpyFloat(np.float32):
    pass


class CustomPath(type(Path())):
    pass


class ChangingChoices(Sequence):
    def __init__(self, first, later):
        self.first, self.later = first, later
        self.reads = 0

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        self.reads += 1
        return self.first if self.reads == 1 else self.later


class ParameterEncodingTests(unittest.TestCase):
    def assert_distinct(self, left, right):
        encoded_left, encoded_right = checkpoint._stable(left), checkpoint._stable(right)
        self.assertNotEqual(encoded_left, encoded_right)
        self.assertNotEqual(checkpoint._digest(encoded_left), checkpoint._digest(encoded_right))

    def test_scalar_types_are_not_collapsed_by_python_equality(self):
        numpy_ratio = np.float32(.7)
        pairs = [(True, 1), (1, 1.), (np.bool_(True), True),
                 (np.int64(1), 1), (np.int32(1), np.int64(1)),
                 (np.float64(.5), .5), (numpy_ratio, float(numpy_ratio)),
                 (np.float32(.5), np.float64(.5)),
                 (np.float64(.5), np.longdouble(.5))]
        for left, right in pairs:
            with self.subTest(left=type(left).__name__, right=type(right).__name__):
                self.assert_distinct(left, right)

    def test_container_path_and_dictionary_keys_preserve_type(self):
        pairs = [([1, 2], (1, 2)), (Path('checkpoint-cache'), 'checkpoint-cache'),
                 ({'nested': [True]}, {'nested': [1]}),
                 ({'nested': (np.int64(1),)}, {'nested': (1,)})]
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                self.assert_distinct(left, right)
        # A custom estimator may iterate a dictionary in insertion order.
        self.assert_distinct({'b': 2, 'a': 1}, {'a': 1, 'b': 2})

    def test_string_payloads_and_keys_survive_checkpoint_json(self):
        separate, combined = '\ud83d\ude00', '\U0001f600'
        for left, right in ((separate, combined), ({separate: 1}, {combined: 1}),
                            (np.str_(separate + '\0'), np.str_(combined + '\0'))):
            self.assert_distinct(left, right)
        for value in (separate, combined, {separate: 1, combined: 2},
                      np.str_('name\0'), np.str_(separate + '\0')):
            encoded = checkpoint._stable(value)
            self.assertEqual(json.loads(checkpoint._canonical(encoded)), encoded)
        self.assertEqual(checkpoint._stable(np.str_('name\0'))[-1], 'name\0')
        self.assertEqual(checkpoint._stable({combined: combined}),
                         ['dict', [[combined, ['str', combined]]]])

    def test_transport_check_handles_cyclic_object_parameter_containers(self):
        values = np.empty(2, dtype=object)
        values[0] = {'again': values}
        values[1] = 'keep\0'
        checkpoint.check_parameter_transport(values)
        values[1] = np.str_('keep\0')
        with self.assertRaisesRegex(checkpoint.CheckpointError, 'trailing NUL'):
            checkpoint.check_parameter_transport(values)

    def test_dictionary_cannot_impersonate_an_encoded_array(self):
        values = np.array([1., 2., 3.])
        legacy_array_tag = {'array': checkpoint.array_fingerprint(values)}
        self.assert_distinct(values, legacy_array_tag)
        # Even a copy of the current encoding is ordinary user data when encoded.
        self.assert_distinct(values, deepcopy(checkpoint._stable(values)))

    def test_array_layout_and_dtype_remain_part_of_identity(self):
        values = np.arange(12, dtype=np.float64).reshape(3, 4).copy()
        # The two owners have equal values, dtype, strides and array flags.
        self.assertEqual(checkpoint._stable(values), checkpoint._stable(values.copy()))
        # An estimator can inspect .base even for a contiguous, equal-valued view.
        self.assert_distinct(values, values.view())
        self.assert_distinct(values, np.asfortranarray(values))
        self.assert_distinct(values[:, ::2], values[:, ::2].copy().view())
        self.assert_distinct(values.view(), values.view(np.int64))
        self.assert_distinct(values, values.astype(np.float32))
        # Windows can give these dtypes identical strings and byte layouts.
        self.assert_distinct(values, values.astype(np.longdouble))
        readonly = values.copy()
        readonly.setflags(write=False)
        self.assert_distinct(values, readonly)

    def test_longdouble_is_finite_repeatable_and_preserves_signed_zero(self):
        value = np.longdouble(np.finfo(np.longdouble).max)
        encoded = checkpoint._stable(value)
        self.assertEqual(encoded, checkpoint._stable(np.longdouble(value)))
        self.assertEqual(checkpoint._digest(encoded),
                         checkpoint._digest(checkpoint._stable(value)))
        # The representation must remain valid strict JSON even if longdouble
        # has a wider finite range than Python float on the current platform.
        json.dumps(encoded, allow_nan=False)
        self.assert_distinct(np.longdouble(0.), np.longdouble(-0.))
        self.assert_distinct(0., -0.)

    def test_nonfinite_and_unsupported_arrays_are_rejected(self):
        unsupported = [float('nan'), float('inf'), np.longdouble('inf'),
                       np.array([object()], dtype=object),
                       np.array([(1.,)], dtype=[('value', 'f8')]),
                       np.array([1], dtype=np.dtype('i4', metadata={'unit': 'rows'})),
                       np.arange(2).view(CustomArray)]
        for value in unsupported:
            with self.subTest(kind=type(value).__name__, dtype=getattr(value, 'dtype', None)):
                with self.assertRaises(checkpoint.CheckpointError):
                    checkpoint._stable(value)

    def test_custom_scalar_container_and_key_subclasses_are_rejected(self):
        unsupported = [CustomFloat(.7), CustomInteger(1), CustomString('value'),
                       CustomList([1]), CustomTuple((1,)), CustomDictionary(a=1),
                       CustomNumpyFloat(.7), CustomPath('checkpoint-cache'),
                       {CustomString('a'): 1}, {'nested': [CustomFloat(.7)]}]
        for value in unsupported:
            with self.subTest(kind=type(value).__name__):
                with self.assertRaises(checkpoint.CheckpointError):
                    checkpoint._stable(value)


class CheckpointParameterIdentityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        magnitudes = np.linspace(.3, 2., 10)
        self.X = np.column_stack((np.ravel(np.column_stack((-magnitudes, magnitudes))),
                                  np.repeat(np.sin(magnitudes), 2)))
        self.y = np.tile([0, 1], 10)
        self.folds = list(StratifiedKFold(2, shuffle=True, random_state=42).split(self.X, self.y))
        self.model = EnsembleKernelSVM(M=1, theta=.5, C=1., gamma=.2,
                                       sv_selection_ratio=.8, random_state=42,
                                       cache_dir=None, store_base_estimators=False)
        self.numpy_theta = np.float32(.7)
        self.plain_theta = float(self.numpy_theta)
        self.runtime = synthetic_runtime(packages={'counter': 1})
        runtime_patch = patch.object(checkpoint, 'runtime_fingerprint',
                                     side_effect=lambda **kwargs: deepcopy(self.runtime))
        runtime_patch.start()
        self.addCleanup(runtime_patch.stop)

    def session(self, name='run', *, resume=False, **kwargs):
        values = dict(run_dir=self.base / name, estimator=self.model, X=self.X, y=self.y,
                      folds=self.folds, jobs=1, error_policy='raise', resume=resume,
                      provenance={'counter': 1})
        values.update(kwargs)
        (Path(values['run_dir']) / 'failures').mkdir(parents=True, exist_ok=True)
        return checkpoint.CheckpointedCV(**values)

    def assert_counts_and_scores(self, result, thetas):
        for candidate_index, theta in enumerate(thetas):
            self.assertIs(type(result.cv_results_['params'][candidate_index]['estimator__theta']),
                          type(theta))
            for fold_index, (train, validation) in enumerate(self.folds):
                direct = clone(self.model).set_params(theta=theta).fit(self.X[train], self.y[train])
                expected_subset_size = max(2, int(len(train) * float(theta)))
                self.assertEqual(len(direct.subset_indices_[0]), expected_subset_size)
                facts = result.checkpoint_summary_['diagnostics'][candidate_index][fold_index]
                self.assertEqual(facts['subset_sizes'], [expected_subset_size])
                self.assertEqual(facts['selected_size'], 8)
                self.assertEqual(result.cv_results_[f'split{fold_index}_test_score'][candidate_index],
                                 direct.score(self.X[validation], self.y[validation]))

    def test_numpy_and_python_theta_fit_separately_in_same_stage(self):
        # Sizing normalizes NumPy scalars locally to the same Python float.
        # Original parameter types must remain distinct checkpoint identities.
        self.assertNotEqual(checkpoint._stable(self.numpy_theta),
                            checkpoint._stable(self.plain_theta))
        thetas = [self.numpy_theta, self.plain_theta]
        for reuse in (False, True):
            with self.subTest(equivalent_reuse=reuse):
                name = 'same-stage-' + str(reuse)
                with patch.object(checkpoint, '_fit_fold', wraps=checkpoint._fit_fold) as fit:
                    with self.session(name, reuse_equivalent_folds=reuse) as store:
                        first = store.search({'theta': thetas}, stage='both-types')
                        repeated = store.search({'theta': thetas}, stage='exact-repeat')
                self.assertEqual(fit.call_count, 4)
                self.assertEqual(first.checkpoint_summary_['new_folds'], 4)
                self.assertEqual(first.checkpoint_summary_['reused_folds'], 0)
                self.assertEqual(repeated.checkpoint_summary_['reused_folds'], 4)
                self.assertEqual(repeated.checkpoint_summary_['new_folds'], 0)
                if reuse:
                    self.assertEqual(first.checkpoint_summary_['executed_folds'], 4)
                    self.assertEqual(first.checkpoint_summary_['equivalent_reused_folds'], 0)
                self.assert_counts_and_scores(first, thetas)
                self.assert_counts_and_scores(repeated, thetas)
                with self.session(name, resume=True, reuse_equivalent_folds=reuse) as store:
                    resumed = store.search({'theta': thetas[::-1]}, stage='resume-reversed')
                self.assertEqual(resumed.checkpoint_summary_['new_folds'], 0)
                self.assertEqual(resumed.checkpoint_summary_['reused_folds'], 4)
                self.assert_counts_and_scores(resumed, thetas[::-1])

    def test_type_change_between_stages_requires_new_fits_then_resumes_exactly(self):
        with patch.object(checkpoint, '_fit_fold', wraps=checkpoint._fit_fold) as fit:
            with self.session(reuse_equivalent_folds=True) as store:
                first = store.search({'theta': [self.numpy_theta]}, stage='numpy')
                self.assertEqual(fit.call_count, 2)
                second = store.search({'theta': [self.plain_theta]}, stage='python')
                self.assertEqual(fit.call_count, 4)
                repeated = store.search({'theta': [self.numpy_theta]}, stage='numpy-repeat')
                self.assertEqual(fit.call_count, 4)
        self.assertEqual(first.checkpoint_summary_['new_folds'], 2)
        self.assertEqual(second.checkpoint_summary_['new_folds'], 2)
        self.assertEqual(second.checkpoint_summary_['reused_folds'], 0)
        self.assertEqual(repeated.checkpoint_summary_['reused_folds'], 2)
        self.assert_counts_and_scores(first, [self.numpy_theta])
        self.assert_counts_and_scores(second, [self.plain_theta])
        with self.session(resume=True, reuse_equivalent_folds=True) as store:
            resumed = store.search({'theta': [self.numpy_theta, self.plain_theta]})
        self.assertEqual(resumed.checkpoint_summary_['reused_folds'], 4)
        self.assertEqual(resumed.checkpoint_summary_['executed_folds'], 0)
        self.assert_counts_and_scores(resumed, [self.numpy_theta, self.plain_theta])

    def test_original_parameter_type_survives_result_for_fresh_full_data_refit(self):
        # Check each possible winning type separately; checkpoint search itself
        # does not refit or reuse CV subsets for the final training population.
        for index, theta in enumerate((self.numpy_theta, self.plain_theta)):
            with self.subTest(theta_type=type(theta).__name__):
                with self.session('refit-' + str(index)) as store:
                    result = store.search({'theta': [theta]})
                selected = result.best_params_['estimator__theta']
                self.assertIs(type(selected), type(theta))
                fresh = clone(self.model).set_params(theta=selected).fit(self.X, self.y)
                direct = clone(self.model).set_params(theta=theta).fit(self.X, self.y)
                expected_subset_size = max(2, int(len(self.X) * float(theta)))
                self.assertEqual(len(direct.subset_indices_[0]), expected_subset_size)
                self.assertEqual(len(fresh.subset_indices_[0]), expected_subset_size)
                np.testing.assert_array_equal(fresh.subset_indices_[0], direct.subset_indices_[0])
                np.testing.assert_array_equal(fresh.selected_indices_, direct.selected_indices_)
                np.testing.assert_array_equal(fresh.decision_function(self.X), direct.decision_function(self.X))

    def test_type_only_estimator_change_rejects_resume(self):
        original = clone(self.model).set_params(theta=self.numpy_theta)
        with self.session(estimator=original):
            pass
        changed = clone(self.model).set_params(theta=self.plain_theta)
        with self.assertRaises(checkpoint.CheckpointError), self.session(resume=True, estimator=changed):
            pass

    def test_trailing_nul_numpy_parameter_rejected_before_base_clone(self):
        label = np.str_('keep\0')
        model = Pipeline([('select', ColumnTransformer([(label, 'passthrough', [0])])),
                          ('model', DecisionTreeClassifier(random_state=1))])
        for jobs in (1, 2):
            with self.subTest(jobs=jobs), patch.object(checkpoint, 'clone') as clone_model:
                with self.assertRaisesRegex(checkpoint.CheckpointError, r'trailing NUL.*str\.__str__'):
                    self.session(estimator=model, jobs=jobs)
                clone_model.assert_not_called()
        self.assertFalse((self.base / 'run/cv-checkpoints').exists())

    def test_grid_transport_checks_nested_values_before_any_candidate_clone(self):
        label = np.str_('keep\0')
        plain = str.__str__(label)
        transforms = [('keep', 'passthrough', [0])]
        model = Pipeline([('select', ColumnTransformer(transforms, transformer_weights={'keep': 0.})),
                          ('model', DecisionTreeClassifier(random_state=1))])
        valid = [(plain, 'passthrough', [0])]
        bad = [(label, 'passthrough', [0])]
        # Metadata-only text survives the JSON round trip without cloning.
        options = dict(estimator=model, provenance={'note': label})
        with self.session(**options):
            pass
        for jobs in (1, 2):
            with self.session(resume=True, jobs=jobs, **options) as store:
                with patch.object(checkpoint, 'clone') as clone_model:
                    for grid in ({'select__transformers': [valid, bad]},
                                 {'select': [ColumnTransformer(bad)]}):
                        with self.subTest(jobs=jobs, parameter=next(iter(grid))):
                            with self.assertRaisesRegex(checkpoint.CheckpointError, 'trailing NUL'):
                                store.search(grid)
                    clone_model.assert_not_called()
                self.assertFalse(list((store.folder / 'folds').glob('*.json')))
        with self.session(resume=True, **options) as store:
            result = store.search({'select__transformers': [valid]})
            self.assertEqual(result.cv_results_['mean_test_score'].tolist(), [1.])
        with self.session(resume=True, jobs=2, **options) as store:
            self.assertEqual(store.search({'select__transformers': [valid]}).checkpoint_summary_['reused_folds'], 2)

    def test_adaptive_grid_rejects_unsafe_text_before_final_preflight_or_cv(self):
        import adaptive_search
        grid = {'ensemble__lambd': [1.], 'ensemble__gamma': [1.],
                'select__transformers': [[('keep', 'passthrough', [0])],
                                         [(np.str_('keep\0'), 'passthrough', [0])]]}
        for jobs in (1, 2):
            with self.subTest(jobs=jobs), patch.object(adaptive_search, 'preflight_final_native_threads') as preflight:
                with self.assertRaisesRegex(checkpoint.CheckpointError, 'trailing NUL'):
                    adaptive_search.run_adaptive_search(self.model, grid, self.X, self.y,
                                                        self.X, self.y, self.folds, self.base, jobs=jobs)
                preflight.assert_not_called()
        self.assertFalse((self.base / 'cv-checkpoints').exists())

    def test_search_uses_the_materialized_grid_choices_it_checked(self):
        model = Pipeline([('select', ColumnTransformer([], transformer_weights={'keep': 0.})),
                          ('model', DecisionTreeClassifier(random_state=1))])
        valid = [('keep\0', 'passthrough', [0])]
        unsafe = [(np.str_('keep\0'), 'passthrough', [0])]
        with self.session(estimator=model) as store:
            choices = ChangingChoices(unsafe, valid)
            with self.assertRaisesRegex(checkpoint.CheckpointError, 'trailing NUL'):
                store.search({'select__transformers': choices})
            self.assertEqual(choices.reads, 1)
            self.assertFalse(list((store.folder / 'folds').glob('*.json')))
            choices = ChangingChoices(valid, unsafe)
            result = store.search({'select__transformers': choices})
            self.assertEqual(choices.reads, 1)
            self.assertEqual(result.cv_results_['mean_test_score'].tolist(), [1.])

    def test_legacy_search_checks_actual_conditional_grid_choices_before_cv(self):
        import tune_mnist
        model = Pipeline([('select', ColumnTransformer([], transformer_weights={'keep': 0.})),
                          ('model', DecisionTreeClassifier(random_state=1))])
        valid = [('keep\0', 'passthrough', [0])]
        unsafe = [(np.str_('keep\0'), 'passthrough', [0])]
        def run(grid, name, jobs):
            folder = self.base / name
            (folder / 'failures').mkdir(parents=True)
            return tune_mnist.run_search_workflow(
                model, grid, self.X, self.y, self.X, self.y, self.folds, folder, jobs=jobs,
                verbose=0, selection_review=lambda params: ['Stop after the CV control.'])

        for jobs in (1, 2):
            with self.subTest(jobs=jobs):
                choices = ChangingChoices(unsafe, valid)
                folder = 'rejected-' + str(jobs)
                with self.assertRaisesRegex(ValueError, 'trailing NUL'):
                    run([{'select__transformers': [valid]}, {'select__transformers': choices}], folder, jobs)
                self.assertEqual(choices.reads, 1)
                self.assertFalse((self.base / folder / 'run.json').exists())
                choices = ChangingChoices(valid, unsafe)
                result = run([{'select__transformers': choices},
                              {'select__transformers': [[('keep', 'passthrough', [0])]]}], 'valid-' + str(jobs), jobs)
                self.assertEqual(choices.reads, 1)
                self.assertEqual(result['coarse_search'].cv_results_['mean_test_score'].tolist(), [1., .5])

    def test_type_only_provenance_changes_reject_resume(self):
        pairs = [(1, True), (1, np.int64(1)), (.5, np.float64(.5)),
                 ([1], (1,)), (Path('cache'), 'cache')]
        for index, (left, right) in enumerate(pairs):
            name = 'provenance-' + str(index)
            with self.subTest(left=type(left).__name__, right=type(right).__name__):
                with self.session(name, provenance={'value': left}):
                    pass
                with self.assertRaises(checkpoint.CheckpointError):
                    with self.session(name, resume=True, provenance={'value': right}):
                        pass

    def test_type_only_runtime_change_rejects_resume(self):
        with self.session():
            pass
        self.runtime['packages']['counter'] = True
        with self.assertRaises(checkpoint.CheckpointError), self.session(resume=True):
            pass

    def test_type_only_runtime_change_is_detected_in_active_coordinator(self):
        with self.session() as store:
            self.runtime['packages']['counter'] = True
            with self.assertRaises(checkpoint.CheckpointError):
                store.search({'theta': [.7]})
        self.assertFalse(list((self.base / 'run/cv-checkpoints/folds').glob('*.json')))

    def test_type_only_runtime_change_is_detected_by_worker(self):
        with self.session() as store:
            self.runtime['packages']['counter'] = True
            # Isolate the worker's own guard; a normal search also rejects this
            # change in its coordinator before any work is dispatched.
            with patch.object(store, '_check_runtime', return_value=None):
                with self.assertRaises(checkpoint.CheckpointError):
                    store.search({'theta': [.7]})
        self.assertFalse(list((self.base / 'run/cv-checkpoints/folds').glob('*.json')))

    def test_checksum_valid_receipt_with_type_changed_parameters_is_rejected(self):
        with self.session() as store:
            store.search({'theta': [self.numpy_theta]})
        path = next((self.base / 'run/cv-checkpoints/folds').glob('*.json'))
        record = json.loads(path.read_text())
        record['payload']['parameters'] = checkpoint._stable({'theta': self.plain_theta})
        record['sha256'] = checkpoint._digest(record['payload'])
        path.write_text(json.dumps(record), encoding='utf-8')
        with self.assertRaises(checkpoint.CheckpointError), self.session(resume=True) as store:
            store.search({'theta': [self.numpy_theta]})

    def test_malformed_typed_integer_receipt_does_not_pass_python_equality(self):
        with self.session() as store:
            store.search({'M': [1]})
        path = next((self.base / 'run/cv-checkpoints/folds').glob('*.json'))
        record = json.loads(path.read_text())
        record['payload']['parameters'] = ['dict', [['M', ['int', 1.0]]]]
        record['sha256'] = checkpoint._digest(record['payload'])
        path.write_text(json.dumps(record), encoding='utf-8')
        with self.assertRaises(checkpoint.CheckpointError), self.session(resume=True) as store:
            store.search({'M': [1]})

    def test_previous_schema_identity_is_not_silently_migrated(self):
        self.assertEqual(checkpoint.SCHEMA, 2)
        with self.session():
            pass
        path = self.base / 'run/cv-checkpoints/identity.json'
        record = json.loads(path.read_text())
        record['payload']['identity']['schema'] = 1
        record['payload']['identity_sha256'] = checkpoint._digest(record['payload']['identity'])
        record['sha256'] = checkpoint._digest(record['payload'])
        path.write_text(json.dumps(record), encoding='utf-8')
        previous = path.read_bytes()
        with self.assertRaises(checkpoint.CheckpointError), self.session(resume=True):
            pass
        self.assertEqual(path.read_bytes(), previous)

    def test_previous_schema_fold_receipt_is_rejected(self):
        with self.session() as store:
            store.search({'theta': [.7]})
        path = next((self.base / 'run/cv-checkpoints/folds').glob('*.json'))
        record = json.loads(path.read_text())
        record['payload']['schema'] = 1
        record['sha256'] = checkpoint._digest(record['payload'])
        path.write_text(json.dumps(record), encoding='utf-8')
        with self.assertRaises(checkpoint.CheckpointError), self.session(resume=True) as store:
            store.search({'theta': [.7]})


if __name__ == '__main__':
    unittest.main()
