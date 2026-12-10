"""A comparison callback may modify the receipt that the public selector is reading."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from search_support import accuracy_evidence
from tune_mnist import best_valid_candidate


def results(correct, size):
    counts = [[{'correct': correct, 'n_validation': size}]]
    items = [accuracy_evidence(counts), accuracy_evidence([[{'correct': 0, 'n_validation': size}]])]
    return dict(params=[{}, {}], mean_test_score=[correct / size, 0.],
                split0_test_score=[correct / size, 0.], accuracy_evidence=items)


class ExactScoreCallbackTests(unittest.TestCase):
    def test_mutating_receipt_keeps_native_acceptance_and_callback_reads(self):
        def case(correct, size, action):
            data = results(correct, size)
            receipt = data['accuracy_evidence'][0]
            fold = receipt['fold_means'][0]
            calls = []

            def mutate():
                calls.append(action)
                if action == 'consume policy':
                    receipt.pop('policy')
                elif action == 'remove axes':
                    receipt.pop('axes')
                elif action == 'replace axes':
                    receipt.pop('axes')
                    receipt['new field'] = 0
                elif action == 'append key':
                    receipt['new field'] = 0
                elif action == 'consume numerator':
                    fold.pop('numerator')
                elif action == 'consume denominator':
                    fold.pop('denominator')
                else:
                    receipt['fold_means'].append(fold)

            class Text(str):
                def __eq__(self, other):
                    mutate()
                    return super().__eq__(other)

            class Count(int):
                def __eq__(self, other):
                    mutate()
                    return super().__eq__(other)

            if action in ('consume numerator', 'consume denominator', 'append fold'):
                fold['numerator'] = Count(fold['numerator'])
            else:
                receipt['policy'] = Text(receipt['policy'])
            return data, calls

        for correct, size in ((1, 2), (2**59 + 1, 2**60 + 3)):
            for action in ('consume policy', 'remove axes', 'replace axes', 'append key',
                           'consume numerator', 'consume denominator', 'append fold'):
                with self.subTest(size=size, action=action):
                    data, native_calls = case(correct, size, action)
                    receipt = data['accuracy_evidence'][0]
                    accepted = not receipt != accuracy_evidence(receipt['counts'])
                    data, calls = case(correct, size, action)
                    if accepted:
                        self.assertEqual(best_valid_candidate(data), 0)
                    else:
                        with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                            best_valid_candidate(data)
                    self.assertEqual(calls, native_calls)
                    self.assertEqual(calls, [action])

    def test_exactness_uses_field_at_its_native_comparison(self):
        correct, size = 2**59 + 1, 2**60 + 3
        for callback_key, changed_key in (('numerator', 'denominator'), ('denominator', 'numerator')):
            for repair in (False, True):
                with self.subTest(callback=callback_key, repair=repair):
                    data = results(correct, size)
                    fold = data['accuracy_evidence'][0]['fold_means'][0]
                    count = fold[changed_key]
                    rounded = np.float64(count)
                    self.assertNotEqual(int(rounded), count)
                    calls = []

                    class Count(int):
                        def __eq__(self, other):
                            calls.append(type(other))
                            fold[changed_key] = count if repair else rounded
                            return super().__eq__(other)

                    fold[callback_key] = Count(fold[callback_key])
                    fold[changed_key] = rounded if repair else count
                    accepted = repair if callback_key == 'numerator' else not repair
                    if accepted:
                        self.assertEqual(best_valid_candidate(data), 0)
                    else:
                        with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                            best_valid_candidate(data)
                    self.assertEqual(calls, [int])

    def test_replacement_numeric_protocol_receives_the_original_integer(self):
        correct, size = 2**59 + 1, 2**60 + 3
        for first, second in (('numerator', 'denominator'), ('denominator', 'numerator')):
            for poison in (False, True):
                with self.subTest(first=first, poison=poison):
                    data = results(correct, size)
                    item = data['accuracy_evidence'][0]
                    original = item['fold_means'][0]
                    calls = []

                    class RequireInt(int):
                        def __eq__(self, other):
                            calls.append(('replaced', type(other)))
                            return super().__eq__(other)

                    class Replace(int):
                        def __eq__(self, other):
                            calls.append(('replace', type(other)))
                            count = original[second]
                            fold[second] = np.float64(count) if poison else RequireInt(count)
                            return super().__eq__(other)

                    # Start with an opaque comparator when testing its dynamic
                    # replacement by a passive, rounded-equal NumPy field.
                    pending = RequireInt(original[second]) if poison else original[second]
                    item['fold_means'][0] = fold = {first: Replace(original[first]), second: pending}
                    if poison:
                        with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                            best_valid_candidate(data)
                        self.assertEqual(calls, [('replace', int)])
                    else:
                        self.assertEqual(best_valid_candidate(data), 0)
                        self.assertEqual(calls, [('replace', int), ('replaced', int)])

    def test_policy_can_replace_the_current_fold_or_its_list(self):
        correct, size = 2**59 + 1, 2**60 + 3
        for outer in (dict, Counter):
            for target in ('fold', 'list'):
                for change in ('custom accept', 'custom veto', 'rounded'):
                    with self.subTest(outer=outer, target=target, change=change):
                        data = results(correct, size)
                        item = outer(data['accuracy_evidence'][0])
                        data['accuracy_evidence'][0] = item
                        calls = []

                        class Row(dict):
                            def __eq__(self, other):
                                calls.append(type(other))
                                return type(other) is dict and change != 'custom veto' and super().__eq__(other)

                        class Rows(list):
                            def __eq__(self, other):
                                calls.append(type(other))
                                return type(other) is list and change != 'custom veto' and super().__eq__(other)

                        row = item['fold_means'][0]
                        if change == 'rounded':
                            item['fold_means'] = Rows([row]) if target == 'list' else [Row(row)]

                        class Policy(str):
                            def __eq__(self, other):
                                if change == 'rounded':
                                    item['fold_means'] = [{**row, 'numerator': np.float64(correct)}]
                                elif target == 'list':
                                    item['fold_means'] = Rows([row])
                                else:
                                    item['fold_means'][0] = Row(row)
                                return super().__eq__(other)

                        item['policy'] = Policy(item['policy'])
                        if change == 'custom accept':
                            self.assertEqual(best_valid_candidate(data), 0)
                        else:
                            with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                                best_valid_candidate(data)
                        self.assertEqual(calls, [] if change == 'rounded' else [list if target == 'list' else dict])

    def test_earlier_fold_can_replace_a_later_comparison_protocol(self):
        correct, size = 2**59 + 1, 2**60 + 3
        for outer in (dict, Counter):
            for poison in (False, True):
                with self.subTest(outer=outer, poison=poison):
                    data = results(correct, size)
                    counts = [{'correct': correct, 'n_validation': size} for _ in range(2)]
                    item = outer(accuracy_evidence([counts]))
                    data['accuracy_evidence'][0] = item
                    first, second = item['fold_means']
                    calls = []

                    class Row(dict):
                        def __eq__(self, other):
                            calls.append(type(other))
                            return type(other) is dict and super().__eq__(other)

                    class Replace(int):
                        def __eq__(self, other):
                            if poison:
                                item['fold_means'][1] = {**second, 'numerator': np.float64(correct)}
                            else:
                                item['fold_means'][1] = Row(second)
                            return super().__eq__(other)

                    first['numerator'] = Replace(first['numerator'])
                    if poison:
                        item['fold_means'][1] = Row(second)
                        with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                            best_valid_candidate(data)
                        self.assertEqual(calls, [])
                    else:
                        self.assertEqual(best_valid_candidate(data), 0)
                        self.assertEqual(calls, [dict])

    def test_replaced_key_preserves_native_probes(self):
        size = 2**60 + 3

        def case(correct, container, target, rounded, accept_on):
            data = results(correct, size)
            item = data['accuracy_evidence'][0]
            events = []

            class Field(str):
                def __hash__(self):
                    events.append('hash')
                    return str.__hash__(self)

                def __eq__(self, other):
                    events.append(type(other))
                    return (type(other) is str and events.count(str) == accept_on
                            and str.__eq__(self, other))

            if target == 'fold_means':
                data['accuracy_evidence'][0] = item = container(item)

                class Policy(str):
                    def __eq__(self, other):
                        rows = item.pop('fold_means')
                        if rounded:
                            rows[0]['denominator'] = np.float64(size)
                        item[Field('fold_means')] = rows
                        return super().__eq__(other)

                item['policy'] = Policy(item['policy'])
            else:
                item['fold_means'][0] = fold = container(item['fold_means'][0])

                class Replace(int):
                    def __eq__(self, other):
                        count = fold.pop('denominator')
                        fold[Field('denominator')] = np.float64(count) if rounded else count
                        return super().__eq__(other)

                fold['numerator'] = Replace(correct)
            return data, events

        for correct in (2, 2**59 + 1):
            for container in (dict, Counter):
                for target in ('fold_means', 'denominator'):
                    for rounded, accept_on in ((False, 1), (True, 1), (False, 2), (False, 0)):
                        with self.subTest(correct=correct, container=container, target=target,
                                          rounded=rounded, accept_on=accept_on):
                            data, native_events = case(correct, container, target, rounded, accept_on)
                            item = data['accuracy_evidence'][0]
                            accepted = not item != accuracy_evidence(item['counts'])
                            data, events = case(correct, container, target, rounded, accept_on)
                            if accepted:
                                self.assertEqual(best_valid_candidate(data), 0)
                            else:
                                with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                                    best_valid_candidate(data)
                            self.assertEqual(events, native_events)

    def test_replaced_key_probes_under_fixed_hash_seeds(self):
        name = Path(__file__).stem + '.ExactScoreCallbackTests.test_replaced_key_preserves_native_probes'
        for seed in ('0', '20'):
            with self.subTest(seed=seed):
                environment = {**os.environ, 'PYTHONHASHSEED': seed,
                               'PYTHONPATH': os.pathsep.join(str(Path(p).resolve()) for p in sys.path)}
                run = subprocess.run([sys.executable, '-B', '-m', 'unittest', name], env=environment,
                                     cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_fold_lookup_observes_native_size_and_missing_key_rules(self):
        correct, size = 2**59 + 1, 2**60 + 3
        for container in (dict, Counter):
            for change in ('initial extra', 'append', 'consume self', 'consume next', 'rename next'):
                with self.subTest(container=container, change=change):
                    def case():
                        data = results(correct, size)
                        item = data['accuracy_evidence'][0]
                        item['fold_means'][0] = fold = container(item['fold_means'][0])
                        calls = []

                        class Resize(int):
                            def __eq__(self, other):
                                calls.append(type(other))
                                if change == 'append':
                                    fold['extra'] = 0
                                elif change == 'consume self':
                                    del fold['numerator']
                                elif change == 'consume next':
                                    del fold['denominator']
                                elif change == 'rename next':
                                    fold['extra'] = fold.pop('denominator')
                                return super().__eq__(other)

                        fold['numerator'] = Resize(correct)
                        if change == 'initial extra':
                            fold['extra'] = 0
                        return data, calls

                    data, native_calls = case()
                    item = data['accuracy_evidence'][0]
                    accepted = not item != accuracy_evidence(item['counts'])
                    data, calls = case()
                    if accepted:
                        self.assertEqual(best_valid_candidate(data), 0)
                    else:
                        with self.assertRaisesRegex(ValueError, 'does not match its counts'):
                            best_valid_candidate(data)
                    self.assertEqual(calls, native_calls)
