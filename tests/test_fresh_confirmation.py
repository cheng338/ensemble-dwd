"""Training-only iteration-cap confirmation with the fresh adaptive evaluator."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

EXAMPLES = str(Path(__file__).resolve().parents[1] / 'examples')
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import fresh_cv
import numerical_confirmation as confirmation
from adaptive_search import AdaptiveSearchConfig
from ensemble_dwd import EnsembleKernelDWD
from search_support import accuracy_evidence


def stage(parameters, correct):
    scores = np.asarray(correct) / 8
    return SimpleNamespace(cv_results_={
        'params': parameters, 'mean_test_score': scores,
        'split0_test_score': scores, 'split1_test_score': scores,
        'accuracy_evidence': [accuracy_evidence([[{'correct': n, 'n_validation': 8}] * 2] * 2)
                              for n in correct]},
        stage_summary_={'candidate_count': len(scores), 'diagnostics': [[] for _ in scores]})


@pytest.mark.parametrize('after, expected', [([7, 6], 'stable'), ([7, 7], 'needs_review')])
def test_fresh_confirmation_retains_exact_order_and_original_cap(tmp_path, monkeypatch, after, expected):
    model = Pipeline([('ensemble', EnsembleKernelDWD(max_iter=3, random_state=17))])
    parameters = [{'ensemble__lambd': value} for value in (.5, 1., 2.)]
    baseline = stage(parameters, [4, 6, 7])
    rows = [{'stage': 'coarse', 'stage_index': index, 'params': params}
            for index, params in enumerate(parameters)]
    X, y = np.arange(16).reshape(-1, 1), np.arange(16) % 2
    folds = [(np.arange(8), np.arange(8, 16)), (np.arange(8, 16), np.arange(8))]
    seeds = (11, 17)

    def evaluate(higher, candidates, train_X, train_y, fixed_folds, **options):
        assert higher.get_params()['ensemble__max_iter'] == 6
        assert candidates == [parameters[2], parameters[1]]
        assert train_X is X and train_y is y and fixed_folds is folds
        assert options['cv_seeds'] == seeds and options['seed_parameter'] == 'ensemble__random_state'
        assert options['jobs'] == 2 and options['error_policy'] == 'raise'
        return stage(candidates, after)

    def unexpected_checkpoint(*args, **kwargs):
        pytest.fail('Fresh confirmation entered checkpoint identity or admission.')

    monkeypatch.setattr(fresh_cv, 'fresh_stage_search', evaluate)
    for name in ('CheckpointedCV', 'parameter_hash', 'check_frozen_policy', '_snapshot_inputs'):
        monkeypatch.setattr(confirmation, name, unexpected_checkpoint)
    report = confirmation.run_numerical_confirmation(
        pipeline=model, results=baseline.cv_results_, rows=rows, searches={'coarse': baseline},
        folds=folds, X=X, y=y, run_dir=tmp_path, checkpointing=False,
        config=confirmation.NumericalConfirmationConfig(6, top_k=2), search_config=AdaptiveSearchConfig(),
        jobs=2, error_policy='raise', cv_seeds=seeds, seed_parameter='ensemble__random_state')

    assert model.get_params()['ensemble__max_iter'] == 3
    assert report['state'] == expected and report['comparison'] == 'exact_accuracy_counts'
    assert report['shortlist_indices'] == [2, 1]
    assert not report['held_out_scored'] and not report['final_refit_performed']
    assert report['stage_summary']['candidate_count'] == 2
    assert 'checkpoint_summary' not in report and 'parent_identity_sha256' not in report
    assert list(tmp_path.iterdir()) == []
