"""Metrics checked against hand-computed TREC values."""

import math
from collections.abc import Callable
from itertools import product

import numpy as np
import pytest
from numpy.typing import NDArray

from bm26.metrics import (
    compute_candidate_oracle_ndcg,
    dcg_at_k,
    evaluate_rankings,
    holm_bonferroni,
    mrr_at_k,
    ndcg_at_k,
    paired_significance_test,
    per_query_candidate_oracle_ndcg,
    per_query_ndcg,
    recall_at_k,
)

LOG3 = math.log2(3)


def arr(*values: float) -> NDArray[np.float64]:
    return np.array(values, dtype=np.float64)


def test_dcg_uses_linear_gains_and_ignores_negative_grades() -> None:
    assert dcg_at_k(arr(3, 2, 1), 10) == pytest.approx(3 + 2 / LOG3 + 1 / 2)
    assert dcg_at_k(arr(-1, 2), 10) == pytest.approx(2 / LOG3)
    assert dcg_at_k(arr(3, 2, 1), 1) == 3.0
    assert dcg_at_k(arr(), 10) == 0.0
    assert dcg_at_k(arr(1), 0) == 0.0


def test_ndcg_matches_trec_for_reversed_graded_pair() -> None:
    value = ndcg_at_k(arr(1, 2), arr(2, 1))
    assert value == pytest.approx((1 + 2 / LOG3) / (2 + 1 / LOG3))
    assert value == pytest.approx(0.8597, abs=5e-5)


def test_ndcg_ideal_is_cut_at_k_and_handles_no_relevant() -> None:
    assert ndcg_at_k(arr(1), arr(1, 1, 1), k=1) == 1.0
    assert ndcg_at_k(arr(1, 1), arr(0, -1)) == 0.0


def test_mrr_and_recall_respect_cutoff() -> None:
    assert mrr_at_k(arr(0, -1, 2)) == pytest.approx(1 / 3)
    assert mrr_at_k(arr(0, 0, 1), k=2) == 0.0
    assert recall_at_k(arr(1, 0, 1), total_relevant=4, k=2) == 0.25
    assert recall_at_k(arr(1), total_relevant=0) == 0.0


@pytest.mark.parametrize(
    "function",
    [per_query_ndcg, evaluate_rankings, compute_candidate_oracle_ndcg],
)
def test_duplicate_documents_are_rejected(function: Callable[..., object]) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        function({"q": {"a": 1.0}}, {"q": ["a", "a"]})


def test_missing_ranking_is_an_error_but_empty_ranking_scores_zero() -> None:
    qrels = {"q1": {"a": 1.0}, "q2": {"b": 1.0}}
    with pytest.raises(ValueError, match="q2"):
        per_query_ndcg(qrels, {"q1": ["a"]})
    assert per_query_ndcg(qrels, {"q1": ["a"], "q2": []}) == {"q1": 1.0, "q2": 0.0}


def test_evaluate_rankings_averages_only_queries_with_positives() -> None:
    qrels = {"q1": {"a": 2.0, "b": 1.0, "c": -1.0}, "q2": {"x": 1.0}, "q3": {"x": 0.0}}
    metrics = evaluate_rankings(qrels, {"q1": ["b", "a"], "q2": ["y", "x"]})
    q1 = (1 + 2 / LOG3) / (2 + 1 / LOG3)
    assert metrics.num_queries == 2
    assert metrics.ndcg_at_10 == pytest.approx((q1 + 1 / LOG3) / 2)
    assert metrics.mrr_at_10 == pytest.approx(0.75)
    assert metrics.recall_at_100 == 1.0


def test_evaluation_without_positives_is_an_error() -> None:
    with pytest.raises(ValueError, match="positive"):
        evaluate_rankings({"q": {"a": 0.0}}, {"q": ["a"]})
    with pytest.raises(ValueError, match="positive"):
        compute_candidate_oracle_ndcg({}, {})


def test_candidate_oracle_sorts_pool_against_full_ideal() -> None:
    qrels = {"q1": {"a": 2.0, "b": 1.0}, "q2": {"c": 1.0}}
    # q1 is missing its best document; q2's pool order must not matter.
    pools = {"q1": ["z", "b"], "q2": ["z", "c"]}
    per_query = per_query_candidate_oracle_ndcg(qrels, pools)
    assert per_query["q1"] == pytest.approx(1 / (2 + 1 / LOG3))
    assert per_query["q2"] == 1.0
    assert compute_candidate_oracle_ndcg(qrels, pools) == pytest.approx((per_query["q1"] + 1.0) / 2)


def test_paired_test_requires_identical_queries() -> None:
    with pytest.raises(ValueError, match="differ"):
        paired_significance_test({"a": 1.0, "b": 0.0}, {"a": 1.0})
    with pytest.raises(ValueError, match="empty"):
        paired_significance_test({}, {})
    with pytest.raises(ValueError, match="finite"):
        paired_significance_test({"a": math.nan}, {"a": 1.0})


def test_randomization_p_value_matches_exact_enumeration() -> None:
    diffs = np.array([0.3, 0.1, 0.25, -0.05, 0.2, 0.15])
    extreme = [
        abs(np.dot(signs, diffs)) >= abs(diffs.sum()) - 1e-12
        for signs in product([-1.0, 1.0], repeat=diffs.size)
    ]
    exact = float(np.mean(extreme))
    baseline = {str(i): 0.5 for i in range(diffs.size)}
    candidate = {str(i): 0.5 + d for i, d in enumerate(diffs)}
    result = paired_significance_test(baseline, candidate, n_resamples=40_000)
    assert result.p_value == pytest.approx(exact, abs=0.01)
    assert result.delta == pytest.approx(diffs.mean())
    assert (result.wins, result.ties, result.losses) == (5, 0, 1)
    assert result.ci_low < result.delta < result.ci_high


def test_identical_rankers_are_not_significant() -> None:
    scores = {str(i): i / 10 for i in range(10)}
    result = paired_significance_test(scores, scores)
    assert result.p_value == 1.0
    assert (result.ci_low, result.ci_high) == (0.0, 0.0)
    assert (result.wins, result.ties, result.losses) == (0, 10, 0)


def test_paired_test_is_deterministic_and_never_reports_zero_p() -> None:
    baseline = {str(i): 0.0 for i in range(50)}
    candidate = {str(i): 1.0 for i in range(50)}
    first = paired_significance_test(baseline, candidate, n_resamples=1500)
    assert first == paired_significance_test(baseline, candidate, n_resamples=1500)
    assert first.p_value == pytest.approx(1 / 1501)


def test_holm_bonferroni_step_down() -> None:
    adjusted = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert list(adjusted) == ["a", "b", "c", "d"]
    assert adjusted == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
    assert holm_bonferroni({"a": 0.9, "b": 0.8}) == {"a": 1.0, "b": 1.0}
    assert holm_bonferroni({}) == {}
    with pytest.raises(ValueError, match="p-value"):
        holm_bonferroni({"a": math.nan})
