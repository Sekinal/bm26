"""Exact TREC-style information retrieval evaluation metrics and significance testing."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from beartype import beartype
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

# Per-query differences (and resampled means) closer than this are treated as equal.
_TIE_TOLERANCE = 1e-12
_RESAMPLE_CHUNK = 1000


class RankingMetrics(BaseModel):
    """Aggregated retrieval metrics across a query set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ndcg_at_10: float
    mrr_at_10: float
    recall_at_100: float
    num_queries: int


class PairedComparison(BaseModel):
    """Paired comparison of a candidate ranker against a baseline on identical queries.

    `p_value` comes from the two-sided sign-flip randomization test; the confidence
    interval is a paired percentile bootstrap of the mean difference.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_mean: float
    candidate_mean: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    wins: int
    ties: int
    losses: int
    num_queries: int
    n_resamples: int


@beartype
def dcg_at_k(relevances: NDArray[np.float64], k: int) -> float:
    """Compute DCG at cutoff k with TREC linear gains (negative grades contribute zero)."""
    if k <= 0 or relevances.size == 0:
        return 0.0
    gains = np.maximum(relevances[:k], 0.0)
    discounts = np.log2(np.arange(2, gains.size + 2, dtype=np.float64))
    return float(np.sum(gains / discounts))


@beartype
def ndcg_at_k(
    ranked_relevances: NDArray[np.float64],
    ideal_relevances: NDArray[np.float64],
    k: int = 10,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at cutoff k."""
    idcg = dcg_at_k(np.sort(ideal_relevances)[::-1], k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(ranked_relevances, k) / idcg


@beartype
def mrr_at_k(ranked_relevances: NDArray[np.float64], k: int = 10) -> float:
    """Compute Reciprocal Rank at cutoff k (first strictly positive relevance)."""
    hits = np.flatnonzero(ranked_relevances[:k] > 0.0)
    if hits.size == 0:
        return 0.0
    return float(1.0 / (int(hits[0]) + 1))


@beartype
def recall_at_k(
    ranked_relevances: NDArray[np.float64],
    total_relevant: int,
    k: int = 100,
) -> float:
    """Compute Recall at cutoff k."""
    if total_relevant <= 0:
        return 0.0
    hits = int(np.count_nonzero(ranked_relevances[:k] > 0.0))
    return float(hits / total_relevant)


def _judged_relevances(
    qrels: Mapping[str, Mapping[str, float]],
    rankings: Mapping[str, Sequence[str]],
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Return (ranked, positive) relevances for each query with a relevant document.

    Every such query must be present in `rankings`; a ranker that found nothing has to
    say so with an empty sequence, so that missing output is never mistaken for a zero.
    """
    result: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for qid, rel_map in qrels.items():
        positives = np.array([v for v in rel_map.values() if v > 0.0], dtype=np.float64)
        if positives.size == 0:
            continue
        if qid not in rankings:
            msg = f"No ranking supplied for judged query {qid!r}."
            raise ValueError(msg)
        doc_ids = rankings[qid]
        if len(set(doc_ids)) != len(doc_ids):
            msg = f"Ranking for query {qid!r} contains duplicate document IDs."
            raise ValueError(msg)
        ranked = np.array([float(rel_map.get(d, 0.0)) for d in doc_ids], dtype=np.float64)
        result[qid] = (ranked, positives)
    return result


def per_query_ndcg(
    qrels: Mapping[str, Mapping[str, float]],
    rankings: Mapping[str, Sequence[str]],
    k: int = 10,
) -> dict[str, float]:
    """Compute NDCG@k for every query with at least one relevant document."""
    return {
        qid: ndcg_at_k(ranked, positives, k=k)
        for qid, (ranked, positives) in _judged_relevances(qrels, rankings).items()
    }


def evaluate_rankings(
    qrels: Mapping[str, Mapping[str, float]],
    rankings: Mapping[str, Sequence[str]],
) -> RankingMetrics:
    """Evaluate a full set of query rankings against ground-truth qrels."""
    judged = list(_judged_relevances(qrels, rankings).values())
    if not judged:
        msg = "No query has a positive relevance judgment; nothing to evaluate."
        raise ValueError(msg)
    return RankingMetrics(
        ndcg_at_10=float(np.mean([ndcg_at_k(r, pos, k=10) for r, pos in judged])),
        mrr_at_10=float(np.mean([mrr_at_k(r, k=10) for r, _ in judged])),
        recall_at_100=float(np.mean([recall_at_k(r, int(pos.size), k=100) for r, pos in judged])),
        num_queries=len(judged),
    )


def per_query_candidate_oracle_ndcg(
    qrels: Mapping[str, Mapping[str, float]],
    candidate_pools: Mapping[str, Sequence[str]],
    k: int = 10,
) -> dict[str, float]:
    """Compute the best NDCG@k any reranker could reach on each query's candidate pool."""
    return {
        qid: ndcg_at_k(np.sort(pool)[::-1], positives, k=k)
        for qid, (pool, positives) in _judged_relevances(qrels, candidate_pools).items()
    }


def compute_candidate_oracle_ndcg(
    qrels: Mapping[str, Mapping[str, float]],
    candidate_pools: Mapping[str, Sequence[str]],
    k: int = 10,
) -> float:
    """Compute the mean oracle NDCG@k: the reranking ceiling of the candidate pools."""
    scores = per_query_candidate_oracle_ndcg(qrels, candidate_pools, k=k)
    if not scores:
        msg = "No query has a positive relevance judgment; nothing to evaluate."
        raise ValueError(msg)
    return float(np.mean(list(scores.values())))


def paired_significance_test(
    baseline_scores: Mapping[str, float],
    candidate_scores: Mapping[str, float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> PairedComparison:
    """Compare two rankers query by query; both must cover the same query IDs."""
    if n_resamples < 1:
        msg = "n_resamples must be positive."
        raise ValueError(msg)
    if baseline_scores.keys() != candidate_scores.keys():
        only_base = sorted(baseline_scores.keys() - candidate_scores.keys())
        only_cand = sorted(candidate_scores.keys() - baseline_scores.keys())
        msg = (
            f"Query ID sets differ: {len(only_base)} only in baseline {only_base[:5]}, "
            f"{len(only_cand)} only in candidate {only_cand[:5]}."
        )
        raise ValueError(msg)
    qids = sorted(baseline_scores)
    if not qids:
        msg = "Cannot compare rankers on an empty query set."
        raise ValueError(msg)

    base = np.array([baseline_scores[q] for q in qids], dtype=np.float64)
    cand = np.array([candidate_scores[q] for q in qids], dtype=np.float64)
    diffs = cand - base
    if not np.all(np.isfinite(diffs)):
        msg = "Per-query scores must be finite."
        raise ValueError(msg)
    delta = float(diffs.mean())

    perm_rng, boot_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    n_extreme = 0
    boot_means: list[NDArray[np.float64]] = []
    # Chunked so memory stays flat for collections with thousands of queries.
    for start in range(0, n_resamples, _RESAMPLE_CHUNK):
        shape = (min(_RESAMPLE_CHUNK, n_resamples - start), diffs.size)
        signs = 2.0 * perm_rng.integers(0, 2, size=shape) - 1.0
        flipped = np.abs((signs * diffs).mean(axis=1))
        n_extreme += int(np.count_nonzero(flipped >= abs(delta) - _TIE_TOLERANCE))
        boot_means.append(diffs[boot_rng.integers(0, diffs.size, size=shape)].mean(axis=1))
    ci_low, ci_high = np.percentile(np.concatenate(boot_means), [2.5, 97.5])

    wins = int(np.count_nonzero(diffs > _TIE_TOLERANCE))
    losses = int(np.count_nonzero(diffs < -_TIE_TOLERANCE))
    return PairedComparison(
        baseline_mean=float(base.mean()),
        candidate_mean=float(cand.mean()),
        delta=delta,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=(1 + n_extreme) / (n_resamples + 1),
        wins=wins,
        ties=int(diffs.size) - wins - losses,
        losses=losses,
        num_queries=int(diffs.size),
        n_resamples=n_resamples,
    )


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Return Holm-Bonferroni adjusted p-values, keyed and ordered like the input."""
    for name, p in p_values.items():
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            msg = f"p-value for {name!r} must lie in [0, 1], got {p}."
            raise ValueError(msg)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, name in enumerate(sorted(p_values, key=lambda n: (p_values[n], n))):
        running_max = max(running_max, min(1.0, (len(p_values) - rank) * p_values[name]))
        adjusted[name] = running_max
    return {name: adjusted[name] for name in p_values}
