"""NDCG@10 objectives for equations, and an exact sweep over one affine constant."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from bm26.config import QueryWeighting
from bm26.grammar import CompiledEquation
from bm26.index import InvertedIndex, PostingPlan
from bm26.metrics import dcg_at_k, per_query_ndcg

FloatArray = NDArray[np.float64]
Qrels = Mapping[str, Mapping[str, float]]

_SWEEP_CHUNK_CELLS = 2_000_000


def rank_frame(frame: pd.DataFrame, scores: FloatArray) -> dict[str, list[str]]:
    """Rank each query's candidate rows by (-score, doc_id)."""
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(frame),) or not np.all(np.isfinite(values)):
        msg = "Need exactly one finite score per candidate row."
        raise ValueError(msg)
    ranked = pd.DataFrame(
        {
            "query_id": frame["query_id"].to_numpy(),
            "doc_id": frame["doc_id"].to_numpy(),
            "negated": -values,
        }
    ).sort_values(["negated", "doc_id"], kind="stable")
    return {
        str(qid): [str(d) for d in group] for qid, group in ranked.groupby("query_id")["doc_id"]
    }


def complete_rankings(
    query_ids: Collection[str], rankings: Mapping[str, Sequence[str]]
) -> dict[str, list[str]]:
    """Give an explicit empty ranking to queries for which nothing was retrieved."""
    return {qid: list(rankings.get(qid, ())) for qid in query_ids}


def mean_ndcg(qrels: Qrels, rankings: Mapping[str, Sequence[str]]) -> float:
    """Return mean NDCG@10 over queries that have a relevant document."""
    scores = per_query_ndcg(qrels, complete_rankings(qrels.keys(), rankings))
    if not scores:
        msg = "No query has a positive relevance judgment."
        raise ValueError(msg)
    return float(np.mean(list(scores.values())))


class Objective(Protocol):
    """Maps a compiled equation to NDCG@10 on each source dataset."""

    def __call__(self, equation: CompiledEquation, features: Sequence[str]) -> dict[str, float]:
        """Return NDCG@10 by dataset, or zeros if the equation is not finite."""
        ...


class FullIndexObjective:
    """Full-index retrieval NDCG@10 of a per-term equation; no candidate pool is frozen."""

    def __init__(self) -> None:
        self._splits: dict[str, tuple[PostingPlan, Qrels]] = {}

    def add(
        self,
        name: str,
        index: InvertedIndex,
        queries: Mapping[str, str],
        qrels: Qrels,
        *,
        weighting: QueryWeighting = "binary",
        excluded: Mapping[str, Collection[str]] | None = None,
    ) -> None:
        """Add a dataset, planning its postings once for all later evaluations."""
        if name in self._splits:
            msg = f"Dataset {name!r} was already added."
            raise ValueError(msg)
        plan = PostingPlan(index, queries, weighting=weighting, excluded=excluded)
        self._splits[name] = (plan, qrels)

    def __call__(self, equation: CompiledEquation, features: Sequence[str]) -> dict[str, float]:
        """Return NDCG@10 by dataset, or zeros if the equation is not finite."""
        result = {}
        for name, (plan, qrels) in self._splits.items():
            values = plan.evaluate(equation, features)
            finite = bool(np.all(np.isfinite(values)))
            result[name] = mean_ndcg(qrels, plan.rank(values, 10)) if finite else 0.0
        return result


@dataclass(frozen=True, slots=True)
class PoolSplit:
    """A scored candidate pool with the relevance judgments of its queries."""

    name: str
    frame: pd.DataFrame
    qrels: Qrels


class RerankObjective:
    """Reranking NDCG@10 of a document-level equation on fixed candidate pools."""

    def __init__(self, splits: Sequence[PoolSplit]) -> None:
        self._splits = tuple(splits)

    def __call__(self, equation: CompiledEquation, features: Sequence[str]) -> dict[str, float]:
        """Return NDCG@10 by dataset, or zeros if the equation is not finite."""
        result = {}
        for split in self._splits:
            scores = np.broadcast_to(
                equation(*(split.frame[f].to_numpy(dtype=np.float64) for f in features)),
                (len(split.frame),),
            )
            finite = bool(np.all(np.isfinite(scores)))
            result[split.name] = (
                mean_ndcg(split.qrels, rank_frame(split.frame, scores)) if finite else 0.0
            )
        return result


def macro_average(by_dataset: Mapping[str, float]) -> float:
    """Average datasets with equal weight, so that larger ones do not dominate."""
    return float(np.mean(list(by_dataset.values())))


# --------------------------------------------------------------------- exact affine sweep


@dataclass(frozen=True, slots=True)
class AffineQuery:
    """Candidate scores base + alpha * slope of one query, in ascending document-ID order."""

    base: FloatArray
    slope: FloatArray
    gains: FloatArray
    ideal_dcg: float


class AffineSweepResult(BaseModel):
    """An open interval of alpha on which macro NDCG is constant and maximal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Midpoint of the interval, as far as possible from any change of ranking.
    alpha: float
    ndcg: float
    interval_low: float
    interval_high: float
    num_breakpoints: int


def affine_queries(
    frame: pd.DataFrame, qrels: Qrels, base: FloatArray, slope: FloatArray, k: int = 10
) -> list[AffineQuery]:
    """Split candidate rows into sweep inputs, skipping queries without relevant documents."""
    table = pd.DataFrame(
        {
            "query_id": frame["query_id"].to_numpy(),
            "doc_id": frame["doc_id"].to_numpy(),
            "base": base,
            "slope": slope,
        }
    ).sort_values("doc_id")
    groups = {str(qid): group for qid, group in table.groupby("query_id")}
    result = []
    for qid, judged in qrels.items():
        ideal = np.sort(np.maximum(np.array(list(judged.values()), dtype=np.float64), 0.0))[::-1]
        ideal_dcg = dcg_at_k(ideal, k)
        if ideal_dcg <= 0.0:
            continue
        rows = groups.get(qid, table.iloc[:0])
        gains = np.array([max(judged.get(str(d), 0.0), 0.0) for d in rows["doc_id"]], dtype=float)
        result.append(
            AffineQuery(
                base=rows["base"].to_numpy(dtype=np.float64),
                slope=rows["slope"].to_numpy(dtype=np.float64),
                gains=gains,
                ideal_dcg=ideal_dcg,
            )
        )
    return result


def _query_steps(
    query: AffineQuery, low: float, high: float, k: int
) -> tuple[FloatArray, FloatArray]:
    """Return (breakpoints, NDCG on each interval between them) for one query."""
    base, slope, gains = query.base, query.slope, query.gains
    at_low, at_high = base + low * slope, base + high * slope
    if base.size > k:
        # Each line's extremes are at the endpoints. A document always below k others
        # can never enter the top k anywhere in the range.
        lower, upper = np.minimum(at_low, at_high), np.maximum(at_low, at_high)
        keep = upper >= np.partition(lower, -k)[-k]
        base, slope, gains = base[keep], slope[keep], gains[keep]
    if not np.any(gains > 0.0):
        return np.zeros(0), np.zeros(1)

    # Exchanging two documents with equal gain cannot change NDCG.
    left, right = np.triu_indices(base.size, k=1)
    matters = (gains[left] != gains[right]) & (slope[left] != slope[right])
    left, right = left[matters], right[matters]
    crossings = (base[right] - base[left]) / (slope[left] - slope[right])
    breakpoints = np.unique(crossings[(crossings > low) & (crossings < high)])

    edges = np.concatenate([[low], breakpoints, [high]])
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    discounts = 1.0 / np.log2(np.arange(2, min(k, base.size) + 2))
    values = np.empty(midpoints.size)
    chunk = max(1, _SWEEP_CHUNK_CELLS // base.size)
    for start in range(0, midpoints.size, chunk):
        alphas = midpoints[start : start + chunk, None]
        order = np.argsort(-(base + alphas * slope), axis=1, kind="stable")[:, :k]
        values[start : start + chunk] = gains[order] @ discounts
    return breakpoints, values / query.ideal_dcg


def affine_ndcg_sweep(
    datasets: Sequence[Sequence[AffineQuery]], low: float, high: float, k: int = 10
) -> AffineSweepResult:
    """Maximize macro NDCG@k of base + alpha * slope exactly over alpha in [low, high].

    Rankings change only where two score lines cross, so NDCG is piecewise constant and
    the best interval can be found by enumeration. Isolated crossing points, where
    documents tie exactly, are not candidates: floating-point scoring cannot hit them.
    """
    if not low < high:
        msg = "Need low < high."
        raise ValueError(msg)
    if not datasets or not all(datasets):
        msg = "Every dataset needs at least one query with a relevant document."
        raise ValueError(msg)
    start_value = 0.0
    all_breakpoints, all_jumps = [], []
    for queries in datasets:
        weight = 1.0 / (len(datasets) * len(queries))
        for query in queries:
            breakpoints, values = _query_steps(query, low, high, k)
            start_value += weight * float(values[0])
            all_breakpoints.append(breakpoints)
            all_jumps.append(weight * np.diff(values))
    breakpoints = np.concatenate(all_breakpoints)
    order = np.argsort(breakpoints, kind="stable")
    breakpoints = breakpoints[order]
    values = start_value + np.concatenate([[0.0], np.cumsum(np.concatenate(all_jumps)[order])])

    edges = np.concatenate([[low], breakpoints, [high]])
    widths = np.diff(edges)
    values = np.where(widths > 1e-12 * (high - low), values, -np.inf)
    tied = np.flatnonzero(values >= values.max() - 1e-12)
    best = int(tied[np.argmax(widths[tied])])
    return AffineSweepResult(
        alpha=float(0.5 * (edges[best] + edges[best + 1])),
        ndcg=float(values[best]),
        interval_low=float(edges[best]),
        interval_high=float(edges[best + 1]),
        num_breakpoints=int(breakpoints.size),
    )
