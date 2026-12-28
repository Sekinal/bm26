"""BM26-GraphAttn: relational evidence from explicit attention, without any transformer.

NanoHybrid v3 measures how well a document covers each query concept. GraphAttn measures
how these pieces of evidence are related inside one passage: whether they occur together,
whether semantic edges connect them, and in which order. Attention, graph transitions, and
bridges are closed-form linear algebra over static Potion vectors.

The graph is banded and never stored densely. All features depend on the query and one
document only. `run_graphattn_ablation` reranks the top candidates of the frozen NanoHybrid
v3 on the cached source pools, and never reads a target dataset.
"""

from __future__ import annotations

import gc
import json
import logging
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sympy as sp
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from bm26.config import (
    GRAPHATTN_FEATURES,
    DatasetSplitSpec,
    ExperimentMode,
    PolishConfig,
    PySRConfig,
)
from bm26.evaluate import MacroComparison, macro_significance_test
from bm26.evolve import (
    DistillationData,
    EquationRecord,
    RankingPairs,
    deduplicate_equations,
    is_valid_equation,
    polish_constants,
    polish_template,
    sample_ranking_pairs,
)
from bm26.grammar import (
    CompiledEquation,
    certify_nonnegative,
    compile_equation,
    equation_string,
    expression_complexity,
    feature_symbol,
    parse_equation,
    tidy_equation,
    tunable_constants,
)
from bm26.index import EPS, InvertedIndex, tokenize
from bm26.lexical_v2 import WINDOW, LexicalV2Batch, LexicalV2Extractor, window_spans
from bm26.metrics import per_query_ndcg
from bm26.micro_v3 import cascade_top_k
from bm26.objectives import (
    PoolSplit,
    Qrels,
    RerankObjective,
    complete_rankings,
    macro_average,
    rank_frame,
)
from bm26.static_v2 import RESIDUAL_THETA
from bm26.static_v3 import POOLS, PoolName, StaticBackend, select_pool
from bm26.v2_astra import AstraParameter
from bm26.v3_pipeline import (
    _METADATA_KEY,
    FeaturePoolSettings,
    FrozenNanoV3,
    V3Pipeline,
    _file_name,
    _full_union,
    _Lockable,
    equation_scores,
)

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
# Float32 in production and float64 in exactness tests; every kernel keeps its input's type.
Array = NDArray[Any]

GRAPH_MODE: ExperimentMode = "bm26_graphattn"
# What the extractor adds to `nano_v3`.
SIGNALS: tuple[str, ...] = GRAPHATTN_FEATURES[1:]
# Matched negative controls. They only ever replace the semantic bridges of a law.
CONTROLS: tuple[str, ...] = ("bridge_1_shuffled", "bridge_2_pos", "bridge_2_shuffled")
# Inputs of g in the anchored search B + g(...). The distilled feature is a separate track.
SEARCH_FEATURES: tuple[str, ...] = (
    "joint_coverage",
    "bridge_1",
    "bridge_2",
    "semantic_order",
    "attention_concentration",
)
MAX_FITTED_CONSTANTS = 4
SEARCH_ITERATIONS = 80
_TIE = 1e-12


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GraphAttnConfig(_Model):
    """Constants of the attention graph: design defaults, not fitted values."""

    # Largest distance of two connected tokens, in unfiltered positions.
    width: int = Field(default=8, ge=1)
    tau_g: float = Field(default=0.15, gt=0.0)
    lam: float = Field(default=4.0, gt=0.0)
    tau_q: float = Field(default=0.08, gt=0.0)
    window: int = Field(default=WINDOW, ge=2, le=WINDOW)
    # Only the graph is capped; every query token counts in all denominators.
    max_concepts: int = Field(default=8, ge=2)
    top_endpoints: int = Field(default=4, ge=1)
    theta: float = Field(default=RESIDUAL_THETA, ge=0.0, lt=1.0)
    # Of the shuffled negative control.
    seed: int = Field(default=42, ge=0)


class DistillConfig(_Model):
    """Training of the bilinear kernel of GraphAttn-Distill."""

    rank: int = Field(default=16, ge=1)
    # Scale of the kernel's correction next to the frozen score.
    gamma: float = Field(default=1.0, gt=0.0)
    epochs: int = Field(default=40, ge=1)
    batch_queries: int = Field(default=16, ge=1)
    learning_rate: float = Field(default=0.005, gt=0.0)
    l2: float = Field(default=1e-4, ge=0.0)
    folds: int = Field(default=5, ge=2)
    # Share of the fitting queries that picks the epoch.
    validation_share: float = Field(default=0.15, gt=0.0, lt=1.0)
    seed: int = Field(default=42, ge=0)


# ------------------------------------------------------------------------- banded graphs


def edge_support(
    pos: IntArray, valid: BoolArray, field: Array, width: int
) -> tuple[BoolArray, IntArray]:
    """Return which slots (j, j + h) are connected, and their distance; both [B, N, width].

    Slots are the occurrences of a passage in reading order. As stopwords have no slot, the
    distance can exceed h, but never fall below it.
    """
    keep = np.zeros((*pos.shape, width), dtype=np.bool_)
    gaps = np.zeros((*pos.shape, width), dtype=np.int64)
    for h in range(1, min(width, pos.shape[1] - 1) + 1):
        gap = pos[:, h:] - pos[:, :-h]
        gaps[:, :-h, h - 1] = gap
        keep[:, :-h, h - 1] = (
            valid[:, :-h]
            & valid[:, h:]
            & (field[:, :-h] == field[:, h:])
            & (gap > 0)
            & (gap <= width)
        )
    return keep, gaps


def edge_similarity(vectors: Array, width: int) -> Array:
    """Return the inner products of slots (j, j + h) as [B, N, width]; [B, N, d] goes in."""
    result = np.zeros((*vectors.shape[:2], width), dtype=vectors.dtype)
    for h in range(1, min(width, vectors.shape[1] - 1) + 1):
        result[:, :-h, h - 1] = np.einsum("bnd,bnd->bn", vectors[:, :-h], vectors[:, h:])
    return result


def affinity_bands(
    similarity: Array, keep: BoolArray, gap: IntArray, tau: float, lam: float
) -> Array:
    """Return exp((similarity - 1) / tau - gap / lam) on the support, and 0 elsewhere.

    The -1 cancels in the row normalization and only keeps the exponent small.
    """
    exponent = (similarity - 1.0) / tau - gap / lam
    result: Array = np.where(keep, np.exp(np.where(keep, exponent, 0.0)), 0.0)
    return result.astype(similarity.dtype)


def graph_bands(
    vectors: Array,
    pos: IntArray,
    valid: BoolArray,
    field: Array,
    width: int = 8,
    tau: float = 0.15,
    lam: float = 4.0,
) -> Array:
    """Return the upper bands W[:, j, h - 1] = affinity(j, j + h) of the semantic graph."""
    keep, gap = edge_support(pos, valid, field, width)
    return affinity_bands(edge_similarity(vectors, width), keep, gap, tau, lam)


def position_only_bands(
    pos: IntArray,
    valid: BoolArray,
    field: Array,
    width: int = 8,
    lam: float = 4.0,
    dtype: type[np.floating[Any]] = np.float32,
) -> Array:
    """Return the bands of the same edges, weighted by distance alone."""
    keep, gap = edge_support(pos, valid, field, width)
    return affinity_bands(np.ones(keep.shape, dtype=dtype), keep, gap, 1.0, lam)


def shuffle_within_lags(similarity: Array, keep: BoolArray, keys: FloatArray) -> Array:
    """Permute the similarities of connected pairs within each band of each passage.

    The support, the distances, and each band's similarity distribution stay the same; only
    which edge carries which similarity is lost. `keys` holds one random number per entry.
    """
    source = np.argsort(np.where(keep, keys, np.inf), axis=1, kind="stable")
    target = np.argsort(~keep, axis=1, kind="stable")
    result = similarity.copy()
    np.put_along_axis(result, target, np.take_along_axis(similarity, source, axis=1), axis=1)
    return result


def band_operator(bands: Array) -> tuple[Callable[[Array], Array], Array]:
    """Return (X -> G X, diagonal of G^2) for the row-normalized graph G of upper bands.

    `bands` is [B, N, b] with zeros wherever j + h leaves the passage. Isolated nodes have
    zero rows. X is [B, N, M]. Neither result materializes an N x N matrix.
    """
    width = min(bands.shape[2], max(bands.shape[1] - 1, 0))
    degree = bands.sum(axis=2)
    for h in range(1, width + 1):
        degree[:, h:] += bands[:, :-h, h - 1]
    inverse = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0.0)

    def step(x: Array) -> Array:
        y = np.zeros_like(x)
        for h in range(1, width + 1):
            w = bands[:, :-h, h - 1, None]
            y[:, :-h] += w * x[:, h:]
            y[:, h:] += w * x[:, :-h]
        result: Array = y * inverse[:, :, None]
        return result

    # Associated exactly like two calls of `step`, so that a walk from a single position
    # cancels to zero bit by bit instead of leaving a rounding error.
    returns = np.zeros_like(degree)
    for h in range(1, width + 1):
        w = bands[:, :-h, h - 1]
        returns[:, :-h] += w * (w * inverse[:, h:])
        returns[:, h:] += w * (w * inverse[:, :-h])
    returns *= inverse
    return step, returns


def bridges(attention: Array, bands: Array) -> tuple[Array, Array, Array]:
    """Return (A A^T, A G A^T, A R(G) A^T) with R(G) = G^2 - diag(G^2), each [B, M, M].

    `attention` is A^T: [B, N, M] with one column per query concept.
    """
    step, returns = band_operator(bands)
    one = step(attention)
    two = step(one) - returns[:, :, None] * attention
    rows = attention.swapaxes(1, 2)
    return rows @ attention, rows @ one, rows @ two


def forward_attention(attention: Array, bands: Array) -> Array:
    """Return F_ik = a_i^T K+ a_k, where K+ holds the bands and only looks ahead."""
    ahead = np.zeros_like(attention)
    for h in range(1, min(bands.shape[2], attention.shape[1] - 1) + 1):
        ahead[:, :-h] += bands[:, :-h, h - 1, None] * attention[:, h:]
    result: Array = attention.swapaxes(1, 2) @ ahead
    return result


# ------------------------------------------------------------- attention and aggregation


def concept_evidence(similarity: Array, theta: float) -> FloatArray:
    """Return the confidence clip((s - theta) / (1 - theta), 0, 1) of v3."""
    result: FloatArray = np.clip((similarity.astype(np.float64) - theta) / (1.0 - theta), 0.0, 1.0)
    return result


def _pair_mass(weights: FloatArray) -> float:
    """Return the sum of w_i w_k over i < k."""
    return 0.5 * float(weights.sum() ** 2 - (weights**2).sum())


def joint_coverage(evidence: FloatArray, weights: FloatArray) -> FloatArray:
    """Return the weighted share of concept pairs explained together, in O(m) per passage.

    `evidence` is [..., m]. It uses sum_{i<k} x_i x_k = ((sum x)^2 - sum x^2) / 2.
    """
    if weights.size < 2:
        return np.zeros(evidence.shape[:-1])
    x = evidence * weights
    pairs = 0.5 * (x.sum(axis=-1) ** 2 - (x**2).sum(axis=-1))
    result: FloatArray = np.maximum(0.0, pairs) / (_pair_mass(weights) + EPS)
    return result


def token_attention(
    similarity: Array, valid: BoolArray, tau: float, top: int
) -> tuple[Array, FloatArray]:
    """Return (A^T, 1 - H / log n) of softmax attention over the valid nodes.

    Attention keeps each concept's `top` best positions, renormalized to one; ties go to
    earlier positions. The entropy H is that of the full distribution, before truncation.
    """
    logits = np.where(valid[:, :, None], similarity / tau, -np.inf).astype(similarity.dtype)
    peak = logits.max(axis=1, keepdims=True, initial=-np.inf)
    weights = np.exp(logits - np.where(np.isfinite(peak), peak, 0.0))
    total = weights.sum(axis=1, keepdims=True)
    full = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0.0)

    count = valid.sum(axis=1)
    entropy = -np.sum(full * np.log(np.where(full > 0.0, full, 1.0)), axis=1, dtype=np.float64)
    # A single node is trivially concentrated, which says nothing.
    scale = np.log(np.maximum(count, 2))[:, None]
    concentration = np.where(count[:, None] > 1, np.clip(1.0 - entropy / scale, 0.0, 1.0), 0.0)

    if full.shape[1] > top:
        best = np.argsort(-full, axis=1, kind="stable")[:, :top]
        kept = np.zeros_like(full)
        np.put_along_axis(kept, best, np.take_along_axis(full, best, axis=1), axis=1)
        mass = kept.sum(axis=1, keepdims=True)
        full = np.divide(kept, mass, out=np.zeros_like(kept), where=mass > 0.0)
    return full, concentration


def symmetric_excess(matrix: Array, control: Array | None = None) -> Array:
    """Return [sym(matrix - control)]_+, dropping differences within rounding error."""
    difference = matrix if control is None else matrix - control
    result = 0.5 * (difference + difference.swapaxes(1, 2))
    # Laws may take a square root, which would turn noise of 1e-8 into 1e-4.
    noise = 8.0 * np.finfo(result.dtype).eps
    excess: Array = np.where(result > noise, result, 0.0)
    return excess


def pair_average(
    matrix: Array, confidence: FloatArray, weights: FloatArray, pair_mass: float
) -> FloatArray:
    """Return P(X) = sum_{i<k} w_i w_k c_i c_k X_ik / (pair_mass + eps) per document.

    `pair_mass` covers the whole query, so concepts left out of the graph count as missing.
    """
    left, right = np.triu_indices(weights.size, k=1)
    gate = confidence[:, left] * confidence[:, right] * (weights[left] * weights[right])
    result: FloatArray = (gate * matrix[:, left, right]).sum(axis=1) / (pair_mass + EPS)
    return result


def semantic_order(
    forward: Array,
    confidence: FloatArray,
    weights: FloatArray,
    matched: BoolArray,
    pairs: IntArray,
    total: float,
) -> FloatArray:
    """Return the excess of forward over backward attention for consecutive concepts.

    `pairs` is [P, 2]. Pairs whose terms both occur in the document (`matched`, [B, M]) are
    left to `ordered_prox`. `total` is the sum of sqrt(w_i w_k) over all consecutive pairs.
    """
    left, right = pairs[:, 0], pairs[:, 1]
    # The backward attention R is the transpose of F.
    excess = np.maximum(0.0, forward[:, left, right] - forward[:, right, left])
    gate = confidence[:, left] * confidence[:, right] * ~(matched[:, left] & matched[:, right])
    share = np.sqrt(weights[left] * weights[right])
    result: FloatArray = (share * gate * excess).sum(axis=1) / (total + EPS)
    return result


# ------------------------------------------------------------------- distilled attention


@dataclass(frozen=True, slots=True)
class DistillExample:
    """Token similarities of one query's concepts with the passages of its candidates."""

    # Unit vectors of the concepts, [M, d], and their share of the query mass.
    concepts: Array
    weights: FloatArray
    # Unit vectors of the whole vocabulary, shared by all examples of a corpus.
    table: Array
    # Rows of `table` in each slot, [B, N]; arbitrary where `valid` is false.
    terms: IntArray
    valid: BoolArray
    similarity: Array


def _soft_maxsim(similarity: Array, valid: BoolArray, tau: float) -> tuple[Array, Array]:
    """Return (tau * log sum exp(s / tau) over valid nodes, the softmax); 0 without nodes."""
    logits = np.where(valid[:, :, None], similarity / tau, -np.inf).astype(similarity.dtype)
    peak = logits.max(axis=1, keepdims=True, initial=-np.inf)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    weights = np.exp(logits - peak)
    total = weights.sum(axis=1, keepdims=True)
    known = total > 0.0
    value = np.where(known, peak + np.log(np.where(known, total, 1.0)), 0.0)[:, 0]
    return tau * value, np.divide(weights, total, out=np.zeros_like(weights), where=known)


@dataclass(frozen=True, slots=True)
class BilinearKernel:
    """The asymmetric similarity s(q, d) = q^T d + (U^T q)^T (V^T d)."""

    u: Array
    v: Array

    @classmethod
    def initial(cls, dim: int, rank: int, seed: int = 42) -> BilinearKernel:
        """Return the identity kernel: U is random and V zero, so that V has a gradient."""
        u = np.random.default_rng(seed).normal(scale=dim**-0.5, size=(dim, rank))
        return cls(u.astype(np.float32), np.zeros((dim, rank), dtype=np.float32))

    def project(self, table: Array) -> Array:
        """Return V^T d for every row, which inference looks up instead of recomputing."""
        result: Array = table @ self.v
        return result

    def residual(self, example: DistillExample, tau: float, projected: Array) -> FloatArray:
        """Return the signed H_theta - H_0 per document; the length terms log n cancel."""
        correction = projected[example.terms] @ (example.concepts @ self.u).T
        learned, _ = _soft_maxsim(example.similarity + correction, example.valid, tau)
        base, _ = _soft_maxsim(example.similarity, example.valid, tau)
        result: FloatArray = (learned - base).astype(np.float64) @ example.weights
        return result


@dataclass(frozen=True, slots=True)
class DistillQuery:
    """One training query: its similarities and its teacher margins."""

    example: DistillExample
    # Compact vocabulary of the example: rows of its table, and the row in each slot.
    vectors: Array
    local: IntArray
    # Pairs of documents, of which the teacher prefers `left`.
    left: IntArray
    right: IntArray
    margin: FloatArray
    weight: FloatArray
    # Difference of the frozen scores of each pair.
    base: FloatArray

    @classmethod
    def build(
        cls, example: DistillExample, pairs: RankingPairs, scores: FloatArray
    ) -> DistillQuery:
        """Attach a query's pairs, whose rows refer to its own documents, and its scores."""
        used, local = np.unique(example.terms, return_inverse=True)
        return cls(
            example=example,
            vectors=example.table[used],
            local=local.reshape(example.terms.shape).astype(np.int64),
            left=pairs.left,
            right=pairs.right,
            margin=pairs.margin,
            weight=pairs.weight,
            base=scores[pairs.left] - scores[pairs.right],
        )


def margin_scale(queries: Sequence[DistillQuery]) -> float:
    """Return beta >= 0 that best maps teacher margins to differences of the frozen score."""
    cross = sum(float(q.weight @ (q.base * q.margin)) for q in queries)
    square = sum(float(q.weight @ q.margin**2) for q in queries)
    return max(0.0, cross / square) if square > 0.0 else 0.0


def _query_loss(
    kernel: BilinearKernel, query: DistillQuery, tau: float, gamma: float, beta: float
) -> tuple[float, Array, Array]:
    """Return a query's weighted squared margin error and its gradient in U and V."""
    example = query.example
    left, right = query.left, query.right
    by_concept = example.concepts @ kernel.u
    by_term = query.vectors @ kernel.v
    similarity = example.similarity + by_term[query.local] @ by_concept.T
    learned, attention = _soft_maxsim(similarity, example.valid, tau)
    base, _ = _soft_maxsim(example.similarity, example.valid, tau)
    residual = (learned - base).astype(np.float64) @ example.weights
    error = query.base + gamma * (residual[left] - residual[right]) - beta * query.margin

    slope = 2.0 * gamma * query.weight * error
    size = residual.size
    by_document = np.bincount(left, slope, size) - np.bincount(right, slope, size)
    # d loss / d s for every (document, node, concept), then summed over equal terms.
    flow = attention * by_document[:, None, None] * example.weights
    by_vocabulary = np.zeros((query.vectors.shape[0], flow.shape[2]), dtype=np.float64)
    np.add.at(by_vocabulary, query.local.ravel(), flow.reshape(-1, flow.shape[2]))
    return (
        float(query.weight @ error**2),
        example.concepts.T @ (by_vocabulary.T @ by_term),
        query.vectors.T @ (by_vocabulary @ by_concept),
    )


def distillation_loss(
    kernel: BilinearKernel,
    queries: Sequence[DistillQuery],
    tau: float,
    config: DistillConfig,
    beta: float,
) -> tuple[float, FloatArray, FloatArray]:
    """Return the regularized margin loss over some queries, with its gradient in U and V."""
    total = sum(float(q.weight.sum()) for q in queries)
    loss = config.l2 * float((kernel.u**2).sum() + (kernel.v**2).sum())
    grad_u = 2.0 * config.l2 * kernel.u.astype(np.float64)
    grad_v = 2.0 * config.l2 * kernel.v.astype(np.float64)
    if total > 0.0:
        for query in queries:
            value, du, dv = _query_loss(kernel, query, tau, config.gamma, beta)
            loss += value / total
            grad_u += du / total
            grad_v += dv / total
    return loss, grad_u, grad_v


def margin_error(
    residuals: Sequence[FloatArray], queries: Sequence[DistillQuery], gamma: float, beta: float
) -> float:
    """Return the weighted squared margin error of given residuals, without regularization."""
    total = error = 0.0
    for r, q in zip(residuals, queries, strict=True):
        delta = q.base + gamma * (r[q.left] - r[q.right]) - beta * q.margin
        error += float(q.weight @ delta**2)
        total += float(q.weight.sum())
    return error / total if total > 0.0 else 0.0


def _residuals(
    kernel: BilinearKernel, queries: Sequence[DistillQuery], tau: float
) -> list[FloatArray]:
    found = []
    for q in queries:
        compact = DistillExample(
            concepts=q.example.concepts,
            weights=q.example.weights,
            table=q.vectors,
            terms=q.local,
            valid=q.example.valid,
            similarity=q.example.similarity,
        )
        found.append(kernel.residual(compact, tau, kernel.project(q.vectors)))
    return found


def fit_kernel(
    queries: Sequence[DistillQuery], tau: float, config: DistillConfig
) -> BilinearKernel:
    """Fit U and V to teacher margins with Adam; held-out queries choose the epoch.

    Epoch 0, the identity, takes part in that choice. If no correction generalizes, none
    is learned.
    """
    usable = [q for q in queries if q.weight.sum() > 0.0]
    if not usable:
        msg = "No training query has a teacher margin."
        raise ValueError(msg)
    rng = np.random.default_rng(config.seed)
    order = rng.permutation(len(usable))
    held = min(max(1, round(config.validation_share * len(usable))), len(usable) - 1)
    validation = [usable[int(i)] for i in order[:held]]
    fitting = [usable[int(i)] for i in order[held:]]
    beta = margin_scale(fitting)

    best = kernel = BilinearKernel.initial(usable[0].vectors.shape[1], config.rank, config.seed)
    best_error = np.inf
    values = [kernel.u.astype(np.float64), kernel.v.astype(np.float64)]
    first = [np.zeros_like(x) for x in values]
    second = [np.zeros_like(x) for x in values]
    steps = 0
    for epoch in range(config.epochs + 1):
        if epoch:
            shuffled = rng.permutation(len(fitting))
            for start in range(0, len(fitting), config.batch_queries):
                batch = [fitting[int(i)] for i in shuffled[start : start + config.batch_queries]]
                _, *gradients = distillation_loss(kernel, batch, tau, config, beta)
                steps += 1
                for i, gradient in enumerate(gradients):
                    first[i] = 0.9 * first[i] + 0.1 * gradient
                    second[i] = 0.999 * second[i] + 0.001 * gradient**2
                    mean = first[i] / (1.0 - 0.9**steps)
                    spread = np.sqrt(second[i] / (1.0 - 0.999**steps))
                    values[i] = values[i] - config.learning_rate * mean / (spread + 1e-8)
                kernel = BilinearKernel(*(x.astype(np.float32) for x in values))
        # A single query leaves nothing to validate on, so the last epoch is kept.
        error = (
            margin_error(_residuals(kernel, validation, tau), validation, config.gamma, beta)
            if validation
            else -float(epoch)
        )
        if error < best_error:
            best, best_error = kernel, error
    return best


@dataclass(frozen=True, slots=True)
class CrossFit:
    """A kernel fitted on all queries, and predictions that never saw their own query."""

    kernel: BilinearKernel
    # Signed H_theta - H_0 of every query, from the fold that excludes it.
    out_of_fold: list[FloatArray]
    folds: IntArray
    identity_error: float
    out_of_fold_error: float


def assign_folds(texts: Sequence[str], folds: int, seed: int) -> IntArray:
    """Assign queries to folds at random; queries with equal tokens share one."""
    keys = [" ".join(tokenize(text)) for text in texts]
    names = sorted(set(keys))
    if len(names) < 2:
        msg = "Cross-fitting needs at least two distinct training queries."
        raise ValueError(msg)
    order = np.random.default_rng(seed).permutation(len(names))
    fold = {names[int(i)]: rank % min(folds, len(names)) for rank, i in enumerate(order)}
    return np.array([fold[key] for key in keys], dtype=np.int64)


def cross_fit(
    queries: Sequence[DistillQuery], texts: Sequence[str], tau: float, config: DistillConfig
) -> CrossFit:
    """Fit one kernel per fold for out-of-fold features, and one on everything for later use.

    A fold's kernel, margin scale, and early stopping use none of the queries it predicts.
    """
    folds = assign_folds(texts, config.folds, config.seed)
    found: list[FloatArray] = [np.zeros(0)] * len(queries)
    identity = learned = total = 0.0
    for fold in np.unique(folds):
        fitting = [q for q, f in zip(queries, folds, strict=True) if f != fold]
        rows = np.flatnonzero(folds == fold)
        held = [queries[int(i)] for i in rows]
        predictions = _residuals(fit_kernel(fitting, tau, config), held, tau)
        for i, prediction in zip(rows, predictions, strict=True):
            found[int(i)] = prediction
        beta = margin_scale(fitting)
        weight = sum(float(q.weight.sum()) for q in held)
        nothing = [np.zeros_like(p) for p in predictions]
        identity += weight * margin_error(nothing, held, config.gamma, beta)
        learned += weight * margin_error(predictions, held, config.gamma, beta)
        total += weight
    scale = max(total, EPS)
    return CrossFit(
        kernel=fit_kernel(queries, tau, config),
        out_of_fold=found,
        folds=folds,
        identity_error=identity / scale,
        out_of_fold_error=learned / scale,
    )


# --------------------------------------------------------------------------- extraction


class OccurrenceIndex:
    """All token occurrences by document in reading order, inverted from the postings."""

    def __init__(self, index: InvertedIndex) -> None:
        counts = np.diff(index._pos_offsets)
        posting = np.repeat(np.arange(counts.size), counts)
        within = np.arange(posting.size) - index._pos_offsets[:-1][posting]
        # A posting lists its title occurrences first.
        body = within >= (counts - index._post_tf_body)[posting]
        docs = index._post_docs[posting]
        terms = np.repeat(np.arange(len(index._vocab)), np.diff(index._term_offsets))[posting]
        places = index._positions + index._title_span[docs] * body
        order = np.lexsort((places, docs))
        self.terms: IntArray = terms[order].astype(np.int64)
        # Position in the unfiltered stream of title and body, as used by `window_spans`.
        self.places: IntArray = places[order].astype(np.int64)
        self.in_body: BoolArray = body[order]
        lengths = np.bincount(docs, minlength=index.num_docs)
        self.offsets: IntArray = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


@dataclass(frozen=True, slots=True)
class _Layout:
    """Everything about a document that no query changes."""

    first: int
    last: int
    # Occurrences of every v3 passage, relative to `first`: [W, 2].
    windows: IntArray
    # Similarity of each occurrence with the next ones.
    similarity: Array


# "joint" stops before the graph, "graph" computes all features of the laws, and "controls"
# adds the negative controls, which only the ablation needs.
Stage = Literal["joint", "graph", "controls"]


@dataclass(frozen=True, slots=True)
class GraphAttnBatch:
    """GraphAttn features of several candidates of one query, in input order."""

    columns: dict[str, FloatArray]
    # Query tokens that take part in the graph, and their confidence in each document.
    concepts: IntArray
    confidence: FloatArray
    # None if the graph was not built.
    example: DistillExample | None


class GraphAttnExtractor:
    """Extracts relational features of (query, document) pairs from static vectors only.

    Joint coverage takes the best of all v3 passages. The graph covers the best lexical
    passage, and its edges never cross the boundary between title and body.
    """

    def __init__(
        self,
        lexical: LexicalV2Extractor,
        potion: StaticBackend,
        config: GraphAttnConfig | None = None,
        *,
        kernel: BilinearKernel | None = None,
    ) -> None:
        self.config = config or GraphAttnConfig()
        self._lexical = lexical
        self._potion = potion
        self._occurrences = OccurrenceIndex(lexical.index)
        # Whole words on both sides, as for the residual features of v3.
        self._vectors = potion.encode(list(lexical.index._vocab))
        self._layouts: dict[int, _Layout] = {}
        self._kernel: BilinearKernel | None = None
        self._projected: Array | None = None
        self.use_kernel(kernel)

    @property
    def dim(self) -> int:
        """Dimension of the token vectors."""
        return self._potion.dim

    def use_kernel(self, kernel: BilinearKernel | None) -> None:
        """Set the kernel behind `distilled_residual`; without one, that feature is 0."""
        self._kernel = kernel
        self._projected = None if kernel is None else kernel.project(self._vectors)

    def _layout(self, doc: int) -> _Layout:
        if doc not in self._layouts:
            first, last = (int(x) for x in self._occurrences.offsets[doc : doc + 2])
            spans = np.array(window_spans(self._lexical.raw_length(doc)), dtype=np.int64)
            spans[:, 1] = np.minimum(spans[:, 1], spans[:, 0] + self.config.window)
            vectors = self._vectors[self._occurrences.terms[first:last]]
            self._layouts[doc] = _Layout(
                first=first,
                last=last,
                windows=np.searchsorted(self._occurrences.places[first:last], spans),
                similarity=edge_similarity(vectors[None], self.config.width)[0],
            )
        return self._layouts[doc]

    def extract_batch(
        self,
        query: str,
        doc_ids: Sequence[str],
        batch: LexicalV2Batch | None = None,
        *,
        stage: Stage = "graph",
    ) -> dict[str, FloatArray]:
        """Return the feature columns; `batch` may hold lexical features of the same rows."""
        return self.extract(query, doc_ids, batch, stage=stage).columns

    def extract(
        self,
        query: str,
        doc_ids: Sequence[str],
        batch: LexicalV2Batch | None = None,
        *,
        stage: Stage = "graph",
    ) -> GraphAttnBatch:
        """Return the features with the confidences and similarities behind them."""
        cfg = self.config
        n = len(doc_ids)
        names = (*SIGNALS, *CONTROLS) if stage == "controls" else SIGNALS
        columns = {name: np.zeros(n) for name in names}
        batch = batch or self._lexical.extract_batch(query, doc_ids)
        mass = batch.query.mass
        # The heaviest concepts, in query order.
        concepts = np.sort(np.argsort(-mass, kind="stable")[: cfg.max_concepts]).astype(np.int64)
        nothing = GraphAttnBatch(columns, concepts, np.zeros((n, concepts.size)), None)
        if n == 0 or mass.size == 0:
            return nothing
        weights = mass / float(mass.sum())
        layouts = [self._layout(int(d)) for d in self._lexical.doc_numbers(doc_ids)]
        sizes = np.array([layout.last - layout.first for layout in layouts], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        total = int(starts[-1])
        if total == 0:
            return nothing

        # Similarity of every occurrence with every query token; row `total` is padding.
        rows = np.concatenate([np.arange(layout.first, layout.last) for layout in layouts])
        terms = self._occurrences.terms[rows]
        queries = self._potion.encode(batch.query.tokens)
        similarity = self._similarity(terms, batch.query.term_ids, queries)

        windows = [
            layout.windows + start for layout, start in zip(layouts, starts[:-1], strict=True)
        ]
        columns["joint_coverage"] = self._joint(similarity, windows, weights)
        if stage == "joint":
            return nothing

        # Nodes are the occurrences in the best lexical passage, padded to equal length.
        chosen = np.array([w[i] for w, i in zip(windows, batch.best_window_index, strict=True)])
        counts = chosen[:, 1] - chosen[:, 0]
        slots = np.arange(max(1, int(counts.max())))
        valid = slots < counts[:, None]
        nodes = np.where(valid, chosen[:, :1] + slots, total)
        padded = np.append(rows, rows[0])[nodes]
        node_similarity = similarity[nodes][:, :, concepts]
        confidence = concept_evidence(node_similarity.max(axis=1), cfg.theta)
        attention, concentration = token_attention(
            node_similarity, valid, cfg.tau_q, cfg.top_endpoints
        )
        share = weights[concepts]
        columns["attention_concentration"] = (confidence * concentration) @ share

        keep, gap = edge_support(
            self._occurrences.places[padded], valid, self._occurrences.in_body[padded], cfg.width
        )
        edges = np.concatenate(
            [
                *(layout.similarity for layout in layouts),
                np.zeros((1, cfg.width), dtype=similarity.dtype),
            ]
        )[nodes]
        position = affinity_bands(np.ones_like(edges), keep, gap, 1.0, cfg.lam)
        _, pos_1, pos_2 = bridges(attention, position)
        _, raw_1, raw_2 = bridges(attention, affinity_bands(edges, keep, gap, cfg.tau_g, cfg.lam))
        pair_mass = _pair_mass(weights)

        def average(matrix: Array, control: Array | None = None) -> FloatArray:
            return pair_average(symmetric_excess(matrix, control), confidence, share, pair_mass)

        columns["bridge_1"] = average(raw_1, pos_1)
        columns["bridge_1_raw"] = average(raw_1)
        columns["bridge_1_pos"] = average(pos_1)
        columns["bridge_2"] = average(raw_2, pos_2)
        columns["semantic_order"] = self._order(
            query, batch, concepts, weights, confidence, forward_attention(attention, position)
        )
        if stage == "controls":
            keys = np.zeros(edges.shape)
            for i, doc_id in enumerate(doc_ids):
                # Seeded by the document, so that other candidates have no influence.
                rng = np.random.default_rng([cfg.seed, zlib.crc32(doc_id.encode())])
                keys[i, : counts[i]] = rng.random((int(counts[i]), cfg.width))
            shuffled = shuffle_within_lags(edges, keep, keys)
            _, mixed_1, mixed_2 = bridges(
                attention, affinity_bands(shuffled, keep, gap, cfg.tau_g, cfg.lam)
            )
            columns["bridge_1_shuffled"] = average(mixed_1, pos_1)
            columns["bridge_2_shuffled"] = average(mixed_2, pos_2)
            columns["bridge_2_pos"] = average(pos_2)

        example = DistillExample(
            concepts=queries[concepts],
            weights=share,
            table=self._vectors,
            terms=np.append(terms, 0)[nodes],
            valid=valid,
            similarity=node_similarity,
        )
        if self._kernel is not None and self._projected is not None:
            signed = self._kernel.residual(example, cfg.tau_q, self._projected)
            columns["distilled_residual"] = np.maximum(0.0, signed)
        return GraphAttnBatch(columns, concepts, confidence, example)

    def _similarity(self, terms: IntArray, term_ids: IntArray, queries: Array) -> Array:
        """Return [occurrence, query token] cosines, 1 for exact matches, -1 in a last row."""
        distinct, inverse = np.unique(terms, return_inverse=True)
        table = self._vectors[distinct] @ queries.T
        for i, term_id in enumerate(term_ids):
            row = int(np.searchsorted(distinct, term_id))
            # A word without a vector still matches itself. Unseen tokens have ID -1.
            if row < distinct.size and distinct[row] == term_id:
                table[row, i] = 1.0
        padding = np.full((1, table.shape[1]), -1.0, dtype=table.dtype)
        return np.concatenate([table[inverse], padding])

    def _joint(
        self, similarity: Array, windows: Sequence[IntArray], weights: FloatArray
    ) -> FloatArray:
        """Return each document's best joint coverage over its passages."""
        bounds = np.concatenate(windows)
        # Every second segment lies between two passages and is dropped.
        best = np.maximum.reduceat(similarity, bounds.ravel(), axis=0)[::2]
        best = np.where((bounds[:, 1] > bounds[:, 0])[:, None], best, -1.0)
        joint = joint_coverage(concept_evidence(best, self.config.theta), weights)
        firsts = np.concatenate([[0], np.cumsum([len(w) for w in windows])])[:-1]
        result: FloatArray = np.maximum.reduceat(joint, firsts)
        return result

    def _order(
        self,
        query: str,
        batch: LexicalV2Batch,
        concepts: IntArray,
        weights: FloatArray,
        confidence: FloatArray,
        forward: Array,
    ) -> FloatArray:
        """Return the semantic residual order over consecutive distinct query tokens."""
        numbers = {token: i for i, token in enumerate(batch.query.tokens)}
        sequence = np.array([numbers[token] for token in tokenize(query)], dtype=np.int64)
        pairs = np.column_stack([sequence[:-1], sequence[1:]])
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        total = float(np.sqrt(weights[pairs[:, 0]] * weights[pairs[:, 1]]).sum())
        slot = np.full(weights.size, -1, dtype=np.int64)
        slot[concepts] = np.arange(concepts.size)
        inside = slot[pairs]
        return semantic_order(
            forward,
            confidence,
            weights[concepts],
            batch.token_matched[concepts].T,
            inside[(inside >= 0).all(axis=1)],
            total,
        )


# --------------------------------------------------------------------------------- laws


class GraphLaw(_Model):
    """An equation over `GRAPHATTN_FEATURES`; its parameters are the only fitted constants."""

    id: str
    name: str
    formula: str
    params: dict[str, AstraParameter] = Field(default_factory=dict)


def _law(law_id: str, name: str, formula: str, **params: tuple[float, float, float]) -> GraphLaw:
    """Build a law from (init, low, high) triples."""
    return GraphLaw(
        id=law_id,
        name=name,
        formula=formula,
        params={
            key: AstraParameter(init=init, bounds=(low, high))
            for key, (init, low, high) in params.items()
        },
    )


_COVERAGE = (0.5, 0.0, 3.0)
# Bridges and order are products of probabilities, hence much smaller than coverage.
_BRIDGE = (1.0, 0.0, 10.0)
_ROOT = (0.3, 0.0, 3.0)

GRAPH_LAWS: tuple[GraphLaw, ...] = (
    _law("G0", "zero_constant", "nano_v3 + joint_coverage + bridge_1 + semantic_order"),
    _law("G1", "joint_coverage", "nano_v3 + a*joint_coverage", a=_COVERAGE),
    _law(
        "G2",
        "local_relational_evidence",
        "nano_v3 + a*joint_coverage + b*bridge_1 + c*semantic_order",
        a=_COVERAGE,
        b=_BRIDGE,
        c=_BRIDGE,
    ),
    _law(
        "G3",
        "diminishing_returns",
        "nano_v3 + a*pos_sqrt(joint_coverage) + b*pos_sqrt(bridge_1) + c*pos_sqrt(bridge_2)"
        " + d*semantic_order",
        a=_ROOT,
        b=_ROOT,
        c=_ROOT,
        d=_BRIDGE,
    ),
    _law(
        "G4",
        "cross_depth_agreement",
        "nano_v3 + a*joint_coverage + b*bridge_1 + c*bridge_2 + d*pos_sqrt(bridge_1*bridge_2)",
        a=_COVERAGE,
        b=_BRIDGE,
        c=_BRIDGE,
        d=_BRIDGE,
    ),
    _law(
        "G5",
        "confidence_modulated_attention",
        "nano_v3 + a*joint_coverage + b*(bridge_1 + bridge_2)*(1 + attention_concentration)"
        " + c*semantic_order + d*attention_concentration",
        a=_COVERAGE,
        b=_BRIDGE,
        c=_BRIDGE,
        d=_ROOT,
    ),
)

_A1 = "nano_v3 + a*joint_coverage"
_A2 = f"{_A1} + b*bridge_1_pos"
_A3 = f"{_A2} + c*bridge_1"
_A4 = f"{_A3} + d*semantic_order"
_UP_TO_A4 = {"a": _COVERAGE, "b": _BRIDGE, "c": _BRIDGE, "d": _BRIDGE}
ABLATION_LADDER: tuple[GraphLaw, ...] = (
    _law("A0", "frozen_p2", "nano_v3"),
    _law("A1", "joint_coverage", _A1, a=_COVERAGE),
    _law("A2", "position_only_attention", _A2, a=_COVERAGE, b=_BRIDGE),
    _law("A3", "semantic_one_hop", _A3, a=_COVERAGE, b=_BRIDGE, c=_BRIDGE),
    _law(
        "A3-raw",
        "raw_one_hop",
        "nano_v3 + a*joint_coverage + b*bridge_1_raw",
        a=_COVERAGE,
        b=_BRIDGE,
    ),
    _law("A4", "residual_order", _A4, **_UP_TO_A4),
    _law("A5", "two_hop", f"{_A4} + e*bridge_2", **_UP_TO_A4, e=_BRIDGE),
    _law("A6", "distilled_kernel", f"{_A4} + e*distilled_residual", **_UP_TO_A4, e=(0.5, 0.0, 5.0)),
    _law("A7", "shuffled_semantic_edges", _A4, **_UP_TO_A4),
)

# Columns that take the place of the semantic bridges in each control.
Substitution = Mapping[str, str | None]
SHUFFLED: Substitution = {"bridge_1": "bridge_1_shuffled", "bridge_2": "bridge_2_shuffled"}
POSITION_ONLY: Substitution = {"bridge_1": "bridge_1_pos", "bridge_2": "bridge_2_pos"}
ONE_HOP: Substitution = {"bridge_2": None}


def is_valid_law(expr: sp.Expr) -> bool:
    """Whether a law is provably monotone, nonnegative, and not constant."""
    return certify_nonnegative(expr) and is_valid_equation(expr, GRAPH_MODE, require_monotone=True)


@dataclass(frozen=True, slots=True)
class _Fitted:
    """A law whose constants were chosen on the polishing half."""

    law: GraphLaw
    expr: sp.Expr
    params: dict[str, float]
    polish_ndcg: float


class CascadeSplit:
    """One set of queries, of whose NanoHybrid v3 ranking only the head may be reordered."""

    def __init__(self, split: PoolSplit) -> None:
        self.name = split.name
        self.qrels: Qrels = split.qrels
        in_head = split.frame["in_head"].to_numpy(dtype=np.bool_)
        self.head = split.frame[in_head].reset_index(drop=True)
        tail = split.frame[~in_head]
        self._tail = (
            rank_frame(tail, tail["nano_v3"].to_numpy(dtype=np.float64)) if len(tail) else {}
        )

    def substituted(self, columns: Substitution) -> pd.DataFrame:
        """Return the head with some features replaced by others, or by zero."""
        return self.head.assign(
            **{name: 0.0 if other is None else self.head[other] for name, other in columns.items()}
        )

    def rankings(self, equation: CompiledEquation, columns: Substitution) -> dict[str, list[str]]:
        """Rerank the head, followed by the tail in its original order."""
        head = self.substituted(columns)
        values = equation(*(head[f].to_numpy(dtype=np.float64) for f in GRAPHATTN_FEATURES))
        ranked = rank_frame(head, np.broadcast_to(values, (len(head),)))
        return {q: [*docs, *self._tail.get(q, [])] for q, docs in ranked.items()}

    def ndcg(self, equation: CompiledEquation, columns: Substitution) -> dict[str, float]:
        """Return NDCG@10 of every judged query."""
        rankings = complete_rankings(self.qrels, self.rankings(equation, columns))
        return per_query_ndcg(self.qrels, rankings)


def _fit_law(
    law: GraphLaw, splits: Sequence[CascadeSplit], columns: Substitution, config: PolishConfig
) -> _Fitted:
    """Fit a law's constants to the polishing half; laws without constants are only scored.

    The tail cannot reach the top 10, so NDCG@10 of the head is that of the full ranking.
    """
    objective = RerankObjective(
        [PoolSplit(s.name, s.substituted(columns), s.qrels) for s in splits]
    )
    expr = parse_equation(law.formula, GRAPHATTN_FEATURES, tuple(law.params))
    params: dict[str, float] = {}
    if law.params:
        polished = polish_template(
            expr,
            GRAPHATTN_FEATURES,
            {name: p.init for name, p in law.params.items()},
            {name: p.bounds for name, p in law.params.items()},
            objective,
            config,
            is_valid_law,
        )
        expr, params = parse_equation(polished.expression, GRAPHATTN_FEATURES), polished.params
    elif tunable_constants(expr):
        found = polish_constants(expr, GRAPHATTN_FEATURES, objective, config, is_valid_law)
        expr = parse_equation(found.expression, GRAPHATTN_FEATURES)
    ndcg = macro_average(objective(compile_equation(expr, GRAPHATTN_FEATURES), GRAPHATTN_FEATURES))
    logger.info("%s: %.4f with %s", law.id, ndcg, equation_string(expr))
    return _Fitted(law, expr, params, ndcg)


# ------------------------------------------------------------------------ anchored search


def anchored_search_data(frames: Sequence[pd.DataFrame], pairs: RankingPairs) -> DistillationData:
    """Return search inputs for g such that B + g fits the teacher margins.

    The margin loss of B + g equals that of g on margins from which the differences of B
    were subtracted. The logistic loss has no such form, because it normalizes scores.
    """
    base = np.concatenate([f["nano_v3"].to_numpy(dtype=np.float64) for f in frames])
    delta = base[pairs.left] - base[pairs.right]
    square = float(pairs.weight @ pairs.margin**2)
    beta = max(0.0, float(pairs.weight @ (delta * pairs.margin)) / square) if square else 0.0
    x = np.concatenate([f[list(SEARCH_FEATURES)].to_numpy(dtype=np.float64) for f in frames])
    return DistillationData(
        features=SEARCH_FEATURES,
        x=x,
        doc_offsets=np.arange(x.shape[0] + 1, dtype=np.int64),
        row_weight=np.ones(x.shape[0]),
        pairs=RankingPairs(pairs.left, pairs.right, beta * pairs.margin - delta, pairs.weight),
        prefactor=sp.Integer(1),
    )


def anchor(equation: str) -> sp.Expr | None:
    """Return the law B + g of a discovered g, or None if it is not admissible.

    Additive constants of g change no ranking and are dropped. The rest must be certified
    and have at most four constants.
    """
    g = tidy_equation(parse_equation(equation, SEARCH_FEATURES))
    if not g.free_symbols:
        return None
    _, varying = g.as_independent(*g.free_symbols, as_Add=True)
    if len(tunable_constants(varying)) > MAX_FITTED_CONSTANTS or not certify_nonnegative(varying):
        return None
    return feature_symbol("nano_v3") + varying


def _search_laws(
    pipeline: V3Pipeline,
    frames: Sequence[pd.DataFrame],
    pairs: RankingPairs,
    splits: Sequence[CascadeSplit],
    pysr: PySRConfig,
) -> list[GraphLaw]:
    """Search g on source train; return the most promising laws on the polishing half."""
    data = anchored_search_data(frames, pairs)
    texts = [
        raw.equation
        for loss in pysr.losses
        for seed in pysr.seeds
        for raw in pipeline._search(data, pysr, loss, seed)
    ]
    admitted = [law for law in map(anchor, texts) if law is not None]
    distinct = [e for e in deduplicate_equations(admitted, GRAPHATTN_FEATURES) if is_valid_law(e)]
    objective = RerankObjective([PoolSplit(s.name, s.head, s.qrels) for s in splits])

    def polish_ndcg(expr: sp.Expr) -> float:
        return macro_average(
            objective(compile_equation(expr, GRAPHATTN_FEATURES), GRAPHATTN_FEATURES)
        )

    logger.info("Search: %d equations, %d admissible laws", len(texts), len(distinct))
    promising = sorted(distinct, key=polish_ndcg, reverse=True)[: pipeline.config.max_finalists]
    return [
        GraphLaw(id=f"S{i}", name="monotone_search", formula=equation_string(expr))
        for i, expr in enumerate(promising, start=1)
    ]


# --------------------------------------------------------------------------- promotion


class GateThresholds(_Model):
    """The preregistered promotion criteria of docs/astra_graphattn_design.md."""

    min_delta: float = 0.0030
    min_improving_share: float = 2.0 / 3.0
    max_regression: float = 0.0030
    min_gain_over_g1: float = 0.0010
    min_gain_over_one_hop: float = 0.0010


class GateCriterion(_Model):
    """One promotion criterion; `observed` is None if the challenger lacks what it tests."""

    name: str
    required: str
    observed: float | None
    passed: bool


class PromotionGate(_Model):
    """All criteria for one challenger, chosen before the selection half was scored."""

    challenger_id: str
    comparison: MacroComparison
    delta_by_dataset: dict[str, float]
    criteria: tuple[GateCriterion, ...]

    @property
    def promoted(self) -> bool:
        """Whether every criterion passes."""
        return all(c.passed for c in self.criteria)


# NDCG@10 by dataset and query.
Scores = Mapping[str, Mapping[str, float]]


def _differences(system: Scores, baseline: Scores) -> dict[str, FloatArray]:
    """Return paired per-query differences by dataset."""
    if {d: set(q) for d, q in system.items()} != {d: set(q) for d, q in baseline.items()}:
        msg = "Systems were scored on different queries."
        raise ValueError(msg)
    return {
        name: np.array([by_query[q] - baseline[name][q] for q in sorted(by_query)])
        for name, by_query in system.items()
    }


def _macro_delta(system: Scores, baseline: Scores) -> float:
    return float(np.mean([d.mean() for d in _differences(system, baseline).values()]))


def evaluate_gate(
    challenger_id: str,
    challenger: Scores,
    baseline: Scores,
    joint_only: Scores,
    *,
    position_only: Scores | None,
    shuffled: Scores | None,
    one_hop: Scores | None,
    n_resamples: int = 20_000,
    seed: int = 42,
    thresholds: GateThresholds | None = None,
) -> PromotionGate:
    """Apply the promotion criteria to per-query scores on the selection half.

    The controls are None for a law without semantic bridges. Such a law cannot show that
    semantic edges matter, so it fails these criteria. `one_hop` is None for a law without
    two-hop bridges, for which that criterion does not exist.
    """
    limits = thresholds or GateThresholds()
    differences = _differences(challenger, baseline)
    comparison = macro_significance_test(list(differences.values()), n_resamples, seed)
    by_dataset = {name: float(d.mean()) for name, d in differences.items()}
    improving = float(np.mean([delta > _TIE for delta in by_dataset.values()]))
    worst = min(by_dataset.values())
    over_g1 = _macro_delta(challenger, joint_only)

    def criterion(name: str, required: str, observed: float | None, passed: bool) -> GateCriterion:
        return GateCriterion(name=name, required=required, observed=observed, passed=passed)

    criteria = [
        criterion(
            "macro_improvement",
            f">= {limits.min_delta:+.4f}",
            comparison.delta,
            comparison.delta >= limits.min_delta - _TIE,
        ),
        criterion("ci_lower_bound", "> 0", comparison.ci_low, comparison.ci_low > 0.0),
        criterion(
            "share_of_datasets_improving",
            f">= {limits.min_improving_share:.2f}",
            improving,
            improving >= limits.min_improving_share - _TIE,
        ),
        criterion(
            "worst_dataset",
            f">= {-limits.max_regression:+.4f}",
            worst,
            worst >= -limits.max_regression - _TIE,
        ),
        criterion(
            "gain_over_G1",
            f">= {limits.min_gain_over_g1:+.4f}",
            over_g1,
            over_g1 >= limits.min_gain_over_g1 - _TIE,
        ),
    ]
    for name, control in (
        ("gain_over_position_only", position_only),
        ("gain_over_shuffled", shuffled),
    ):
        gain = None if control is None else _macro_delta(challenger, control)
        criteria.append(criterion(name, "> 0", gain, gain is not None and gain > _TIE))
    if one_hop is not None:
        gain = _macro_delta(challenger, one_hop)
        needed = limits.min_gain_over_one_hop
        criteria.append(
            criterion("gain_over_one_hop", f">= {needed:+.4f}", gain, gain >= needed - _TIE)
        )
    return PromotionGate(
        challenger_id=challenger_id,
        comparison=comparison,
        delta_by_dataset=by_dataset,
        criteria=tuple(criteria),
    )


# ----------------------------------------------------------------------------- results


class GraphSystem(_Model):
    """One law on both halves of source dev."""

    id: str
    name: str
    group: Literal["ladder", "law", "search", "control"]
    # Its constants were fitted on the polishing half; NDCG@10 is that of the other half.
    record: EquationRecord
    params: dict[str, float]
    polish_ndcg: float
    comparison: MacroComparison
    wins: int
    ties: int
    losses: int
    # Warm CPU milliseconds that its features add to a query.
    feature_ms: float


class StageLatency(_Model):
    """Warm feature time per query on the head, given its lexical features."""

    mean_ms: float
    p50_ms: float
    p95_ms: float
    num_queries: int


class DistillReport(_Model):
    """Cross-fitted teacher margin error on source train."""

    config: DistillConfig
    num_queries: int
    # Of the frozen score alone, and with corrections from kernels that excluded the query.
    identity_error: float
    out_of_fold_error: float


class GraphAttnReport(_Model):
    """The complete GraphAttn ablation on source dev."""

    nano_sha256: str
    nano_expression: str
    pool: PoolName
    top_k: int
    config: GraphAttnConfig
    pysr: PySRConfig | None
    distill: DistillReport | None
    n_resamples: int
    num_queries: dict[str, int]
    systems: tuple[GraphSystem, ...]
    gate: PromotionGate
    promoted: bool
    latency: dict[str, StageLatency]


class FrozenGraphAttn(_Lockable):
    """A promoted GraphAttn law with everything that its features depend on."""

    nano: FrozenNanoV3
    top_k: int
    config: GraphAttnConfig
    challenger_id: str
    record: EquationRecord


def graphattn_root(pipeline: V3Pipeline) -> Path:
    """Return the directory of all GraphAttn artifacts."""
    return pipeline.root / "graphattn"


# ---------------------------------------------------------------------------- features


def _cached_pool(
    pipeline: V3Pipeline, spec: DatasetSplitSpec, nano: FrozenNanoV3, *, train: bool
) -> tuple[pd.DataFrame, FeaturePoolSettings]:
    """Read a source pool that `bm26 v3-pools` has cached; nothing is ever rebuilt."""
    pipeline._allow(spec, "source")
    directory = "train" if train else "dev"
    path = pipeline.root / "pools" / directory / _file_name(spec, None)
    if not path.exists():
        msg = f"{path} does not exist; run `bm26 v3-pools` first."
        raise FileNotFoundError(msg)
    table = pq.read_table(path)
    metadata = json.loads((table.schema.metadata or {})[_METADATA_KEY])
    settings = FeaturePoolSettings.model_validate(metadata["settings"])
    expected = settings.model_copy(
        update={
            "dataset": spec,
            "static": nano.static,
            "query_weighting": pipeline.config.query_weighting,
            **({} if train else {"candidates": str(_full_union()), "max_queries": None}),
        }
    )
    if settings != expected:
        msg = f"{path} was built with other settings; run `bm26 v3-pools` first."
        raise ValueError(msg)
    frame: pd.DataFrame = table.to_pandas()
    if not train:
        frame = select_pool(frame, POOLS[nano.pool])
    return frame.assign(nano_v3=equation_scores(nano.record, frame)), settings


@dataclass(frozen=True, slots=True)
class _GraphPool:
    """A candidate pool with GraphAttn features on its head, and zeros elsewhere."""

    frame: pd.DataFrame
    # Row positions of each query's head in `frame`, in the order of its example.
    rows: dict[str, IntArray]
    examples: dict[str, DistillExample | None]
    texts: dict[str, str]


def _graph_pool(
    frame: pd.DataFrame,
    queries: Mapping[str, str],
    lexical: LexicalV2Extractor,
    extractor: GraphAttnExtractor,
    top_k: int,
) -> _GraphPool:
    head = cascade_top_k(frame, top_k)
    in_head = np.zeros(len(frame), dtype=np.bool_)
    in_head[head] = True
    query_ids = frame["query_id"].to_numpy(dtype=object)[head]
    doc_ids = frame["doc_id"].to_numpy(dtype=object)
    coverage = frame["idf_cov"].to_numpy(dtype=np.float64)
    columns = {name: np.zeros(len(frame)) for name in (*SIGNALS, *CONTROLS)}
    rows: dict[str, IntArray] = {}
    examples: dict[str, DistillExample | None] = {}
    for qid, positions in pd.Series(query_ids).groupby(query_ids, sort=False).indices.items():
        own = head[np.asarray(positions, dtype=np.int64)]
        name, docs = str(qid), [str(d) for d in doc_ids[own]]
        batch = lexical.extract_batch(queries[name], docs)
        if not np.allclose(batch.columns["idf_cov"], coverage[own], rtol=0.0, atol=1e-6):
            msg = f"The cached features of query {name!r} do not match the loaded corpus."
            raise ValueError(msg)
        found = extractor.extract(queries[name], docs, batch, stage="controls")
        for feature, values in found.columns.items():
            columns[feature][own] = values
        rows[name], examples[name] = own, found.example
    return _GraphPool(
        frame=frame.assign(in_head=in_head, **columns),
        rows=rows,
        examples=examples,
        texts={q: queries[q] for q in rows},
    )


def _measure(
    pool: _GraphPool,
    lexical: LexicalV2Extractor,
    extractor: GraphAttnExtractor,
    timings: dict[str, list[float]],
    max_queries: int = 200,
) -> None:
    """Time every stage on some queries whose documents and code paths are already warm."""
    doc_ids = pool.frame["doc_id"].to_numpy(dtype=object)
    sample = [
        (pool.texts[q], [str(d) for d in doc_ids[rows]])
        for q, rows in list(pool.rows.items())[:max_queries]
    ]
    batches = [lexical.extract_batch(text, docs) for text, docs in sample]

    def run(stage: Stage) -> list[float]:
        spent = []
        for (text, docs), batch in zip(sample, batches, strict=True):
            start = time.perf_counter()
            extractor.extract_batch(text, docs, batch, stage=stage)
            spent.append(1000.0 * (time.perf_counter() - start))
        return spent

    run("graph")
    timings.setdefault("joint", []).extend(run("joint"))
    timings.setdefault("graph", []).extend(run("graph"))
    # The values of a kernel do not influence its cost.
    extractor.use_kernel(BilinearKernel.initial(extractor.dim, DistillConfig().rank))
    run("graph")
    timings.setdefault("distill", []).extend(run("graph"))
    extractor.use_kernel(None)


def _law_stage(expr: sp.Expr) -> str | None:
    """Return the cheapest extraction stage that computes a law's features."""
    names = {str(s) for s in expr.free_symbols} - {"nano_v3"}
    if not names:
        return None
    if "distilled_residual" in names:
        return "distill"
    return "joint" if names == {"joint_coverage"} else "graph"


def _head_pairs(
    pools: Sequence[_GraphPool], pipeline: V3Pipeline
) -> tuple[list[pd.DataFrame], RankingPairs]:
    """Return the train heads and teacher pairs over their concatenated rows."""
    frames = [p.frame[p.frame["in_head"]].reset_index(drop=True) for p in pools]
    return frames, sample_ranking_pairs(frames, pipeline.config.pairs)


def _distill_queries(
    pools: Sequence[_GraphPool], pairs: RankingPairs
) -> tuple[list[DistillQuery], list[tuple[int, str]]]:
    """Split the pairs by query; also return each query's pool number and ID."""
    # Where each row of the concatenated heads lies within its own query.
    sizes = [int(p.frame["in_head"].sum()) for p in pools]
    owner, local = (np.zeros(sum(sizes), dtype=np.int64) for _ in range(2))
    keys: list[tuple[int, str]] = []
    offset = 0
    for number, pool in enumerate(pools):
        rank = np.cumsum(pool.frame["in_head"].to_numpy(dtype=np.bool_)) - 1
        for qid, rows in pool.rows.items():
            owner[offset + rank[rows]] = len(keys)
            local[offset + rank[rows]] = np.arange(rows.size)
            keys.append((number, qid))
        offset += sizes[number]
    order = np.argsort(owner[pairs.left], kind="stable")
    bounds = np.searchsorted(owner[pairs.left][order], np.arange(len(keys) + 1))
    queries, kept = [], []
    for i, (number, qid) in enumerate(keys):
        pool, example = pools[number], pools[number].examples[qid]
        if example is None:
            continue
        own = order[bounds[i] : bounds[i + 1]]
        scores = pool.frame["nano_v3"].to_numpy(dtype=np.float64)[pool.rows[qid]]
        part = RankingPairs(
            local[pairs.left[own]], local[pairs.right[own]], pairs.margin[own], pairs.weight[own]
        )
        queries.append(DistillQuery.build(example, part, scores))
        kept.append((number, qid))
    return queries, kept


def _with_distilled(pool: _GraphPool, residuals: Mapping[str, FloatArray]) -> _GraphPool:
    """Fill in [H_theta - H_0]_+ from signed residuals by query."""
    column = np.zeros(len(pool.frame))
    for qid, values in residuals.items():
        column[pool.rows[qid]] = np.maximum(0.0, values)
    return _GraphPool(
        pool.frame.assign(distilled_residual=column), pool.rows, pool.examples, pool.texts
    )


def _predict(pool: _GraphPool, kernel: BilinearKernel, tau: float) -> dict[str, FloatArray]:
    """Return the signed residual of every query with a fitted kernel."""
    examples = {q: e for q, e in pool.examples.items() if e is not None}
    if not examples:
        return {}
    # All examples of a corpus share its vocabulary.
    projected = kernel.project(next(iter(examples.values())).table)
    return {q: kernel.residual(e, tau, projected) for q, e in examples.items()}


# ---------------------------------------------------------------------------- ablation


def run_graphattn_ablation(
    pipeline: V3Pipeline,
    *,
    config: GraphAttnConfig | None = None,
    distill_config: DistillConfig | None = None,
    top_k: int = 32,
    run_pysr: bool = False,
    distill: bool = True,
    n_resamples: int = 20_000,
) -> GraphAttnReport:
    """Test GraphAttn on the top candidates of the frozen NanoHybrid v3 on source dev.

    Constants and the challenger are chosen on the polishing half. Only then is the
    selection half scored, and the promotion gate applied to the challenger alone.
    """
    if top_k < 10:
        msg = "top_k must be at least 10, or NDCG@10 would depend on the frozen tail."
        raise ValueError(msg)
    graph = config or GraphAttnConfig()
    settings = distill_config or DistillConfig()
    nano = pipeline.load_nano()
    cfg = pipeline.config
    train_specs = cfg.train_datasets if distill or run_pysr else ()

    # ------------------------------------------------------------- features, by corpus
    pools: dict[DatasetSplitSpec, _GraphPool] = {}
    qrels: dict[str, Qrels] = {}
    timings: dict[str, list[float]] = {}
    potion, _ = pipeline._load_backends()
    cached = {
        spec: _cached_pool(pipeline, spec, nano, train=spec in cfg.train_datasets)
        for spec in (*train_specs, *cfg.dev_datasets)
    }
    names = list(dict.fromkeys(spec.name for spec in cached))
    for name in names:
        extractor = lexical = None
        # Release the previous corpus before building the next one.
        gc.collect()
        for spec in [s for s in cached if s.name == name]:
            frame, found = cached[spec]
            dataset = pipeline._open(spec, "source")
            if lexical is None or extractor is None:
                logger.info("Indexing %s (%d documents)", name, len(dataset.corpus))
                lexical = LexicalV2Extractor(
                    InvertedIndex(dataset.corpus),
                    dataset.corpus,
                    bm25=found.bm25,
                    weighting=found.query_weighting,
                )
                extractor = GraphAttnExtractor(lexical, potion, graph)
            pools[spec] = _graph_pool(frame, dataset.queries, lexical, extractor, top_k)
            if spec in cfg.dev_datasets:
                qrels[spec.name] = dataset.positive_qrels()
                _measure(pools[spec], lexical, extractor, timings)
            logger.info("GraphAttn features of %s/%s are ready", spec.name, spec.split)

    # ----------------------------------------------------------------- source train
    distilled: DistillReport | None = None
    train_heads: list[pd.DataFrame] = []
    pairs: RankingPairs | None = None
    if train_specs:
        train = [pools[spec] for spec in train_specs]
        train_heads, pairs = _head_pairs(train, pipeline)
        if distill:
            queries, keys = _distill_queries(train, pairs)
            texts = [train[number].texts[qid] for number, qid in keys]
            fitted = cross_fit(queries, texts, graph.tau_q, settings)
            distilled = DistillReport(
                config=settings,
                num_queries=len(queries),
                identity_error=fitted.identity_error,
                out_of_fold_error=fitted.out_of_fold_error,
            )
            for number, spec in enumerate(train_specs):
                own = {qid: fitted.out_of_fold[i] for i, (n, qid) in enumerate(keys) if n == number}
                pools[spec] = _with_distilled(pools[spec], own)
            for spec in cfg.dev_datasets:
                predicted = _predict(pools[spec], fitted.kernel, graph.tau_q)
                pools[spec] = _with_distilled(pools[spec], predicted)

    # ------------------------------------------------------------------ polishing half
    halves = pipeline._halves({s: pools[s].frame for s in cfg.dev_datasets}, qrels)
    polish = [CascadeSplit(s) for s in halves.polish_splits]
    select = [CascadeSplit(s) for s in halves.select_splits]
    fits: list[tuple[Literal["ladder", "law", "search", "control"], _Fitted, Substitution]] = []

    for law in ABLATION_LADDER:
        if law.id != "A6" or distill:
            swap: Substitution = SHUFFLED if law.id == "A7" else {}
            fits.append(("ladder", _fit_law(law, polish, swap, cfg.polish), swap))
    for law in GRAPH_LAWS:
        fits.append(("law", _fit_law(law, polish, {}, cfg.polish), {}))
    pysr: PySRConfig | None = None
    if run_pysr and pairs is not None:
        base = pipeline._pysr()
        pysr = base.model_copy(
            update={
                "niterations": min(base.niterations, SEARCH_ITERATIONS),
                "losses": ("margin_mse",),
            }
        )
        # `distilled_residual` is not visible to the search, so it cannot reward memorization.
        for law in _search_laws(pipeline, train_heads, pairs, polish, pysr):
            fits.append(("search", _fit_law(law, polish, {}, cfg.polish), {}))

    challenger = min(
        (f for group, f, _ in fits if group in ("law", "search")),
        key=lambda f: (-f.polish_ndcg, expression_complexity(f.expr), f.law.id),
    )
    logger.info("Challenger, chosen on the polishing half: %s", challenger.law.id)
    used = {str(s) for s in challenger.expr.free_symbols}
    controls: dict[str, Substitution] = {}
    if used & {"bridge_1", "bridge_2"}:
        controls |= {"position": POSITION_ONLY, "shuffled": SHUFFLED}
    if "bridge_2" in used:
        controls["one-hop"] = ONE_HOP
    for label, swap in controls.items():
        law = challenger.law.model_copy(
            update={"id": f"{challenger.law.id}-{label}", "name": f"{label}_control"}
        )
        # Every control gets the same fitting budget as the challenger.
        fits.append(("control", _fit_law(law, polish, swap, cfg.polish), swap))

    # ------------------------------------------------------------------ selection half
    scores: dict[str, dict[str, dict[str, float]]] = {}
    for _, fit, swap in fits:
        compiled = compile_equation(fit.expr, GRAPHATTN_FEATURES)
        scores[fit.law.id] = {s.name: s.ndcg(compiled, swap) for s in select}
    baseline = {name: float(np.mean(list(q.values()))) for name, q in scores["A0"].items()}
    locked = nano.record.ndcg_by_dataset
    if baseline.keys() != locked.keys() or any(
        abs(value - locked[name]) > 1e-9 for name, value in baseline.items()
    ):
        msg = f"The frozen NanoHybrid v3 scores {baseline} here, but {locked} in its lock file."
        raise ValueError(msg)

    latency = {
        stage: StageLatency(
            mean_ms=float(np.mean(spent)),
            p50_ms=float(np.percentile(spent, 50)),
            p95_ms=float(np.percentile(spent, 95)),
            num_queries=len(spent),
        )
        for stage, spent in timings.items()
        if stage != "distill" or distill
    }
    systems = []
    for group, fit, _ in fits:
        differences = _differences(scores[fit.law.id], scores["A0"])
        pooled = np.concatenate(list(differences.values()))
        wins, losses = int(np.sum(pooled > _TIE)), int(np.sum(pooled < -_TIE))
        stage = _law_stage(fit.expr)
        systems.append(
            GraphSystem(
                id=fit.law.id,
                name=fit.law.name,
                group=group,
                record=EquationRecord(
                    mode=GRAPH_MODE,
                    expression=equation_string(fit.expr),
                    complexity=expression_complexity(fit.expr),
                    ndcg_by_dataset={
                        name: float(np.mean(list(q.values())))
                        for name, q in scores[fit.law.id].items()
                    },
                ),
                params=fit.params,
                polish_ndcg=fit.polish_ndcg,
                comparison=macro_significance_test(
                    list(differences.values()), n_resamples, cfg.seed
                ),
                wins=wins,
                ties=pooled.size - wins - losses,
                losses=losses,
                feature_ms=0.0 if stage is None else latency[stage].mean_ms,
            )
        )
    chosen = challenger.law.id
    gate = evaluate_gate(
        chosen,
        scores[chosen],
        scores["A0"],
        scores["G1"],
        position_only=scores.get(f"{chosen}-position"),
        shuffled=scores.get(f"{chosen}-shuffled"),
        one_hop=scores.get(f"{chosen}-one-hop"),
        n_resamples=n_resamples,
        seed=cfg.seed,
    )
    report = GraphAttnReport(
        nano_sha256=nano.digest,
        nano_expression=nano.record.expression,
        pool=nano.pool,
        top_k=top_k,
        config=graph,
        pysr=pysr,
        distill=distilled,
        n_resamples=n_resamples,
        num_queries={name: len(by_query) for name, by_query in scores["A0"].items()},
        systems=tuple(systems),
        gate=gate,
        promoted=gate.promoted,
        latency=latency,
    )
    _write_report(pipeline, nano, report)
    return report


def _write_report(pipeline: V3Pipeline, nano: FrozenNanoV3, report: GraphAttnReport) -> None:
    root = graphattn_root(pipeline)
    root.mkdir(parents=True, exist_ok=True)
    (root / "ablation.json").write_text(report.model_dump_json(indent=2))
    (root / "report_graphattn.md").write_text(graphattn_markdown(report))
    path = root / "frozen_graphattn.json"
    if not report.promoted:
        if path.exists():
            logger.warning("Nothing was promoted, but %s remains from an earlier run.", path)
        return
    winner = next(s for s in report.systems if s.id == report.gate.challenger_id)
    frozen = FrozenGraphAttn(
        nano=nano,
        top_k=report.top_k,
        config=report.config,
        challenger_id=winner.id,
        record=winner.record,
    )
    payload = {"sha256": frozen.digest, "system": frozen.model_dump(mode="json")}
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_graphattn(pipeline: V3Pipeline) -> FrozenGraphAttn:
    """Read the promoted law, verifying its digest."""
    path = graphattn_root(pipeline) / "frozen_graphattn.json"
    return pipeline._read_lock(path, FrozenGraphAttn, "v3-graphattn")


_GROUP_TITLES = {
    "ladder": "Ablation ladder",
    "law": "Candidate laws",
    "search": "Symbolic search: B + g(J, H1, H2, O, C_a)",
    "control": "Matched controls of the challenger",
}


def graphattn_markdown(report: GraphAttnReport) -> str:
    """Render the ablation and the promotion decision as Markdown."""
    gate = report.gate
    challenger = next(s for s in report.systems if s.id == gate.challenger_id)
    datasets = list(report.num_queries)
    lines = [
        "# BM26-GraphAttn ablation on source dev",
        "",
        f"NanoHybrid v3 (B): `{report.nano_expression}`, lock `{report.nano_sha256[:16]}`. "
        f"Candidates: {report.pool} ({POOLS[report.pool]}). Laws rerank the top "
        f"{report.top_k} of B; the tail keeps its order. No transformer runs, and no target "
        "was read.",
        "",
        "Constants and the challenger were chosen on the polishing half. All NDCG@10 values, "
        f"deltas against B, and intervals ({report.n_resamples} paired bootstrap resamples) are "
        "from the selection half: "
        + ", ".join(f"{name} ({n})" for name, n in report.num_queries.items())
        + ".",
        "",
        "The selection half already served to choose NanoHybrid v3. A promotion is therefore "
        "provisional until it is confirmed on fresh data.",
        "",
        "## Decision",
        "",
        f"Challenger **{challenger.id}** `{challenger.record.expression}`: "
        f"**{'promoted' if report.promoted else 'not promoted'}**.",
        "",
        "| Criterion | Required | Observed | Passed |",
        "|---|---|---:|---|",
        *(
            f"| {c.name} | {c.required} | "
            f"{'not applicable' if c.observed is None else f'{c.observed:+.4f}'} "
            f"| {'yes' if c.passed else 'no'} |"
            for c in gate.criteria
        ),
        "",
        "The 15 ms end-to-end target of the design is not part of this gate: only the time "
        "that GraphAttn adds was measured.",
        "",
    ]
    for group, title in _GROUP_TITLES.items():
        members = [s for s in report.systems if s.group == group]
        if not members:
            continue
        lines += [
            f"## {title}",
            "",
            f"| ID | Name | Polish | Macro | {' | '.join(datasets)} | Delta [95% CI] "
            "| Win/tie/loss | Added ms/query | Equation |",
            f"|---|---|---:|---:|{'---:|' * len(datasets)}---|---:|---:|---|",
            *(
                f"| {s.id} | {s.name} | {s.polish_ndcg:.4f} | {s.record.macro_ndcg:.4f} | "
                + " | ".join(f"{s.record.ndcg_by_dataset[d]:.4f}" for d in datasets)
                + f" | {s.comparison.delta:+.4f} [{s.comparison.ci_low:+.4f}, "
                f"{s.comparison.ci_high:+.4f}] | {s.wins}/{s.ties}/{s.losses} "
                f"| {s.feature_ms:.2f} | `{s.record.expression}` |"
                for s in members
            ),
            "",
        ]
    lines += [
        "In A7 and in the controls, `bridge_1` and `bridge_2` stand for the features that "
        "replace them: position-only bridges, bridges over semantic affinities shuffled within "
        "each distance lag, or zero for the one-hop variant. Their constants are fitted anew.",
        "",
        "## Latency",
        "",
        "Warm CPU milliseconds per query for the features of the reranked candidates. Their "
        "lexical features are given, because NanoHybrid v3 has already computed them.",
        "",
        "| Stage | Mean | p50 | p95 | Queries |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {stage} | {t.mean_ms:.2f} | {t.p50_ms:.2f} | {t.p95_ms:.2f} | {t.num_queries} |"
            for stage, t in report.latency.items()
        ),
        "",
    ]
    if report.distill is not None:
        d = report.distill
        lines += [
            "## GraphAttn-Distill",
            "",
            f"A rank-{d.config.rank} kernel fitted to teacher margins of {d.num_queries} "
            f"source-train queries. With {d.config.folds}-fold cross-fitting, the weighted "
            f"squared margin error is {d.out_of_fold_error:.4f}, against {d.identity_error:.4f} "
            "without the kernel. It only enters A6 and cannot be promoted here.",
            "",
        ]
    return "\n".join(lines)
