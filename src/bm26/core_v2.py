"""First-stage BM26-Core v2 and BM26-Pos v2: scoring, tuning, and WAND bounds.

Four families share one adaptive saturation (Core-A), which contains BM25 exactly:

* `core_a`      sum of w * idf * F / (F + K N(L)) over matched terms.
* `core_b`      a query-length gate between normalized Core-A and normalized Dirichlet QL.
* `hard_route`  the control that switches between the same two scorers at `tau` terms.
* `pos2`        Core-A times an earliness bonus that fades on very short documents.

None of them needs posting data beyond what the v1 index stores. Everything is tuned on
source data against the *improvement* over BM25, so an easy collection cannot hide the
collapse of another one.
"""

from __future__ import annotations

import itertools
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from bm26.baselines import RetrievalSplit
from bm26.config import QueryWeighting
from bm26.index import InvertedIndex
from bm26.metrics import dcg_at_k
from bm26.objectives import macro_average

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
CoreFamily = Literal["core_a", "core_b", "hard_route", "pos2"]

# Relative slack that keeps upper bounds valid under floating-point rounding.
_BOUND_SLACK = 1e-9

# ------------------------------------------------------------------------ query postings


@dataclass(frozen=True, slots=True)
class QueryPostings:
    """All postings of one query, flattened over its distinct in-vocabulary terms.

    Row arrays have one entry per posting; `slot` maps a row to its document in `docs`,
    which ascends and therefore also ascends by document ID.
    """

    docs: IntArray
    dl_ratio: FloatArray
    doc_len: FloatArray
    slot: IntArray
    term: IntArray
    tf: FloatArray
    early: FloatArray
    # Per distinct query term.
    weight: FloatArray
    idf: FloatArray
    burst: FloatArray
    background: FloatArray
    # Per-term extremes over the posting list; an engine stores these at index time.
    max_tf: FloatArray
    min_dl_ratio: FloatArray

    @property
    def num_terms(self) -> int:
        """Number of distinct in-vocabulary query terms, m in the gate."""
        return int(self.weight.size)

    @property
    def z_a(self) -> float:
        """Upper bound of every Core-A score of this query."""
        return float(self.weight @ self.idf)

    def z_d(self, mu: float) -> float:
        """Query-only scale of the Dirichlet branch: one occurrence of every term."""
        return float(self.weight @ np.log1p(1.0 / (mu * self.background)))

    def sum_rows(self, values: FloatArray) -> FloatArray:
        """Add up one contribution per posting into document scores."""
        result: FloatArray = np.bincount(self.slot, weights=values, minlength=self.docs.size)
        return result


def query_postings(
    index: InvertedIndex, query: str, *, weighting: QueryWeighting = "binary"
) -> QueryPostings:
    """Collect every posting of a query's terms from the full index."""
    resolved = index._resolve(query, weighting)
    terms = np.array(resolved.term_ids, dtype=np.int64)
    rows = [index._term_rows(t) for t in resolved.term_ids]
    empty = np.zeros(0, dtype=np.int64)
    row_docs = np.concatenate([empty, *(index._post_docs[r] for r in rows)]).astype(np.int64)
    matched = np.zeros(index.num_docs, dtype=np.bool_)
    matched[row_docs] = True
    docs = np.flatnonzero(matched)
    tf = np.concatenate([np.zeros(0), *(index._post_tf[r] for r in rows)])
    return QueryPostings(
        docs=docs,
        dl_ratio=index._dl_ratio[docs],
        doc_len=index._doc_len[docs],
        slot=(np.cumsum(matched) - 1)[row_docs],
        term=np.repeat(np.arange(terms.size), [r.stop - r.start for r in rows]),
        tf=tf,
        early=np.concatenate([np.zeros(0), *(index._post_early[r] / 255.0 for r in rows)]),
        weight=np.array(resolved.weights, dtype=np.float64),
        idf=index._idf[terms],
        burst=index._burst[terms],
        background=index._ctf[terms] / max(index._total_tokens, 1),
        max_tf=np.array([float(index._post_tf[r].max()) for r in rows], dtype=np.float64),
        min_dl_ratio=np.array(
            [float(index._dl_ratio[index._post_docs[r]].min()) for r in rows], dtype=np.float64
        ),
    )


# --------------------------------------------------------------------------- scorers


class _Params(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CoreAParams(_Params):
    """BM25 with adaptive length normalization, tf transformation, and saturation.

    The defaults are BM25(k1=1.2, b=0.75) without its constant factor k1 + 1, and
    k = b = gamma = eta = delta = 1 is the equation discovered in v1.
    """

    family: Literal["core_a"] = "core_a"
    k: float = Field(default=1.2, gt=0.0, le=5.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    gamma: float = Field(default=1.0, gt=0.0, le=3.0)
    eta: float = Field(default=1.0, gt=0.0, le=3.0)
    delta: float = Field(default=0.0, ge=0.0, le=5.0)
    rho: float = Field(default=0.0, ge=-3.0, le=3.0)

    def saturation(self, tf: FloatArray, dl_ratio: FloatArray, burst: FloatArray) -> FloatArray:
        """Return F / (F + K N) in (0, 1), rising in tf and falling in document length."""
        numerator = tf**self.eta + self.delta
        k = self.k * np.exp(self.rho * burst / (1.0 + burst))
        result: FloatArray = numerator / (
            numerator + k * (1.0 - self.b + self.b * dl_ratio**self.gamma)
        )
        return result

    def term_scores(self, postings: QueryPostings) -> FloatArray:
        """Return w * idf * saturation for every posting."""
        p = postings
        result: FloatArray = (p.weight * p.idf)[p.term] * self.saturation(
            p.tf, p.dl_ratio[p.slot], p.burst[p.term]
        )
        return result

    def score(self, postings: QueryPostings) -> FloatArray:
        """Score every matching document."""
        return postings.sum_rows(self.term_scores(postings))


def query_gate(num_terms: int, tau: float) -> float:
    """Return g(q) = m^2 / (m^2 + tau^2)."""
    return num_terms**2 / (num_terms**2 + tau**2)


def dirichlet_scores(postings: QueryPostings, mu: float) -> FloatArray:
    """Return exact Dirichlet query likelihood, up to the usual query constant.

    The length penalty -W log(1 + |d| / mu) is included, so scores may be negative.
    """
    p = postings
    gains = p.weight[p.term] * np.log1p(p.tf / (mu * p.background[p.term]))
    result: FloatArray = p.sum_rows(gains) - p.weight.sum() * np.log1p(p.doc_len / mu)
    return result


class CoreBParams(_Params):
    """Query-gated mixture of Core-A and Dirichlet, both on query-only scales."""

    family: Literal["core_b"] = "core_b"
    core_a: CoreAParams = Field(default_factory=CoreAParams)
    tau: float = Field(default=16.0, gt=0.0)
    mu: float = Field(default=1000.0, gt=0.0)
    lam: float = Field(default=1.0, ge=0.0, le=1.0)

    def mixing_weight(self, num_terms: int) -> float:
        """Return the Dirichlet share lambda * g(q)."""
        return self.lam * query_gate(num_terms, self.tau)

    def score(self, postings: QueryPostings) -> FloatArray:
        """Score every matching document."""
        if postings.num_terms == 0:
            return np.zeros(postings.docs.size)
        h = self.mixing_weight(postings.num_terms)
        lexical = self.core_a.score(postings) / postings.z_a
        likelihood = dirichlet_scores(postings, self.mu) / postings.z_d(self.mu)
        result: FloatArray = (1.0 - h) * lexical + h * likelihood
        return result

    def term_upper_bounds(self, postings: QueryPostings) -> FloatArray:
        """Return U_t for every query term, valid for all documents.

        Saturation rises in tf and falls in length, so its value at the largest tf and the
        smallest length bounds it, below the trivial w * idf. The Dirichlet length term is
        never positive, so ignoring it is safe.
        """
        if postings.num_terms == 0:
            return np.zeros(0)
        p, h = postings, self.mixing_weight(postings.num_terms)
        saturation = self.core_a.saturation(p.max_tf, p.min_dl_ratio, p.burst)
        lexical = p.weight * p.idf * saturation / p.z_a
        likelihood = p.weight * np.log1p(p.max_tf / (self.mu * p.background)) / p.z_d(self.mu)
        result: FloatArray = ((1.0 - h) * lexical + h * likelihood) * (1.0 + _BOUND_SLACK)
        return result


class HardRouteParams(_Params):
    """Control for Core-B: Core-A below `tau` query terms, pure Dirichlet from there on."""

    family: Literal["hard_route"] = "hard_route"
    core_a: CoreAParams = Field(default_factory=CoreAParams)
    tau: float = Field(default=16.0, gt=0.0)
    mu: float = Field(default=1000.0, gt=0.0)

    def score(self, postings: QueryPostings) -> FloatArray:
        """Score every matching document."""
        if postings.num_terms < self.tau:
            return self.core_a.score(postings)
        return dirichlet_scores(postings, self.mu)


class Pos2Params(_Params):
    """Core-A with a multiplicative earliness bonus, gated by R(L) = L / (L + c).

    Title-only stubs have maximal earliness by construction. The gate withholds the bonus
    from them. A term's contribution never exceeds w * idf * (1 + alpha).
    """

    family: Literal["pos2"] = "pos2"
    core_a: CoreAParams = Field(default_factory=CoreAParams)
    alpha: float = Field(default=0.5, ge=0.0)
    c: float = Field(default=0.15, ge=0.0)

    def score(self, postings: QueryPostings) -> FloatArray:
        """Score every matching document."""
        p = postings
        length = p.dl_ratio[p.slot]
        bonus = 1.0 + self.alpha * p.early * length / (length + self.c)
        return p.sum_rows(self.core_a.term_scores(p) * bonus)


CoreV2Params = Annotated[
    CoreAParams | CoreBParams | HardRouteParams | Pos2Params, Field(discriminator="family")
]


class CoreScorer(Protocol):
    """Anything that scores the matching documents of a query."""

    def score(self, postings: QueryPostings) -> FloatArray:
        """Return one score per document in `postings.docs`."""
        ...


def top_rows(scores: FloatArray, k: int) -> IntArray:
    """Return the k best rows by (-score, row), deterministically under ties."""
    if k < 1:
        msg = "k must be positive."
        raise ValueError(msg)
    if not np.all(np.isfinite(scores)):
        msg = "Scoring produced non-finite values."
        raise ValueError(msg)
    rows = np.arange(scores.size)
    if k < scores.size:
        cut = scores.size - k
        rows = np.flatnonzero(scores >= np.partition(scores, cut)[cut])
    result: IntArray = rows[np.argsort(-scores[rows], kind="stable")][:k]
    return result


def _allowed(index: InvertedIndex, postings: QueryPostings, excluded: Collection[str]) -> IntArray:
    """Return the rows of `postings.docs` that may be retrieved."""
    numbers = [index._doc_index[d] for d in excluded if d in index._doc_index]
    return np.flatnonzero(~np.isin(postings.docs, numbers))


def retrieve_core_v2(
    index: InvertedIndex,
    query: str,
    params: CoreScorer,
    top_k: int = 100,
    *,
    weighting: QueryWeighting = "binary",
    exclude_doc_ids: Collection[str] = (),
) -> list[tuple[str, float]]:
    """Rank every matching document of the full index by (-score, doc_id)."""
    postings = query_postings(index, query, weighting=weighting)
    rows = _allowed(index, postings, exclude_doc_ids)
    scores = params.score(postings)[rows]
    return [
        (index._doc_ids[int(postings.docs[rows[i]])], float(scores[i]))
        for i in top_rows(scores, top_k)
    ]


# ------------------------------------------------------------------- WAND verification


class UpperBoundReport(BaseModel):
    """Exhaustive check of Core-B term bounds and of the pruning they allow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_queries: int
    num_scores: int
    # Largest score - (sum of U_t over the terms the document matches); never above 0.
    max_excess: float
    num_ranking_mismatches: int
    # Share of matching documents that pruning had to score.
    evaluated_fraction: float

    @property
    def verified(self) -> bool:
        """Whether all bounds hold and pruned rankings equal exhaustive ones."""
        return self.max_excess <= 0.0 and self.num_ranking_mismatches == 0


def _pruned_top_k(
    postings: QueryPostings, scores: FloatArray, doc_bounds: FloatArray, k: int
) -> tuple[IntArray, int]:
    """Visit documents in ID order, scoring only those whose bound beats the threshold.

    The threshold starts at minus infinity, because Dirichlet scores may be negative.
    """
    heap: list[tuple[float, int]] = []
    evaluated = 0
    for row in range(postings.docs.size):
        # A document that merely ties the k-th score loses, since its ID is larger.
        if len(heap) == k and doc_bounds[row] <= heap[-1][0]:
            continue
        evaluated += 1
        heap.append((float(scores[row]), row))
        heap.sort(key=lambda hit: (-hit[0], hit[1]))
        del heap[k:]
    return np.array([row for _, row in heap], dtype=np.int64), evaluated


def adversarial_queries(index: InvertedIndex, n_random: int = 50, seed: int = 0) -> list[str]:
    """Return random queries of 1 to 64 terms, and extremes of rarity and repetition."""
    vocabulary = np.array(sorted(index._vocab), dtype=object)
    if vocabulary.size == 0:
        return []
    ids = np.array([index._vocab[t] for t in vocabulary])
    rng = np.random.default_rng(seed)
    queries = [
        " ".join(rng.choice(vocabulary, size=min(int(size), vocabulary.size), replace=False))
        for size in np.exp2(rng.uniform(0.0, 6.0, n_random))
    ]
    for statistic in (index._idf[ids], index._burst[ids], index._ctf[ids]):
        order = np.argsort(statistic, kind="stable")
        for size in (1, 4, 32):
            queries += [" ".join(vocabulary[order[:size]]), " ".join(vocabulary[order[-size:]])]
    return queries


def verify_core_b_upper_bound(
    index: InvertedIndex,
    queries: Iterable[str],
    params: CoreBParams | None = None,
    *,
    top_k: int = 10,
    weighting: QueryWeighting = "binary",
) -> UpperBoundReport:
    """Check S(q, d) <= sum of U_t for every matching document, and that pruning is exact."""
    cfg = params or CoreBParams()
    num_queries = num_scores = mismatches = evaluated = 0
    excess = -np.inf
    for query in queries:
        num_queries += 1
        postings = query_postings(index, query, weighting=weighting)
        if postings.docs.size == 0:
            continue
        scores = cfg.score(postings)
        # Summing only matched terms is the tighter bound that WAND relies on.
        bounds = postings.sum_rows(cfg.term_upper_bounds(postings)[postings.term])
        excess = max(excess, float((scores - bounds).max()))
        rows, visited = _pruned_top_k(postings, scores, bounds, top_k)
        mismatches += not np.array_equal(rows, top_rows(scores, top_k))
        num_scores += scores.size
        evaluated += visited
    if num_scores == 0:
        msg = "No query matches any document; nothing was verified."
        raise ValueError(msg)
    return UpperBoundReport(
        num_queries=num_queries,
        num_scores=num_scores,
        max_excess=excess,
        num_ranking_mismatches=mismatches,
        evaluated_fraction=evaluated / num_scores,
    )


# ------------------------------------------------------------------------------- tuning


class CoreV2Grids(BaseModel):
    """Search grids. The first entry of each Core-B grid is the preregistered default."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k: tuple[float, ...] = (0.6, 0.9, 1.2, 1.6, 2.0, 2.5, 3.0)
    b: tuple[float, ...] = (0.2, 0.4, 0.55, 0.75, 0.9)
    gamma: tuple[float, ...] = (0.4, 0.6, 0.8, 1.2, 1.5)
    eta: tuple[float, ...] = (0.5, 0.7, 0.85, 1.15, 1.4)
    delta: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 1.5)
    rho: tuple[float, ...] = (-1.5, -0.75, -0.3, 0.3, 0.75, 1.5)
    tau: tuple[float, ...] = (16.0, 8.0, 32.0, 64.0)
    mu: tuple[float, ...] = (1000.0, 250.0, 1500.0, 3000.0)
    lam: tuple[float, ...] = (1.0, 0.75, 0.5)
    alpha: tuple[float, ...] = (0.5, 0.25, 1.0, 2.0)
    c: tuple[float, ...] = (0.15, 0.05, 0.4, 1.0)


class TunedCore(BaseModel):
    """One tuned scorer with its source-dev quality."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    params: CoreV2Params
    ndcg_by_dataset: dict[str, float]
    robust_gain: float
    worst_gain: float
    num_configurations: int

    @property
    def macro_ndcg(self) -> float:
        """NDCG@10 averaged over datasets with equal weight."""
        return macro_average(self.ndcg_by_dataset)


class CoreV2Tuning(BaseModel):
    """Everything the Core v2 phase produces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bm25_ndcg: dict[str, float]
    # Share of dev queries with at least 16 terms. If it is near zero, the data cannot
    # identify the gate, and ties leave Core-B at its preregistered defaults.
    verbose_query_share: dict[str, float]
    # Nested Core-A models, each adding one parameter to the one before.
    ladder: tuple[TunedCore, ...]
    core_a: TunedCore
    core_b: TunedCore
    hard_route: TunedCore
    pos2: TunedCore

    @property
    def systems(self) -> dict[str, TunedCore]:
        """The four final scorers by family."""
        return {t.name: t for t in (self.core_a, self.core_b, self.hard_route, self.pos2)}


def robust_gain(ndcg: Mapping[str, float], reference: Mapping[str, float]) -> float:
    """Return 0.7 * mean + 0.3 * worst of the per-dataset gains over a reference.

    With three domains the worst one is the lower-third CVaR. Raw worst-domain NDCG would
    instead only ever watch the intrinsically hardest collection.
    """
    gains = [ndcg[name] - reference[name] for name in reference]
    return 0.7 * float(np.mean(gains)) + 0.3 * min(gains)


def evaluate_core_configs(
    split: RetrievalSplit,
    configs: Sequence[CoreScorer],
    *,
    weighting: QueryWeighting = "binary",
) -> FloatArray:
    """Return full-index NDCG@10 of every configuration, visiting each query once."""
    index = split.index
    total, count = np.zeros(len(configs)), 0
    for qid, judged in split.qrels.items():
        ideal = np.sort([r for r in judged.values() if r > 0.0])[::-1].astype(np.float64)
        if ideal.size == 0:
            continue
        count += 1
        postings = query_postings(index, split.queries[qid], weighting=weighting)
        rows = _allowed(index, postings, split.excluded.get(qid, ()))
        gains = np.zeros(index.num_docs)
        for doc_id, relevance in judged.items():
            if doc_id in index._doc_index:
                gains[index._doc_index[doc_id]] = max(relevance, 0.0)
        row_gains = gains[postings.docs[rows]]
        if not row_gains.any():
            continue
        ideal_dcg = dcg_at_k(ideal, 10)
        for i, config in enumerate(configs):
            best = top_rows(config.score(postings)[rows], 10)
            total[i] += dcg_at_k(row_gains[best], 10) / ideal_dcg
    if count == 0:
        msg = f"{split.name}: no query has a positive relevance judgment."
        raise ValueError(msg)
    result: FloatArray = total / count
    return result


def tune_core_v2(
    splits: Sequence[RetrievalSplit],
    grids: CoreV2Grids | None = None,
    *,
    weighting: QueryWeighting = "binary",
    max_worst_loss: float = 0.005,
    min_step_gain: float = 0.001,
) -> CoreV2Tuning:
    """Tune all Core v2 families on full-index source NDCG@10.

    Only configurations losing at most `max_worst_loss` on every dataset are eligible;
    BM25 itself always is. A Core-A parameter is kept only if it adds `min_step_gain`.
    """
    if not splits:
        msg = "Tuning needs at least one dataset."
        raise ValueError(msg)
    g = grids or CoreV2Grids()
    reference = {
        s.name: float(evaluate_core_configs(s, [CoreAParams()], weighting=weighting)[0])
        for s in splits
    }

    def tune(name: str, configs: Sequence[CoreV2Params]) -> TunedCore:
        by_split = [evaluate_core_configs(s, configs, weighting=weighting) for s in splits]
        best: TunedCore | None = None
        best_key = (False, -np.inf)
        for i, params in enumerate(configs):
            ndcg = {s.name: float(v[i]) for s, v in zip(splits, by_split, strict=True)}
            candidate = TunedCore(
                name=name,
                params=params,
                ndcg_by_dataset=ndcg,
                robust_gain=robust_gain(ndcg, reference),
                worst_gain=min(ndcg[s] - reference[s] for s in reference),
                num_configurations=len(configs),
            )
            # Feasible configurations come first, and ties go to the earliest grid entry.
            # Rounding makes exact ties of the objective compare equal.
            key = (candidate.worst_gain >= -max_worst_loss, round(candidate.robust_gain, 12))
            if best is None or key > best_key:
                best, best_key = candidate, key
        if best is None:
            msg = f"{name}: no configuration to tune."
            raise ValueError(msg)
        return best

    bm25 = CoreAParams()
    ladder = [
        tune(
            "core_a[k,b]",
            [bm25, *(CoreAParams(k=k, b=b) for k, b in itertools.product(g.k, g.b))],
        )
    ]
    chosen = ladder[0]
    steps: tuple[tuple[str, tuple[float, ...]], ...] = (
        ("gamma", g.gamma),
        ("eta", g.eta),
        ("delta", g.delta),
        ("rho", g.rho),
    )
    for parameter, values in steps:
        base = chosen.params.model_dump()
        # Saturation strength interacts with every shape parameter, so k is searched again.
        configs = [
            CoreAParams.model_validate({**base, parameter: value, "k": k})
            for value, k in itertools.product(values, sorted({base["k"], *g.k}))
        ]
        step = tune(f"core_a[+{parameter}]", [CoreAParams.model_validate(base), *configs])
        ladder.append(step)
        if step.robust_gain >= chosen.robust_gain + min_step_gain:
            chosen = step
    core_a = CoreAParams.model_validate(chosen.params.model_dump())

    return CoreV2Tuning(
        bm25_ndcg=reference,
        verbose_query_share={
            s.name: float(
                np.mean(
                    [
                        len(s.index._resolve(text, weighting).term_ids) >= 16
                        for text in s.queries.values()
                    ]
                )
            )
            for s in splits
        },
        ladder=tuple(ladder),
        core_a=chosen.model_copy(update={"name": "core_a"}),
        core_b=tune(
            "core_b",
            [
                CoreBParams(core_a=core_a, tau=tau, mu=mu, lam=lam)
                for tau, mu, lam in itertools.product(g.tau, g.mu, g.lam)
            ],
        ),
        hard_route=tune(
            "hard_route",
            [
                HardRouteParams(core_a=core_a, tau=tau, mu=mu)
                for tau, mu in itertools.product(g.tau, g.mu)
            ],
        ),
        pos2=tune(
            "pos2",
            [
                Pos2Params(core_a=core_a, alpha=alpha, c=c)
                for alpha, c in itertools.product(g.alpha, g.c)
            ],
        ),
    )
