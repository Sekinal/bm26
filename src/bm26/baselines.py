"""Tuned classical rankers and same-feature learned baselines."""

from __future__ import annotations

import importlib
import itertools
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bm26.config import BM25Params, PairSamplerConfig, QueryWeighting
from bm26.evolve import normalize_teacher_targets, sample_ranking_pairs
from bm26.index import InvertedIndex
from bm26.objectives import (
    PoolSplit,
    affine_ndcg_sweep,
    affine_queries,
    macro_average,
    mean_ndcg,
    rank_frame,
)

FloatArray = NDArray[np.float64]
RetrievalMethod = Literal[
    "bm25", "bm25_plus", "bm25l", "ql_dirichlet", "bm25f", "dfr_lgd", "bm26_star"
]

# ------------------------------------------------------------------- first-stage tuning


class RankerSpec(BaseModel):
    """A first-stage retrieval method with fixed parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: RetrievalMethod
    params: dict[str, float] = {}

    def retrieve(
        self,
        index: InvertedIndex,
        query: str,
        top_k: int,
        *,
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[str]:
        """Return the top-k document IDs over the full index."""
        if self.method == "bm25":
            hits = index.retrieve_bm25(
                query,
                top_k,
                BM25Params(**self.params),
                weighting=weighting,
                exclude_doc_ids=exclude_doc_ids,
            )
        else:
            methods: dict[str, Callable[..., list[tuple[str, float]]]] = {
                "bm25_plus": index.retrieve_bm25_plus,
                "bm25l": index.retrieve_bm25l,
                "ql_dirichlet": index.retrieve_ql_dirichlet,
                "bm25f": index.retrieve_bm25f,
                "dfr_lgd": index.retrieve_dfr_lgd,
                "bm26_star": index.retrieve_bm26_star,
            }
            hits = methods[self.method](
                query,
                top_k,
                weighting=weighting,
                exclude_doc_ids=exclude_doc_ids,
                **self.params,
            )
        return [doc_id for doc_id, _ in hits]


@dataclass(frozen=True, slots=True)
class RetrievalSplit:
    """An indexed source dataset with the queries and judgments used for tuning."""

    name: str
    index: InvertedIndex
    queries: Mapping[str, str]
    qrels: Mapping[str, Mapping[str, float]]
    excluded: Mapping[str, Collection[str]]


class TunedRanker(BaseModel):
    """The best configuration of a method on macro-averaged source NDCG@10."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    spec: RankerSpec
    ndcg_by_dataset: dict[str, float]
    num_configurations: int

    @property
    def macro_ndcg(self) -> float:
        """NDCG@10 averaged over datasets with equal weight."""
        return macro_average(self.ndcg_by_dataset)


def retrieve_all(
    spec: RankerSpec,
    split: RetrievalSplit,
    top_k: int,
    *,
    weighting: QueryWeighting = "binary",
) -> dict[str, list[str]]:
    """Retrieve for every query of a split."""
    return {
        qid: spec.retrieve(
            split.index,
            text,
            top_k,
            weighting=weighting,
            exclude_doc_ids=split.excluded.get(qid, ()),
        )
        for qid, text in split.queries.items()
    }


def tune_ranker(
    name: str,
    specs: Sequence[RankerSpec],
    splits: Sequence[RetrievalSplit],
    *,
    weighting: QueryWeighting = "binary",
) -> TunedRanker:
    """Choose one global configuration; ties go to the earliest grid entry."""
    if not specs or not splits:
        msg = "Tuning needs at least one configuration and one dataset."
        raise ValueError(msg)
    results = [
        {
            split.name: mean_ndcg(split.qrels, retrieve_all(spec, split, 10, weighting=weighting))
            for split in splits
        }
        for spec in specs
    ]
    best = int(np.argmax([macro_average(result) for result in results]))
    return TunedRanker(
        name=name,
        spec=specs[best],
        ndcg_by_dataset=results[best],
        num_configurations=len(specs),
    )


class ClassicalGrids(BaseModel):
    """Parameter grids. Every grid contains the method's usual default."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k1: tuple[float, ...] = (0.6, 0.9, 1.2, 1.5, 2.0, 2.5)
    b: tuple[float, ...] = (0.2, 0.4, 0.6, 0.75, 0.9)
    bm25_plus_delta: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5)
    bm25l_delta: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    mu: tuple[float, ...] = (100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0)
    w_title: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0)
    lgd_c: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
    star_a: tuple[float, ...] = (0.6, 1.2, 2.0)
    star_b: tuple[float, ...] = (0.4, 0.75)
    star_c: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0)


def tune_classical_baselines(
    splits: Sequence[RetrievalSplit],
    grids: ClassicalGrids | None = None,
    *,
    weighting: QueryWeighting = "binary",
) -> dict[str, TunedRanker]:
    """Tune every classical method globally; BM25 variants inherit the tuned k1 and b."""
    g = grids or ClassicalGrids()

    def tune(name: str, method: RetrievalMethod, grid: Sequence[dict[str, float]]) -> TunedRanker:
        specs = [RankerSpec(method=method, params=params) for params in grid]
        return tune_ranker(name, specs, splits, weighting=weighting)

    default = BM25Params()
    bm25_default = tune("bm25_default", "bm25", [default.model_dump()])
    bm25 = tune(
        "bm25_tuned",
        "bm25",
        [default.model_dump(), *({"k1": k, "b": b} for k, b in itertools.product(g.k1, g.b))],
    )
    k1, b = bm25.spec.params["k1"], bm25.spec.params["b"]
    tuned = [
        bm25_default,
        bm25,
        tune("bm25_plus", "bm25_plus", [{"k1": k1, "b": b, "delta": d} for d in g.bm25_plus_delta]),
        tune("bm25l", "bm25l", [{"k1": k1, "b": b, "delta": d} for d in g.bm25l_delta]),
        tune("ql_dirichlet", "ql_dirichlet", [{"mu": mu} for mu in g.mu]),
        tune(
            "bm25f",
            "bm25f",
            [{"k1": k1, "b_title": b, "b_body": b, "w_title": w} for w in g.w_title],
        ),
        tune("dfr_lgd", "dfr_lgd", [{"c": c} for c in g.lgd_c]),
        tune(
            "bm26_star",
            "bm26_star",
            [
                {"a": a, "b": b_star, "c": c}
                for a, b_star, c in itertools.product(
                    sorted({*g.star_a, k1}), sorted({*g.star_b, b}), g.star_c
                )
            ],
        ),
    ]
    return {ranker.name: ranker for ranker in tuned}


# ----------------------------------------------------------------- linear reranking laws


class LinearRanker(BaseModel):
    """A document score that is a fixed linear combination of features."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    weights: dict[str, float]
    ndcg_by_dataset: dict[str, float]

    def score(self, frame: pd.DataFrame) -> FloatArray:
        """Return one score per candidate row."""
        return _linear_scores(frame, self.weights)

    @property
    def macro_ndcg(self) -> float:
        """NDCG@10 averaged over datasets with equal weight."""
        return macro_average(self.ndcg_by_dataset)


def _linear_scores(frame: pd.DataFrame, weights: Mapping[str, float]) -> FloatArray:
    scores = np.zeros(len(frame), dtype=np.float64)
    for name, weight in weights.items():
        scores += weight * frame[name].to_numpy(dtype=np.float64)
    return scores


def _linear_ndcg(splits: Sequence[PoolSplit], weights: Mapping[str, float]) -> dict[str, float]:
    return {
        s.name: mean_ndcg(s.qrels, rank_frame(s.frame, _linear_scores(s.frame, weights)))
        for s in splits
    }


def _sweep_weight(
    splits: Sequence[PoolSplit], weights: Mapping[str, float], feature: str, high: float
) -> float:
    """Find the best weight of one feature in [0, high] exactly, fixing all the others."""
    fixed = {name: w for name, w in weights.items() if name != feature}
    datasets = [
        affine_queries(
            s.frame, s.qrels, _linear_scores(s.frame, fixed), _linear_scores(s.frame, {feature: 1})
        )
        for s in splits
    ]
    return affine_ndcg_sweep(datasets, 0.0, high).alpha


def tune_linear_ranker(
    name: str,
    splits: Sequence[PoolSplit],
    features: Sequence[str],
    *,
    base: str = "bm25_norm",
    grid: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8),
    max_weight: float = 4.0,
) -> LinearRanker:
    """Tune base + sum(w_i * feature_i): a joint grid, then one exact sweep per weight."""
    best_weights: dict[str, float] = {base: 1.0}
    best = _linear_ndcg(splits, best_weights)
    for combination in itertools.product(grid, repeat=len(features)):
        weights = {base: 1.0, **dict(zip(features, combination, strict=True))}
        result = _linear_ndcg(splits, weights)
        if macro_average(result) > macro_average(best):
            best_weights, best = weights, result
    for feature in features:
        swept = float(f"{_sweep_weight(splits, best_weights, feature, max_weight):.3g}")
        weights = {**best_weights, feature: swept}
        result = _linear_ndcg(splits, weights)
        if macro_average(result) > macro_average(best):
            best_weights, best = weights, result
    return LinearRanker(
        name=name,
        weights={base: 1.0, **{f: best_weights.get(f, 0.0) for f in features}},
        ndcg_by_dataset=best,
    )


def tune_expert_equation(splits: Sequence[PoolSplit]) -> LinearRanker:
    """Tune the hand-written law B + alpha * C_I + beta * H + gamma * T."""
    return tune_linear_ranker("expert_manual", splits, ("idf_cov", "harm_prox", "title_cov"))


def tune_linear_hybrid(splits: Sequence[PoolSplit]) -> LinearRanker:
    """Tune B + alpha * static_cos."""
    return tune_linear_ranker("linear_hybrid", splits, ("static_cos",))


# ---------------------------------------------------------------------- learned baselines


@dataclass(frozen=True, slots=True)
class LearnedRanker:
    """A fitted model scoring candidate rows from named features."""

    name: str
    features: tuple[str, ...]
    predict: Callable[[FloatArray], FloatArray]

    def score(self, frame: pd.DataFrame) -> FloatArray:
        """Return one score per candidate row."""
        return self.predict(frame[list(self.features)].to_numpy(dtype=np.float64))


def teacher_ranks(frame: pd.DataFrame) -> NDArray[np.int64]:
    """Return 1-based teacher ranks within each query, breaking ties by document ID."""
    keys = pd.DataFrame(
        {
            "query_id": frame["query_id"].to_numpy(),
            "doc_id": frame["doc_id"].to_numpy(),
            "negated": -frame["teacher_logit"].to_numpy(dtype=np.float64),
        }
    ).sort_values(["negated", "doc_id"], kind="stable")
    ranks = keys.groupby("query_id").cumcount().sort_index() + 1
    result: NDArray[np.int64] = np.asarray(ranks, dtype=np.int64)
    return result


def relevance_bins(ranks: NDArray[np.int64]) -> NDArray[np.int64]:
    """Map teacher ranks to grades: 1-5 -> 4, 6-10 -> 3, 11-20 -> 2, 21-50 -> 1, else 0."""
    grades: NDArray[np.int64] = np.array([4, 3, 2, 1, 0], dtype=np.int64)
    result: NDArray[np.int64] = np.take(grades, np.searchsorted([5, 10, 20, 50], ranks))
    return result


def _load_lightgbm() -> Any:  # noqa: ANN401
    """Import LightGBM after PyTorch.

    Both ship an OpenMP runtime. On macOS, PyTorch crashes if LightGBM's is loaded first.
    """
    importlib.import_module("torch")
    return importlib.import_module("lightgbm")


def fit_learned_baselines(
    frames: Sequence[pd.DataFrame],
    features: Sequence[str],
    sampler: PairSamplerConfig | None = None,
    *,
    seed: int = 42,
    n_estimators: int = 200,
) -> dict[str, LearnedRanker]:
    """Fit four models on the same queries, teacher targets, and pairs as the search.

    Pointwise models use the normalized teacher logit, weighted by a 1 / log2(rank + 1)
    discount and balanced across datasets and queries.
    """
    cfg = sampler or PairSamplerConfig()
    # Dataset-qualified query IDs keep equal IDs of different datasets apart.
    data = pd.concat(
        [f.assign(query_id=[f"{i}/{q}" for q in f["query_id"]]) for i, f in enumerate(frames)],
        ignore_index=True,
    )
    x = data[list(features)].to_numpy(dtype=np.float64)
    ranks = teacher_ranks(data)
    logits = data["teacher_logit"].to_numpy(dtype=np.float64)
    target = np.empty(len(data))
    weight = 1.0 / np.log2(ranks + 1.0)
    groups = [np.asarray(rows) for rows in data.groupby("query_id", sort=False).indices.values()]
    dataset_of = data["query_id"].str.split("/", n=1).str[0].to_numpy()
    queries_in = data.groupby(dataset_of)["query_id"].nunique().to_dict()
    for rows in groups:
        target[rows] = normalize_teacher_targets(logits[rows], cfg)
        weight[rows] /= weight[rows].sum() * queries_in[dataset_of[rows[0]]]
    weight *= len(data) / weight.sum()

    models: dict[str, LearnedRanker] = {}

    def add(name: str, predict: Callable[[FloatArray], Any]) -> None:
        models[name] = LearnedRanker(
            name, tuple(features), lambda rows: np.asarray(predict(rows), dtype=np.float64)
        )

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(x, target, ridge__sample_weight=weight)
    add("ridge", ridge.predict)

    # Pair sampling is seeded by query ID, so it uses the original, unqualified frames.
    pairs = sample_ranking_pairs(frames, cfg)
    scale = np.maximum(x.std(axis=0), 1e-12)
    differences = (x[pairs.left] - x[pairs.right]) / scale
    logistic = LogisticRegression(fit_intercept=False, max_iter=1000)
    # Mirrored pairs balance the classes; the solution is antisymmetric either way.
    logistic.fit(
        np.vstack([differences, -differences]),
        np.repeat([1, 0], len(differences)),
        sample_weight=np.tile(pairs.weight, 2) * len(differences),
    )
    coefficients = np.asarray(logistic.coef_[0], dtype=np.float64) / scale
    add("pairwise_logistic", lambda rows: rows @ coefficients)

    # LightGBM needs contiguous groups, and is reproducible only with these settings.
    # One thread also avoids crashes from mixing its OpenMP pool with PyTorch's on macOS;
    # prediction ignores n_jobs and has to be told separately.
    lgb = _load_lightgbm()
    order = np.concatenate(groups)
    options: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 20,
        "random_state": seed,
        "deterministic": True,
        "force_row_wise": True,
        "n_jobs": 1,
        "verbosity": -1,
    }
    regressor = lgb.LGBMRegressor(**options)
    regressor.fit(x[order], target[order], sample_weight=weight[order])
    add("lightgbm_regressor", partial(regressor.booster_.predict, num_threads=1))

    ranker = lgb.LGBMRanker(objective="lambdarank", **options)
    ranker.fit(x[order], relevance_bins(ranks)[order], group=[rows.size for rows in groups])
    add("lightgbm_lambdarank", partial(ranker.booster_.predict, num_threads=1))
    return models
