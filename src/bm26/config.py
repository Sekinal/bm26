"""Strictly typed configuration and feature schema definitions for BM26."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DatasetName = Literal[
    "nfcorpus",
    "fiqa",
    "scifact",
    "arguana",
    "trec-covid",
    "scidocs",
    "cqadupstack-android",
    "cqadupstack-english",
    "cqadupstack-gaming",
    "cqadupstack-gis",
    "cqadupstack-mathematica",
    "cqadupstack-physics",
    "cqadupstack-programmers",
    "cqadupstack-stats",
    "cqadupstack-tex",
    "cqadupstack-unix",
    "cqadupstack-webmasters",
    "cqadupstack-wordpress",
]

# How repeated query terms are weighted: 1, 1 + ln(qtf), or qtf.
QueryWeighting = Literal["binary", "log_qtf", "raw_qtf"]

TeacherBackend = Literal["vllm", "transformers", "cross_encoder"]
TeacherBackendChoice = Literal["auto", "vllm", "transformers", "cross_encoder"]

TargetNormalization = Literal["zscore", "mad"]
PairwiseLoss = Literal["margin_mse", "logistic"]
TermFamily = Literal["structured", "unrestricted"]
SearchGrammar = Literal["legacy", "monotone"]

# BM26-T: inputs of a per-term contribution f(tf, idf, dl_ratio), summed over matched terms.
TERM_FEATURES: tuple[str, ...] = ("tf", "idf", "dl_ratio")

# BM26-Core: adds conditional burstiness log(ctf / df), one scalar per term and no
# additional posting storage.
CORE_FEATURES: tuple[str, ...] = (*TERM_FEATURES, "burst")

# BM26-Pos: adds position-decayed tf, reconstructed from one uint8 per posting.
POS_FEATURES: tuple[str, ...] = (*CORE_FEATURES, "tf_pos")

# BM26-D (pure): scale-invariant lexical primitives without any precomputed BM25.
PURE_LEXICAL_FEATURES: tuple[str, ...] = (
    "logtf_norm",
    "sat_tf_norm",
    "cov",
    "idf_cov",
    "title_cov",
    "harm_prox",
    "early_ev",
    "log_dl",
)

# BM26-D (plus): normalized BM25 and orthogonal inverted-index signals.
BM25_PLUS_FEATURES: tuple[str, ...] = (
    "bm25_norm",
    "cov",
    "idf_cov",
    "title_cov",
    "harm_prox",
    "early_ev",
    "log_dl",
)

# BM26-H: lexical features plus Model2Vec static embedding cosine similarity.
HYBRID_FEATURES: tuple[str, ...] = (
    *BM25_PLUS_FEATURES,
    "static_cos",
)

# BM26-Lexical v2: localized, ordered, and query-adaptive evidence without a neural model.
LEXICAL_V2_FEATURES: tuple[str, ...] = (
    "bm25_norm",
    "bm25f_norm",
    "early_ev",
    "max_pass_bm25",
    "pass_lift",
    "ql_norm",
    "ql_contrast",
    "ordered_prox",
    "char4_residual",
    "idf_cov",
    "query_gate",
)

# BM26-NanoHybrid v2: adds static-embedding evidence; no transformer runs at query time.
NANOHYBRID_V2_FEATURES: tuple[str, ...] = (
    *LEXICAL_V2_FEATURES,
    "static_cos",
    "static_lead_cos",
    "static_res_maxsim",
    "static_best_pass_cos",
    "static_max_win_cos",
)

# BM26-MicroCross v2: adds the per-query z-score of a 4.4M-parameter cross-encoder.
MICROCROSS_V2_FEATURES: tuple[str, ...] = (*NANOHYBRID_V2_FEATURES, "micro_ce_z")

# BM26-NanoHybrid v3: adds a second static model, residual evidence over a denominator that
# coverage shares, and the nonnegative inputs of the N6-N10 laws.
NANOHYBRID_V3_FEATURES: tuple[str, ...] = (
    *NANOHYBRID_V2_FEATURES,
    "idf_cov_all",
    "static_mrl_cos",
    "static_mrl_best_pass_cos",
    "static_mrl_res_maxsim",
    "static_res_agree",
    "lex_v2_1",
    "pos_potion",
    "pos_mrl",
    "pos_mrl_pass",
    "static_agree",
    "static_res_mean",
)

# BM26-MicroCross v3: a raw cross-encoder logit, its two normalizations within the scored
# candidates, and the frozen evidence that may correct it.
MICROCROSS_V3_FEATURES: tuple[str, ...] = (
    "micro_ce_logit",
    "micro_ce_z",
    "micro_ce_margin",
    "nano_v3",
    "lex_v2_1",
    "static_agree",
    "static_res_mean",
)

# BM26-GraphAttn: the frozen NanoHybrid v3 score, and how its evidence is related within one
# passage. All inputs are nonnegative.
GRAPHATTN_FEATURES: tuple[str, ...] = (
    "nano_v3",
    "joint_coverage",
    "bridge_1",
    "bridge_1_raw",
    "bridge_1_pos",
    "bridge_2",
    "semantic_order",
    "attention_concentration",
    "distilled_residual",
)

ExperimentMode = Literal[
    "bm26_term",
    "bm26_core",
    "bm26_pos",
    "bm26_pure",
    "bm26_plus",
    "bm26_hybrid",
    "bm26_lexical_v2",
    "bm26_nanohybrid_v2",
    "bm26_microcross_v2",
    "bm26_nanohybrid_v3",
    "bm26_microcross_v3_17m",
    "bm26_microcross_v3_32m",
    "bm26_graphattn",
]

_MODE_FEATURES: dict[ExperimentMode, tuple[str, ...]] = {
    "bm26_term": TERM_FEATURES,
    "bm26_core": CORE_FEATURES,
    "bm26_pos": POS_FEATURES,
    "bm26_pure": PURE_LEXICAL_FEATURES,
    "bm26_plus": BM25_PLUS_FEATURES,
    "bm26_hybrid": HYBRID_FEATURES,
    "bm26_lexical_v2": LEXICAL_V2_FEATURES,
    "bm26_nanohybrid_v2": NANOHYBRID_V2_FEATURES,
    "bm26_microcross_v2": MICROCROSS_V2_FEATURES,
    "bm26_nanohybrid_v3": NANOHYBRID_V3_FEATURES,
    "bm26_microcross_v3_17m": MICROCROSS_V3_FEATURES,
    "bm26_microcross_v3_32m": MICROCROSS_V3_FEATURES,
    "bm26_graphattn": GRAPHATTN_FEATURES,
}


def feature_columns_for_mode(mode: ExperimentMode) -> tuple[str, ...]:
    """Return the ordered feature columns for a given PySR evolution mode."""
    return _MODE_FEATURES[mode]


def is_term_mode(mode: ExperimentMode) -> bool:
    """Return whether a mode evolves per-term contributions rather than document scores."""
    return mode in ("bm26_term", "bm26_core", "bm26_pos")


class DatasetSplitSpec(BaseModel):
    """An explicit dataset and qrels split; splits are never inferred."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: DatasetName
    split: str = Field(min_length=1)


class BM25Params(BaseModel):
    """Standard Okapi BM25 hyperparameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k1: float = Field(default=1.2, gt=0.0, le=5.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)


class CandidatePoolConfig(BaseModel):
    """Per-source quotas of the diversified BM26-T training pool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_bm25: int = Field(default=50, ge=0)
    n_bm25_alt: int = Field(default=15, ge=0)
    n_ql_dirichlet: int = Field(default=15, ge=0)
    n_bm25_deep: int = Field(default=10, ge=0)
    n_random: int = Field(default=10, ge=0)
    # "Deep" candidates are sampled from this inclusive, 1-based BM25 rank range.
    deep_rank_min: int = Field(default=101, ge=1)
    deep_rank_max: int = Field(default=1000, ge=1)
    bm25_alt: BM25Params = Field(default_factory=lambda: BM25Params(k1=2.0, b=0.3))
    ql_mu: float = Field(default=1000.0, gt=0.0)
    seed: int = Field(default=42, ge=0)

    @property
    def pool_size(self) -> int:
        """Target number of unique candidates per query."""
        return (
            self.n_bm25 + self.n_bm25_alt + self.n_ql_dirichlet + self.n_bm25_deep + self.n_random
        )

    @model_validator(mode="after")
    def _check_sizes(self) -> Self:
        if self.deep_rank_min > self.deep_rank_max:
            msg = "deep_rank_min must not exceed deep_rank_max."
            raise ValueError(msg)
        if self.pool_size < 1:
            msg = "At least one candidate source needs a positive quota."
            raise ValueError(msg)
        return self


class TeacherConfig(BaseModel):
    """Neural reranker teacher and its deterministic truncation policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = Field(default="Qwen/Qwen3-Reranker-4B", min_length=1)
    backend: TeacherBackendChoice = "auto"
    batch_size: int = Field(default=32, ge=1, le=1024)
    # Total budget covers the prompt template, the query, and the document.
    max_total_tokens: int = Field(default=1024, ge=16)
    max_query_tokens: int = Field(default=256, ge=1)
    min_document_tokens: int = Field(default=256, ge=1)
    instruction: str = Field(
        default="Given a web search query, retrieve relevant passages that answer the query",
        min_length=1,
    )
    gpu_memory_utilization: float = Field(default=0.85, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_budget(self) -> Self:
        if self.max_query_tokens + self.min_document_tokens > self.max_total_tokens:
            msg = "max_query_tokens + min_document_tokens must fit within max_total_tokens."
            raise ValueError(msg)
        return self


class PairSamplerConfig(BaseModel):
    """Stratified within-query pair sampling, target normalization, and confidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Quotas by teacher rank: 1-5 vs 6-20, 1-10 vs 21-100, both in 1-10, and pairs that
    # BM25 orders the other way round. Shortfalls are refilled with random pairs.
    n_top5_vs_20: int = Field(default=20, ge=0)
    n_top10_vs_100: int = Field(default=20, ge=0)
    n_within_top10: int = Field(default=12, ge=0)
    n_bm25_disagreement: int = Field(default=12, ge=0)
    normalization: TargetNormalization = "zscore"
    # Lower bound on the per-query scale, so near-constant queries are not blown up.
    min_scale: float = Field(default=0.5, gt=0.0)
    # T in the confidence weight tanh(|z_i - z_j| / 2T).
    temperature: float = Field(default=1.0, gt=0.0)
    margin_clip: float = Field(default=3.0, gt=0.0)
    seed: int = Field(default=42, ge=0)

    @property
    def pairs_per_query(self) -> int:
        """Target number of unique pairs per query."""
        return (
            self.n_top5_vs_20 + self.n_top10_vs_100 + self.n_within_top10 + self.n_bm25_disagreement
        )

    @model_validator(mode="after")
    def _check_sizes(self) -> Self:
        if self.pairs_per_query < 1:
            msg = "At least one pair stratum needs a positive quota."
            raise ValueError(msg)
        return self


class PolishConfig(BaseModel):
    """Search budget for optimizing equation constants against NDCG@10."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_sobol: int = Field(default=32, ge=1, le=1024)
    n_refine: int = Field(default=2, ge=0)
    powell_max_evals: int = Field(default=60, ge=1)
    # Every constant is searched within [c / max_ratio, c * max_ratio], keeping its sign.
    max_ratio: float = Field(default=4.0, gt=1.0)
    max_constants: int = Field(default=5, ge=1, le=12)
    # Prefer 2 significant digits unless that loses more than this much NDCG@10.
    rounding_tolerance: float = Field(default=0.0005, ge=0.0)
    seed: int = Field(default=42, ge=0)


class PySRConfig(BaseModel):
    """Hyperparameters controlling PySR symbolic regression evolution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # "monotone" offers only +, *, and nondecreasing functions, for document-level modes.
    grammar: SearchGrammar = "legacy"

    niterations: int = Field(default=80, ge=1)
    populations: int = Field(default=24, ge=2)
    population_size: int = Field(default=40, ge=10)
    maxsize: int = Field(default=22, ge=5, le=40)
    maxdepth: int = Field(default=6, ge=2, le=12)
    parsimony: float = Field(default=0.002, ge=0.0)
    max_train_rows: int = Field(default=25_000, ge=500)
    # One independent search runs per (seed, loss, term family) combination.
    seeds: tuple[int, ...] = Field(default=(42,), min_length=1)
    losses: tuple[PairwiseLoss, ...] = Field(default=("margin_mse",), min_length=1)
    # Term families: idf * g(...) ("structured") and unrestricted f(idf, ...).
    term_families: tuple[TermFamily, ...] = Field(
        default=("structured", "unrestricted"), min_length=1
    )
    # Reproducible single-threaded search; much slower than the multithreaded default.
    deterministic: bool = False
    timeout_seconds: float | None = Field(default=None, gt=0.0)


def _specs(split: str, *names: DatasetName) -> tuple[DatasetSplitSpec, ...]:
    return tuple(DatasetSplitSpec(name=name, split=split) for name in names)


# Collections that no v1 experiment has read; they confirm v2 after everything is locked.
FRESH_EVAL_DATASETS: tuple[DatasetSplitSpec, ...] = _specs(
    "test",
    "cqadupstack-physics",
    "cqadupstack-stats",
    "cqadupstack-english",
    "cqadupstack-gaming",
)


class PipelineConfig(BaseModel):
    """End-to-end BM26 distillation and zero-shot BEIR evaluation configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_datasets: tuple[DatasetSplitSpec, ...] = (
        DatasetSplitSpec(name="nfcorpus", split="train"),
        DatasetSplitSpec(name="fiqa", split="train"),
        DatasetSplitSpec(name="cqadupstack-android", split="test"),
    )
    dev_datasets: tuple[DatasetSplitSpec, ...] = (
        DatasetSplitSpec(name="nfcorpus", split="dev"),
        DatasetSplitSpec(name="fiqa", split="dev"),
        DatasetSplitSpec(name="cqadupstack-unix", split="test"),
    )
    eval_datasets: tuple[DatasetSplitSpec, ...] = _specs(
        "test",
        "scifact",
        "trec-covid",
        "arguana",
        "scidocs",
        "cqadupstack-programmers",
    )
    top_k_candidates: int = Field(default=100, ge=10, le=1000)
    query_weighting: QueryWeighting = "binary"
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    static_embed_model: str = Field(default="minishlab/potion-base-8M", min_length=1)
    bm25: BM25Params = Field(default_factory=BM25Params)
    candidate_pool: CandidatePoolConfig = Field(default_factory=CandidatePoolConfig)
    pairs: PairSamplerConfig = Field(default_factory=PairSamplerConfig)
    pysr: PySRConfig = Field(default_factory=PySRConfig)
    polish: PolishConfig = Field(default_factory=PolishConfig)
    # How many deduplicated equations per mode get their constants polished.
    max_finalists: int = Field(default=10, ge=1)
    # Prefer the simplest equation within this much NDCG@10 of the best one.
    selection_tolerance: float = Field(default=0.002, ge=0.0)
    artifacts_dir: Path = Field(default=Path("artifacts"))
    max_queries_per_dataset: int | None = Field(default=None, ge=1)
    seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _check_no_leakage(self) -> Self:
        specs = (*self.train_datasets, *self.dev_datasets, *self.eval_datasets)
        repeated = [spec for spec, count in Counter(specs).items() if count > 1]
        if repeated:
            msg = f"Dataset splits are used more than once: {repeated}"
            raise ValueError(msg)
        source_names = {spec.name for spec in (*self.train_datasets, *self.dev_datasets)}
        leaked = sorted(source_names & {spec.name for spec in self.eval_datasets})
        if leaked:
            msg = f"Zero-shot evaluation datasets also appear in train/dev: {leaked}"
            raise ValueError(msg)
        return self
