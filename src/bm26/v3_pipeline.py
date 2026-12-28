"""The BM26 v3 experiment: dual-static pools, NanoHybrid, MicroCross, locked evaluation.

Four phases communicate through `<artifacts>/v3`. The first three read source data only and
end in lock files; `evaluate` reads the targets of one explicitly named group. Every dataset
passes an allow-list before its loader or cache is touched, so that evaluating Legacy can
never read Fresh.

Feature pools hold one row per (query, document) pair. Cross-encoder logits are cached
apart from them, by model, and extended in place: only pairs without a logit are scored.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from bm26.baselines import LearnedRanker, fit_learned_baselines
from bm26.config import (
    FRESH_EVAL_DATASETS,
    BM25Params,
    DatasetSplitSpec,
    ExperimentMode,
    PipelineConfig,
    PySRConfig,
    QueryWeighting,
    feature_columns_for_mode,
)
from bm26.core_v2 import Pos2Params
from bm26.datasets import Document, RetrievalDataset, load_beir_dataset
from bm26.evaluate import MacroComparison, macro_significance_test
from bm26.evolve import (
    EquationRecord,
    NoValidEquationError,
    SearchBackend,
    TrainingPool,
    evolve_equations,
    instantiate_template,
    is_valid_equation,
    polish_template,
    select_best_equation,
)
from bm26.grammar import (
    certify_monotone,
    certify_nonnegative,
    compile_equation,
    equation_string,
    expression_complexity,
    parse_equation,
)
from bm26.index import InvertedIndex
from bm26.lexical_v2 import LexicalV2Extractor
from bm26.metrics import (
    compute_candidate_oracle_ndcg,
    evaluate_rankings,
    holm_bonferroni,
    per_query_candidate_oracle_ndcg,
    per_query_ndcg,
)
from bm26.micro_v2 import MicroScorer
from bm26.micro_v3 import (
    DEFAULT_MAX_LENGTH,
    MICRO_V3_MODELS,
    MicroSize,
    ModernBertCrossScorer,
    cascade_top_k,
    compute_micro_features,
    recompute_cascade_micro_features,
)
from bm26.objectives import (
    PoolSplit,
    Qrels,
    RerankObjective,
    affine_ndcg_sweep,
    affine_queries,
    complete_rankings,
    macro_average,
    rank_frame,
)
from bm26.pipeline import split_dev_queries
from bm26.search_worker import run_isolated_search
from bm26.static_v3 import (
    NANOHYBRID_V2_1_LAW,
    POOLS,
    SOURCES,
    DualStaticCorpusIndex,
    DualStaticV3Extractor,
    PoolName,
    PoolSpec,
    SourceName,
    StaticBackend,
    StaticV3Settings,
    load_backends,
    rank_column,
    retrieved_by,
    select_pool,
    unite,
)
from bm26.teacher import load_scored_pool
from bm26.v2_astra import AstraTemplate, _template, load_selection, selection_path
from bm26.v2_pipeline import (
    REFERENCE,
    QueryScores,
    Rankings,
    Stage,
    V2Config,
    V2DatasetResult,
    V2GroupResult,
    V2Pipeline,
    _Stopwatch,
    dataset_table,
    evaluate_target,
    group_members,
    group_tables,
    query_differences,
    summarize_targets,
)

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
Scorer = Callable[[pd.DataFrame], FloatArray]
TargetGroup = Literal["legacy", "fresh", "all"]
Scope = Literal["source", "legacy", "fresh", "all"]
Origin = Literal["template", "polished_template", "affine_sweep", "containment", "pysr"]

NANO_MODE: ExperimentMode = "bm26_nanohybrid_v3"
MICRO_MODES: dict[MicroSize, ExperimentMode] = {
    "17m": "bm26_microcross_v3_17m",
    "32m": "bm26_microcross_v3_32m",
}
MICRO_SIZES: tuple[MicroSize, ...] = get_args(MicroSize)
# The preregistered production hypothesis of docs/astra_v3_design.md.
DEFAULT_POOL: PoolName = "U3"
LEARNED_NANO = ("pairwise_logistic", "ridge", "lightgbm_lambdarank")
CASCADE_GRID: tuple[int | None, ...] = (10, 20, 30, 50, 75, 100, None)
SIMULATED_CASCADES = (30, 50)
# Largest weight that the exact M6 sweep considers.
MAX_RESIDUAL_WEIGHT = 20.0
# Legacy-5 macro NDCG@10 of the endpoints that define the share of the gap closed.
LEGACY_BM25_NDCG, LEGACY_QWEN_NDCG = 0.4206, 0.5881
LEGACY_NAMES = frozenset(spec.name for spec in PipelineConfig().eval_datasets)

_METADATA_KEY = b"bm26_v3"
# Pairs between two checkpoints of the cross-encoder cache.
_CE_BLOCK = 20_000
_TIE = 1e-12

# --------------------------------------------------------------------------- templates

NANO_TEMPLATES: tuple[AstraTemplate, ...] = (
    _template(
        "N6",
        "consensus",
        "lex_v2_1 + a*(pos_potion + pos_mrl) + b*static_agree + c*static_res_mean",
        a=(0.7, 0.0, 3.0),
        b=(0.5, 0.0, 3.0),
        c=(0.8, 0.0, 3.0),
    ),
    _template(
        "N7",
        "lexically_grounded_semantics",
        "lex_v2_1 + a*pos_mrl + b*pos_potion + c*pos_mrl_pass*(1 + d*idf_cov_all)",
        a=(0.8, 0.0, 3.0),
        b=(0.8, 0.0, 3.0),
        c=(0.5, 0.0, 3.0),
        d=(0.5, 0.0, 3.0),
    ),
    _template(
        "N8",
        "semantic_completion",
        "lex_v2_1 + a*static_agree + b*(idf_cov_all + static_res_mean)"
        " + c*pos_sqrt(pos_mrl_pass*static_res_mean)",
        a=(1.5, 0.0, 5.0),
        b=(0.5, 0.0, 3.0),
        c=(0.5, 0.0, 3.0),
    ),
    _template(
        "N9",
        "evidence_interaction",
        "lex_v2_1 + a*static_agree + b*static_res_mean + c*lex_v2_1*static_agree"
        " + d*ordered_prox*pos_mrl_pass",
        a=(1.5, 0.0, 5.0),
        b=(0.8, 0.0, 3.0),
        c=(0.5, 0.0, 3.0),
        d=(0.3, 0.0, 3.0),
    ),
    _template(
        "N10",
        "diminishing_returns",
        "lex_v2_1 + a*log1p(b*(pos_potion + pos_mrl)) + c*pos_sqrt(lex_v2_1*pos_mrl_pass)"
        " + d*static_res_agree",
        a=(1.5, 0.0, 5.0),
        b=(1.0, 0.1, 10.0),
        c=(0.5, 0.0, 3.0),
        d=(0.8, 0.0, 3.0),
    ),
)

# The raw logit has a fixed unit weight, so the constants only size the correction.
M6 = _template("M6", "raw_residual", "micro_ce_logit + a*nano_v3", a=(1.0, 0.0, 20.0))
MICRO_TEMPLATES: tuple[AstraTemplate, ...] = (
    _template(
        "M7",
        "dual_scale_residual",
        "micro_ce_logit + a*micro_ce_z + b*nano_v3",
        a=(1.0, 0.0, 10.0),
        b=(1.0, 0.0, 10.0),
    ),
    _template(
        "M8",
        "neural_semantic_confirmation",
        "micro_ce_logit + a*nano_v3 + b*sigmoid(micro_ce_logit)*static_agree + c*lex_v2_1",
        a=(1.0, 0.0, 10.0),
        b=(1.0, 0.0, 10.0),
        c=(0.5, 0.0, 5.0),
    ),
    _template(
        "M9",
        "margin_sensitive_correction",
        "micro_ce_logit + a*nano_v3 + b*nano_v3*exp(c*micro_ce_margin)",
        a=(0.5, 0.0, 10.0),
        b=(1.0, 0.0, 10.0),
        c=(0.5, 0.05, 5.0),
    ),
    _template(
        "M10",
        "triple_agreement",
        "micro_ce_logit + a*micro_ce_z + b*nano_v3 + c*pos_sqrt(sigmoid(micro_ce_logit)*lex_v2_1)"
        " + d*pos_sqrt(sigmoid(micro_ce_logit)*static_agree)",
        a=(0.5, 0.0, 10.0),
        b=(1.0, 0.0, 10.0),
        c=(0.5, 0.0, 5.0),
        d=(0.5, 0.0, 5.0),
    ),
)

# ------------------------------------------------------------------------ configuration


class DatasetIsolationError(ValueError):
    """A phase tried to read a dataset that it must not see."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class V3Config(_Model):
    """Settings that v3 adds to a `PipelineConfig`."""

    static: StaticV3Settings = Field(default_factory=StaticV3Settings)
    # None is U3 when NanoHybrid is selected, and the locked pool afterwards.
    pool: PoolName | None = None
    # None reads the tuned parameters of `bm26 v2-core`.
    pos2: Pos2Params | None = None
    fresh_datasets: tuple[DatasetSplitSpec, ...] = FRESH_EVAL_DATASETS
    max_length: int = Field(default=DEFAULT_MAX_LENGTH, ge=16)
    max_eval_queries: int | None = Field(default=None, ge=1)
    # Acceptable NDCG@10 loss of a cascade against fusion over the full union.
    cascade_tolerance: float = Field(default=0.002, ge=0.0)
    frontier_resamples: int = Field(default=2000, ge=1)
    pysr: PySRConfig = Field(
        default_factory=lambda: PySRConfig(
            grammar="monotone",
            niterations=120,
            maxsize=24,
            max_train_rows=200_000,
            seeds=(42, 43, 44, 45, 46),
            losses=("margin_mse", "logistic"),
        )
    )


# ------------------------------------------------------------------------------ caching


class FeaturePoolSettings(_Model):
    """Everything that determines the contents of a feature pool."""

    version: int = 1
    dataset: DatasetSplitSpec
    candidates: str
    max_queries: int | None
    seed: int
    bm25: BM25Params
    # None if the candidates do not depend on it.
    pos2: Pos2Params | None
    query_weighting: QueryWeighting
    static: StaticV3Settings


class LogitSettings(_Model):
    """Everything that determines the logit of a given (query, document) pair."""

    version: int = 1
    dataset: DatasetSplitSpec
    model_name: str
    max_length: int


def _save_table(
    path: Path, frame: pd.DataFrame, settings: BaseModel, timing: Mapping[str, float]
) -> None:
    """Write a table with its settings and timing, replacing any earlier one atomically."""
    metadata = json.dumps({"settings": settings.model_dump(mode="json"), "timing": dict(timing)})
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _METADATA_KEY: metadata.encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(f"{path.name}.tmp")
    pq.write_table(table, partial_path)
    partial_path.replace(path)


def _load_table(path: Path, settings: BaseModel) -> tuple[pd.DataFrame, dict[str, float]] | None:
    """Return a cached table, or None if it is missing or was built differently."""
    if not path.exists():
        return None
    table = pq.read_table(path)
    metadata = json.loads((table.schema.metadata or {})[_METADATA_KEY])
    if metadata["settings"] != settings.model_dump(mode="json"):
        logger.info("%s was built with other settings; rebuilding it.", path)
        return None
    return table.to_pandas(), metadata["timing"]


@dataclass(frozen=True, slots=True)
class _Collection:
    """One indexed corpus with its feature extractors."""

    name: str
    index: InvertedIndex
    bm25: BM25Params
    lexical: LexicalV2Extractor
    features: DualStaticV3Extractor


@dataclass(frozen=True, slots=True)
class DevHalves:
    """Disjoint halves of the source dev queries, as reranking objectives."""

    polish_splits: tuple[PoolSplit, ...]
    select_splits: tuple[PoolSplit, ...]

    @property
    def polish(self) -> RerankObjective:
        """Objective for fitting constants."""
        return RerankObjective(self.polish_splits)

    @property
    def select(self) -> RerankObjective:
        """Objective for choosing among fixed candidates."""
        return RerankObjective(self.select_splits)


# ------------------------------------------------------------------------------ results


class PoolDatasetResult(_Model):
    """One candidate pool on one source dev collection."""

    dataset: str
    # Of the pool ranked by the frozen v2.1 NanoHybrid equation.
    ndcg_at_10: float
    recall_at_100: float
    union_recall: float
    oracle_ndcg_at_10: float
    # Relevant candidates that no other source of the pool retrieves.
    unique_relevant: dict[SourceName, int]
    mean_candidates: float
    p95_candidates: float
    retrieval_ms: float
    # Feature extraction, prorated by candidate count.
    rerank_ms: float


class PoolResult(_Model):
    """One candidate pool on all source dev collections."""

    pool: PoolName
    description: str
    datasets: tuple[PoolDatasetResult, ...]

    def macro(self, field: str) -> float:
        """Average a metric over datasets with equal weight."""
        return float(np.mean([getattr(d, field) for d in self.datasets]))


class PoolComparison(_Model):
    """All candidate pools, ranked by one frozen scorer."""

    scorer: str
    pools: tuple[PoolResult, ...]


class V3Candidate(_Model):
    """One symbolic equation, scored on both halves of source dev."""

    id: str
    name: str
    origin: Origin
    # NDCG@10 on the selection half, which no constant has seen.
    record: EquationRecord
    polish_ndcg: float
    # Whether the certificates that its role requires accept it.
    eligible: bool
    params: dict[str, float] = Field(default_factory=dict)


class V3Baseline(_Model):
    """A reference system on both halves of source dev; it cannot be selected."""

    name: str
    polish_ndcg: float
    ndcg_by_dataset: dict[str, float]

    @property
    def macro_ndcg(self) -> float:
        """Selection-half NDCG@10 averaged over datasets."""
        return macro_average(self.ndcg_by_dataset)


class NanoSelection(_Model):
    """All NanoHybrid v3 candidates and baselines on source dev."""

    pool: PoolName
    tolerance: float
    pysr: PySRConfig | None
    baselines: tuple[V3Baseline, ...]
    candidates: tuple[V3Candidate, ...]
    winner_id: str

    @property
    def winner(self) -> V3Candidate:
        """The selected candidate."""
        return next(c for c in self.candidates if c.id == self.winner_id)


class FrontierPoint(_Model):
    """A cascade that scores only the top k of NanoHybrid v3; None scores the whole pool."""

    k: int | None
    mean_pairs: float
    # Share of the attainable NDCG@10 that survives the cut: a bound on any reranker.
    ceiling: float
    raw_ndcg: float
    fusion_ndcg: float
    relevant_retention: float
    raw_top10_retention: float
    fusion_top10_retention: float
    # Cascade fusion minus full-pool fusion.
    fusion_loss: MacroComparison


class MicroTrack(_Model):
    """All MicroCross v3 candidates of one cross-encoder on source dev."""

    size: MicroSize
    model_name: str
    max_length: int
    baselines: tuple[V3Baseline, ...]
    candidates: tuple[V3Candidate, ...]
    winner_id: str
    frontier: tuple[FrontierPoint, ...]
    # The smallest k whose estimated loss stays within the cascade tolerance.
    suggested_k: int | None

    @property
    def winner(self) -> V3Candidate:
        """The selected candidate."""
        return next(c for c in self.candidates if c.id == self.winner_id)


class MicroSelection(_Model):
    """The tracks of one `micro` run."""

    nano_sha256: str
    tolerance: float
    cascade_tolerance: float
    pysr: PySRConfig | None
    tracks: tuple[MicroTrack, ...]


class _Lockable(_Model):
    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON form."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class FrozenNanoV3(_Lockable):
    """The NanoHybrid v3 equation with everything its features depend on."""

    pool: PoolName
    static: StaticV3Settings
    winner_id: str
    record: EquationRecord


class FrozenMicroV3(_Model):
    """One MicroCross v3 equation with its cross-encoder."""

    model_name: str
    max_length: int
    winner_id: str
    record: EquationRecord
    # M6, reported as the linear residual baseline whatever has won.
    linear: EquationRecord
    suggested_k: int | None


class FrozenV3(_Lockable):
    """Every v3 system, fixed on source data before a target is read."""

    nano: FrozenNanoV3
    micro: dict[MicroSize, FrozenMicroV3]


class HeadToHead(_Model):
    """A system against a designated baseline on the same queries."""

    # "primary": fusion against its own standalone cross-encoder on equal candidates.
    family: Literal["primary", "secondary"]
    # A group of targets, or a single dataset.
    scope: str
    system: str
    baseline: str
    comparison: MacroComparison
    # Query counts over all datasets of the scope.
    wins: int
    ties: int
    losses: int
    # Adjusted within the family and group, or over all single-dataset comparisons.
    p_holm: float


class V3Report(_Model):
    """The complete v3 evaluation of one group of targets."""

    group: TargetGroup
    systems_sha256: str
    pool: PoolName
    cascade_k: int | None
    max_eval_queries: int | None
    n_resamples: int
    equations: dict[ExperimentMode, str]
    cross_encoders: dict[MicroSize, str]
    # Comparisons in here are with BM25.
    datasets: tuple[V2DatasetResult, ...]
    groups: tuple[V2GroupResult, ...]
    # Only defined on all queries of the five Legacy targets.
    gap_closed: dict[str, float] | None
    head_to_head: tuple[HeadToHead, ...]
    dataset_head_to_head: tuple[HeadToHead, ...]
    # Mean milliseconds per query, averaged over datasets.
    latency_ms: dict[str, float]


# ----------------------------------------------------------------------------- scoring


def equation_scores(record: EquationRecord, frame: pd.DataFrame) -> FloatArray:
    """Evaluate a locked equation on candidate rows."""
    columns = (frame[f].to_numpy(dtype=np.float64) for f in record.features)
    result: FloatArray = np.broadcast_to(record.compiled()(*columns), (len(frame),))
    return result


def cascade_rankings(
    frame: pd.DataFrame, k: int | None, scorers: Mapping[str, Scorer]
) -> dict[str, dict[str, list[str]]]:
    """Rank each query's candidates by each scorer, of which only `nano_v3`'s top k count.

    Scorers see the top k alone, with statistics of the top k alone. The remaining
    candidates follow in the order of `nano_v3`.
    """
    if k is None:
        head = compute_micro_features(frame)
        return {name: rank_frame(head, score(head)) for name, score in scorers.items()}
    kept = cascade_top_k(frame, k)
    head = recompute_cascade_micro_features(frame, kept)
    rest = frame.drop(index=frame.index[kept])
    tail = rank_frame(rest, rest["nano_v3"].to_numpy(dtype=np.float64)) if len(rest) else {}
    return {
        name: {q: [*docs, *tail.get(q, [])] for q, docs in rank_frame(head, score(head)).items()}
        for name, score in scorers.items()
    }


def _column(name: str) -> Scorer:
    return lambda frame: frame[name].to_numpy(dtype=np.float64)


def _equation(record: EquationRecord) -> Scorer:
    return lambda frame: equation_scores(record, frame)


def pool_rankings(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Return the candidates of every query, in row order."""
    return {str(q): [str(d) for d in docs] for q, docs in frame.groupby("query_id")["doc_id"]}


def source_rankings(frame: pd.DataFrame, source: SourceName) -> dict[str, list[str]]:
    """Recover one source's ranking from its rank column."""
    hits = frame[frame[rank_column(source)] > 0]
    return rank_frame(hits, -hits[rank_column(source)].to_numpy(dtype=np.float64))


def compare_systems(
    family: Literal["primary", "secondary"],
    scopes: Mapping[str, Sequence[str]],
    pairs: Sequence[tuple[str, str]],
    ndcg: Mapping[str, QueryScores],
    n_resamples: int,
    seed: int,
) -> tuple[HeadToHead, ...]:
    """Test (system, baseline) pairs within every scope; Holm adjusts over all of them."""
    rows: list[HeadToHead] = []
    for scope, datasets in scopes.items():
        for system, baseline in pairs:
            differences = [query_differences(ndcg[d], system, baseline) for d in datasets]
            pooled = np.concatenate(differences)
            wins, losses = int(np.sum(pooled > _TIE)), int(np.sum(pooled < -_TIE))
            rows.append(
                HeadToHead(
                    family=family,
                    scope=scope,
                    system=system,
                    baseline=baseline,
                    comparison=macro_significance_test(differences, n_resamples, seed),
                    wins=wins,
                    ties=pooled.size - wins - losses,
                    losses=losses,
                    p_holm=1.0,
                )
            )
    adjusted = holm_bonferroni({str(i): row.comparison.p_value for i, row in enumerate(rows)})
    return tuple(row.model_copy(update={"p_holm": adjusted[str(i)]}) for i, row in enumerate(rows))


def fit_residual_weight(splits: Sequence[PoolSplit], mode: ExperimentMode) -> float:
    """Return the weight a >= 0 of M6 that maximizes macro NDCG@10 exactly.

    Zero is always a candidate, so the fused ranking is never worse than the standalone
    cross-encoder on these queries.
    """
    features = feature_columns_for_mode(mode)
    law = parse_equation(M6.formula, features, tuple(M6.params))
    objective = RerankObjective(splits)
    sweep = affine_ndcg_sweep(
        [
            affine_queries(
                s.frame,
                s.qrels,
                s.frame["micro_ce_logit"].to_numpy(dtype=np.float64),
                s.frame["nano_v3"].to_numpy(dtype=np.float64),
            )
            for s in splits
        ],
        0.0,
        MAX_RESIDUAL_WEIGHT,
    )

    def value(weight: float) -> float:
        equation = compile_equation(instantiate_template(law, {"a": weight}), features)
        return macro_average(objective(equation, features))

    # Rounding may leave the optimal interval, and the endpoint itself is not swept. Among
    # equals, the first one wins.
    options = [0.0, float(f"{sweep.alpha:.3g}"), sweep.alpha]
    values = [value(weight) for weight in options]
    return next(w for w, v in zip(options, values, strict=True) if v >= max(values) - _TIE)


# ----------------------------------------------------------------------------- pipeline


class V3Pipeline:
    """Runs the v3 phases against `<artifacts>/v3`; external services are injectable."""

    def __init__(
        self,
        config: PipelineConfig,
        v3: V3Config | None = None,
        *,
        load_dataset: Callable[..., RetrievalDataset] = load_beir_dataset,
        backend_factory: Callable[
            [StaticV3Settings], tuple[StaticBackend, StaticBackend]
        ] = load_backends,
        micro_factory: Callable[..., MicroScorer] = ModernBertCrossScorer,
        search: SearchBackend = run_isolated_search,
    ) -> None:
        self.config = config
        self.v3 = v3 or V3Config()
        self._names: dict[Scope, frozenset[str]] = {
            "source": frozenset(s.name for s in (*config.train_datasets, *config.dev_datasets)),
            "legacy": frozenset(s.name for s in config.eval_datasets),
            "fresh": frozenset(s.name for s in self.v3.fresh_datasets),
        }
        self._names["all"] = self._names["legacy"] | self._names["fresh"]
        overlap = (self._names["source"] & self._names["all"]) | (
            self._names["legacy"] & self._names["fresh"]
        )
        if overlap:
            msg = f"Source, legacy, and fresh datasets must be disjoint: {sorted(overlap)}"
            raise DatasetIsolationError(msg)
        self._load_dataset = load_dataset
        self._backend_factory = backend_factory
        self._micro_factory = micro_factory
        self._search = search
        self._backends: tuple[StaticBackend, StaticBackend] | None = None
        self._micro: dict[tuple[str, int], MicroScorer] = {}
        # Only the latest corpus stays in memory.
        self._collection: _Collection | None = None

    # ------------------------------------------------------------------------- artifacts

    @property
    def root(self) -> Path:
        """Directory of all v3 artifacts."""
        return self.config.artifacts_dir / "v3"

    @property
    def nano_path(self) -> Path:
        """Lock file of the NanoHybrid v3 equation."""
        return self.root / "frozen_nano_v3.json"

    @property
    def frozen_path(self) -> Path:
        """Lock file of all v3 systems."""
        return self.root / "frozen_v3.json"

    def _write(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def _read_lock[T: _Lockable](self, path: Path, kind: type[T], command: str) -> T:
        if not path.exists():
            msg = f"{path} does not exist; run `bm26 {command}` first."
            raise FileNotFoundError(msg)
        payload = json.loads(path.read_text())
        system = kind.model_validate(payload["system"])
        if system.digest != payload["sha256"]:
            msg = f"{path} was modified after it was locked."
            raise ValueError(msg)
        return system

    def _write_lock(self, path: Path, system: _Lockable) -> None:
        payload = {"sha256": system.digest, "system": system.model_dump(mode="json")}
        self._write(path.name, json.dumps(payload, indent=2) + "\n")

    def load_nano(self) -> FrozenNanoV3:
        """Read the locked NanoHybrid, verifying its digest, feature models, and pool."""
        nano = self._read_lock(self.nano_path, FrozenNanoV3, "v3-nano")
        if nano.static != self.v3.static:
            msg = f"NanoHybrid v3 was selected on {nano.static}, not on {self.v3.static}."
            raise ValueError(msg)
        if self.v3.pool not in (None, nano.pool):
            msg = f"NanoHybrid v3 was selected on {nano.pool}, not on {self.v3.pool}."
            raise ValueError(msg)
        return nano

    def load_frozen(self) -> FrozenV3:
        """Read all locked systems, verifying that NanoHybrid v3 has not changed since."""
        frozen = self._read_lock(self.frozen_path, FrozenV3, "v3-micro")
        if frozen.nano != self.load_nano():
            msg = f"{self.frozen_path} holds another NanoHybrid v3; run `bm26 v3-micro` again."
            raise ValueError(msg)
        return frozen

    # ------------------------------------------------------------------------- isolation

    def _allow(self, spec: DatasetSplitSpec, scope: Scope) -> None:
        """Raise unless a dataset belongs to the scope of the running phase."""
        if spec.name not in self._names[scope]:
            msg = f"{spec.name} must not be read here; allowed: {sorted(self._names[scope])}."
            raise DatasetIsolationError(msg)

    def _open(
        self, spec: DatasetSplitSpec, scope: Scope, max_queries: int | None = None
    ) -> RetrievalDataset:
        """Load a dataset of the scope; nothing else calls the loader."""
        self._allow(spec, scope)
        return self._load_dataset(spec, max_queries=max_queries, seed=self.config.seed)

    # -------------------------------------------------------------------------- features

    def _pos2(self) -> Pos2Params:
        if self.v3.pos2 is not None:
            return self.v3.pos2
        params = V2Pipeline(self.config).load_core().tuning.pos2.params
        if not isinstance(params, Pos2Params):
            msg = f"Expected Pos2 parameters, got {params.family}."
            raise TypeError(msg)
        return params

    def _check_inherited_laws(self) -> None:
        """Raise if the v2.1 lock of this directory holds other equations than v3 inherits."""
        v2 = V2Pipeline(self.config, V2Config(dev_pools="union"))
        if not selection_path(v2).exists():
            logger.info("No v2.1 lock file; using the published v2.1 equations.")
            return
        winners = {t.mode: t.winner.record.expression for t in load_selection(v2).tracks}
        inherited: dict[ExperimentMode, str] = {
            "bm26_lexical_v2": self.v3.static.lexical_law,
            "bm26_nanohybrid_v2": NANOHYBRID_V2_1_LAW,
        }
        for mode, law in inherited.items():
            features = feature_columns_for_mode(mode)
            if parse_equation(winners[mode], features) != parse_equation(law, features):
                msg = f"{selection_path(v2)} locks {winners[mode]!r} for {mode}, not {law!r}."
                raise ValueError(msg)

    def _load_backends(self) -> tuple[StaticBackend, StaticBackend]:
        if self._backends is None:
            self._backends = self._backend_factory(self.v3.static)
        return self._backends

    def _collect(self, dataset: RetrievalDataset, bm25: BM25Params) -> _Collection:
        cached = self._collection
        if cached is not None and (cached.name, cached.bm25) == (dataset.name, bm25):
            return cached
        # Release the previous corpus before building the next one.
        self._collection = cached = None
        gc.collect()
        potion, mrl = self._load_backends()
        logger.info("Indexing %s (%d documents)", dataset.name, len(dataset.corpus))
        weighting = self.config.query_weighting
        index = InvertedIndex(dataset.corpus)
        lexical = LexicalV2Extractor(index, dataset.corpus, bm25=bm25, weighting=weighting)
        self._collection = _Collection(
            name=dataset.name,
            index=index,
            bm25=bm25,
            lexical=lexical,
            features=DualStaticV3Extractor(
                lexical,
                dataset.corpus,
                potion,
                mrl,
                theta=self.v3.static.theta,
                lexical_law=self.v3.static.lexical_law,
            ),
        )
        return self._collection

    def _features(
        self,
        collection: _Collection,
        queries: Mapping[str, str],
        candidates: Mapping[str, pd.DataFrame],
        watch: _Stopwatch,
    ) -> pd.DataFrame:
        """Add all NanoHybrid v3 features to the candidates, one row per pair."""
        parts = []
        for qid, found in candidates.items():
            if found.empty:
                continue
            text, doc_ids = queries[qid], [str(d) for d in found["doc_id"]]
            with watch.time("lexical_features"):
                lexical = collection.lexical.extract_batch(text, doc_ids)
            with watch.time("static_features"):
                columns = collection.features.extract_batch(text, doc_ids, lexical)
            parts.append(found.assign(query_id=qid, **columns))
        if not parts:
            msg = f"{collection.name}: no query has any candidate."
            raise ValueError(msg)
        return pd.concat(parts, ignore_index=True)

    def _train_pool(self, spec: DatasetSplitSpec, *, build: bool = True) -> pd.DataFrame:
        """Add v3 features to one teacher-scored v1 pool; its logits are reused as they are."""
        self._allow(spec, "source")
        source = self.config.artifacts_dir / "pools" / f"{spec.name}-{spec.split}.parquet"
        if not source.exists():
            msg = f"{source} does not exist; run `bm26 prepare` or copy the Colab pools there."
            raise FileNotFoundError(msg)
        # The pool describes itself: its settings may differ from the current config.
        scored, found = load_scored_pool(source)
        if found.dataset != spec or found.query_weighting != self.config.query_weighting:
            msg = f"{source} holds {found.dataset} with {found.query_weighting} query weights."
            raise ValueError(msg)
        settings = FeaturePoolSettings(
            dataset=spec,
            candidates=f"v1:{hashlib.sha256(source.read_bytes()).hexdigest()}",
            max_queries=found.max_queries,
            seed=found.seed,
            bm25=found.bm25,
            pos2=None,
            query_weighting=found.query_weighting,
            static=self.v3.static,
        )
        path = self.root / "pools" / "train" / source.name
        cached = _load_table(path, settings)
        if cached is not None:
            return cached[0]
        if not build:
            msg = f"{path} is missing or outdated; run `bm26 v3-pools` first."
            raise FileNotFoundError(msg)

        dataset = self._open(spec, "source")
        watch = _Stopwatch()
        candidates = {
            str(q): rows[["doc_id"]] for q, rows in scored.groupby("query_id", sort=False)
        }
        features = self._features(
            self._collect(dataset, found.bm25), dataset.queries, candidates, watch
        )
        kept = scored[["query_id", "doc_id", "teacher_logit", "bm25"]]
        frame = kept.merge(features, on=["query_id", "doc_id"], how="left", validate="one_to_one")
        # Both versions compute these; a difference means that the corpus has changed.
        for name in ("bm25_norm", "early_ev", "idf_cov"):
            if not np.allclose(frame[name], scored[name], rtol=0.0, atol=1e-6):
                msg = f"{source}: {name} does not match the loaded corpus of {spec.name}."
                raise ValueError(msg)
        _save_table(path, frame, settings, watch.per_query_ms(len(candidates)))
        logger.info("Built train pool %s/%s: %d rows", spec.name, spec.split, len(frame))
        return frame

    def _union_pool(
        self,
        spec: DatasetSplitSpec,
        dataset: RetrievalDataset,
        scope: Scope,
        pool: PoolSpec,
        max_queries: int | None = None,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        """Build or load the features of all candidates of a pool, with their source ranks."""
        self._allow(spec, scope)
        cfg = self.config
        settings = FeaturePoolSettings(
            dataset=spec,
            candidates=str(pool),
            max_queries=max_queries,
            seed=cfg.seed,
            bm25=cfg.bm25,
            pos2=self._pos2() if pool.pos2 else None,
            query_weighting=cfg.query_weighting,
            static=self.v3.static,
        )
        directory = "dev" if scope == "source" else "eval"
        path = self.root / "pools" / directory / _file_name(spec, max_queries)
        cached = _load_table(path, settings)
        if cached is not None:
            return cached

        collection = self._collect(dataset, cfg.bm25)
        sources = DualStaticCorpusIndex(
            collection.index,
            dataset.corpus,
            *self._load_backends(),
            bm25=cfg.bm25,
            pos2=settings.pos2,
            weighting=cfg.query_weighting,
        )
        sources.prepare(tuple(pool.quotas))
        watch = _Stopwatch()
        candidates = {}
        for qid, text in dataset.queries.items():
            rankings: dict[SourceName, list[str]] = {}
            for source, depth in pool.quotas.items():
                with watch.time(rank_column(source)):
                    rankings[source] = sources.retrieve(
                        source, text, depth, exclude_doc_ids=dataset.excluded_doc_ids(qid)
                    )
            candidates[qid] = unite(rankings)
        frame = self._features(collection, dataset.queries, candidates, watch)
        timing = watch.per_query_ms(len(dataset.queries))
        _save_table(path, frame, settings, timing)
        logger.info("Built %s pool %s/%s: %d rows", directory, spec.name, spec.split, len(frame))
        return frame, timing

    def source_pools(
        self,
    ) -> tuple[dict[DatasetSplitSpec, pd.DataFrame], dict[DatasetSplitSpec, _DevPool]]:
        """Build or load every source pool, visiting splits of one corpus consecutively."""
        self._check_inherited_laws()
        train: dict[DatasetSplitSpec, pd.DataFrame] = {}
        dev: dict[DatasetSplitSpec, _DevPool] = {}
        specs = (*self.config.train_datasets, *self.config.dev_datasets)
        for spec in sorted(specs, key=lambda s: s.name):
            if spec in self.config.train_datasets:
                train[spec] = self._train_pool(spec)
            else:
                dataset = self._open(spec, "source")
                frame, timing = self._union_pool(spec, dataset, "source", _full_union())
                dev[spec] = _DevPool(frame, timing, dataset.positive_qrels())
        return (
            {s: train[s] for s in self.config.train_datasets},
            {s: dev[s] for s in self.config.dev_datasets},
        )

    def _logits(
        self,
        spec: DatasetSplitSpec,
        frame: pd.DataFrame,
        model_name: str,
        max_length: int,
        directory: str,
        dataset: Callable[[], RetrievalDataset] | None,
    ) -> tuple[FloatArray, float]:
        """Return the logit of every row, and the mean milliseconds per scored pair.

        Only pairs that no earlier run has scored are scored, block by block, so that an
        interrupted run loses little. Without a dataset, all pairs must be cached.
        """
        settings = LogitSettings(dataset=spec, model_name=model_name, max_length=max_length)
        slug = model_name.rsplit("/", 1)[-1]
        path = self.root / "pools" / directory / f"ce-{slug}" / _file_name(spec, None)
        keys = ["query_id", "doc_id"]
        known, timing = _load_table(path, settings) or (
            pd.DataFrame({"query_id": [], "doc_id": [], "micro_ce_logit": []}).astype(
                {"query_id": str, "doc_id": str, "micro_ce_logit": np.float64}
            ),
            {"ms_per_pair": 0.0},
        )
        found = frame[keys].merge(known, on=keys, how="left", validate="one_to_one")
        todo = found.loc[found["micro_ce_logit"].isna(), keys]
        if len(todo):
            if dataset is None:
                msg = f"{path} lacks {len(todo)} pairs; run `bm26 v3-micro` first."
                raise FileNotFoundError(msg)
            texts = dataset()
            key = (model_name, max_length)
            if key not in self._micro:
                self._micro[key] = self._micro_factory(model_name, max_length=max_length)
            for start in range(0, len(todo), _CE_BLOCK):
                block = todo.iloc[start : start + _CE_BLOCK]
                pairs = [
                    (texts.queries[str(q)], texts.corpus[str(d)].full_text)
                    for q, d in zip(block["query_id"], block["doc_id"], strict=True)
                ]
                watch = _Stopwatch()
                with watch.time("ce"):
                    logits = self._micro[key].score_pairs(pairs)
                spent = timing["ms_per_pair"] * len(known) + 1000.0 * watch.seconds["ce"]
                known = pd.concat([known, block.assign(micro_ce_logit=logits)], ignore_index=True)
                timing = {"ms_per_pair": spent / len(known)}
                _save_table(path, known, settings, timing)
                logger.info(
                    "%s on %s/%s: %d of %d new pairs",
                    slug,
                    spec.name,
                    spec.split,
                    min(start + _CE_BLOCK, len(todo)),
                    len(todo),
                )
            found = frame[keys].merge(known, on=keys, how="left", validate="one_to_one")
        return found["micro_ce_logit"].to_numpy(dtype=np.float64), timing["ms_per_pair"]

    # ---------------------------------------------------------------------- phase: pools

    def pools(self) -> PoolComparison:
        """Build all source pools, and compare U1-U5 on source dev with a frozen scorer."""
        _, dev = self.source_pools()
        scorer = _record("bm26_nanohybrid_v2", NANOHYBRID_V2_1_LAW, {})
        comparison = PoolComparison(
            scorer=NANOHYBRID_V2_1_LAW,
            pools=tuple(
                PoolResult(
                    pool=name,
                    description=str(pool),
                    datasets=tuple(
                        _pool_result(spec.name, found, pool, _equation(scorer))
                        for spec, found in dev.items()
                    ),
                )
                for name, pool in POOLS.items()
            ),
        )
        self._write("pool_comparison.json", comparison.model_dump_json(indent=2))
        self._write("pool_comparison.md", pool_markdown(comparison))
        return comparison

    # ----------------------------------------------------------------------- phase: nano

    def _halves(
        self, frames: Mapping[DatasetSplitSpec, pd.DataFrame], qrels: Mapping[str, Qrels]
    ) -> DevHalves:
        """Split dev queries exactly as v2 does, so inherited equations stay comparable."""
        halves: tuple[list[PoolSplit], list[PoolSplit]] = [], []
        for spec, frame in frames.items():
            judged = qrels[spec.name]
            split = split_dev_queries(list(judged), self.config.seed)
            for part, query_ids in zip(halves, split, strict=True):
                kept = frame[frame["query_id"].isin(query_ids)].reset_index(drop=True)
                part.append(PoolSplit(spec.name, kept, {q: judged[q] for q in query_ids}))
        return DevHalves(tuple(halves[0]), tuple(halves[1]))

    def _candidate(
        self,
        candidate_id: str,
        name: str,
        origin: Origin,
        mode: ExperimentMode,
        expression: str,
        halves: DevHalves,
        params: Mapping[str, float] | None = None,
    ) -> V3Candidate:
        features = feature_columns_for_mode(mode)
        expr = parse_equation(expression, features)
        compiled = compile_equation(expr, features)
        # MicroCross multiplies NanoHybrid by nonnegative evidence, so its own sign matters.
        certify = certify_nonnegative if mode == NANO_MODE else certify_monotone
        return V3Candidate(
            id=candidate_id,
            name=name,
            origin=origin,
            record=_record(mode, expression, halves.select(compiled, features)),
            polish_ndcg=macro_average(halves.polish(compiled, features)),
            eligible=certify(expr) and is_valid_equation(expr, mode, require_monotone=True),
            params=dict(params or {}),
        )

    def _template_candidates(
        self, mode: ExperimentMode, templates: Sequence[AstraTemplate], halves: DevHalves
    ) -> list[V3Candidate]:
        """Score each template with its initial constants and with polished ones."""
        features = feature_columns_for_mode(mode)
        found = []
        for template in templates:
            expr = parse_equation(template.formula, features, tuple(template.params))
            initial = {name: p.init for name, p in template.params.items()}
            polished = polish_template(
                expr,
                features,
                initial,
                {name: p.bounds for name, p in template.params.items()},
                halves.polish,
                self.config.polish,
                lambda e: is_valid_equation(e, mode, require_monotone=True),
            )
            logger.info("%s: %.4f -> %.4f", template.id, polished.initial_ndcg, polished.ndcg)
            raw = equation_string(instantiate_template(expr, initial))
            found += [
                self._candidate(template.id, template.name, "template", mode, raw, halves, initial),
                self._candidate(
                    f"{template.id}-polished",
                    template.name,
                    "polished_template",
                    mode,
                    polished.expression,
                    halves,
                    polished.params,
                ),
            ]
        return found

    def _searched_candidates(
        self,
        mode: ExperimentMode,
        frames: Mapping[DatasetSplitSpec, pd.DataFrame],
        halves: DevHalves,
    ) -> list[V3Candidate]:
        """Run the monotone PySR search on source train; return its polished finalists."""
        cfg = self.config
        # Document-level modes never read the index of a pool.
        unused = InvertedIndex({"-": Document(doc_id="-")})
        try:
            evolved = evolve_equations(
                mode,
                [TrainingPool(spec.name, frame, unused, {}) for spec, frame in frames.items()],
                halves.polish,
                halves.select,
                pysr=self._pysr(),
                sampler=cfg.pairs,
                polish=cfg.polish,
                weighting=cfg.query_weighting,
                max_finalists=cfg.max_finalists,
                tolerance=cfg.selection_tolerance,
                search=self._search,
                require_monotone=True,
            )
        except NoValidEquationError as error:
            # The templates remain; the report shows that the search added nothing.
            logger.warning("%s", error)
            return []
        return [
            self._candidate(f"P{i}", "monotone_search", "pysr", mode, record.expression, halves)
            for i, record in enumerate(evolved.finalists, start=1)
        ]

    def _pysr(self) -> PySRConfig:
        return self.v3.pysr.model_copy(update={"grammar": "monotone"})

    def _learned(
        self, frames: Sequence[pd.DataFrame], mode: ExperimentMode, names: Sequence[str]
    ) -> dict[str, LearnedRanker]:
        fitted = fit_learned_baselines(
            frames, feature_columns_for_mode(mode), self.config.pairs, seed=self.config.seed
        )
        return {name: fitted[name] for name in names}

    def _select(self, candidates: Sequence[V3Candidate]) -> V3Candidate:
        """Return the simplest eligible candidate within the tolerance of the best one."""
        eligible = [c for c in candidates if c.eligible]
        best = select_best_equation([c.record for c in eligible], self.config.selection_tolerance)
        return next(c for c in eligible if c.record == best)

    def nano(self, *, run_pysr: bool = True) -> NanoSelection:
        """Fit the N6-N10 laws on source dev, choose one certified equation, and lock it."""
        train, dev = self.source_pools()
        name = self.v3.pool or DEFAULT_POOL
        frames = {spec: select_pool(found.frame, POOLS[name]) for spec, found in dev.items()}
        halves = self._halves(frames, {spec.name: found.qrels for spec, found in dev.items()})

        systems: dict[str, Scorer] = {
            "bm26_lexical_v2_1": _column("lex_v2_1"),
            "bm26_nanohybrid_v2_1": _equation(
                _record("bm26_nanohybrid_v2", NANOHYBRID_V2_1_LAW, {})
            ),
        }
        for model_name, model in self._learned(
            list(train.values()), NANO_MODE, LEARNED_NANO
        ).items():
            systems[f"{model_name}_nanohybrid_v3"] = model.score

        candidates = self._template_candidates(NANO_MODE, NANO_TEMPLATES, halves)
        if run_pysr:
            candidates += self._searched_candidates(NANO_MODE, train, halves)
        winner = self._select(candidates)
        selection = NanoSelection(
            pool=name,
            tolerance=self.config.selection_tolerance,
            pysr=self._pysr() if run_pysr else None,
            baselines=tuple(_baseline(n, score, halves) for n, score in systems.items()),
            candidates=tuple(candidates),
            winner_id=winner.id,
        )
        frozen = FrozenNanoV3(
            pool=name, static=self.v3.static, winner_id=winner.id, record=winner.record
        )
        self._write_lock(self.nano_path, frozen)
        self._write("nano_selection.json", selection.model_dump_json(indent=2))
        self._write("nano_selection.md", nano_markdown(selection, frozen.digest))
        logger.info("NanoHybrid v3: %s wins with %s", winner.id, winner.record.expression)
        return selection

    # ---------------------------------------------------------------------- phase: micro

    def _micro_train(
        self, nano: FrozenNanoV3, model_name: str, max_length: int, *, score: bool
    ) -> dict[DatasetSplitSpec, pd.DataFrame]:
        """Add cross-encoder features and `nano_v3` to the training pools."""
        frames = {}
        for spec in self.config.train_datasets:
            frame = self._train_pool(spec, build=score)
            logits, _ = self._logits(
                spec,
                frame,
                model_name,
                max_length,
                "train",
                partial(self._open, spec, "source") if score else None,
            )
            frames[spec] = compute_micro_features(
                frame.assign(nano_v3=equation_scores(nano.record, frame), micro_ce_logit=logits)
            )
        return frames

    def micro(
        self, sizes: Sequence[MicroSize] = MICRO_SIZES, *, run_pysr: bool = True
    ) -> MicroSelection:
        """Fit the M6-M10 laws around each cross-encoder, choose one each, and lock them."""
        if not sizes:
            msg = "Name at least one cross-encoder."
            raise ValueError(msg)
        nano = self.load_nano()
        _, dev = self.source_pools()
        pools = {}
        for spec, found in dev.items():
            frame = select_pool(found.frame, POOLS[nano.pool])
            pools[spec] = frame.assign(nano_v3=equation_scores(nano.record, frame))
        qrels: dict[str, Qrels] = {spec.name: found.qrels for spec, found in dev.items()}
        tracks = [self._micro_track(size, nano, pools, qrels, run_pysr) for size in sizes]
        selection = MicroSelection(
            nano_sha256=nano.digest,
            tolerance=self.config.selection_tolerance,
            cascade_tolerance=self.v3.cascade_tolerance,
            pysr=self._pysr() if run_pysr else None,
            tracks=tuple(tracks),
        )
        # Models may be selected in separate runs, as long as NanoHybrid stays the same.
        locked: dict[MicroSize, FrozenMicroV3] = {}
        if self.frozen_path.exists():
            previous = self._read_lock(self.frozen_path, FrozenV3, "v3-micro")
            if previous.nano == nano:
                locked.update(previous.micro)
        for track in tracks:
            locked[track.size] = FrozenMicroV3(
                model_name=track.model_name,
                max_length=track.max_length,
                winner_id=track.winner_id,
                record=track.winner.record,
                linear=next(c.record for c in track.candidates if c.id == M6.id),
                suggested_k=track.suggested_k,
            )
        frozen = FrozenV3(nano=nano, micro={s: locked[s] for s in MICRO_SIZES if s in locked})
        self._write_lock(self.frozen_path, frozen)
        self._write("micro_selection.json", selection.model_dump_json(indent=2))
        self._write("micro_selection.md", micro_markdown(selection, frozen.digest))
        return selection

    def _micro_track(
        self,
        size: MicroSize,
        nano: FrozenNanoV3,
        pools: Mapping[DatasetSplitSpec, pd.DataFrame],
        qrels: Mapping[str, Qrels],
        run_pysr: bool,
    ) -> MicroTrack:
        mode, model_name, max_length = MICRO_MODES[size], MICRO_V3_MODELS[size], self.v3.max_length
        train = self._micro_train(nano, model_name, max_length, score=True)
        frames = {}
        for spec, pool in pools.items():
            logits, _ = self._logits(
                spec,
                pool,
                model_name,
                max_length,
                "dev",
                partial(self._open, spec, "source"),
            )
            frame = compute_micro_features(pool.assign(micro_ce_logit=logits))
            if rank_frame(frame, logits) != rank_frame(frame, _column("micro_ce_z")(frame)):
                msg = f"{spec.name}: raw logits of {model_name} and their z-scores disagree."
                raise RuntimeError(msg)
            frames[spec] = frame
        halves = self._halves(frames, qrels)

        logistic = self._learned(list(train.values()), mode, ("pairwise_logistic",))
        systems: dict[str, Scorer] = {
            f"micro_ce_raw_{size}": _column("micro_ce_logit"),
            f"micro_ce_z_{size}": _column("micro_ce_z"),
            "bm26_nanohybrid_v3": _column("nano_v3"),
            f"pairwise_logistic_micro_v3_{size}": logistic["pairwise_logistic"].score,
        }
        weight = fit_residual_weight(halves.polish_splits, mode)
        law = parse_equation(M6.formula, feature_columns_for_mode(mode), tuple(M6.params))
        linear = equation_string(instantiate_template(law, {"a": weight}))
        raw = self._candidate(
            "M6-zero", "standalone_cross_encoder", "containment", mode, "micro_ce_logit", halves
        )
        candidates = [
            self._candidate(M6.id, M6.name, "affine_sweep", mode, linear, halves, {"a": weight}),
            *self._template_candidates(mode, MICRO_TEMPLATES, halves),
        ]
        if run_pysr:
            candidates += self._searched_candidates(mode, train, halves)
        winner = self._select(candidates)
        if winner.record.macro_ndcg < raw.record.macro_ndcg:
            # No fusion helps on unseen queries, so keep the baseline that all of them contain.
            winner = raw
        logger.info("%s: %s wins with %s", mode, winner.id, winner.record.expression)
        frontier = cascade_frontier(
            halves.select_splits,
            _equation(winner.record),
            self.v3.frontier_resamples,
            self.config.seed,
        )
        return MicroTrack(
            size=size,
            model_name=model_name,
            max_length=max_length,
            baselines=tuple(_baseline(n, score, halves) for n, score in systems.items()),
            candidates=(raw, *candidates),
            winner_id=winner.id,
            frontier=frontier,
            suggested_k=next(
                p.k for p in frontier if p.fusion_loss.delta >= -self.v3.cascade_tolerance
            ),
        )

    # ------------------------------------------------------------------- phase: evaluate

    def targets(
        self, group: TargetGroup
    ) -> list[tuple[Literal["legacy", "fresh"], DatasetSplitSpec]]:
        """Return the target splits of a group."""
        legacy = [("legacy", spec) for spec in self.config.eval_datasets]
        fresh = [("fresh", spec) for spec in self.v3.fresh_datasets]
        members = {"legacy": legacy, "fresh": fresh, "all": [*legacy, *fresh]}
        return members[group]  # type: ignore[return-value]

    def evaluate(
        self,
        group: TargetGroup = "legacy",
        *,
        sizes: Sequence[MicroSize] | None = None,
        cascade_k: int | None = None,
        n_resamples: int = 10_000,
    ) -> V3Report:
        """Evaluate the locked systems on one group of targets, and on no other dataset.

        With `cascade_k`, cross-encoders score only the top k of NanoHybrid v3. Otherwise
        they score every candidate, and smaller cascades are simulated from those logits.
        """
        if cascade_k is not None and cascade_k < 1:
            msg = "cascade_k must be positive."
            raise ValueError(msg)
        targets = self.targets(group)
        for _, spec in targets:
            self._allow(spec, group)
        frozen = self.load_frozen()
        chosen = tuple(frozen.micro) if sizes is None else tuple(dict.fromkeys(sizes))
        missing = [size for size in chosen if size not in frozen.micro]
        if missing:
            msg = f"{missing} are not locked; run `bm26 v3-micro --models {','.join(missing)}`."
            raise ValueError(msg)
        nano, micro = frozen.nano, {size: frozen.micro[size] for size in chosen}

        rerankers = self._nano_systems(nano)
        fusions = {size: self._micro_systems(size, nano, micro[size]) for size in chosen}
        seed = self.config.seed
        stages: dict[str, Stage] = {}
        results: list[V2DatasetResult] = []
        ndcg: dict[str, QueryScores] = {}
        latencies: list[dict[str, float]] = []
        for member, spec in targets:
            dataset = self._open(spec, group, self.v3.max_eval_queries)
            runs, frame, latency = self._target_runs(
                spec, dataset, group, nano, rerankers, micro, fusions, cascade_k
            )
            stages = {name: "retrieval" if name == REFERENCE else "rerank" for name in runs}
            result, ndcg[spec.name] = evaluate_target(
                dataset, member, frame, runs, n_resamples=n_resamples, seed=seed
            )
            results.append(result)
            latencies.append(latency)
            logger.info("Evaluated %s: %d queries", spec.name, result.num_queries)

        datasets, groups = summarize_targets(results, ndcg, stages, n_resamples, seed)
        scopes = {
            name: [r.dataset for r in members]
            for name, members in group_members(datasets).items()
            # A single group equals the combined one.
            if name != "combined" or group == "all"
        }
        primary, secondary = _designated_pairs(chosen, cascade_k)
        report = V3Report(
            group=group,
            systems_sha256=frozen.digest,
            pool=nano.pool,
            cascade_k=cascade_k,
            max_eval_queries=self.v3.max_eval_queries,
            n_resamples=n_resamples,
            equations={
                NANO_MODE: nano.record.expression,
                **{MICRO_MODES[s]: system.record.expression for s, system in micro.items()},
            },
            cross_encoders={size: system.model_name for size, system in micro.items()},
            datasets=datasets,
            groups=tuple(g for g in groups if g.group in scopes),
            gap_closed=self._gap_closed(groups),
            head_to_head=tuple(
                test
                for name, members in scopes.items()
                for test in (
                    *compare_systems("primary", {name: members}, primary, ndcg, n_resamples, seed),
                    *compare_systems(
                        "secondary", {name: members}, secondary, ndcg, n_resamples, seed
                    ),
                )
            ),
            dataset_head_to_head=compare_systems(
                "primary",
                {r.dataset: [r.dataset] for r in datasets},
                primary,
                ndcg,
                n_resamples,
                seed,
            ),
            latency_ms={
                name: float(np.mean([latency[name] for latency in latencies]))
                for name in latencies[0]
            },
        )
        self._write(f"results_v3_{group}.json", report.model_dump_json(indent=2))
        self._write(f"report_v3_{group}.md", evaluation_markdown(report))
        return report

    def _nano_systems(self, nano: FrozenNanoV3) -> dict[str, Scorer]:
        """Return all rerankers that need no transformer."""
        train = [self._train_pool(spec, build=False) for spec in self.config.train_datasets]
        learned = self._learned(train, NANO_MODE, LEARNED_NANO)
        return {
            "bm26_lexical_v2_1": _column("lex_v2_1"),
            "bm26_nanohybrid_v2_1": _equation(
                _record("bm26_nanohybrid_v2", NANOHYBRID_V2_1_LAW, {})
            ),
            NANO_MODE: _equation(nano.record),
            **{f"{name}_nanohybrid_v3": model.score for name, model in learned.items()},
        }

    def _micro_systems(
        self, size: MicroSize, nano: FrozenNanoV3, system: FrozenMicroV3
    ) -> dict[str, Scorer]:
        """Return all rerankers around one cross-encoder; the learned one uses cached logits."""
        train = self._micro_train(nano, system.model_name, system.max_length, score=False)
        learned = self._learned(list(train.values()), MICRO_MODES[size], ("pairwise_logistic",))
        return {
            f"micro_ce_raw_{size}": _column("micro_ce_logit"),
            f"micro_ce_z_{size}": _column("micro_ce_z"),
            f"micro_raw_plus_nano_{size}": _equation(system.linear),
            MICRO_MODES[size]: _equation(system.record),
            f"pairwise_logistic_micro_v3_{size}": learned["pairwise_logistic"].score,
        }

    def _target_runs(
        self,
        spec: DatasetSplitSpec,
        dataset: RetrievalDataset,
        group: TargetGroup,
        nano: FrozenNanoV3,
        rerankers: Mapping[str, Scorer],
        micro: Mapping[MicroSize, FrozenMicroV3],
        fusions: Mapping[MicroSize, Mapping[str, Scorer]],
        cascade_k: int | None,
    ) -> tuple[dict[str, Rankings], pd.DataFrame, dict[str, float]]:
        """Rank one target with every system; return also its candidates and step latencies."""
        # BM25 is the reference even if the pool does not retrieve with it.
        pool = POOLS[nano.pool]
        wide = pool.model_copy(update={"bm25": max(pool.bm25, 100)})
        everything, timing = self._union_pool(spec, dataset, group, wide, self.v3.max_eval_queries)
        runs: dict[str, dict[str, list[str]]] = {REFERENCE: source_rankings(everything, "bm25")}
        watch = _Stopwatch()
        frame = select_pool(everything, pool)
        with watch.time("nano_fusion"):
            frame = frame.assign(nano_v3=equation_scores(nano.record, frame))
        runs.update({name: rank_frame(frame, score(frame)) for name, score in rerankers.items()})
        num_queries = len(dataset.queries)
        latency = {
            **{
                name.replace("rank_", "retrieve_"): value
                for name, value in timing.items()
                if name.removeprefix("rank_") in pool.quotas or not name.startswith("rank_")
            },
            **watch.per_query_ms(num_queries),
        }
        for size, system in micro.items():
            scored = np.arange(len(frame)) if cascade_k is None else cascade_top_k(frame, cascade_k)
            logits = np.full(len(frame), np.nan)
            logits[scored], ms_per_pair = self._logits(
                spec,
                frame.iloc[scored].reset_index(drop=True),
                system.model_name,
                system.max_length,
                "eval",
                lambda: dataset,
            )
            scorable = frame.assign(micro_ce_logit=logits)
            depths: list[int | None] = [cascade_k]
            if cascade_k is None:
                depths += SIMULATED_CASCADES
            for k in depths:
                scorers = {
                    f"{name}{_suffix(k)}": score
                    for name, score in fusions[size].items()
                    # Simulated cascades only repeat the primary comparison.
                    if k == cascade_k or name in (MICRO_MODES[size], f"micro_ce_raw_{size}")
                }
                runs.update(cascade_rankings(scorable, k, scorers))
                pairs = len(frame) if k is None else cascade_top_k(frame, k).size
                latency[f"cross_encoder_{size}{_suffix(k)}"] = ms_per_pair * pairs / num_queries
        completed = {name: complete_rankings(dataset.queries, run) for name, run in runs.items()}
        return completed, frame, latency

    def _gap_closed(self, groups: Sequence[V2GroupResult]) -> dict[str, float] | None:
        """Return each system's share of the Legacy-5 gap between BM25 and Qwen3-4B."""
        if self._names["legacy"] != LEGACY_NAMES or self.v3.max_eval_queries is not None:
            return None
        gap = LEGACY_QWEN_NDCG - LEGACY_BM25_NDCG
        legacy = next((g for g in groups if g.group == "legacy"), None)
        if legacy is None:
            return None
        return {s.system: (s.ndcg_at_10 - LEGACY_BM25_NDCG) / gap for s in legacy.systems}


# ------------------------------------------------------------------------------ helpers


@dataclass(frozen=True, slots=True)
class _DevPool:
    """The full candidate union of one source dev split."""

    frame: pd.DataFrame
    timing: dict[str, float]
    qrels: dict[str, dict[str, float]]


def _file_name(spec: DatasetSplitSpec, max_queries: int | None) -> str:
    # A smoke run must not replace the pools of a full one.
    sample = "" if max_queries is None else f"-q{max_queries}"
    return f"{spec.name}-{spec.split}{sample}.parquet"


def _suffix(k: int | None) -> str:
    return "" if k is None else f"@{k}"


def _full_union() -> PoolSpec:
    """Return the smallest pool that contains U1-U5."""
    depths = {s: max(pool.quotas.get(s, 0) for pool in POOLS.values()) for s in SOURCES}
    return PoolSpec.model_validate(depths)


def _record(
    mode: ExperimentMode, expression: str, ndcg_by_dataset: dict[str, float]
) -> EquationRecord:
    return EquationRecord(
        mode=mode,
        expression=expression,
        complexity=expression_complexity(
            parse_equation(expression, feature_columns_for_mode(mode))
        ),
        ndcg_by_dataset=ndcg_by_dataset,
    )


def _split_ndcg(splits: Sequence[PoolSplit], score: Scorer) -> dict[str, float]:
    return {
        s.name: float(
            np.mean(
                list(
                    per_query_ndcg(
                        s.qrels, complete_rankings(s.qrels, rank_frame(s.frame, score(s.frame)))
                    ).values()
                )
            )
        )
        for s in splits
    }


def _baseline(name: str, score: Scorer, halves: DevHalves) -> V3Baseline:
    return V3Baseline(
        name=name,
        polish_ndcg=macro_average(_split_ndcg(halves.polish_splits, score)),
        ndcg_by_dataset=_split_ndcg(halves.select_splits, score),
    )


def _pool_result(dataset: str, dev: _DevPool, pool: PoolSpec, score: Scorer) -> PoolDatasetResult:
    frame, qrels = select_pool(dev.frame, pool), dev.qrels
    ranked = complete_rankings(qrels, rank_frame(frame, score(frame)))
    metrics = evaluate_rankings(qrels, ranked)
    candidates = complete_rankings(qrels, pool_rankings(frame))
    relevant = np.array(
        [d in qrels.get(q, {}) for q, d in zip(frame["query_id"], frame["doc_id"], strict=True)],
        dtype=np.bool_,
    )
    hits = {source: retrieved_by(frame, source, k) for source, k in pool.quotas.items()}
    support = np.sum(list(hits.values()), axis=0)
    sizes = [len(docs) for docs in candidates.values()]
    feature_ms = dev.timing["lexical_features"] + dev.timing["static_features"]
    return PoolDatasetResult(
        dataset=dataset,
        ndcg_at_10=metrics.ndcg_at_10,
        recall_at_100=metrics.recall_at_100,
        union_recall=float(
            np.mean(
                [len(rels.keys() & set(candidates[q])) / len(rels) for q, rels in qrels.items()]
            )
        ),
        oracle_ndcg_at_10=compute_candidate_oracle_ndcg(qrels, candidates),
        unique_relevant={
            source: int(np.sum(relevant & hit & (support == 1))) for source, hit in hits.items()
        },
        mean_candidates=float(np.mean(sizes)),
        p95_candidates=float(np.percentile(sizes, 95)),
        retrieval_ms=sum(dev.timing[rank_column(source)] for source in hits),
        rerank_ms=feature_ms * len(frame) / len(dev.frame),
    )


def cascade_frontier(
    splits: Sequence[PoolSplit], fusion: Scorer, n_resamples: int, seed: int
) -> tuple[FrontierPoint, ...]:
    """Measure what a cascade loses at each depth, on exactly the pairs it would score."""
    scorers: dict[str, Scorer] = {"raw": _column("micro_ce_logit"), "fusion": fusion}
    full = {s.name: cascade_rankings(s.frame, None, scorers) for s in splits}
    full_ndcg = {
        s.name: per_query_ndcg(s.qrels, complete_rankings(s.qrels, full[s.name]["fusion"]))
        for s in splits
    }
    points = []
    for k in CASCADE_GRID:
        rows: dict[str, list[float]] = {}
        losses = []
        for s in splits:
            kept = s.frame if k is None else s.frame.iloc[cascade_top_k(s.frame, k)]
            pool, head = pool_rankings(s.frame), pool_rankings(kept)
            runs = full[s.name] if k is None else cascade_rankings(s.frame, k, scorers)
            ndcg = {
                name: per_query_ndcg(s.qrels, complete_rankings(s.qrels, run))
                for name, run in runs.items()
            }
            oracle = per_query_candidate_oracle_ndcg(s.qrels, complete_rankings(s.qrels, head))
            retained = [
                len(found & set(head[q])) / len(found)
                for q, rels in s.qrels.items()
                if (found := rels.keys() & set(pool.get(q, ())))
            ]
            measured = {
                "mean_pairs": len(kept) / len(s.qrels),
                "ceiling": np.mean(list(oracle.values())),
                "raw_ndcg": np.mean(list(ndcg["raw"].values())),
                "fusion_ndcg": np.mean(list(ndcg["fusion"].values())),
                # Nothing relevant was retrieved, so nothing relevant can be lost.
                "relevant_retention": np.mean(retained) if retained else 1.0,
                **{
                    f"{name}_top10_retention": np.mean(
                        [
                            len(set(docs[:10]) & set(head[q])) / len(docs[:10])
                            for q, docs in full[s.name][name].items()
                        ]
                    )
                    for name in scorers
                },
            }
            for name, value in measured.items():
                rows.setdefault(name, []).append(float(value))
            losses.append(
                np.array([ndcg["fusion"][q] - value for q, value in full_ndcg[s.name].items()])
            )
        points.append(
            FrontierPoint(
                k=k,
                fusion_loss=macro_significance_test(losses, n_resamples, seed),
                **{name: float(np.mean(values)) for name, values in rows.items()},
            )
        )
    return tuple(points)


def _designated_pairs(
    sizes: Sequence[MicroSize], cascade_k: int | None
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the (primary, secondary) pairs of (system, baseline)."""
    at = _suffix(cascade_k)
    primary, secondary = [], []
    for size in sizes:
        fusion, raw = MICRO_MODES[size], f"micro_ce_raw_{size}"
        primary.append((f"{fusion}{at}", f"{raw}{at}"))
        secondary += [
            (f"micro_raw_plus_nano_{size}{at}", f"{raw}{at}"),
            (f"{fusion}{at}", str(NANO_MODE)),
        ]
        if cascade_k is None:
            for k in SIMULATED_CASCADES:
                # On the same documents, and against the more expensive full union.
                secondary += [(f"{fusion}@{k}", f"{raw}@{k}"), (f"{fusion}@{k}", raw)]
    return primary, secondary


# --------------------------------------------------------------------------- reporting


def pool_markdown(comparison: PoolComparison) -> str:
    """Render the candidate pool comparison as Markdown."""
    names = [d.dataset for d in comparison.pools[0].datasets]
    lines = [
        "# BM26 v3 candidate pools on source dev",
        "",
        f"All pools are ranked by the frozen v2.1 NanoHybrid equation `{comparison.scorer}`; no "
        "target was read. Values are macro averages over "
        f"{', '.join(names)}. Recall@100 is that of the ranked pool.",
        "",
        "| Pool | Candidates | NDCG@10 | Recall@100 | Union recall | Oracle NDCG@10 "
        "| Mean size | p95 size | Retrieval ms/q | Features ms/q |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in comparison.pools:
        cells = [
            *(
                f"{p.macro(field):.4f}"
                for field in ("ndcg_at_10", "recall_at_100", "union_recall", "oracle_ndcg_at_10")
            ),
            *(
                f"{p.macro(field):.1f}"
                for field in ("mean_candidates", "p95_candidates", "retrieval_ms", "rerank_ms")
            ),
        ]
        lines.append(f"| {p.pool} | {p.description} | {' | '.join(cells)} |")
    lines += [
        "",
        "Feature time is measured on the union of all pools and prorated by candidate count.",
        "",
        "## Relevant documents that only one source of the pool retrieves",
        "",
        f"| Pool | Source | {' | '.join(names)} |",
        f"|---|---|{'---:|' * len(names)}",
        *(
            f"| {p.pool} | {source} | "
            f"{' | '.join(str(d.unique_relevant[source]) for d in p.datasets)} |"
            for p in comparison.pools
            for source in p.datasets[0].unique_relevant
        ),
        "",
        "## NDCG@10 by dataset",
        "",
        f"| Pool | {' | '.join(names)} |",
        f"|---|{'---:|' * len(names)}",
        *(
            f"| {p.pool} | {' | '.join(f'{d.ndcg_at_10:.4f}' for d in p.datasets)} |"
            for p in comparison.pools
        ),
        "",
    ]
    return "\n".join(lines)


def _selection_table(
    baselines: Sequence[V3Baseline], candidates: Sequence[V3Candidate], winner_id: str
) -> list[str]:
    names = list(candidates[0].record.ndcg_by_dataset)
    rows: list[tuple[float, str]] = []
    for b in baselines:
        cells = " | ".join(f"{b.ndcg_by_dataset[n]:.4f}" for n in names)
        rows.append(
            (
                b.macro_ndcg,
                f"| {b.name} | baseline | - | - | {b.polish_ndcg:.4f} | {b.macro_ndcg:.4f} "
                f"| {cells} |",
            )
        )
    for c in candidates:
        cells = " | ".join(f"{c.record.ndcg_by_dataset[n]:.4f}" for n in names)
        label = f"**{c.id}**" if c.id == winner_id else c.id
        rows.append(
            (
                c.record.macro_ndcg,
                f"| {label} | {c.name} | {'yes' if c.eligible else 'no'} | {c.record.complexity} "
                f"| {c.polish_ndcg:.4f} | {c.record.macro_ndcg:.4f} | {cells} |",
            )
        )
    return [
        f"| ID | Name | Certified | Complexity | Polish half | Selection half "
        f"| {' | '.join(names)} |",
        f"|---|---|---|---:|---:|---:|{'---:|' * len(names)}",
        *(row for _, row in sorted(rows, key=lambda r: -r[0])),
        "",
        *(f"- {c.id}: `{c.record.expression}`" for c in candidates),
        "",
    ]


def _search_note(pysr: PySRConfig | None) -> str:
    if pysr is None:
        return "The monotone PySR search was skipped."
    return (
        f"Monotone PySR ran {pysr.niterations} iterations for each of {len(pysr.seeds)} seeds and "
        f"{len(pysr.losses)} losses on at most {pysr.max_train_rows} training rows."
    )


def nano_markdown(selection: NanoSelection, digest: str) -> str:
    """Render the NanoHybrid v3 selection as Markdown."""
    return "\n".join(
        [
            "# BM26-NanoHybrid v3 selection on source dev",
            "",
            f"Lock: `{digest[:16]}`. Candidates: {selection.pool} ({POOLS[selection.pool]}). No "
            f"target was read. {_search_note(selection.pysr)}",
            "",
            "Constants are polished on one half of the source dev queries. The winner is the least "
            f"complex equation within {selection.tolerance:g} macro NDCG@10 of the best one on the "
            "other half, among those certified monotone and nonnegative. Learned baselines are fit "
            "on source train.",
            "",
            f"Winner: **{selection.winner_id}** `{selection.winner.record.expression}`",
            "",
            *_selection_table(selection.baselines, selection.candidates, selection.winner_id),
        ]
    )


def micro_markdown(selection: MicroSelection, digest: str) -> str:
    """Render the MicroCross v3 selection and its cascade frontiers as Markdown."""
    lines = [
        "# BM26-MicroCross v3 selection on source dev",
        "",
        f"Lock: `{digest[:16]}`; NanoHybrid v3: `{selection.nano_sha256[:16]}`. No target was "
        f"read. {_search_note(selection.pysr)}",
        "",
        "M6 is fitted by an exact sweep that includes zero, so on the polish half it cannot be "
        "worse than the standalone cross-encoder. The winner is the least complex certified "
        f"equation within {selection.tolerance:g} of the best one on the selection half. If it is "
        "worse there than the standalone cross-encoder, `M6-zero` is locked instead.",
        "",
    ]
    for t in selection.tracks:
        tolerance = selection.cascade_tolerance
        depth = "the full pool" if t.suggested_k is None else f"K={t.suggested_k}"
        lines += [
            f"## {MICRO_MODES[t.size]}",
            "",
            f"`{t.model_name}`, at most {t.max_length} tokens. "
            f"Winner: **{t.winner_id}** `{t.winner.record.expression}`",
            "",
            *_selection_table(t.baselines, t.candidates, t.winner_id),
            f"### Cascade frontier of {t.size}",
            "",
            "On the selection half. NanoHybrid v3 picks the top K; z-scores and margins are "
            "recomputed within it. The ceiling bounds the NDCG@10 of any reranker of these "
            "documents.",
            "",
            "| K | Pairs/q | Ceiling | Raw CE | Fusion | Loss vs full [95% CI] | Noninferior "
            "| Relevant kept | CE top-10 kept | Fusion top-10 kept |",
            "|---:|---:|---:|---:|---:|---|---|---:|---:|---:|",
            *(
                f"| {'full' if p.k is None else p.k} | {p.mean_pairs:.1f} | {p.ceiling:.4f} "
                f"| {p.raw_ndcg:.4f} | {p.fusion_ndcg:.4f} | {p.fusion_loss.delta:+.4f} "
                f"[{p.fusion_loss.ci_low:+.4f}, {p.fusion_loss.ci_high:+.4f}] "
                f"| {'yes' if p.fusion_loss.ci_low >= -tolerance else 'no'} "
                f"| {p.relevant_retention:.1%} | {p.raw_top10_retention:.1%} "
                f"| {p.fusion_top10_retention:.1%} |"
                for p in t.frontier
            ),
            "",
            f"The smallest depth with an estimated loss of at most {tolerance:g} is {depth}. "
            "`Noninferior` asks for more: the whole confidence interval within that tolerance.",
            "",
        ]
    return "\n".join(lines)


def _head_to_head_table(tests: Sequence[HeadToHead]) -> list[str]:
    return [
        "| Family | Targets | System | Baseline | Delta [95% CI] | p | p (Holm) | Win/tie/loss |",
        "|---|---|---|---|---|---:|---:|---:|",
        *(
            f"| {t.family} | {t.scope} | {t.system} | {t.baseline} | {t.comparison.delta:+.4f} "
            f"[{t.comparison.ci_low:+.4f}, {t.comparison.ci_high:+.4f}] "
            f"| {t.comparison.p_value:.4f} | {t.p_holm:.4f} | {t.wins}/{t.ties}/{t.losses} |"
            for t in tests
        ),
        "",
    ]


def evaluation_markdown(report: V3Report) -> str:
    """Render the target results as Markdown."""
    coverage = (
        "All judged queries are evaluated."
        if report.max_eval_queries is None
        else f"**Smoke run: at most {report.max_eval_queries} queries per target.**"
    )
    depth = (
        "Cross-encoders score every candidate; `@K` systems are cascades simulated from the same "
        "logits, with z-scores and margins recomputed within the top K."
        if report.cascade_k is None
        else f"Cross-encoders score only the top {report.cascade_k} of NanoHybrid v3 (`@K`)."
    )
    history = {
        "legacy": "Legacy-5 has informed the design of v3; it is a development benchmark.",
        "fresh": "Fresh-4 was not used to design v3, but v2 and v2.1 were already evaluated on it.",
    }
    notes = history.values() if report.group == "all" else [history[report.group]]
    lines = [
        f"# BM26 v3 evaluation: {report.group}",
        "",
        f"Locked systems: `{report.systems_sha256[:16]}`. Candidates: {report.pool} "
        f"({POOLS[report.pool]}). {coverage} {depth}",
        "",
        "All equations were chosen on source data only. " + " ".join(notes),
        "",
        "## Equations",
        "",
        *(f"- `{mode}`: `{text}`" for mode, text in report.equations.items()),
        *(f"- `{size}` is `{name}`" for size, name in report.cross_encoders.items()),
        "",
        *group_tables(report.groups),
        "Deltas above are relative to BM25; p-values are Holm-adjusted within each group.",
        "",
    ]
    if report.gap_closed is not None:
        ranked = sorted(report.gap_closed.items(), key=lambda item: -item[1])
        lines += [
            "## Share of the Qwen3-4B gap closed on Legacy-5",
            "",
            f"(NDCG@10 - {LEGACY_BM25_NDCG}) / ({LEGACY_QWEN_NDCG} - {LEGACY_BM25_NDCG}), with the "
            "endpoints of the v3 design document. Qwen3-4B was not run again.",
            "",
            "| System | Gap closed |",
            "|---|---:|",
            *(f"| {name} | {share:.1%} |" for name, share in ranked),
            "",
        ]
    lines += [
        "## Fusion against the standalone cross-encoder",
        "",
        f"Paired tests with {report.n_resamples} resamples. The primary family compares each "
        "MicroCross v3 with its own raw cross-encoder on identical candidates. Holm adjusts "
        "within each family and group.",
        "",
        *_head_to_head_table(report.head_to_head),
        *dataset_table(report.datasets),
        "## Fusion against the standalone cross-encoder, by dataset",
        "",
        "Holm-adjusted over all rows of this table.",
        "",
        *_head_to_head_table(report.dataset_head_to_head),
        "## Latency",
        "",
        "Mean wall-clock milliseconds per query of this Python implementation, measured when a "
        "step was first computed. Cross-encoders use the fastest available device; everything "
        "else runs on the CPU. Their time is the mean cost per pair times the pairs scored.",
        "",
        "| Step | ms/query |",
        "|---|---:|",
        *(f"| {name} | {value:.2f} |" for name, value in report.latency_ms.items()),
        "",
    ]
    return "\n".join(lines)
