"""The BM26 v2 experiment: core tuning, feature enrichment, evolution, locked evaluation.

The expensive teacher labels are those of v1. Source pools keep the settings they were
scored with, whatever the current configuration says, and only gain new features here.
Evaluation needs no teacher and therefore runs on every query of every target.

Phases communicate through `<artifacts>/v2`. Targets are read by `evaluate` only, after
all scorers and equations have been written to one lock file.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, Protocol, Self

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bm26.baselines import LearnedRanker, RetrievalSplit, fit_learned_baselines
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
from bm26.core_v2 import (
    CoreV2Grids,
    CoreV2Tuning,
    UpperBoundReport,
    adversarial_queries,
    retrieve_core_v2,
    tune_core_v2,
    verify_core_b_upper_bound,
)
from bm26.datasets import Document, RetrievalDataset, load_beir_dataset
from bm26.evaluate import MacroComparison, macro_significance_test, measure_latency_ns
from bm26.evolve import (
    EquationRecord,
    EvolutionResult,
    SearchBackend,
    TrainingPool,
    evolve_equations,
)
from bm26.index import InvertedIndex
from bm26.lexical_v2 import REFERENCE_LADDER, LexicalV2Extractor
from bm26.metrics import (
    PairedComparison,
    RankingMetrics,
    compute_candidate_oracle_ndcg,
    evaluate_rankings,
    holm_bonferroni,
    paired_significance_test,
    per_query_ndcg,
)
from bm26.micro_v2 import DEFAULT_MICRO_MODEL, MicroCrossScorer, MicroScorer, zscore_by_query
from bm26.objectives import PoolSplit, RerankObjective, complete_rankings, rank_frame
from bm26.pipeline import split_dev_queries
from bm26.search_worker import run_isolated_search
from bm26.static_v2 import (
    DEFAULT_STATIC_MODEL,
    RESIDUAL_THETA,
    StaticCorpusIndex,
    StaticV2Extractor,
    StaticV2Scorer,
    candidate_union,
)
from bm26.teacher import load_scored_pool

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
Rankings = dict[str, list[str]]
Stage = Literal["retrieval", "rerank"]
Group = Literal["legacy", "fresh", "combined"]
PoolDirectory = Literal["dev", "eval"]
# NDCG@10 by system and query on one target.
QueryScores = dict[str, dict[str, float]]

V2_MODES: tuple[ExperimentMode, ...] = (
    "bm26_lexical_v2",
    "bm26_nanohybrid_v2",
    "bm26_microcross_v2",
)
REFERENCE = "bm25"
_METADATA_KEY = b"bm26_v2"

# ------------------------------------------------------------------------ configuration


class FeatureSettings(BaseModel):
    """Models behind the neural features; equations are only valid for the same ones."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    static_model: str = Field(default=DEFAULT_STATIC_MODEL, min_length=1)
    theta: float = Field(default=RESIDUAL_THETA, ge=0.0, lt=1.0)
    # None disables the micro cross-encoder and its mode.
    micro_model: str | None = DEFAULT_MICRO_MODEL


class V2Config(BaseModel):
    """Settings that v2 adds to a `PipelineConfig`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    features: FeatureSettings = Field(default_factory=FeatureSettings)
    fresh_datasets: tuple[DatasetSplitSpec, ...] = FRESH_EVAL_DATASETS
    # Evaluation candidates: first-stage top-n united with static top-n.
    first_stage: Literal["bm25", "core_b"] = "bm25"
    n_lexical: int = Field(default=100, ge=1)
    n_static: int = Field(default=50, ge=0)
    # "cached" polishes and selects equations on the teacher-scored dev pools; "union"
    # uses all dev queries with evaluation-style candidates, which needs no teacher.
    dev_pools: Literal["cached", "union"] = "cached"
    max_eval_queries: int | None = Field(default=None, ge=1)
    pysr: PySRConfig = Field(
        default_factory=lambda: PySRConfig(
            niterations=80, maxsize=20, seeds=(42, 43), losses=("margin_mse", "logistic")
        )
    )
    core_grids: CoreV2Grids = Field(default_factory=CoreV2Grids)

    @model_validator(mode="after")
    def _check_fresh(self) -> Self:
        if len(set(self.fresh_datasets)) != len(self.fresh_datasets):
            msg = "A fresh dataset is listed twice."
            raise ValueError(msg)
        return self

    @property
    def modes(self) -> tuple[ExperimentMode, ...]:
        """Modes whose features are available."""
        return V2_MODES if self.features.micro_model is not None else V2_MODES[:2]


# ----------------------------------------------------------------------- enriched pools


class PoolSettings(BaseModel):
    """Everything that determines the contents of an enriched pool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = 1
    dataset: DatasetSplitSpec
    candidates: str
    max_queries: int | None
    seed: int
    bm25: BM25Params
    query_weighting: QueryWeighting
    features: FeatureSettings


class PoolTiming(BaseModel):
    """Mean wall-clock milliseconds per query while the pool was built."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    static_retrieval: float = 0.0
    lexical_features: float = 0.0
    static_features: float = 0.0
    micro_scoring: float = 0.0


class _PoolMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    settings: PoolSettings
    timing: PoolTiming


def _save_pool(path: Path, frame: pd.DataFrame, settings: PoolSettings, timing: PoolTiming) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = _PoolMetadata(settings=settings, timing=timing).model_dump_json().encode()
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _METADATA_KEY: metadata}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp")
    pq.write_table(table, partial)
    partial.replace(path)


def _load_pool(path: Path, settings: PoolSettings) -> tuple[pd.DataFrame, PoolTiming] | None:
    """Return a cached pool, or None if it is missing or was built differently."""
    if not path.exists():
        return None
    table = pq.read_table(path)
    metadata = _PoolMetadata.model_validate_json((table.schema.metadata or {})[_METADATA_KEY])
    if metadata.settings != settings:
        logger.info("%s was built with other settings; rebuilding it.", path)
        return None
    return table.to_pandas(), metadata.timing


@dataclass(frozen=True, slots=True)
class _Collection:
    """One indexed corpus with its feature extractors."""

    name: str
    corpus: Mapping[str, Document]
    index: InvertedIndex
    bm25: BM25Params
    lexical: LexicalV2Extractor
    static: StaticV2Extractor


# ------------------------------------------------------------------------------ results


class CoreReport(BaseModel):
    """Tuned first-stage scorers and the exhaustive check of the Core-B bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tuning: CoreV2Tuning
    bounds: dict[str, UpperBoundReport]


class V2Evolution(BaseModel):
    """An evolved mode together with the feature models it was evolved on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    features: FeatureSettings
    dev_pools: Literal["cached", "union"]
    result: EvolutionResult


class FrozenV2(BaseModel):
    """Every v2 scorer, fixed on source data before a target is read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    features: FeatureSettings
    core: CoreV2Tuning
    equations: dict[ExperimentMode, EquationRecord]
    # The dev pools on which each equation was polished and selected.
    dev_pools: dict[ExperimentMode, Literal["cached", "union"]]

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON form."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class _LockFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str
    systems: FrozenV2


class V2DatasetResult(BaseModel):
    """All systems on one target."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    group: Literal["legacy", "fresh"]
    num_queries: int
    oracle_bm25_50: float
    oracle_bm25_100: float
    oracle_union: float
    mean_union_size: float
    systems: dict[str, RankingMetrics]
    # Paired comparisons with BM25, Holm-adjusted over all dataset-system pairs.
    comparisons: dict[str, PairedComparison]
    p_holm: dict[str, float]


class V2MacroResult(BaseModel):
    """One system averaged over a group of datasets with equal weight."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system: str
    stage: Stage
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_100: float
    comparison: MacroComparison | None
    p_holm: float | None


class V2GroupResult(BaseModel):
    """Macro results over Legacy, Fresh, or all targets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group: Group
    datasets: tuple[str, ...]
    oracle_bm25_50: float
    oracle_bm25_100: float
    oracle_union: float
    systems: tuple[V2MacroResult, ...]


class V2Report(BaseModel):
    """The complete v2 evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    systems_sha256: str
    config: V2Config
    core: dict[str, str]
    equations: dict[ExperimentMode, str]
    # Overrides `config.dev_pools`, which an evaluation-only process does not know.
    equation_dev_pools: dict[ExperimentMode, Literal["cached", "union"]]
    datasets: tuple[V2DatasetResult, ...]
    groups: tuple[V2GroupResult, ...]
    # Mean milliseconds per query, averaged over datasets.
    latency_ms: dict[str, float]
    equation_ns_per_candidate: dict[ExperimentMode, float]


class StaticFactory(Protocol):
    """Loads a static embedding model."""

    def __call__(self, model_name: str, *, theta: float) -> StaticV2Scorer:
        """Return a scorer of the named model."""
        ...


class _Stopwatch:
    """Accumulates wall-clock time by label."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    @contextmanager
    def time(self, label: str) -> Iterator[None]:
        """Charge the duration of a block to a label."""
        start = time.perf_counter()
        yield
        self.seconds[label] = self.seconds.get(label, 0.0) + time.perf_counter() - start

    def per_query_ms(self, num_queries: int) -> dict[str, float]:
        """Return mean milliseconds per query."""
        return {label: 1000.0 * s / max(num_queries, 1) for label, s in self.seconds.items()}


# ----------------------------------------------------------------------------- pipeline


class V2Pipeline:
    """Runs the v2 phases against `<artifacts>/v2`; external services are injectable."""

    def __init__(
        self,
        config: PipelineConfig,
        v2: V2Config | None = None,
        *,
        load_dataset: Callable[..., RetrievalDataset] = load_beir_dataset,
        static_factory: StaticFactory = StaticV2Scorer,
        micro_factory: Callable[[str], MicroScorer] = MicroCrossScorer,
        search: SearchBackend = run_isolated_search,
    ) -> None:
        self.config = config
        self.v2 = v2 or V2Config()
        sources = {s.name for s in (*config.train_datasets, *config.dev_datasets)}
        leaked = sorted(sources & {s.name for s in self.v2.fresh_datasets})
        repeated = set(config.eval_datasets) & set(self.v2.fresh_datasets)
        if leaked or repeated:
            msg = f"Fresh datasets overlap source {leaked} or legacy {sorted(map(str, repeated))}."
            raise ValueError(msg)
        self.load_dataset = load_dataset
        self._static_factory = static_factory
        self._micro_factory = micro_factory
        self._search = search
        self._static: StaticV2Scorer | None = None
        self._micro: MicroScorer | None = None
        # Only the latest corpus stays in memory.
        self._collection: _Collection | None = None

    # ------------------------------------------------------------------------- artifacts

    @property
    def root(self) -> Path:
        """Directory of all v2 artifacts."""
        return self.config.artifacts_dir / "v2"

    @property
    def core_path(self) -> Path:
        """Result of the core phase."""
        return self.root / "core.json"

    @property
    def frozen_path(self) -> Path:
        """Lock file holding every tuned scorer and equation."""
        return self.root / "frozen_v2.json"

    def evolution_path(self, mode: ExperimentMode) -> Path:
        """Result of evolving one mode."""
        return self.root / "equations" / f"{mode}.json"

    def write(self, path: Path, text: str) -> None:
        """Write an artifact, creating its directory."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def read(self, path: Path, command: str) -> str:
        """Read an artifact, or name the command that creates it."""
        if not path.exists():
            msg = f"{path} does not exist; run `bm26 {command}` first."
            raise FileNotFoundError(msg)
        return path.read_text()

    # ------------------------------------------------------------------ data and features

    def _scorer(self) -> StaticV2Scorer:
        if self._static is None:
            features = self.v2.features
            self._static = self._static_factory(features.static_model, theta=features.theta)
        return self._static

    def _micro_scorer(self) -> MicroScorer | None:
        if self._micro is None and self.v2.features.micro_model is not None:
            self._micro = self._micro_factory(self.v2.features.micro_model)
        return self._micro

    def _collect(
        self, dataset: RetrievalDataset, bm25: BM25Params, weighting: QueryWeighting
    ) -> _Collection:
        cached = self._collection
        if cached is not None and (cached.name, cached.bm25) == (dataset.name, bm25):
            return cached
        # Release the previous corpus before building the next one.
        self._collection = cached = None
        gc.collect()
        logger.info("Indexing %s (%d documents)", dataset.name, len(dataset.corpus))
        index = InvertedIndex(dataset.corpus)
        lexical = LexicalV2Extractor(index, dataset.corpus, bm25=bm25, weighting=weighting)
        static = StaticV2Extractor(self._scorer(), lexical, dataset.corpus)
        self._collection = _Collection(dataset.name, dataset.corpus, index, bm25, lexical, static)
        return self._collection

    def _features(
        self,
        collection: _Collection,
        queries: Mapping[str, str],
        candidates: Mapping[str, Sequence[str]],
        watch: _Stopwatch,
    ) -> pd.DataFrame:
        """Compute all v2 features of the candidates, one row per pair."""
        parts: list[pd.DataFrame] = []
        for qid, doc_ids in candidates.items():
            if not doc_ids:
                continue
            text, ids = queries[qid], list(doc_ids)
            with watch.time("lexical_features"):
                lexical = collection.lexical.extract_batch(text, ids)
            with watch.time("static_features"):
                static = collection.static.extract_batch(text, ids, lexical)
            parts.append(
                pd.DataFrame({"query_id": qid, "doc_id": ids, **lexical.columns, **static})
            )
        if not parts:
            msg = f"{collection.name}: no query has any candidate."
            raise ValueError(msg)
        frame = pd.concat(parts, ignore_index=True)
        micro = self._micro_scorer()
        if micro is not None:
            query_ids = [str(q) for q in frame["query_id"]]
            pairs = [
                (queries[q], collection.corpus[str(d)].full_text)
                for q, d in zip(query_ids, frame["doc_id"], strict=True)
            ]
            with watch.time("micro_scoring"):
                frame["micro_ce"] = micro.score_pairs(pairs)
            frame["micro_ce_z"] = zscore_by_query(query_ids, frame["micro_ce"].to_numpy())
        return frame

    def enrich_source(self, spec: DatasetSplitSpec) -> pd.DataFrame:
        """Add v2 features to one teacher-scored v1 pool, reusing a valid cache."""
        source = self.config.artifacts_dir / "pools" / f"{spec.name}-{spec.split}.parquet"
        if not source.exists():
            msg = f"{source} does not exist; run `bm26 prepare` or copy the Colab pools there."
            raise FileNotFoundError(msg)
        # The pool describes itself: its settings may differ from the current config.
        scored, found = load_scored_pool(source)
        if found.dataset != spec:
            msg = f"{source} holds {found.dataset}, not {spec}."
            raise ValueError(msg)
        settings = PoolSettings(
            dataset=spec,
            candidates=f"v1:{hashlib.sha256(source.read_bytes()).hexdigest()}",
            max_queries=found.max_queries,
            seed=found.seed,
            bm25=found.bm25,
            query_weighting=found.query_weighting,
            features=self.v2.features,
        )
        path = self.root / "pools" / source.name
        cached = _load_pool(path, settings)
        if cached is not None:
            return cached[0]

        dataset = self.load_dataset(spec, max_queries=found.max_queries, seed=found.seed)
        collection = self._collect(dataset, found.bm25, found.query_weighting)
        candidates = {
            str(q): [str(d) for d in docs]
            for q, docs in scored.groupby("query_id", sort=False)["doc_id"]
        }
        watch = _Stopwatch()
        features = self._features(collection, dataset.queries, candidates, watch)
        kept = scored[["query_id", "doc_id", "teacher_logit", "bm25"]]
        frame = kept.merge(features, on=["query_id", "doc_id"], how="left", validate="one_to_one")
        # Both versions compute these; a difference means that the corpus has changed.
        for name in ("bm25_norm", "early_ev", "idf_cov"):
            if not np.allclose(frame[name], scored[name], rtol=0.0, atol=1e-6):
                msg = f"{source}: {name} does not match the loaded corpus of {spec.name}."
                raise ValueError(msg)
        timing = PoolTiming(**watch.per_query_ms(len(candidates)))
        _save_pool(path, frame, settings, timing)
        logger.info("Enriched %s/%s: %s", spec.name, spec.split, timing)
        return frame

    def enrich(self) -> dict[DatasetSplitSpec, pd.DataFrame]:
        """Enrich every source pool, visiting splits of one corpus consecutively."""
        specs = (*self.config.train_datasets, *self.config.dev_datasets)
        return {spec: self.enrich_source(spec) for spec in sorted(specs, key=lambda s: s.name)}

    def _union_location(
        self,
        spec: DatasetSplitSpec,
        core: CoreV2Tuning,
        directory: PoolDirectory,
        max_queries: int | None,
    ) -> tuple[Path, PoolSettings]:
        """Return where a union pool is cached, and the settings it must have."""
        cfg, v2 = self.config, self.v2
        first_stage = "bm25" if v2.first_stage == "bm25" else core.core_b.params.model_dump_json()
        settings = PoolSettings(
            dataset=spec,
            candidates=f"{first_stage}@{v2.n_lexical}+static@{v2.n_static}",
            max_queries=max_queries,
            seed=cfg.seed,
            bm25=cfg.bm25,
            query_weighting=cfg.query_weighting,
            features=v2.features,
        )
        return self.root / "pools" / directory / f"{spec.name}-{spec.split}.parquet", settings

    def cached_union_pool(
        self,
        spec: DatasetSplitSpec,
        core: CoreV2Tuning,
        directory: PoolDirectory,
        max_queries: int | None = None,
    ) -> pd.DataFrame:
        """Load a union pool that an earlier phase built; never compute a feature."""
        path, settings = self._union_location(spec, core, directory, max_queries)
        cached = _load_pool(path, settings)
        if cached is None:
            command = "v2-eval" if directory == "eval" else "v2-evolve --dev-pools union"
            msg = f"{path} is missing or has other settings; run `bm26 {command}` first."
            raise FileNotFoundError(msg)
        return cached[0]

    def _union_pool(
        self,
        spec: DatasetSplitSpec,
        dataset: RetrievalDataset,
        core: CoreV2Tuning,
        directory: PoolDirectory,
        max_queries: int | None,
    ) -> tuple[pd.DataFrame, PoolTiming]:
        """Build or load first-stage candidates united with static neighbors."""
        cfg, v2 = self.config, self.v2
        path, settings = self._union_location(spec, core, directory, max_queries)
        cached = _load_pool(path, settings)
        if cached is not None:
            return cached

        collection = self._collect(dataset, cfg.bm25, cfg.query_weighting)
        neighbors = StaticCorpusIndex(self._scorer(), dataset.corpus) if v2.n_static else None
        watch = _Stopwatch()
        candidates: Rankings = {}
        for qid, text in dataset.queries.items():
            excluded = dataset.excluded_doc_ids(qid)
            if v2.first_stage == "bm25":
                hits = collection.index.retrieve_bm25(
                    text,
                    v2.n_lexical,
                    cfg.bm25,
                    weighting=cfg.query_weighting,
                    exclude_doc_ids=excluded,
                )
            else:
                hits = retrieve_core_v2(
                    collection.index,
                    text,
                    core.core_b.params,
                    v2.n_lexical,
                    weighting=cfg.query_weighting,
                    exclude_doc_ids=excluded,
                )
            near: list[tuple[str, float]] = []
            if neighbors is not None:
                with watch.time("static_retrieval"):
                    near = neighbors.retrieve(text, v2.n_static, exclude_doc_ids=excluded)
            candidates[qid] = candidate_union([d for d, _ in hits], [d for d, _ in near], excluded)
        frame = self._features(collection, dataset.queries, candidates, watch)
        timing = PoolTiming(**watch.per_query_ms(len(candidates)))
        _save_pool(path, frame, settings, timing)
        logger.info("Built %s/%s: %d rows, %s", spec.name, spec.split, len(frame), timing)
        return frame, timing

    # ----------------------------------------------------------------------- phase: core

    def core(self) -> CoreReport:
        """Tune the first-stage scorers on all source dev queries, and check the bounds."""
        weighting = self.config.query_weighting
        splits = []
        for spec in self.config.dev_datasets:
            dataset = self.load_dataset(spec, max_queries=None, seed=self.config.seed)
            splits.append(
                RetrievalSplit(
                    name=spec.name,
                    index=InvertedIndex(dataset.corpus),
                    queries=dataset.queries,
                    qrels=dataset.positive_qrels(),
                    excluded={qid: dataset.excluded_doc_ids(qid) for qid in dataset.queries},
                )
            )
        tuning = tune_core_v2(splits, self.v2.core_grids, weighting=weighting)
        core_b = tuning.core_b.params
        if core_b.family != "core_b":
            msg = f"Expected Core-B parameters, got {core_b.family}."
            raise TypeError(msg)
        bounds = {
            split.name: verify_core_b_upper_bound(
                split.index,
                [*list(split.queries.values())[:50], *adversarial_queries(split.index, 30)],
                core_b,
                weighting=weighting,
            )
            for split in splits
        }
        failed = [name for name, bound in bounds.items() if not bound.verified]
        if failed:
            msg = f"Core-B upper bounds are violated on {failed}."
            raise RuntimeError(msg)
        report = CoreReport(tuning=tuning, bounds=bounds)
        self.write(self.core_path, report.model_dump_json(indent=2))
        return report

    def load_core(self) -> CoreReport:
        """Read the tuned first-stage scorers."""
        return CoreReport.model_validate_json(self.read(self.core_path, "v2-core"))

    # ---------------------------------------------------------------------- phase: evolve

    def objectives(
        self, pools: Mapping[DatasetSplitSpec, pd.DataFrame], core: CoreV2Tuning
    ) -> tuple[RerankObjective, RerankObjective]:
        """Return (polishing, selection) objectives over disjoint halves of dev."""
        halves: tuple[list[PoolSplit], list[PoolSplit]] = [], []
        for spec in self.config.dev_datasets:
            if self.v2.dev_pools == "union":
                dataset = self.load_dataset(spec, max_queries=None, seed=self.config.seed)
                frame, _ = self._union_pool(spec, dataset, core, "dev", None)
            else:
                source = self.config.artifacts_dir / "pools" / f"{spec.name}-{spec.split}.parquet"
                _, found = load_scored_pool(source)
                dataset = self.load_dataset(spec, max_queries=found.max_queries, seed=found.seed)
                frame = pools[spec]
            qrels = dataset.positive_qrels()
            split = split_dev_queries(list(qrels), self.config.seed)
            for part, query_ids in zip(halves, split, strict=True):
                kept = frame[frame["query_id"].isin(query_ids)].reset_index(drop=True)
                part.append(PoolSplit(spec.name, kept, {qid: qrels[qid] for qid in query_ids}))
        return RerankObjective(halves[0]), RerankObjective(halves[1])

    def training_pools(self, pools: Mapping[DatasetSplitSpec, pd.DataFrame]) -> list[TrainingPool]:
        """Wrap the enriched training pools as input of the symbolic search."""
        # Document-level modes never read the index of a pool, so an empty one stands in for
        # three full corpora.
        unused = InvertedIndex({"-": Document(doc_id="-")})
        return [TrainingPool(s.name, pools[s], unused, {}) for s in self.config.train_datasets]

    def evolve_mode(
        self,
        mode: ExperimentMode,
        training: Sequence[TrainingPool],
        polishing: RerankObjective,
        selection: RerankObjective,
        *,
        pysr: PySRConfig | None = None,
        require_monotone: bool = False,
    ) -> EvolutionResult:
        """Evolve one mode with the configured budgets; nothing is written."""
        cfg = self.config
        return evolve_equations(
            mode,
            training,
            polishing,
            selection,
            pysr=pysr or self.v2.pysr,
            sampler=cfg.pairs,
            polish=cfg.polish,
            weighting=cfg.query_weighting,
            max_finalists=cfg.max_finalists,
            tolerance=cfg.selection_tolerance,
            search=self._search,
            require_monotone=require_monotone,
        )

    def evolve(self, modes: Sequence[ExperimentMode] | None = None) -> list[EvolutionResult]:
        """Evolve, polish, and select one equation per mode, then lock all v2 systems."""
        modes = self.v2.modes if modes is None else modes
        unavailable = sorted(set(modes) - set(self.v2.modes))
        if unavailable:
            msg = f"Modes {unavailable} are unavailable; choose from {list(self.v2.modes)}."
            raise ValueError(msg)
        core = self.load_core()
        pools = self.enrich()
        training = self.training_pools(pools)
        polishing, selection = self.objectives(pools, core.tuning)
        results = []
        for mode in modes:
            result = self.evolve_mode(mode, training, polishing, selection)
            record = V2Evolution(
                features=self.v2.features, dev_pools=self.v2.dev_pools, result=result
            )
            self.write(self.evolution_path(mode), record.model_dump_json(indent=2))
            results.append(result)
        self._freeze(core.tuning)
        return results

    def _freeze(self, core: CoreV2Tuning) -> None:
        equations: dict[ExperimentMode, EquationRecord] = {}
        dev_pools: dict[ExperimentMode, Literal["cached", "union"]] = {}
        for mode in self.v2.modes:
            path = self.evolution_path(mode)
            if path.exists():
                evolution = V2Evolution.model_validate_json(path.read_text())
                if evolution.features == self.v2.features:
                    equations[mode] = evolution.result.selected
                    dev_pools[mode] = evolution.dev_pools
        systems = FrozenV2(
            features=self.v2.features, core=core, equations=equations, dev_pools=dev_pools
        )
        lock = _LockFile(sha256=systems.digest, systems=systems)
        self.write(self.frozen_path, lock.model_dump_json(indent=2))

    def load_systems(self) -> FrozenV2:
        """Read the locked systems, verifying their digest and feature models."""
        lock = _LockFile.model_validate_json(self.read(self.frozen_path, "v2-evolve"))
        if lock.systems.digest != lock.sha256:
            msg = f"{self.frozen_path} was modified after it was locked."
            raise ValueError(msg)
        if lock.systems.features != self.v2.features:
            msg = (
                f"The equations were evolved on {lock.systems.features}, not on "
                f"{self.v2.features}; pass the same options or run `bm26 v2-evolve` again."
            )
            raise ValueError(msg)
        return lock.systems

    # -------------------------------------------------------------------- phase: evaluate

    def learned_controls(self) -> dict[str, LearnedRanker]:
        """Fit the learned controls of every mode on the enriched training pools."""
        pools = self.enrich()
        frames = [pools[spec] for spec in self.config.train_datasets]
        models: dict[str, LearnedRanker] = {}
        for mode in self.v2.modes:
            fitted = fit_learned_baselines(
                frames, feature_columns_for_mode(mode), self.config.pairs, seed=self.config.seed
            )
            suffix = mode.removeprefix("bm26_")
            models.update({f"{name}_{suffix}": model for name, model in fitted.items()})
        return models

    def _retrieval_runs(
        self, dataset: RetrievalDataset, index: InvertedIndex, core: CoreV2Tuning
    ) -> tuple[dict[str, Rankings], dict[str, float]]:
        """Retrieve the top 100 of every first-stage system from the full index."""
        cfg = self.config
        watch = _Stopwatch()
        retrievers: dict[str, Callable[..., list[tuple[str, float]]]] = {
            REFERENCE: partial(index.retrieve_bm25, params=cfg.bm25),
            "bm25f": index.retrieve_bm25f,
            **{
                f"bm26_{name}_v2": partial(retrieve_core_v2, index, params=tuned.params)
                for name, tuned in core.systems.items()
            },
        }
        runs: dict[str, Rankings] = {name: {} for name in retrievers}
        for name, retrieve in retrievers.items():
            with watch.time(name):
                for qid, text in dataset.queries.items():
                    hits = retrieve(
                        text,
                        top_k=100,
                        weighting=cfg.query_weighting,
                        exclude_doc_ids=dataset.excluded_doc_ids(qid),
                    )
                    runs[name][qid] = [doc_id for doc_id, _ in hits]
        return runs, watch.per_query_ms(len(dataset.queries))

    def targets(self) -> list[tuple[Literal["legacy", "fresh"], DatasetSplitSpec]]:
        """Return the target splits with their groups."""
        return [
            *(("legacy", spec) for spec in self.config.eval_datasets),
            *(("fresh", spec) for spec in self.v2.fresh_datasets),
        ]

    def evaluate(self, n_resamples: int = 10_000) -> V2Report:
        """Evaluate all locked and learned systems on every query of every target."""
        systems = self.load_systems()
        learned = self.learned_controls()
        seed = self.config.seed
        stages: dict[str, Stage] = {}
        results: list[V2DatasetResult] = []
        ndcg: dict[str, QueryScores] = {}
        latencies: list[dict[str, float]] = []
        for group, spec in self.targets():
            dataset = self.load_dataset(spec, max_queries=self.v2.max_eval_queries, seed=seed)
            frame, timing = self._union_pool(
                spec, dataset, systems.core, "eval", self.v2.max_eval_queries
            )
            collection = self._collect(dataset, self.config.bm25, self.config.query_weighting)
            runs, retrieval_ms = self._retrieval_runs(dataset, collection.index, systems.core)
            stages.update(dict.fromkeys(runs, "retrieval"))

            reranked: dict[str, FloatArray] = {
                name: ladder(frame) for name, ladder in REFERENCE_LADDER.items()
            }
            for mode, record in systems.equations.items():
                columns = (frame[f].to_numpy(dtype=np.float64) for f in record.features)
                reranked[mode] = np.broadcast_to(record.compiled()(*columns), (len(frame),))
            reranked.update({name: model.score(frame) for name, model in learned.items()})
            for name, scores in reranked.items():
                runs[name] = complete_rankings(dataset.queries, rank_frame(frame, scores))
                stages[name] = "rerank"

            result, ndcg[spec.name] = evaluate_target(
                dataset, group, frame, runs, n_resamples=n_resamples, seed=seed
            )
            results.append(result)
            latencies.append({**retrieval_ms, **timing.model_dump()})
            logger.info("Evaluated %s: %d queries", spec.name, result.num_queries)

        datasets, groups = summarize_targets(results, ndcg, stages, n_resamples, seed)
        report = V2Report(
            systems_sha256=systems.digest,
            config=self.v2,
            core={name: t.params.model_dump_json() for name, t in systems.core.systems.items()},
            equations={mode: record.expression for mode, record in systems.equations.items()},
            equation_dev_pools=systems.dev_pools,
            datasets=datasets,
            groups=groups,
            latency_ms={
                name: float(np.mean([latency[name] for latency in latencies]))
                for name in latencies[0]
            },
            equation_ns_per_candidate={
                mode: measure_latency_ns(record.compiled(), record.features)
                for mode, record in systems.equations.items()
            },
        )
        self.write(self.root / "results_v2.json", report.model_dump_json(indent=2))
        self.write(self.root / "report_v2.md", v2_report_markdown(report))
        return report

    def run(
        self, modes: Sequence[ExperimentMode] | None = None, n_resamples: int = 10_000
    ) -> V2Report:
        """Run every v2 phase in order."""
        self.core()
        self.evolve(modes)
        return self.evaluate(n_resamples)


# -------------------------------------------------------------------------- statistics


def evaluate_target(
    dataset: RetrievalDataset,
    group: Literal["legacy", "fresh"],
    frame: pd.DataFrame,
    runs: Mapping[str, Rankings],
    *,
    n_resamples: int,
    seed: int,
) -> tuple[V2DatasetResult, QueryScores]:
    """Score all runs on one target; return also each system's NDCG@10 by query.

    Holm-adjusted p-values stay empty until `summarize_targets` has seen every target.
    """
    qrels, queries = dataset.qrels, dataset.queries
    union = complete_rankings(
        queries,
        {str(q): [str(d) for d in docs] for q, docs in frame.groupby("query_id")["doc_id"]},
    )
    bm25 = runs[REFERENCE]
    ndcg = {name: per_query_ndcg(qrels, run) for name, run in runs.items()}
    reference = ndcg[REFERENCE]
    result = V2DatasetResult(
        dataset=dataset.name,
        group=group,
        num_queries=len(reference),
        oracle_bm25_50=compute_candidate_oracle_ndcg(
            qrels, {q: docs[:50] for q, docs in bm25.items()}
        ),
        oracle_bm25_100=compute_candidate_oracle_ndcg(qrels, bm25),
        oracle_union=compute_candidate_oracle_ndcg(qrels, union),
        mean_union_size=len(frame) / len(queries),
        systems={name: evaluate_rankings(qrels, run) for name, run in runs.items()},
        comparisons={
            name: paired_significance_test(reference, by_query, n_resamples=n_resamples, seed=seed)
            for name, by_query in ndcg.items()
            if name != REFERENCE
        },
        p_holm={},
    )
    return result, ndcg


def query_differences(ndcg: QueryScores, system: str, baseline: str) -> FloatArray:
    """Return the per-query NDCG@10 of a system minus that of a baseline."""
    return np.array([ndcg[system][q] - value for q, value in ndcg[baseline].items()])


def group_members(results: Sequence[V2DatasetResult]) -> dict[Group, list[V2DatasetResult]]:
    """Return the nonempty groups of targets."""
    members: dict[Group, list[V2DatasetResult]] = {
        "legacy": [r for r in results if r.group == "legacy"],
        "fresh": [r for r in results if r.group == "fresh"],
        "combined": list(results),
    }
    return {group: part for group, part in members.items() if part}


def summarize_targets(
    results: Sequence[V2DatasetResult],
    ndcg: Mapping[str, QueryScores],
    stages: Mapping[str, Stage],
    n_resamples: int,
    seed: int,
) -> tuple[tuple[V2DatasetResult, ...], tuple[V2GroupResult, ...]]:
    """Adjust all per-dataset p-values, and compute the macro results of each group."""
    adjusted = holm_bonferroni(
        {f"{r.dataset}/{s}": c.p_value for r in results for s, c in r.comparisons.items()}
    )
    datasets = tuple(
        r.model_copy(update={"p_holm": {s: adjusted[f"{r.dataset}/{s}"] for s in r.comparisons}})
        for r in results
    )
    differences = {
        dataset: {
            system: query_differences(scores, system, REFERENCE)
            for system in scores
            if system != REFERENCE
        }
        for dataset, scores in ndcg.items()
    }
    groups = tuple(
        _aggregate(group, part, differences, stages, n_resamples, seed)
        for group, part in group_members(datasets).items()
    )
    return datasets, groups


# --------------------------------------------------------------------------- reporting


def _aggregate(
    group: Group,
    results: Sequence[V2DatasetResult],
    differences: Mapping[str, Mapping[str, FloatArray]],
    stages: Mapping[str, Stage],
    n_resamples: int,
    seed: int,
) -> V2GroupResult:
    """Average datasets with equal weight and test each system against BM25."""
    tests = {
        system: macro_significance_test(
            [differences[r.dataset][system] for r in results], n_resamples, seed
        )
        for system in stages
        if system != REFERENCE
    }
    adjusted = holm_bonferroni({system: test.p_value for system, test in tests.items()})

    def mean(values: Sequence[float]) -> float:
        return float(np.mean(values))

    return V2GroupResult(
        group=group,
        datasets=tuple(r.dataset for r in results),
        oracle_bm25_50=mean([r.oracle_bm25_50 for r in results]),
        oracle_bm25_100=mean([r.oracle_bm25_100 for r in results]),
        oracle_union=mean([r.oracle_union for r in results]),
        systems=tuple(
            V2MacroResult(
                system=system,
                stage=stage,
                ndcg_at_10=mean([r.systems[system].ndcg_at_10 for r in results]),
                mrr_at_10=mean([r.systems[system].mrr_at_10 for r in results]),
                recall_at_100=mean([r.systems[system].recall_at_100 for r in results]),
                comparison=tests.get(system),
                p_holm=adjusted.get(system),
            )
            for system, stage in stages.items()
        ),
    )


def group_tables(groups: Sequence[V2GroupResult]) -> list[str]:
    """Render the macro results of each group as Markdown lines."""
    lines: list[str] = []
    for group in groups:
        lines += [
            f"## {group.group.capitalize()}-{len(group.datasets)} macro average",
            "",
            f"{', '.join(group.datasets)}. Candidate oracle NDCG@10: BM25@50 "
            f"{group.oracle_bm25_50:.4f}, BM25@100 {group.oracle_bm25_100:.4f}, union "
            f"{group.oracle_union:.4f}.",
            "",
            "| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
        for s in sorted(group.systems, key=lambda s: (-s.ndcg_at_10, s.system)):
            c = s.comparison
            delta = "-" if c is None else f"{c.delta:+.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}]"
            p_value = "-" if s.p_holm is None else f"{s.p_holm:.4f}"
            lines.append(
                f"| {s.system} | {s.stage} | {s.ndcg_at_10:.4f} | {s.mrr_at_10:.4f} "
                f"| {s.recall_at_100:.4f} | {delta} | {p_value} |"
            )
        lines.append("")
    return lines


def dataset_table(datasets: Sequence[V2DatasetResult]) -> list[str]:
    """Render NDCG@10 of every system on every target as Markdown lines."""
    lines = [
        "## NDCG@10 by dataset",
        "",
        f"| System | {' | '.join(d.dataset for d in datasets)} |",
        f"|---|{'---:|' * len(datasets)}",
        f"| queries | {' | '.join(str(d.num_queries) for d in datasets)} |",
        f"| oracle BM25@50 | {' | '.join(f'{d.oracle_bm25_50:.4f}' for d in datasets)} |",
        f"| oracle union | {' | '.join(f'{d.oracle_union:.4f}' for d in datasets)} |",
        f"| union size | {' | '.join(f'{d.mean_union_size:.1f}' for d in datasets)} |",
    ]
    for system in datasets[0].systems:
        # An asterisk marks a Holm-adjusted p-value below 0.05.
        cells = [
            f"{d.systems[system].ndcg_at_10:.4f}{'*' if d.p_holm.get(system, 1.0) < 0.05 else ''}"
            for d in datasets
        ]
        lines.append(f"| {system} | {' | '.join(cells)} |")
    return [
        *lines,
        "",
        "`*`: differs from BM25, Holm-adjusted p < 0.05 over all dataset-system pairs.",
        "",
    ]


def v2_report_markdown(report: V2Report) -> str:
    """Render the v2 results as Markdown."""
    cfg = report.config
    coverage = (
        "All judged queries of every target are evaluated."
        if cfg.max_eval_queries is None
        else f"**Smoke run: at most {cfg.max_eval_queries} queries per target.**"
    )
    lines = [
        "# BM26 v2 evaluation",
        "",
        f"Locked systems: `{report.systems_sha256[:16]}`. Reference: `{REFERENCE}`. {coverage}",
        "",
        f"Rerankers score {cfg.first_stage} top-{cfg.n_lexical} united with static "
        f"top-{cfg.n_static} (`{cfg.features.static_model}`). `micro_ce_z` is standardized "
        "within these candidates, so it alone depends on the candidate set.",
        "",
        "## Equations",
        "",
        *(
            f"- `{mode}`: `{text}` (selected on {report.equation_dev_pools[mode]} dev pools)"
            for mode, text in report.equations.items()
        ),
        *(f"- `bm26_{name}_v2`: `{text}`" for name, text in report.core.items()),
        "",
    ]
    lines += [
        *group_tables(report.groups),
        *dataset_table(report.datasets),
        "## Latency",
        "",
        "Mean wall-clock milliseconds per query of this Python implementation. Feature rows "
        "cover all candidates of a query; `static_features` includes tokenizing each document "
        "the first time it is a candidate. The micro cross-encoder uses the default device of "
        "Sentence Transformers, which may be a GPU; everything else runs on the CPU.",
        "",
        "| Step | ms/query |",
        "|---|---:|",
        *(f"| {name} | {value:.2f} |" for name, value in report.latency_ms.items()),
        "",
        *(
            f"- `{mode}` arithmetic: {value:.1f} ns per candidate"
            for mode, value in report.equation_ns_per_candidate.items()
        ),
        "",
    ]
    return "\n".join(lines)
