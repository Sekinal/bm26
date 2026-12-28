"""The end-to-end experiment, as resumable phases that communicate through artifacts.

Source data are used in three disjoint parts: train queries for symbolic discovery, one
half of the dev queries for polishing constants, and the other half for choosing the
final equations. Classical baselines are tuned on all dev queries, so they never have
less source data than BM26. Target datasets are only used by `evaluate`.
"""

from __future__ import annotations

import gc
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from bm26.baselines import (
    ClassicalGrids,
    LearnedRanker,
    LinearRanker,
    RetrievalSplit,
    TunedRanker,
    fit_learned_baselines,
    tune_classical_baselines,
    tune_expert_equation,
    tune_linear_hybrid,
)
from bm26.certificate import WANDCertificate, certify_term_equation
from bm26.config import (
    BM25_PLUS_FEATURES,
    CORE_FEATURES,
    HYBRID_FEATURES,
    BM25Params,
    DatasetSplitSpec,
    ExperimentMode,
    PipelineConfig,
    TeacherBackend,
    TeacherConfig,
    is_term_mode,
)
from bm26.datasets import RetrievalDataset, load_beir_dataset
from bm26.evaluate import (
    REFERENCE,
    EvaluationReport,
    EvaluationTarget,
    FrozenSystems,
    bm25_equation,
    evaluate_zero_shot,
    load_frozen_systems,
    plot_complexity_frontier,
    plot_forest,
    plot_saturation_fingerprint,
    report_markdown,
    save_frozen_systems,
)
from bm26.evolve import (
    EvolutionResult,
    SearchBackend,
    TrainingPool,
    evolve_equations,
)
from bm26.export import FILE_NAMES, export_all
from bm26.grammar import compile_equation, feature_symbol
from bm26.index import InvertedIndex
from bm26.objectives import (
    FullIndexObjective,
    Objective,
    PoolSplit,
    RerankObjective,
    macro_average,
)
from bm26.search_worker import run_isolated_search
from bm26.teacher import (
    Model2VecScorer,
    ParityAudit,
    SaturationAudit,
    ScoredPoolMetadata,
    Teacher,
    audit_parity,
    audit_saturation,
    create_teacher,
    load_scored_pool,
    resolve_backend,
    save_scored_pool,
    score_candidate_pool,
)

logger = logging.getLogger(__name__)

ALL_MODES: tuple[ExperimentMode, ...] = (
    "bm26_core",
    "bm26_term",
    "bm26_pos",
    "bm26_pure",
    "bm26_plus",
    "bm26_hybrid",
)


class TunedBaselines(BaseModel):
    """Everything the baselines phase produces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    classical: dict[str, TunedRanker]
    linear: tuple[LinearRanker, ...]


class BackendAudit(BaseModel):
    """Teacher logits of one backend on a fixed source sample."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str
    backend: TeacherBackend
    keys: tuple[tuple[str, str], ...]
    logits: tuple[float, ...]


class AuditResult(BaseModel):
    """Saturation of the audited backend, and parity with every other audited one."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: TeacherBackend
    saturation: SaturationAudit
    parity: dict[str, ParityAudit]


def split_dev_queries(query_ids: Sequence[str], seed: int) -> tuple[list[str], list[str]]:
    """Split queries at random into disjoint polishing and selection halves."""
    ordered = sorted(query_ids)
    if len(ordered) < 2:
        msg = "Need at least two dev queries for separate polishing and selection."
        raise ValueError(msg)
    order = np.random.default_rng(seed).permutation(len(ordered))
    half = len(ordered) // 2
    return (
        sorted(ordered[int(i)] for i in order[:half]),
        sorted(ordered[int(i)] for i in order[half:]),
    )


class Pipeline:
    """Runs phases against one artifacts directory; external services are injectable."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        load_dataset: Callable[..., RetrievalDataset] = load_beir_dataset,
        teacher_factory: Callable[[TeacherConfig], Teacher] = create_teacher,
        static_factory: Callable[[str], Model2VecScorer] = Model2VecScorer,
        search: SearchBackend = run_isolated_search,
        grids: ClassicalGrids | None = None,
    ) -> None:
        self.config = config
        self._load_dataset = load_dataset
        self._teacher_factory = teacher_factory
        self._static_factory = static_factory
        self._search = search
        self._grids = grids
        self._teacher: Teacher | None = None
        self._static: Model2VecScorer | None = None
        # Source corpora are small and reused by several phases; targets are not cached.
        self._datasets: dict[DatasetSplitSpec, RetrievalDataset] = {}
        self._indexes: dict[str, InvertedIndex] = {}

    # ---------------------------------------------------------------------- artifacts

    @property
    def root(self) -> Path:
        """Artifacts directory."""
        return self.config.artifacts_dir

    @property
    def frozen_path(self) -> Path:
        """Lock file holding every tuned system."""
        return self.root / "frozen_systems.json"

    @property
    def report_path(self) -> Path:
        """Machine-readable evaluation report."""
        return self.root / "report.json"

    def pool_path(self, spec: DatasetSplitSpec) -> Path:
        """Parquet cache of one split's scored candidate pool."""
        return self.root / "pools" / f"{spec.name}-{spec.split}.parquet"

    def evolution_path(self, mode: ExperimentMode) -> Path:
        """Result of evolving one mode."""
        return self.root / "equations" / f"{mode}.json"

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def _read(self, path: Path, phase: str) -> str:
        if not path.exists():
            msg = f"{path} does not exist; run `bm26 {phase}` first."
            raise FileNotFoundError(msg)
        return path.read_text()

    # --------------------------------------------------------------------------- data

    def _dataset(self, spec: DatasetSplitSpec) -> tuple[RetrievalDataset, InvertedIndex]:
        source = spec not in self.config.eval_datasets
        dataset = self._datasets.get(spec)
        if dataset is None:
            dataset = self._load_dataset(
                spec, max_queries=self.config.max_queries_per_dataset, seed=self.config.seed
            )
        # Splits of one dataset share its corpus.
        index = self._indexes.get(spec.name) or InvertedIndex(dataset.corpus)
        if source:
            self._datasets[spec] = dataset
            self._indexes[spec.name] = index
        return dataset, index

    def _metadata(self, spec: DatasetSplitSpec, backend: TeacherBackend) -> ScoredPoolMetadata:
        cfg = self.config
        if spec in cfg.train_datasets:
            source = f"diversified:{cfg.candidate_pool.model_dump_json()}"
        else:
            source = f"bm25_top{cfg.top_k_candidates}"
        return ScoredPoolMetadata(
            dataset=spec,
            candidate_source=source,
            seed=cfg.seed,
            max_queries=cfg.max_queries_per_dataset,
            teacher=cfg.teacher,
            teacher_backend=backend,
            static_embed_model=cfg.static_embed_model,
            bm25=cfg.bm25,
            query_weighting=cfg.query_weighting,
        )

    def _candidates(
        self, spec: DatasetSplitSpec, dataset: RetrievalDataset, index: InvertedIndex
    ) -> dict[str, list[str]]:
        cfg = self.config
        if spec in cfg.train_datasets:
            return {
                qid: [
                    c.doc_id
                    for c in index.build_diversified_candidates(
                        text,
                        qid,
                        cfg.candidate_pool,
                        cfg.bm25,
                        weighting=cfg.query_weighting,
                        exclude_identical_ids=dataset.exclude_identical_ids,
                    )
                ]
                for qid, text in dataset.queries.items()
            }
        return {
            qid: [
                doc_id
                for doc_id, _ in index.retrieve_bm25(
                    text,
                    cfg.top_k_candidates,
                    cfg.bm25,
                    weighting=cfg.query_weighting,
                    exclude_doc_ids=dataset.excluded_doc_ids(qid),
                )
            ]
            for qid, text in dataset.queries.items()
        }

    def load_pool(self, spec: DatasetSplitSpec) -> pd.DataFrame:
        """Read a cached pool, raising if it is missing or was built differently."""
        path = self.pool_path(spec)
        if not path.exists():
            msg = f"{path} does not exist; run `bm26 prepare` first."
            raise FileNotFoundError(msg)
        frame, found = load_scored_pool(path)
        # A cache built by another backend stays usable, e.g. vLLM pools on a laptop.
        expected = self._metadata(spec, found.teacher_backend)
        if found != expected:
            load_scored_pool(path, expected)
        return frame

    # ----------------------------------------------------------------------- phase: audit

    def audit(self, num_pairs: int = 64) -> AuditResult:
        """Score a fixed source sample; compare with backends audited earlier."""
        spec = self.config.train_datasets[0]
        dataset, index = self._dataset(spec)
        pool = self._candidates(spec, dataset, index)
        keys = [(qid, doc_id) for qid, doc_ids in pool.items() for doc_id in doc_ids]
        picks = np.random.default_rng(self.config.seed).permutation(len(keys))[:num_pairs]
        sample = [keys[int(i)] for i in np.sort(picks)]
        teacher = self._get_teacher()
        logits, _ = teacher.score_pairs(
            [(dataset.queries[q], dataset.corpus[d].full_text) for q, d in sample]
        )
        current = BackendAudit(
            model_name=self.config.teacher.model_name,
            backend=teacher.backend,
            keys=tuple(sample),
            logits=tuple(float(z) for z in logits),
        )
        directory = self.root / "audit"
        self._write(directory / f"{teacher.backend}.json", current.model_dump_json(indent=2))
        parity = {}
        for path in sorted(directory.glob("*.json")):
            other = BackendAudit.model_validate_json(path.read_text())
            comparable = (other.model_name, other.keys) == (current.model_name, current.keys)
            if other.backend != current.backend and comparable:
                parity[other.backend] = audit_parity(other.logits, current.logits)
        return AuditResult(
            backend=teacher.backend, saturation=audit_saturation(logits), parity=parity
        )

    # --------------------------------------------------------------------- phase: prepare

    def _get_teacher(self) -> Teacher:
        if self._teacher is None:
            self._teacher = self._teacher_factory(self.config.teacher)
        return self._teacher

    def prepare(self) -> dict[str, SaturationAudit]:
        """Score candidate pools of all splits, reusing every valid cache."""
        cfg = self.config
        audits = {}
        for spec in (*cfg.train_datasets, *cfg.dev_datasets, *cfg.eval_datasets):
            if self.pool_path(spec).exists():
                frame = self.load_pool(spec)
            else:
                dataset, index = self._dataset(spec)
                teacher = self._get_teacher()
                if self._static is None:
                    self._static = self._static_factory(cfg.static_embed_model)
                frame, stats = score_candidate_pool(
                    dataset,
                    index,
                    self._candidates(spec, dataset, index),
                    teacher,
                    self._static,
                    bm25=cfg.bm25,
                    weighting=cfg.query_weighting,
                )
                logger.info("%s/%s: %s", spec.name, spec.split, stats)
                metadata = self._metadata(spec, teacher.backend)
                save_scored_pool(self.pool_path(spec), frame, metadata)
                # Free corpus & positional index between splits so low-RAM GPU VMs never OOM.
                self._datasets.pop(spec, None)
                self._indexes.pop(spec.name, None)
                del dataset, index
                gc.collect()
            label = f"{spec.name}/{spec.split}"
            audits[label] = audit_saturation(frame["teacher_logit"].to_numpy())
        return audits

    # ------------------------------------------------------------------- phase: baselines

    def baselines(self) -> TunedBaselines:
        """Tune every classical and linear baseline on the complete source dev splits."""
        retrieval, pools = [], []
        for spec in self.config.dev_datasets:
            dataset, index = self._dataset(spec)
            retrieval.append(
                RetrievalSplit(
                    name=spec.name,
                    index=index,
                    queries=dataset.queries,
                    qrels=dataset.qrels,
                    excluded={qid: dataset.excluded_doc_ids(qid) for qid in dataset.queries},
                )
            )
            pools.append(PoolSplit(spec.name, self.load_pool(spec), dataset.qrels))
        result = TunedBaselines(
            classical=tune_classical_baselines(
                retrieval, self._grids, weighting=self.config.query_weighting
            ),
            linear=(tune_expert_equation(pools), tune_linear_hybrid(pools)),
        )
        self._write(self.root / "baselines.json", result.model_dump_json(indent=2))
        return result

    def load_baselines(self) -> TunedBaselines:
        """Read the tuned baselines."""
        text = self._read(self.root / "baselines.json", "baselines")
        return TunedBaselines.model_validate_json(text)

    # ---------------------------------------------------------------------- phase: evolve

    def _objectives(self, mode: ExperimentMode) -> tuple[Objective, Objective]:
        """Return (polishing, selection) objectives over disjoint halves of dev."""
        cfg = self.config
        full = FullIndexObjective(), FullIndexObjective()
        pools: tuple[list[PoolSplit], list[PoolSplit]] = [], []
        for spec in cfg.dev_datasets:
            dataset, index = self._dataset(spec)
            halves = split_dev_queries(list(dataset.positive_qrels()), cfg.seed)
            for half, objective, pool_splits in zip(halves, full, pools, strict=True):
                qrels = {qid: dataset.qrels[qid] for qid in half}
                if is_term_mode(mode):
                    objective.add(
                        spec.name,
                        index,
                        {qid: dataset.queries[qid] for qid in half},
                        qrels,
                        weighting=cfg.query_weighting,
                        excluded={qid: dataset.excluded_doc_ids(qid) for qid in half},
                    )
                else:
                    frame = self.load_pool(spec)
                    kept = frame[frame["query_id"].isin(half)].reset_index(drop=True)
                    pool_splits.append(PoolSplit(spec.name, kept, qrels))
        if is_term_mode(mode):
            return full
        return RerankObjective(pools[0]), RerankObjective(pools[1])

    def evolve(self, modes: Sequence[ExperimentMode] = ALL_MODES) -> list[EvolutionResult]:
        """Discover, polish, and select one equation per mode, then lock all systems."""
        cfg = self.config
        baselines = self.load_baselines()
        training = []
        for spec in cfg.train_datasets:
            dataset, index = self._dataset(spec)
            training.append(TrainingPool(spec.name, self.load_pool(spec), index, dataset.queries))
        results = []
        for mode in modes:
            polishing, selection = self._objectives(mode)
            result = evolve_equations(
                mode,
                training,
                polishing,
                selection,
                pysr=cfg.pysr,
                sampler=cfg.pairs,
                polish=cfg.polish,
                weighting=cfg.query_weighting,
                max_finalists=cfg.max_finalists,
                tolerance=cfg.selection_tolerance,
                search=self._search,
            )
            self._write(self.evolution_path(mode), result.model_dump_json(indent=2))
            results.append(result)
        self._plot_frontier(baselines)
        self._freeze(baselines)
        return results

    def load_evolutions(self) -> list[EvolutionResult]:
        """Read the results of every mode evolved so far."""
        return [
            EvolutionResult.model_validate_json(self.evolution_path(mode).read_text())
            for mode in ALL_MODES
            if self.evolution_path(mode).exists()
        ]

    def _plot_frontier(self, baselines: TunedBaselines) -> None:
        results = self.load_evolutions()
        params = BM25Params(**baselines.classical[REFERENCE].spec.params)
        reference = {}
        for result in results:
            _, selection = self._objectives(result.mode)
            if is_term_mode(result.mode):
                scores = selection(bm25_equation(params), CORE_FEATURES)
            else:
                # Pools come from default BM25, whose own order is the reranking baseline.
                base = compile_equation(feature_symbol("bm25_norm"), ("bm25_norm",))
                scores = selection(base, ("bm25_norm",))
            reference[result.mode] = macro_average(scores)
        plot_complexity_frontier(results, self.root / "figures" / "frontier.png", reference)

    def _freeze(self, baselines: TunedBaselines) -> None:
        systems = FrozenSystems(
            query_weighting=self.config.query_weighting,
            classical=baselines.classical,
            linear=baselines.linear,
            equations={result.mode: result.selected for result in self.load_evolutions()},
        )
        save_frozen_systems(self.frozen_path, systems)

    def load_systems(self) -> FrozenSystems:
        """Read the locked systems, verifying their digest."""
        self._read(self.frozen_path, "evolve")
        return load_frozen_systems(self.frozen_path)

    # -------------------------------------------------------------------- phase: evaluate

    def _learned(self) -> dict[str, LearnedRanker]:
        frames = [self.load_pool(spec) for spec in self.config.train_datasets]
        lexical = fit_learned_baselines(
            frames, BM25_PLUS_FEATURES, self.config.pairs, seed=self.config.seed
        )
        hybrid = fit_learned_baselines(
            frames, HYBRID_FEATURES, self.config.pairs, seed=self.config.seed
        )
        return {**lexical, **{f"{name}_hybrid": model for name, model in hybrid.items()}}

    def _targets(self) -> Iterator[EvaluationTarget]:
        for spec in self.config.eval_datasets:
            dataset, index = self._dataset(spec)
            yield EvaluationTarget(dataset, index, self.load_pool(spec))

    def evaluate(self, n_resamples: int = 10_000) -> EvaluationReport:
        """Evaluate the locked systems on the unseen targets, and write tables and figures."""
        systems = self.load_systems()
        report = evaluate_zero_shot(
            self._targets(),
            systems,
            self._learned(),
            n_resamples=n_resamples,
            seed=self.config.seed,
        )
        self._write(self.report_path, report.model_dump_json(indent=2))
        self._write(self.root / "report.md", report_markdown(report))
        figures = self.root / "figures"
        plot_forest(report, figures / "forest.png")
        params = BM25Params(**systems.classical[REFERENCE].spec.params)
        for mode, record in systems.equations.items():
            if is_term_mode(mode):
                plot_saturation_fingerprint(
                    record, figures / f"fingerprint_{mode}.png", bm25=params
                )
        return report

    # ---------------------------------------------------------------------- phase: export

    def export(self) -> dict[ExperimentMode, WANDCertificate]:
        """Certify every per-term equation, and generate code for those without tf_pos."""
        certificates: dict[ExperimentMode, WANDCertificate] = {}
        for mode, record in self.load_systems().equations.items():
            if not is_term_mode(mode):
                continue
            certificate = certify_term_equation(record.expression, record.features)
            certificates[mode] = certificate
            directory = self.root / "exports" / mode
            payload = {
                **certificate.model_dump(mode="json"),
                "certified": certificate.certified,
                "proven": certificate.proven,
            }
            self._write(directory / "certificate.json", json.dumps(payload, indent=2))
            if certificate.certified and not certificate.requires_positions:
                for language, source in export_all(certificate).items():
                    self._write(directory / FILE_NAMES[language], source)
        return certificates

    def run_all(self, modes: Sequence[ExperimentMode] = ALL_MODES) -> EvaluationReport:
        """Run every phase in order."""
        # Fail early, before any download, if the teacher cannot run here.
        resolve_backend(self.config.teacher)
        self.prepare()
        self.baselines()
        self.evolve(modes)
        report = self.evaluate()
        self.export()
        return report
