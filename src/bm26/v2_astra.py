"""BM26 v2.1: fifteen LLM-proposed monotone templates against a monotone PySR search.

The templates are those of docs/astra_llm_pysr.md. Every candidate of a track, and the
frozen v2 incumbent, is scored on the cached union dev pools: constants are polished on one
half of the source dev queries and the winner is chosen on the other half. Only certified
monotone equations can win.

`select_astra` reads source data only and locks its winners. `evaluate_astra` then reads
the target pools that `v2-eval` cached; it never computes a feature or loads a model.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bm26.config import ExperimentMode, PySRConfig, feature_columns_for_mode
from bm26.evaluate import MacroComparison, macro_significance_test
from bm26.evolve import (
    EquationRecord,
    NoValidEquationError,
    instantiate_template,
    is_valid_equation,
    polish_template,
    select_best_equation,
)
from bm26.grammar import (
    certify_monotone,
    compile_equation,
    equation_string,
    expression_complexity,
    parse_equation,
)
from bm26.metrics import holm_bonferroni
from bm26.objectives import RerankObjective, complete_rankings, macro_average, rank_frame
from bm26.v2_pipeline import (
    REFERENCE,
    FeatureSettings,
    QueryScores,
    Rankings,
    Stage,
    V2DatasetResult,
    V2GroupResult,
    V2Pipeline,
    dataset_table,
    evaluate_target,
    group_members,
    group_tables,
    query_differences,
    summarize_targets,
)

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
Origin = Literal["incumbent", "template", "polished_template", "pysr"]

LEARNED_BASELINE = "pairwise_logistic"

# --------------------------------------------------------------------------- templates


class AstraParameter(BaseModel):
    """Initial value and inclusive bounds of one template constant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    init: float
    bounds: tuple[float, float]

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        if not 0.0 <= self.bounds[0] <= self.init <= self.bounds[1]:
            msg = f"Need 0 <= low <= init <= high, got {self.init} in {self.bounds}."
            raise ValueError(msg)
        return self


class AstraTemplate(BaseModel):
    """A hypothesis about the form of a ranking equation, with up to four constants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    formula: str
    params: dict[str, AstraParameter] = Field(min_length=1, max_length=4)


def _template(
    template_id: str, name: str, formula: str, **params: tuple[float, float, float]
) -> AstraTemplate:
    """Build a template from (init, low, high) triples."""
    return AstraTemplate(
        id=template_id,
        name=name,
        formula=formula,
        params={
            key: AstraParameter(init=init, bounds=(low, high))
            for key, (init, low, high) in params.items()
        },
    )


ASTRA_TEMPLATES: dict[ExperimentMode, tuple[AstraTemplate, ...]] = {
    "bm26_lexical_v2": (
        _template(
            "L1",
            "calibrated_incumbent",
            "a*char4_residual + pos_sqrt(bm25_norm + b*early_ev*idf_cov)",
            a=(0.70, 0.0, 1.5),
            b=(1.00, 0.1, 3.0),
        ),
        _template(
            "L2",
            "passage_aware_lexical",
            "a*char4_residual + pos_sqrt(bm25_norm + b*early_ev*idf_cov) + c*max_pass_bm25",
            a=(0.65, 0.0, 1.5),
            b=(1.00, 0.1, 3.0),
            c=(0.55, 0.0, 2.0),
        ),
        _template(
            "L3",
            "field_aware_passage",
            "a*char4_residual + pos_sqrt(bm25_norm + b*bm25f_norm + c*early_ev*idf_cov)"
            " + d*max_pass_bm25",
            a=(0.55, 0.0, 1.5),
            b=(0.50, 0.0, 2.0),
            c=(0.85, 0.1, 3.0),
            d=(0.45, 0.0, 2.0),
        ),
        _template(
            "L4",
            "query_adaptive_likelihood",
            "a*char4_residual + pos_sqrt(bm25_norm + early_ev*idf_cov) + b*max_pass_bm25"
            " + c*query_gate*sigmoid(ql_norm)",
            a=(0.60, 0.0, 1.5),
            b=(0.45, 0.0, 2.0),
            c=(0.80, 0.0, 3.0),
        ),
        _template(
            "L5",
            "coverage_and_proximity",
            "a*char4_residual + pos_sqrt(bm25_norm + b*early_ev) + c*idf_cov + d*ordered_prox",
            a=(0.45, 0.0, 1.0),
            b=(0.70, 0.1, 3.0),
            c=(0.45, 0.0, 2.0),
            d=(0.25, 0.0, 1.5),
        ),
    ),
    "bm26_nanohybrid_v2": (
        _template(
            "N1",
            "surgical_lead_repair",
            "idf_cov + static_cos + a*pos_sqrt(static_res_maxsim) + log1p(early_ev)"
            " + b*pos_sqrt(static_lead_cos)",
            a=(1.00, 0.0, 2.0),
            b=(1.00, 0.0, 2.0),
        ),
        _template(
            "N2",
            "signed_lead_evidence",
            "idf_cov + a*static_cos + b*static_lead_cos + c*pos_sqrt(static_res_maxsim)"
            " + log1p(early_ev)",
            a=(1.00, 0.0, 2.5),
            b=(0.85, 0.0, 2.5),
            c=(0.80, 0.0, 2.0),
        ),
        _template(
            "N3",
            "lexically_anchored_semantics",
            "idf_cov + a*static_cos + b*static_best_pass_cos + c*pos_sqrt(static_res_maxsim)"
            " + log1p(early_ev) + d*max_pass_bm25",
            a=(1.00, 0.0, 2.5),
            b=(0.80, 0.0, 2.5),
            c=(0.80, 0.0, 2.0),
            d=(0.45, 0.0, 2.0),
        ),
        _template(
            "N4",
            "maximum_window_linear_residual",
            "idf_cov + a*static_cos + b*static_max_win_cos + c*static_res_maxsim"
            " + log1p(early_ev) + d*max_pass_bm25",
            a=(0.90, 0.0, 2.5),
            b=(0.75, 0.0, 2.0),
            c=(1.00, 0.0, 1.0),
            d=(0.35, 0.0, 2.0),
        ),
        _template(
            "N5",
            "smooth_residual_dual_passage",
            "idf_cov + static_cos + a*static_lead_cos + b*static_best_pass_cos"
            " + c*pos_sqrt(static_res_maxsim + d) + log1p(early_ev)",
            a=(0.45, 0.0, 2.0),
            b=(0.55, 0.0, 2.0),
            c=(0.90, 0.0, 2.0),
            d=(0.04, 0.01, 0.25),
        ),
    ),
    "bm26_microcross_v2": (
        _template(
            "M1",
            "surgical_cross_encoder_repair",
            "idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim)"
            " + pos_sqrt(2*micro_ce_z + a)",
            a=(7.90, 2.0, 16.0),
        ),
        _template(
            "M2",
            "linear_standardized_cross_encoder",
            "idf_cov + static_cos + a*static_lead_cos + b*pos_sqrt(static_res_maxsim)"
            " + c*micro_ce_z",
            a=(0.90, 0.0, 2.5),
            b=(0.85, 0.0, 2.0),
            c=(0.356, 0.02, 1.5),
        ),
        _template(
            "M3",
            "bounded_sigmoid_cross_encoder",
            "idf_cov + static_cos + a*static_lead_cos + b*pos_sqrt(static_res_maxsim)"
            " + c*sigmoid(d*micro_ce_z)",
            a=(0.90, 0.0, 2.5),
            b=(0.85, 0.0, 2.0),
            c=(1.424, 0.1, 4.0),
            d=(1.00, 0.25, 3.0),
        ),
        _template(
            "M4",
            "smooth_softplus_cross_encoder",
            "idf_cov + static_cos + a*static_lead_cos + b*pos_sqrt(static_res_maxsim)"
            " + c*softplus(d*micro_ce_z)",
            a=(0.90, 0.0, 2.5),
            b=(0.85, 0.0, 2.0),
            c=(0.712, 0.05, 2.0),
            d=(1.00, 0.25, 3.0),
        ),
        _template(
            "M5",
            "passage_aware_bounded_cross_encoder",
            "idf_cov + static_cos + a*static_best_pass_cos + b*pos_sqrt(static_res_maxsim)"
            " + c*max_pass_bm25 + d*sigmoid(micro_ce_z)",
            a=(0.70, 0.0, 2.5),
            b=(0.75, 0.0, 2.0),
            c=(0.40, 0.0, 2.0),
            d=(1.424, 0.1, 4.0),
        ),
    ),
}

# ------------------------------------------------------------------------------ results


class SourceDiagnostics(BaseModel):
    """How often the defects of the v2 equations can matter on one source dev pool.

    None marks a feature that the pool lacks, or a correlation with a constant.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    num_rows: int
    negative_lead_cos: float | None
    micro_below_turning_point: float | None
    positive_residual: float | None
    small_residual: float | None
    verbose_query: float | None
    corr_lead_best_pass: float | None
    corr_best_pass_max_window: float | None


class AstraCandidate(BaseModel):
    """One equation of a track, scored on both halves of source dev."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    origin: Origin
    # NDCG@10 on the selection half, which no constant of a new candidate has seen.
    record: EquationRecord
    polish_ndcg: float
    # Whether `certify_monotone` accepts the equation, so that it may win.
    monotone: bool
    params: dict[str, float] = Field(default_factory=dict)


class AstraTrack(BaseModel):
    """All candidates of one mode and the certified equation chosen among them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: ExperimentMode
    candidates: tuple[AstraCandidate, ...]
    winner_id: str

    def candidate(self, candidate_id: str) -> AstraCandidate:
        """Look up a candidate by its ID."""
        return next(c for c in self.candidates if c.id == candidate_id)

    @property
    def winner(self) -> AstraCandidate:
        """The selected candidate."""
        return self.candidate(self.winner_id)

    @property
    def incumbent(self) -> AstraCandidate:
        """The frozen v2 equation."""
        return next(c for c in self.candidates if c.origin == "incumbent")


class AstraSelection(BaseModel):
    """The v2.1 winners, fixed on source data before a target is read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Digest of the v2 lock file that the incumbents come from.
    v2_sha256: str
    features: FeatureSettings
    tolerance: float
    # None if the symbolic search was skipped.
    pysr: PySRConfig | None
    diagnostics: tuple[SourceDiagnostics, ...]
    tracks: tuple[AstraTrack, ...]

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON form."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class _AstraLock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str
    selection: AstraSelection


class HeadToHead(BaseModel):
    """A v2.1 winner against another reranker of the same candidates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # A group of targets, or a single dataset.
    scope: str
    system: str
    baseline: str
    comparison: MacroComparison
    # Adjusted over all comparisons of the group, or over those of all single datasets.
    p_holm: float


class AstraReport(BaseModel):
    """Zero-shot results of the v2.1 winners, the v2 incumbents, and the baselines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selection_sha256: str
    v2_sha256: str
    max_eval_queries: int | None
    n_resamples: int
    winners: dict[ExperimentMode, str]
    incumbents: dict[ExperimentMode, str]
    # Comparisons in here are with BM25.
    datasets: tuple[V2DatasetResult, ...]
    groups: tuple[V2GroupResult, ...]
    group_head_to_head: tuple[HeadToHead, ...]
    dataset_head_to_head: tuple[HeadToHead, ...]


def astra_root(pipeline: V2Pipeline) -> Path:
    """Directory of all v2.1 artifacts."""
    return pipeline.root / "astra"


def selection_path(pipeline: V2Pipeline) -> Path:
    """Lock file of the v2.1 winners."""
    return astra_root(pipeline) / "astra_selection.json"


def v2_1_name(mode: ExperimentMode) -> str:
    """Return the name of a mode's v2.1 winner in reports."""
    return f"{mode}_1"


# -------------------------------------------------------------------- phase: selection


def source_diagnostics(name: str, frame: pd.DataFrame) -> SourceDiagnostics:
    """Measure feature properties of one source pool; labels are not involved."""

    def column(feature: str) -> FloatArray | None:
        return frame[feature].to_numpy(dtype=np.float64) if feature in frame else None

    def fraction(feature: str, low: float, high: float) -> float | None:
        """Return the share of values strictly between two limits."""
        values = column(feature)
        return None if values is None else float(np.mean((values > low) & (values < high)))

    def correlation(first: str, second: str) -> float | None:
        x, y = column(first), column(second)
        if x is None or y is None or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
            return None
        return float(np.corrcoef(x, y)[0, 1])

    return SourceDiagnostics(
        dataset=name,
        num_rows=len(frame),
        negative_lead_cos=fraction("static_lead_cos", -np.inf, 0.0),
        micro_below_turning_point=fraction("micro_ce_z", -np.inf, -3.95),
        positive_residual=fraction("static_res_maxsim", 0.0, np.inf),
        small_residual=fraction("static_res_maxsim", 0.0, 0.01),
        verbose_query=fraction("query_gate", 0.5, np.inf),
        corr_lead_best_pass=correlation("static_lead_cos", "static_best_pass_cos"),
        corr_best_pass_max_window=correlation("static_best_pass_cos", "static_max_win_cos"),
    )


def template_candidates(
    mode: ExperimentMode, pipeline: V2Pipeline, polishing: RerankObjective
) -> list[tuple[str, str, Origin, str, dict[str, float]]]:
    """Return (ID, name, origin, expression, constants) of each template, raw and polished."""
    features = feature_columns_for_mode(mode)
    found: list[tuple[str, str, Origin, str, dict[str, float]]] = []
    for template in ASTRA_TEMPLATES[mode]:
        expr = parse_equation(template.formula, features, tuple(template.params))
        initial = {name: p.init for name, p in template.params.items()}
        polished = polish_template(
            expr,
            features,
            initial,
            {name: p.bounds for name, p in template.params.items()},
            polishing,
            pipeline.config.polish,
            lambda e: is_valid_equation(e, mode, require_monotone=True),
        )
        logger.info(
            "%s polished: %.4f -> %.4f, %s",
            template.id,
            polished.initial_ndcg,
            polished.ndcg,
            polished.expression,
        )
        raw = equation_string(instantiate_template(expr, initial))
        found += [
            (template.id, template.name, "template", raw, initial),
            (
                f"{template.id}-polished",
                template.name,
                "polished_template",
                polished.expression,
                polished.params,
            ),
        ]
    return found


def select_astra(pipeline: V2Pipeline, *, run_pysr: bool = True) -> AstraSelection:
    """Compare all candidates on source dev, then lock one monotone equation per track.

    A monotone v2 incumbent may win too: it is then retained because no other certified
    equation is better by more than the selection tolerance.
    """
    if pipeline.v2.dev_pools != "union":
        msg = "v2.1 is selected on the union dev pools; set dev_pools='union'."
        raise ValueError(msg)
    systems = pipeline.load_systems()
    # Checking the cache first guarantees that the objectives compute no features.
    diagnostics = tuple(
        source_diagnostics(spec.name, pipeline.cached_union_pool(spec, systems.core, "dev"))
        for spec in pipeline.config.dev_datasets
    )
    polishing, selection = pipeline.objectives({}, systems.core)
    pysr = pipeline.v2.pysr.model_copy(update={"grammar": "monotone"}) if run_pysr else None
    training = pipeline.training_pools(pipeline.enrich()) if run_pysr else []

    tracks: list[AstraTrack] = []
    for mode, incumbent in systems.equations.items():
        features = feature_columns_for_mode(mode)
        found: list[tuple[str, str, Origin, str, dict[str, float]]] = [
            ("v2", "frozen_incumbent", "incumbent", incumbent.expression, {}),
            *template_candidates(mode, pipeline, polishing),
        ]
        if pysr is not None:
            try:
                evolved = pipeline.evolve_mode(
                    mode, training, polishing, selection, pysr=pysr, require_monotone=True
                )
            except NoValidEquationError as error:
                # The templates remain; the report shows that the search added nothing.
                logger.warning("%s", error)
            else:
                found += [
                    (f"P{i}", "monotone_search", "pysr", record.expression, {})
                    for i, record in enumerate(evolved.finalists, start=1)
                ]

        candidates: list[AstraCandidate] = []
        for candidate_id, name, origin, expression, params in found:
            expr = parse_equation(expression, features)
            compiled = compile_equation(expr, features)
            candidates.append(
                AstraCandidate(
                    id=candidate_id,
                    name=name,
                    origin=origin,
                    record=EquationRecord(
                        mode=mode,
                        expression=expression,
                        complexity=expression_complexity(expr),
                        ndcg_by_dataset=selection(compiled, features),
                    ),
                    polish_ndcg=macro_average(polishing(compiled, features)),
                    monotone=certify_monotone(expr)
                    and is_valid_equation(expr, mode, require_monotone=True),
                    params=params,
                )
            )
        eligible = [c for c in candidates if c.monotone]
        best = select_best_equation(
            [c.record for c in eligible], pipeline.config.selection_tolerance
        )
        winner = next(c for c in eligible if c.record == best)
        logger.info("%s: %s wins with %s", mode, winner.id, best.expression)
        tracks.append(AstraTrack(mode=mode, candidates=tuple(candidates), winner_id=winner.id))

    result = AstraSelection(
        v2_sha256=systems.digest,
        features=systems.features,
        tolerance=pipeline.config.selection_tolerance,
        pysr=pysr,
        diagnostics=diagnostics,
        tracks=tuple(tracks),
    )
    lock = _AstraLock(sha256=result.digest, selection=result)
    pipeline.write(selection_path(pipeline), lock.model_dump_json(indent=2))
    pipeline.write(astra_root(pipeline) / "astra_report.md", selection_markdown(result))
    return result


def load_selection(pipeline: V2Pipeline) -> AstraSelection:
    """Read the locked winners, verifying that they and the v2 systems are unchanged."""
    path = selection_path(pipeline)
    lock = _AstraLock.model_validate_json(pipeline.read(path, "v2-astra"))
    if lock.selection.digest != lock.sha256:
        msg = f"{path} was modified after it was locked."
        raise ValueError(msg)
    if lock.selection.v2_sha256 != pipeline.load_systems().digest:
        msg = f"{path} was selected against other v2 systems; run `bm26 v2-astra` again."
        raise ValueError(msg)
    return lock.selection


# ------------------------------------------------------------------- phase: evaluation


def bm25_rankings(frame: pd.DataFrame, query_ids: Collection[str], top_k: int) -> Rankings:
    """Recover the BM25 retrieval run from a union pool that contains its top k.

    `bm25_norm` divides the BM25 score by a constant of the query, so it ranks like BM25,
    and static neighbors outside the top k can only follow it.
    """
    matched = frame[frame["bm25_norm"] > 0.0]
    ranked = rank_frame(matched, matched["bm25_norm"].to_numpy(dtype=np.float64))
    return complete_rankings(query_ids, {qid: docs[:top_k] for qid, docs in ranked.items()})


def _head_to_head(
    scopes: Mapping[str, Sequence[str]],
    pairs: Sequence[tuple[str, str]],
    ndcg: Mapping[str, QueryScores],
    n_resamples: int,
    seed: int,
) -> tuple[HeadToHead, ...]:
    """Test every pair within every scope, a set of datasets; adjust over all of them."""
    tests = {
        (scope, system, baseline): macro_significance_test(
            [query_differences(ndcg[d], system, baseline) for d in datasets], n_resamples, seed
        )
        for scope, datasets in scopes.items()
        for system, baseline in pairs
    }
    adjusted = holm_bonferroni({"/".join(key): test.p_value for key, test in tests.items()})
    return tuple(
        HeadToHead(
            scope=key[0],
            system=key[1],
            baseline=key[2],
            comparison=test,
            p_holm=adjusted["/".join(key)],
        )
        for key, test in tests.items()
    )


def evaluate_astra(pipeline: V2Pipeline, n_resamples: int = 10_000) -> AstraReport:
    """Evaluate the locked winners on the target pools cached by `v2-eval`."""
    if pipeline.v2.first_stage != "bm25":
        msg = "The BM25 reference is recovered from pools whose first stage is bm25."
        raise ValueError(msg)
    selection = load_selection(pipeline)
    systems = pipeline.load_systems()
    max_queries, seed = pipeline.v2.max_eval_queries, pipeline.config.seed
    targets = pipeline.targets()
    # Fail before any work if a pool is missing.
    frames = {
        spec: pipeline.cached_union_pool(spec, systems.core, "eval", max_queries)
        for _, spec in targets
    }
    learned = {
        name: model
        for name, model in pipeline.learned_controls().items()
        if name.startswith(LEARNED_BASELINE)
    }
    equations: dict[str, EquationRecord] = {}
    pairs: list[tuple[str, str]] = []
    for track in selection.tracks:
        name = v2_1_name(track.mode)
        equations[track.mode] = track.incumbent.record
        equations[name] = track.winner.record
        suffix = track.mode.removeprefix("bm26_")
        pairs += [(name, track.mode), (name, f"{LEARNED_BASELINE}_{suffix}")]

    stages: dict[str, Stage] = {REFERENCE: "retrieval"}
    results: list[V2DatasetResult] = []
    ndcg: dict[str, QueryScores] = {}
    for group, spec in targets:
        dataset = pipeline.load_dataset(spec, max_queries=max_queries, seed=seed)
        frame = frames[spec]
        top_k = min(100, pipeline.v2.n_lexical)
        runs = {REFERENCE: bm25_rankings(frame, dataset.queries, top_k)}
        scores: dict[str, FloatArray] = {
            name: np.broadcast_to(
                record.compiled()(*(frame[f].to_numpy(np.float64) for f in record.features)),
                (len(frame),),
            )
            for name, record in equations.items()
        }
        scores.update({name: model.score(frame) for name, model in learned.items()})
        for name, values in scores.items():
            runs[name] = complete_rankings(dataset.queries, rank_frame(frame, values))
            stages[name] = "rerank"
        result, ndcg[spec.name] = evaluate_target(
            dataset, group, frame, runs, n_resamples=n_resamples, seed=seed
        )
        results.append(result)
        logger.info("Evaluated %s: %d queries", spec.name, result.num_queries)

    datasets, groups = summarize_targets(results, ndcg, stages, n_resamples, seed)
    report = AstraReport(
        selection_sha256=selection.digest,
        v2_sha256=selection.v2_sha256,
        max_eval_queries=max_queries,
        n_resamples=n_resamples,
        winners={t.mode: t.winner.record.expression for t in selection.tracks},
        incumbents={t.mode: t.incumbent.record.expression for t in selection.tracks},
        datasets=datasets,
        groups=groups,
        group_head_to_head=tuple(
            test
            for group_name, members in group_members(datasets).items()
            for test in _head_to_head(
                {group_name: [r.dataset for r in members]}, pairs, ndcg, n_resamples, seed
            )
        ),
        dataset_head_to_head=_head_to_head(
            {r.dataset: [r.dataset] for r in datasets}, pairs, ndcg, n_resamples, seed
        ),
    )
    pipeline.write(astra_root(pipeline) / "results_v2_1.json", report.model_dump_json(indent=2))
    pipeline.write(astra_root(pipeline) / "report_v2_1.md", evaluation_markdown(report))
    return report


# --------------------------------------------------------------------------- reporting


def _cell(value: float | None, form: str) -> str:
    return "n/a" if value is None else format(value, form)


def _diagnostics_table(diagnostics: Sequence[SourceDiagnostics]) -> list[str]:
    rows: list[tuple[str, str, str]] = [
        ("fraction(static_lead_cos < 0)", "negative_lead_cos", ".3%"),
        ("fraction(micro_ce_z < -3.95)", "micro_below_turning_point", ".3%"),
        ("fraction(static_res_maxsim > 0)", "positive_residual", ".3%"),
        ("fraction(0 < static_res_maxsim < 0.01)", "small_residual", ".3%"),
        ("fraction(query_gate > 0.5)", "verbose_query", ".3%"),
        ("corr(static_lead_cos, static_best_pass_cos)", "corr_lead_best_pass", ".3f"),
        ("corr(static_best_pass_cos, static_max_win_cos)", "corr_best_pass_max_window", ".3f"),
    ]
    return [
        f"| Diagnostic | {' | '.join(d.dataset for d in diagnostics)} |",
        f"|---|{'---:|' * len(diagnostics)}",
        f"| candidate rows | {' | '.join(str(d.num_rows) for d in diagnostics)} |",
        *(
            f"| `{label}` | {' | '.join(_cell(getattr(d, field), form) for d in diagnostics)} |"
            for label, field, form in rows
        ),
    ]


def selection_markdown(selection: AstraSelection) -> str:
    """Render the source-only comparison as Markdown."""
    names = [d.dataset for d in selection.diagnostics]
    search = (
        "The monotone PySR search was skipped."
        if selection.pysr is None
        else f"Monotone PySR ran {selection.pysr.niterations} iterations for each of "
        f"{len(selection.pysr.seeds)} seeds and {len(selection.pysr.losses)} losses."
    )
    lines = [
        "# BM26 v2.1 selection on source dev",
        "",
        f"Locked selection: `{selection.digest[:16]}`; v2 systems: `{selection.v2_sha256[:16]}`. "
        f"No target was read. {search}",
        "",
        "Constants are polished on one half of the source dev queries. The winner is the least "
        f"complex certified monotone equation within {selection.tolerance:g} macro NDCG@10 of "
        "the best certified one on the other half. A v2 incumbent takes part if it is certified.",
        "",
        "## Source feature diagnostics",
        "",
        *_diagnostics_table(selection.diagnostics),
        "",
    ]
    for track in selection.tracks:
        reference = track.incumbent.record
        winner = track.winner
        lines += [
            f"## {track.mode}",
            "",
            f"Winner: **{winner.id}** `{winner.record.expression}`",
            "",
            f"| ID | Name | Monotone | Complexity | Polish half | Selection half | vs v2 "
            f"| Worst domain vs v2 | {' | '.join(names)} |",
            f"|---|---|---|---:|---:|---:|---:|---:|{'---:|' * len(names)}",
        ]
        for c in sorted(track.candidates, key=lambda c: -c.record.macro_ndcg):
            by_dataset = c.record.ndcg_by_dataset
            worst = min(by_dataset[n] - reference.ndcg_by_dataset[n] for n in names)
            label = f"**{c.id}**" if c.id == winner.id else c.id
            lines.append(
                f"| {label} | {c.name} | {'yes' if c.monotone else 'no'} | {c.record.complexity} "
                f"| {c.polish_ndcg:.4f} | {c.record.macro_ndcg:.4f} "
                f"| {c.record.macro_ndcg - reference.macro_ndcg:+.4f} | {worst:+.4f} "
                f"| {' | '.join(f'{by_dataset[n]:.4f}' for n in names)} |"
            )
        lines += [
            "",
            *(f"- {c.id}: `{c.record.expression}`" for c in track.candidates),
            "",
        ]
    return "\n".join(lines)


def _head_to_head_table(tests: Sequence[HeadToHead]) -> list[str]:
    return [
        "| Targets | System | Baseline | Delta [95% CI] | p | p (Holm) |",
        "|---|---|---|---|---:|---:|",
        *(
            f"| {t.scope} | {t.system} | {t.baseline} | {t.comparison.delta:+.4f} "
            f"[{t.comparison.ci_low:+.4f}, {t.comparison.ci_high:+.4f}] "
            f"| {t.comparison.p_value:.4f} | {t.p_holm:.4f} |"
            for t in tests
        ),
        "",
    ]


def evaluation_markdown(report: AstraReport) -> str:
    """Render the target results as Markdown."""
    coverage = (
        "All judged queries of every target are evaluated."
        if report.max_eval_queries is None
        else f"**Smoke run: at most {report.max_eval_queries} queries per target.**"
    )
    lines = [
        "# BM26 v2.1 evaluation",
        "",
        f"Locked selection: `{report.selection_sha256[:16]}`; v2 systems: "
        f"`{report.v2_sha256[:16]}`. {coverage} All rerankers score the candidate pools cached "
        "by the v2 evaluation, from which the BM25 run is recovered as well.",
        "",
        "The v2.1 winners were chosen on source data only. The targets are not untouched, "
        "however: v2 was evaluated on all of them, Fresh included, before v2.1 was designed.",
        "",
        "## Equations",
        "",
    ]
    for mode, winner in report.winners.items():
        incumbent = report.incumbents[mode]
        note = " (the v2 equation, retained)" if winner == incumbent else ""
        lines += [f"- `{mode}`: `{incumbent}`", f"- `{v2_1_name(mode)}`: `{winner}`{note}"]
    lines += [
        "",
        *group_tables(report.groups),
        "Deltas above are relative to BM25; p-values are Holm-adjusted within each group.",
        "",
        "## v2.1 against v2 and the learned baseline",
        "",
        f"Paired tests with {report.n_resamples} resamples, Holm-adjusted within each group.",
        "",
        *_head_to_head_table(report.group_head_to_head),
        *dataset_table(report.datasets),
        "## v2.1 against v2 and the learned baseline, by dataset",
        "",
        "Holm-adjusted over all rows of this table.",
        "",
        *_head_to_head_table(report.dataset_head_to_head),
    ]
    return "\n".join(lines)
