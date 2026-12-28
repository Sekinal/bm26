"""Locked zero-shot evaluation, significance testing, latency, and publication figures."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from bm26.baselines import LearnedRanker, LinearRanker, RankerSpec, TunedRanker
from bm26.config import (
    CORE_FEATURES,
    BM25Params,
    ExperimentMode,
    QueryWeighting,
    is_term_mode,
)
from bm26.datasets import RetrievalDataset
from bm26.evolve import EquationRecord, EvolutionResult
from bm26.grammar import CompiledEquation, compile_equation, parse_equation
from bm26.index import InvertedIndex
from bm26.metrics import (
    PairedComparison,
    RankingMetrics,
    compute_candidate_oracle_ndcg,
    evaluate_rankings,
    holm_bonferroni,
    paired_significance_test,
    per_query_ndcg,
)
from bm26.objectives import complete_rankings, rank_frame

FloatArray = NDArray[np.float64]
Stage = Literal["retrieval", "rerank", "teacher"]
REFERENCE = "bm25_tuned"
_CHUNK = 1000

# ------------------------------------------------------------------------------ locking


class FrozenSystems(BaseModel):
    """Every tuned system, fixed on source data before any target dataset is read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_weighting: QueryWeighting
    classical: dict[str, TunedRanker]
    linear: tuple[LinearRanker, ...]
    equations: dict[ExperimentMode, EquationRecord]

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON form."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def save_frozen_systems(path: Path, systems: FrozenSystems) -> None:
    """Write the systems together with their digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sha256": systems.digest, "systems": systems.model_dump(mode="json")}
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_frozen_systems(path: Path) -> FrozenSystems:
    """Read frozen systems, raising if they were edited after being locked."""
    payload = json.loads(path.read_text())
    systems = FrozenSystems.model_validate(payload["systems"])
    if systems.digest != payload["sha256"]:
        msg = f"{path} was modified after it was locked."
        raise ValueError(msg)
    return systems


# --------------------------------------------------------------------------- statistics


class MacroComparison(BaseModel):
    """Difference in macro-averaged NDCG@10 against the reference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    delta: float
    ci_low: float
    ci_high: float
    p_value: float


def macro_significance_test(
    differences: Sequence[FloatArray], n_resamples: int = 10_000, seed: int = 42
) -> MacroComparison:
    """Test an equally weighted mean of dataset means, resampling queries within datasets."""
    if not differences or any(d.size == 0 for d in differences):
        msg = "Every dataset needs at least one paired query."
        raise ValueError(msg)
    delta = float(np.mean([d.mean() for d in differences]))
    sign_rng, boot_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    flipped = np.zeros(n_resamples)
    resampled = np.zeros(n_resamples)
    for d in differences:
        for start in range(0, n_resamples, _CHUNK):
            stop = min(start + _CHUNK, n_resamples)
            shape = (stop - start, d.size)
            signs = 2.0 * sign_rng.integers(0, 2, size=shape) - 1.0
            flipped[start:stop] += (signs * d).mean(axis=1)
            resampled[start:stop] += d[boot_rng.integers(0, d.size, size=shape)].mean(axis=1)
    n_extreme = int(np.count_nonzero(np.abs(flipped / len(differences)) >= abs(delta) - 1e-12))
    low, high = np.percentile(resampled / len(differences), [2.5, 97.5])
    return MacroComparison(
        delta=delta,
        ci_low=float(low),
        ci_high=float(high),
        p_value=(1 + n_extreme) / (n_resamples + 1),
    )


def capture_ratio(equation: float, bm25: float, lightgbm: float) -> float | None:
    """Return the share of LightGBM's gain over BM25 that an equation captures.

    None if LightGBM gains nothing, in which case the ratio has no meaning.
    """
    gain = lightgbm - bm25
    return (equation - bm25) / gain if gain > 0.0 else None


def measure_latency_ns(
    equation: CompiledEquation, features: Sequence[str], n_rows: int = 100_000, repeats: int = 7
) -> float:
    """Return the median nanoseconds per posting of the vectorized NumPy formula.

    This is arithmetic only. It excludes posting traversal, feature extraction, and top-k.
    """
    rng = np.random.default_rng(0)
    columns = [
        rng.integers(1, 20, n_rows).astype(np.float64)
        if name in ("tf", "tf_pos")
        else rng.uniform(0.1, 2.0, n_rows)
        for name in features
    ]
    equation(*columns)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        equation(*columns)
        timings.append(time.perf_counter_ns() - start)
    return float(np.median(timings)) / n_rows


# --------------------------------------------------------------------------- evaluation


@dataclass(frozen=True, slots=True)
class EvaluationTarget:
    """An unseen dataset, its index, and its teacher-scored BM25 candidate pool."""

    dataset: RetrievalDataset
    index: InvertedIndex
    pool: pd.DataFrame


class SystemResult(BaseModel):
    """One system on one dataset; the reference itself has no comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system: str
    stage: Stage
    metrics: RankingMetrics
    comparison: PairedComparison | None
    # Adjusted over all system-dataset comparisons in the report.
    p_holm: float | None


class DatasetReport(BaseModel):
    """All systems on one dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    num_queries: int
    candidate_oracle_ndcg: float
    teacher_ndcg: float
    systems: tuple[SystemResult, ...]


class MacroResult(BaseModel):
    """One system averaged over datasets with equal weight."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system: str
    stage: Stage
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_100: float
    comparison: MacroComparison | None
    # Adjusted over the macro comparisons.
    p_holm: float | None
    # Only for document-level equations and the learned baselines on their features.
    lightgbm_capture: float | None
    latency_ns: float | None


class EvaluationReport(BaseModel):
    """The complete zero-shot result table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    systems_sha256: str
    reference: str
    datasets: tuple[DatasetReport, ...]
    macro: tuple[MacroResult, ...]
    macro_candidate_oracle_ndcg: float
    macro_teacher_ndcg: float


def _run_systems(
    target: EvaluationTarget,
    systems: FrozenSystems,
    learned: Mapping[str, LearnedRanker],
) -> dict[str, tuple[Stage, dict[str, list[str]]]]:
    dataset, index, pool = target.dataset, target.index, target.pool
    runs: dict[str, tuple[Stage, dict[str, list[str]]]] = {}

    def retrieve(name: str, spec: RankerSpec) -> None:
        runs[name] = (
            "retrieval",
            {
                qid: spec.retrieve(
                    index,
                    text,
                    100,
                    weighting=systems.query_weighting,
                    exclude_doc_ids=dataset.excluded_doc_ids(qid),
                )
                for qid, text in dataset.queries.items()
            },
        )

    def rerank(name: str, scores: FloatArray, stage: Stage = "rerank") -> None:
        runs[name] = (stage, complete_rankings(dataset.queries, rank_frame(pool, scores)))

    for name, ranker in systems.classical.items():
        retrieve(name, ranker.spec)
    for linear in systems.linear:
        rerank(linear.name, linear.score(pool))
    for mode, record in systems.equations.items():
        equation = record.compiled()
        if is_term_mode(mode):
            runs[mode] = (
                "retrieval",
                {
                    qid: [
                        doc_id
                        for doc_id, _ in index.retrieve_custom_term_fn(
                            text,
                            100,
                            equation,
                            features=record.features,
                            weighting=systems.query_weighting,
                            exclude_doc_ids=dataset.excluded_doc_ids(qid),
                        )
                    ]
                    for qid, text in dataset.queries.items()
                },
            )
        else:
            scores = equation(*(pool[f].to_numpy(dtype=np.float64) for f in record.features))
            rerank(mode, np.broadcast_to(scores, (len(pool),)))
    for name, model in learned.items():
        rerank(name, model.score(pool))
    rerank("teacher", pool["teacher_logit"].to_numpy(dtype=np.float64), "teacher")
    return runs


def evaluate_zero_shot(
    targets: Iterable[EvaluationTarget],
    systems: FrozenSystems,
    learned: Mapping[str, LearnedRanker] | None = None,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> EvaluationReport:
    """Evaluate frozen systems on unseen datasets, reading one target at a time.

    Learned baselines are named "<model>" for lexical and "<model>_hybrid" for hybrid
    features; the capture ratio compares each equation with LightGBM on its own features.
    """
    if REFERENCE not in systems.classical:
        msg = f"The frozen systems lack the reference {REFERENCE!r}."
        raise ValueError(msg)
    stages: dict[str, Stage] = {}
    metrics: dict[str, dict[str, RankingMetrics]] = {}
    comparisons: dict[str, dict[str, PairedComparison]] = {}
    differences: dict[str, list[FloatArray]] = {}
    ceilings: dict[str, float] = {}
    for target in targets:
        name, qrels = target.dataset.name, target.dataset.qrels
        if name in metrics:
            msg = f"Target dataset {name!r} was supplied twice."
            raise ValueError(msg)
        pools = {
            str(q): [str(d) for d in docs] for q, docs in target.pool.groupby("query_id")["doc_id"]
        }
        ceilings[name] = compute_candidate_oracle_ndcg(
            qrels, complete_rankings(target.dataset.queries, pools)
        )
        runs = _run_systems(target, systems, learned or {})
        ndcg = {system: per_query_ndcg(qrels, run) for system, (_, run) in runs.items()}
        metrics[name] = {system: evaluate_rankings(qrels, run) for system, (_, run) in runs.items()}
        comparisons[name] = {}
        for system, (stage, _) in runs.items():
            stages[system] = stage
            if system == REFERENCE:
                continue
            comparisons[name][system] = paired_significance_test(
                ndcg[REFERENCE], ndcg[system], n_resamples=n_resamples, seed=seed
            )
            differences.setdefault(system, []).append(
                np.array([ndcg[system][q] - ndcg[REFERENCE][q] for q in ndcg[REFERENCE]])
            )
    if not metrics:
        msg = "Zero-shot evaluation needs at least one target dataset."
        raise ValueError(msg)

    adjusted = holm_bonferroni(
        {f"{d}/{s}": c.p_value for d, by in comparisons.items() for s, c in by.items()}
    )
    dataset_reports = tuple(
        DatasetReport(
            dataset=name,
            num_queries=by_system[REFERENCE].num_queries,
            candidate_oracle_ndcg=ceilings[name],
            teacher_ndcg=by_system["teacher"].ndcg_at_10,
            systems=tuple(
                SystemResult(
                    system=system,
                    stage=stages[system],
                    metrics=result,
                    comparison=comparisons[name].get(system),
                    p_holm=adjusted.get(f"{name}/{system}"),
                )
                for system, result in by_system.items()
            ),
        )
        for name, by_system in metrics.items()
    )

    macro_tests = {
        system: macro_significance_test(diffs, n_resamples, seed)
        for system, diffs in differences.items()
    }
    macro_adjusted = holm_bonferroni({s: c.p_value for s, c in macro_tests.items()})

    def average(system: str, field: str) -> float:
        return float(np.mean([getattr(by[system], field) for by in metrics.values()]))

    macro_ndcg = {system: average(system, "ndcg_at_10") for system in stages}

    def lightgbm_capture(system: str) -> float | None:
        if stages[system] != "rerank":
            return None
        suffix = "_hybrid" if system.endswith("hybrid") else ""
        names = [f"lightgbm_regressor{suffix}", f"lightgbm_lambdarank{suffix}"]
        available = [macro_ndcg[n] for n in names if n in macro_ndcg]
        if not available:
            return None
        return capture_ratio(macro_ndcg[system], macro_ndcg[REFERENCE], max(available))

    latencies = {
        str(mode): measure_latency_ns(record.compiled(), record.features)
        for mode, record in systems.equations.items()
    }
    bm25 = bm25_equation(BM25Params(**systems.classical[REFERENCE].spec.params))
    latencies[REFERENCE] = measure_latency_ns(bm25, CORE_FEATURES)
    return EvaluationReport(
        systems_sha256=systems.digest,
        reference=REFERENCE,
        datasets=dataset_reports,
        macro=tuple(
            MacroResult(
                system=system,
                stage=stage,
                ndcg_at_10=macro_ndcg[system],
                mrr_at_10=average(system, "mrr_at_10"),
                recall_at_100=average(system, "recall_at_100"),
                comparison=macro_tests.get(system),
                p_holm=macro_adjusted.get(system),
                lightgbm_capture=lightgbm_capture(system),
                latency_ns=latencies.get(system),
            )
            for system, stage in stages.items()
        ),
        macro_candidate_oracle_ndcg=float(np.mean(list(ceilings.values()))),
        macro_teacher_ndcg=macro_ndcg["teacher"],
    )


def bm25_equation(params: BM25Params) -> CompiledEquation:
    """Return BM25 as a per-term equation over the BM26-Core inputs."""
    text = f"idf * tf / (tf + {params.k1!r} * ({1.0 - params.b!r} + {params.b!r} * dl_ratio))"
    return compile_equation(parse_equation(text, CORE_FEATURES), CORE_FEATURES)


def report_markdown(report: EvaluationReport) -> str:
    """Render the macro table and the per-dataset tables as Markdown."""
    lines = [
        f"Frozen systems: `{report.systems_sha256[:16]}`. Reference: `{report.reference}`.",
        "",
        "## Macro average",
        "",
        "| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) "
        "| LightGBM capture | ns/posting |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]

    def number(value: float | None, spec: str) -> str:
        return "-" if value is None else format(value, spec)

    def difference(c: PairedComparison | MacroComparison | None) -> str:
        return "-" if c is None else f"{c.delta:+.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}]"

    lines += [
        f"| {m.system} | {m.stage} | {m.ndcg_at_10:.4f} | {m.mrr_at_10:.4f} "
        f"| {m.recall_at_100:.4f} | {difference(m.comparison)} | {number(m.p_holm, '.4f')} "
        f"| {number(m.lightgbm_capture, '.2f')} | {number(m.latency_ns, '.2f')} |"
        for m in sorted(report.macro, key=lambda m: -m.ndcg_at_10)
    ]
    lines += ["", f"Candidate oracle NDCG@10: {report.macro_candidate_oracle_ndcg:.4f}", ""]
    for d in report.datasets:
        lines += [
            f"## {d.dataset} ({d.num_queries} queries, oracle {d.candidate_oracle_ndcg:.4f})",
            "",
            "| System | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) | W/T/L |",
            "|---|---:|---:|---:|---|---:|---|",
        ]
        for s in sorted(d.systems, key=lambda s: -s.metrics.ndcg_at_10):
            c = s.comparison
            outcome = "-" if c is None else f"{c.wins}/{c.ties}/{c.losses}"
            lines.append(
                f"| {s.system} | {s.metrics.ndcg_at_10:.4f} | {s.metrics.mrr_at_10:.4f} "
                f"| {s.metrics.recall_at_100:.4f} | {difference(c)} "
                f"| {number(s.p_holm, '.4f')} | {outcome} |"
            )
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------------------ figures

_BLUE, _ORANGE = "#257de0", "#f47230"
_INK, _MUTED, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(axes: Any, *, grid: Literal["x", "y"]) -> None:  # noqa: ANN401
    axes.set_axisbelow(True)
    axes.grid(axis=grid, color=_GRID, linewidth=0.8)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(_AXIS)
    axes.tick_params(colors=_MUTED, labelsize=9, length=0)


def _save(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(figure)
    figure.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")


def plot_saturation_fingerprint(
    record: EquationRecord,
    path: Path,
    *,
    bm25: BM25Params | None = None,
    mean_tfs: Sequence[float] = (1, 2, 5, 10),
    idf: float = 5.0,
) -> None:
    """Plot term contribution against tf for BM25 and BM26, one panel per mean tf (mu)."""
    if not is_term_mode(record.mode):
        msg = "Only per-term equations have a saturation curve."
        raise ValueError(msg)
    tf = np.linspace(1.0, 30.0, 200)

    def curve(equation: CompiledEquation, features: Sequence[str], mu: float) -> FloatArray:
        # tf_pos = tf describes a term whose occurrences all open the document.
        columns = {
            "tf": tf,
            "tf_pos": tf,
            "idf": np.full_like(tf, idf),
            "dl_ratio": np.ones_like(tf),
            "burst": np.full_like(tf, np.log(mu)),
        }
        return np.broadcast_to(equation(*(columns[name] for name in features)), tf.shape)

    reference = bm25_equation(bm25 or BM25Params())
    curves = [
        ("BM25", _BLUE, [curve(reference, CORE_FEATURES, mu) for mu in mean_tfs]),
        (
            record.mode.upper().replace("_", "-"),
            _ORANGE,
            [curve(record.compiled(), record.features, mu) for mu in mean_tfs],
        ),
    ]
    figure = Figure(figsize=(2.9 * len(mean_tfs), 3.2), layout="constrained")
    panels = figure.subplots(1, len(mean_tfs), sharey=True, squeeze=False)[0]
    for label, color, values in curves:
        # Score scale carries no meaning, so each function is relative to its own peak.
        peak = max(float(v.max()) for v in values)
        for axes, v in zip(panels, values, strict=True):
            axes.plot(tf, v / peak, color=color, linewidth=2, label=label)
    for axes, mu in zip(panels, mean_tfs, strict=True):
        _style(axes, grid="y")
        axes.set_title(f"mean tf = {mu:g}", fontsize=10, color=_INK, loc="left")
        axes.set_xlabel("term frequency", fontsize=9, color=_MUTED)
        axes.set_ylim(0, 1.05)
        axes.set_xlim(0, 30)
    panels[0].set_ylabel("share of peak contribution", fontsize=9, color=_MUTED)
    panels[0].legend(frameon=False, fontsize=9, labelcolor=_INK, loc="lower right")
    figure.suptitle(
        "How each function credits repeated terms", fontsize=12, color=_INK, x=0.01, ha="left"
    )
    _save(figure, path)


def plot_forest(report: EvaluationReport, path: Path, systems: Sequence[str] | None = None) -> None:
    """Plot NDCG@10 differences from tuned BM25 with 95% confidence intervals."""
    names = [m.system for m in sorted(report.macro, key=lambda m: m.ndcg_at_10)]
    names = [n for n in names if n != report.reference and (systems is None or n in systems)]
    if not names:
        msg = "No system to plot."
        raise ValueError(msg)
    macro = {m.system: m for m in report.macro}
    panels: list[tuple[str, dict[str, SystemResult] | dict[str, MacroResult]]] = [
        (d.dataset, {s.system: s for s in d.systems}) for d in report.datasets
    ]
    panels.append(("macro average", macro))
    figure = Figure(figsize=(1.6 + 2.9 * len(panels), 1.5 + 0.3 * len(names)), layout="constrained")
    all_axes = figure.subplots(1, len(panels), sharey=True, squeeze=False)[0]
    for axes, (title, results) in zip(all_axes, panels, strict=True):
        _style(axes, grid="x")
        axes.axvline(0.0, color=_INK, linewidth=1)
        for y, name in enumerate(names):
            result = results[name]
            c = result.comparison
            if c is None:
                continue
            significant = result.p_holm is not None and result.p_holm < 0.05
            axes.plot([c.ci_low, c.ci_high], [y, y], color=_BLUE, linewidth=2, zorder=2)
            axes.plot(
                c.delta,
                y,
                marker="o",
                markersize=8,
                color=_BLUE,
                markerfacecolor=_BLUE if significant else "white",
                markeredgewidth=1.8,
                zorder=3,
            )
            if isinstance(c, PairedComparison):
                axes.annotate(
                    f"{c.wins}/{c.ties}/{c.losses}",
                    (1.02, y),
                    xycoords=("axes fraction", "data"),
                    va="center",
                    fontsize=7,
                    color=_MUTED,
                )
        axes.set_title(title, fontsize=10, color=_INK, loc="left")
        axes.set_xlabel("NDCG@10 difference", fontsize=9, color=_MUTED)
    all_axes[0].set_yticks(range(len(names)), names)
    all_axes[0].tick_params(axis="y", labelcolor=_INK)
    figure.suptitle(
        f"Zero-shot difference from {report.reference}\n"
        "95% bootstrap CI; filled: Holm-adjusted p < 0.05; right margin: wins/ties/losses",
        fontsize=11,
        color=_INK,
        x=0.01,
        ha="left",
    )
    _save(figure, path)


def plot_complexity_frontier(
    results: Sequence[EvolutionResult],
    path: Path,
    reference_ndcg: Mapping[ExperimentMode, float] | None = None,
) -> None:
    """Plot source-selection NDCG@10 against complexity, one panel per mode."""
    if not results:
        msg = "No evolution result to plot."
        raise ValueError(msg)
    columns = min(3, len(results))
    rows = -(-len(results) // columns)
    figure = Figure(figsize=(3.8 * columns, 3.1 * rows + 0.5), layout="constrained")
    grid = figure.subplots(rows, columns, squeeze=False).ravel()
    for axes in grid[len(results) :]:
        axes.set_visible(False)
    for axes, result in zip(grid, results, strict=False):
        _style(axes, grid="y")
        points = sorted((r.complexity, r.macro_ndcg) for r in result.finalists)
        x, y = (np.array(values, dtype=np.float64) for values in zip(*points, strict=True))
        best = np.maximum.accumulate(y)
        axes.step(x, best, where="post", color=_BLUE, linewidth=2, label="frontier", zorder=2)
        axes.scatter(x, y, s=42, color=_BLUE, edgecolor="white", linewidth=1.2, zorder=3)
        chosen = result.selected
        axes.scatter(
            [chosen.complexity],
            [chosen.macro_ndcg],
            s=80,
            color=_ORANGE,
            edgecolor="white",
            linewidth=1.5,
            label="selected",
            zorder=4,
        )
        if reference_ndcg is not None and result.mode in reference_ndcg:
            axes.axhline(
                reference_ndcg[result.mode],
                color=_MUTED,
                linewidth=1.2,
                linestyle=(0, (4, 3)),
                label="BM25",
            )
        axes.margins(x=0.08, y=0.15)
        axes.set_title(result.mode, fontsize=10, color=_INK, loc="left")
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.set_xlabel("expression complexity", fontsize=9, color=_MUTED)
    grid[0].set_ylabel("macro NDCG@10 (source selection)", fontsize=9, color=_MUTED)
    grid[0].legend(frameon=False, fontsize=8, labelcolor=_INK, loc="best")
    figure.suptitle("What each added symbol buys", fontsize=12, color=_INK, x=0.01, ha="left")
    _save(figure, path)
