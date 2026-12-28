"""Command-line interface: each command runs one phase of the pipeline."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from bm26.certificate import certify_term_equation
from bm26.config import CORE_FEATURES, ExperimentMode, PipelineConfig, TeacherBackendChoice
from bm26.evaluate import EvaluationReport
from bm26.export import LANGUAGES, export_kernel
from bm26.graphattn import GraphAttnReport, graphattn_root, run_graphattn_ablation
from bm26.micro_v3 import MicroSize
from bm26.pipeline import ALL_MODES, Pipeline
from bm26.static_v3 import POOLS
from bm26.teacher import SaturationAudit
from bm26.v2_astra import (
    AstraReport,
    AstraSelection,
    astra_root,
    evaluate_astra,
    select_astra,
)
from bm26.v2_pipeline import (
    V2_MODES,
    CoreReport,
    FeatureSettings,
    V2Config,
    V2GroupResult,
    V2Pipeline,
)
from bm26.v3_pipeline import (
    MICRO_MODES,
    MICRO_SIZES,
    MicroSelection,
    NanoSelection,
    PoolComparison,
    TargetGroup,
    V3Config,
    V3Pipeline,
    V3Report,
)

app = typer.Typer(
    name="bm26",
    help="Distill neural rerankers into one-line lexical ranking equations.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
console = Console()

ModeOption = Annotated[
    list[str] | None,
    typer.Option("--mode", "-m", help=f"Mode to evolve; repeatable. One of {list(ALL_MODES)}."),
]


def _merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Overlay nested settings, ignoring options that were not given."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping):
            merged[key] = _merge(merged.get(key, {}), value)
        elif value is not None:
            merged[key] = value
    return merged


def _parse_modes(values: list[str] | None) -> tuple[ExperimentMode, ...]:
    if not values:
        return ALL_MODES
    unknown = sorted(set(values) - set(ALL_MODES))
    if unknown:
        msg = f"Unknown mode {unknown}; choose from {list(ALL_MODES)}."
        raise typer.BadParameter(msg)
    return tuple(cast(ExperimentMode, value) for value in dict.fromkeys(values))


@app.callback()
def configure(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="PipelineConfig JSON."),
    ] = None,
    artifacts_dir: Annotated[
        Path | None, typer.Option(help="Where pools, equations, and reports are stored.")
    ] = None,
    teacher_model: Annotated[str | None, typer.Option(help="Reranker to distill.")] = None,
    teacher_backend: Annotated[
        str | None, typer.Option(help="auto, vllm, transformers, or cross_encoder.")
    ] = None,
    max_queries: Annotated[
        int | None, typer.Option(help="Random query sample per dataset split.")
    ] = None,
    niterations: Annotated[int | None, typer.Option(help="PySR iterations per search.")] = None,
) -> None:
    """Load the configuration; options override the values of the JSON file."""
    logging.basicConfig(
        level=logging.INFO, format="%(message)s", handlers=[RichHandler(console=console)]
    )
    base = (
        PipelineConfig()
        if config is None
        else PipelineConfig.model_validate_json(config.read_text())
    )
    overrides = {
        "artifacts_dir": artifacts_dir,
        "max_queries_per_dataset": max_queries,
        "teacher": {
            "model_name": teacher_model,
            "backend": cast(TeacherBackendChoice | None, teacher_backend),
        },
        "pysr": {"niterations": niterations},
    }
    ctx.obj = PipelineConfig.model_validate(_merge(base.model_dump(), overrides))


def _pipeline(ctx: typer.Context) -> Pipeline:
    return Pipeline(cast(PipelineConfig, ctx.obj))


def _print_saturation(audits: Mapping[str, SaturationAudit]) -> None:
    table = Table("Pool", "Pairs", "Clipped", "Tied", "Logit range", title="Teacher saturation")
    for name, audit in audits.items():
        table.add_row(
            name,
            str(audit.num_pairs),
            f"{audit.fraction_clipped:.2%}",
            f"{audit.fraction_tied:.2%}",
            f"[{audit.min_logit:.2f}, {audit.max_logit:.2f}]",
            style="yellow" if audit.fraction_clipped > 0.01 else None,
        )
    console.print(table, markup=False)


def _print_report(report: EvaluationReport) -> None:
    table = Table(
        "System",
        "Stage",
        "NDCG@10",
        "MRR@10",
        "Recall@100",
        "Delta [95% CI]",
        "p (Holm)",
        title="Zero-shot macro average",
    )
    for m in sorted(report.macro, key=lambda m: -m.ndcg_at_10):
        c = m.comparison
        table.add_row(
            m.system,
            m.stage,
            f"{m.ndcg_at_10:.4f}",
            f"{m.mrr_at_10:.4f}",
            f"{m.recall_at_100:.4f}",
            "reference" if c is None else f"{c.delta:+.4f} ({c.ci_low:+.4f}, {c.ci_high:+.4f})",
            "-" if m.p_holm is None else f"{m.p_holm:.4f}",
            style="bold" if m.system.startswith("bm26") else None,
        )
    console.print(table)
    console.print(f"Candidate oracle NDCG@10: {report.macro_candidate_oracle_ndcg:.4f}")


@app.command()
def audit(
    ctx: typer.Context,
    pairs: Annotated[int, typer.Option(min=2, help="Source pairs to score.")] = 64,
) -> None:
    """Check teacher saturation, and parity with backends audited earlier."""
    result = _pipeline(ctx).audit(pairs)
    _print_saturation({result.backend: result.saturation})
    for other, parity in result.parity.items():
        difference = parity.max_abs_logit_difference
        console.print(
            f"{result.backend} vs {other}: Spearman {parity.spearman:.4f}, "
            f"pairwise disagreement {parity.pairwise_disagreement:.2%}, max |logit difference| "
            f"{'n/a' if difference is None else f'{difference:.3f}'}"
        )


@app.command()
def prepare(ctx: typer.Context) -> None:
    """Build candidate pools and score them with the teacher (cached as Parquet)."""
    _print_saturation(_pipeline(ctx).prepare())


@app.command()
def baselines(ctx: typer.Context) -> None:
    """Tune classical and linear baselines on the source dev splits."""
    result = _pipeline(ctx).baselines()
    table = Table("System", "Parameters", "Macro NDCG@10", title="Source-dev tuning")
    for ranker in result.classical.values():
        table.add_row(ranker.name, str(ranker.spec.params), f"{ranker.macro_ndcg:.4f}")
    for linear in result.linear:
        table.add_row(linear.name, str(linear.weights), f"{linear.macro_ndcg:.4f}")
    console.print(table)


@app.command()
def evolve(ctx: typer.Context, mode: ModeOption = None) -> None:
    """Search equations with PySR, polish them, select one per mode, and lock all systems."""
    table = Table("Mode", "Equation", "Complexity", "Macro NDCG@10", title="Selected equations")
    for result in _pipeline(ctx).evolve(_parse_modes(mode)):
        best = result.selected
        table.add_row(best.mode, best.expression, str(best.complexity), f"{best.macro_ndcg:.4f}")
    console.print(table)


@app.command()
def evaluate(
    ctx: typer.Context,
    resamples: Annotated[int, typer.Option(min=1, help="Permutation/bootstrap draws.")] = 10_000,
) -> None:
    """Evaluate the locked systems zero-shot on the unseen target datasets."""
    _print_report(_pipeline(ctx).evaluate(resamples))


@app.command()
def export(
    ctx: typer.Context,
    equation: Annotated[
        str | None,
        typer.Option(
            "--equation", "-e", help="Export this formula of tf, idf, dl_ratio, and burst instead."
        ),
    ] = None,
    language: Annotated[
        str, typer.Option("--language", "-l", help=f"With --equation: one of {list(LANGUAGES)}.")
    ] = "python",
) -> None:
    """Certify equations for WAND pruning and generate Python, Java, C, and Rust kernels."""
    if equation is not None:
        if language not in LANGUAGES:
            msg = f"Unknown language {language!r}; choose from {list(LANGUAGES)}."
            raise typer.BadParameter(msg)
        try:
            certificate = certify_term_equation(equation, CORE_FEATURES)
            source = export_kernel(certificate, language)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        typer.echo(source)
        return
    pipeline = _pipeline(ctx)
    table = Table("Mode", "Certified", "Proven", "Global bound", title="WAND certificates")
    for mode, certificate in pipeline.export().items():
        table.add_row(
            mode,
            str(certificate.certified),
            str(certificate.proven),
            certificate.global_upper_bound or "unbounded in tf; use the block bound",
        )
    console.print(table)
    console.print(f"Wrote {pipeline.root / 'exports'}")


@app.command("run-all")
def run_all(ctx: typer.Context, mode: ModeOption = None) -> None:
    """Run every phase: prepare, baselines, evolve, evaluate, export."""
    _print_report(_pipeline(ctx).run_all(_parse_modes(mode)))


# ---------------------------------------------------------------------------------- v2

v2_app = typer.Typer(help="BM26 v2 phases; the same commands as v2-core, v2-evolve, ...")
app.add_typer(v2_app, name="v2", no_args_is_help=True)

V2ModeOption = Annotated[
    list[str] | None,
    typer.Option("--mode", "-m", help=f"Mode to evolve; repeatable. One of {list(V2_MODES)}."),
]
StaticModelOption = Annotated[
    str | None, typer.Option(help="Model2Vec checkpoint, e.g. minishlab/potion-base-8M.")
]
MicroOption = Annotated[bool, typer.Option(help="Use the 4.4M-parameter cross-encoder.")]
FirstStageOption = Annotated[
    str | None, typer.Option(help="First stage of the candidate union: bm25 or core_b.")
]
DevPoolsOption = Annotated[
    str | None,
    typer.Option(help="cached: teacher-scored dev pools; union: all dev queries."),
]
IterationsOption = Annotated[
    int | None, typer.Option("--niterations", help="PySR iterations per v2 search (80).")
]
EvalQueriesOption = Annotated[
    int | None, typer.Option(help="Query cap per target, for smoke runs only.")
]
ResamplesOption = Annotated[int, typer.Option(min=1, help="Permutation/bootstrap draws.")]


def _v2_pipeline(
    ctx: typer.Context,
    *,
    static_model: str | None = None,
    micro: bool = True,
    first_stage: str | None = None,
    dev_pools: str | None = None,
    niterations: int | None = None,
    max_eval_queries: int | None = None,
) -> V2Pipeline:
    overrides = {
        "features": {"static_model": static_model},
        "first_stage": first_stage,
        "dev_pools": dev_pools,
        "pysr": {"niterations": niterations},
        "max_eval_queries": max_eval_queries,
    }
    base = V2Config() if micro else V2Config(features=FeatureSettings(micro_model=None))
    try:
        v2 = V2Config.model_validate(_merge(base.model_dump(), overrides))
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    return V2Pipeline(cast(PipelineConfig, ctx.obj), v2)


def _parse_v2_modes(values: list[str] | None) -> tuple[ExperimentMode, ...] | None:
    if not values:
        return None
    unknown = sorted(set(values) - set(V2_MODES))
    if unknown:
        msg = f"Unknown mode {unknown}; choose from {list(V2_MODES)}."
        raise typer.BadParameter(msg)
    return tuple(cast(ExperimentMode, value) for value in dict.fromkeys(values))


def _print_core(report: CoreReport) -> None:
    tuning = report.tuning
    table = Table(
        "System", "Parameters", "Macro NDCG@10", "Robust gain", "Worst gain", title="Core v2 on dev"
    )
    bm25 = sum(tuning.bm25_ndcg.values()) / len(tuning.bm25_ndcg)
    table.add_row("bm25", "k=1.2, b=0.75", f"{bm25:.4f}", "-", "-")
    for tuned in (*tuning.ladder, *tuning.systems.values()):
        parameters = tuned.params.model_dump(exclude={"family", "core_a"}, exclude_defaults=False)
        table.add_row(
            # Brackets in ladder names are not markup.
            tuned.name.replace("[", "\\["),
            ", ".join(f"{name}={value:g}" for name, value in parameters.items()),
            f"{tuned.macro_ndcg:.4f}",
            f"{tuned.robust_gain:+.4f}",
            f"{tuned.worst_gain:+.4f}",
        )
    console.print(table)
    for name, bound in report.bounds.items():
        console.print(
            f"{name}: Core-B bounds verified on {bound.num_scores} scores; pruning evaluates "
            f"{bound.evaluated_fraction:.1%} of matches; {tuning.verbose_query_share[name]:.1%} "
            "of dev queries have 16+ terms"
        )


def _print_v2_groups(groups: Sequence[V2GroupResult]) -> None:
    for group in groups:
        table = Table(
            "System",
            "Stage",
            "NDCG@10",
            "Recall@100",
            "Delta [95% CI]",
            "p (Holm)",
            title=f"{group.group.capitalize()}-{len(group.datasets)} macro average",
        )
        for s in sorted(group.systems, key=lambda s: -s.ndcg_at_10):
            c = s.comparison
            table.add_row(
                s.system,
                s.stage,
                f"{s.ndcg_at_10:.4f}",
                f"{s.recall_at_100:.4f}",
                "reference" if c is None else f"{c.delta:+.4f} ({c.ci_low:+.4f}, {c.ci_high:+.4f})",
                "-" if s.p_holm is None else f"{s.p_holm:.4f}",
                style="bold" if s.system.startswith("bm26") else None,
            )
        console.print(table)
        console.print(
            f"Candidate oracle NDCG@10: BM25@50 {group.oracle_bm25_50:.4f}, "
            f"union {group.oracle_union:.4f}"
        )


@app.command("v2-core")
@v2_app.command("core")
def v2_core(ctx: typer.Context) -> None:
    """Tune the v2 first-stage scorers on source dev, and verify their WAND bounds."""
    _print_core(_v2_pipeline(ctx).core())


@app.command("v2-evolve")
@v2_app.command("evolve")
def v2_evolve(
    ctx: typer.Context,
    mode: V2ModeOption = None,
    static_model: StaticModelOption = None,
    micro: MicroOption = True,
    first_stage: FirstStageOption = None,
    dev_pools: DevPoolsOption = None,
    niterations: IterationsOption = None,
) -> None:
    """Enrich the cached teacher pools, evolve the v2 equations, and lock all systems."""
    pipeline = _v2_pipeline(
        ctx,
        static_model=static_model,
        micro=micro,
        first_stage=first_stage,
        dev_pools=dev_pools,
        niterations=niterations,
    )
    table = Table("Mode", "Equation", "Complexity", "Macro NDCG@10", title="Selected equations")
    for result in pipeline.evolve(_parse_v2_modes(mode)):
        best = result.selected
        table.add_row(best.mode, best.expression, str(best.complexity), f"{best.macro_ndcg:.4f}")
    console.print(table)


@app.command("v2-eval")
@v2_app.command("eval")
def v2_eval(
    ctx: typer.Context,
    static_model: StaticModelOption = None,
    micro: MicroOption = True,
    first_stage: FirstStageOption = None,
    max_eval_queries: EvalQueriesOption = None,
    resamples: ResamplesOption = 10_000,
) -> None:
    """Evaluate the locked v2 systems and learned controls on Legacy-5 and Fresh-4."""
    pipeline = _v2_pipeline(
        ctx,
        static_model=static_model,
        micro=micro,
        first_stage=first_stage,
        max_eval_queries=max_eval_queries,
    )
    _print_v2_groups(pipeline.evaluate(resamples).groups)
    console.print(f"Wrote {pipeline.root / 'report_v2.md'}")


@app.command("v2-run")
@v2_app.command("run")
def v2_run(
    ctx: typer.Context,
    mode: V2ModeOption = None,
    static_model: StaticModelOption = None,
    micro: MicroOption = True,
    first_stage: FirstStageOption = None,
    dev_pools: DevPoolsOption = None,
    niterations: IterationsOption = None,
    max_eval_queries: EvalQueriesOption = None,
    resamples: ResamplesOption = 10_000,
) -> None:
    """Run every v2 phase: core, evolve, eval."""
    pipeline = _v2_pipeline(
        ctx,
        static_model=static_model,
        micro=micro,
        first_stage=first_stage,
        dev_pools=dev_pools,
        niterations=niterations,
        max_eval_queries=max_eval_queries,
    )
    _print_v2_groups(pipeline.run(_parse_v2_modes(mode), resamples).groups)
    console.print(f"Wrote {pipeline.root / 'report_v2.md'}")


def _print_astra_selection(selection: AstraSelection) -> None:
    table = Table(
        "Mode",
        "Winner",
        "Equation",
        "Complexity",
        "Macro NDCG@10",
        "v2",
        title="v2.1 on source dev",
    )
    for track in selection.tracks:
        best = track.winner.record
        table.add_row(
            track.mode,
            track.winner.id,
            best.expression,
            str(best.complexity),
            f"{best.macro_ndcg:.4f}",
            f"{track.incumbent.record.macro_ndcg:.4f}",
        )
    console.print(table)


def _print_astra_report(report: AstraReport) -> None:
    _print_v2_groups(report.groups)
    table = Table("Targets", "System", "Baseline", "Delta [95% CI]", "p (Holm)", title="v2.1")
    for test in report.group_head_to_head:
        c = test.comparison
        table.add_row(
            test.scope,
            test.system,
            test.baseline,
            f"{c.delta:+.4f} ({c.ci_low:+.4f}, {c.ci_high:+.4f})",
            f"{test.p_holm:.4f}",
        )
    console.print(table)


@app.command("v2-astra")
@v2_app.command("astra")
def v2_astra(
    ctx: typer.Context,
    run_pysr: Annotated[
        bool, typer.Option("--run-pysr/--no-run-pysr", help="Also run a monotone PySR search.")
    ] = True,
    niterations: Annotated[
        int, typer.Option("--niterations", min=1, help="PySR iterations per search.")
    ] = 80,
    evaluate_targets: Annotated[
        bool,
        typer.Option("--evaluate/--no-evaluate", help="Evaluate the winners on cached targets."),
    ] = True,
    resamples: ResamplesOption = 10_000,
) -> None:
    """Select monotone v2.1 equations on cached source pools, lock them, and evaluate them."""
    pipeline = _v2_pipeline(ctx, dev_pools="union", niterations=niterations)
    _print_astra_selection(select_astra(pipeline, run_pysr=run_pysr))
    if evaluate_targets:
        _print_astra_report(evaluate_astra(pipeline, resamples))
    console.print(f"Wrote {astra_root(pipeline)}")


# ---------------------------------------------------------------------------------- v3

v3_app = typer.Typer(help="BM26 v3 phases; the same commands as v3-pools, v3-nano, ...")
app.add_typer(v3_app, name="v3", no_args_is_help=True)

PoolOption = Annotated[
    str | None,
    typer.Option(help=f"Candidate pool, one of {list(POOLS)}; U3, or the locked one."),
]
ModelsOption = Annotated[
    str | None, typer.Option(help=f"Cross-encoders, comma-separated: {','.join(MICRO_SIZES)}.")
]
RunPySROption = Annotated[
    bool, typer.Option("--run-pysr/--no-run-pysr", help="Also run a monotone PySR search.")
]
V3IterationsOption = Annotated[
    int | None, typer.Option("--niterations", min=1, help="PySR iterations per v3 search (120).")
]


def _v3_pipeline(
    ctx: typer.Context,
    *,
    pool: str | None = None,
    niterations: int | None = None,
    max_length: int | None = None,
    max_eval_queries: int | None = None,
) -> V3Pipeline:
    if pool is not None and pool not in POOLS:
        msg = f"Unknown pool {pool!r}; choose from {list(POOLS)}."
        raise typer.BadParameter(msg)
    overrides = {
        "pool": pool,
        "pysr": {"niterations": niterations},
        "max_length": max_length,
        "max_eval_queries": max_eval_queries,
    }
    try:
        v3 = V3Config.model_validate(_merge(V3Config().model_dump(), overrides))
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    return V3Pipeline(cast(PipelineConfig, ctx.obj), v3)


def _parse_sizes(value: str | None) -> tuple[MicroSize, ...] | None:
    if value is None:
        return None
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = sorted(set(names) - set(MICRO_SIZES))
    if unknown or not names:
        msg = f"Unknown models {unknown}; choose from {list(MICRO_SIZES)}."
        raise typer.BadParameter(msg)
    return tuple(cast(MicroSize, name) for name in dict.fromkeys(names))


def _parse_group(value: str) -> TargetGroup:
    if value not in ("legacy", "fresh", "all"):
        msg = f"Unknown group {value!r}; choose from ['legacy', 'fresh', 'all']."
        raise typer.BadParameter(msg)
    return cast(TargetGroup, value)


def _print_v3_pools(comparison: PoolComparison) -> None:
    table = Table(
        "Pool",
        "Candidates",
        "NDCG@10",
        "Union recall",
        "Oracle NDCG@10",
        "Mean size",
        title="v3 pools on source dev",
    )
    for p in comparison.pools:
        table.add_row(
            p.pool,
            p.description,
            f"{p.macro('ndcg_at_10'):.4f}",
            f"{p.macro('union_recall'):.4f}",
            f"{p.macro('oracle_ndcg_at_10'):.4f}",
            f"{p.macro('mean_candidates'):.1f}",
        )
    console.print(table)


def _print_v3_nano(selection: NanoSelection) -> None:
    table = Table("System", "Macro NDCG@10", "Equation", title="NanoHybrid v3 on source dev")
    for b in selection.baselines:
        table.add_row(b.name, f"{b.macro_ndcg:.4f}", "-")
    best = selection.winner.record
    table.add_row(
        f"bm26_nanohybrid_v3 ({selection.winner_id})",
        f"{best.macro_ndcg:.4f}",
        best.expression,
        style="bold",
    )
    console.print(table)


def _print_v3_micro(selection: MicroSelection) -> None:
    table = Table("System", "Macro NDCG@10", "Equation", title="MicroCross v3 on source dev")
    for track in selection.tracks:
        for b in track.baselines:
            table.add_row(b.name, f"{b.macro_ndcg:.4f}", "-")
        best = track.winner.record
        table.add_row(
            f"{MICRO_MODES[track.size]} ({track.winner_id})",
            f"{best.macro_ndcg:.4f}",
            best.expression,
            style="bold",
        )
    console.print(table)
    for track in selection.tracks:
        depth = "full pool" if track.suggested_k is None else f"K={track.suggested_k}"
        console.print(f"Suggested cascade depth of {track.size}: {depth}")


def _print_v3_report(report: V3Report) -> None:
    _print_v2_groups(report.groups)
    table = Table(
        "Targets",
        "System",
        "Baseline",
        "Delta [95% CI]",
        "p (Holm)",
        "Win/tie/loss",
        title="Fusion against the standalone cross-encoder",
    )
    for t in report.head_to_head:
        c = t.comparison
        table.add_row(
            t.scope,
            t.system,
            t.baseline,
            f"{c.delta:+.4f} ({c.ci_low:+.4f}, {c.ci_high:+.4f})",
            f"{t.p_holm:.4f}",
            f"{t.wins}/{t.ties}/{t.losses}",
            style="bold" if t.family == "primary" else None,
        )
    console.print(table)


@app.command("v3-pools")
@v3_app.command("pools")
def v3_pools(ctx: typer.Context) -> None:
    """Build the dual-static source pools, and compare U1-U5 on source dev."""
    pipeline = _v3_pipeline(ctx)
    _print_v3_pools(pipeline.pools())
    console.print(f"Wrote {pipeline.root / 'pool_comparison.md'}")


@app.command("v3-nano")
@v3_app.command("nano")
def v3_nano(
    ctx: typer.Context,
    pool: PoolOption = None,
    run_pysr: RunPySROption = True,
    niterations: V3IterationsOption = None,
) -> None:
    """Select a monotone NanoHybrid v3 equation on source dev, and lock it."""
    pipeline = _v3_pipeline(ctx, pool=pool, niterations=niterations)
    _print_v3_nano(pipeline.nano(run_pysr=run_pysr))
    console.print(f"Wrote {pipeline.nano_path}")


@app.command("v3-micro")
@v3_app.command("micro")
def v3_micro(
    ctx: typer.Context,
    models: ModelsOption = None,
    pool: PoolOption = None,
    run_pysr: RunPySROption = True,
    niterations: V3IterationsOption = None,
    max_length: Annotated[
        int | None, typer.Option(min=16, help="Token limit of a (query, document) pair (2048).")
    ] = None,
) -> None:
    """Select one monotone MicroCross v3 equation per cross-encoder, and lock all systems."""
    pipeline = _v3_pipeline(ctx, pool=pool, niterations=niterations, max_length=max_length)
    _print_v3_micro(pipeline.micro(_parse_sizes(models) or MICRO_SIZES, run_pysr=run_pysr))
    console.print(f"Wrote {pipeline.frozen_path}")


@app.command("v3-eval")
@v3_app.command("eval")
def v3_eval(
    ctx: typer.Context,
    group: Annotated[str, typer.Option(help="Targets to read: legacy, fresh, or all.")] = "legacy",
    models: ModelsOption = None,
    pool: PoolOption = None,
    cascade_k: Annotated[
        int | None,
        typer.Option(min=1, help="Score only NanoHybrid's top K; default: every candidate."),
    ] = None,
    max_eval_queries: EvalQueriesOption = None,
    resamples: ResamplesOption = 10_000,
) -> None:
    """Evaluate the locked v3 systems on one group of targets."""
    targets, sizes = _parse_group(group), _parse_sizes(models)
    pipeline = _v3_pipeline(ctx, pool=pool, max_eval_queries=max_eval_queries)
    report = pipeline.evaluate(targets, sizes=sizes, cascade_k=cascade_k, n_resamples=resamples)
    _print_v3_report(report)
    console.print(f"Wrote {pipeline.root / f'report_v3_{targets}.md'}")


def _print_graphattn(report: GraphAttnReport) -> None:
    table = Table(
        "ID",
        "Macro NDCG@10",
        "Delta [95% CI]",
        "ms/query",
        "Equation",
        title=f"GraphAttn on source dev, top {report.top_k}",
    )
    for s in report.systems:
        c = s.comparison
        table.add_row(
            s.id,
            f"{s.record.macro_ndcg:.4f}",
            f"{c.delta:+.4f} ({c.ci_low:+.4f}, {c.ci_high:+.4f})",
            f"{s.feature_ms:.2f}",
            s.record.expression,
            style="bold" if s.id == report.gate.challenger_id else None,
        )
    console.print(table)
    gate = Table("Criterion", "Required", "Observed", "Passed", title="Promotion gate")
    for criterion in report.gate.criteria:
        gate.add_row(
            criterion.name,
            criterion.required,
            "n/a" if criterion.observed is None else f"{criterion.observed:+.4f}",
            "yes" if criterion.passed else "no",
        )
    console.print(gate)
    verdict = "promoted" if report.promoted else "not promoted"
    console.print(f"{report.gate.challenger_id}: {verdict}")


@app.command("v3-graphattn")
@v3_app.command("graphattn")
def v3_graphattn(
    ctx: typer.Context,
    top_k: Annotated[
        int, typer.Option(min=10, help="Rerank this many candidates of NanoHybrid v3.")
    ] = 32,
    run_pysr: RunPySROption = False,
    distill: Annotated[
        bool,
        typer.Option("--distill/--no-distill", help="Also fit the low-rank kernel of A6."),
    ] = True,
    resamples: Annotated[int, typer.Option(min=1, help="Paired bootstrap draws.")] = 20_000,
) -> None:
    """Run the GraphAttn ablation and promotion gate on the cached source pools."""
    pipeline = _v3_pipeline(ctx)
    report = run_graphattn_ablation(
        pipeline, top_k=top_k, run_pysr=run_pysr, distill=distill, n_resamples=resamples
    )
    _print_graphattn(report)
    console.print(f"Wrote {graphattn_root(pipeline) / 'report_graphattn.md'}")
