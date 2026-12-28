"""Command-line interface: each command runs one phase of the pipeline."""

from __future__ import annotations

import logging
from collections.abc import Mapping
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
from bm26.pipeline import ALL_MODES, Pipeline
from bm26.teacher import SaturationAudit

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
