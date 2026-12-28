"""Locked evaluation, figures, and the CLI, end to end on synthetic collections."""

import json
from functools import partial
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pytest
from typer.testing import CliRunner

from bm26 import cli
from bm26.config import BM25Params, ExperimentMode, PipelineConfig, TeacherBackend
from bm26.evaluate import (
    bm25_equation,
    capture_ratio,
    load_frozen_systems,
    macro_significance_test,
    measure_latency_ns,
    report_markdown,
)
from bm26.index import InvertedIndex
from bm26.pipeline import Pipeline, split_dev_queries
from conftest import OverlapTeacher

ROOT = Path(__file__).parents[1]
MODES: tuple[ExperimentMode, ...] = ("bm26_core", "bm26_pos", "bm26_plus", "bm26_hybrid")

# --------------------------------------------------------------------------- statistics


def test_macro_test_weights_datasets_equally() -> None:
    few, many = np.array([0.4, 0.2]), np.zeros(1000)
    result = macro_significance_test([few, many], n_resamples=500)
    assert result.delta == pytest.approx(0.15)
    assert result.ci_low <= result.delta <= result.ci_high


def test_macro_test_detects_consistent_gains_only() -> None:
    rng = np.random.default_rng(0)
    gains = [rng.normal(0.05, 0.05, 60), rng.normal(0.05, 0.05, 40)]
    noise = [rng.normal(0.0, 0.05, 60) for _ in range(2)]
    strong = macro_significance_test(gains, n_resamples=999)
    assert strong.p_value == pytest.approx(0.001)
    assert strong.ci_low > 0
    assert macro_significance_test(noise, n_resamples=999).p_value > 0.05
    with pytest.raises(ValueError, match="paired query"):
        macro_significance_test([])


def test_capture_ratio() -> None:
    assert capture_ratio(0.477, 0.450, 0.485) == pytest.approx(27 / 35)
    assert capture_ratio(0.44, 0.45, 0.46) == pytest.approx(-1.0)
    assert capture_ratio(0.5, 0.45, 0.45) is None


def test_bm25_equation_and_latency() -> None:
    equation = bm25_equation(BM25Params(k1=1.5, b=0.4))
    assert equation(3.0, 2.0, 1.2, 0.7) == pytest.approx(2 * 3 / (3 + 1.5 * (0.6 + 0.4 * 1.2)))
    features = ("tf", "idf", "dl_ratio", "burst")
    assert measure_latency_ns(equation, features, n_rows=1000, repeats=3) > 0.0


def test_dev_split_is_disjoint_and_deterministic() -> None:
    names = [f"q{i}" for i in range(11)]
    polish, select = split_dev_queries(names, 1)
    assert sorted(polish + select) == sorted(names)
    assert (len(polish), len(select)) == (5, 6)
    assert split_dev_queries(names[::-1], 1) == (polish, select)
    with pytest.raises(ValueError, match="two dev queries"):
        split_dev_queries(["q"], 1)


# ----------------------------------------------------------------------------- pipeline


@pytest.fixture
def pipeline(pipeline_config: PipelineConfig, pipeline_options: dict[str, Any]) -> Pipeline:
    return Pipeline(pipeline_config, **pipeline_options)


def test_phases_require_their_predecessors(pipeline: Pipeline) -> None:
    with pytest.raises(FileNotFoundError, match="bm26 prepare"):
        pipeline.baselines()
    with pytest.raises(FileNotFoundError, match="bm26 baselines"):
        pipeline.evolve()
    with pytest.raises(FileNotFoundError, match="bm26 evolve"):
        pipeline.evaluate()


def test_full_pipeline(pipeline: Pipeline, pipeline_options: dict[str, Any]) -> None:
    pipeline.prepare()
    pipeline.baselines()
    pipeline.evolve(MODES)
    report = pipeline.evaluate(n_resamples=200)
    root = pipeline.root

    assert [d.dataset for d in report.datasets] == ["scifact", "arguana"]
    macro = {m.system: m for m in report.macro}
    assert set(MODES) <= set(macro)
    assert {"dfr_lgd", "bm26_star", "expert_manual", "linear_hybrid", "teacher"} <= set(macro)
    assert {"ridge", "pairwise_logistic", "lightgbm_lambdarank_hybrid"} <= set(macro)
    assert macro["bm25_tuned"].comparison is None

    for dataset in report.datasets:
        for system in dataset.systems:
            if system.stage != "retrieval":
                # No reranker can beat the ideal ordering of its own candidates.
                assert system.metrics.ndcg_at_10 <= dataset.candidate_oracle_ndcg + 1e-9
            if system.comparison is not None:
                assert system.p_holm is not None
                assert system.p_holm >= system.comparison.p_value
    for mode in MODES:
        result = macro[mode]
        by_dataset = [
            s.metrics.ndcg_at_10 for d in report.datasets for s in d.systems if s.system == mode
        ]
        assert result.ndcg_at_10 == pytest.approx(np.mean(by_dataset))
        assert result.latency_ns is not None
    assert macro["bm26_core"].lightgbm_capture is None

    assert "| bm26_core | retrieval |" in report_markdown(report)
    for name in ("forest", "frontier", "fingerprint_bm26_core", "fingerprint_bm26_pos"):
        assert (root / "figures" / f"{name}.png").read_bytes().startswith(b"\x89PNG")

    certificates = pipeline.export()
    assert set(certificates) == {"bm26_core", "bm26_pos"}
    assert certificates["bm26_core"].certified
    exported = {p.name for p in (root / "exports" / "bm26_core").iterdir()}
    assert exported == {
        "certificate.json",
        "bm26.py",
        "BM26Similarity.java",
        "bm26_fts5.c",
        "bm26.rs",
    }

    # A fresh process reproduces the same report from the artifacts, without a teacher.
    def no_teacher(_config: object) -> Any:
        raise AssertionError("the cache should have been used")

    options = {**pipeline_options, "teacher_factory": no_teacher}
    again = Pipeline(pipeline.config, **options)
    again.prepare()
    repeated = again.evaluate(n_resamples=200)
    assert repeated.datasets == report.datasets


def test_targets_are_never_loaded_before_evaluation(
    pipeline_config: PipelineConfig, pipeline_options: dict[str, Any]
) -> None:
    Pipeline(pipeline_config, **pipeline_options).prepare()
    load = pipeline_options["load_dataset"]

    source_names = {
        s.name for s in (*pipeline_config.train_datasets, *pipeline_config.dev_datasets)
    }

    def guarded(spec: Any, **kwargs: Any) -> Any:
        assert spec.name in source_names, "target data leaked into development"
        return load(spec, **kwargs)

    source_only = Pipeline(pipeline_config, **{**pipeline_options, "load_dataset": guarded})
    source_only.baselines()
    source_only.evolve(("bm26_core",))


def test_tampering_with_locked_systems_is_detected(pipeline: Pipeline) -> None:
    pipeline.prepare()
    pipeline.baselines()
    pipeline.evolve(("bm26_core",))
    systems = load_frozen_systems(pipeline.frozen_path)
    assert set(systems.equations) == {"bm26_core"}
    payload = json.loads(pipeline.frozen_path.read_text())
    payload["systems"]["equations"]["bm26_core"]["expression"] = "idf*tf"
    pipeline.frozen_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="modified after it was locked"):
        pipeline.evaluate()


def test_stale_pools_are_rejected(
    pipeline_config: PipelineConfig, pipeline_options: dict[str, Any]
) -> None:
    Pipeline(pipeline_config, **pipeline_options).prepare()
    changed = pipeline_config.model_copy(update={"bm25": BM25Params(k1=2.0)})
    with pytest.raises(ValueError, match="bm25"):
        Pipeline(changed, **pipeline_options).prepare()


def test_audit_compares_backends(
    pipeline_config: PipelineConfig, pipeline_options: dict[str, Any]
) -> None:
    first = Pipeline(pipeline_config, **pipeline_options).audit(20)
    assert first.parity == {}
    assert first.saturation.num_pairs == 20

    class OtherBackend(OverlapTeacher):
        backend: TeacherBackend = "vllm"

    options = {**pipeline_options, "teacher_factory": OtherBackend}
    second = Pipeline(pipeline_config, **options).audit(20)
    assert second.parity["transformers"].max_abs_logit_difference == 0.0
    assert second.parity["transformers"].pairwise_disagreement == 0.0


# ---------------------------------------------------------------------------------- CLI


def test_cli_runs_every_phase(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pipeline_config: PipelineConfig,
    pipeline_options: dict[str, Any],
) -> None:
    monkeypatch.setattr(cli, "Pipeline", partial(Pipeline, **pipeline_options))
    path = tmp_path / "config.json"
    path.write_text(pipeline_config.model_dump_json())
    base = ["--config", str(path), "--artifacts-dir", str(tmp_path / "cli")]
    for command in (
        ["prepare"],
        ["audit", "--pairs", "10"],
        ["baselines"],
        ["evolve", "--mode", "bm26_core"],
        ["evaluate", "--resamples", "50"],
        ["export"],
    ):
        result = CliRunner().invoke(cli.app, [*base, *command])
        assert result.exit_code == 0, result.output
    assert (tmp_path / "cli" / "report.md").exists()
    assert (tmp_path / "cli" / "exports" / "bm26_core" / "bm26.rs").exists()


def test_cli_exports_a_given_equation() -> None:
    run = partial(CliRunner().invoke, cli.app)
    good = run(["export", "-e", "idf * sat(tf)", "-l", "c"])
    assert good.exit_code == 0
    assert "double bm26_term(" in good.output
    assert run(["export", "-e", "idf / tf"]).exit_code != 0
    assert run(["export", "-e", "idf * sat(tf)", "-l", "cobol"]).exit_code != 0
    assert run(["evolve", "--mode", "bm99"]).exit_code != 0


def test_cli_options_override_the_config_file() -> None:
    base = PipelineConfig().model_dump()
    merged = cli._merge(base, {"teacher": {"backend": "vllm", "model_name": None}, "seed": None})
    config = PipelineConfig.model_validate(merged)
    assert config.teacher.backend == "vllm"
    assert config.teacher.model_name == "Qwen/Qwen3-Reranker-4B"


# ----------------------------------------------------------------------------- notebook


def test_notebook_is_valid_and_its_python_cells_compile() -> None:
    notebook: Any = nbformat.read(  # type: ignore[no-untyped-call]
        ROOT / "notebooks" / "bm26_colab.ipynb", as_version=4
    )
    nbformat.validate(notebook)
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    assert code
    for source in code:
        plain = "\n".join(
            "pass" if line.lstrip().startswith(("!", "%")) else line for line in source.split("\n")
        )
        compile(plain, "<cell>", "exec")
    commands = "\n".join(code)
    for phase in ("prepare", "baselines", "evolve", "evaluate", "export", "audit"):
        assert f'"{phase}"' in commands


def test_synthetic_index_is_large_enough(pipeline_options: dict[str, Any]) -> None:
    dataset = pipeline_options["load_dataset"](PipelineConfig().eval_datasets[0])
    assert InvertedIndex(dataset.corpus).num_docs > PipelineConfig().top_k_candidates // 2
