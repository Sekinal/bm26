"""BM26 v2.1: monotone grammar and certificate, template polishing, and selection."""

import json
import os
import re
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sympy as sp
from numpy.typing import NDArray
from pydantic import ValidationError
from typer.testing import CliRunner

from bm26 import cli
from bm26.config import (
    MICROCROSS_V2_FEATURES,
    DatasetSplitSpec,
    ExperimentMode,
    PairwiseLoss,
    PipelineConfig,
    PolishConfig,
    PySRConfig,
    feature_columns_for_mode,
)
from bm26.datasets import Document
from bm26.evolve import (
    DistillationData,
    NoValidEquationError,
    RankingPairs,
    RawEquation,
    TrainingPool,
    evolve_equations,
    instantiate_template,
    is_valid_equation,
    polish_template,
    pysr_options,
)
from bm26.grammar import (
    MONOTONE_NUMPY,
    MONOTONE_V2_OPERATORS,
    NONNEGATIVE_V2,
    SIGNED_V2_FEATURES,
    CompiledEquation,
    certify_monotone,
    compile_equation,
    equation_string,
    expression_complexity,
    parse_equation,
)
from bm26.index import InvertedIndex
from bm26.pipeline import Pipeline
from bm26.search_worker import run_isolated_search
from bm26.v2_astra import (
    ASTRA_TEMPLATES,
    AstraParameter,
    AstraTemplate,
    astra_root,
    bm25_rankings,
    evaluate_astra,
    load_selection,
    select_astra,
    selection_path,
    source_diagnostics,
)
from bm26.v2_pipeline import V2Config, V2Pipeline
from test_v2 import SMALL_GRIDS, OverlapMicro, tiny_static_factory, v2_search

FloatArray = NDArray[np.float64]
FEATURES = MICROCROSS_V2_FEATURES
MANIFEST = Path(__file__).parents[1] / "docs" / "astra_llm_pysr.md"
ALL_TEMPLATES = [
    pytest.param(mode, template, id=template.id)
    for mode, templates in ASTRA_TEMPLATES.items()
    for template in templates
]


def certified(text: str) -> bool:
    return certify_monotone(parse_equation(text, FEATURES))


# ----------------------------------------------------------------------------- grammar


def test_monotone_operators_are_stable_on_extreme_inputs() -> None:
    x = np.array([-1e6, -500.0, -30.0, -1.0, 0.0, 1.0, 30.0, 500.0, 1e6])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        values = {name: function(x) for name, function in MONOTONE_NUMPY.items()}
    assert set(values) == set(MONOTONE_V2_OPERATORS)
    for name, y in values.items():
        assert np.all(np.isfinite(y)), name
        assert np.all(np.diff(y) >= 0.0), name
        assert np.all(y >= 0.0), name
    middle = slice(3, 6)
    np.testing.assert_allclose(values["sigmoid"][middle], 1.0 / (1.0 + np.exp(-x[middle])))
    np.testing.assert_allclose(values["softplus"][middle], np.log1p(np.exp(x[middle])))
    # The tails keep their precision rather than collapsing to 0.
    assert values["sigmoid"][1] == pytest.approx(np.exp(-500.0), rel=1e-9)
    assert values["softplus"][1] == pytest.approx(np.exp(-500.0), rel=1e-9)
    assert values["sigmoid"][7] == 1.0
    assert values["softplus"][7] == 500.0
    np.testing.assert_allclose(values["pos_sqrt"][3:6], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(values["pos_log1p"][3:6], [0.0, 0.0, np.log(2.0)])


@pytest.mark.parametrize("name", list(MONOTONE_V2_OPERATORS))
def test_monotone_operators_stay_opaque_and_round_trip(name: str) -> None:
    expr = parse_equation(f"{name}(2.5*micro_ce_z + 1)", FEATURES)
    assert equation_string(expr) == f"{name}(2.5*micro_ce_z + 1)"
    assert parse_equation(equation_string(expr), FEATURES) == expr
    z = np.array([-500.0, -0.4, 0.0, 500.0])
    scores = compile_equation(expr, ("micro_ce_z",))(z)
    np.testing.assert_allclose(scores, MONOTONE_NUMPY[name](2.5 * z + 1.0))
    operator = MONOTONE_V2_OPERATORS[name]
    simple = parse_equation(f"{name}(micro_ce_z)", FEATURES)
    assert expression_complexity(simple) == 1 + operator.complexity


def test_legacy_operators_keep_their_meaning() -> None:
    lead = np.array([-0.81, 0.0, 0.81])
    legacy = compile_equation(parse_equation("root(static_lead_cos)", FEATURES), FEATURES[12:13])
    assert FEATURES[12] == "static_lead_cos"
    np.testing.assert_allclose(legacy(lead), [0.9, 0.0, 0.9])
    repaired = parse_equation("pos_sqrt(static_lead_cos)", FEATURES)
    np.testing.assert_allclose(compile_equation(repaired, ("static_lead_cos",))(lead), [0, 0, 0.9])


def test_parse_equation_with_named_parameters() -> None:
    expr = parse_equation("a*idf_cov + b*pos_sqrt(micro_ce_z + a)", FEATURES, ("a", "b"))
    a, b = sp.Symbol("a", real=True), sp.Symbol("b", real=True)
    assert {a, b} < expr.free_symbols
    compiled = compile_equation(expr, ("idf_cov", "micro_ce_z"), (a, b))
    assert compiled(0.5, 3.0, 1.0, 2.0) == pytest.approx(0.5 + 2.0 * 2.0)
    # Equal values stay separate parameters; 0 and 1 leave no trace in the equation.
    same = instantiate_template(expr, {"a": 0.5, "b": 0.5})
    assert equation_string(same) == "0.5*idf_cov + 0.5*pos_sqrt(micro_ce_z + 0.5)"
    assert equation_string(instantiate_template(expr, {"a": 1.0, "b": 0.0})) == "idf_cov"

    with pytest.raises(ValueError, match="Unsupported syntax"):
        parse_equation("a*idf_cov", FEATURES)
    for name in ("idf_cov", "sigmoid"):
        with pytest.raises(ValueError, match="also features or functions"):
            parse_equation("idf_cov", FEATURES, (name,))


def test_monotone_grammar_options() -> None:
    options = pysr_options(PySRConfig(grammar="monotone"), 7)
    assert options["binary_operators"] == ["+", "*"]
    assert options["unary_operators"] == [op.julia for op in MONOTONE_V2_OPERATORS.values()]
    assert set(options["extra_sympy_mappings"]) == set(MONOTONE_V2_OPERATORS)
    assert set(options["complexity_of_operators"]) == {"+", "*", *MONOTONE_V2_OPERATORS}
    for outer in MONOTONE_V2_OPERATORS:
        assert options["nested_constraints"][outer] == dict.fromkeys(MONOTONE_V2_OPERATORS, 0)
    legacy = pysr_options(PySRConfig(), 7)
    assert PySRConfig().grammar == "legacy"
    assert legacy["binary_operators"][:3] == ["+", "-", "*"]
    # The budget does not depend on the grammar.
    grammar_keys = {
        "binary_operators",
        "unary_operators",
        "extra_sympy_mappings",
        "constraints",
        "nested_constraints",
        "complexity_of_operators",
    }
    assert options.keys() == legacy.keys()
    assert {k: v for k, v in options.items() if k not in grammar_keys} == {
        k: v for k, v in legacy.items() if k not in grammar_keys
    }


# ------------------------------------------------------------------------- certificate


@pytest.mark.parametrize(
    "text",
    [
        "log1p(early_ev)",
        "idf_cov*log1p(early_ev)",
        "log(0.5 + early_ev)",
        "sqrt(bm25_norm + early_ev*idf_cov)",
        "bm25_norm**2",
        "bm25_norm**1.5",
        "sqrt(2)*static_cos",
        "0.5*static_cos - 0.25",
        "pos_sqrt(2*micro_ce_z + 7.9)",
        "pos_log1p(static_cos + static_lead_cos)",
        "query_gate*sigmoid(ql_norm)",
        "idf_cov*softplus(0.5*micro_ce_z)",
        "sigmoid(softplus(micro_ce_z))",
    ],
)
def test_certificate_accepts(text: str) -> None:
    assert certified(text)


@pytest.mark.parametrize(
    "text",
    [
        "sqrt(Abs(static_lead_cos))",
        "sqrt(Abs(2*micro_ce_z + 7.9))",
        "-0.5*idf_cov",
        "static_cos*static_lead_cos",
        "micro_ce_z**2",
        "pos_sqrt(-1.0*micro_ce_z)",
        "idf_cov*static_cos",
        "early_ev*(idf_cov - 0.5)",
        "idf_cov - early_ev",
        "bm25_norm**-1",
        "1/(1 + bm25_norm)",
        "2**idf_cov",
        "log(early_ev)",
        "log1p(static_cos)",
        "root(micro_ce_z)",
        "logp(ql_norm)",
        "lnorm(bm25_norm)",
        "idf_cov + 0.1*pdiv(idf_cov, early_ev)",
    ],
)
def test_certificate_rejects(text: str) -> None:
    assert not certified(text)


def test_certificate_treats_free_parameters_as_signed() -> None:
    expr = parse_equation("a*idf_cov + static_cos", FEATURES, ("a",))
    assert certify_monotone(expr.xreplace({sp.Symbol("a", real=True): sp.Float(0.5)}))
    assert not certify_monotone(parse_equation("a*static_cos", FEATURES, ("a",)))
    assert not certify_monotone(sp.nan)


def test_nonnegative_features_are_the_unsigned_ones() -> None:
    assert set(FEATURES) - SIGNED_V2_FEATURES - {"static_cos"} == NONNEGATIVE_V2


def corners(template: AstraTemplate) -> list[dict[str, float]]:
    """The initial values and both extremes of the allowed box."""
    return [
        {name: p.init for name, p in template.params.items()},
        {name: p.bounds[0] for name, p in template.params.items()},
        {name: p.bounds[1] for name, p in template.params.items()},
    ]


@pytest.mark.parametrize(("mode", "template"), ALL_TEMPLATES)
def test_templates_are_certified_and_numerically_monotone(
    mode: ExperimentMode, template: AstraTemplate
) -> None:
    features = feature_columns_for_mode(mode)
    expr = parse_equation(template.formula, features, tuple(template.params))
    rng = np.random.default_rng(0)
    low = np.array(
        [0.0 if f in NONNEGATIVE_V2 else -8.0 if f == "micro_ce_z" else -1.0 for f in features]
    )
    high = np.array([8.0 if f == "micro_ce_z" else 1.0 for f in features])
    for values in corners(template):
        fixed = instantiate_template(expr, values)
        assert certify_monotone(fixed)
        assert is_valid_equation(fixed, mode, require_monotone=True)
        reparsed = parse_equation(equation_string(fixed), features)
        assert certify_monotone(reparsed)
        compiled = compile_equation(reparsed, features)
        x = low + (high - low) * rng.random((400, len(features)))
        before = compiled(*x.T)
        assert np.all(np.isfinite(before))
        for i in range(len(features)):
            raised = x.copy()
            raised[:, i] += (high[i] - x[:, i]) * rng.random(400)
            assert np.all(compiled(*raised.T) >= before - 1e-12), features[i]


def test_templates_equal_the_published_manifest() -> None:
    block = re.search(r"```json\n(.*?)```", MANIFEST.read_text(), re.DOTALL)
    assert block is not None
    tracks = json.loads(block.group(1))["tracks"]
    ours = {
        mode: [json.loads(template.model_dump_json()) for template in templates]
        for mode, templates in ASTRA_TEMPLATES.items()
    }
    assert ours == tracks


@pytest.mark.parametrize(
    ("template_id", "incumbent", "feature", "threshold"),
    [
        (
            "N1",
            "idf_cov + static_cos + sqrt(static_res_maxsim) + log(early_ev + 1)"
            " + sqrt(Abs(static_lead_cos))",
            "static_lead_cos",
            0.0,
        ),
        (
            "M1",
            "idf_cov + static_cos + static_lead_cos + sqrt(static_res_maxsim)"
            " + sqrt(Abs(2*micro_ce_z + 7.9))",
            "micro_ce_z",
            -3.95,
        ),
    ],
)
def test_surgical_repairs_only_change_the_defective_region(
    template_id: str, incumbent: str, feature: str, threshold: float
) -> None:
    template = next(t for ts in ASTRA_TEMPLATES.values() for t in ts if t.id == template_id)
    expr = parse_equation(template.formula, FEATURES, tuple(template.params))
    repaired = instantiate_template(expr, {n: p.init for n, p in template.params.items()})
    x = np.random.default_rng(1).random((500, len(FEATURES)))
    column = FEATURES.index(feature)
    x[:, column] = np.linspace(2 * threshold - 1.0, 1.0, 500)
    old = compile_equation(parse_equation(incumbent, FEATURES), FEATURES)(*x.T)
    new = compile_equation(repaired, FEATURES)(*x.T)
    intact = x[:, column] >= threshold
    np.testing.assert_allclose(new[intact], old[intact])
    assert np.all(new[~intact] < old[~intact])


def test_template_parameters_must_be_ordered_and_nonnegative() -> None:
    with pytest.raises(ValidationError):
        AstraParameter(init=2.0, bounds=(0.0, 1.0))
    with pytest.raises(ValidationError):
        AstraParameter(init=-0.5, bounds=(-1.0, 1.0))


# --------------------------------------------------------------------------- polishing


class PeakObjective:
    """Rewards coefficients of idf_cov and early_ev that are close to a target."""

    def __init__(self, **target: float) -> None:
        self.target = target
        self.seen: list[dict[str, float]] = []

    def __call__(self, equation: CompiledEquation, features: Sequence[str]) -> dict[str, float]:
        unit = {
            name: float(equation(*(1.0 if f == name else 0.0 for f in features)))
            for name in self.target
        }
        self.seen.append(unit)
        error = sum((unit[name] - value) ** 2 for name, value in self.target.items())
        return {"peak": 1.0 / (1.0 + error)}


def test_polish_template_finds_an_optimum_and_rounds() -> None:
    expr = parse_equation("a*idf_cov + b*early_ev", FEATURES, ("a", "b"))
    objective = PeakObjective(idf_cov=1.3127, early_ev=0.4)
    result = polish_template(
        expr, FEATURES, {"a": 0.5, "b": 0.5}, {"a": (0.0, 2.0), "b": (0.0, 1.0)}, objective
    )
    assert result.params["a"] == pytest.approx(1.3127, abs=0.03)
    assert result.params["b"] == pytest.approx(0.4, abs=0.03)
    assert result.ndcg > result.initial_ndcg
    assert all(value == float(f"{value:.3g}") for value in result.params.values())
    assert result.expression == equation_string(instantiate_template(expr, result.params))


@pytest.mark.parametrize("target", [-5.0, 50.0])
def test_polish_template_respects_bounds(target: float) -> None:
    expr = parse_equation("a*idf_cov + b*early_ev", FEATURES, ("a", "b"))
    # Two-digit rounding would leave this interval on both sides.
    bounds = {"a": (0.12345, 1.98765), "b": (0.0, 1.0)}
    objective = PeakObjective(idf_cov=target, early_ev=target)
    result = polish_template(expr, FEATURES, {"a": 0.7, "b": 0.7}, bounds, objective)
    for seen in objective.seen:
        assert 0.12345 <= seen["idf_cov"] <= 1.98765
        assert 0.0 <= seen["early_ev"] <= 1.0
    side = 0 if target < 0 else 1
    assert result.params["a"] == pytest.approx(bounds["a"][side], abs=0.02)
    assert result.params["b"] == pytest.approx(bounds["b"][side], abs=0.02)


def test_polish_template_never_returns_an_invalid_equation() -> None:
    expr = parse_equation("a*idf_cov + early_ev", FEATURES, ("a",))

    def small(candidate: sp.Expr) -> bool:
        return bool(compile_equation(candidate, ("idf_cov", "early_ev"))(1.0, 0.0) <= 0.5)

    objective = PeakObjective(idf_cov=2.0)
    arguments = (objective, PolishConfig(), small)
    result = polish_template(expr, FEATURES, {"a": 0.2}, {"a": (0.0, 2.0)}, *arguments)
    assert 0.2 < result.params["a"] <= 0.5
    with pytest.raises(ValueError, match="invalid equation"):
        polish_template(expr, FEATURES, {"a": 0.9}, {"a": (0.0, 2.0)}, *arguments)
    with pytest.raises(ValueError, match="outside its bounds"):
        polish_template(expr, FEATURES, {"a": 3.0}, {"a": (0.0, 2.0)}, objective)
    with pytest.raises(ValueError, match="exactly"):
        polish_template(expr, FEATURES, {"b": 1.0}, {"b": (0.0, 2.0)}, objective)


# ------------------------------------------------------------------------------ search


def search_pool() -> TrainingPool:
    rng = np.random.default_rng(0)
    features = feature_columns_for_mode("bm26_microcross_v2")
    frame = pd.DataFrame({name: rng.random(120) for name in features})
    frame["micro_ce_z"] = rng.normal(size=120)
    frame["query_id"] = np.repeat([f"q{i}" for i in range(6)], 20)
    frame["doc_id"] = [f"d{i:03d}" for i in range(120)]
    frame["bm25"] = frame["bm25_norm"]
    frame["teacher_logit"] = 2.0 * frame["idf_cov"] + frame["micro_ce_z"]
    return TrainingPool("synthetic", frame, InvertedIndex({"-": Document(doc_id="-")}), {})


def propose(*texts: str) -> Any:
    def search(
        data: DistillationData, config: PySRConfig, loss: PairwiseLoss, seed: int
    ) -> list[RawEquation]:
        return [RawEquation(equation=text, loss=1.0) for text in texts]

    return search


def test_monotone_evolution_rejects_unsafe_candidates() -> None:
    unsafe = ["micro_ce_z*micro_ce_z", "-0.5*micro_ce_z", "micro_ce_z*idf_cov"]
    # Behaves like the safe equation below on the grid that deduplication uses.
    shadow = "micro_ce_z + 1e-7*micro_ce_z*static_cos"
    safe = "micro_ce_z + 0.5*pos_sqrt(idf_cov)"
    pool, objective = [search_pool()], PeakObjective(micro_ce_z=1.0, idf_cov=0.9)
    run = partial(evolve_equations, "bm26_microcross_v2", pool, objective, objective)
    polish = PolishConfig(n_sobol=4, n_refine=1, powell_max_evals=10)
    result = run(
        search=propose(*unsafe, shadow, "micro_ce_z", safe), polish=polish, require_monotone=True
    )
    assert result.num_raw_equations == 6
    assert result.num_valid_equations == 2
    for record in result.finalists:
        assert certified(record.expression)
    # Without the requirement, the same proposals are all usable rankers.
    assert run(search=propose(*unsafe, safe), polish=polish).num_valid_equations == 4
    with pytest.raises(NoValidEquationError, match="valid ranker"):
        run(search=propose(*unsafe), require_monotone=True)


@pytest.mark.skipif(
    os.environ.get("BM26_JULIA_TESTS") != "1", reason="set BM26_JULIA_TESTS=1 to run Julia"
)
def test_julia_runs_the_monotone_grammar() -> None:
    frame = search_pool().frame
    left, right = np.triu_indices(20, k=1)
    # The teacher needs a sigmoid, so the search has to use the custom operators.
    x = frame[["idf_cov", "micro_ce_z"]].to_numpy(dtype=np.float64)[:20]
    teacher = x[:, 0] + 2.0 / (1.0 + np.exp(-3.0 * x[:, 1]))
    swap = teacher[left] < teacher[right]
    left, right = np.where(swap, right, left), np.where(swap, left, right)
    data = DistillationData(
        features=("idf_cov", "micro_ce_z"),
        x=x,
        doc_offsets=np.arange(21, dtype=np.int64),
        row_weight=np.ones(20),
        pairs=RankingPairs(left, right, teacher[left] - teacher[right], np.ones(left.size)),
        prefactor=sp.Integer(1),
    )
    config = PySRConfig(grammar="monotone", niterations=15, populations=8, timeout_seconds=60)
    found = run_isolated_search(data, config, "margin_mse", 0)
    assert any(name in raw.equation for raw in found for name in MONOTONE_V2_OPERATORS)
    assert any(certify_monotone(parse_equation(raw.equation, data.features)) for raw in found)
    for raw in found:
        expr = parse_equation(raw.equation, data.features)
        scores = data.document_scores(compile_equation(expr, data.features))
        error = np.mean((scores[left] - scores[right] - data.pairs.margin) ** 2)
        assert error == pytest.approx(raw.loss, rel=1e-3, abs=1e-6)


# --------------------------------------------------------------------- selection, evaluation


def test_source_diagnostics() -> None:
    frame = pd.DataFrame(
        {
            "static_lead_cos": [-0.5, 0.0, 0.5, 1.0],
            "static_best_pass_cos": [-1.0, 0.0, 1.0, 2.0],
            "static_max_win_cos": [0.3, 0.3, 0.3, 0.3],
            "static_res_maxsim": [0.0, 0.005, 0.01, 0.4],
            "query_gate": [0.5, 0.6, 0.1, 0.2],
        }
    )
    found = source_diagnostics("toy", frame)
    assert (found.num_rows, found.negative_lead_cos) == (4, 0.25)
    assert (found.positive_residual, found.small_residual) == (0.75, 0.25)
    assert found.verbose_query == 0.25
    assert found.corr_lead_best_pass == pytest.approx(1.0)
    # A constant feature has no correlation, and this pool has no cross-encoder.
    assert found.corr_best_pass_max_window is None
    assert found.micro_below_turning_point is None
    frame["micro_ce_z"] = [-4.0, -3.95, 0.0, 1.0]
    assert source_diagnostics("toy", frame).micro_below_turning_point == 0.25


def astra_search(
    data: DistillationData, config: PySRConfig, loss: PairwiseLoss, seed: int
) -> list[RawEquation]:
    if config.grammar == "legacy":
        # The v2 incumbents: the neural ones are not monotone.
        found = v2_search(data, config, loss, seed)[:1]
        if "static_cos" in data.features:
            found = [RawEquation(equation="bm25_norm + root(static_lead_cos)", loss=1.0)]
        return found
    texts = ["bm25_norm + 0.5*pos_sqrt(early_ev)", "bm25_norm*ql_norm", "-1.0*bm25_norm"]
    return [RawEquation(equation=text, loss=1.0) for text in texts]


@pytest.fixture
def v2_config() -> V2Config:
    return V2Config(
        fresh_datasets=(DatasetSplitSpec(name="cqadupstack-physics", split="test"),),
        n_lexical=100,
        n_static=15,
        dev_pools="union",
        core_grids=SMALL_GRIDS,
    )


@pytest.fixture
def options(pipeline_options: dict[str, Any]) -> dict[str, Any]:
    return {
        "load_dataset": pipeline_options["load_dataset"],
        "static_factory": tiny_static_factory,
        "micro_factory": OverlapMicro,
        "search": astra_search,
    }


@pytest.fixture
def evolved(
    pipeline_config: PipelineConfig,
    pipeline_options: dict[str, Any],
    v2_config: V2Config,
    options: dict[str, Any],
) -> V2Pipeline:
    """A v2 experiment that is locked, but has not read any target."""
    sources = pipeline_config.model_copy(update={"eval_datasets": ()})
    Pipeline(sources, **pipeline_options).prepare()
    pipeline = V2Pipeline(pipeline_config, v2_config, **options)
    pipeline.core()
    pipeline.evolve()
    return pipeline


def forbidden(*_: Any, **__: Any) -> Any:
    raise AssertionError("features must come from the caches")


def test_astra_selection_and_evaluation(evolved: V2Pipeline, options: dict[str, Any]) -> None:
    load = options["load_dataset"]
    sources = {s.name for s in (*evolved.config.train_datasets, *evolved.config.dev_datasets)}

    def source_only(spec: DatasetSplitSpec, **arguments: Any) -> Any:
        assert spec.name in sources, "target data leaked into selection"
        return load(spec, **arguments)

    models = {"static_factory": forbidden, "micro_factory": forbidden}
    offline = V2Pipeline(
        evolved.config, evolved.v2, **{**options, **models, "load_dataset": source_only}
    )
    with pytest.raises(FileNotFoundError, match="v2-astra"):
        evaluate_astra(offline)
    selection = select_astra(offline)

    assert [d.dataset for d in selection.diagnostics] == [
        s.name for s in evolved.config.dev_datasets
    ]
    assert [t.mode for t in selection.tracks] == list(evolved.v2.modes)
    for track in selection.tracks:
        templates = ASTRA_TEMPLATES[track.mode]
        ids = [c.id for c in track.candidates]
        assert ids[0] == "v2"
        assert ids[1:11] == [i for t in templates for i in (t.id, f"{t.id}-polished")]
        assert {c.origin for c in track.candidates[11:]} == {"pysr"}
        assert track.incumbent.monotone == (track.mode == "bm26_lexical_v2")
        assert all(c.monotone for c in track.candidates[1:])
        assert track.winner.monotone
        assert certified(track.winner.record.expression)
        # The rule of `select_best_equation`, over certified candidates only.
        eligible = [c.record for c in track.candidates if c.monotone]
        close = max(r.macro_ndcg for r in eligible) - selection.tolerance
        assert track.winner.record.macro_ndcg >= close
        assert track.winner.record.complexity == min(
            r.complexity for r in eligible if r.macro_ndcg >= close
        )
        for template in templates:
            raw, polished = track.candidate(template.id), track.candidate(f"{template.id}-polished")
            assert polished.polish_ndcg >= raw.polish_ndcg - 1e-3
            for name, value in polished.params.items():
                low, high = template.params[name].bounds
                assert low <= value <= high
    report = (astra_root(offline) / "astra_report.md").read_text()
    assert "fraction(micro_ce_z < -3.95)" in report
    assert load_selection(offline) == selection

    # Targets come from the pools that v2-eval caches, and from nowhere else.
    with pytest.raises(FileNotFoundError, match="v2-eval"):
        evaluate_astra(offline, 50)
    v2_report = evolved.evaluate(50)
    offline = V2Pipeline(evolved.config, evolved.v2, **{**options, **models})
    result = evaluate_astra(offline, 50)
    assert [(g.group, len(g.datasets)) for g in result.groups] == [
        ("legacy", 2),
        ("fresh", 1),
        ("combined", 3),
    ]
    modes = list(evolved.v2.modes)
    winners = {f"{mode}_1" for mode in modes}
    learned = {f"pairwise_logistic_{m.removeprefix('bm26_')}" for m in modes}
    for ours, theirs in zip(result.datasets, v2_report.datasets, strict=True):
        assert set(ours.systems) == {"bm25", *modes, *winners, *learned}
        # The recovered BM25 run and all shared systems equal those of v2.
        for name in {"bm25", *modes, *learned}:
            assert ours.systems[name] == theirs.systems[name]
        assert ours.oracle_union == theirs.oracle_union
    assert len(result.group_head_to_head) == 3 * 6
    assert len(result.dataset_head_to_head) == 3 * 6
    combined = {s.system: s.ndcg_at_10 for s in result.groups[-1].systems}
    for test in result.group_head_to_head:
        assert test.p_holm >= test.comparison.p_value
        if test.scope == "combined":
            expected = combined[test.system] - combined[test.baseline]
            assert test.comparison.delta == pytest.approx(expected)
    text = (astra_root(offline) / "report_v2_1.md").read_text()
    assert "## Combined-3 macro average" in text
    assert "bm26_microcross_v2_1" in text
    assert json.loads((astra_root(offline) / "results_v2_1.json").read_text())["groups"]


def test_astra_survives_a_fruitless_search_and_guards_its_lock(
    evolved: V2Pipeline, options: dict[str, Any]
) -> None:
    fruitless = {**options, "search": propose("-1.0*bm25_norm")}
    pipeline = V2Pipeline(evolved.config, evolved.v2, **fruitless)
    selection = select_astra(pipeline)
    assert all(len(track.candidates) == 11 for track in selection.tracks)

    path = selection_path(pipeline)
    original = path.read_text()
    payload = json.loads(original)
    payload["selection"]["tracks"][0]["winner_id"] = "L5"
    payload["selection"]["tolerance"] = 0.5
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="modified after it was locked"):
        load_selection(pipeline)

    path.write_text(original)
    evolved_path = evolved.evolution_path("bm26_lexical_v2")
    evolved_path.write_text(evolved_path.read_text().replace('"bm25_norm"', '"early_ev"'))
    evolved._freeze(evolved.load_core().tuning)
    with pytest.raises(ValueError, match="other v2 systems"):
        load_selection(pipeline)

    cached = evolved.v2.model_copy(update={"dev_pools": "cached"})
    with pytest.raises(ValueError, match="union"):
        select_astra(V2Pipeline(evolved.config, cached, **options))


def test_bm25_rankings_drop_static_only_candidates() -> None:
    frame = pd.DataFrame(
        {
            "query_id": ["q", "q", "q", "q", "r"],
            "doc_id": ["d3", "d1", "d2", "d0", "d0"],
            "bm25_norm": [0.5, 0.5, 0.9, 0.0, 0.0],
        }
    )
    assert bm25_rankings(frame, ["q", "r"], 2) == {"q": ["d2", "d1"], "r": []}
    assert bm25_rankings(frame, ["q", "r"], 9)["q"] == ["d2", "d1", "d3"]


def test_astra_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    evolved: V2Pipeline,
    options: dict[str, Any],
) -> None:
    def build(config: PipelineConfig, v2: V2Config) -> V2Pipeline:
        assert v2.dev_pools == "union"
        seen.append(v2.pysr.niterations)
        return V2Pipeline(config, evolved.v2.model_copy(update={"pysr": v2.pysr}), **options)

    seen: list[int] = []
    monkeypatch.setattr(cli, "V2Pipeline", build)
    evolved.evaluate(20)
    path = tmp_path / "config.json"
    path.write_text(evolved.config.model_dump_json())
    root = astra_root(evolved)
    for command, evaluated in (
        (["v2-astra", "--no-run-pysr", "--no-evaluate"], False),
        (["v2", "astra", "--niterations", "3", "--resamples", "20"], True),
    ):
        result = CliRunner().invoke(cli.app, ["--config", str(path), *command])
        assert result.exit_code == 0, (command, result.output, result.exception)
        assert (root / "astra_selection.json").exists()
        assert (root / "report_v2_1.md").exists() == evaluated
    assert seen == [80, 3]
    selection = load_selection(evolved)
    assert selection.pysr is not None
    assert selection.pysr.grammar == "monotone"
