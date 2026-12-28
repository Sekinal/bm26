"""Grammar, pair sampling, losses, deduplication, polishing, and selection."""

import math
import os
import subprocess
import sys
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from bm26.config import (
    CORE_FEATURES,
    POS_FEATURES,
    TERM_FEATURES,
    PairSamplerConfig,
    PairwiseLoss,
    PolishConfig,
    PySRConfig,
    feature_columns_for_mode,
    is_term_mode,
)
from bm26.evolve import (
    DistillationData,
    EquationRecord,
    RankingPairs,
    RawEquation,
    TrainingPool,
    build_distillation_data,
    check_term_monotonicity,
    deduplicate_equations,
    evolve_equations,
    make_bm25_rediscovery_data,
    normalize_teacher_targets,
    pairwise_loss,
    polish_constants,
    pysr_options,
    run_bm25_rediscovery,
    run_symbolic_search,
    sample_ranking_pairs,
    select_best_equation,
)
from bm26.grammar import (
    OPERATORS,
    CompiledEquation,
    compile_equation,
    equation_string,
    expression_complexity,
    parse_equation,
    tidy_equation,
)
from bm26.index import InvertedIndex
from bm26.objectives import FullIndexObjective
from conftest import make_dataset, scripted_search

STAR = "idf * tf / (tf + 1.2 * (0.25 + 0.75 * dl_ratio) * (1 + 0.5 * burst))"

# ------------------------------------------------------------------------------ grammar


def test_modes_expose_the_zero_join_primitives() -> None:
    assert feature_columns_for_mode("bm26_term") == ("tf", "idf", "dl_ratio")
    assert feature_columns_for_mode("bm26_core") == ("tf", "idf", "dl_ratio", "burst")
    assert feature_columns_for_mode("bm26_pos") == ("tf", "idf", "dl_ratio", "burst", "tf_pos")
    assert is_term_mode("bm26_pos")
    assert not is_term_mode("bm26_plus")


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("pdiv(static_cos, -3.0)", lambda x: x / 4.0),
        ("logp(static_cos)", lambda x: math.log1p(abs(x))),
        ("root(static_cos)", lambda x: math.sqrt(abs(x))),
        ("sat(static_cos)", lambda x: x / (1.0 + abs(x))),
        ("hsat(static_cos)", lambda x: x / math.sqrt(1.0 + x * x)),
        ("lnorm(static_cos)", lambda x: math.log1p(1.0 / abs(x))),
    ],
)
def test_operators_match_their_julia_definitions(call: str, expected: object) -> None:
    assert callable(expected)
    equation = compile_equation(parse_equation(call, ("static_cos",)), ("static_cos",))
    points = [-2.5, -0.3, 0.7, 4.0]
    assert equation(np.array(points)) == pytest.approx([expected(x) for x in points])


def test_equations_round_trip_through_text() -> None:
    for text in (STAR, "idf * hsat(pdiv(tf, dl_ratio * 0.7))", "logp(tf * lnorm(dl_ratio)) - 1.0"):
        expr = tidy_equation(parse_equation(text, CORE_FEATURES))
        assert parse_equation(equation_string(expr), CORE_FEATURES) == expr


@pytest.mark.parametrize(
    "text",
    ["__import__('os')", "tf.real", "tf if idf else 1", "burst", "tf +", "sat(tf, idf)", "1 / 0"],
)
def test_parser_rejects_everything_outside_the_grammar(text: str) -> None:
    with pytest.raises(ValueError, match=r"Unsupported|Malformed|not a finite"):
        parse_equation(text, TERM_FEATURES)


def test_complexity_sees_through_operators_and_tidying_simplifies() -> None:
    def cost(text: str) -> int:
        return expression_complexity(parse_equation(text, CORE_FEATURES))

    assert cost("tf") == 1
    assert cost("tf - idf") == 3
    assert cost("tf / idf") == 3
    # The operator is charged like the formula that it abbreviates.
    assert cost("sat(tf)") == cost("tf / (1 + tf)")
    nested = parse_equation("sat(pdiv(tf, 0.7 * dl_ratio))", CORE_FEATURES)
    tidy = tidy_equation(nested)
    assert expression_complexity(tidy) < expression_complexity(nested)
    point = (3.0, 2.0, 1.5, 0.2)
    before, after = (compile_equation(e, CORE_FEATURES)(*point) for e in (nested, tidy))
    assert before == pytest.approx(after)


def test_pysr_grammar_is_complete_and_can_express_bm26_star() -> None:
    options = pysr_options(PySRConfig(), 7)
    names = set(OPERATORS)
    assert set(options["extra_sympy_mappings"]) == names
    assert set(options["constraints"]) == names
    assert names <= set(options["complexity_of_operators"])
    assert options["random_state"] == 7
    # sat(pdiv(pdiv(c tf, c L), c burst)) is reachable: size, nesting, and depth.
    star = 3 + 2 + 2 + (1 + 1 + 2) + (1 + 1 + 2) + (1 + 1 + 2)
    assert star <= options["maxsize"]
    assert options["nested_constraints"]["pdiv"]["pdiv"] == 1
    assert "pdiv" not in options["nested_constraints"]["sat"]


# ------------------------------------------------------------------------ pair sampling


def scored_frame(n_queries: int = 3, n_docs: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    rows = n_queries * n_docs
    logits = rng.normal(0.0, 3.0, size=rows)
    return pd.DataFrame(
        {
            "query_id": np.repeat([f"q{i}" for i in range(n_queries)], n_docs),
            "doc_id": np.tile([f"d{i:03d}" for i in range(n_docs)], n_queries),
            "teacher_logit": logits,
            "bm25": logits + rng.normal(0.0, 3.0, size=rows),
        }
    )


def test_normalizations() -> None:
    logits = np.array([0.0, 1.0, 2.0, 3.0, 100.0])
    zscore = normalize_teacher_targets(logits, PairSamplerConfig())
    assert zscore.mean() == pytest.approx(0.0)
    assert zscore.std() == pytest.approx(1.0)
    robust = normalize_teacher_targets(logits, PairSamplerConfig(normalization="mad"))
    assert robust == pytest.approx((logits - 2.0) / 1.4826)
    # A nearly constant query is not stretched to unit variance.
    flat = normalize_teacher_targets(np.array([1.0, 1.01]), PairSamplerConfig(min_scale=0.5))
    assert np.ptp(flat) == pytest.approx(0.02)


def test_pair_strata_quotas_and_uniqueness() -> None:
    frame = scored_frame()
    pairs = sample_ranking_pairs([frame])
    query = frame["query_id"].to_numpy()
    ranks = frame.groupby("query_id")["teacher_logit"].rank(ascending=False).to_numpy()
    assert np.array_equal(query[pairs.left], query[pairs.right])
    assert np.all(ranks[pairs.left] < ranks[pairs.right])
    for qid in ("q0", "q1", "q2"):
        mine = query[pairs.left] == qid
        better, worse = ranks[pairs.left][mine], ranks[pairs.right][mine]
        assert mine.sum() == 64
        assert len(set(zip(better, worse, strict=True))) == 64
        assert np.sum((better <= 5) & (worse >= 6) & (worse <= 20)) >= 20
        assert np.sum((better <= 10) & (worse >= 21)) >= 20
        assert np.sum(worse <= 10) >= 12
        bm25 = frame["bm25"].to_numpy()
        assert np.sum(bm25[pairs.left][mine] < bm25[pairs.right][mine]) >= 12


def test_pair_weights_follow_the_confidence_formula() -> None:
    frame = pd.DataFrame(
        {
            "query_id": ["q"] * 3,
            "doc_id": ["a", "b", "c"],
            "teacher_logit": [4.0, 3.0, 0.0],
            "bm25": [1.0, 2.0, 3.0],
        }
    )
    pairs = sample_ranking_pairs([frame], PairSamplerConfig(temperature=2.0, margin_clip=1.5))
    discounts = [1.0, 1 / math.log2(3), 0.5]
    expected = {
        (i, j): math.tanh(abs(z) / 4.0) * (discounts[i] - discounts[j])
        for (i, j), z in {(0, 1): 1.0, (0, 2): 4.0, (1, 2): 3.0}.items()
    }
    total = sum(expected.values())
    actual = dict(
        zip(
            zip(pairs.left.tolist(), pairs.right.tolist(), strict=True),
            pairs.weight.tolist(),
            strict=True,
        )
    )
    assert actual == pytest.approx({key: value / total for key, value in expected.items()})
    std = np.std([4.0, 3.0, 0.0])
    assert sorted(pairs.margin) == pytest.approx(sorted([1 / std, 1.5, 1.5]))


def test_weights_balance_datasets_and_queries() -> None:
    small, large = scored_frame(1), scored_frame(4)
    pairs = sample_ranking_pairs([small, large])
    assert pairs.weight.sum() == pytest.approx(1.0)
    assert pairs.weight[pairs.left < len(small)].sum() == pytest.approx(0.5)
    first_large = (pairs.left >= 100) & (pairs.left < 200)
    assert pairs.weight[first_large].sum() == pytest.approx(0.5 / 4)


def test_tied_targets_yield_no_pairs() -> None:
    frame = scored_frame(1, 10).assign(teacher_logit=1.0)
    with pytest.raises(ValueError, match="distinguishable"):
        sample_ranking_pairs([frame])


# ------------------------------------------------------------------------------- losses


def test_pairwise_losses() -> None:
    pairs = RankingPairs(
        np.array([0, 0]), np.array([1, 2]), np.array([1.0, 2.0]), np.array([0.25, 0.75])
    )
    scores = np.array([3.0, 2.5, 0.0])
    expected = 0.25 * (0.5 - 1.0) ** 2 + 0.75 * (3.0 - 2.0) ** 2
    assert pairwise_loss(scores, pairs, "margin_mse") == pytest.approx(expected)
    logistic = pairwise_loss(scores, pairs, "logistic")
    # Rescaling cannot reduce the logistic loss, but reversing the order raises it.
    assert pairwise_loss(100.0 * scores, pairs, "logistic") == pytest.approx(logistic)
    assert pairwise_loss(-scores, pairs, "logistic") > math.log(2) > logistic
    assert pairwise_loss(np.ones(3), pairs, "logistic") == pytest.approx(math.log(2))


# ------------------------------------------------------------------------ training data


def training_pool(split: str = "train") -> tuple[TrainingPool, dict[str, dict[str, float]]]:
    dataset = make_dataset("nfcorpus", split, n_queries=10, n_docs=80)
    index = InvertedIndex(dataset.corpus)
    rows = [
        {"query_id": qid, "doc_id": doc_id, "bm25": score}
        for qid, text in dataset.queries.items()
        for doc_id, score in index.retrieve_bm25(text, 40)
    ]
    frame = pd.DataFrame(rows)
    target = {
        (qid, doc_id): score
        for qid, text in dataset.queries.items()
        for doc_id, score in index.retrieve_bm26_star(text, 80, a=0.8, b=0.5, c=1.0)
    }
    keys = zip(frame["query_id"], frame["doc_id"], strict=True)
    frame["teacher_logit"] = [target[key] for key in keys]
    return TrainingPool("nfcorpus", frame, index, dataset.queries), dataset.qrels


@pytest.mark.parametrize("family", ["structured", "unrestricted"])
def test_segment_sums_reproduce_the_teacher(family: str) -> None:
    pool, _ = training_pool()
    structured = family == "structured"
    data = build_distillation_data(
        [pool], "bm26_core", family="structured" if structured else "unrestricted"
    )
    assert data.features == (("tf", "dl_ratio", "burst") if structured else CORE_FEATURES)
    text = ("" if structured else "idf * ") + (
        "tf / (tf + 0.8 * (0.5 + 0.5 * dl_ratio) * (1 + burst))"
    )
    scores = data.document_scores(
        compile_equation(parse_equation(text, data.features), data.features)
    )
    assert scores == pytest.approx(pool.frame["teacher_logit"].to_numpy())


def test_row_budget_keeps_whole_queries() -> None:
    pool, _ = training_pool()
    full = build_distillation_data([pool], "bm26_core")
    limited = build_distillation_data([pool], "bm26_core", max_rows=full.x.shape[0] // 2)
    assert 0 < limited.x.shape[0] <= full.x.shape[0] // 2
    assert limited.doc_offsets[-1] == limited.x.shape[0]
    assert limited.pairs.left.max() < limited.doc_offsets.size - 1
    # Whole queries only: every sampled query still contributes a full set of pairs.
    assert limited.pairs.left.size % 64 == 0


# ----------------------------------------------------------- validation and fingerprints


@pytest.mark.parametrize(
    ("text", "failure"),
    [
        (STAR, None),
        ("idf * logp(tf * lnorm(dl_ratio))", None),
        ("idf * (tf - dl_ratio)", "nonnegative"),
        ("idf / tf", "tf_monotone"),
        ("idf * tf * dl_ratio", "length_antitone"),
        ("sat(tf) / idf", "idf_monotone"),
        ("idf / (tf - 1)", "finite"),
        ("idf * lnorm(dl_ratio)", "varies_with_tf"),
        ("burst * logp(tf)", "varies_with_tf"),
    ],
)
def test_monotonicity_grid(text: str, failure: str | None) -> None:
    equation = compile_equation(parse_equation(text, CORE_FEATURES), CORE_FEATURES)
    report = check_term_monotonicity(equation, CORE_FEATURES)
    assert report.passed == (failure is None)
    if failure is not None:
        assert not getattr(report, failure)


def test_monotonicity_varies_tf_and_tf_pos_separately() -> None:
    def passed(text: str) -> bool:
        equation = compile_equation(parse_equation(text, POS_FEATURES), POS_FEATURES)
        return check_term_monotonicity(equation, POS_FEATURES).passed

    assert passed("idf * sat(0.3 * tf + 0.7 * tf_pos)")
    # Mean earliness alone falls when tf rises at a fixed tf_pos.
    assert not passed("idf * tf_pos / tf")


def test_deduplication_keeps_the_simplest_of_each_behavior() -> None:
    texts = [
        "3.0 * idf * tf / (tf + dl_ratio)",
        "idf * tf / (tf + dl_ratio)",
        "idf / (1 + dl_ratio / tf)",
        "idf * sat(tf)",
        "idf * hsat(tf)",
        "2.0",
        "idf / (tf - 1)",
    ]
    kept = deduplicate_equations([parse_equation(t, CORE_FEATURES) for t in texts], CORE_FEATURES)
    assert {equation_string(e) for e in kept} == {
        equation_string(parse_equation(t, CORE_FEATURES)) for t in (texts[1], texts[3], texts[4])
    }


def test_document_equations_are_compared_up_to_affine_maps() -> None:
    features = ("bm25_norm", "title_cov")
    texts = ["bm25_norm", "2.0 * bm25_norm + 1.0", "bm25_norm + title_cov"]
    kept = deduplicate_equations([parse_equation(t, features) for t in texts], features)
    assert [equation_string(e) for e in kept] == ["bm25_norm", "bm25_norm + title_cov"]


# -------------------------------------------------------------- polishing and selection


def peak_objective(equation: CompiledEquation, features: Sequence[str]) -> dict[str, float]:
    """A plateaued objective that is best when f(1, 1, 1) is near 0.4 (a constant of 1.5)."""
    value = float(equation(1.0, 1.0, 1.0))
    return {"a": round(1.0 - abs(value - 0.4), 2)}


def test_polishing_improves_and_rounds_constants() -> None:
    expr = parse_equation("7.0 * idf * tf / (tf + 0.512345 * dl_ratio)", TERM_FEATURES)
    result = polish_constants(expr, TERM_FEATURES, peak_objective, PolishConfig(max_ratio=5.0))
    assert result.initial_ndcg < result.ndcg == 1.0
    polished = parse_equation(result.expression, TERM_FEATURES)
    (constant,) = polished.atoms(sp.Float)
    assert float(constant) == pytest.approx(1.5, abs=0.06)
    assert float(constant) == float(f"{float(constant):.2g}")


def test_polishing_never_returns_an_invalid_equation() -> None:
    expr = parse_equation("idf * tf / (tf + 0.5 * dl_ratio)", TERM_FEATURES)

    def is_valid(candidate: sp.Expr) -> bool:
        return all(float(c) < 0.8 for c in candidate.atoms(sp.Float))

    result = polish_constants(expr, TERM_FEATURES, peak_objective, is_valid=is_valid)
    assert is_valid(parse_equation(result.expression, TERM_FEATURES))
    assert result.initial_ndcg <= result.ndcg < 1.0


def test_polishing_uses_full_index_retrieval() -> None:
    pool, qrels = training_pool("dev")
    objective = FullIndexObjective()
    objective.add("nfcorpus", pool.index, pool.queries, qrels)
    start = parse_equation("idf * tf / (tf + 4.0 * dl_ratio + 3.0)", TERM_FEATURES)
    config = PolishConfig(n_sobol=16, n_refine=1, powell_max_evals=20)
    result = polish_constants(start, TERM_FEATURES, objective, config)
    assert result.ndcg >= result.initial_ndcg
    final = compile_equation(parse_equation(result.expression, TERM_FEATURES), TERM_FEATURES)
    assert objective(final, TERM_FEATURES)["nfcorpus"] == pytest.approx(result.ndcg)


def record(expression: str, complexity: int, *ndcg: float) -> EquationRecord:
    scores = {name: value for name, value in zip("ab", ndcg, strict=True)}  # noqa: C416
    return EquationRecord(
        mode="bm26_term", expression=expression, complexity=complexity, ndcg_by_dataset=scores
    )


def test_selection_prefers_simplicity_within_the_tolerance() -> None:
    best = record("idf * tf", 20, 0.50, 0.30)
    simple = record("tf", 5, 0.497, 0.300)
    weak = record("idf", 1, 0.60, 0.10)
    assert select_best_equation([best, simple, weak]) == simple
    assert select_best_equation([best, simple, weak], tolerance=0.001) == best
    with pytest.raises(ValueError, match="No valid"):
        select_best_equation([])


def test_evolution_end_to_end() -> None:
    pool, qrels = training_pool()
    polish, select = FullIndexObjective(), FullIndexObjective()
    names = list(pool.queries)
    for objective, half in ((polish, names[:5]), (select, names[5:])):
        objective.add(
            "nfcorpus",
            pool.index,
            {q: pool.queries[q] for q in half},
            {q: qrels[q] for q in half},
        )
    result = evolve_equations(
        "bm26_core",
        [pool],
        polish,
        select,
        polish=PolishConfig(n_sobol=4, n_refine=1, powell_max_evals=10),
        max_finalists=4,
        search=scripted_search,
    )
    assert result.selected in result.finalists
    # Both families were searched; constants, negative, and duplicate laws were dropped.
    assert result.num_raw_equations == 14
    assert result.num_valid_equations == 4
    best = max(r.macro_ndcg for r in result.finalists)
    assert result.selected.macro_ndcg >= best - 0.002


def test_evolution_fails_loudly_without_valid_equations() -> None:
    pool, _ = training_pool()

    def useless(
        data: DistillationData, config: PySRConfig, loss: PairwiseLoss, seed: int
    ) -> list[RawEquation]:
        return [RawEquation(equation="0.5", loss=1.0)]

    objective = FullIndexObjective()
    with pytest.raises(ValueError, match="valid ranker"):
        evolve_equations("bm26_term", [pool], objective, objective, search=useless)


# -------------------------------------------------------------------------- rediscovery


def test_rediscovery_report_recognizes_bm25() -> None:
    def oracle(
        data: DistillationData, config: PySRConfig, loss: PairwiseLoss, seed: int
    ) -> list[RawEquation]:
        return [
            RawEquation(equation="tf", loss=1.0),
            RawEquation(equation="tf / (tf + 0.3 + 0.9 * dl_ratio)", loss=0.1),
        ]

    report = run_bm25_rediscovery(search=oracle)
    assert report.pairwise_agreement == pytest.approx(1.0)
    assert "dl_ratio" in report.equation


@pytest.mark.skipif(
    os.environ.get("BM26_JULIA_TESTS") != "1", reason="set BM26_JULIA_TESTS=1 to run Julia"
)
@pytest.mark.parametrize("loss", ["margin_mse", "logistic"])
def test_julia_objective_matches_python_and_rediscovers_bm25(loss: PairwiseLoss) -> None:
    config = PySRConfig(niterations=15, populations=8, losses=(loss,), timeout_seconds=60)
    data, _ = make_bm25_rediscovery_data()
    found = run_symbolic_search(data, config, loss, 0)
    for raw in found:
        expr = parse_equation(raw.equation, data.features)
        scores = data.document_scores(compile_equation(expr, data.features))
        assert pairwise_loss(scores, data.pairs, loss) == pytest.approx(raw.loss, rel=1e-3)
    report = run_bm25_rediscovery(config, search=lambda *_: found)
    assert report.pairwise_agreement > 0.95


def test_search_worker_never_loads_pytorch() -> None:
    # Julia may crash if it starts after PyTorch in the same process.
    code = "import sys, bm26.search_worker; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0  # noqa: S603
