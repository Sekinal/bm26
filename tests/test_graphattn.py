"""BM26-GraphAttn: exact graph algebra, relational features, laws, and the ablation."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from bm26 import cli
from bm26.config import (
    GRAPHATTN_FEATURES,
    DatasetSplitSpec,
    PairwiseLoss,
    PipelineConfig,
    PySRConfig,
)
from bm26.core_v2 import Pos2Params
from bm26.datasets import Document
from bm26.evolve import (
    DistillationData,
    RankingPairs,
    RawEquation,
    instantiate_template,
    pairwise_loss,
)
from bm26.grammar import (
    NONNEGATIVE_V3,
    certify_monotone,
    certify_nonnegative,
    compile_equation,
    equation_string,
    parse_equation,
)
from bm26.graphattn import (
    ABLATION_LADDER,
    CONTROLS,
    GRAPH_LAWS,
    SEARCH_FEATURES,
    BilinearKernel,
    CascadeSplit,
    DistillConfig,
    DistillExample,
    DistillQuery,
    GraphAttnConfig,
    GraphAttnExtractor,
    GraphLaw,
    OccurrenceIndex,
    PromotionGate,
    anchor,
    anchored_search_data,
    assign_folds,
    band_operator,
    bridges,
    cross_fit,
    distillation_loss,
    edge_similarity,
    edge_support,
    evaluate_gate,
    fit_kernel,
    forward_attention,
    graph_bands,
    graphattn_root,
    is_valid_law,
    joint_coverage,
    load_graphattn,
    pair_average,
    position_only_bands,
    run_graphattn_ablation,
    semantic_order,
    shuffle_within_lags,
    symmetric_excess,
    token_attention,
)
from bm26.index import InvertedIndex, tokenize_with_positions
from bm26.lexical_v2 import LexicalV2Extractor, window_spans
from bm26.objectives import PoolSplit, rank_frame
from bm26.pipeline import Pipeline
from bm26.static_v3 import Model2VecBackend
from bm26.v3_pipeline import V3Config, V3Pipeline
from test_v2 import QUERIES, SYNONYMS, VERBOSE, corpus_of, random_corpus, tiny_static_model
from test_v3 import WORDS, forbidden, tiny_backends

FloatArray = NDArray[np.float64]


def random_graph(
    seed: int = 0, batch: int = 5, nodes: int = 30, dim: int = 12
) -> tuple[FloatArray, Any, Any, Any]:
    """Unit vectors with gaps from removed stopwords, padding, and a title boundary."""
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(batch, nodes, dim))
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    pos = np.cumsum(rng.choice([1, 1, 1, 2, 3, 12], size=(batch, nodes)), axis=1)
    valid = np.arange(nodes) < rng.integers(0, nodes + 1, size=batch)[:, None]
    # At least one passage is full, and one is empty.
    valid[0], valid[1] = True, False
    field = np.arange(nodes) >= rng.integers(0, 8, size=batch)[:, None]
    return vectors, pos, valid, field


def dense_transition(
    vectors: FloatArray, pos: Any, valid: Any, field: Any, *, semantic: bool = True
) -> FloatArray:
    """The definition of G for one passage, edge by edge."""
    n = pos.size
    w = np.zeros((n, n))
    for j in range(n):
        for k in range(n):
            gap = abs(int(pos[j]) - int(pos[k]))
            if valid[j] and valid[k] and field[j] == field[k] and 0 < gap <= 8:
                cosine = float(vectors[j] @ vectors[k]) if semantic else 1.0
                w[j, k] = np.exp(cosine / 0.15 - gap / 4.0)
    degree = w.sum(axis=1, keepdims=True)
    return np.divide(w, degree, out=np.zeros_like(w), where=degree > 0.0)


# ------------------------------------------------------------------------ graph algebra


@pytest.mark.parametrize("semantic", [True, False])
def test_banded_propagation_matches_dense_matrices(semantic: bool) -> None:
    vectors, pos, valid, field = random_graph()
    bands = (
        graph_bands(vectors, pos, valid, field)
        if semantic
        else position_only_bands(pos, valid, field, dtype=np.float64)
    )
    assert bands.shape == (5, 30, 8)
    assert bands.dtype == np.float64
    attention = np.random.default_rng(1).random((5, 30, 4))
    zero, one, two = bridges(attention, bands)
    step, returns = band_operator(bands)
    identity = np.broadcast_to(np.eye(30), (5, 30, 30))
    transition = step(identity)
    forward = forward_attention(attention, bands)
    for i in range(5):
        a = attention[i]
        g = dense_transition(vectors[i], pos[i], valid[i], field[i], semantic=semantic)
        square = g @ g
        walks = square - np.diag(np.diag(square))
        assert np.abs(transition[i] - g).max() < 1e-12
        assert np.abs(returns[i] - np.diag(square)).max() < 1e-12
        assert np.abs(zero[i] - a.T @ a).max() < 1e-12
        assert np.abs(one[i] - a.T @ g @ a).max() < 1e-12
        assert np.abs(two[i] - a.T @ walks @ a).max() < 1e-12
        ahead = sum(np.diag(bands[i, : 30 - h, h - 1], h) for h in range(1, 9))
        assert np.abs(forward[i] - a.T @ ahead @ a).max() < 1e-12
    # Rows of connected nodes are stochastic; the others are zero.
    np.testing.assert_allclose(np.unique(transition.sum(axis=2).round(12)), [0.0, 1.0])


def test_bands_wider_than_the_passage() -> None:
    vectors, pos, _, _ = random_graph(nodes=3)
    everything = np.ones((5, 3), dtype=np.bool_)
    for nodes in (1, 2, 3):
        cut = (vectors[:, :nodes], pos[:, :nodes], everything[:, :nodes], everything[:, :nodes])
        bands = graph_bands(*cut)
        assert bands.shape == (5, nodes, 8)
        _, one, two = bridges(np.ones((5, nodes, 2)), bands)
        for i in range(5):
            g = dense_transition(*(x[i] for x in cut))
            assert one[i, 0, 1] == pytest.approx(g.sum(), abs=1e-12)
            assert two[i, 0, 1] == pytest.approx((g @ g).sum() - np.trace(g @ g), abs=1e-12)


def test_two_hop_returns_are_exactly_zero() -> None:
    """Trap C: j -> u -> j relates a position to itself, not two concepts."""
    vectors, pos, _, field = random_graph(3)
    valid = np.ones_like(field)
    for dtype in (np.float32, np.float64):
        bands = graph_bands(vectors.astype(dtype), pos, valid, field)
        step, returns = band_operator(bands)
        assert returns.max() > 0.01
        for j in range(30):
            # Two concepts whose whole attention lies on one position.
            attention = np.zeros((5, 30, 2), dtype=dtype)
            attention[:, j] = 1.0
            assert np.any(step(step(attention))[:, j] > 0.0)
            _, _, two = bridges(attention, bands)
            assert np.all(two == 0.0)
            weights = np.array([0.5, 0.5])
            assert np.all(pair_average(symmetric_excess(two), np.ones((5, 2)), weights, 0.25) == 0)


def test_shuffling_preserves_support_and_lag_distributions() -> None:
    vectors, pos, valid, field = random_graph(5)
    keep, _ = edge_support(pos, valid, field, 8)
    similarity = edge_similarity(vectors, 8)
    shuffled = shuffle_within_lags(similarity, keep, np.random.default_rng(0).random(keep.shape))
    np.testing.assert_array_equal(shuffled[~keep], similarity[~keep])
    for i in range(5):
        for h in range(8):
            edges = keep[i, :, h]
            np.testing.assert_array_equal(
                np.sort(shuffled[i, edges, h]), np.sort(similarity[i, edges, h])
            )
    assert np.mean(shuffled[keep] != similarity[keep]) > 0.8


# ------------------------------------------------------------- attention and aggregation


def test_joint_coverage_matches_the_double_sum() -> None:
    rng = np.random.default_rng(0)
    for m in (2, 3, 7, 25):
        evidence, weights = rng.random((6, m)), rng.random(m)
        weights /= weights.sum()
        for row, actual in zip(evidence, joint_coverage(evidence, weights), strict=True):
            x = row * weights
            pairs = [(i, k) for i in range(m) for k in range(i + 1, m)]
            expected = sum(x[i] * x[k] for i, k in pairs) / (
                sum(weights[i] * weights[k] for i, k in pairs) + 1e-9
            )
            assert actual == pytest.approx(expected, abs=1e-12)
        assert joint_coverage(np.ones(m), weights) == pytest.approx(1.0, abs=1e-6)
        # One concept alone is no conjunction.
        assert joint_coverage(np.eye(m)[0], weights) == pytest.approx(0.0, abs=1e-6)
    assert joint_coverage(np.ones((3, 1)), np.ones(1)).tolist() == [0.0] * 3


def test_attention_truncates_after_measuring_entropy() -> None:
    similarity = np.random.default_rng(0).uniform(-0.2, 1.0, size=(4, 20, 3))
    valid = np.arange(20) < np.array([20, 5, 1, 0])[:, None]
    attention, concentration = token_attention(similarity, valid, 0.08, 4)
    np.testing.assert_allclose(attention.sum(axis=1), [[1.0] * 3] * 3 + [[0.0] * 3])
    assert np.all((attention > 0.0).sum(axis=1) == [[4] * 3, [4] * 3, [1] * 3, [0] * 3])
    for i, n in ((0, 20), (1, 5)):
        p = np.exp(similarity[i, :n] / 0.08)
        p /= p.sum(axis=0)
        expected = 1.0 + (p * np.log(p)).sum(axis=0) / np.log(n)
        np.testing.assert_allclose(concentration[i], expected)
        best = np.argsort(-p, axis=0)[:4]
        kept = np.take_along_axis(p, best, axis=0)
        actual = np.take_along_axis(attention[i], best, axis=0)
        np.testing.assert_allclose(actual, kept / kept.sum(axis=0))
    assert np.all(concentration[2:] == 0.0)
    # Uniform attention is not concentrated at all, and ties go to the first positions.
    flat, spread = token_attention(np.ones((1, 9, 1)), np.ones((1, 9), np.bool_), 0.08, 4)
    assert spread[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert np.flatnonzero(flat[0, :, 0]).tolist() == [0, 1, 2, 3]


def test_semantic_order_is_directional() -> None:
    pos = np.array([[0, 1, 2]])
    every = np.ones((1, 3), dtype=np.bool_)
    bands = position_only_bands(pos, every, every, dtype=np.float64)
    pairs, weights = np.array([[0, 1], [1, 2]]), np.full(3, 1.0 / 3.0)
    # Concepts "drug", "inhibits", "enzyme" attend to their own positions.
    forward = forward_attention(np.eye(3)[None], bands)
    backward = forward_attention(np.eye(3)[::-1][None], bands)
    np.testing.assert_allclose(backward, forward.swapaxes(1, 2))
    confidence, none = np.ones((1, 3)), np.zeros((1, 3), dtype=np.bool_)

    def order(f: FloatArray, matched: Any) -> float:
        return float(semantic_order(f, confidence, weights, matched, pairs, 2.0 / 3.0)[0])

    assert order(forward, none) == pytest.approx(np.exp(-0.25), rel=1e-6)
    assert order(backward, none) == 0.0
    # Exact pairs belong to `ordered_prox`; one unmatched term suffices.
    assert order(forward, ~none) == 0.0
    assert order(forward, np.array([[False, True, True]])) == pytest.approx(
        0.5 * np.exp(-0.25), rel=1e-6
    )


# --------------------------------------------------------------------------- extraction


def graph_extractor(
    corpus: dict[str, Document], *extra: str, config: GraphAttnConfig | None = None
) -> tuple[LexicalV2Extractor, GraphAttnExtractor]:
    words = [t for d in corpus.values() for t, _ in tokenize_with_positions(d.full_text)]
    potion = Model2VecBackend("tiny", model=tiny_static_model([*words, *extra, *SYNONYMS]))
    lexical = LexicalV2Extractor(InvertedIndex(corpus), corpus)
    return lexical, GraphAttnExtractor(lexical, potion, config)


def test_occurrences_keep_reading_order_and_fields() -> None:
    corpus = random_corpus(2)
    index = InvertedIndex(corpus)
    occurrences = OccurrenceIndex(index)
    words = list(index._vocab)
    for doc, doc_id in enumerate(index._doc_ids):
        rows = slice(*occurrences.offsets[doc : doc + 2])
        document = corpus[doc_id]
        span = int(index._title_span[doc])
        expected = [(t, p, False) for t, p in tokenize_with_positions(document.title)] + [
            (t, p + span, True) for t, p in tokenize_with_positions(document.text)
        ]
        actual = zip(
            (words[t] for t in occurrences.terms[rows]),
            occurrences.places[rows].tolist(),
            occurrences.in_body[rows].tolist(),
            strict=True,
        )
        assert list(actual) == expected


def test_features_match_a_direct_dense_implementation() -> None:
    corpus = random_corpus(4, 25)
    lexical, graph = graph_extractor(corpus, "absent")
    vectors = {t: graph._potion.encode([t])[0].astype(np.float64) for t in lexical.index._vocab}
    doc_ids = sorted(corpus, reverse=True)
    for query in ("word1 word7 word30", "word3 absent word9 word1", VERBOSE):
        batch = lexical.extract_batch(query, doc_ids)
        found = graph.extract(query, doc_ids, batch, stage="controls")
        weights = batch.query.mass / batch.query.mass.sum()
        tokens = batch.query.tokens
        used = np.sort(np.argsort(-batch.query.mass, kind="stable")[:8])
        np.testing.assert_array_equal(found.concepts, used)
        encoded = graph._potion.encode(tokens).astype(np.float64)
        pair_mass = sum(
            weights[i] * weights[k] for i in range(len(tokens)) for k in range(i + 1, len(tokens))
        )
        for row, doc_id in enumerate(doc_ids):
            document = corpus[doc_id]
            span = lexical.index._title_span[lexical.index._doc_index[doc_id]]
            words = [(t, p, 0) for t, p in tokenize_with_positions(document.title)] + [
                (t, p + span, 1) for t, p in tokenize_with_positions(document.text)
            ]

            def confidence(nodes: Sequence[tuple[str, int, int]], i: int) -> float:
                best = max((float(vectors[t] @ encoded[i]) for t, _, _ in nodes), default=-1.0)  # noqa: B023
                exact = any(t == tokens[i] for t, _, _ in nodes)  # noqa: B023
                return 1.0 if exact else float(np.clip((best - 0.25) / 0.75, 0.0, 1.0))

            length = lexical.raw_length(lexical.index._doc_index[doc_id])
            joint = 0.0
            for start, stop in window_spans(length):
                inside = [w for w in words if start <= w[1] < stop]
                evidence = np.array([confidence(inside, i) for i in range(len(tokens))])
                joint = max(joint, float(joint_coverage(evidence, weights)))
            assert found.columns["joint_coverage"][row] == pytest.approx(joint, abs=1e-5)

            start, stop = batch.best_window[row]
            nodes = [w for w in words if start <= w[1] < stop]
            if not nodes:
                assert all(column[row] == 0.0 for column in found.columns.values())
                continue
            e = np.array([vectors[t] for t, _, _ in nodes])
            pos, field = np.array([p for _, p, _ in nodes]), np.array([f for *_, f in nodes])
            valid = np.ones(len(nodes), dtype=np.bool_)
            attention = token_attention(
                np.array(
                    [[1.0 if t == tokens[i] else vectors[t] @ encoded[i] for i in used]
                     for t, _, _ in nodes]
                )[None],
                valid[None],
                0.08,
                4,
            )[0][0]  # fmt: skip
            g = dense_transition(e, pos, valid, field)
            p = dense_transition(e, pos, valid, field, semantic=False)
            g2, p2 = g @ g, p @ p
            for name, matrix in {
                "bridge_1": g - p,
                "bridge_1_raw": g,
                "bridge_1_pos": p,
                "bridge_2": g2 - np.diag(np.diag(g2)) - p2 + np.diag(np.diag(p2)),
                "bridge_2_pos": p2 - np.diag(np.diag(p2)),
            }.items():
                b = attention.T @ matrix @ attention
                b = np.maximum(0.0, 0.5 * (b + b.T))
                expected = sum(
                    weights[i] * weights[k] * confidence(nodes, i) * confidence(nodes, k) * b[x, y]
                    for x, i in enumerate(used)
                    for y, k in enumerate(used)
                    if x < y
                ) / (pair_mass + 1e-9)
                assert found.columns[name][row] == pytest.approx(expected, abs=2e-5), name


def test_absent_concepts_build_no_bridge() -> None:
    """Trap A: softmax attends somewhere even if a query term has no counterpart."""
    corpus = corpus_of("car banana car banana", "car sky banana", "sky sky sky")
    _, graph = graph_extractor(corpus, "zzz")
    found = graph.extract("car zzz", list(corpus), stage="controls")
    absent = found.confidence[:, 1]
    assert np.all(absent == 0.0)
    assert found.confidence[:, 0].tolist() == [1.0, 1.0, 0.0]
    assert found.example is not None
    # The attention itself would be a full distribution.
    attention, _ = token_attention(found.example.similarity, found.example.valid, 0.08, 4)
    np.testing.assert_allclose(attention.sum(axis=1), 1.0, rtol=1e-5)
    for name, column in found.columns.items():
        if name != "attention_concentration":
            assert np.all(column == 0.0), name
    present = graph.extract("car banana", list(corpus)).columns
    assert present["bridge_1_raw"][0] > 0.0
    assert present["joint_coverage"].tolist() == pytest.approx([1.0, 1.0, 0.0], abs=1e-6)


def test_semantic_order_distinguishes_who_inhibits_whom() -> None:
    # "doctor" and "car" have the synonyms "physician" and "automobile".
    corpus = corpus_of(
        "drug inhibits enzyme",
        "enzyme inhibits drug",
        "physician inhibits car",
        "car inhibits physician",
    )
    _, graph = graph_extractor(corpus)
    order = graph.extract_batch("doctor inhibits automobile", list(corpus))["semantic_order"]
    assert order[2] > 0.5
    assert order[3] < 0.01 * order[2]
    exact = graph.extract_batch("drug inhibits enzyme", list(corpus))["semantic_order"]
    # Both terms of each pair match, which `ordered_prox` already rewards.
    assert exact[0] == exact[1] == 0.0
    forward = {}
    for doc_id in ("d00", "d01"):
        example = graph.extract("drug inhibits enzyme", [doc_id]).example
        assert example is not None
        attention, _ = token_attention(example.similarity, example.valid, 0.08, 4)
        every = np.ones((1, 3), dtype=np.bool_)
        bands = position_only_bands(np.arange(3)[None], every, every)
        forward[doc_id] = forward_attention(attention, bands)
    pairs, ones = np.array([[0, 1], [1, 2]]), np.ones((1, 3))
    unmatched = np.zeros((1, 3), dtype=np.bool_)
    scores = {
        d: float(semantic_order(f, ones, np.ones(3), unmatched, pairs, 2.0)[0])
        for d, f in forward.items()
    }
    assert scores["d00"] > 0.5
    assert scores["d01"] < 0.01 * scores["d00"]


def test_features_do_not_depend_on_other_candidates() -> None:
    corpus = random_corpus(7, 40)
    corpus["empty"] = Document(doc_id="empty")
    _, graph = graph_extractor(corpus, "absent")
    graph.use_kernel(BilinearKernel(*np.random.default_rng(0).normal(size=(2, 48, 3)) * 0.2))
    doc_ids = list(corpus)
    for query in (*QUERIES, VERBOSE):
        together = graph.extract_batch(query, doc_ids, stage="controls")
        assert set(together) == {*GRAPHATTN_FEATURES[1:], *CONTROLS}
        for name, column in together.items():
            assert np.all(np.isfinite(column)), name
            assert np.all((column >= 0.0) & (column <= 1.0 + 1e-6)), name
            assert column[-1] == 0.0
        for i in (0, 11, len(doc_ids) - 1):
            alone = graph.extract_batch(query, [doc_ids[i]], stage="controls")
            for name, column in alone.items():
                assert column[0] == pytest.approx(together[name][i], abs=2e-5), name
        cheap = graph.extract_batch(query, doc_ids, stage="joint")
        np.testing.assert_array_equal(cheap["joint_coverage"], together["joint_coverage"])
        assert not cheap["bridge_1_raw"].any()
    assert together["distilled_residual"].any()
    assert graph.extract_batch("word1", [])["bridge_1"].shape == (0,)
    _, short = graph_extractor(corpus, config=GraphAttnConfig(window=8, max_concepts=2))
    capped = short.extract(VERBOSE, doc_ids)
    assert capped.concepts.size == 2
    assert capped.example is not None
    assert capped.example.valid.shape[1] <= 8


# ------------------------------------------------------------------- distilled attention


def distill_queries(count: int = 24, seed: int = 0, dtype: Any = np.float32) -> list[DistillQuery]:
    """Queries whose teacher rewards an asymmetric relation that cosines cannot see."""
    rng = np.random.default_rng(seed)
    table = rng.normal(size=(40, 10))
    table = (table / np.linalg.norm(table, axis=1, keepdims=True)).astype(dtype)
    hidden = BilinearKernel(*rng.normal(size=(2, 10, 1)))
    queries = []
    for _ in range(count):
        concepts = table[rng.integers(40, size=3)]
        terms = rng.integers(40, size=(8, 6))
        valid = np.arange(6) < rng.integers(1, 7, size=8)[:, None]
        similarity = table[terms] @ concepts.T
        weights = np.array([0.5, 0.3, 0.2])
        example = DistillExample(concepts, weights, table, terms, valid, similarity)
        best = np.where(valid[:, :, None], similarity, -np.inf).max(axis=1) @ weights
        teacher = best + hidden.residual(example, 0.08, hidden.project(table))
        left, right = np.triu_indices(8, k=1)
        swap = teacher[left] < teacher[right]
        left, right = np.where(swap, right, left), np.where(swap, left, right)
        pairs = RankingPairs(
            left, right, teacher[left] - teacher[right], np.full(left.size, 1.0 / left.size)
        )
        queries.append(DistillQuery.build(example, pairs, best))
    return queries


def test_distillation_gradient_matches_finite_differences() -> None:
    queries = distill_queries(3, dtype=np.float64)
    rng = np.random.default_rng(1)
    u, v = 0.3 * rng.normal(size=(2, 10, 4))
    config = DistillConfig(rank=4, l2=0.01, gamma=0.7)

    def loss(a: FloatArray, b: FloatArray) -> float:
        return distillation_loss(BilinearKernel(a, b), queries, 0.08, config, 0.9)[0]

    _, grad_u, grad_v = distillation_loss(BilinearKernel(u, v), queries, 0.08, config, 0.9)
    for _ in range(5):
        du, dv = rng.normal(size=(2, 10, 4))
        numeric = (loss(u + 1e-6 * du, v + 1e-6 * dv) - loss(u - 1e-6 * du, v - 1e-6 * dv)) / 2e-6
        exact = float((grad_u * du).sum() + (grad_v * dv).sum())
        assert exact == pytest.approx(numeric, rel=1e-5)


def test_identity_kernel_changes_nothing_but_can_learn() -> None:
    kernel = BilinearKernel.initial(10, 4)
    queries = distill_queries(2)
    for q in queries:
        table = q.example.table
        assert not kernel.residual(q.example, 0.08, kernel.project(table)).any()
    _, grad_u, grad_v = distillation_loss(kernel, queries, 0.08, DistillConfig(l2=0.0), 1.0)
    assert not grad_u.any()
    assert grad_v.any()


def test_cross_fitting_never_uses_a_querys_own_labels() -> None:
    queries = distill_queries(60)
    texts = [f"query {i % 58}" for i in range(60)]
    config = DistillConfig(rank=4, epochs=15, folds=3, batch_queries=8, learning_rate=0.03)
    fitted = cross_fit(queries, texts, 0.08, config)
    assert fitted.out_of_fold_error < 0.8 * fitted.identity_error
    assert np.bincount(fitted.folds).min() > 0
    # Repeated query texts cannot sit on both sides.
    assert fitted.folds[0] == fitted.folds[58]
    assert fitted.folds[1] == fitted.folds[59]

    # Corrupt all labels of one fold: its own predictions stay the same bit by bit.
    poisoned = [
        DistillQuery(
            q.example, q.vectors, q.local, q.right, q.left, 9.0 * q.margin, q.weight, q.base
        )
        if fold == 1
        else q
        for q, fold in zip(queries, fitted.folds, strict=True)
    ]
    again = cross_fit(poisoned, texts, 0.08, config)
    changed = False
    for fold, before, after in zip(
        fitted.folds, fitted.out_of_fold, again.out_of_fold, strict=True
    ):
        if fold == 1:
            np.testing.assert_array_equal(before, after)
        else:
            changed |= not np.array_equal(before, after)
    assert changed
    with pytest.raises(ValueError, match="two distinct"):
        assign_folds(["the same", "same"], 5, 0)
    with pytest.raises(ValueError, match="teacher margin"):
        fit_kernel([], 0.08, config)


# --------------------------------------------------------------------------------- laws


def test_graph_features_are_declared_nonnegative() -> None:
    assert set(GRAPHATTN_FEATURES) <= NONNEGATIVE_V3
    assert set(SEARCH_FEATURES) < set(GRAPHATTN_FEATURES)
    assert [law.id for law in GRAPH_LAWS] == ["G0", "G1", "G2", "G3", "G4", "G5"]
    assert [len(law.params) for law in GRAPH_LAWS] == [0, 1, 3, 4, 4, 4]


@pytest.mark.parametrize("law", [*GRAPH_LAWS, *ABLATION_LADDER], ids=lambda law: law.id)
def test_laws_are_certified(law: GraphLaw) -> None:
    expr = parse_equation(law.formula, GRAPHATTN_FEATURES, tuple(law.params))
    x = np.random.default_rng(0).random((200, len(GRAPHATTN_FEATURES)))
    for values in (
        {name: p.init for name, p in law.params.items()},
        {name: p.bounds[0] for name, p in law.params.items()},
        {name: p.bounds[1] for name, p in law.params.items()},
    ):
        text = equation_string(instantiate_template(expr, values))
        fixed = parse_equation(text, GRAPHATTN_FEATURES)
        assert certify_monotone(fixed)
        assert certify_nonnegative(fixed)
        assert is_valid_law(fixed)
        compiled = compile_equation(fixed, GRAPHATTN_FEATURES)
        for i in range(x.shape[1]):
            raised = x.copy()
            raised[:, i] += 0.3
            assert np.all(compiled(*raised.T) >= compiled(*x.T) - 1e-12)


def test_search_is_anchored_to_the_frozen_score() -> None:
    law = anchor("0.4 + 0.7*joint_coverage + pos_sqrt(bridge_1)")
    assert law == parse_equation(
        "nano_v3 + 0.7*joint_coverage + pos_sqrt(bridge_1)", GRAPHATTN_FEATURES
    )
    for rejected in (
        "0.5",
        "-0.2*joint_coverage",
        "joint_coverage*(bridge_1 + -0.5)",
        "0.1*joint_coverage + 0.2*bridge_1 + 0.3*bridge_2 + 0.4*semantic_order"
        " + 0.5*attention_concentration",
    ):
        assert anchor(rejected) is None, rejected

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.random((30, 6)), columns=["nano_v3", *SEARCH_FEATURES])
    left, right = rng.integers(30, size=(2, 50))
    pairs = RankingPairs(left, right, rng.random(50), np.full(50, 0.02))
    data = anchored_search_data([frame], pairs)
    base, g = frame["nano_v3"].to_numpy(), frame["bridge_1"].to_numpy()
    beta = np.mean(
        (data.pairs.margin + base[left] - base[right])[pairs.margin > 0.1]
        / pairs.margin[pairs.margin > 0.1]
    )
    scaled = RankingPairs(left, right, beta * pairs.margin, pairs.weight)
    assert pairwise_loss(g, data.pairs, "margin_mse") == pytest.approx(
        pairwise_loss(base + g, scaled, "margin_mse")
    )


# -------------------------------------------------------------------------------- gate


def gate_scores(*gains: float, size: int = 200, noise: float = 0.0) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(0)
    return {
        f"d{i}": {f"q{j}": 0.3 + gain + noise * float(rng.normal()) for j in range(size)}
        for i, gain in enumerate(gains)
    }


def gate(challenger: Any, **changes: Any) -> PromotionGate:
    arguments = {
        "baseline": gate_scores(0.0, 0.0, 0.0),
        "joint_only": gate_scores(0.002, 0.002, 0.002),
        "position_only": gate_scores(0.003, 0.003, 0.003),
        "shuffled": gate_scores(0.003, 0.003, 0.003),
        "one_hop": None,
        "n_resamples": 200,
        **changes,
    }
    return evaluate_gate("G2", challenger, **arguments)


def failures(result: PromotionGate) -> set[str]:
    assert result.promoted == all(c.passed for c in result.criteria)
    return {c.name for c in result.criteria if not c.passed}


def test_promotion_gate() -> None:
    good = gate_scores(0.01, 0.006, -0.002)
    assert gate(good).promoted
    assert gate(good).comparison.delta == pytest.approx(0.014 / 3)
    assert failures(gate(gate_scores(0.003, 0.003, 0.003), position_only=None)) == {
        "gain_over_position_only",
        "gain_over_shuffled",
    }
    assert "macro_improvement" in failures(gate(gate_scores(0.0029, 0.0029, 0.0029)))
    assert failures(gate(gate_scores(0.02, 0.02, -0.004))) == {"worst_dataset"}
    assert failures(gate(gate_scores(0.03, -0.001, -0.001))) == {"share_of_datasets_improving"}
    assert failures(gate(gate_scores(0.004, 0.004, 0.004, noise=0.5))) >= {"ci_lower_bound"}
    assert failures(gate(good, joint_only=gate_scores(0.004, 0.004, 0.004))) == {"gain_over_G1"}
    assert failures(gate(good, position_only=good)) == {"gain_over_position_only"}
    assert failures(gate(good, shuffled=good)) == {"gain_over_shuffled"}
    # Without semantic bridges, there is nothing that could beat the controls.
    assert failures(gate(good, position_only=None, shuffled=None)) == {
        "gain_over_position_only",
        "gain_over_shuffled",
    }
    assert failures(gate(good, one_hop=gate_scores(0.004, 0.004, 0.004))) == {"gain_over_one_hop"}
    assert gate(good, one_hop=gate_scores(0.003, 0.003, 0.003)).promoted
    with pytest.raises(ValueError, match="different queries"):
        gate(gate_scores(0.01, 0.01, 0.01, size=3))


def test_cascade_reranks_the_head_and_keeps_the_tail() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.random((60, 9)), columns=list(GRAPHATTN_FEATURES))
    frame["query_id"], frame["doc_id"] = np.repeat(["a", "b"], 30), [f"d{i}" for i in range(60)]
    nano = rank_frame(frame, frame["nano_v3"].to_numpy())
    frame["in_head"] = [
        d in nano[q][:12] for q, d in zip(frame.query_id, frame.doc_id, strict=True)
    ]
    split = CascadeSplit(
        PoolSplit("toy", frame, {"a": {"d3": 1.0}, "b": {"d40": 1.0}, "c": {"x": 1}})
    )

    def equation(text: str) -> Any:
        return compile_equation(parse_equation(text, GRAPHATTN_FEATURES), GRAPHATTN_FEATURES)

    assert split.rankings(equation("nano_v3"), {}) == nano
    changed = split.rankings(equation("nano_v3 + 9.0*bridge_1"), {})
    assert changed != nano
    for query, docs in changed.items():
        assert set(docs[:12]) == set(nano[query][:12])
        assert docs[12:] == nano[query][12:]
    assert split.rankings(equation("nano_v3 + 9.0*bridge_1"), {"bridge_1": None}) == nano
    assert split.rankings(equation("nano_v3 + 9.0*bridge_2"), {"bridge_2": "bridge_1"}) == changed
    # A query without any candidate still counts.
    assert split.ndcg(equation("nano_v3"), {}).keys() == {"a", "b", "c"}
    assert split.ndcg(equation("nano_v3"), {})["c"] == 0.0


# ---------------------------------------------------------------------------- ablation


def graph_search(
    data: DistillationData, config: PySRConfig, loss: PairwiseLoss, seed: int
) -> list[RawEquation]:
    if data.features != SEARCH_FEATURES:
        return [RawEquation(equation="lex_v2_1 + 0.8*pos_mrl", loss=1.0)]
    assert (config.grammar, loss) == ("monotone", "margin_mse")
    texts = ["0.8*joint_coverage + 0.5*pos_sqrt(bridge_1)", "-1.0*bridge_1", "0.3"]
    return [RawEquation(equation=text, loss=1.0) for text in texts]


@pytest.fixture
def locked(pipeline_config: PipelineConfig, pipeline_options: dict[str, Any]) -> V3Pipeline:
    """A pipeline whose source pools are cached and whose NanoHybrid v3 is locked."""
    sources = pipeline_config.model_copy(update={"eval_datasets": ()})
    Pipeline(sources, **pipeline_options).prepare()
    load, opened = pipeline_options["load_dataset"], set()

    def source_only(spec: DatasetSplitSpec, **arguments: Any) -> Any:
        assert spec.name not in ("scifact", "arguana")
        opened.add(spec.name)
        return load(spec, **arguments)

    pipeline = V3Pipeline(
        pipeline_config,
        V3Config(pos2=Pos2Params(), pool="U4", pysr=PySRConfig(niterations=1)),
        load_dataset=source_only,
        backend_factory=lambda settings: tiny_backends(WORDS),
        micro_factory=forbidden,
        search=graph_search,
    )
    pipeline.nano(run_pysr=False)
    return pipeline


def test_graphattn_ablation_end_to_end(locked: V3Pipeline) -> None:
    cached = {p: p.read_bytes() for p in locked.root.rglob("*") if p.is_file()}
    small = DistillConfig(rank=2, epochs=2, folds=2)
    report = run_graphattn_ablation(
        locked, distill_config=small, top_k=12, run_pysr=True, n_resamples=50
    )
    systems = {s.id: s for s in report.systems}
    ladder = [s.id for s in report.systems if s.group == "ladder"]
    assert ladder == ["A0", "A1", "A2", "A3", "A3-raw", "A4", "A5", "A6", "A7"]
    assert {"G0", "G1", "G2", "G3", "G4", "G5", "S1"} <= set(systems)
    # A0 is the locked system, on the same queries and candidates.
    nano = locked.load_nano()
    assert report.nano_sha256 == nano.digest
    assert systems["A0"].record.ndcg_by_dataset == pytest.approx(nano.record.ndcg_by_dataset)
    assert systems["A0"].comparison.delta == 0.0
    for s in report.systems:
        assert is_valid_law(parse_equation(s.record.expression, GRAPHATTN_FEATURES))
        assert s.wins + s.ties + s.losses == sum(report.num_queries.values())
        assert s.comparison.delta == pytest.approx(
            s.record.macro_ndcg - systems["A0"].record.macro_ndcg
        )
        assert all(value >= 0.0 for value in s.params.values())
    # The challenger is the best law of the polishing half, whatever the selection half says.
    laws = [s for s in report.systems if s.group in ("law", "search")]
    challenger = systems[report.gate.challenger_id]
    assert challenger.polish_ndcg == max(s.polish_ndcg for s in laws)
    assert report.promoted == report.gate.promoted
    assert set(report.latency) == {"joint", "graph", "distill"}
    assert systems["A0"].feature_ms == 0.0
    assert all(0.0 < t.p50_ms <= t.p95_ms for t in report.latency.values())
    assert report.distill is not None
    assert report.pysr is not None
    assert report.pysr.losses == ("margin_mse",)

    root = graphattn_root(locked)
    assert json.loads((root / "ablation.json").read_text())["promoted"] == report.promoted
    text = (root / "report_graphattn.md").read_text()
    for expected in ("Ablation ladder", "Candidate laws", "Symbolic search", "GraphAttn-Distill"):
        assert expected in text
    assert (root / "frozen_graphattn.json").exists() == report.promoted
    # Nothing outside its own directory was touched.
    for path, content in cached.items():
        assert path.read_bytes() == content
    assert {p for p in locked.root.rglob("*") if p.is_file()} - set(cached) == set(root.glob("*"))


def test_ablation_promotes_and_locks(locked: V3Pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    def passing(*arguments: Any, **options: Any) -> PromotionGate:
        found = evaluate_gate(*arguments, **options)
        criteria = tuple(c.model_copy(update={"passed": True}) for c in found.criteria)
        return found.model_copy(update={"criteria": criteria})

    monkeypatch.setattr("bm26.graphattn.evaluate_gate", passing)
    report = run_graphattn_ablation(locked, top_k=12, distill=False, n_resamples=20)
    assert report.promoted
    assert report.distill is None
    assert "A6" not in {s.id for s in report.systems}
    frozen = load_graphattn(locked)
    assert (frozen.challenger_id, frozen.top_k) == (report.gate.challenger_id, 12)
    assert frozen.nano == locked.load_nano()
    path = graphattn_root(locked) / "frozen_graphattn.json"
    path.write_text(path.read_text().replace('"top_k": 12', '"top_k": 13'))
    with pytest.raises(ValueError, match="modified after it was locked"):
        load_graphattn(locked)


def test_ablation_requires_matching_caches(locked: V3Pipeline) -> None:
    with pytest.raises(ValueError, match="at least 10"):
        run_graphattn_ablation(locked, top_k=9)
    pool = next((locked.root / "pools" / "dev").glob("fiqa*"))
    content = pool.read_bytes()
    pool.write_bytes((locked.root / "pools" / "train" / "fiqa-train.parquet").read_bytes())
    with pytest.raises(ValueError, match="other settings"):
        run_graphattn_ablation(locked, distill=False)
    pool.unlink()
    with pytest.raises(FileNotFoundError, match="v3-pools"):
        run_graphattn_ablation(locked, distill=False)
    pool.write_bytes(content)


def test_graphattn_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, locked: V3Pipeline) -> None:
    monkeypatch.setattr(cli, "V3Pipeline", lambda config, v3: locked)
    seen: list[dict[str, Any]] = []

    def recording(pipeline: V3Pipeline, **options: Any) -> Any:
        seen.append(options)
        return run_graphattn_ablation(pipeline, **{**options, "n_resamples": 10, "distill": False})

    monkeypatch.setattr(cli, "run_graphattn_ablation", recording)
    path = tmp_path / "config.json"
    path.write_text(locked.config.model_dump_json())
    invoke: Callable[..., Any] = lambda *command: CliRunner().invoke(  # noqa: E731
        cli.app, ["--config", str(path), *command]
    )
    for command in (
        ["v3-graphattn"],
        ["v3", "graphattn", "--top-k=11", "--run-pysr", "--no-distill", "--resamples=7"],
    ):
        result = invoke(*command)
        assert result.exit_code == 0, (result.output, result.exception)
        assert "Promotion gate" in result.output
    assert seen == [
        {"top_k": 32, "run_pysr": False, "distill": True, "n_resamples": 20_000},
        {"top_k": 11, "run_pysr": True, "distill": False, "n_resamples": 7},
    ]
    assert invoke("v3-graphattn", "--top-k", "5").exit_code == 2
