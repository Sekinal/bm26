"""BM26 v3: dual static features, contextual features, monotone laws, and the v3 pipeline."""

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from huggingface_hub import try_to_load_from_cache
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import StaticEmbedding
from typer.testing import CliRunner

from bm26 import cli
from bm26.config import (
    MICROCROSS_V3_FEATURES,
    NANOHYBRID_V3_FEATURES,
    DatasetSplitSpec,
    ExperimentMode,
    PairwiseLoss,
    PipelineConfig,
    PySRConfig,
    feature_columns_for_mode,
)
from bm26.core_v2 import Pos2Params
from bm26.datasets import Document
from bm26.evolve import (
    DistillationData,
    RawEquation,
    TrainingPool,
    build_distillation_data,
    instantiate_template,
    is_valid_equation,
)
from bm26.grammar import (
    NONNEGATIVE_V3,
    SIGNED_V2_FEATURES,
    certify_monotone,
    certify_nonnegative,
    compile_equation,
    equation_string,
    parse_equation,
)
from bm26.index import _TOKEN_RE, InvertedIndex
from bm26.lexical_v2 import LexicalV2Extractor
from bm26.metrics import per_query_ndcg
from bm26.micro_v3 import (
    ModernBertCrossScorer,
    cascade_top_k,
    compute_micro_features,
    recompute_cascade_micro_features,
    token_budget_batches,
)
from bm26.objectives import PoolSplit, macro_average, rank_frame
from bm26.pipeline import Pipeline
from bm26.static_v2 import StaticV2Extractor, StaticV2Scorer
from bm26.static_v3 import (
    DEFAULT_MRL_MODEL,
    LEXICAL_V2_1_LAW,
    POOLS,
    DualStaticCorpusIndex,
    DualStaticV3Extractor,
    Model2VecBackend,
    StaticBackend,
    StaticEmbeddingBackend,
    StaticV3Settings,
    select_pool,
)
from bm26.v2_astra import AstraTemplate
from bm26.v3_pipeline import (
    M6,
    MICRO_MODES,
    MICRO_TEMPLATES,
    NANO_MODE,
    NANO_TEMPLATES,
    DatasetIsolationError,
    V3Config,
    V3Pipeline,
    cascade_rankings,
    fit_residual_weight,
)
from test_v2 import (
    QUERIES,
    SYNONYMS,
    VERBOSE,
    OverlapMicro,
    corpus_of,
    random_corpus,
    tiny_static_model,
)

FloatArray = NDArray[np.float64]
WORDS = [f"topic{i}{c}" for i in range(12) for c in "ab"] + [f"filler{i}" for i in range(60)]
MICRO_LAWS = (M6, *MICRO_TEMPLATES)
ALL_LAWS = [
    *(pytest.param(NANO_MODE, t, id=t.id) for t in NANO_TEMPLATES),
    *(
        pytest.param(mode, t, id=f"{t.id}-{s}")
        for s, mode in MICRO_MODES.items()
        for t in MICRO_LAWS
    ),
]


def sentence_model(words: Sequence[str], seed: int = 7) -> Any:
    """A real, offline Sentence Transformers model with other geometry than the Potion fake."""
    base = tiny_static_model(words)
    rng = np.random.default_rng(seed)
    noise = 0.05 * rng.normal(size=base.embedding.shape)
    weights = np.asarray(base.embedding + noise, dtype=np.float32)
    return SentenceTransformer(
        modules=[StaticEmbedding(base.tokenizer, embedding_weights=weights)], device="cpu"
    )


def tiny_backends(words: Sequence[str]) -> tuple[Model2VecBackend, StaticEmbeddingBackend]:
    return (
        Model2VecBackend("tiny-potion", model=tiny_static_model(words)),
        StaticEmbeddingBackend("tiny-mrl", model=sentence_model(words)),
    )


def dual_extractor(
    corpus: dict[str, Document], *extra: str
) -> tuple[LexicalV2Extractor, DualStaticV3Extractor, tuple[StaticBackend, StaticBackend]]:
    words = [w for d in corpus.values() for w in _TOKEN_RE.findall(d.full_text.lower())]
    backends = tiny_backends([*words, *extra, *SYNONYMS])
    lexical = LexicalV2Extractor(InvertedIndex(corpus), corpus)
    return lexical, DualStaticV3Extractor(lexical, corpus, *backends), backends


def micro_frame(n_queries: int = 8, n_docs: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_queries * n_docs
    return pd.DataFrame(
        {
            "query_id": np.repeat([f"q{i}" for i in range(n_queries)], n_docs),
            "doc_id": [f"d{i % n_docs:03d}" for i in range(n)],
            "micro_ce_logit": rng.normal(scale=5.0, size=n),
            "nano_v3": 3.0 * rng.random(n),
            "lex_v2_1": 2.0 * rng.random(n),
            "static_agree": rng.random(n),
            "static_res_mean": rng.random(n),
        }
    )


def random_qrels(frame: pd.DataFrame, seed: int = 1) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    return {
        str(q): {str(d): 1.0 for d in rng.choice(docs.to_numpy(), size=4, replace=False)}
        for q, docs in frame.groupby("query_id")["doc_id"]
    }


# ----------------------------------------------------------------------------- grammar


def test_feature_schema_covers_every_sign() -> None:
    for features in (NANOHYBRID_V3_FEATURES, MICROCROSS_V3_FEATURES):
        assert set(features) <= NONNEGATIVE_V3 | SIGNED_V2_FEATURES | {"static_cos"}
        assert not set(features) & NONNEGATIVE_V3 & SIGNED_V2_FEATURES


@pytest.mark.parametrize(("mode", "template"), ALL_LAWS)
def test_monotone_expression_domains(mode: ExperimentMode, template: AstraTemplate) -> None:
    features = feature_columns_for_mode(mode)
    expr = parse_equation(template.formula, features, tuple(template.params))
    signed = np.array([f not in NONNEGATIVE_V3 for f in features])
    logits = np.array([f.startswith("micro_ce") for f in features])
    high = np.where(logits, 12.0, 1.0)
    # A margin is never positive.
    high[[f == "micro_ce_margin" for f in features]] = 0.0
    low = np.where(logits, -12.0, np.where(signed, -1.0, 0.0))
    x = low + (high - low) * np.random.default_rng(0).random((300, len(features)))
    for values in (
        {name: p.init for name, p in template.params.items()},
        {name: p.bounds[0] for name, p in template.params.items()},
        {name: p.bounds[1] for name, p in template.params.items()},
    ):
        fixed = parse_equation(equation_string(instantiate_template(expr, values)), features)
        assert certify_monotone(fixed)
        assert is_valid_equation(fixed, mode, require_monotone=True)
        # MicroCross needs H >= 0.
        assert certify_nonnegative(fixed) == (mode == NANO_MODE)
        compiled = compile_equation(fixed, features)
        before = compiled(*x.T)
        assert np.all(np.isfinite(before))
        for i, name in enumerate(features):
            raised = x.copy()
            raised[:, i] = 0.5 * (x[:, i] + high[i])
            assert np.all(compiled(*raised.T) >= before - 1e-9), name


@pytest.mark.parametrize(
    "text",
    [
        "exp(-1.0*micro_ce_margin)",
        "micro_ce_logit*exp(micro_ce_margin)",
        "micro_ce_logit - 0.5*nano_v3",
        "micro_ce_logit*nano_v3",
        "micro_ce_logit + 0.5*micro_ce_z*nano_v3",
        "nano_v3*exp(Abs(micro_ce_z))",
        "micro_ce_logit/(1 + nano_v3)",
        "exp(micro_ce_margin) - 1.0*nano_v3*exp(micro_ce_margin)",
    ],
)
def test_unsafe_v3_expressions_are_rejected(text: str) -> None:
    assert not certify_monotone(parse_equation(text, MICROCROSS_V3_FEATURES))


def test_exp_is_positive_and_never_overflows() -> None:
    expr = parse_equation("exp(2.0*micro_ce_logit)", MICROCROSS_V3_FEATURES)
    assert certify_nonnegative(expr)
    x = np.array([-1e6, -1.0, 0.0, 1.0, 1e6])
    y = compile_equation(expr, ("micro_ce_logit",))(x)
    assert np.all(np.isfinite(y))
    assert np.all(np.diff(y) > 0.0)
    np.testing.assert_allclose(y[1:4], np.exp(2.0 * x[1:4]))
    # The logarithm of a signed feature stays uncertified.
    assert not certify_monotone(parse_equation("log(1 + micro_ce_margin)", MICROCROSS_V3_FEATURES))


# --------------------------------------------------------------------- static backends


def test_mrl_reference_encoder_parity() -> None:
    if not isinstance(try_to_load_from_cache(DEFAULT_MRL_MODEL, "modules.json"), str):
        pytest.skip(f"{DEFAULT_MRL_MODEL} is not cached")
    reference: Any = SentenceTransformer(DEFAULT_MRL_MODEL, device="cpu", local_files_only=True)
    texts = [
        "What is BM25?",
        "",
        "   ",
        "naïve café — 東京 🙂 zzxqv",
        "A long document about ranking functions. " * 300,
        *(d.full_text for d in random_corpus(3, 20).values()),
    ]
    for dim in (None, 256):
        backend = StaticEmbeddingBackend(model=reference, truncate_dim=dim)
        expected = reference.encode(texts, normalize_embeddings=True, truncate_dim=dim)
        assert backend.dim == expected.shape[1] == (dim or 1024)
        assert backend.table.dtype == np.float32
        np.testing.assert_allclose(backend.encode(texts), expected, atol=1e-5)
    assert backend.mode == "mean"


def test_sentence_transformers_backend_matches_a_local_reference() -> None:
    words = ["car", "sky", "banana"]
    model = sentence_model(words)
    texts = ["car sky", "", "unknown banana", "sky sky car"]
    for dim in (None, 16):
        backend = StaticEmbeddingBackend("local", model=model, truncate_dim=dim)
        expected = model.encode(texts, normalize_embeddings=True, truncate_dim=dim)
        np.testing.assert_allclose(backend.encode(texts), expected, atol=1e-6)
        assert backend.encode([]).shape == (0, backend.dim)
    ids, offsets = backend.tokenize(texts)
    assert offsets.tolist() == [0, 2, 2, 4, 7]
    assert ids.size == 7
    with pytest.raises(ValueError, match="truncate_dim"):
        StaticEmbeddingBackend("local", model=model, truncate_dim=49)
    model[0].embedding.mode = "max"
    with pytest.raises(ValueError, match="mean- or sum-pooled"):
        StaticEmbeddingBackend("local", model=model)


def test_model2vec_backend_encodes_as_v2() -> None:
    model = tiny_static_model(["car", "sky"])
    texts = ["car sky", "sky", ""]
    v2 = StaticV2Scorer("tiny", model=model)
    np.testing.assert_array_equal(Model2VecBackend(model=model).encode(texts), v2.encode(texts))
    short = Model2VecBackend(model=model, truncate_dim=8).encode(texts)
    assert short.shape == (3, 8)
    np.testing.assert_allclose(np.linalg.norm(short, axis=1), [1.0, 1.0, 0.0], atol=1e-6)


# --------------------------------------------------------------------- static features


def test_full_maxsim_equals_coverage_plus_residual() -> None:
    corpus = random_corpus(4)
    _, dual, _ = dual_extractor(corpus, "absent")
    doc_ids = list(corpus)
    for query in ("word1 word7 word30", "word3 absent word9", VERBOSE, "absent"):
        columns = dual.extract_batch(query, doc_ids)
        potion, mrl = dual.full_maxsim(query, doc_ids)
        coverage = columns["idf_cov_all"]
        np.testing.assert_allclose(potion, coverage + columns["static_res_maxsim"], atol=1e-6)
        np.testing.assert_allclose(mrl, coverage + columns["static_mrl_res_maxsim"], atol=1e-6)
    # An unseen query token dilutes the shared denominator, but not the v2 coverage.
    mixed = dual.extract_batch("word3 absent", doc_ids)
    covered = mixed["idf_cov"] > 0.0
    assert np.all(mixed["idf_cov_all"][covered] < mixed["idf_cov"][covered])


def test_dual_features_extend_v2_and_agree_with_direct_encoding() -> None:
    corpus = random_corpus(5)
    lexical, dual, (potion, mrl) = dual_extractor(corpus, "absent")
    v2 = StaticV2Extractor(potion._scorer, lexical, corpus)  # type: ignore[attr-defined]
    doc_ids = sorted(corpus, reverse=True)
    law = compile_equation(
        parse_equation(LEXICAL_V2_1_LAW, NANOHYBRID_V3_FEATURES), NANOHYBRID_V3_FEATURES
    )
    for query in (*QUERIES, VERBOSE):
        columns = dual.extract_batch(query, doc_ids)
        assert tuple(columns) == NANOHYBRID_V3_FEATURES
        batch = lexical.extract_batch(query, doc_ids)
        for name, expected in {**batch.columns, **v2.extract_batch(query, doc_ids, batch)}.items():
            np.testing.assert_allclose(columns[name], expected, atol=1e-7, err_msg=name)
        texts = [f"{corpus[d].title} {corpus[d].text}" for d in doc_ids]
        cosines = mrl.encode(texts) @ mrl.encode([query])[0]
        np.testing.assert_allclose(columns["static_mrl_cos"], cosines, atol=1e-5)
        for name in NONNEGATIVE_V3 & set(columns):
            assert np.all(columns[name] >= 0.0), name
        np.testing.assert_allclose(columns["lex_v2_1"], law(*columns.values()))
        both = np.maximum(0.0, columns["static_cos"]) * np.maximum(0.0, columns["static_mrl_cos"])
        np.testing.assert_allclose(columns["static_agree"], np.sqrt(both))


def test_residual_agreement_is_per_term() -> None:
    corpus = corpus_of("automobile", "physician", "automobile physician", "banana", "car doctor")
    _, dual, _ = dual_extractor(corpus)
    columns = dual.extract_batch("car doctor", list(corpus))
    agree = columns["static_res_agree"]
    # Cauchy-Schwarz: agreement on terms never exceeds that of the summed residuals.
    bound = np.sqrt(columns["static_res_maxsim"] * columns["static_mrl_res_maxsim"])
    assert np.all(agree <= bound + 1e-12)
    assert agree[2] == pytest.approx(agree[0] + agree[1], abs=1e-6)
    assert agree[0] > 0.3
    # Nothing is missing from the last document.
    assert agree[4] == columns["static_res_mean"][4] == 0.0
    assert columns["idf_cov_all"][4] == pytest.approx(1.0)


def test_pools_are_prefixes_of_one_union() -> None:
    corpus = random_corpus(6, 90)
    lexical, _, backends = dual_extractor(corpus)
    sources = DualStaticCorpusIndex(lexical.index, corpus, *backends)
    query, excluded = "word1 word7 word30", ["d03"]
    # Small depths, so that a corpus of 90 documents tells the pools apart.
    pools = {
        name: p.model_copy(update={s: k // 5 for s, k in p.quotas.items()})
        for name, p in POOLS.items()
    }
    union = pools["U4"].model_copy(update={"pos2": 20})
    everything = sources.candidates(query, union, exclude_doc_ids=excluded)
    assert "d03" not in set(everything["doc_id"])
    assert everything["doc_id"].is_unique
    sizes = {}
    for name, pool in pools.items():
        direct = sources.candidates(query, pool, exclude_doc_ids=excluded)
        selected = select_pool(everything, pool)
        assert set(selected["doc_id"]) == set(direct["doc_id"]), name
        sizes[name] = len(direct)
    assert sizes["U1"] <= sizes["U4"]
    assert sizes["U3"] <= sizes["U4"]
    assert {str(p) for p in POOLS.values()} == {
        "bm25@100 U potion@50",
        "bm25@100 U mrl@50",
        "bm25@100 U potion@25 U mrl@25",
        "bm25@100 U potion@50 U mrl@50",
        "pos2@100 U potion@25 U mrl@25",
    }


# ---------------------------------------------------------------------- micro features


def test_raw_ce_and_z_have_identical_rankings() -> None:
    frame = micro_frame()
    # A flat query exercises the lower bound on the spread.
    flat = frame["query_id"] == "q0"
    frame.loc[flat, "micro_ce_logit"] = 2.0 + 1e-6 * frame.loc[flat, "micro_ce_logit"]
    features = compute_micro_features(frame)
    raw = rank_frame(features, features["micro_ce_logit"].to_numpy())
    assert raw == rank_frame(features, features["micro_ce_z"].to_numpy())
    assert raw == rank_frame(features, features["micro_ce_margin"].to_numpy())
    assert np.all(features.groupby("query_id")["micro_ce_margin"].max() == 0.0)
    assert "micro_ce_z" not in frame
    with pytest.raises(ValueError, match="not finite"):
        compute_micro_features(frame.assign(micro_ce_logit=np.nan))


def test_cascade_statistics_use_only_top_k() -> None:
    frame = micro_frame()
    kept = cascade_top_k(frame, 10)
    head = recompute_cascade_micro_features(frame, kept)
    assert head.groupby("query_id").size().eq(10).all()
    for query, rows in head.groupby("query_id"):
        whole = frame[frame["query_id"] == query]
        assert rows["nano_v3"].min() >= whole["nano_v3"].nlargest(10).min()
        logits = rows["micro_ce_logit"].to_numpy()
        np.testing.assert_allclose(rows["micro_ce_z"], (logits - logits.mean()) / logits.std())
        np.testing.assert_allclose(rows["micro_ce_margin"], logits - logits.max())

    # Logits of dropped candidates have no influence, even if they do not exist.
    is_dropped = ~np.isin(np.arange(len(frame)), kept)
    law = parse_equation(
        "micro_ce_logit + 2.0*micro_ce_z + nano_v3*exp(micro_ce_margin)", MICROCROSS_V3_FEATURES
    )
    compiled = compile_equation(law, MICROCROSS_V3_FEATURES)

    def fusion(rows: pd.DataFrame) -> FloatArray:
        return compiled(*(rows[f].to_numpy() for f in MICROCROSS_V3_FEATURES))

    expected = cascade_rankings(frame, 10, {"fusion": fusion})
    for poison in (np.nan, 1e6, -1e6):
        changed = frame.copy()
        changed["micro_ce_logit"] = np.where(is_dropped, poison, frame["micro_ce_logit"])
        pd.testing.assert_frame_equal(recompute_cascade_micro_features(changed, kept), head)
        assert cascade_rankings(changed, 10, {"fusion": fusion}) == expected
    # Dropped candidates follow in the order of NanoHybrid.
    nano = rank_frame(frame, frame["nano_v3"].to_numpy())
    for query, ranking in expected["fusion"].items():
        assert set(ranking[:10]) == set(nano[query][:10])
        assert ranking[10:] == nano[query][10:]


def test_cascade_top_k_breaks_ties_by_document() -> None:
    frame = pd.DataFrame(
        {"query_id": ["b", "a", "b", "b"], "doc_id": ["d2", "d9", "d1", "d3"], "nano_v3": [1.0] * 4}
    )
    assert cascade_top_k(frame, 2).tolist() == [0, 1, 2]
    assert cascade_top_k(frame, 99).tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="positive"):
        cascade_top_k(frame, 0)


def test_standalone_and_fusion_share_candidates() -> None:
    frame = micro_frame()

    def raw(rows: pd.DataFrame) -> FloatArray:
        seen.append(rows[["query_id", "doc_id"]])
        return rows["micro_ce_logit"].to_numpy(dtype=np.float64)

    def fused(rows: pd.DataFrame) -> FloatArray:
        return raw(rows) + rows["nano_v3"].to_numpy(dtype=np.float64)

    for k in (None, 5, 30):
        seen: list[pd.DataFrame] = []
        runs = cascade_rankings(frame, k, {"raw": raw, "fusion": fused})
        pd.testing.assert_frame_equal(seen[0], seen[1])
        assert runs["raw"] != runs["fusion"]
        for query, ranking in runs["raw"].items():
            assert set(ranking[:k]) == set(runs["fusion"][query][:k])
            assert len(ranking) == 40


def test_zero_fusion_weight_recovers_raw_ce() -> None:
    frame = compute_micro_features(micro_frame())
    mode = MICRO_MODES["17m"]
    law = parse_equation(M6.formula, MICROCROSS_V3_FEATURES, tuple(M6.params))
    zero = instantiate_template(law, {"a": 0.0})
    assert equation_string(zero) == "micro_ce_logit"
    logits = frame["micro_ce_logit"].to_numpy(dtype=np.float64)
    nano = frame["nano_v3"].to_numpy(dtype=np.float64)

    def ndcg(split: PoolSplit, weight: float) -> float:
        by_query = per_query_ndcg(split.qrels, rank_frame(split.frame, logits + weight * nano))
        return macro_average(by_query)

    # On any judgments, the fitted weight is at least as good as the standalone model.
    for seed in range(5):
        split = PoolSplit("toy", frame, random_qrels(frame, seed))
        weight = fit_residual_weight([split], mode)
        best = max(ndcg(split, w) for w in np.linspace(0.0, 20.0, 60))
        assert ndcg(split, weight) >= max(ndcg(split, 0.0), best) - 1e-12
    # If the logits are already perfect, fusion is switched off exactly.
    top = {str(q): {docs[0]: 1.0} for q, docs in rank_frame(frame, logits).items()}
    assert fit_residual_weight([PoolSplit("toy", frame, top)], mode) == 0.0


def test_token_budget_batches() -> None:
    lengths = [5, 2048, 10, 3000, 10, 1, 400]
    batches = token_budget_batches(lengths, 4096, max_batch=3)
    assert sorted(np.concatenate(batches).tolist()) == list(range(7))
    assert batches[0].tolist() == [3]
    for rows in batches:
        assert len(rows) <= 3
        assert len(rows) == 1 or max(lengths[i] for i in rows) * len(rows) <= 4096
    assert token_budget_batches([9], 4)[0].tolist() == [0]
    assert token_budget_batches([], 4) == []
    with pytest.raises(ValueError, match="positive"):
        token_budget_batches([1], 0)


def test_modernbert_scorer_batches_by_length_and_keeps_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCrossEncoder:
        def __init__(self, name: str, **options: Any) -> None:
            created.append((name, options))

        def tokenizer(self, texts: list[str], **_: Any) -> dict[str, list[list[int]]]:
            return {"input_ids": [[0] * min(len(t.split()), 64) for t in texts]}

        def predict(self, pairs: list[tuple[str, str]], **_: Any) -> FloatArray:
            batches.append(len(pairs))
            return np.array([float(d.split()[0]) for _, d in pairs])

    created: list[tuple[str, dict[str, Any]]] = []
    batches: list[int] = []
    fake = SimpleNamespace(CrossEncoder=FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    scorer = ModernBertCrossScorer("32m", max_length=64, token_budget=128, device="cpu")
    pairs = [("a query", f"{i} " + "word " * (i % 2 * 100)) for i in range(20)]
    np.testing.assert_array_equal(scorer.score_pairs(pairs), np.arange(20.0))
    # Long pairs are truncated to 64 tokens, so two fit; ten short ones share one batch.
    assert batches == [2] * 5 + [10]
    assert scorer.score_pairs([]).shape == (0,)
    name, options = created[0]
    assert name == scorer.model_name == "christianengel/rerank-mini-32m"
    assert (options["max_length"], options["device"]) == (64, "cpu")
    assert type(options["activation_fn"]).__name__ == "Identity"
    assert ModernBertCrossScorer("some/model", device="cpu").model_name == "some/model"


# ---------------------------------------------------------------------------- pipeline


def test_distillation_retains_requested_query_count() -> None:
    rng = np.random.default_rng(0)
    n_queries, n_docs = 300, 100
    frame = pd.DataFrame(rng.random((n_queries * n_docs, 7)), columns=list(MICROCROSS_V3_FEATURES))
    frame["query_id"] = np.repeat([f"q{i:03d}" for i in range(n_queries)], n_docs)
    frame["doc_id"] = np.tile([f"d{i:03d}" for i in range(n_docs)], n_queries)
    frame["bm25"], frame["teacher_logit"] = frame["lex_v2_1"], frame["nano_v3"]
    pool = TrainingPool("toy", frame, InvertedIndex({"-": Document(doc_id="-")}), {})

    def rows(max_rows: int) -> int:
        data = build_distillation_data([pool], MICRO_MODES["17m"], max_rows=max_rows)
        return int(data.x.shape[0])

    assert rows(V3Config().pysr.max_train_rows) == n_queries * n_docs
    # The default of v1 would silently drop queries.
    assert rows(PySRConfig().max_train_rows) < n_queries * n_docs


def v3_search(
    data: DistillationData, config: PySRConfig, loss: PairwiseLoss, seed: int
) -> list[RawEquation]:
    assert config.grammar == "monotone"
    if "nano_v3" in data.features:
        texts = ["micro_ce_logit + 0.7*pos_sqrt(nano_v3)", "micro_ce_logit*nano_v3"]
    else:
        # The last one is monotone, but it can be negative.
        texts = ["lex_v2_1 + 0.8*pos_mrl", "-1.0*lex_v2_1", "lex_v2_1 + 0.5*static_mrl_cos"]
    return [RawEquation(equation=text, loss=1.0) for text in texts]


class CountingMicro(OverlapMicro):
    """Remembers every scored pair, by model."""

    scored: list[tuple[str, tuple[str, str]]]

    def __init__(self, model_name: str, *, max_length: int) -> None:
        super().__init__(model_name)
        assert max_length == 2048

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> FloatArray:
        type(self).scored += [(self.model_name, pair) for pair in pairs]
        lengths = np.array([len(d) for _, d in pairs], dtype=np.float64)
        return super().score_pairs(pairs) - 1e-3 * lengths


@pytest.fixture
def opened() -> list[str]:
    """Names of all datasets that were loaded, in order."""
    return []


@pytest.fixture
def v3_config() -> V3Config:
    return V3Config(
        fresh_datasets=(DatasetSplitSpec(name="cqadupstack-physics", split="test"),),
        pos2=Pos2Params(),
        frontier_resamples=20,
        pysr=PySRConfig(niterations=1, max_train_rows=200_000),
    )


@pytest.fixture
def options(pipeline_options: dict[str, Any], opened: list[str]) -> dict[str, Any]:
    load = pipeline_options["load_dataset"]
    CountingMicro.scored = []

    def recording(spec: DatasetSplitSpec, **arguments: Any) -> Any:
        opened.append(spec.name)
        return load(spec, **arguments)

    return {
        "load_dataset": recording,
        "backend_factory": lambda settings: tiny_backends(WORDS),
        "micro_factory": CountingMicro,
        "search": v3_search,
    }


@pytest.fixture
def prepared(pipeline_config: PipelineConfig, pipeline_options: dict[str, Any]) -> PipelineConfig:
    """A configuration whose teacher-scored source pools exist, without any target pool."""
    sources = pipeline_config.model_copy(update={"eval_datasets": ()})
    Pipeline(sources, **pipeline_options).prepare()
    return pipeline_config


@pytest.fixture
def pipeline(prepared: PipelineConfig, v3_config: V3Config, options: dict[str, Any]) -> V3Pipeline:
    return V3Pipeline(prepared, v3_config, **options)


def forbidden(*_: Any, **__: Any) -> Any:
    raise AssertionError("this must come from a cache")


def cached_logits(pipeline: V3Pipeline) -> int:
    """Count cached (query, document) pairs over all models and splits."""
    paths = list(pipeline.root.glob("pools/*/ce-*/*.parquet"))
    for path in paths:
        assert not pd.read_parquet(path).duplicated(["query_id", "doc_id"]).any()
    return sum(len(pd.read_parquet(path)) for path in paths)


def test_v3_pipeline_end_to_end(
    pipeline: V3Pipeline, options: dict[str, Any], opened: list[str]
) -> None:
    with pytest.raises(FileNotFoundError, match="v3-nano"):
        pipeline.micro()
    with pytest.raises(FileNotFoundError, match="v3-micro"):
        pipeline.evaluate()
    comparison = pipeline.pools()
    assert [p.pool for p in comparison.pools] == list(POOLS)
    pools = {str(p.pool): p for p in comparison.pools}
    for wider, narrower in (("U4", "U1"), ("U4", "U2"), ("U4", "U3")):
        for field in ("union_recall", "oracle_ndcg_at_10", "mean_candidates"):
            assert pools[wider].macro(field) >= pools[narrower].macro(field)
    assert set(pools["U5"].datasets[0].unique_relevant) == {"pos2", "potion", "mrl"}

    # ------------------------------------------------------------------ NanoHybrid
    nano = pipeline.nano()
    ids = [c.id for c in nano.candidates]
    assert ids[:10] == [i for n in range(6, 11) for i in (f"N{n}", f"N{n}-polished")]
    assert {c.origin for c in nano.candidates[10:]} == {"pysr"}
    assert nano.pool == "U3"
    assert nano.winner.eligible
    for c in nano.candidates:
        expr = parse_equation(c.record.expression, NANOHYBRID_V3_FEATURES)
        assert certify_monotone(expr)
        assert c.eligible == certify_nonnegative(expr)
        if c.origin == "polished_template":
            bounds = {t.id: t for t in NANO_TEMPLATES}[c.id.removesuffix("-polished")].params
            assert all(bounds[n].bounds[0] <= v <= bounds[n].bounds[1] for n, v in c.params.items())
    assert not all(c.eligible for c in nano.candidates)
    assert {b.name for b in nano.baselines} == {
        "bm26_lexical_v2_1",
        "bm26_nanohybrid_v2_1",
        "pairwise_logistic_nanohybrid_v3",
        "ridge_nanohybrid_v3",
        "lightgbm_lambdarank_nanohybrid_v3",
    }
    frozen_nano = pipeline.load_nano()
    assert frozen_nano.record == nano.winner.record

    # ------------------------------------------------------------------ MicroCross
    micro = pipeline.micro(["17m"], run_pysr=False)
    assert set(pipeline.load_frozen().micro) == {"17m"}
    # The other model joins the lock, and nothing is scored twice.
    first = len(CountingMicro.scored)
    both = pipeline.micro(["32m", "17m"])
    assert set(pipeline.load_frozen().micro) == {"17m", "32m"}
    assert len(CountingMicro.scored) == 2 * first
    assert len(CountingMicro.scored) == cached_logits(pipeline)
    templates = micro.tracks[0].candidates
    assert both.tracks[1].candidates[: len(templates)] == templates
    for track in both.tracks:
        candidates = {c.id: c for c in track.candidates}
        assert {"M6-zero", "M6", "M7", "M7-polished", "M10-polished", "P1"} <= set(candidates)
        assert candidates["M6"].polish_ndcg >= candidates["M6-zero"].polish_ndcg - 1e-12
        baselines = {b.name: b for b in track.baselines}
        raw = baselines[f"micro_ce_raw_{track.size}"]
        assert raw.macro_ndcg == baselines[f"micro_ce_z_{track.size}"].macro_ndcg
        assert track.winner.record.macro_ndcg >= raw.macro_ndcg
        assert track.winner.eligible
        assert [p.k for p in track.frontier] == [10, 20, 30, 50, 75, 100, None]
        for point in track.frontier:
            assert max(point.raw_ndcg, point.fusion_ndcg) <= point.ceiling + 1e-12
        full = track.frontier[-1]
        assert full.relevant_retention == full.raw_top10_retention == 1.0
        assert full.fusion_loss.delta == 0.0
        assert full.fusion_ndcg == pytest.approx(track.winner.record.macro_ndcg)
    sources = {"nfcorpus", "fiqa", "cqadupstack-android", "cqadupstack-unix"}
    assert set(opened) == sources

    # ------------------------------------------------------------------ evaluation
    opened.clear()
    before = len(CountingMicro.scored)
    cascade = pipeline.evaluate(cascade_k=10, n_resamples=20)
    # Ten candidates for each of 12 queries, 2 datasets, and 2 models.
    assert len(CountingMicro.scored) - before == 10 * 12 * 2 * 2
    names = {s.system for s in cascade.groups[0].systems}
    assert {"bm26_microcross_v3_17m@10", "micro_ce_raw_32m@10", "bm26_nanohybrid_v3"} <= names

    report = pipeline.evaluate(n_resamples=20)
    # The full run scores only what the cascade left out.
    assert len(CountingMicro.scored) == cached_logits(pipeline)
    assert set(opened) == {"scifact", "arguana"}
    assert [g.group for g in report.groups] == ["legacy"]
    systems = {s.system: s for s in report.groups[0].systems}
    assert {
        "bm25",
        "bm26_lexical_v2_1",
        "bm26_nanohybrid_v3",
        "micro_ce_raw_17m",
        "micro_ce_z_32m",
        "micro_raw_plus_nano_17m",
        "bm26_microcross_v3_32m",
        "pairwise_logistic_micro_v3_17m",
        "bm26_microcross_v3_17m@30",
        "micro_ce_raw_17m@50",
    } <= set(systems)
    assert systems["micro_ce_raw_17m"].ndcg_at_10 == systems["micro_ce_z_17m"].ndcg_at_10
    # These two targets are not Legacy-5.
    assert report.gap_closed is None
    primary = [t for t in report.head_to_head if t.family == "primary"]
    assert [(t.system, t.baseline) for t in primary] == [
        ("bm26_microcross_v3_17m", "micro_ce_raw_17m"),
        ("bm26_microcross_v3_32m", "micro_ce_raw_32m"),
    ]
    for test in (*report.head_to_head, *report.dataset_head_to_head):
        assert test.wins + test.ties + test.losses in (12, 24)
        assert test.p_holm >= test.comparison.p_value
    for test in primary:
        expected = systems[test.system].ndcg_at_10 - systems[test.baseline].ndcg_at_10
        assert test.comparison.delta == pytest.approx(expected)
    assert len(report.dataset_head_to_head) == 4
    assert report.latency_ms["cross_encoder_17m@30"] <= report.latency_ms["cross_encoder_17m"]

    # A rerun needs no model at all.
    models = {"backend_factory": forbidden, "micro_factory": forbidden, "search": forbidden}
    offline = V3Pipeline(pipeline.config, pipeline.v3, **{**options, **models})
    again = offline.evaluate(n_resamples=20)
    assert again.groups == report.groups
    root = pipeline.root
    for name in ("pool_comparison", "nano_selection", "micro_selection"):
        assert json.loads((root / f"{name}.json").read_text())
        assert (root / f"{name}.md").read_text().startswith("# BM26")
    text = (root / "report_v3_legacy.md").read_text()
    assert "Fusion against the standalone cross-encoder" in text
    assert "Win/tie/loss" in text
    assert json.loads((root / "results_v3_legacy.json").read_text())["group"] == "legacy"

    # -------------------------------------------------------------------- locks
    frozen_path = pipeline.frozen_path
    original = frozen_path.read_text()
    frozen_path.write_text(original.replace('"suggested_k": ', '"suggested_k": 1'))
    with pytest.raises(ValueError, match="modified after it was locked"):
        pipeline.load_frozen()
    frozen_path.write_text(original)
    other = pipeline.v3.model_copy(update={"pool": "U1"})
    with pytest.raises(ValueError, match="selected on U3"):
        V3Pipeline(pipeline.config, other, **options).evaluate()
    V3Pipeline(pipeline.config, other, **options).nano(run_pysr=False)
    with pytest.raises(ValueError, match="v3-micro` again"):
        pipeline.load_frozen()


def test_source_selection_never_loads_target_data(pipeline: V3Pipeline, opened: list[str]) -> None:
    pipeline.pools()
    pipeline.nano(run_pysr=False)
    pipeline.micro(["17m"], run_pysr=False)
    config = pipeline.config
    allowed = {s.name for s in (*config.train_datasets, *config.dev_datasets)}
    assert set(opened) == allowed
    assert not (pipeline.root / "pools" / "eval").exists()
    opened.clear()
    for _, spec in pipeline.targets("all"):
        with pytest.raises(DatasetIsolationError, match="must not be read"):
            pipeline._open(spec, "source")
    assert opened == []


def test_legacy_evaluation_never_loads_fresh(pipeline: V3Pipeline, opened: list[str]) -> None:
    pipeline.nano(run_pysr=False)
    pipeline.micro(["17m"], run_pysr=False)
    opened.clear()
    default = pipeline.evaluate(n_resamples=10)
    assert default.group == "legacy"
    assert set(opened) == {"scifact", "arguana"}
    evaluated = pipeline.root / "pools" / "eval"
    assert not list(evaluated.rglob("cqadupstack-physics*"))
    fresh = DatasetSplitSpec(name="cqadupstack-physics", split="test")
    with pytest.raises(DatasetIsolationError):
        pipeline._open(fresh, "legacy")
    assert "cqadupstack-physics" not in opened

    opened.clear()
    assert [g.group for g in pipeline.evaluate("fresh", n_resamples=10).groups] == ["fresh"]
    assert set(opened) == {"cqadupstack-physics"}
    everything = pipeline.evaluate("all", n_resamples=10)
    assert [g.group for g in everything.groups] == ["legacy", "fresh", "combined"]
    for name in ("legacy", "fresh", "all"):
        assert (pipeline.root / f"report_v3_{name}.md").exists()


def test_dataset_groups_must_be_disjoint(prepared: PipelineConfig) -> None:
    for name in ("fiqa", "scifact"):
        spec = DatasetSplitSpec.model_validate({"name": name, "split": "other"})
        with pytest.raises(DatasetIsolationError, match="disjoint"):
            V3Pipeline(prepared, V3Config(fresh_datasets=(spec,)))


def test_caches_follow_their_settings(
    pipeline: V3Pipeline, options: dict[str, Any], opened: list[str]
) -> None:
    train, dev = pipeline.source_pools()
    for frame in (*train.values(), *(d.frame for d in dev.values())):
        assert set(NANOHYBRID_V3_FEATURES) <= set(frame.columns)
        assert np.all(np.isfinite(frame[list(NANOHYBRID_V3_FEATURES)]))
    for spec, frame in train.items():
        source = pipeline.config.artifacts_dir / "pools" / f"{spec.name}-{spec.split}.parquet"
        teacher = pd.read_parquet(source)["teacher_logit"]
        np.testing.assert_array_equal(frame["teacher_logit"], teacher)
    cached = V3Pipeline(pipeline.config, pipeline.v3, **{**options, "backend_factory": forbidden})
    cached.source_pools()
    static = StaticV3Settings(theta=0.5)
    changed = V3Pipeline(
        pipeline.config,
        pipeline.v3.model_copy(update={"static": static}),
        **{**options, "backend_factory": forbidden},
    )
    with pytest.raises(AssertionError, match="cache"):
        changed.source_pools()


def test_v3_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    prepared: PipelineConfig,
    v3_config: V3Config,
    options: dict[str, Any],
) -> None:
    seen: list[V3Config] = []

    def build(config: PipelineConfig, v3: V3Config) -> V3Pipeline:
        seen.append(v3)
        update: dict[str, Any] = {
            "pool": v3.pool,
            "max_eval_queries": v3.max_eval_queries,
        }
        return V3Pipeline(config, v3_config.model_copy(update=update), **options)

    monkeypatch.setattr(cli, "V3Pipeline", build)
    path = tmp_path / "config.json"
    path.write_text(prepared.model_dump_json())
    invoke: Callable[..., Any] = lambda *command: CliRunner().invoke(  # noqa: E731
        cli.app, ["--config", str(path), *command]
    )
    root = prepared.artifacts_dir / "v3"
    for command, artifact in (
        (["v3-pools"], "pool_comparison.md"),
        (["v3", "nano", "--pool", "U4", "--niterations", "3"], "frozen_nano_v3.json"),
        (["v3-micro", "--models=17m", "--no-run-pysr", "--max-length=99"], "frozen_v3.json"),
        (["v3", "eval", "--cascade-k", "50", "--resamples", "10"], "report_v3_legacy.md"),
        (["v3-eval", "--group", "fresh", "--resamples", "10"], "report_v3_fresh.md"),
    ):
        result = invoke(*command)
        assert result.exit_code == 0, (command, result.output, result.exception)
        assert (root / artifact).exists()
    assert (seen[1].pool, seen[1].pysr.niterations, seen[0].pysr.niterations) == ("U4", 3, 120)
    assert seen[0].pysr.max_train_rows == 200_000
    assert (seen[2].max_length, seen[0].max_length) == (99, 2048)
    for command in (
        ["v3-nano", "--pool", "U9"],
        ["v3-micro", "--models", "17m,9b"],
        ["v3-eval", "--group", "both"],
    ):
        assert invoke(*command).exit_code == 2, command
