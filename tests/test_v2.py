"""BM26 v2: core scorers, lexical, static, and micro features, and the v2 pipeline."""

import json
import math
import sys
import zlib
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sympy as sp
from model2vec import StaticModel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.normalizers import Lowercase
from tokenizers.pre_tokenizers import Whitespace
from typer.testing import CliRunner

from bm26 import cli
from bm26.baselines import RetrievalSplit
from bm26.config import (
    FRESH_EVAL_DATASETS,
    LEXICAL_V2_FEATURES,
    MICROCROSS_V2_FEATURES,
    NANOHYBRID_V2_FEATURES,
    BM25Params,
    DatasetSplitSpec,
    PairwiseLoss,
    PipelineConfig,
    PySRConfig,
    feature_columns_for_mode,
)
from bm26.core_v2 import (
    CoreAParams,
    CoreBParams,
    CoreScorer,
    CoreV2Grids,
    HardRouteParams,
    Pos2Params,
    adversarial_queries,
    evaluate_core_configs,
    query_gate,
    query_postings,
    retrieve_core_v2,
    robust_gain,
    top_rows,
    tune_core_v2,
    verify_core_b_upper_bound,
)
from bm26.datasets import Document
from bm26.evolve import (
    DistillationData,
    RawEquation,
    deduplicate_equations,
)
from bm26.grammar import feature_symbol, parse_equation
from bm26.index import _TOKEN_RE, InvertedIndex, tokenize
from bm26.lexical_v2 import (
    REFERENCE_LADDER,
    CharGramIndex,
    LexicalV2Extractor,
    char4_grams,
    segment_max,
    window_spans,
)
from bm26.micro_v2 import MicroCrossScorer, zscore_by_query
from bm26.objectives import mean_ndcg
from bm26.pipeline import Pipeline
from bm26.static_v2 import (
    StaticCorpusIndex,
    StaticV2Extractor,
    StaticV2Scorer,
    candidate_union,
)
from bm26.v2_pipeline import FeatureSettings, V2Config, V2Pipeline
from conftest import make_dataset

FloatArray = np.ndarray[Any, np.dtype[np.float64]]


def corpus_of(*texts: str | tuple[str, str]) -> dict[str, Document]:
    """Number documents d00, d01, ...; a tuple is (title, body)."""
    corpus = {}
    for i, text in enumerate(texts):
        title, body = text if isinstance(text, tuple) else ("", text)
        corpus[f"d{i:02d}"] = Document(doc_id=f"d{i:02d}", title=title, text=body)
    return corpus


def random_corpus(seed: int = 0, n_docs: int = 60) -> dict[str, Document]:
    """Documents of 0 to 200 tokens over a small Zipfian vocabulary with stopwords."""
    rng = np.random.default_rng(seed)
    words = [*(f"word{i}" for i in range(50)), "the", "and", "of"]
    p = 1.0 / np.arange(1, len(words) + 1)
    p /= p.sum()

    def text(length: int) -> str:
        return " ".join(rng.choice(words, size=length, p=p))

    lengths = rng.integers(0, 200, size=n_docs)
    return corpus_of(*((text(int(rng.integers(0, 6))), text(int(n))) for n in lengths))


def extractor(corpus: Mapping[str, Document]) -> LexicalV2Extractor:
    return LexicalV2Extractor(InvertedIndex(corpus), corpus)


# ------------------------------------------------------------------------------- config


def test_v2_feature_schema() -> None:
    assert NANOHYBRID_V2_FEATURES[: len(LEXICAL_V2_FEATURES)] == LEXICAL_V2_FEATURES
    assert (*NANOHYBRID_V2_FEATURES, "micro_ce_z") == MICROCROSS_V2_FEATURES
    assert feature_columns_for_mode("bm26_nanohybrid_v2") == NANOHYBRID_V2_FEATURES
    assert len(FRESH_EVAL_DATASETS) == 4
    config = PipelineConfig()
    used = {s.name for s in (*config.train_datasets, *config.dev_datasets, *config.eval_datasets)}
    assert not used & {s.name for s in FRESH_EVAL_DATASETS}


def test_equations_that_differ_only_on_negative_inputs_stay_distinct() -> None:
    features = MICROCROSS_V2_FEATURES
    signed = parse_equation("bm25_norm + micro_ce_z", features)
    folded = parse_equation("bm25_norm + abs(micro_ce_z)", features)
    assert signed != folded
    assert len(deduplicate_equations([signed, folded], features)) == 2
    assert feature_symbol("ql_norm").is_nonnegative is None


# ------------------------------------------------------------------------------- core v2

QUERIES = ("word1 word7 word30", "word0", "word45 word2 the word2", "absent", "")
VERBOSE = " ".join(f"word{i}" for i in range(0, 50, 2))


def test_core_a_contains_bm25_and_core_v1() -> None:
    index = InvertedIndex(random_corpus())

    def core_v1(tf: FloatArray, idf: FloatArray, dl_ratio: FloatArray) -> FloatArray:
        result: FloatArray = idf * (tf + 1.0) / (tf + 1.0 + dl_ratio)
        return result

    for query in (*QUERIES, VERBOSE):
        bm25 = index.retrieve_bm25(query, 20)
        ours = retrieve_core_v2(index, query, CoreAParams(), 20)
        assert [d for d, _ in ours] == [d for d, _ in bm25]
        np.testing.assert_allclose([2.2 * s for _, s in ours], [s for _, s in bm25])
        old = CoreAParams(k=1.0, b=1.0, delta=1.0)
        assert [d for d, _ in retrieve_core_v2(index, query, old, 20)] == [
            d for d, _ in index.retrieve_custom_term_fn(query, 20, core_v1)
        ]


def test_core_a_saturation_is_monotone_and_bounded() -> None:
    params = CoreAParams(k=2.0, b=0.6, gamma=0.7, eta=1.3, delta=0.4, rho=-1.0)
    tf = np.arange(1.0, 30.0)
    rising = params.saturation(tf, np.ones(29), np.full(29, 0.5))
    falling = params.saturation(np.ones(29), tf / 5.0, np.full(29, 0.5))
    assert np.all(np.diff(rising) > 0)
    assert np.all(np.diff(falling) < 0)
    assert min(rising.min(), falling.min()) > 0.0
    assert max(rising.max(), falling.max()) < 1.0


def test_dirichlet_branch_equals_query_likelihood() -> None:
    index = InvertedIndex(random_corpus())
    # Every gate is open from one term on, so the control is pure Dirichlet.
    pure = HardRouteParams(tau=0.5, mu=300.0)
    for query in (*QUERIES, VERBOSE):
        expected = index.retrieve_ql_dirichlet(query, 20, 300.0)
        actual = retrieve_core_v2(index, query, pure, 20)
        assert [d for d, _ in actual] == [d for d, _ in expected]
        np.testing.assert_allclose([s for _, s in actual], [s for _, s in expected], atol=1e-12)


def test_core_b_gates_on_query_length() -> None:
    assert query_gate(0, 16.0) == 0.0
    assert query_gate(16, 16.0) == 0.5
    assert query_gate(64, 16.0) == pytest.approx(0.941, abs=1e-3)
    index = InvertedIndex(random_corpus())
    params = CoreBParams(tau=5.0, mu=400.0, lam=0.8)
    for query in (*QUERIES[:3], VERBOSE):
        postings = query_postings(index, query)
        h = 0.8 * query_gate(postings.num_terms, 5.0)
        lexical = CoreAParams().score(postings) / postings.z_a
        likelihood = HardRouteParams(tau=0.5, mu=400.0).score(postings) / postings.z_d(400.0)
        np.testing.assert_allclose(params.score(postings), (1 - h) * lexical + h * likelihood)
    closed = CoreBParams(lam=0.0)
    assert [d for d, _ in retrieve_core_v2(index, VERBOSE, closed, 20)] == [
        d for d, _ in index.retrieve_bm25(VERBOSE, 20)
    ]


def test_hard_route_switches_at_tau() -> None:
    index = InvertedIndex(random_corpus())
    route = HardRouteParams(tau=4.0, mu=250.0)
    assert [d for d, _ in retrieve_core_v2(index, "word1 word7 word30", route)] == [
        d for d, _ in index.retrieve_bm25("word1 word7 word30")
    ]
    assert [d for d, _ in retrieve_core_v2(index, "word1 word7 word30 word3", route)] == [
        d for d, _ in index.retrieve_ql_dirichlet("word1 word7 word30 word3", mu=250.0)
    ]


def test_retrieval_excludes_before_the_cutoff_and_breaks_ties_by_id() -> None:
    index = InvertedIndex(corpus_of("fox", "fox", "fox", "hen"))
    hits = retrieve_core_v2(index, "fox", CoreBParams(), 2, exclude_doc_ids=["d00", "missing"])
    assert [d for d, _ in hits] == ["d01", "d02"]
    assert top_rows(np.array([1.0, 3.0, 3.0, 2.0]), 2).tolist() == [1, 2]
    with pytest.raises(ValueError, match="non-finite"):
        top_rows(np.array([np.nan]), 1)


def test_pos2_suppresses_title_stubs() -> None:
    filler = " ".join(f"filler{i}" for i in range(30))
    corpus = corpus_of(
        ("virus", ""),
        (f"virus {filler}", filler),
        (filler, f"{filler} virus"),
        *[(filler, filler)] * 5,
    )
    index = InvertedIndex(corpus)
    base = dict(retrieve_core_v2(index, "virus", CoreAParams()))
    ungated = dict(retrieve_core_v2(index, "virus", Pos2Params(alpha=1.0, c=0.0)))
    gated = dict(retrieve_core_v2(index, "virus", Pos2Params(alpha=1.0, c=1.0)))
    # The stub gets nearly the full bonus without the gate, and nearly none with it.
    assert ungated["d00"] / base["d00"] > 1.9
    assert gated["d00"] / base["d00"] < 1.05
    # A full-length document keeps a clear bonus, larger if the term comes early.
    assert gated["d01"] / base["d01"] > 1.3
    assert gated["d01"] / base["d01"] > gated["d02"] / base["d02"]
    assert max(ungated.values()) <= index._idf[index._vocab["virus"]] * 2.0


@pytest.mark.parametrize(
    "params",
    [
        CoreBParams(),
        CoreBParams(tau=1.0, mu=50.0),
        CoreBParams(
            core_a=CoreAParams(k=0.5, b=1.0, gamma=0.4, eta=1.4, delta=1.5, rho=1.5),
            tau=8.0,
            mu=3000.0,
            lam=0.5,
        ),
    ],
)
def test_core_b_upper_bounds_hold_exhaustively(params: CoreBParams) -> None:
    # Extreme documents: single terms, heavy repetition, and one very long text.
    corpus = {
        **random_corpus(3, 80),
        **{
            f"x{i}": Document(doc_id=f"x{i}", text=text)
            for i, text in enumerate(("word49", "word49 " * 500, "word0 " * 300, VERBOSE * 20))
        },
    }
    index = InvertedIndex(corpus)
    report = verify_core_b_upper_bound(index, [*adversarial_queries(index), *QUERIES], params)
    assert report.verified
    assert report.num_scores > 1000
    assert 0.0 < report.evaluated_fraction <= 1.0


def test_upper_bound_check_detects_an_invalid_bound() -> None:
    class Broken(CoreBParams):
        def term_upper_bounds(self, postings: Any) -> FloatArray:
            result: FloatArray = 0.5 * super().term_upper_bounds(postings)
            return result

    index = InvertedIndex(random_corpus())
    report = verify_core_b_upper_bound(index, ["word40", "word1 word2"], Broken())
    assert not report.verified
    with pytest.raises(ValueError, match="nothing was verified"):
        verify_core_b_upper_bound(index, ["absent"])


def make_split(name: Any, n_queries: int = 12) -> RetrievalSplit:
    dataset = make_dataset(name, "test", n_queries=n_queries, n_docs=90)
    return RetrievalSplit(
        name=name,
        index=InvertedIndex(dataset.corpus),
        queries=dataset.queries,
        qrels=dataset.qrels,
        excluded={qid: dataset.excluded_doc_ids(qid) for qid in dataset.queries},
    )


SMALL_GRIDS = CoreV2Grids(
    k=(0.6, 2.0),
    b=(0.3, 0.9),
    gamma=(0.6,),
    eta=(0.7,),
    delta=(0.5,),
    rho=(0.5,),
    tau=(16.0, 2.0),
    mu=(1000.0, 100.0),
    lam=(1.0, 0.5),
    alpha=(0.5,),
    c=(0.15, 1.0),
)


def test_batched_tuning_metric_equals_retrieval() -> None:
    split = make_split("fiqa")
    configs: list[CoreScorer] = [CoreAParams(), CoreBParams(tau=2.0), Pos2Params()]
    expected = [
        mean_ndcg(
            split.qrels,
            {
                q: [
                    d
                    for d, _ in retrieve_core_v2(
                        split.index, t, p, 10, exclude_doc_ids=split.excluded[q]
                    )
                ]
                for q, t in split.queries.items()
            },
        )
        for p in configs
    ]
    np.testing.assert_allclose(evaluate_core_configs(split, configs), expected)


def test_robust_objective_punishes_the_worst_domain() -> None:
    reference = {"a": 0.4, "b": 0.2, "c": 0.6}
    even = {"a": 0.42, "b": 0.22, "c": 0.62}
    # A larger mean gain, bought by collapsing the easiest collection.
    uneven = {"a": 0.50, "b": 0.30, "c": 0.53}
    assert robust_gain(even, reference) == pytest.approx(0.02)
    assert np.mean(list(uneven.values())) > np.mean(list(even.values()))
    assert robust_gain(uneven, reference) < robust_gain(even, reference)


def test_tuning_never_accepts_a_losing_domain() -> None:
    splits = [make_split("nfcorpus"), make_split("fiqa")]
    tuning = tune_core_v2(splits, SMALL_GRIDS)
    assert [t.name for t in tuning.ladder] == [
        "core_a[k,b]",
        "core_a[+gamma]",
        "core_a[+eta]",
        "core_a[+delta]",
        "core_a[+rho]",
    ]
    for tuned in (*tuning.ladder, tuning.core_a):
        assert tuned.worst_gain >= -0.005
        assert tuned.robust_gain >= -1e-12
    assert set(tuning.systems) == {"core_a", "core_b", "hard_route", "pos2"}
    # No synthetic query is verbose, which the report has to reveal.
    assert set(tuning.verbose_query_share.values()) == {0.0}
    assert type(tuning).model_validate_json(tuning.model_dump_json()) == tuning
    assert tune_core_v2(splits, SMALL_GRIDS) == tuning


# --------------------------------------------------------------------------- lexical v2


def test_shared_features_match_the_v1_index() -> None:
    corpus = random_corpus(1)
    lexical = extractor(corpus)
    doc_ids = sorted(corpus, reverse=True)
    for query in (*QUERIES, VERBOSE):
        batch = lexical.extract_batch(query, doc_ids)
        rows = lexical.index.extract_features_batch(query, doc_ids)
        for name in ("bm25_norm", "early_ev", "idf_cov"):
            expected = [getattr(row, name) for row in rows]
            np.testing.assert_allclose(batch.columns[name], expected, atol=1e-9, err_msg=name)


def test_ql_and_bm25f_match_retrieval() -> None:
    corpus = random_corpus(2)
    lexical = extractor(corpus)
    index = lexical.index
    for query in ("word1 word7 word30", VERBOSE):
        idf = [index._idf[t] for t in index._resolve(query, "binary").term_ids]
        postings = query_postings(index, query)
        fielded = dict(index.retrieve_bm25f(query, 1000))
        base = dict(index.retrieve_ql_dirichlet(query, 1000, 1500.0))
        fine = dict(index.retrieve_ql_dirichlet(query, 1000, 250.0))
        for doc_id, row in zip(base, lexical.extract_features(query, list(base)), strict=True):
            assert row.bm25f_norm == pytest.approx(fielded[doc_id] / (2.2 * sum(idf)))
            assert row.ql_norm == pytest.approx(base[doc_id] / postings.z_d(1500.0))
            contrast = fine[doc_id] / postings.z_d(250.0) - row.ql_norm
            assert row.ql_contrast == pytest.approx(contrast)
            assert row.query_gate == query_gate(postings.num_terms, 16.0)


def naive_passages(index: InvertedIndex, document: Document, query: str) -> list[float]:
    tokens = _TOKEN_RE.findall(f"{document.title} {document.text}".lower())
    idf = {t: index.term_idf(t) or 0.0 for t in set(tokenize(query))}
    total = sum(idf.values())
    scores = []
    for start, stop in window_spans(len(tokens)):
        window = tokens[start:stop]
        counts = {t: window.count(t) for t in idf}
        scores.append(sum(idf[t] * c / (c + 1.2) for t, c in counts.items()) / total)
    return scores


def test_passages_match_a_naive_implementation() -> None:
    corpus = random_corpus(4)
    lexical = extractor(corpus)
    doc_ids = list(corpus)
    for query in ("word1 word7 word30", "word3 word3 word12", VERBOSE):
        for doc_id, row in zip(doc_ids, lexical.extract_features(query, doc_ids), strict=True):
            scores = naive_passages(lexical.index, corpus[doc_id], query)
            # The extractor divides by Z + 1e-9.
            assert row.max_pass_bm25 == pytest.approx(max(scores), abs=1e-8)
            assert row.pass_lift == pytest.approx(max(scores) - np.mean(scores), abs=1e-8)
            length = lexical.raw_length(lexical.index._doc_number(doc_id))
            chosen = window_spans(length).index(row.best_window_span)
            assert scores[chosen] == pytest.approx(max(scores), abs=1e-9)


def test_window_layout() -> None:
    assert window_spans(0) == [(0, 0)]
    assert window_spans(64) == [(0, 64)]
    assert window_spans(65) == [(0, 64), (1, 65)]
    assert window_spans(128) == [(0, 64), (32, 96), (64, 128)]
    assert window_spans(130) == [(0, 64), (32, 96), (64, 128), (66, 130)]


def test_passage_lift_rewards_concentration() -> None:
    filler = [f"filler{i % 40}" for i in range(256)]
    together, apart = filler.copy(), filler.copy()
    together[200:203] = ["alpha", "beta", "gamma"]
    apart[5], apart[120], apart[250] = "alpha", "beta", "gamma"
    corpus = corpus_of(" ".join(together), " ".join(apart), "alpha beta gamma")
    dense, spread, short = extractor(corpus).extract_features("alpha beta gamma", list(corpus))
    assert dense.max_pass_bm25 > spread.max_pass_bm25
    assert dense.pass_lift > spread.pass_lift
    assert dense.best_window_span[0] <= 200 < 203 <= dense.best_window_span[1]
    # One short window is as concentrated as a text can be, but earns no lift.
    assert short.pass_lift == 0.0


def test_ordered_proximity() -> None:
    corpus = corpus_of(
        "heart attack",
        "attack heart",
        "heart of the attack",
        "heart x x x x x x x x attack",
        ("the heart", "attack"),
        "heart",
        "heart x x x heart attack",
    )
    rows = extractor(corpus).extract_features("heart attack", list(corpus))
    expected = [1.0, 0.0, 1 / 3, 0.0, 0.0, 0.0, 1.0]
    np.testing.assert_allclose([r.ordered_prox for r in rows], expected, atol=1e-8)
    lexical = extractor(corpus)
    assert lexical.extract_features("heart", ["d00"])[0].ordered_prox == 0.0
    # A repeated term must be found at two different places.
    twice = lexical.extract_features("heart heart", ["d00", "d06"])
    assert [r.ordered_prox for r in twice] == pytest.approx([0.0, 1 / 4])


def test_char4_residual_only_scores_unmatched_variants() -> None:
    corpus = corpus_of(
        "vaccination policy", "vaccinated people", "vaccine", "unrelated words", "vacuum"
    )
    lexical = extractor(corpus)
    exact, variant, shorter, unrelated, accident = (
        r.char4_residual for r in lexical.extract_features("vaccination", list(corpus))
    )
    assert exact == 0.0
    assert variant > shorter > 0.0
    # "vacuum" shares only "^vac", which is below the two-gram minimum.
    assert unrelated == accident == 0.0
    # Tokens that the corpus has never seen can still match their variants.
    unseen = lexical.extract_features("vaccinations", ["d00", "d03"])
    assert unseen[0].char4_residual > 0.5
    assert unseen[1].char4_residual == 0.0
    assert unseen[0].idf_cov == 0.0


def test_char_gram_jaccard_matches_its_definition() -> None:
    vocabulary = {t: i for i, t in enumerate(("running", "runner", "runs", "cunning", "run"))}
    index = CharGramIndex(vocabulary)
    terms, values = index.similar_terms("running")
    found = dict(zip(terms.tolist(), values.tolist(), strict=True))
    assert found[0] == pytest.approx(1.0)
    grams = {t: char4_grams(t) for t in vocabulary if len(t) >= 4}
    df = {g: sum(g in s for s in grams.values()) for s in grams.values() for g in s}
    weight = {g: math.log1p((5 - n + 0.5) / (n + 0.5)) for g, n in df.items()}
    shared, union = grams["running"] & grams["cunning"], grams["running"] | grams["cunning"]
    expected = sum(weight[g] for g in shared) / sum(weight[g] for g in union)
    assert found[3] == pytest.approx(expected)
    assert 4 not in found
    assert index.similar_terms("run")[0].size == 0


def test_features_do_not_depend_on_other_candidates() -> None:
    corpus = random_corpus(5)
    lexical = extractor(corpus)
    everything = lexical.extract_features(VERBOSE, list(corpus))
    for i in (0, 17, 59):
        alone = lexical.extract_features(VERBOSE, [f"d{i:02d}"])[0]
        for name, value in alone.model_dump().items():
            assert value == pytest.approx(getattr(everything[i], name), abs=1e-12), name


def test_degenerate_queries_and_documents() -> None:
    corpus = corpus_of("", "hen", "the of and")
    lexical = extractor(corpus)
    for query in ("", "the", "absent", "hen"):
        for row in lexical.extract_features(query, list(corpus)):
            assert all(
                np.isfinite(v) for v in row.model_dump(exclude={"best_window_span"}).values()
            )
    assert lexical.extract_features("hen", []) == []
    with pytest.raises(KeyError):
        lexical.extract_features("hen", ["nope"])


def test_segment_max_handles_empty_segments() -> None:
    values = np.array([[1.0, 5.0], [3.0, 2.0], [-1.0, -2.0]])
    result = segment_max(values, np.array([0, 0, 2, 2, 3, 3]))
    np.testing.assert_array_equal(result, [[0, 0], [3, 5], [0, 0], [-1, -2], [0, 0]])


def test_reference_ladder() -> None:
    row = {"bm25_norm": 0.4, "bm25f_norm": 0.6, "early_ev": 0.1, "max_pass_bm25": 0.3}
    frame = pd.DataFrame([{**row, "ql_norm": 0.2, "query_gate": 0.25}])
    values = [float(equation(frame)[0]) for equation in REFERENCE_LADDER.values()]
    assert values == pytest.approx([0.5, 0.6, 0.9, 0.75 * 0.5 + 0.25 * 0.2 + 0.4])


# ---------------------------------------------------------------------------- static v2

SYNONYMS = {"car": 0, "automobile": 0, "doctor": 1, "physician": 1, "banana": 2, "sky": 3}


def tiny_static_model(words: Sequence[str]) -> StaticModel:
    """Word-level vectors: synonyms nearly coincide, and other words are nearly orthogonal."""
    vocabulary = {word: i + 1 for i, word in enumerate(dict.fromkeys(words))}
    tokenizer: Any = Tokenizer(WordLevel({"[UNK]": 0, **vocabulary}, unk_token="[UNK]"))  # noqa: S106
    tokenizer.normalizer = Lowercase()
    tokenizer.pre_tokenizer = Whitespace()
    vectors = np.zeros((len(vocabulary) + 1, 48), dtype=np.float32)
    for word, row in vocabulary.items():
        rng = np.random.default_rng(zlib.crc32(word.encode()))
        vectors[row] = 0.02 * rng.normal(size=48)
        axis = SYNONYMS.get(word, 4 + zlib.crc32(word.encode()) % 44)
        # Different norms verify that MaxSim compares directions only.
        vectors[row, axis] += 1.0 + 0.5 * rng.random()
    return StaticModel(vectors, tokenizer)


def static_extractor(
    corpus: Mapping[str, Document], *extra: str
) -> tuple[StaticV2Scorer, LexicalV2Extractor, StaticV2Extractor]:
    words = [w for d in corpus.values() for w in _TOKEN_RE.findall(d.full_text.lower())]
    scorer = StaticV2Scorer("tiny", model=tiny_static_model([*words, *extra, *SYNONYMS]))
    lexical = extractor(corpus)
    return scorer, lexical, StaticV2Extractor(scorer, lexical, corpus)


def test_residual_maxsim_ignores_exact_matches_and_finds_synonyms() -> None:
    corpus = corpus_of("car", "automobile", "banana", "car automobile", "")
    _, lexical, static = static_extractor(corpus)
    batch = lexical.extract_batch("car", list(corpus))
    exact, synonym, other, both, empty = static.extract_batch("car", list(corpus), batch)[
        "static_res_maxsim"
    ]
    assert exact == both == other == empty == 0.0
    assert synonym > 0.9
    # A synonym counts even if the corpus lacks the query word itself.
    corpus = corpus_of("physician", "banana")
    _, lexical, static = static_extractor(corpus)
    batch = lexical.extract_batch("doctor", list(corpus))
    rows = static.extract_features("doctor", list(corpus), batch)
    assert rows[0].static_res_maxsim > 0.9
    assert rows[1].static_res_maxsim == 0.0


def test_residual_maxsim_matches_its_definition() -> None:
    corpus = corpus_of("car sky", "automobile physician sky", "banana doctor")
    scorer, lexical, static = static_extractor(corpus)
    query = "car doctor sky"
    batch = lexical.extract_batch(query, list(corpus))
    actual = static.extract_batch(query, list(corpus), batch)["static_res_maxsim"]
    tokens, mass = batch.query.tokens, batch.query.mass
    for j, document in enumerate(corpus.values()):
        words = tokenize(document.text)
        expected = 0.0
        for token, weight in zip(tokens, mass, strict=True):
            if token not in words:
                best = float((scorer.encode([token]) @ scorer.encode(words).T).max())
                expected += weight * max(0.0, (best - 0.25) / 0.75)
        assert actual[j] == pytest.approx(expected / mass.sum(), abs=1e-6)


def test_static_cosines_match_direct_encoding() -> None:
    corpus = random_corpus(6)
    scorer, lexical, static = static_extractor(corpus)
    for query in ("word1 word7 word30", VERBOSE):
        batch = lexical.extract_batch(query, list(corpus))
        columns = static.extract_batch(query, list(corpus), batch)
        vector = scorer.encode([query])[0]
        for i, document in enumerate(corpus.values()):
            tokens = _TOKEN_RE.findall(f"{document.title} {document.text}".lower())
            title = len(_TOKEN_RE.findall(document.title.lower()))
            passages = [" ".join(tokens[a:b]) for a, b in window_spans(len(tokens))]
            start, stop = batch.best_window[i]
            texts = [" ".join(tokens), " ".join(tokens[: title + 48]), " ".join(tokens[start:stop])]
            expected = scorer.encode(texts) @ vector
            names = ("static_cos", "static_lead_cos", "static_best_pass_cos")
            for name, value in zip(names, expected, strict=True):
                assert columns[name][i] == pytest.approx(value, abs=1e-5), name
            highest = float((scorer.encode(passages) @ vector).max())
            assert columns["static_max_win_cos"][i] == pytest.approx(highest, abs=1e-5)
            assert columns["static_max_win_cos"][i] >= columns["static_best_pass_cos"][i]


def test_static_scorer_honors_weights_and_token_mapping() -> None:
    plain = tiny_static_model(["car", "sky"])
    size = plain.embedding.shape[0]
    mapping, weights = np.arange(size)[::-1].copy(), np.linspace(0.5, 2.0, size)
    model = StaticModel(
        plain.embedding, plain.tokenizer, weights=weights, token_mapping=mapping, max_length=None
    )
    scorer = StaticV2Scorer("tiny", model=model)
    np.testing.assert_allclose(scorer.table, plain.embedding[mapping] * weights[:, None], rtol=1e-6)
    ids, offsets = scorer.tokenize(["car sky", "", "car"])
    assert offsets.tolist() == [0, 2, 2, 3]
    pooled = scorer.table[ids[:2]].sum(axis=0)
    np.testing.assert_allclose(
        scorer.encode(["car sky"])[0], pooled / np.linalg.norm(pooled), atol=1e-5
    )
    with pytest.raises(ValueError, match="theta"):
        StaticV2Scorer("tiny", model=model, theta=1.0)


def test_static_retrieval_excludes_identical_ids_and_union_deduplicates() -> None:
    corpus = corpus_of("car", "automobile", "automobile", "banana", "")
    scorer, _, _ = static_extractor(corpus)
    neighbors = StaticCorpusIndex(scorer, corpus)
    assert neighbors.matrix.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(neighbors.matrix[:4], axis=1), 1.0, atol=1e-6)
    assert [d for d, _ in neighbors.retrieve("car", 3)] == ["d00", "d01", "d02"]
    # The excluded document makes room for another one, and empty texts never appear.
    near = [d for d, _ in neighbors.retrieve("car", 3, exclude_doc_ids=["d00"])]
    assert near == ["d01", "d02", "d03"]
    assert "d04" not in [d for d, _ in neighbors.retrieve("car", 10)]
    assert neighbors.retrieve("", 3) == []
    lexical = [d for d, _ in InvertedIndex(corpus).retrieve_bm25("car")]
    assert candidate_union(lexical, near) == ["d00", "d01", "d02", "d03"]
    assert candidate_union(lexical, ["d00", *near], ["d00"]) == ["d01", "d02", "d03"]


# ----------------------------------------------------------------------------- micro v2


def test_zscore_is_computed_within_queries() -> None:
    z = zscore_by_query(["a", "b", "a", "b", "c"], np.array([1.0, 5.0, 3.0, 5.0, 9.0]))
    np.testing.assert_allclose(z, [-1.0, 0.0, 1.0, 0.0, 0.0])


def test_micro_scorer_requests_raw_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeCrossEncoder:
        def __init__(self, name: str, **options: Any) -> None:
            seen.update(options, name=name)

        def predict(self, pairs: list[tuple[str, str]], **_: Any) -> FloatArray:
            return np.array([float(len(d)) for _, d in pairs])

    module = SimpleNamespace(CrossEncoder=FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    scorer = MicroCrossScorer()
    assert seen["name"] == "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    assert type(seen["activation_fn"]).__name__ == "Identity"
    assert scorer.score_pairs([("q", "abc"), ("q", "a")]).tolist() == [3.0, 1.0]
    assert scorer.score_pairs([]).size == 0
    monkeypatch.setattr(FakeCrossEncoder, "predict", lambda *_, **__: np.array([np.nan]))
    with pytest.raises(ValueError, match="finite logit"):
        scorer.score_pairs([("q", "d")])


# ------------------------------------------------------------------------- v2 pipeline


class OverlapMicro:
    """Counts shared tokens in place of a cross-encoder."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> FloatArray:
        return np.array([float(len(set(tokenize(q)) & set(tokenize(d)))) for q, d in pairs])


def tiny_static_factory(model_name: str, *, theta: float) -> StaticV2Scorer:
    words = [f"topic{i}{c}" for i in range(12) for c in "ab"] + [f"filler{i}" for i in range(60)]
    return StaticV2Scorer(model_name, model=tiny_static_model(words), theta=theta)


def v2_search(
    data: DistillationData, _config: PySRConfig, _loss: PairwiseLoss, _seed: int
) -> list[RawEquation]:
    texts = ["bm25_norm", "bm25_norm + 0.5 * early_ev", "0.7 * max_pass_bm25 + ql_norm"]
    if "static_cos" in data.features:
        texts.append("bm25_norm + 0.4 * static_res_maxsim + static_cos")
    if "micro_ce_z" in data.features:
        texts.append("bm25_norm + 0.2 * micro_ce_z")
    assert data.prefactor == sp.Integer(1)
    return [RawEquation(equation=text, loss=1.0) for text in texts]


@pytest.fixture
def v2_options(pipeline_options: dict[str, Any]) -> dict[str, Any]:
    return {
        "load_dataset": pipeline_options["load_dataset"],
        "static_factory": tiny_static_factory,
        "micro_factory": OverlapMicro,
        "search": v2_search,
    }


@pytest.fixture
def v2_config() -> V2Config:
    return V2Config(
        fresh_datasets=(DatasetSplitSpec(name="cqadupstack-physics", split="test"),),
        n_lexical=30,
        n_static=15,
        core_grids=SMALL_GRIDS,
    )


@pytest.fixture
def prepared(pipeline_config: PipelineConfig, pipeline_options: dict[str, Any]) -> PipelineConfig:
    """A configuration whose v1 pools exist, without any target pool."""
    sources = pipeline_config.model_copy(update={"eval_datasets": ()})
    Pipeline(sources, **pipeline_options).prepare()
    return pipeline_config


def test_v2_pipeline_end_to_end(
    prepared: PipelineConfig, v2_config: V2Config, v2_options: dict[str, Any]
) -> None:
    pipeline = V2Pipeline(prepared, v2_config, **v2_options)
    with pytest.raises(FileNotFoundError, match="v2-core"):
        pipeline.evolve()
    with pytest.raises(FileNotFoundError, match="v2-evolve"):
        pipeline.evaluate()
    report = pipeline.run(n_resamples=100)

    assert [(g.group, len(g.datasets)) for g in report.groups] == [
        ("legacy", 2),
        ("fresh", 1),
        ("combined", 3),
    ]
    combined = {s.system: s for s in report.groups[-1].systems}
    learned = {
        f"{model}_{suffix}"
        for model in ("ridge", "pairwise_logistic", "lightgbm_regressor", "lightgbm_lambdarank")
        for suffix in ("lexical_v2", "nanohybrid_v2", "microcross_v2")
    }
    core = {f"bm26_{f}_v2" for f in ("core_a", "core_b", "hard_route", "pos2")}
    equations = {"bm26_lexical_v2", "bm26_nanohybrid_v2", "bm26_microcross_v2"}
    assert {"bm25", "bm25f"} | learned | core | equations | set(REFERENCE_LADDER) == set(combined)
    assert combined["bm25"].comparison is None

    for dataset in report.datasets:
        assert dataset.num_queries == 12
        assert dataset.oracle_bm25_50 <= dataset.oracle_bm25_100 + 1e-12
        for name in equations | learned:
            assert dataset.systems[name].ndcg_at_10 <= dataset.oracle_union + 1e-9
        assert all(dataset.p_holm[s] >= c.p_value for s, c in dataset.comparisons.items())
    for name, macro in combined.items():
        values = [d.systems[name].ndcg_at_10 for d in report.datasets]
        assert macro.ndcg_at_10 == pytest.approx(np.mean(values))
    assert report.latency_ms["lexical_features"] > 0.0

    text = (pipeline.root / "report_v2.md").read_text()
    assert "## Legacy-2 macro average" in text
    assert "## Combined-3 macro average" in text
    assert json.loads((pipeline.root / "results_v2.json").read_text())["groups"]

    # A second process reproduces everything from the caches, without any model.
    def forbidden(*_: Any, **__: Any) -> Any:
        raise AssertionError("cached micro scores should have been used")

    again = V2Pipeline(prepared, v2_config, **{**v2_options, "micro_factory": forbidden})
    assert again.evaluate(n_resamples=100).datasets == report.datasets


def test_enrichment_keeps_teacher_labels(
    prepared: PipelineConfig, v2_config: V2Config, v2_options: dict[str, Any]
) -> None:
    pipeline = V2Pipeline(prepared, v2_config, **v2_options)
    spec = prepared.train_datasets[0]
    path = prepared.artifacts_dir / "pools" / f"{spec.name}-{spec.split}.parquet"
    before = path.read_bytes()
    source = pd.read_parquet(path)
    frame = pipeline.enrich_source(spec)
    keys = ["query_id", "doc_id", "teacher_logit", "bm25"]
    pd.testing.assert_frame_equal(frame[keys], source[keys])
    assert {*MICROCROSS_V2_FEATURES, "micro_ce"} <= set(frame.columns)
    assert not frame.isna().any(axis=None)
    # The v1 cache is an input and stays untouched.
    assert path.read_bytes() == before


def test_enrichment_rejects_a_changed_corpus(
    prepared: PipelineConfig, v2_config: V2Config, v2_options: dict[str, Any]
) -> None:
    load: Callable[..., Any] = v2_options["load_dataset"]

    def changed(spec: DatasetSplitSpec, **options: Any) -> Any:
        dataset = load(spec, **options)
        extra = Document(doc_id="zzz", text="topic1a " * 400)
        return dataset.model_copy(update={"corpus": {**dataset.corpus, "zzz": extra}})

    pipeline = V2Pipeline(prepared, v2_config, **{**v2_options, "load_dataset": changed})
    with pytest.raises(ValueError, match="does not match the loaded corpus"):
        pipeline.enrich_source(prepared.train_datasets[0])


def test_v1_pools_keep_their_own_settings(
    prepared: PipelineConfig, v2_config: V2Config, v2_options: dict[str, Any]
) -> None:
    # The default configuration differs from the one that built the pools, as on Colab.
    other = prepared.model_copy(update={"bm25": BM25Params(k1=2.0), "top_k_candidates": 77})
    frame = V2Pipeline(other, v2_config, **v2_options).enrich_source(prepared.dev_datasets[0])
    assert len(frame) > 0


def test_targets_are_read_after_locking_only(
    prepared: PipelineConfig, v2_config: V2Config, v2_options: dict[str, Any]
) -> None:
    sources = {s.name for s in (*prepared.train_datasets, *prepared.dev_datasets)}
    load: Callable[..., Any] = v2_options["load_dataset"]

    def guarded(spec: DatasetSplitSpec, **options: Any) -> Any:
        assert spec.name in sources, "target data leaked into development"
        return load(spec, **options)

    config = v2_config.model_copy(update={"dev_pools": "union"})
    pipeline = V2Pipeline(prepared, config, **{**v2_options, "load_dataset": guarded})
    pipeline.core()
    pipeline.evolve(("bm26_lexical_v2",))
    assert set(pipeline.load_systems().equations) == {"bm26_lexical_v2"}
    assert pipeline.load_systems().dev_pools == {"bm26_lexical_v2": "union"}
    assert (pipeline.root / "pools" / "dev").is_dir()


def test_lock_file_guards_equations_and_models(
    prepared: PipelineConfig, v2_config: V2Config, v2_options: dict[str, Any]
) -> None:
    pipeline = V2Pipeline(prepared, v2_config, **v2_options)
    pipeline.core()
    pipeline.evolve(("bm26_lexical_v2",))
    features = FeatureSettings(static_model="other/model")
    other = V2Pipeline(prepared, v2_config.model_copy(update={"features": features}), **v2_options)
    with pytest.raises(ValueError, match="other/model"):
        other.load_systems()
    payload = json.loads(pipeline.frozen_path.read_text())
    payload["systems"]["equations"]["bm26_lexical_v2"]["expression"] = "early_ev"
    pipeline.frozen_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="modified after it was locked"):
        pipeline.load_systems()


def test_fresh_datasets_must_be_untouched(v2_config: V2Config) -> None:
    for name in ("cqadupstack-android", "scifact"):
        spec = DatasetSplitSpec.model_validate({"name": name, "split": "test"})
        with pytest.raises(ValueError, match="overlap"):
            V2Pipeline(PipelineConfig(), v2_config.model_copy(update={"fresh_datasets": (spec,)}))
    with pytest.raises(ValueError, match="twice"):
        V2Config(fresh_datasets=(FRESH_EVAL_DATASETS[0],) * 2)


def test_micro_model_is_optional(
    prepared: PipelineConfig, v2_config: V2Config, v2_options: dict[str, Any]
) -> None:
    config = v2_config.model_copy(update={"features": FeatureSettings(micro_model=None)})
    pipeline = V2Pipeline(prepared, config, **v2_options)
    assert "micro_ce_z" not in pipeline.enrich_source(prepared.train_datasets[0])
    assert config.modes == ("bm26_lexical_v2", "bm26_nanohybrid_v2")
    with pytest.raises(ValueError, match="unavailable"):
        pipeline.evolve(("bm26_microcross_v2",))


def test_v2_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    prepared: PipelineConfig,
    v2_options: dict[str, Any],
) -> None:
    monkeypatch.setattr(cli, "V2Pipeline", partial(V2Pipeline, **v2_options))
    path = tmp_path / "config.json"
    path.write_text(prepared.model_dump_json())
    run = partial(CliRunner().invoke, cli.app)
    for command in (
        ["v2-core"],
        ["v2-evolve", "--mode", "bm26_lexical_v2", "--no-micro"],
        ["v2-eval", "--no-micro", "--resamples", "20"],
        ["v2", "eval", "--no-micro", "--resamples", "20", "--first-stage", "core_b"],
    ):
        result = run(["--config", str(path), *command])
        assert result.exit_code == 0, (command, result.output, result.exception)
    assert (prepared.artifacts_dir / "v2" / "report_v2.md").exists()
    assert run(["v2-evolve", "--mode", "bm26_core"]).exit_code != 0
    assert run(["v2-eval", "--first-stage", "nope"]).exit_code != 0
    assert "v2-run" in run(["--help"]).output
