"""Index, classical baselines, and features checked against independent arithmetic."""

import math
from collections import Counter
from collections.abc import Callable, Mapping

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from bm26.config import (
    BM25_PLUS_FEATURES,
    CORE_FEATURES,
    POS_FEATURES,
    PURE_LEXICAL_FEATURES,
    BM25Params,
    CandidatePoolConfig,
    QueryWeighting,
)
from bm26.datasets import Document
from bm26.index import (
    InvertedIndex,
    LexicalFeatures,
    LgdLambda,
    PostingPlan,
    tokenize,
    tokenize_with_positions,
)

# (title, body) by document; note the stopwords and the document without a title.
TEXTS = {
    "d1": ("red fox", "the red fox jumps over a lazy dog"),
    "d2": ("", "red red wine and cheese"),
    "d3": ("blue sky", "fox fox fox hunting in the blue night sky with dogs"),
    "d4": ("cooking", "pasta recipes"),
}
QUERY = "red fox red unicorn"
K1, B = 1.2, 0.75


Ranking = list[tuple[str, float]]


def make_index(texts: Mapping[str, tuple[str, str]]) -> InvertedIndex:
    return InvertedIndex(
        {d: Document(doc_id=d, title=title, text=body) for d, (title, body) in texts.items()}
    )


def body_index(**bodies: str) -> InvertedIndex:
    return make_index({doc_id: ("", body) for doc_id, body in bodies.items()})


@pytest.fixture(scope="module")
def index() -> InvertedIndex:
    return make_index(TEXTS)


class Reference:
    """Direct dictionary-based statistics for the corpus above."""

    def __init__(self) -> None:
        self.title = {d: Counter(tokenize(t)) for d, (t, _) in TEXTS.items()}
        self.body = {d: Counter(tokenize(b)) for d, (_, b) in TEXTS.items()}
        self.tf = {d: self.title[d] + self.body[d] for d in TEXTS}
        self.dl = {d: self.tf[d].total() for d in TEXTS}
        self.avgdl = sum(self.dl.values()) / len(TEXTS)

    def idf(self, term: str) -> float:
        df = sum(term in tf for tf in self.tf.values())
        return math.log((len(TEXTS) + 1) / (df + 0.5))

    def rank(
        self,
        term_score: Callable[[str, str], float],
        doc_score: Callable[[str], float] = lambda d: 0.0,
    ) -> Ranking:
        scores = {
            d: sum(term_score(t, d) for t in ("red", "fox") if self.tf[d][t]) + doc_score(d)
            for d in TEXTS
            if self.tf[d]["red"] or self.tf[d]["fox"]
        }
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


REF = Reference()


def assert_ranking(actual: Ranking, expected: Ranking) -> None:
    assert [d for d, _ in actual] == [d for d, _ in expected]
    assert [s for _, s in actual] == pytest.approx([s for _, s in expected])


def bm25_term(term: str, doc: str, delta: float = 0.0) -> float:
    tf = REF.tf[doc][term]
    norm = K1 * (1 - B + B * REF.dl[doc] / REF.avgdl)
    return REF.idf(term) * ((K1 + 1) * tf / (tf + norm) + delta)


# ---------------------------------------------------------------------------- analysis


def test_tokenizer_keeps_original_positions() -> None:
    assert tokenize_with_positions("Red and the FOX-2") == [("red", 0), ("fox", 3), ("2", 4)]
    assert tokenize("to be or not") == ["not"]
    assert tokenize("to be", remove_stopwords=False) == ["to", "be"]


def test_statistics(index: InvertedIndex) -> None:
    assert index.num_docs == 4
    assert index.avgdl == pytest.approx(REF.avgdl)
    assert index.term_idf("fox") == pytest.approx(REF.idf("fox"))
    assert index.term_idf("unicorn") is None
    assert index.collection_frequency("fox") == 5
    assert index.collection_frequency("unicorn") == 0


def test_empty_corpus_is_rejected_and_empty_documents_are_allowed() -> None:
    with pytest.raises(ValueError, match="empty corpus"):
        InvertedIndex({})
    index = body_index(a="", b="the of")
    assert index.retrieve_bm25("anything", 5) == []
    assert index.extract_features("anything", "a").bm25 == 0.0


# --------------------------------------------------------------------------- baselines


def test_bm25(index: InvertedIndex) -> None:
    assert_ranking(index.retrieve_bm25(QUERY, 10, BM25Params(k1=K1, b=B)), REF.rank(bm25_term))


def test_bm25_plus(index: InvertedIndex) -> None:
    expected = REF.rank(lambda t, d: bm25_term(t, d, delta=0.7))
    assert_ranking(index.retrieve_bm25_plus(QUERY, 10, K1, B, 0.7), expected)


def test_bm25l(index: InvertedIndex) -> None:
    def term(t: str, d: str) -> float:
        c = REF.tf[d][t] / (1 - B + B * REF.dl[d] / REF.avgdl) + 0.5
        return REF.idf(t) * (K1 + 1) * c / (K1 + c)

    assert_ranking(index.retrieve_bm25l(QUERY, 10, K1, B, 0.5), REF.rank(term))


def test_ql_dirichlet_equals_full_likelihood_up_to_a_constant(index: InvertedIndex) -> None:
    mu = 50.0
    total = sum(REF.dl.values())
    p = {t: sum(tf[t] for tf in REF.tf.values()) / total for t in ("red", "fox")}

    def log_likelihood(d: str) -> float:
        return sum(math.log((REF.tf[d][t] + mu * p[t]) / (REF.dl[d] + mu)) for t in p)

    constant = sum(math.log(value) for value in p.values())
    expected = REF.rank(lambda t, d: 0.0, lambda d: log_likelihood(d) - constant)
    assert_ranking(index.retrieve_ql_dirichlet(QUERY, 10, mu), expected)


def test_ql_dirichlet_returns_matches_with_negative_scores() -> None:
    index = body_index(long="fox " + "filler " * 200, short="fox fox fox")
    scores = dict(index.retrieve_ql_dirichlet("fox", 10, 10.0))
    assert set(scores) == {"long", "short"}
    assert scores["long"] < 0.0


def test_bm25f(index: InvertedIndex) -> None:
    w_title, b_title, w_body, b_body = 3.0, 0.4, 1.0, 0.8

    def field(counts: dict[str, Counter[str]], d: str, t: str, weight: float, b: float) -> float:
        average = sum(c.total() for c in counts.values()) / len(counts)
        return weight * counts[d][t] / (1 - b + b * counts[d].total() / average)

    def term(t: str, d: str) -> float:
        tf = field(REF.title, d, t, w_title, b_title) + field(REF.body, d, t, w_body, b_body)
        return REF.idf(t) * (K1 + 1) * tf / (K1 + tf)

    actual = index.retrieve_bm25f(QUERY, 10, K1, w_title, b_title, w_body, b_body)
    assert_ranking(actual, REF.rank(term))


def test_bm25f_with_full_length_normalization_and_missing_titles() -> None:
    index = make_index({"a": ("", "fox"), "b": ("fox", "")})
    scores = index.retrieve_bm25f("fox", 10, b_title=1.0, b_body=1.0)
    assert [d for d, _ in scores] == ["b", "a"]


@pytest.mark.parametrize(
    ("weighting", "weight"), [("binary", 1.0), ("log_qtf", 1 + math.log(2)), ("raw_qtf", 2.0)]
)
def test_query_weighting(index: InvertedIndex, weighting: QueryWeighting, weight: float) -> None:
    expected = REF.rank(lambda t, d: bm25_term(t, d) * (weight if t == "red" else 1.0))
    assert_ranking(index.retrieve_bm25(QUERY, 10, weighting=weighting), expected)


def test_invalid_parameters_are_rejected(index: InvertedIndex) -> None:
    with pytest.raises(ValidationError):
        index.retrieve_bm25_plus("red", 10, k1=-1.0)
    with pytest.raises(ValueError, match="delta"):
        index.retrieve_bm25l("red", 10, delta=-1.0)
    with pytest.raises(ValueError, match="mu"):
        index.retrieve_ql_dirichlet("red", 10, mu=0.0)
    with pytest.raises(ValueError, match="weights"):
        index.retrieve_bm25f("red", 10, w_title=0.0)
    with pytest.raises(ValueError, match="top_k"):
        index.retrieve_bm25("red", 0)


# ------------------------------------------------------------- custom terms and ranking


def test_custom_term_fn_searches_the_full_index(index: InvertedIndex) -> None:
    actual = index.retrieve_custom_term_fn(QUERY, 10, lambda tf, idf, dl: idf * tf / (tf + dl))
    expected = REF.rank(
        lambda t, d: REF.idf(t) * REF.tf[d][t] / (REF.tf[d][t] + REF.dl[d] / REF.avgdl)
    )
    assert_ranking(actual, expected)


def test_custom_term_fn_accepts_constants_and_negative_scores(index: InvertedIndex) -> None:
    actual = index.retrieve_custom_term_fn("red fox", 10, lambda tf, idf, dl: -1.0)
    assert actual == [("d2", -1.0), ("d3", -1.0), ("d1", -2.0)]


def test_custom_term_fn_rejects_non_finite_scores(index: InvertedIndex) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        index.retrieve_custom_term_fn("red", 10, lambda tf, idf, dl: np.full_like(tf, np.nan))


def test_ties_are_broken_by_doc_id_at_every_cutoff() -> None:
    bodies = {f"d{i:02d}": "same text" for i in range(20)}
    index = body_index(**dict(reversed(bodies.items())), best="same same text")
    full = [d for d, _ in index.retrieve_bm25("same", 100)]
    assert full == ["best", *sorted(bodies)]
    for k in range(1, 22):
        assert [d for d, _ in index.retrieve_bm25("same", k)] == full[:k]


def test_exclusion_happens_before_the_cutoff(index: InvertedIndex) -> None:
    first, second = (d for d, _ in index.retrieve_bm25("red fox", 2))
    hits = index.retrieve_bm25("red fox", 1, exclude_doc_ids=[first, "not-indexed"])
    assert [d for d, _ in hits] == [second]


# ---------------------------------------------------------------------------- features


def test_feature_schema_covers_experiment_modes() -> None:
    assert {*PURE_LEXICAL_FEATURES, *BM25_PLUS_FEATURES} <= set(LexicalFeatures.model_fields)


def test_feature_values(index: InvertedIndex) -> None:
    features = index.extract_features(QUERY, "d1")
    red, fox = REF.idf("red"), REF.idf("fox")
    dl_ratio = REF.dl["d1"] / REF.avgdl
    assert features.bm25 == pytest.approx(dict(index.retrieve_bm25(QUERY, 10))["d1"])
    assert features.bm25_norm == pytest.approx(features.bm25 / ((K1 + 1) * (red + fox)))
    assert features.logtf_norm == pytest.approx(math.log(3))
    assert features.sat_tf_norm == pytest.approx(2 / 3)
    assert features.cov == 1.0
    assert features.harm_prox == pytest.approx(1.0)
    assert (features.idf_cov, features.title_cov) == pytest.approx((1.0, 1.0))
    assert features.early_ev == pytest.approx((red + fox * 32 / 33) / (red + fox))
    assert features.dl_ratio == pytest.approx(dl_ratio)
    assert features.log_dl == pytest.approx(math.log1p(dl_ratio))


def test_partial_match_is_normalized_by_known_query_mass(index: InvertedIndex) -> None:
    features = index.extract_features("red fox", "d2")
    red, fox = REF.idf("red"), REF.idf("fox")
    assert features.cov == 0.5
    assert features.idf_cov == pytest.approx(red / (red + fox))
    assert features.title_cov == features.harm_prox == 0.0


def test_out_of_vocabulary_terms_do_not_change_features(index: InvertedIndex) -> None:
    assert index.extract_features("red fox", "d1") == index.extract_features(
        "zzz red fox unicorn", "d1"
    )


def test_early_evidence_places_the_body_after_the_title() -> None:
    index = make_index({"a": ("the big title", "fox"), "b": ("", "fox")})
    assert index.extract_features("fox", "a").early_ev == pytest.approx(32 / 35)
    assert index.extract_features("fox", "b").early_ev == pytest.approx(1.0)


@pytest.mark.parametrize("weighting", ["binary", "log_qtf", "raw_qtf"])
def test_normalized_features_are_bounded(index: InvertedIndex, weighting: QueryWeighting) -> None:
    for doc_id in TEXTS:
        row = index.extract_features("red red fox blue sky dog", doc_id, weighting=weighting)
        for name in ("bm25_norm", "sat_tf_norm", "cov", "idf_cov", "title_cov", "harm_prox"):
            assert 0.0 <= getattr(row, name) <= 1.0
        assert 0.0 <= row.early_ev <= row.idf_cov


def test_unmatched_and_unknown_queries_give_zero_evidence(index: InvertedIndex) -> None:
    for query in ("red fox", "unicorn", "the of", ""):
        row = index.extract_features(query, "d4").model_dump()
        assert all(v == 0.0 for k, v in row.items() if k not in {"dl_ratio", "log_dl"})
    with pytest.raises(KeyError, match="nope"):
        index.extract_features("red", "nope")


def test_phrases_do_not_cross_the_title_body_boundary() -> None:
    index = make_index({"split": ("red", "fox"), "whole": ("", "red fox")})
    split = index.extract_features("red fox", "split")
    assert split.ordered_bigram_cov == split.harm_prox == 0.0
    assert split.cov == 1.0
    assert index.extract_features("red fox", "whole").ordered_bigram_cov == 1.0


def test_phrases_do_not_jump_over_stopwords() -> None:
    index = body_index(gap="red and fox", literal="red fox", reverse="fox red")
    gap = index.extract_features("red fox", "gap")
    assert gap.ordered_bigram_cov == 0.0
    assert gap.harm_prox == pytest.approx(0.5)
    assert index.extract_features("red and fox", "gap").ordered_bigram_cov == 1.0
    reverse = index.extract_features("red fox", "reverse")
    assert reverse.ordered_bigram_cov == 0.0
    assert reverse.harm_prox == pytest.approx(1.0)


def test_harmonic_proximity_is_monotone() -> None:
    index = body_index(single="red", far="red x x fox", near="red fox")
    values = [index.extract_features("red fox", d).harm_prox for d in ("single", "far", "near")]
    assert values == pytest.approx([0.0, 1 / 3, 1.0])
    assert index.extract_features("red", "single").harm_prox == 0.0


def test_proximity_uses_the_closest_occurrences_and_distinct_tokens() -> None:
    index = body_index(a="red x x x fox x red x x fox", b="bye", c="bye x bye")
    assert index.extract_features("red fox", "a").harm_prox == pytest.approx(1 / 2)
    assert index.extract_features("bye bye", "b").harm_prox == 0.0
    assert index.extract_features("bye bye", "c").harm_prox == pytest.approx(1 / 2)


# ------------------------------------------------------------------- candidate pools


@pytest.fixture(scope="module")
def large_index() -> InvertedIndex:
    rng = np.random.default_rng(0)
    vocabulary = ["red", "fox", "wine", "sky", "dog", "cat"]
    return body_index(
        **{
            f"d{i:04d}": " ".join(rng.choice(vocabulary, size=int(rng.integers(3, 40))))
            for i in range(1500)
        }
    )


def test_diversified_pool_meets_quotas(large_index: InvertedIndex) -> None:
    pool = large_index.build_diversified_candidates("red fox", "q1")
    assert Counter(c.source for c in pool) == {
        "bm25": 50,
        "bm25_alt": 15,
        "ql_dirichlet": 15,
        "bm25_deep": 10,
        "random": 10,
    }
    assert len({c.doc_id for c in pool}) == 100
    ranked = [d for d, _ in large_index.retrieve_bm25("red fox", 1500)]
    assert [c.doc_id for c in pool[:50]] == ranked[:50]
    assert all(100 <= ranked.index(c.doc_id) < 1000 for c in pool if c.source == "bm25_deep")
    assert {c.doc_id for c in pool} <= set(ranked)


def test_diversified_pool_is_deterministic_per_query_and_seed(large_index: InvertedIndex) -> None:
    build = large_index.build_diversified_candidates
    assert build("red fox", "q1") == build("red fox", "q1")
    assert build("red fox", "q1") != build("red fox", "q2")
    assert build("red fox", "q1") != build("red fox", "q1", CandidatePoolConfig(seed=7))


def test_diversified_pool_excludes_the_query_document(large_index: InvertedIndex) -> None:
    top = large_index.retrieve_bm25("red fox", 1)[0][0]
    pool = large_index.build_diversified_candidates("red fox", top)
    assert top not in {c.doc_id for c in pool}
    assert len(pool) == 100
    kept = large_index.build_diversified_candidates("red fox", top, exclude_identical_ids=False)
    assert kept[0].doc_id == top


def test_diversified_pool_refills_and_is_limited_by_matches() -> None:
    # 95 matches: no deep candidates exist, so the pool takes every match.
    index = body_index(**{f"d{i:03d}": "fox " * (i + 1) for i in range(95)}, other="wine")
    pool = index.build_diversified_candidates("fox", "q")
    assert {c.doc_id for c in pool} == {f"d{i:03d}" for i in range(95)}
    config = CandidatePoolConfig(
        n_bm25=10, n_bm25_alt=0, n_ql_dirichlet=0, n_bm25_deep=10, n_random=0
    )
    refilled = index.build_diversified_candidates("fox", "q", config)
    assert Counter(c.source for c in refilled) == {"bm25": 10, "refill": 10}


# ---------------------------------------------------------------------- term segments


def test_term_segments_reproduce_full_index_scores(index: InvertedIndex) -> None:
    queries = {"q1": QUERY, "q2": "blue dog"}
    candidates = [("q1", "d1"), ("q1", "d4"), ("q1", "d2"), ("q2", "d3"), ("q2", "d1")]
    segments = index.extract_term_segments(candidates, queries, weighting="raw_qtf")
    assert segments.doc_offsets.tolist() == [0, 2, 2, 3, 4, 5]
    assert segments.tf.tolist() == [2.0, 2.0, 2.0, 2.0, 1.0]
    assert segments.query_weight.tolist() == [2.0, 1.0, 2.0, 1.0, 1.0]

    norm = K1 * (1 - B + B * segments.dl_ratio)
    rows = segments.query_weight * segments.idf * (K1 + 1) * segments.tf / (segments.tf + norm)
    for i, (qid, doc_id) in enumerate(candidates):
        score = rows[segments.doc_offsets[i] : segments.doc_offsets[i + 1]].sum()
        expected = dict(index.retrieve_bm25(queries[qid], 10, weighting="raw_qtf"))
        assert score == pytest.approx(expected.get(doc_id, 0.0))


def test_term_segments_of_no_candidates(index: InvertedIndex) -> None:
    segments = index.extract_term_segments([], {})
    assert segments.tf.size == 0
    assert segments.doc_offsets.tolist() == [0]


# ------------------------------------------------------------------ zero-join primitives


def burst(term: str) -> float:
    counts = [tf[term] for tf in REF.tf.values() if tf[term]]
    return math.log(sum(counts) / len(counts))


def test_burstiness_is_the_log_mean_frequency_in_matching_documents(index: InvertedIndex) -> None:
    assert index.term_burstiness("fox") == pytest.approx(math.log(5 / 2))
    assert index.term_burstiness("pasta") == 0.0
    assert index.term_burstiness("unicorn") is None


def test_positional_frequency_decays_and_is_quantized_to_one_byte() -> None:
    # Title positions come first: "fox" sits at reading positions 1, 4, and 5.
    index = make_index({"a": ("red fox", "the big fox fox"), "b": ("", "fox")})
    segments = index.extract_term_segments([("q", "a"), ("q", "b")], {"q": "fox"})
    exact = 32 / 33 + 32 / 36 + 32 / 37
    assert segments.tf_pos[0] == pytest.approx(exact, abs=3 * 0.5 / 255)
    assert segments.tf_pos[0] * 255 / 3 == pytest.approx(round(exact * 255 / 3))
    assert segments.tf_pos[1] == 1.0


def test_positional_frequency_stays_positive_for_very_late_terms() -> None:
    index = body_index(a="filler " * 20_000 + "fox")
    segments = index.extract_term_segments([("q", "a")], {"q": "fox"})
    assert segments.tf_pos.tolist() == pytest.approx([1 / 255])


@pytest.mark.parametrize("lambda_stat", ["df", "ttf"])
def test_dfr_lgd(index: InvertedIndex, lambda_stat: LgdLambda) -> None:
    c = 1.7

    def term(t: str, d: str) -> float:
        counts = [tf[t] for tf in REF.tf.values() if tf[t]]
        rate = (len(counts) if lambda_stat == "df" else sum(counts)) / len(TEXTS)
        tfn = REF.tf[d][t] * math.log(1 + c * REF.avgdl / REF.dl[d])
        return -math.log(rate / (rate + tfn))

    actual = index.retrieve_dfr_lgd(QUERY, 10, c, lambda_stat=lambda_stat)
    assert_ranking(actual, REF.rank(term))


def test_bm26_star(index: InvertedIndex) -> None:
    def term(t: str, d: str) -> float:
        tf, ratio = REF.tf[d][t], REF.dl[d] / REF.avgdl
        return REF.idf(t) * tf / (tf + 1.5 * (0.6 + 0.4 * ratio) * (1 + 0.8 * burst(t)))

    assert_ranking(index.retrieve_bm26_star(QUERY, 10, 1.5, 0.4, 0.8), REF.rank(term))
    bm25 = [(d, s / (K1 + 1)) for d, s in index.retrieve_bm25(QUERY, 10)]
    assert_ranking(index.retrieve_bm26_star(QUERY, 10, K1, B, 0.0), bm25)


def test_new_baselines_reject_invalid_parameters(index: InvertedIndex) -> None:
    with pytest.raises(ValueError, match="c must be positive"):
        index.retrieve_dfr_lgd("red", 10, 0.0)
    with pytest.raises(ValueError, match="a > 0"):
        index.retrieve_bm26_star("red", 10, c=-0.1)
    with pytest.raises(ValueError, match="nope"):
        index.retrieve_custom_term_fn("red", 10, lambda x: x, features=("nope",))


def test_posting_plan_equals_direct_full_index_retrieval(index: InvertedIndex) -> None:
    queries = {"q1": QUERY, "q2": "blue dog fox", "d3": "fox", "none": "unicorn"}
    excluded = {"d3": ["d3"]}
    plan = PostingPlan(index, queries, weighting="raw_qtf", excluded=excluded)

    def term_fn(*columns: NDArray[np.float64]) -> NDArray[np.float64]:
        tf, idf, dl_ratio, term_burst, tf_pos = columns
        return idf * tf_pos / (tf + dl_ratio + term_burst)

    rankings = plan.rank(plan.evaluate(term_fn, POS_FEATURES), 2)
    assert rankings == {
        qid: [
            doc_id
            for doc_id, _ in index.retrieve_custom_term_fn(
                text,
                2,
                term_fn,
                features=POS_FEATURES,
                weighting="raw_qtf",
                exclude_doc_ids=excluded.get(qid, ()),
            )
        ]
        for qid, text in queries.items()
    }
    assert rankings["none"] == []
    assert "d3" not in rankings["d3"]


def test_core_segments_match_full_index_retrieval(index: InvertedIndex) -> None:
    segments = index.extract_term_segments([("q", d) for d in TEXTS], {"q": QUERY})
    tf, idf, ratio, term_burst = segments.columns(CORE_FEATURES)
    rows = idf * tf / (tf + 1.2 * (0.25 + 0.75 * ratio) * (1 + 0.5 * term_burst))
    scores = np.add.reduceat(rows, segments.doc_offsets[:-1][np.diff(segments.doc_offsets) > 0])
    expected = dict(index.retrieve_bm26_star(QUERY, 10))
    assert scores == pytest.approx([expected[d] for d in TEXTS if d in expected])
