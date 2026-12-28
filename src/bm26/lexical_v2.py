"""BM26-Lexical v2: localized, ordered, and residual evidence for reranking.

One call processes all candidates of a query at once, on arrays of their stored
positions. Documents are never retokenized to find passages: only their unfiltered
length is computed, once per document. All scales depend on the query alone, so adding a
candidate can never change the features of another one.

Positions follow reading order, i.e. the body starts after the title, and count
stopwords. Weights come from terms that occur in the corpus, as in the v1 features. The
one exception is residual matching, which exists for terms that match nothing: there an
unseen query token takes part with the IDF of a term of document frequency zero.
"""

from __future__ import annotations

import math
from array import array
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from bm26.config import LEXICAL_V2_FEATURES, BM25Params, QueryWeighting
from bm26.datasets import Document
from bm26.index import (
    _TOKEN_RE,
    EARLY_TAU,
    EPS,
    InvertedIndex,
    _qtf_weight,
    tokenize,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

WINDOW = 64
STRIDE = 32
PASSAGE_K = 1.2
MU_BASE, MU_FINE = 1500.0, 250.0
GATE_TAU = 16.0
MAX_ORDERED_GAP = 8
MIN_GRAM_TOKEN = 4
MIN_SHARED_GRAMS = 2

# Defaults of `InvertedIndex.retrieve_bm25f`.
_W_TITLE, _B_FIELD = 2.0, 0.75
# Strides that separate documents and fields on one global position axis.
_DOC_STRIDE, _FIELD_STRIDE = 1 << 33, 1 << 32


class LexicalV2Features(BaseModel):
    """Zero-neural features of one (query, document) pair."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bm25_norm: float
    bm25f_norm: float
    early_ev: float
    max_pass_bm25: float
    pass_lift: float
    ql_norm: float
    ql_contrast: float
    ordered_prox: float
    char4_residual: float
    idf_cov: float
    query_gate: float
    # Half-open range of unfiltered reading-order tokens of the best 64-token passage.
    best_window_span: tuple[int, int]


@dataclass(frozen=True, slots=True)
class QueryTokens:
    """Distinct query tokens with their weight * IDF; `term_ids` is -1 for unseen ones."""

    tokens: tuple[str, ...]
    term_ids: IntArray
    mass: FloatArray


@dataclass(frozen=True, slots=True)
class LexicalV2Batch:
    """Features of several candidates of one query, in input order."""

    columns: dict[str, FloatArray]
    best_window: IntArray
    # Index of the best passage among `window_spans` of the document.
    best_window_index: IntArray
    # Whether each distinct query token (row) occurs in each candidate (column).
    token_matched: NDArray[np.bool_]
    query: QueryTokens


def window_starts(length: int) -> list[int]:
    """Return starts of 64-token windows with stride 32, the last anchored at the end."""
    if length <= WINDOW:
        return [0]
    return [*range(0, length - WINDOW, STRIDE), length - WINDOW]


def window_spans(length: int) -> list[tuple[int, int]]:
    """Return the half-open token ranges of a document's passages."""
    return [(start, min(start + WINDOW, length)) for start in window_starts(length)]


def segment_max(values: FloatArray, offsets: IntArray) -> FloatArray:
    """Return the maximum of rows offsets[i]:offsets[i + 1] along axis 0, 0 if empty."""
    result = np.zeros((offsets.size - 1, *values.shape[1:]), dtype=np.float64)
    filled = np.flatnonzero(np.diff(offsets))
    if filled.size:
        result[filled] = np.maximum.reduceat(values, offsets[filled], axis=0)
    return result


def char4_grams(token: str) -> frozenset[str]:
    """Return character 4-grams of a token with explicit word boundaries."""
    padded = f"^{token}$"
    return frozenset(padded[i : i + 4] for i in range(len(padded) - 3))


class CharGramIndex:
    """Finds vocabulary terms that share character 4-grams with a query token."""

    def __init__(self, vocabulary: Mapping[str, int]) -> None:
        self._num_terms = len(vocabulary)
        self._gram_ids: dict[str, int] = {}
        grams, terms = array("i"), array("i")
        for token, term_id in vocabulary.items():
            if len(token) < MIN_GRAM_TOKEN:
                continue
            for gram in char4_grams(token):
                grams.append(self._gram_ids.setdefault(gram, len(self._gram_ids)))
                terms.append(term_id)
        gram_arr, term_arr = np.array(grams, dtype=np.int64), np.array(terms, dtype=np.int64)
        self._terms = term_arr[np.argsort(gram_arr, kind="stable")]
        counts = np.bincount(gram_arr, minlength=len(self._gram_ids)).astype(np.float64)
        self._offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        # Rarity of a gram among vocabulary terms, in Lucene's positive form.
        self._gram_idf = np.log1p((self._num_terms - counts + 0.5) / (counts + 0.5))
        self._unseen_idf = math.log1p((self._num_terms + 0.5) / 0.5)
        self._term_mass = np.bincount(
            term_arr, weights=self._gram_idf[gram_arr], minlength=self._num_terms
        )
        self._cache: dict[str, tuple[IntArray, FloatArray]] = {}

    def similar_terms(self, token: str) -> tuple[IntArray, FloatArray]:
        """Return (term IDs, IDF-weighted Jaccard) of terms sharing at least two grams."""
        if token not in self._cache:
            self._cache[token] = self._similar_terms(token)
        return self._cache[token]

    def _similar_terms(self, token: str) -> tuple[IntArray, FloatArray]:
        nothing = np.zeros(0, dtype=np.int64), np.zeros(0)
        if len(token) < MIN_GRAM_TOKEN:
            return nothing
        ids = [self._gram_ids.get(gram) for gram in sorted(char4_grams(token))]
        known = [i for i in ids if i is not None]
        if not known:
            return nothing
        own_mass = (len(ids) - len(known)) * self._unseen_idf + float(self._gram_idf[known].sum())
        lists = [self._terms[self._offsets[i] : self._offsets[i + 1]] for i in known]
        terms, inverse, shared = np.unique(
            np.concatenate(lists), return_inverse=True, return_counts=True
        )
        mass = np.repeat(self._gram_idf[known], [part.size for part in lists])
        common = np.bincount(inverse, weights=mass, minlength=terms.size)
        keep = shared >= MIN_SHARED_GRAMS
        terms, common = terms[keep], common[keep]
        return terms, common / (own_mass + self._term_mass[terms] - common)


class LexicalV2Extractor:
    """Extracts all v2 lexical features of a query's candidates from the index."""

    def __init__(
        self,
        index: InvertedIndex,
        corpus: Mapping[str, Document],
        *,
        bm25: BM25Params | None = None,
        weighting: QueryWeighting = "binary",
    ) -> None:
        self.index = index
        self._corpus = corpus
        self._bm25 = bm25 or BM25Params()
        self._weighting = weighting
        self._grams = CharGramIndex(index._vocab)
        self._unseen_idf = math.log1p((index.num_docs + 0.5) / 0.5)
        # Forward index: distinct term IDs of every document, from the same postings.
        order = np.argsort(index._post_docs, kind="stable")
        posting_terms = np.repeat(np.arange(len(index._vocab)), np.diff(index._term_offsets))
        self._forward_terms: IntArray = posting_terms[order].astype(np.int64)
        per_doc = np.bincount(index._post_docs, minlength=index.num_docs)
        self._forward_offsets: IntArray = np.concatenate([[0], np.cumsum(per_doc)]).astype(np.int64)
        # Unfiltered lengths, filled in the first time a document is a candidate.
        self._raw_length: IntArray = np.full(index.num_docs, -1, dtype=np.int64)

    # ------------------------------------------------------------------------- documents

    def doc_numbers(self, doc_ids: Sequence[str]) -> IntArray:
        """Return index numbers of documents."""
        return np.array([self.index._doc_number(d) for d in doc_ids], dtype=np.int64)

    def raw_length(self, doc: int) -> int:
        """Return a document's length in unfiltered tokens, title included."""
        if self._raw_length[doc] < 0:
            text = self._corpus[self.index._doc_ids[doc]].text
            body = sum(1 for _ in _TOKEN_RE.finditer(text.lower()))
            self._raw_length[doc] = int(self.index._title_span[doc]) + body
        return int(self._raw_length[doc])

    def forward(self, docs: IntArray) -> tuple[IntArray, IntArray]:
        """Return the concatenated distinct term IDs of documents, and their offsets."""
        ranges = [
            self._forward_terms[self._forward_offsets[d] : self._forward_offsets[d + 1]]
            for d in docs
        ]
        offsets = np.concatenate([[0], np.cumsum([r.size for r in ranges])]).astype(np.int64)
        return np.concatenate([np.zeros(0, dtype=np.int64), *ranges]), offsets

    def query_tokens(self, query: str) -> QueryTokens:
        """Weigh the distinct query tokens, including those that the corpus lacks."""
        counts = Counter(tokenize(query))
        ids = [self.index._vocab.get(token, -1) for token in counts]
        return QueryTokens(
            tokens=tuple(counts),
            term_ids=np.array(ids, dtype=np.int64),
            mass=np.array(
                [
                    _qtf_weight(qtf, self._weighting)
                    * (self._unseen_idf if i < 0 else float(self.index._idf[i]))
                    for i, qtf in zip(ids, counts.values(), strict=True)
                ],
                dtype=np.float64,
            ),
        )

    # -------------------------------------------------------------------------- features

    def extract_features(self, query: str, doc_ids: Sequence[str]) -> list[LexicalV2Features]:
        """Return one validated feature record per candidate."""
        batch = self.extract_batch(query, doc_ids)
        return [
            LexicalV2Features(
                **{name: float(column[i]) for name, column in batch.columns.items()},
                best_window_span=(int(batch.best_window[i, 0]), int(batch.best_window[i, 1])),
            )
            for i in range(len(doc_ids))
        ]

    def extract_batch(self, query: str, doc_ids: Sequence[str]) -> LexicalV2Batch:
        """Return feature columns of one query's candidates, in input order."""
        index, k1, b = self.index, self._bm25.k1, self._bm25.b
        docs = self.doc_numbers(doc_ids)
        # Sorted documents keep every term's occurrences sorted on the global axis.
        order = np.argsort(docs, kind="stable")
        ranked = docs[order]
        n = docs.size

        tokens = self.query_tokens(query)
        known = np.flatnonzero(tokens.term_ids >= 0)
        term_ids, mass = tokens.term_ids[known], tokens.mass[known]
        m = known.size
        z = float(mass.sum()) + EPS

        # Occurrences of all query terms in all candidates, flattened by term.
        tf = np.zeros((m, n))
        tf_body = np.zeros((m, n))
        first = np.full((m, n), np.inf)
        occurrence_term, occurrence_doc, reading = [], [], []
        by_term: dict[int, tuple[IntArray, IntArray]] = {}
        title_span = index._title_span[ranked].astype(np.int64)
        for i, term_id in enumerate(term_ids):
            rows = index._term_rows(int(term_id))
            posting_docs = index._post_docs[rows]
            spots = np.minimum(np.searchsorted(posting_docs, ranked), posting_docs.size - 1)
            slots = np.flatnonzero(posting_docs[spots] == ranked)
            if slots.size == 0:
                continue
            postings = rows.start + spots[slots]
            counts = index._post_tf[postings].astype(np.int64)
            body_counts = index._post_tf_body[postings].astype(np.int64)
            tf[i, slots], tf_body[i, slots] = counts, body_counts
            # Rank of each occurrence within its posting; title occurrences come first.
            ends = np.cumsum(counts)
            within = np.arange(ends[-1]) - np.repeat(ends - counts, counts)
            positions = index._positions[np.repeat(index._pos_offsets[postings], counts) + within]
            in_body = within >= np.repeat(counts - body_counts, counts)
            slot = np.repeat(slots, counts)
            place = positions + in_body * title_span[slot]
            first[i, slots] = place[ends - counts]
            occurrence_term.append(np.full(place.size, i))
            occurrence_doc.append(slot)
            reading.append(place)
            axis = slot * _DOC_STRIDE + in_body * _FIELD_STRIDE + positions
            by_term[int(term_id)] = (axis, slot)

        present = tf > 0.0
        length = index._doc_len[ranked]
        norm = k1 * (1.0 - b + b * index._dl_ratio[ranked])

        def field_tf(values: FloatArray, lengths: FloatArray, average: float) -> FloatArray:
            result: FloatArray = values / (1.0 - _B_FIELD + _B_FIELD * lengths / average)
            return result

        fielded = _W_TITLE * field_tf(
            tf - tf_body, index._title_len[ranked], index._avg_title_len
        ) + field_tf(tf_body, index._body_len[ranked], index._avg_body_len)

        qtf_weight = mass / index._idf[term_ids]
        background = index._ctf[term_ids] / max(index._total_tokens, 1)

        def likelihood(mu: float) -> FloatArray:
            if m == 0:
                return np.zeros(n)
            gains = qtf_weight @ np.log1p(tf / (mu * background[:, None]))
            scale = float(qtf_weight @ np.log1p(1.0 / (mu * background)))
            result: FloatArray = (gains - qtf_weight.sum() * np.log1p(length / mu)) / scale
            return result

        best_score, mean_score, best_index, best_span = self._passages(
            ranked, mass / z, occurrence_term, occurrence_doc, reading
        )
        base = likelihood(MU_BASE)
        matched = np.zeros((len(tokens.tokens), n), dtype=np.bool_)
        matched[known] = present
        sorted_columns = {
            "bm25_norm": mass @ (tf / (tf + norm)) / z,
            "bm25f_norm": mass @ (fielded / (1.2 + fielded)) / z,
            "early_ev": mass @ (EARLY_TAU / (EARLY_TAU + first)) / z,
            "max_pass_bm25": best_score,
            "pass_lift": np.maximum(0.0, best_score - mean_score),
            "ql_norm": base,
            "ql_contrast": likelihood(MU_FINE) - base,
            "ordered_prox": self._ordered_proximity(query, by_term, n),
            "char4_residual": self._char_residual(tokens, matched, ranked),
            "idf_cov": mass @ present / z,
            "query_gate": np.full(n, m**2 / (m**2 + GATE_TAU**2)),
        }
        restore = np.argsort(order, kind="stable")
        return LexicalV2Batch(
            columns={name: sorted_columns[name][restore] for name in LEXICAL_V2_FEATURES},
            best_window=best_span[restore],
            best_window_index=best_index[restore],
            token_matched=matched[:, restore],
            query=tokens,
        )

    def _passages(
        self,
        docs: IntArray,
        share: FloatArray,
        terms: Sequence[IntArray],
        slots: Sequence[IntArray],
        places: Sequence[IntArray],
    ) -> tuple[FloatArray, FloatArray, IntArray, IntArray]:
        """Return (best, mean, index of best, span of best) passage BM25 per candidate."""
        lengths = np.array([self.raw_length(int(d)) for d in docs], dtype=np.int64)
        last_start = np.maximum(lengths - WINDOW, 0)
        # Regular windows start at 0, 32, ... below last_start; the last one is anchored.
        regular = -(-last_start // STRIDE)
        offsets = np.concatenate([[0], np.cumsum(regular + 1)]).astype(np.int64)
        total = int(offsets[-1])
        scores = np.zeros(total)
        if terms:
            term, slot, place = (np.concatenate(parts) for parts in (terms, slots, places))
            keys = []
            # An occurrence lies in at most two regular windows and the anchored one.
            for back in (0, 1):
                window = place // STRIDE - back
                inside = (window >= 0) & (window < regular[slot])
                keys.append(term[inside] * total + (offsets[slot] + window)[inside])
            inside = place >= last_start[slot]
            keys.append(term[inside] * total + (offsets[slot] + regular[slot])[inside])
            cells, tf = np.unique(np.concatenate(keys), return_counts=True)
            scores = np.bincount(
                cells % total,
                weights=share[cells // total] * tf / (tf + PASSAGE_K),
                minlength=total,
            )
        n = docs.size
        best = np.array(
            [int(np.argmax(scores[offsets[i] : offsets[i + 1]])) for i in range(n)], dtype=np.int64
        )
        mean = np.add.reduceat(scores, offsets[:-1]) / (regular + 1) if n else np.zeros(0)
        starts = np.where(best < regular, best * STRIDE, last_start)
        spans = np.column_stack([starts, np.minimum(starts + WINDOW, lengths)]).astype(np.int64)
        return scores[offsets[:-1] + best], mean, best, spans

    def _ordered_proximity(
        self, query: str, by_term: Mapping[int, tuple[IntArray, IntArray]], n: int
    ) -> FloatArray:
        """Weigh consecutive query terms by 1 / gap if they occur in order, at most 8 apart."""
        result = np.zeros(n)
        total = 0.0
        for left_id, right_id, _ in self.index._resolve(query, self._weighting).pairs:
            weight = math.sqrt(float(self.index._idf[left_id]) * float(self.index._idf[right_id]))
            total += weight
            if left_id not in by_term or right_id not in by_term:
                continue
            (left, slot), (right, _) = by_term[left_id], by_term[right_id]
            following = np.searchsorted(right, left, side="right")
            valid = following < right.size
            gap = right[following[valid]] - left[valid]
            close = gap <= MAX_ORDERED_GAP
            closeness = np.zeros(n)
            np.maximum.at(closeness, slot[valid][close], 1.0 / gap[close])
            result += weight * closeness
        return result / (total + EPS)

    def _char_residual(
        self, tokens: QueryTokens, matched: NDArray[np.bool_], docs: IntArray
    ) -> FloatArray:
        """Match unmatched query tokens to spelling and inflection variants in the document."""
        result = np.zeros(docs.size)
        if docs.size == 0 or not tokens.tokens or matched.all():
            return result
        doc_terms, offsets = self.forward(docs)
        similarity = np.zeros(len(self.index._vocab))
        for i, token in enumerate(tokens.tokens):
            if matched[i].all():
                continue
            terms, jaccard = self._grams.similar_terms(token)
            if terms.size == 0:
                continue
            similarity[terms] = jaccard
            best = segment_max(similarity[doc_terms], offsets)
            similarity[terms] = 0.0
            result += tokens.mass[i] * np.where(matched[i], 0.0, best)
        return result / (float(tokens.mass.sum()) + EPS)


# ------------------------------------------------------------------- reference equations


def _fields(frame: pd.DataFrame) -> FloatArray:
    result: FloatArray = 0.5 * (frame["bm25_norm"] + frame["bm25f_norm"]).to_numpy(dtype=np.float64)
    return result


def _column(frame: pd.DataFrame, name: str) -> FloatArray:
    return frame[name].to_numpy(dtype=np.float64)


def _l3(frame: pd.DataFrame) -> FloatArray:
    gate = _column(frame, "query_gate")
    result: FloatArray = (
        (1.0 - gate) * _fields(frame)
        + gate * _column(frame, "ql_norm")
        + _column(frame, "early_ev")
        + _column(frame, "max_pass_bm25")
    )
    return result


# Parameter-free equations, written down before any search. B: BM25, F: BM25F, E: early
# evidence, P: best passage, Q: query likelihood, g: query gate.
REFERENCE_LADDER: dict[str, Callable[[pd.DataFrame], FloatArray]] = {
    "L0: B + E": lambda f: _column(f, "bm25_norm") + _column(f, "early_ev"),
    "L1: (B+F)/2 + E": lambda f: _fields(f) + _column(f, "early_ev"),
    "L2: (B+F)/2 + E + P": lambda f: (
        _fields(f) + _column(f, "early_ev") + _column(f, "max_pass_bm25")
    ),
    "L3: (1-g)(B+F)/2 + gQ + E + P": _l3,
}
