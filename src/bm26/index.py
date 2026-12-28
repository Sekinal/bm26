"""Field-aware positional inverted index, classical baselines, and lexical features.

Analysis is identical for documents and queries: lowercase alphanumeric tokens, with
stopwords always dropped. Each surviving token keeps its *original* position inside its
own field, so phrase and proximity evidence can neither jump over a removed stopword nor
cross the title/body boundary. Document lengths count surviving tokens only.
"""

from __future__ import annotations

import math
import re
import zlib
from array import array
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from bm26.config import (
    CORE_FEATURES,
    POS_FEATURES,
    TERM_FEATURES,
    BM25Params,
    CandidatePoolConfig,
    QueryWeighting,
)
from bm26.datasets import Document

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]
OffsetArray = NDArray[np.int64]

# Vectorized per-term contribution. It receives the requested posting columns
# positionally, by default (tf, idf, dl_ratio); scalars are broadcast.
TermFn = Callable[..., ArrayLike]
# Collection frequency statistic behind the LGD parameter lambda = df / N or ctf / N.
LgdLambda = Literal["df", "ttf"]
CandidateSource = Literal["bm25", "bm25_alt", "ql_dirichlet", "bm25_deep", "random", "refill"]

EPS = 1e-9
EARLY_TAU = 32.0

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# fmt: off
_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with",
})
# fmt: on


def tokenize_with_positions(text: str) -> list[tuple[str, int]]:
    """Return non-stopword tokens with their positions in the unfiltered token stream."""
    return [
        (token, position)
        for position, token in enumerate(_TOKEN_RE.findall(text.lower()))
        if token not in _STOPWORDS
    ]


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    if remove_stopwords:
        return [token for token, _ in tokenize_with_positions(text)]
    return _TOKEN_RE.findall(text.lower())


class LexicalFeatures(BaseModel):
    """Inverted-index features for one (query, document) pair.

    Sums run over unique query terms that occur in the corpus, and Z is their total
    (weighted) IDF, so out-of-vocabulary query terms do not affect any feature.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    bm25: float
    bm25_norm: float
    logtf_norm: float
    sat_tf_norm: float
    cov: float
    idf_cov: float
    title_cov: float
    harm_prox: float
    early_ev: float
    dl_ratio: float
    log_dl: float
    ordered_bigram_cov: float


class PoolCandidate(BaseModel):
    """A training candidate and the retrieval source that contributed it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    source: CandidateSource


class TermSegments(BaseModel):
    """Flattened per-term rows; candidate `i` owns rows `doc_offsets[i]:doc_offsets[i + 1]`.

    Offsets are 0-based and half-open. A candidate matching no query term owns an empty
    segment, so its BM26-T score is zero. Multiply contributions by `query_weight`, which
    is one everywhere under binary query weighting.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    tf: FloatArray
    idf: FloatArray
    dl_ratio: FloatArray
    burst: FloatArray
    tf_pos: FloatArray
    query_weight: FloatArray
    doc_offsets: OffsetArray

    @model_validator(mode="after")
    def _check_shapes(self) -> Self:
        n_rows = self.tf.size
        columns = (*self.columns(POS_FEATURES), self.query_weight)
        if any(column.size != n_rows for column in columns):
            msg = "Term columns must have equal lengths."
            raise ValueError(msg)
        offsets = self.doc_offsets
        if (
            offsets.size == 0
            or offsets[0] != 0
            or offsets[-1] != n_rows
            or np.any(np.diff(offsets) < 0)
        ):
            msg = "doc_offsets must rise monotonically from 0 to the number of rows."
            raise ValueError(msg)
        return self

    def columns(self, features: Sequence[str]) -> list[FloatArray]:
        """Return the named per-term feature columns in order."""
        available = {
            "tf": self.tf,
            "idf": self.idf,
            "dl_ratio": self.dl_ratio,
            "burst": self.burst,
            "tf_pos": self.tf_pos,
        }
        return [available[name] for name in features]


class PostingPlan:
    """Precomputed postings of a fixed query set, for scoring many equations quickly.

    Each distinct query term's postings appear once in `columns`, whatever number of
    queries share it. Every matching document of the full index stays eligible, so
    rankings equal those of `InvertedIndex.retrieve_custom_term_fn`.
    """

    def __init__(
        self,
        index: InvertedIndex,
        queries: Mapping[str, str],
        *,
        weighting: QueryWeighting = "binary",
        excluded: Mapping[str, Collection[str]] | None = None,
    ) -> None:
        self._index = index
        self._excluded = excluded or {}
        self._queries = {qid: index._resolve(text, weighting) for qid, text in queries.items()}
        term_ids = sorted({t for query in self._queries.values() for t in query.term_ids})
        rows = [index._term_rows(term_id) for term_id in term_ids]
        stops = np.cumsum([0, *(r.stop - r.start for r in rows)])
        self._slices = {
            term_id: slice(int(stops[i]), int(stops[i + 1])) for i, term_id in enumerate(term_ids)
        }
        self._docs: IntArray = np.concatenate(
            [np.zeros(0, dtype=np.int32), *(index._post_docs[r] for r in rows)]
        )
        self.columns: dict[str, FloatArray] = {
            name: np.concatenate([np.zeros(0), *(index._posting_column(name, t) for t in term_ids)])
            for name in POS_FEATURES
        }

    @property
    def query_ids(self) -> tuple[str, ...]:
        """Planned query IDs, in input order."""
        return tuple(self._queries)

    def evaluate(self, term_fn: TermFn, features: Sequence[str] = TERM_FEATURES) -> FloatArray:
        """Evaluate a per-term function once on every planned posting."""
        values = np.asarray(term_fn(*(self.columns[f] for f in features)), dtype=np.float64)
        return np.broadcast_to(values, self._docs.shape)

    def rank(self, values: FloatArray, top_k: int) -> dict[str, list[str]]:
        """Rank the full index for every query, given one contribution per posting."""
        rankings: dict[str, list[str]] = {}
        for qid, query in self._queries.items():
            scores = np.zeros(self._index.num_docs, dtype=np.float64)
            matched = np.zeros(self._index.num_docs, dtype=np.bool_)
            for term_id, weight in zip(query.term_ids, query.weights, strict=True):
                rows = self._slices[term_id]
                docs = self._docs[rows]
                scores[docs] += weight * values[rows]
                matched[docs] = True
            hits = self._index._top_k(scores, matched, top_k, self._excluded.get(qid, ()))
            rankings[qid] = [doc_id for doc_id, _ in hits]
        return rankings


@dataclass(frozen=True, slots=True)
class _Query:
    """A query resolved against the vocabulary; out-of-vocabulary terms are dropped."""

    term_ids: tuple[int, ...]
    weights: tuple[float, ...]
    # Known pairs adjacent in the filtered query, with their original query distance.
    pairs: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class _Match:
    """Original positions of one term in one document, by field."""

    title: IntArray
    body: IntArray

    @property
    def tf(self) -> int:
        return int(self.title.size + self.body.size)


def _min_distance(left: IntArray, right: IntArray, *, same_term: bool) -> float:
    """Return the smallest distance between distinct occurrences (inf if there is none)."""
    if same_term:
        return float(np.diff(left).min()) if left.size > 1 else math.inf
    if left.size == 0 or right.size == 0:
        return math.inf
    after = np.searchsorted(right, left)
    next_gap = np.abs(right[np.minimum(after, right.size - 1)] - left)
    prev_gap = np.abs(left - right[np.maximum(after - 1, 0)])
    return float(min(next_gap.min(), prev_gap.min()))


def _qtf_weight(qtf: int, weighting: QueryWeighting) -> float:
    if weighting == "binary":
        return 1.0
    if weighting == "log_qtf":
        return 1.0 + math.log(qtf)
    return float(qtf)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class InvertedIndex:
    """In-memory positional index over separate title and body streams.

    Postings are packed NumPy arrays sorted by (term, document). Documents are numbered
    in ascending ID order, so breaking ties by number is breaking ties by document ID.
    """

    def __init__(self, corpus: Mapping[str, Document]) -> None:
        self._doc_ids: list[str] = sorted(corpus)
        _require(bool(self._doc_ids), "Cannot index an empty corpus.")
        self._doc_index: dict[str, int] = {d: i for i, d in enumerate(self._doc_ids)}
        n_docs = len(self._doc_ids)

        self._vocab: dict[str, int] = {}
        terms, docs, positions, in_body = array("i"), array("i"), array("i"), array("b")
        field_lengths = np.zeros((2, n_docs), dtype=np.int32)
        # Unfiltered title length: where the body starts in reading order.
        self._title_span: IntArray = np.zeros(n_docs, dtype=np.int32)
        for doc_idx, doc_id in enumerate(self._doc_ids):
            doc = corpus[doc_id]
            self._title_span[doc_idx] = len(_TOKEN_RE.findall(doc.title.lower()))
            for field, text in enumerate((doc.title, doc.text)):
                tokens = tokenize_with_positions(text)
                field_lengths[field, doc_idx] = len(tokens)
                for token, position in tokens:
                    terms.append(self._vocab.setdefault(token, len(self._vocab)))
                    docs.append(doc_idx)
                    positions.append(position)
                    in_body.append(field)

        self._title_len: FloatArray = field_lengths[0].astype(np.float64)
        self._body_len: FloatArray = field_lengths[1].astype(np.float64)
        self._doc_len: FloatArray = self._title_len + self._body_len
        self._avgdl = float(self._doc_len.mean()) or 1.0
        self._avg_title_len = float(self._title_len.mean()) or 1.0
        self._avg_body_len = float(self._body_len.mean()) or 1.0
        self._dl_ratio: FloatArray = self._doc_len / self._avgdl

        # A stable sort by term keeps each posting ordered by document, field, position.
        term_arr = np.array(terms, dtype=np.int32)
        order = np.argsort(term_arr, kind="stable")
        term_arr = term_arr[order]
        doc_arr = np.array(docs, dtype=np.int32)[order]
        body_arr = np.array(in_body, dtype=np.int32)[order]
        self._positions: IntArray = np.array(positions, dtype=np.int32)[order]

        n_tokens = int(term_arr.size)
        is_start = np.ones(n_tokens, dtype=np.bool_)
        is_start[1:] = (np.diff(term_arr) != 0) | (np.diff(doc_arr) != 0)
        starts = np.flatnonzero(is_start)
        # Posting p covers positions[pos_offsets[p]:pos_offsets[p + 1]], title first.
        self._pos_offsets: OffsetArray = np.append(starts, n_tokens).astype(np.int64)
        self._post_docs: IntArray = doc_arr[starts]
        self._post_tf: IntArray = np.diff(self._pos_offsets).astype(np.int32)
        self._post_tf_body: IntArray = (
            np.add.reduceat(body_arr, starts).astype(np.int32)
            if n_tokens
            else np.zeros(0, dtype=np.int32)
        )
        n_terms = len(self._vocab)
        self._term_offsets: OffsetArray = np.searchsorted(
            term_arr[starts], np.arange(n_terms + 1)
        ).astype(np.int64)

        df = np.diff(self._term_offsets).astype(np.float64)
        # Robertson-Sparck Jones IDF in Lucene's strictly positive form.
        self._idf: FloatArray = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        self._ctf: OffsetArray = np.bincount(term_arr, minlength=n_terms).astype(np.int64)
        self._total_tokens = n_tokens
        # Conditional burstiness log(ctf / df) >= 0, from standard collection statistics.
        self._burst: FloatArray = np.log(self._ctf / np.maximum(df, 1.0))

        # Mean occurrence earliness E = mean(tau / (tau + p)) in (0, 1], stored in one byte.
        # Positions follow reading order, so the body starts after the title.
        reading_order = self._positions + self._title_span[doc_arr] * body_arr
        decay = EARLY_TAU / (EARLY_TAU + reading_order)
        earliness = np.add.reduceat(decay, starts) / self._post_tf if n_tokens else np.zeros(0)
        # Code 0 is reserved: a matching posting always carries positive evidence.
        self._post_early: NDArray[np.uint8] = np.clip(np.rint(255.0 * earliness), 1, 255).astype(
            np.uint8
        )

    # ------------------------------------------------------------------ statistics

    @property
    def num_docs(self) -> int:
        """Number of indexed documents."""
        return len(self._doc_ids)

    @property
    def avgdl(self) -> float:
        """Mean document length in non-stopword tokens (1 if every document is empty)."""
        return self._avgdl

    def term_idf(self, term: str) -> float | None:
        """Return a term's IDF, or None if it never occurs in the corpus."""
        term_id = self._vocab.get(term)
        return None if term_id is None else float(self._idf[term_id])

    def collection_frequency(self, term: str) -> int:
        """Return the total number of occurrences of a term in the corpus."""
        term_id = self._vocab.get(term)
        return 0 if term_id is None else int(self._ctf[term_id])

    def term_burstiness(self, term: str) -> float | None:
        """Return log(ctf / df), or None if the term never occurs in the corpus."""
        term_id = self._vocab.get(term)
        return None if term_id is None else float(self._burst[term_id])

    # ------------------------------------------------------------------- internals

    def _resolve(self, query: str, weighting: QueryWeighting) -> _Query:
        tokens = [(self._vocab.get(tok), pos) for tok, pos in tokenize_with_positions(query)]
        counts = Counter(term_id for term_id, _ in tokens if term_id is not None)
        pairs = tuple(
            (left, right, right_pos - left_pos)
            for (left, left_pos), (right, right_pos) in pairwise(tokens)
            if left is not None and right is not None
        )
        return _Query(
            term_ids=tuple(counts),
            weights=tuple(_qtf_weight(qtf, weighting) for qtf in counts.values()),
            pairs=pairs,
        )

    def _doc_number(self, doc_id: str) -> int:
        try:
            return self._doc_index[doc_id]
        except KeyError:
            msg = f"Document {doc_id!r} is not in the index."
            raise KeyError(msg) from None

    def _term_rows(self, term_id: int) -> slice:
        return slice(int(self._term_offsets[term_id]), int(self._term_offsets[term_id + 1]))

    def _posting_column(self, name: str, term_id: int) -> FloatArray:
        """Return one per-term feature for every posting of a term."""
        rows = self._term_rows(term_id)
        if name == "tf":
            return self._post_tf[rows].astype(np.float64)
        if name == "dl_ratio":
            return self._dl_ratio[self._post_docs[rows]]
        if name == "tf_pos":
            return self._post_tf[rows] * (self._post_early[rows] / 255.0)
        per_term = {"idf": self._idf, "burst": self._burst}
        if name not in per_term:
            msg = f"Unknown per-term feature {name!r}; expected one of {POS_FEATURES}."
            raise ValueError(msg)
        return np.full(rows.stop - rows.start, per_term[name][term_id], dtype=np.float64)

    def _find_posting(self, term_id: int, doc_idx: int) -> int | None:
        start, stop = (int(v) for v in self._term_offsets[term_id : term_id + 2])
        row = start + int(np.searchsorted(self._post_docs[start:stop], doc_idx))
        return row if row < stop and self._post_docs[row] == doc_idx else None

    def _match(self, term_id: int, doc_idx: int) -> _Match | None:
        row = self._find_posting(term_id, doc_idx)
        if row is None:
            return None
        start, stop = (int(v) for v in self._pos_offsets[row : row + 2])
        split = stop - int(self._post_tf_body[row])
        return _Match(title=self._positions[start:split], body=self._positions[split:stop])

    def _accumulate(
        self,
        query: _Query,
        contribution: Callable[[int, slice, IntArray], FloatArray],
    ) -> tuple[FloatArray, NDArray[np.bool_]]:
        """Sum weighted per-term contributions; also flag documents matching any term."""
        scores = np.zeros(self.num_docs, dtype=np.float64)
        matched = np.zeros(self.num_docs, dtype=np.bool_)
        for term_id, weight in zip(query.term_ids, query.weights, strict=True):
            rows = self._term_rows(term_id)
            docs = self._post_docs[rows]
            scores[docs] += weight * contribution(term_id, rows, docs)
            matched[docs] = True
        return scores, matched

    def _top_k(
        self,
        scores: FloatArray,
        matched: NDArray[np.bool_],
        top_k: int,
        exclude_doc_ids: Collection[str],
    ) -> list[tuple[str, float]]:
        """Rank matched documents by (-score, doc_id), excluding before the cutoff."""
        _require(top_k >= 1, "top_k must be positive.")
        for doc_id in exclude_doc_ids:
            doc_idx = self._doc_index.get(doc_id)
            if doc_idx is not None:
                matched[doc_idx] = False
        candidates = np.flatnonzero(matched)
        values = scores[candidates]
        _require(bool(np.all(np.isfinite(values))), "Scoring produced non-finite values.")
        if top_k < candidates.size:
            # Keep everything tied with the k-th score so the cutoff is deterministic.
            cut = int(candidates.size) - top_k
            keep = values >= np.partition(values, cut)[cut]
            candidates, values = candidates[keep], values[keep]
        order = np.lexsort((candidates, -values))[:top_k]
        return [(self._doc_ids[int(candidates[i])], float(values[i])) for i in order]

    # ------------------------------------------------------------------- retrieval

    def retrieve_custom_term_fn(
        self,
        query: str,
        top_k: int,
        term_fn: TermFn,
        *,
        features: Sequence[str] = TERM_FEATURES,
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[tuple[str, float]]:
        """Rank every matching document by a sum of `term_fn(*features)` values.

        `features` names the posting columns passed to `term_fn`: any of "tf", "idf",
        "dl_ratio", "burst", and "tf_pos". This is direct full-index retrieval, so
        contributions may be negative. Non-finite scores raise a ValueError.
        """

        def contribution(term_id: int, _rows: slice, docs: IntArray) -> FloatArray:
            columns = [self._posting_column(name, term_id) for name in features]
            values = np.asarray(term_fn(*columns), dtype=np.float64)
            return np.broadcast_to(values, docs.shape)

        scores, matched = self._accumulate(self._resolve(query, weighting), contribution)
        return self._top_k(scores, matched, top_k, exclude_doc_ids)

    def retrieve_bm25(
        self,
        query: str,
        top_k: int = 100,
        params: BM25Params | None = None,
        *,
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[tuple[str, float]]:
        """Retrieve top-k documents ranked by Okapi BM25."""
        cfg = params or BM25Params()
        return self.retrieve_bm25_plus(
            query,
            top_k,
            k1=cfg.k1,
            b=cfg.b,
            delta=0.0,
            weighting=weighting,
            exclude_doc_ids=exclude_doc_ids,
        )

    def retrieve_bm25_plus(
        self,
        query: str,
        top_k: int = 100,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 1.0,
        *,
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[tuple[str, float]]:
        """Retrieve with BM25+: every matched term earns an extra `delta * idf`."""
        cfg = BM25Params(k1=k1, b=b)
        _require(delta >= 0.0, "delta must be non-negative.")

        def term_fn(tf: FloatArray, idf: FloatArray, dl_ratio: FloatArray) -> FloatArray:
            norm = cfg.k1 * (1.0 - cfg.b + cfg.b * dl_ratio)
            return idf * ((cfg.k1 + 1.0) * tf / (tf + norm) + delta)

        return self.retrieve_custom_term_fn(
            query, top_k, term_fn, weighting=weighting, exclude_doc_ids=exclude_doc_ids
        )

    def retrieve_bm25l(
        self,
        query: str,
        top_k: int = 100,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 0.5,
        *,
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[tuple[str, float]]:
        """Retrieve with BM25L: `delta` shifts the length-normalized term frequency."""
        cfg = BM25Params(k1=k1, b=b)
        _require(delta >= 0.0, "delta must be non-negative.")

        def term_fn(tf: FloatArray, idf: FloatArray, dl_ratio: FloatArray) -> FloatArray:
            # A document containing the term is non-empty, so the divisor is positive.
            shifted = tf / (1.0 - cfg.b + cfg.b * dl_ratio) + delta
            return idf * (cfg.k1 + 1.0) * shifted / (cfg.k1 + shifted)

        return self.retrieve_custom_term_fn(
            query, top_k, term_fn, weighting=weighting, exclude_doc_ids=exclude_doc_ids
        )

    def retrieve_ql_dirichlet(
        self,
        query: str,
        top_k: int = 100,
        mu: float = 1000.0,
        *,
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[tuple[str, float]]:
        """Retrieve by query likelihood with Dirichlet smoothing.

        Scores omit the document-independent sum of log p(t|C), which leaves the ranking
        unchanged. They may be negative. Only documents matching a term are returned.
        """
        _require(mu > 0.0, "mu must be positive.")
        resolved = self._resolve(query, weighting)

        def contribution(term_id: int, rows: slice, _docs: IntArray) -> FloatArray:
            pseudo_count = mu * float(self._ctf[term_id]) / self._total_tokens
            result: FloatArray = np.log1p(self._post_tf[rows].astype(np.float64) / pseudo_count)
            return result

        scores, matched = self._accumulate(resolved, contribution)
        scores -= sum(resolved.weights) * np.log1p(self._doc_len / mu)
        return self._top_k(scores, matched, top_k, exclude_doc_ids)

    def retrieve_bm25f(
        self,
        query: str,
        top_k: int = 100,
        k1: float = 1.2,
        w_title: float = 2.0,
        b_title: float = 0.75,
        w_body: float = 1.0,
        b_body: float = 0.75,
        *,
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[tuple[str, float]]:
        """Retrieve with BM25F: normalize and weight each field's tf before saturation."""
        title_cfg, body_cfg = BM25Params(k1=k1, b=b_title), BM25Params(k1=k1, b=b_body)
        _require(w_title > 0.0 and w_body > 0.0, "Field weights must be positive.")

        def field_tf(
            tf: FloatArray, length: FloatArray, average: float, weight: float, b: float
        ) -> FloatArray:
            # A field containing the term is non-empty, so norm > 0 wherever tf > 0.
            norm = 1.0 - b + b * length / average
            return weight * np.divide(tf, norm, out=np.zeros_like(tf), where=tf > 0.0)

        def contribution(term_id: int, rows: slice, docs: IntArray) -> FloatArray:
            tf_body = self._post_tf_body[rows].astype(np.float64)
            tf_title = self._post_tf[rows] - tf_body
            combined = field_tf(
                tf_title, self._title_len[docs], self._avg_title_len, w_title, title_cfg.b
            ) + field_tf(tf_body, self._body_len[docs], self._avg_body_len, w_body, body_cfg.b)
            return float(self._idf[term_id]) * (k1 + 1.0) * combined / (k1 + combined)

        scores, matched = self._accumulate(self._resolve(query, weighting), contribution)
        return self._top_k(scores, matched, top_k, exclude_doc_ids)

    def retrieve_dfr_lgd(
        self,
        query: str,
        top_k: int = 100,
        c: float = 1.0,
        *,
        lambda_stat: LgdLambda = "df",
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[tuple[str, float]]:
        """Retrieve with the log-logistic information model LGD (Clinchant & Gaussier, 2010).

        A term contributes its surprise -log P(X >= tfn) = log((lambda + tfn) / lambda),
        where tfn = tf * ln(1 + c / dl_ratio) and lambda is df / N, or ctf / N for "ttf".
        Rarity already enters through lambda, so there is no additional IDF factor.
        """
        _require(c > 0.0, "c must be positive.")

        def contribution(term_id: int, rows: slice, docs: IntArray) -> FloatArray:
            count = rows.stop - rows.start if lambda_stat == "df" else int(self._ctf[term_id])
            tfn = self._post_tf[rows] * np.log1p(c / self._dl_ratio[docs])
            result: FloatArray = np.log1p(tfn * self.num_docs / count)
            return result

        scores, matched = self._accumulate(self._resolve(query, weighting), contribution)
        return self._top_k(scores, matched, top_k, exclude_doc_ids)

    def retrieve_bm26_star(
        self,
        query: str,
        top_k: int = 100,
        a: float = 1.2,
        b: float = 0.75,
        c: float = 0.5,
        *,
        weighting: QueryWeighting = "binary",
        exclude_doc_ids: Collection[str] = (),
    ) -> list[tuple[str, float]]:
        """Retrieve with the burstiness seed idf * tf / (tf + a (1-b+b L) (1 + c burst)).

        Naturally bursty terms saturate more slowly. c = 0 gives the BM25 ranking.
        """
        _require(a > 0.0 and 0.0 <= b <= 1.0 and c >= 0.0, "Need a > 0, 0 <= b <= 1, c >= 0.")

        def term_fn(
            tf: FloatArray, idf: FloatArray, dl_ratio: FloatArray, burst: FloatArray
        ) -> FloatArray:
            return idf * tf / (tf + a * (1.0 - b + b * dl_ratio) * (1.0 + c * burst))

        return self.retrieve_custom_term_fn(
            query,
            top_k,
            term_fn,
            features=CORE_FEATURES,
            weighting=weighting,
            exclude_doc_ids=exclude_doc_ids,
        )

    # ------------------------------------------------------------- candidate pools

    def build_diversified_candidates(
        self,
        query: str,
        query_id: str,
        config: CandidatePoolConfig | None = None,
        bm25: BM25Params | None = None,
        *,
        weighting: QueryWeighting = "binary",
        exclude_identical_ids: bool = True,
    ) -> list[PoolCandidate]:
        """Build a deduplicated BM26-T training pool from several retrieval sources.

        Each source skips documents already chosen and moves down its own ranking until
        its quota is met. Any shortfall is refilled in default BM25 order, so the pool is
        smaller than `config.pool_size` only if fewer documents match the query.
        """
        cfg = config or CandidatePoolConfig()
        excluded = [query_id] if exclude_identical_ids else []
        rng = np.random.default_rng([cfg.seed, zlib.crc32(query_id.encode("utf-8"))])

        # IDFs are strictly positive, so BM25 ranks every document that matches a term.
        full_ranking = self.retrieve_bm25(
            query, self.num_docs, bm25, weighting=weighting, exclude_doc_ids=excluded
        )
        by_bm25 = [doc_id for doc_id, _ in full_ranking]
        by_alt = self.retrieve_bm25(
            query, cfg.pool_size, cfg.bm25_alt, weighting=weighting, exclude_doc_ids=excluded
        )
        by_ql = self.retrieve_ql_dirichlet(
            query, cfg.pool_size, cfg.ql_mu, weighting=weighting, exclude_doc_ids=excluded
        )

        def shuffled(doc_ids: Sequence[str]) -> list[str]:
            return [doc_ids[int(i)] for i in rng.permutation(len(doc_ids))]

        chosen: dict[str, CandidateSource] = {}

        def take(source: CandidateSource, doc_ids: Sequence[str], quota: int) -> None:
            fresh = [doc_id for doc_id in doc_ids if doc_id not in chosen]
            chosen.update(dict.fromkeys(fresh[:quota], source))

        take("bm25", by_bm25, cfg.n_bm25)
        take("bm25_alt", [d for d, _ in by_alt], cfg.n_bm25_alt)
        take("ql_dirichlet", [d for d, _ in by_ql], cfg.n_ql_dirichlet)
        deep = by_bm25[cfg.deep_rank_min - 1 : cfg.deep_rank_max]
        take("bm25_deep", shuffled(deep), cfg.n_bm25_deep)
        take("random", shuffled(by_bm25), cfg.n_random)
        take("refill", by_bm25, cfg.pool_size - len(chosen))
        return [PoolCandidate(doc_id=d, source=s) for d, s in chosen.items()]

    # -------------------------------------------------------------------- features

    def extract_features(
        self,
        query: str,
        doc_id: str,
        params: BM25Params | None = None,
        *,
        weighting: QueryWeighting = "binary",
    ) -> LexicalFeatures:
        """Extract lexical features for a single (query, document) pair."""
        return self.extract_features_batch(query, [doc_id], params, weighting=weighting)[0]

    def extract_features_batch(
        self,
        query: str,
        doc_ids: Sequence[str],
        params: BM25Params | None = None,
        *,
        weighting: QueryWeighting = "binary",
    ) -> list[LexicalFeatures]:
        """Extract lexical features for one query against several documents."""
        cfg = params or BM25Params()
        resolved = self._resolve(query, weighting)
        return [self._features(resolved, self._doc_number(d), cfg) for d in doc_ids]

    def _features(self, query: _Query, doc_idx: int, cfg: BM25Params) -> LexicalFeatures:
        dl_ratio = float(self._dl_ratio[doc_idx])
        tf_norm = cfg.k1 * (1.0 - cfg.b + cfg.b * dl_ratio)
        title_span = int(self._title_span[doc_idx])

        z_known = bm25 = logtf = sat_tf = idf_matched = idf_title = early = 0.0
        matches: dict[int, _Match] = {}
        for term_id, weight in zip(query.term_ids, query.weights, strict=True):
            mass = weight * float(self._idf[term_id])
            z_known += mass
            match = self._match(term_id, doc_idx)
            if match is None:
                continue
            matches[term_id] = match
            tf = float(match.tf)
            bm25 += mass * (cfg.k1 + 1.0) * tf / (tf + tf_norm)
            logtf += mass * math.log1p(tf)
            sat_tf += mass * tf / (tf + 1.0)
            idf_matched += mass
            if match.title.size:
                idf_title += mass
                first = int(match.title[0])
            else:
                # Reading order: the body starts after the title.
                first = title_span + int(match.body[0])
            early += mass * EARLY_TAU / (EARLY_TAU + first)

        z = z_known + EPS
        harm_prox, ordered_bigram_cov = self._pair_features(query, matches)
        return LexicalFeatures(
            bm25=bm25,
            bm25_norm=bm25 / ((cfg.k1 + 1.0) * z),
            logtf_norm=logtf / z,
            sat_tf_norm=sat_tf / z,
            cov=len(matches) / len(query.term_ids) if query.term_ids else 0.0,
            idf_cov=idf_matched / z,
            title_cov=idf_title / z,
            harm_prox=harm_prox,
            early_ev=early / z,
            dl_ratio=dl_ratio,
            log_dl=math.log1p(dl_ratio),
            ordered_bigram_cov=ordered_bigram_cov,
        )

    def _pair_features(self, query: _Query, matches: Mapping[int, _Match]) -> tuple[float, float]:
        """Return (harmonic proximity, ordered bigram coverage) over adjacent query pairs.

        A bigram counts when the terms appear in order, in one field, exactly as far apart
        as in the query. Thus "red fox" does not match the text "red and fox", whereas
        "bank of america" does match itself.
        """
        proximity = total = 0.0
        bigram_hits = 0
        for left_id, right_id, query_gap in query.pairs:
            pair_weight = math.sqrt(float(self._idf[left_id]) * float(self._idf[right_id]))
            total += pair_weight
            left, right = matches.get(left_id), matches.get(right_id)
            if left is None or right is None:
                continue
            fields = ((left.title, right.title), (left.body, right.body))
            distance = min(_min_distance(a, b, same_term=left_id == right_id) for a, b in fields)
            proximity += pair_weight / max(1.0, distance)
            bigram_hits += any(bool(np.isin(a + query_gap, b).any()) for a, b in fields)
        if not query.pairs:
            return 0.0, 0.0
        return proximity / (total + EPS), bigram_hits / len(query.pairs)

    def extract_term_segments(
        self,
        candidates: Sequence[tuple[str, str]],
        queries: Mapping[str, str],
        *,
        weighting: QueryWeighting = "binary",
    ) -> TermSegments:
        """Flatten matched-term rows of `(query_id, doc_id)` candidates, in input order."""
        resolved = {
            qid: self._resolve(queries[qid], weighting)
            for qid in dict.fromkeys(qid for qid, _ in candidates)
        }
        tf, idf, dl_ratio, query_weight = array("d"), array("d"), array("d"), array("d")
        burst, tf_pos = array("d"), array("d")
        offsets = [0]
        for qid, doc_id in candidates:
            doc_idx = self._doc_number(doc_id)
            for term_id, weight in zip(resolved[qid].term_ids, resolved[qid].weights, strict=True):
                row = self._find_posting(term_id, doc_idx)
                if row is None:
                    continue
                tf.append(float(self._post_tf[row]))
                idf.append(float(self._idf[term_id]))
                dl_ratio.append(float(self._dl_ratio[doc_idx]))
                burst.append(float(self._burst[term_id]))
                tf_pos.append(float(self._post_tf[row]) * float(self._post_early[row]) / 255.0)
                query_weight.append(weight)
            offsets.append(len(tf))
        return TermSegments(
            tf=np.array(tf, dtype=np.float64),
            idf=np.array(idf, dtype=np.float64),
            dl_ratio=np.array(dl_ratio, dtype=np.float64),
            burst=np.array(burst, dtype=np.float64),
            tf_pos=np.array(tf_pos, dtype=np.float64),
            query_weight=np.array(query_weight, dtype=np.float64),
            doc_offsets=np.array(offsets, dtype=np.int64),
        )
