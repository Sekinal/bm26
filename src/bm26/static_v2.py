"""BM26-NanoHybrid v2: localized and residual evidence from static token embeddings.

No transformer runs anywhere. A text vector is the mean of table lookups, so the cosine
between a query and any passage only needs the passage's summed token scores and its
norm. Scores of all vocabulary entries come from one matrix-vector product per query;
norms do not depend on the query and are cached per document.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from model2vec import StaticModel
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from bm26.core_v2 import top_rows
from bm26.datasets import Document
from bm26.index import _TOKEN_RE, EPS
from bm26.lexical_v2 import LexicalV2Batch, LexicalV2Extractor, segment_max, window_spans

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]
IntArray = NDArray[np.int64]

DEFAULT_STATIC_MODEL = "minishlab/potion-retrieval-32M"
RESIDUAL_THETA = 0.25
LEAD_TOKENS = 48


class StaticV2Features(BaseModel):
    """Static-embedding features of one (query, document) pair."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    static_cos: float
    static_lead_cos: float
    static_res_maxsim: float
    static_best_pass_cos: float
    static_max_win_cos: float


STATIC_V2_COLUMNS: tuple[str, ...] = tuple(StaticV2Features.model_fields)


def _unit_rows(vectors: NDArray[Any]) -> Float32Array:
    """Normalize rows to unit length, leaving zero rows at zero."""
    values = vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    result: Float32Array = np.divide(values, norms, out=np.zeros_like(values), where=norms > 0.0)
    return result


def _segment_sums(vectors: Float32Array, offsets: IntArray) -> FloatArray:
    """Sum rows offsets[i]:offsets[i + 1] for every i."""
    result = np.zeros((offsets.size - 1, vectors.shape[1]), dtype=np.float64)
    filled = np.flatnonzero(np.diff(offsets))
    if filled.size:
        result[filled] = np.add.reduceat(vectors, offsets[filled], axis=0)
    return result


def residual_maxsim(
    similarity: FloatArray,
    offsets: IntArray,
    matched: NDArray[np.bool_],
    mass: FloatArray,
    theta: float = RESIDUAL_THETA,
) -> FloatArray:
    """Return IDF-weighted thresholded MaxSim over unmatched query tokens only.

    `similarity` holds one row per document term and one column per query token, and
    document j owns rows offsets[j]:offsets[j + 1]. An exact match contributes nothing,
    because lexical features already count it.
    """
    best = segment_max(similarity, offsets).T
    evidence = np.clip((best - theta) / (1.0 - theta), 0.0, 1.0)
    result: FloatArray = mass @ np.where(matched, 0.0, evidence) / (float(mass.sum()) + EPS)
    return result


class StaticV2Scorer:
    """Token embedding table and tokenizer of any Model2Vec checkpoint."""

    def __init__(
        self,
        model_name: str = DEFAULT_STATIC_MODEL,
        *,
        model: StaticModel | None = None,
        theta: float = RESIDUAL_THETA,
    ) -> None:
        if not 0.0 <= theta < 1.0:
            msg = "theta must lie in [0, 1)."
            raise ValueError(msg)
        self.model_name = model_name
        self.theta = theta
        self._model: Any = model or StaticModel.from_pretrained(model_name, force_download=False)
        table = np.asarray(self._model.embedding)
        if self._model.token_mapping is not None:
            table = table[np.asarray(self._model.token_mapping)]
        table = table.astype(np.float32, copy=False)
        if self._model.weights is not None:
            table = table * np.asarray(self._model.weights, dtype=np.float32)[:, None]
        # Row t is what token t adds to a text vector before averaging.
        self.table: Float32Array = table

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        return int(self.table.shape[1])

    def tokenize(self, texts: Sequence[str]) -> tuple[IntArray, IntArray]:
        """Return flat token IDs without truncation, and the offsets of each text."""
        if not texts:
            return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
        ids, offsets = self._model.rust_tokenizer.tokenize(list(texts), max_length=None)
        return np.asarray(ids, dtype=np.int64), np.asarray(offsets, dtype=np.int64)

    def encode(self, texts: Sequence[str]) -> Float32Array:
        """Return unit mean-pooled vectors; a text without known tokens gets zeros."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _unit_rows(
            np.asarray(self._model.encode(list(texts), max_length=None, normalize=False))
        )


@dataclass(frozen=True, slots=True)
class _DocumentTokens:
    """Model tokens of one document with the token ranges and norms of its passages."""

    ids: IntArray
    # Row 0 is the whole document, row 1 the lead, and the rest are the passages.
    ranges: IntArray
    norms: FloatArray


class StaticV2Extractor:
    """Adds static features to the lexical ones, for documents of one index.

    Passages are exactly those of `max_pass_bm25`, so the best lexical passage is one of
    the scored windows and needs no text of its own.
    """

    def __init__(
        self,
        scorer: StaticV2Scorer,
        lexical: LexicalV2Extractor,
        corpus: Mapping[str, Document],
    ) -> None:
        self.scorer = scorer
        self._lexical = lexical
        self._corpus = corpus
        # Vocabulary IDs follow insertion order. Lexical terms are embedded as whole words
        # on both sides, so that model subwords cannot blur what "unmatched" means.
        self._term_vectors = scorer.encode(list(lexical.index._vocab))
        self._documents: dict[int, _DocumentTokens] = {}

    def _load_documents(self, docs: IntArray) -> None:
        """Tokenize documents once, cut at every boundary that some passage needs."""
        missing = [int(d) for d in np.unique(docs) if int(d) not in self._documents]
        pieces: list[str] = []
        layouts: list[tuple[int, list[int], list[tuple[int, int]]]] = []
        index = self._lexical.index
        for doc in missing:
            document = self._corpus[index._doc_ids[doc]]
            text = f"{document.title} {document.text}".lower()
            starts = [match.start() for match in _TOKEN_RE.finditer(text)]
            length = len(starts)
            lead = min(int(index._title_span[doc]) + LEAD_TOKENS, length)
            spans = [(0, length), (0, lead), *window_spans(length)]
            cuts = sorted({0, length, *(edge for span in spans for edge in span)})
            edges = [0, *(starts[c] for c in cuts[1:-1]), len(text)]
            if len(cuts) == 1:
                cuts, edges = [0, 0], [0, len(text)]
            pieces += [text[a:b] for a, b in pairwise(edges)]
            layouts.append((doc, cuts, spans))
        ids, offsets = self.scorer.tokenize(pieces)
        first = 0
        for doc, cuts, spans in layouts:
            bounds = offsets[first : first + len(cuts)]
            first += len(cuts) - 1
            own = ids[bounds[0] : bounds[-1]]
            local = bounds - bounds[0]
            sums = _segment_sums(self.scorer.table[own], local)
            cumulative = np.vstack([np.zeros(self.scorer.dim), np.cumsum(sums, axis=0)])
            # An empty document has two equal cuts; both of its span ends map to the first.
            position = {cut: i for i, cut in reversed(list(enumerate(cuts)))}
            rows = np.array([[position[a], position[b]] for a, b in spans], dtype=np.int64)
            self._documents[doc] = _DocumentTokens(
                ids=own,
                ranges=local[rows],
                norms=np.linalg.norm(cumulative[rows[:, 1]] - cumulative[rows[:, 0]], axis=1),
            )

    def _passage_cosines(self, query: str, docs: IntArray) -> tuple[FloatArray, IntArray]:
        """Return cosines of every document's ranges with the query, and row offsets."""
        self._load_documents(docs)
        loaded = [self._documents[int(d)] for d in docs]
        token_offsets = np.concatenate([[0], np.cumsum([d.ids.size for d in loaded])])
        row_offsets = np.concatenate([[0], np.cumsum([d.norms.size for d in loaded])])
        table_scores = self.scorer.table @ self.scorer.encode([query])[0]
        scores = table_scores[np.concatenate([d.ids for d in loaded])].astype(np.float64)
        cumulative = np.concatenate([[0.0], np.cumsum(scores)])
        ranges = np.concatenate(
            [d.ranges + o for d, o in zip(loaded, token_offsets[:-1], strict=True)]
        )
        dots = cumulative[ranges[:, 1]] - cumulative[ranges[:, 0]]
        norms = np.concatenate([d.norms for d in loaded])
        cosines = np.divide(dots, norms, out=np.zeros_like(dots), where=norms > 1e-9)
        return np.clip(cosines, -1.0, 1.0), row_offsets.astype(np.int64)

    def _residual(self, batch: LexicalV2Batch, docs: IntArray) -> FloatArray:
        open_tokens = np.flatnonzero(~batch.token_matched.all(axis=1))
        if open_tokens.size == 0:
            return np.zeros(docs.size)
        terms, offsets = self._lexical.forward(docs)
        distinct, inverse = np.unique(terms, return_inverse=True)
        queries = self.scorer.encode([batch.query.tokens[i] for i in open_tokens])
        similarity = (self._term_vectors[distinct] @ queries.T).astype(np.float64)[inverse]
        partial = residual_maxsim(
            similarity,
            offsets,
            batch.token_matched[open_tokens],
            batch.query.mass[open_tokens],
            self.scorer.theta,
        )
        # Fully matched tokens contribute zero but still count towards the scale.
        share = float(batch.query.mass[open_tokens].sum()) / float(batch.query.mass.sum())
        return partial * share

    def extract_batch(
        self, query: str, doc_ids: Sequence[str], batch: LexicalV2Batch
    ) -> dict[str, FloatArray]:
        """Return static feature columns; `batch` holds lexical features of the same rows."""
        if not doc_ids:
            return {name: np.zeros(0) for name in STATIC_V2_COLUMNS}
        docs = self._lexical.doc_numbers(doc_ids)
        cosines, offsets = self._passage_cosines(query, docs)
        starts = offsets[:-1]
        windows = np.ones(cosines.size, dtype=np.bool_)
        windows[starts] = windows[starts + 1] = False
        return {
            "static_cos": cosines[starts],
            "static_lead_cos": cosines[starts + 1],
            "static_res_maxsim": self._residual(batch, docs),
            "static_best_pass_cos": cosines[starts + 2 + batch.best_window_index],
            "static_max_win_cos": np.maximum.reduceat(np.where(windows, cosines, -1.0), starts),
        }

    def extract_features(
        self, query: str, doc_ids: Sequence[str], batch: LexicalV2Batch
    ) -> list[StaticV2Features]:
        """Return one validated feature record per candidate."""
        columns = self.extract_batch(query, doc_ids, batch)
        return [
            StaticV2Features(**{name: float(column[i]) for name, column in columns.items()})
            for i in range(len(doc_ids))
        ]


# ------------------------------------------------------------------- candidate expansion


class StaticCorpusIndex:
    """Exact nearest-neighbor search over unit document vectors."""

    def __init__(self, scorer: StaticV2Scorer, corpus: Mapping[str, Document]) -> None:
        self._scorer = scorer
        # Ascending IDs make row order the tie-breaker.
        self._doc_ids = sorted(corpus)
        self._rows = {doc_id: i for i, doc_id in enumerate(self._doc_ids)}
        self.matrix: Float32Array = scorer.encode([corpus[d].full_text for d in self._doc_ids])
        self._known = self.matrix.any(axis=1)

    def retrieve(
        self, query: str, top_k: int = 50, *, exclude_doc_ids: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        """Return the top-k documents by (-cosine, doc_id), excluding before the cutoff."""
        vector = self._scorer.encode([query])[0]
        if not vector.any():
            return []
        allowed = self._known.copy()
        for doc_id in exclude_doc_ids:
            if doc_id in self._rows:
                allowed[self._rows[doc_id]] = False
        rows = np.flatnonzero(allowed)
        scores = (self.matrix @ vector)[rows].astype(np.float64)
        return [(self._doc_ids[int(rows[i])], float(scores[i])) for i in top_rows(scores, top_k)]


def candidate_union(
    lexical: Sequence[str], static: Sequence[str], exclude_doc_ids: Collection[str] = ()
) -> list[str]:
    """Merge two rankings into distinct candidates, lexical ones first."""
    excluded = set(exclude_doc_ids)
    return [d for d in dict.fromkeys([*lexical, *static]) if d not in excluded]
