"""BM26-NanoHybrid v3: two complementary static models over one lexical index.

Potion and MRL see the same passages, whole words, and unmatched query tokens. Exact
coverage and both residuals share one denominator, the IDF mass of all query tokens, so
that coverage plus residual equals the full thresholded MaxSim.
"""

from __future__ import annotations

import importlib
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal, Protocol, cast

import numpy as np
import pandas as pd
from model2vec import StaticModel
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.sparse import csr_array

from bm26.config import (
    LEXICAL_V2_FEATURES,
    NANOHYBRID_V3_FEATURES,
    BM25Params,
    QueryWeighting,
)
from bm26.core_v2 import Pos2Params, retrieve_core_v2
from bm26.datasets import Document
from bm26.grammar import certify_nonnegative, compile_equation, parse_equation
from bm26.index import EPS, InvertedIndex
from bm26.lexical_v2 import LexicalV2Batch, LexicalV2Extractor, segment_max
from bm26.static_v2 import (
    DEFAULT_STATIC_MODEL,
    RESIDUAL_THETA,
    Float32Array,
    FloatArray,
    IntArray,
    StaticCorpusIndex,
    StaticV2Extractor,
    StaticV2Scorer,
    _unit_rows,
)

DEFAULT_MRL_MODEL = "sentence-transformers/static-retrieval-mrl-en-v1"
# The locked v2.1 winners of `bm26 v2-astra`. v3 inherits them, constants included.
LEXICAL_V2_1_LAW = (
    "0.86*char4_residual + 0.14*idf_cov + 0.2*ordered_prox + pos_sqrt(bm25_norm + 0.61*early_ev)"
)
NANOHYBRID_V2_1_LAW = (
    "idf_cov + static_cos + log(early_ev + 1) + pos_sqrt(static_lead_cos)"
    " + pos_sqrt(static_res_maxsim)"
)
_ENCODE_CHUNK = 4096

# ----------------------------------------------------------------------------- backends


class StaticBackend(Protocol):
    """A model whose text vectors are normalized sums of one table row per token."""

    model_name: str
    # Row t is what token t adds to a text vector before normalization.
    table: Float32Array

    @property
    def dim(self) -> int:
        """Embedding dimension after truncation."""
        ...

    def tokenize(self, texts: Sequence[str]) -> tuple[IntArray, IntArray]:
        """Return flat token IDs without length truncation, and the offsets of each text."""
        ...

    def encode(self, texts: Sequence[str]) -> Float32Array:
        """Return unit vectors; a text without tokens gets zeros."""
        ...


def _check_truncation(truncate_dim: int | None, dim: int) -> None:
    if truncate_dim is not None and not 1 <= truncate_dim <= dim:
        msg = f"truncate_dim must lie in [1, {dim}], got {truncate_dim}."
        raise ValueError(msg)


class Model2VecBackend:
    """Any Model2Vec checkpoint, encoded exactly as in v2."""

    def __init__(
        self,
        model_name: str = DEFAULT_STATIC_MODEL,
        *,
        model: StaticModel | None = None,
        truncate_dim: int | None = None,
    ) -> None:
        self.model_name = model_name
        self._scorer = StaticV2Scorer(model_name, model=model)
        _check_truncation(truncate_dim, self._scorer.dim)
        self._truncate_dim = truncate_dim
        self.table: Float32Array = self._scorer.table[:, :truncate_dim]

    @property
    def dim(self) -> int:
        """Embedding dimension after truncation."""
        return int(self.table.shape[1])

    def tokenize(self, texts: Sequence[str]) -> tuple[IntArray, IntArray]:
        """Return flat token IDs and the offsets of each text."""
        return self._scorer.tokenize(texts)

    def encode(self, texts: Sequence[str]) -> Float32Array:
        """Return unit vectors, normalized after any truncation."""
        vectors = self._scorer.encode(texts)
        return vectors if self._truncate_dim is None else _unit_rows(vectors[:, : self.dim])


class StaticEmbeddingBackend:
    """A Sentence Transformers `StaticEmbedding` model, evaluated in NumPy.

    `encode` equals `SentenceTransformer.encode(..., normalize_embeddings=True)`. Unlike
    Model2Vec, these models keep the vectors of unknown tokens.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MRL_MODEL,
        *,
        model: Any = None,  # noqa: ANN401
        truncate_dim: int | None = None,
    ) -> None:
        self.model_name = model_name
        if model is None:
            sentence_transformers: Any = importlib.import_module("sentence_transformers")
            model = sentence_transformers.SentenceTransformer(model_name, device="cpu")
        module: Any = model[0]
        embedding: Any = getattr(module, "embedding", None)
        self.mode = str(getattr(embedding, "mode", None))
        # Mean and sum differ by a factor that normalization removes; max is not additive.
        if len(model) != 1 or self.mode not in ("mean", "sum"):
            msg = f"{model_name} is not a single mean- or sum-pooled StaticEmbedding module."
            raise ValueError(msg)
        self._tokenizer: Any = module.tokenizer
        table = embedding.weight.detach().cpu().numpy().astype(np.float32)
        _check_truncation(truncate_dim, table.shape[1])
        self.table: Float32Array = np.ascontiguousarray(table[:, :truncate_dim])

    @property
    def dim(self) -> int:
        """Embedding dimension after truncation."""
        return int(self.table.shape[1])

    def tokenize(self, texts: Sequence[str]) -> tuple[IntArray, IntArray]:
        """Return flat token IDs without special tokens, and the offsets of each text."""
        encodings = self._tokenizer.encode_batch(list(texts), add_special_tokens=False)
        ids = [encoding.ids for encoding in encodings]
        offsets = np.concatenate([[0], np.cumsum([len(i) for i in ids])]).astype(np.int64)
        return np.array([token for part in ids for token in part], dtype=np.int64), offsets

    def encode(self, texts: Sequence[str]) -> Float32Array:
        """Return unit vectors, normalized after any truncation."""
        result = np.zeros((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), _ENCODE_CHUNK):
            chunk = texts[start : start + _ENCODE_CHUNK]
            ids, offsets = self.tokenize(chunk)
            # A sparse product sums table rows without gathering one row per token.
            counts = csr_array(
                (np.ones(ids.size, dtype=np.float32), ids, offsets),
                shape=(len(chunk), self.table.shape[0]),
            )
            result[start : start + len(chunk)] = _unit_rows(counts @ self.table)
        return result


class StaticV3Settings(BaseModel):
    """Models and constants behind the v3 static features."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    potion_model: str = Field(default=DEFAULT_STATIC_MODEL, min_length=1)
    mrl_model: str = Field(default=DEFAULT_MRL_MODEL, min_length=1)
    mrl_dim: int | None = Field(default=None, ge=1)
    theta: float = Field(default=RESIDUAL_THETA, ge=0.0, lt=1.0)
    lexical_law: str = LEXICAL_V2_1_LAW


def load_backends(settings: StaticV3Settings) -> tuple[StaticBackend, StaticBackend]:
    """Load the (Potion, MRL) pair."""
    return (
        Model2VecBackend(settings.potion_model),
        StaticEmbeddingBackend(settings.mrl_model, truncate_dim=settings.mrl_dim),
    )


# ---------------------------------------------------------------------- candidate pools

PoolName = Literal["U1", "U2", "U3", "U4", "U5"]
SourceName = Literal["bm25", "pos2", "potion", "mrl"]
SOURCES: tuple[SourceName, ...] = ("bm25", "pos2", "potion", "mrl")


class PoolSpec(BaseModel):
    """Retrieval depth of each source; zero leaves it out."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bm25: int = 0
    pos2: int = 0
    potion: int = 0
    mrl: int = 0

    @property
    def quotas(self) -> dict[SourceName, int]:
        """Depth of every source that takes part."""
        depths: dict[SourceName, int] = {
            "bm25": self.bm25,
            "pos2": self.pos2,
            "potion": self.potion,
            "mrl": self.mrl,
        }
        return {name: depth for name, depth in depths.items() if depth > 0}

    def __str__(self) -> str:
        return " U ".join(f"{name}@{depth}" for name, depth in self.quotas.items())


POOLS: dict[PoolName, PoolSpec] = {
    "U1": PoolSpec(bm25=100, potion=50),
    "U2": PoolSpec(bm25=100, mrl=50),
    "U3": PoolSpec(bm25=100, potion=25, mrl=25),
    "U4": PoolSpec(bm25=100, potion=50, mrl=50),
    "U5": PoolSpec(pos2=100, potion=25, mrl=25),
}


def rank_column(source: SourceName) -> str:
    """Column holding a candidate's 1-based rank in one source, 0 if it was not retrieved."""
    return f"rank_{source}"


def retrieved_by(frame: pd.DataFrame, source: SourceName, depth: int) -> NDArray[np.bool_]:
    """Return which candidates a source retrieves at a given depth."""
    ranks = frame[rank_column(source)].to_numpy()
    result: NDArray[np.bool_] = (ranks >= 1) & (ranks <= depth)
    return result


def select_pool(frame: pd.DataFrame, pool: PoolSpec) -> pd.DataFrame:
    """Restrict a deeper union to the candidates of one pool.

    Every ranking is a prefix of the same deeper one, so this equals a separate retrieval.
    """
    keep = np.zeros(len(frame), dtype=np.bool_)
    for source, depth in pool.quotas.items():
        keep |= retrieved_by(frame, source, depth)
    return frame[keep].reset_index(drop=True)


class DualStaticCorpusIndex:
    """Lexical and static first stages of one corpus, united into candidate pools."""

    def __init__(
        self,
        index: InvertedIndex,
        corpus: Mapping[str, Document],
        potion: StaticBackend,
        mrl: StaticBackend,
        *,
        bm25: BM25Params | None = None,
        pos2: Pos2Params | None = None,
        weighting: QueryWeighting = "binary",
    ) -> None:
        self._index = index
        self._bm25 = bm25 or BM25Params()
        self._pos2 = pos2 or Pos2Params()
        self._weighting = weighting
        self._corpus = corpus
        self._backends: dict[SourceName, StaticBackend] = {"potion": potion, "mrl": mrl}
        # Document vectors are computed for the sources that are really used.
        self._neighbors: dict[SourceName, StaticCorpusIndex] = {}

    def prepare(self, sources: Collection[SourceName]) -> None:
        """Encode the corpus for the given sources, outside any measured retrieval."""
        for source in sources:
            if source in self._backends and source not in self._neighbors:
                self._neighbors[source] = StaticCorpusIndex(
                    _as_v2(self._backends[source]), self._corpus
                )

    def retrieve(
        self,
        source: SourceName,
        query: str,
        top_k: int,
        *,
        exclude_doc_ids: Collection[str] = (),
    ) -> list[str]:
        """Return one source's ranking, excluding documents before the cutoff."""
        if source == "bm25":
            hits = self._index.retrieve_bm25(
                query,
                top_k,
                self._bm25,
                weighting=self._weighting,
                exclude_doc_ids=exclude_doc_ids,
            )
        elif source == "pos2":
            hits = retrieve_core_v2(
                self._index,
                query,
                self._pos2,
                top_k,
                weighting=self._weighting,
                exclude_doc_ids=exclude_doc_ids,
            )
        else:
            self.prepare([source])
            hits = self._neighbors[source].retrieve(query, top_k, exclude_doc_ids=exclude_doc_ids)
        return [doc_id for doc_id, _ in hits]

    def candidates(
        self, query: str, pool: PoolSpec, *, exclude_doc_ids: Collection[str] = ()
    ) -> pd.DataFrame:
        """Return one pool's distinct candidates with their rank in each of its sources."""
        return unite(
            {
                source: self.retrieve(source, query, depth, exclude_doc_ids=exclude_doc_ids)
                for source, depth in pool.quotas.items()
            }
        )


def unite(rankings: Mapping[SourceName, Sequence[str]]) -> pd.DataFrame:
    """Merge rankings into distinct candidates with one rank column per source."""
    doc_ids = list(dict.fromkeys(d for ranking in rankings.values() for d in ranking))
    columns: dict[str, Any] = {"doc_id": doc_ids}
    for source in SOURCES:
        ranks = {d: i for i, d in enumerate(rankings.get(source, ()), start=1)}
        columns[rank_column(source)] = np.array([ranks.get(d, 0) for d in doc_ids], dtype=np.int64)
    return pd.DataFrame(columns)


# ----------------------------------------------------------------------------- features


def _as_v2(backend: StaticBackend) -> StaticV2Scorer:
    """Pass a backend to v2 code, which only uses the members of `StaticBackend`."""
    return cast(StaticV2Scorer, backend)


def term_evidence(similarity: FloatArray, offsets: IntArray, theta: float) -> FloatArray:
    """Return thresholded MaxSim h(max cos), one row per query token and column per document.

    `similarity` has one row per document term; document j owns offsets[j]:offsets[j + 1].
    """
    best = segment_max(similarity, offsets).T
    result: FloatArray = np.clip((best - theta) / (1.0 - theta), 0.0, 1.0)
    return result


def derived_columns(columns: Mapping[str, FloatArray], lexical_score: FloatArray) -> dict[str, Any]:
    """Return the nonnegative inputs of the v3 laws."""
    potion = np.maximum(0.0, columns["static_cos"])
    mrl = np.maximum(0.0, columns["static_mrl_cos"])
    return {
        "lex_v2_1": lexical_score,
        "pos_potion": potion,
        "pos_mrl": mrl,
        "pos_mrl_pass": np.maximum(0.0, columns["static_mrl_best_pass_cos"]),
        "static_agree": np.sqrt(potion * mrl),
        "static_res_mean": 0.5 * (columns["static_res_maxsim"] + columns["static_mrl_res_maxsim"]),
    }


class DualStaticV3Extractor:
    """Extracts all NanoHybrid v3 features of a query's candidates.

    Every feature depends on the query and one document only, never on other candidates.
    """

    def __init__(
        self,
        lexical: LexicalV2Extractor,
        corpus: Mapping[str, Document],
        potion: StaticBackend,
        mrl: StaticBackend,
        *,
        theta: float = RESIDUAL_THETA,
        lexical_law: str = LEXICAL_V2_1_LAW,
    ) -> None:
        if not 0.0 <= theta < 1.0:
            msg = "theta must lie in [0, 1)."
            raise ValueError(msg)
        law = parse_equation(lexical_law, LEXICAL_V2_FEATURES)
        if not certify_nonnegative(law):
            msg = f"The lexical law must be provably monotone and nonnegative: {lexical_law}"
            raise ValueError(msg)
        self._law = compile_equation(law, LEXICAL_V2_FEATURES)
        self._theta = theta
        self._lexical = lexical
        self._potion = StaticV2Extractor(_as_v2(potion), lexical, corpus)
        self._mrl = StaticV2Extractor(_as_v2(mrl), lexical, corpus)

    def _evidence(self, batch: LexicalV2Batch, tokens: IntArray, docs: IntArray) -> list[Any]:
        """Return (Potion, MRL) evidence of the given query tokens in each document."""
        terms, offsets = self._lexical.forward(docs)
        distinct, inverse = np.unique(terms, return_inverse=True)
        words = [batch.query.tokens[i] for i in tokens]
        found = []
        for view in (self._potion, self._mrl):
            similarity = view._term_vectors[distinct] @ view.scorer.encode(words).T
            found.append(
                term_evidence(similarity.astype(np.float64)[inverse], offsets, self._theta)
            )
        return found

    def _residuals(self, batch: LexicalV2Batch, docs: IntArray) -> dict[str, FloatArray]:
        """Return coverage and residuals, all divided by the IDF mass of all query tokens."""
        mass = batch.query.mass
        total = float(mass.sum()) + EPS
        potion = mrl = agree = np.zeros(docs.size)
        tokens = np.flatnonzero(~batch.token_matched.all(axis=1))
        if tokens.size:
            unmatched = ~batch.token_matched[tokens]
            by_potion, by_mrl = (e * unmatched for e in self._evidence(batch, tokens, docs))
            share = mass[tokens] / total
            potion, mrl = share @ by_potion, share @ by_mrl
            # Both models have to explain the same missing term.
            agree = share @ np.sqrt(by_potion * by_mrl)
        return {
            "static_res_maxsim": potion,
            "static_mrl_res_maxsim": mrl,
            "static_res_agree": agree,
            "idf_cov_all": mass @ batch.token_matched / total,
        }

    def full_maxsim(self, query: str, doc_ids: Sequence[str]) -> tuple[FloatArray, FloatArray]:
        """Return (Potion, MRL) thresholded MaxSim over all query tokens, matched or not.

        A diagnostic: it equals `idf_cov_all` plus the model's residual if every matched
        token has a nonzero vector.
        """
        batch = self._lexical.extract_batch(query, doc_ids)
        docs = self._lexical.doc_numbers(doc_ids)
        potion, mrl = self._evidence(batch, np.arange(len(batch.query.tokens)), docs)
        share = batch.query.mass / (float(batch.query.mass.sum()) + EPS)
        return share @ potion, share @ mrl

    def extract_batch(
        self, query: str, doc_ids: Sequence[str], batch: LexicalV2Batch | None = None
    ) -> dict[str, FloatArray]:
        """Return all columns of `NANOHYBRID_V3_FEATURES`.

        `batch` may hold lexical features that were already computed for the same rows.
        """
        if not doc_ids:
            return {name: np.zeros(0) for name in NANOHYBRID_V3_FEATURES}
        batch = batch or self._lexical.extract_batch(query, doc_ids)
        docs = self._lexical.doc_numbers(doc_ids)
        # Rows of a document: whole text, lead, then its passages.
        cosines, offsets = self._potion._passage_cosines(query, docs)
        starts = offsets[:-1]
        passages = np.ones(cosines.size, dtype=np.bool_)
        passages[starts] = passages[starts + 1] = False
        mrl_cosines, _ = self._mrl._passage_cosines(query, docs)
        best = starts + 2 + batch.best_window_index
        columns: dict[str, FloatArray] = {
            **batch.columns,
            "static_cos": cosines[starts],
            "static_lead_cos": cosines[starts + 1],
            "static_best_pass_cos": cosines[best],
            "static_max_win_cos": np.maximum.reduceat(np.where(passages, cosines, -1.0), starts),
            "static_mrl_cos": mrl_cosines[starts],
            "static_mrl_best_pass_cos": mrl_cosines[best],
            **self._residuals(batch, docs),
        }
        lexical_score = np.broadcast_to(
            self._law(*(columns[name] for name in LEXICAL_V2_FEATURES)), (docs.size,)
        )
        columns.update(derived_columns(columns, lexical_score))
        return {name: columns[name] for name in NANOHYBRID_V3_FEATURES}
