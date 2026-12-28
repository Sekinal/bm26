"""Clean BEIR dataset loader backed by Hugging Face MTEB Parquet repositories."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping

import numpy as np
from datasets import load_dataset
from pydantic import BaseModel, ConfigDict

from bm26.config import DatasetName, DatasetSplitSpec

logger = logging.getLogger(__name__)

Row = Mapping[str, object]


class Document(BaseModel):
    """A single corpus document with optional title and body text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    title: str = ""
    text: str = ""

    @property
    def full_text(self) -> str:
        """Return combined title and body text for cross-encoding (never for indexing)."""
        return f"{self.title} {self.text}".strip()


class RetrievalDataset(BaseModel):
    """In-memory BEIR benchmark dataset restricted to the judged queries of one split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: DatasetName
    split: str
    corpus: dict[str, Document]
    queries: dict[str, str]
    # All judgments, including explicitly non-relevant (<= 0) ones.
    qrels: dict[str, dict[str, float]]
    exclude_identical_ids: bool = True

    def positive_qrels(self) -> dict[str, dict[str, float]]:
        """Return only strictly positive judgments, dropping queries without any."""
        positives = {
            qid: {doc_id: rel for doc_id, rel in rels.items() if rel > 0.0}
            for qid, rels in self.qrels.items()
        }
        return {qid: rels for qid, rels in positives.items() if rels}

    def excluded_doc_ids(self, query_id: str) -> frozenset[str]:
        """Return documents that must not be retrieved for a query.

        BEIR ignores a document sharing the query's ID (ArguAna queries are themselves
        corpus documents). Pass this to the retrieval functions so that the exclusion
        happens before the top-k cutoff.
        """
        return frozenset({query_id}) if self.exclude_identical_ids else frozenset()


def _first_present(row: Row, keys: tuple[str, ...]) -> str:
    for key in keys:
        if row.get(key) is not None:
            return str(row[key])
    msg = f"None of expected keys {keys} found in row with keys {list(row.keys())}"
    raise KeyError(msg)


def _text(row: Row, key: str) -> str:
    return str(row.get(key) or "").strip()


def _parse_corpus(rows: Iterable[Row]) -> dict[str, Document]:
    corpus: dict[str, Document] = {}
    for row in rows:
        doc_id = _first_present(row, ("_id", "id", "corpus-id"))
        if doc_id in corpus:
            msg = f"Duplicate corpus ID {doc_id!r}."
            raise ValueError(msg)
        corpus[doc_id] = Document(doc_id=doc_id, title=_text(row, "title"), text=_text(row, "text"))
    return corpus


def _parse_queries(rows: Iterable[Row]) -> dict[str, str]:
    queries: dict[str, str] = {}
    for row in rows:
        qid = _first_present(row, ("_id", "id", "query-id"))
        if qid in queries:
            msg = f"Duplicate query ID {qid!r}."
            raise ValueError(msg)
        queries[qid] = _text(row, "text")
    return queries


def _parse_qrels(rows: Iterable[Row]) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for row in rows:
        qid = _first_present(row, ("query-id", "query_id", "qid"))
        doc_id = _first_present(row, ("corpus-id", "corpus_id", "doc_id"))
        score = float(_first_present(row, ("score",)))
        previous = qrels.setdefault(qid, {}).setdefault(doc_id, score)
        if previous != score:
            msg = f"Conflicting judgments for ({qid!r}, {doc_id!r}): {previous} and {score}."
            raise ValueError(msg)
    return qrels


def build_retrieval_dataset(
    spec: DatasetSplitSpec,
    *,
    corpus_rows: Iterable[Row],
    query_rows: Iterable[Row],
    qrels_rows: Iterable[Row],
    max_queries: int | None = None,
    seed: int = 42,
    exclude_identical_ids: bool = True,
) -> RetrievalDataset:
    """Validate raw BEIR rows and assemble a dataset, optionally subsampling queries."""
    if max_queries is not None and max_queries < 1:
        msg = "max_queries must be positive."
        raise ValueError(msg)
    label = f"{spec.name}/{spec.split}"
    corpus = _parse_corpus(corpus_rows)
    all_queries = _parse_queries(query_rows)
    qrels = _parse_qrels(qrels_rows)
    if not corpus:
        msg = f"{label}: corpus is empty."
        raise ValueError(msg)
    missing = sorted(qrels.keys() - all_queries.keys())
    if missing:
        msg = f"{label}: {len(missing)} judged queries have no text, e.g. {missing[:5]}."
        raise ValueError(msg)

    # Sorting first makes the sample independent of the upstream row order.
    selected = sorted(qrels)
    if not selected:
        msg = f"{label}: no judged queries."
        raise ValueError(msg)
    if max_queries is not None and len(selected) > max_queries:
        rng = np.random.default_rng(seed)
        picks = np.sort(rng.choice(len(selected), size=max_queries, replace=False))
        selected = [selected[int(i)] for i in picks]

    dataset = RetrievalDataset(
        name=spec.name,
        split=spec.split,
        corpus=corpus,
        queries={qid: all_queries[qid] for qid in selected},
        qrels={qid: qrels[qid] for qid in selected},
        exclude_identical_ids=exclude_identical_ids,
    )
    # Kept, because BEIR also counts them in the ideal DCG, but never silently.
    dangling = sum(
        doc_id not in corpus for rels in dataset.positive_qrels().values() for doc_id in rels
    )
    if dangling:
        logger.warning("%s: %d positive judgments reference unindexed documents.", label, dangling)
    return dataset


def load_beir_dataset(
    spec: DatasetSplitSpec,
    *,
    max_queries: int | None = None,
    seed: int = 42,
    exclude_identical_ids: bool = True,
) -> RetrievalDataset:
    """Load a BEIR retrieval benchmark from `mteb/<name>` Parquet tables."""
    repo_id = f"mteb/{spec.name}"
    # Checked first so that a bad split fails before the corpus is downloaded.
    qrels_splits = load_dataset(repo_id, "default")
    if spec.split not in qrels_splits:
        msg = f"{spec.name}: requested split {spec.split!r}, available: {sorted(qrels_splits)}"
        raise ValueError(msg)
    return build_retrieval_dataset(
        spec,
        corpus_rows=load_dataset(repo_id, "corpus", split="corpus"),
        query_rows=load_dataset(repo_id, "queries", split="queries"),
        qrels_rows=qrels_splits[spec.split],
        max_queries=max_queries,
        seed=seed,
        exclude_identical_ids=exclude_identical_ids,
    )
