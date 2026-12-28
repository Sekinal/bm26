"""Dataset assembly, split hygiene, and leakage guards (no network)."""

from collections.abc import Callable, Sequence
from typing import Any

import pytest
from pydantic import ValidationError

import bm26.datasets as datasets_module
from bm26.config import DatasetSplitSpec, PipelineConfig
from bm26.datasets import (
    Document,
    RetrievalDataset,
    Row,
    build_retrieval_dataset,
    load_beir_dataset,
)
from bm26.index import InvertedIndex

SPEC = DatasetSplitSpec(name="scifact", split="test")
CORPUS: list[Row] = [{"_id": f"d{i}", "title": f"T{i}", "text": f"body {i}"} for i in range(5)]
QUERIES: list[Row] = [{"_id": f"q{i}", "text": f"query {i}"} for i in range(30)]
QRELS: list[Row] = [{"query-id": f"q{i}", "corpus-id": "d0", "score": 1} for i in range(30)]


def build(
    corpus: Sequence[Row] = CORPUS,
    queries: Sequence[Row] = QUERIES,
    qrels: Sequence[Row] = QRELS,
    **kwargs: Any,
) -> RetrievalDataset:
    return build_retrieval_dataset(
        SPEC, corpus_rows=corpus, query_rows=queries, qrels_rows=qrels, **kwargs
    )


def test_qrels_keep_nonpositive_judgments() -> None:
    qrels: list[Row] = [
        {"query-id": "q0", "corpus-id": "d0", "score": 2},
        {"query-id": "q0", "corpus-id": "d1", "score": 0},
        {"query-id": "q0", "corpus-id": "d2", "score": -1},
        {"query-id": "q1", "corpus-id": "d3", "score": 0},
    ]
    dataset = build(qrels=qrels)
    assert dataset.qrels == {
        "q0": {"d0": 2.0, "d1": 0.0, "d2": -1.0},
        "q1": {"d3": 0.0},
    }
    assert dataset.positive_qrels() == {"q0": {"d0": 2.0}}


def test_only_judged_queries_are_kept() -> None:
    dataset = build(qrels=QRELS[:3])
    assert set(dataset.queries) == set(dataset.qrels) == {"q0", "q1", "q2"}


def test_subsampling_is_seeded_random_and_order_independent() -> None:
    first = build(max_queries=8, seed=1)
    again = build(queries=QUERIES[::-1], qrels=QRELS[::-1], max_queries=8, seed=1)
    other = build(max_queries=8, seed=2)
    assert len(first.queries) == 8
    assert first.queries == again.queries
    assert set(first.queries) == set(first.qrels)
    assert set(first.queries) != set(other.queries)
    assert set(first.queries) != set(sorted(str(q["_id"]) for q in QUERIES)[:8])
    assert len(build(max_queries=100).queries) == 30


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"corpus": [*CORPUS, CORPUS[0]]}, "Duplicate corpus ID"),
        ({"queries": [*QUERIES, QUERIES[0]]}, "Duplicate query ID"),
        ({"corpus": []}, "corpus is empty"),
        ({"queries": []}, "have no text"),
        ({"qrels": []}, "no judged queries"),
        (
            {"qrels": [*QRELS, {**QRELS[0], "score": 0}]},
            "Conflicting judgments",
        ),
        ({"max_queries": 0}, "max_queries"),
    ],
)
def test_invalid_inputs_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build(**kwargs)


def test_missing_score_is_not_assumed() -> None:
    with pytest.raises(KeyError, match="score"):
        build(qrels=[{"query-id": "q0", "corpus-id": "d0"}])


def test_dangling_positive_judgments_are_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    build(qrels=[{"query-id": "q0", "corpus-id": "missing", "score": 1}])
    assert "1 positive judgments reference unindexed documents" in caplog.text


def test_identical_ids_are_excluded_before_the_cutoff() -> None:
    corpus: list[Row] = [{"_id": f"q{i}", "text": "same words"} for i in range(3)]
    qrels: list[Row] = [{"query-id": "q0", "corpus-id": "q1", "score": 1}]
    dataset = build(corpus=corpus, qrels=qrels)
    index = InvertedIndex(dataset.corpus)
    hits = index.retrieve_bm25("same words", 2, exclude_doc_ids=dataset.excluded_doc_ids("q0"))
    assert [doc_id for doc_id, _ in hits] == ["q1", "q2"]

    kept = build(corpus=corpus, qrels=qrels, exclude_identical_ids=False)
    assert kept.excluded_doc_ids("q0") == frozenset()


Call = tuple[str, str, str | None]


def fake_load_dataset(calls: list[Call]) -> Callable[..., object]:
    tables: dict[str, object] = {
        "corpus": CORPUS,
        "queries": QUERIES,
        "default": {"train": QRELS[:1], "test": QRELS},
    }

    def load(repo_id: str, config: str, split: str | None = None) -> object:
        calls.append((repo_id, config, split))
        return tables[config]

    return load


def test_loader_reads_the_requested_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Call] = []
    monkeypatch.setattr(datasets_module, "load_dataset", fake_load_dataset(calls))
    dataset = load_beir_dataset(SPEC)
    assert (dataset.name, dataset.split, len(dataset.queries)) == (
        "scifact",
        "test",
        30,
    )
    assert {repo_id for repo_id, _, _ in calls} == {"mteb/scifact"}


def test_missing_split_raises_and_lists_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Call] = []
    monkeypatch.setattr(datasets_module, "load_dataset", fake_load_dataset(calls))
    with pytest.raises(ValueError, match=r"'dev'.*\['test', 'train'\]"):
        load_beir_dataset(DatasetSplitSpec(name="scifact", split="dev"))
    assert len(calls) == 1  # Failed before downloading the corpus.


def test_document_full_text() -> None:
    assert Document(doc_id="d", title="A", text="b").full_text == "A b"
    assert Document(doc_id="d", text="b").full_text == "b"


def test_pipeline_config_rejects_leakage() -> None:
    PipelineConfig()
    with pytest.raises(ValidationError, match="also appear in train/dev"):
        PipelineConfig(eval_datasets=(DatasetSplitSpec(name="fiqa", split="test"),))
    with pytest.raises(ValidationError, match="more than once"):
        PipelineConfig(dev_datasets=(DatasetSplitSpec(name="fiqa", split="train"),))
