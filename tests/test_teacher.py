"""Teacher plumbing with stub models: no downloads, GPU, or vLLM needed."""

import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import make_dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from numpy.typing import NDArray
from transformers import Qwen3Config, Qwen3ForCausalLM

from bm26.config import (
    BM25Params,
    DatasetSplitSpec,
    TeacherBackend,
    TeacherConfig,
)
from bm26.datasets import Document, RetrievalDataset
from bm26.index import InvertedIndex
from bm26.teacher import (
    FloatArray,
    PairTruncator,
    ScoredPoolMetadata,
    TextPair,
    TruncationStats,
    audit_parity,
    audit_saturation,
    causal_yes_no_logits,
    create_teacher,
    load_scored_pool,
    probability_to_logit,
    resolve_backend,
    row_cosine,
    save_scored_pool,
    score_candidate_pool,
)


class WordTokenizer:
    """Whitespace tokenizer exposing the parts of the Hugging Face API that are used."""

    def __init__(self) -> None:
        self.words: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self.words:
                self.words.append(word)
            ids.append(self.words.index(word))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self.words[i] for i in ids)

    def num_special_tokens_to_add(self, pair: bool) -> int:
        return 4


def test_probability_to_logit_round_trips_and_stays_finite() -> None:
    logits = np.array([-12.0, -1.0, 0.0, 3.0, 12.0])
    assert probability_to_logit(1 / (1 + np.exp(-logits))) == pytest.approx(logits)
    extremes = probability_to_logit([0.0, 1.0])
    assert np.all(np.isfinite(extremes))
    assert extremes[0] == pytest.approx(-extremes[1])


@pytest.mark.parametrize("bad", [[1.5], [-0.1], [float("nan")]])
def test_probability_to_logit_rejects_non_probabilities(
    bad: list[float],
) -> None:
    with pytest.raises(ValueError, match="probabilities"):
        probability_to_logit(bad)


def test_truncation_reserves_document_budget_and_counts() -> None:
    config = TeacherConfig(max_total_tokens=20, max_query_tokens=4, min_document_tokens=5)
    tokenizer = WordTokenizer()
    truncator = PairTruncator(tokenizer.encode, tokenizer.decode, 6, config)
    long_doc = " ".join(f"w{i}" for i in range(30))
    pairs, stats = truncator.truncate([("a b c d e f", long_doc), ("a b", "short  doc")])
    assert pairs[0][0] == "a b c d"
    assert pairs[0][1].split() == long_doc.split()[:10]
    assert pairs[1] == (
        "a b",
        "short  doc",
    )  # Untouched text is not re-decoded.
    assert stats == TruncationStats(
        num_pairs=2,
        queries_truncated=1,
        documents_truncated=1,
        document_tokens_original=32,
        document_tokens_kept=12,
    )
    with pytest.raises(ValueError, match="min_document_tokens"):
        PairTruncator(tokenizer.encode, tokenizer.decode, 12, config)


def test_backend_resolution(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    qwen = TeacherConfig()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert resolve_backend(qwen) == "transformers"
    assert "vLLM is not installed" in caplog.text
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert resolve_backend(qwen) == "vllm"
    bge = TeacherConfig(model_name="BAAI/bge-reranker-base")
    assert resolve_backend(bge) == "cross_encoder"
    for config in (
        qwen.model_copy(update={"backend": "cross_encoder"}),
        bge.model_copy(update={"backend": "vllm"}),
    ):
        with pytest.raises(ValueError, match="does not support"):
            resolve_backend(config)


@pytest.mark.parametrize(
    ("engine_field", "expected"),
    [("task", ("task", "score")), ("runner", ("runner", "pooling"))],
)
def test_vllm_teacher_builds_prompts_and_recovers_logits(
    monkeypatch: pytest.MonkeyPatch,
    engine_field: str,
    expected: tuple[str, str],
) -> None:
    created: dict[str, Any] = {}

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            created.update(kwargs)

        def get_tokenizer(self) -> WordTokenizer:
            return WordTokenizer()

        def score(self, queries: list[str], documents: list[str]) -> list[SimpleNamespace]:
            created["texts"] = list(zip(queries, documents, strict=True))
            return [SimpleNamespace(outputs=SimpleNamespace(score=0.75)) for _ in queries]

    vllm: Any = ModuleType("vllm")
    vllm.LLM = FakeLLM
    arg_utils: Any = ModuleType("vllm.engine.arg_utils")
    arg_utils.EngineArgs = make_dataclass("EngineArgs", [engine_field])
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.engine", ModuleType("vllm.engine"))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", arg_utils)

    teacher = create_teacher(TeacherConfig(backend="vllm"))
    logits, stats = teacher.score_pairs([("red fox", "a fox"), ("sky", "blue")])
    assert logits == pytest.approx([np.log(3)] * 2)
    assert stats.num_pairs == 2
    assert created[expected[0]] == expected[1]
    assert created["hf_overrides"] == {
        "architectures": ["Qwen3ForSequenceClassification"],
        "classifier_from_token": ["no", "yes"],
        "is_original_qwen3_reranker": True,
    }
    query, document = created["texts"][0]
    assert query.startswith("<|im_start|>system\n")
    assert query.endswith("\n<Query>: red fox\n")
    assert document.startswith("<Document>: a fox<|im_end|>")
    assert document.endswith("<think>\n\n</think>\n\n")


def test_causal_logits_match_full_forward_and_ignore_left_padding() -> None:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    model: Any = Qwen3ForCausalLM(config)
    model.eval()
    ids = torch.tensor([[5, 6, 7, 8]])
    padded = torch.tensor([[0, 0, 5, 6, 7, 8]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    with torch.inference_mode():
        full = model(input_ids=ids).logits[0, -1]
        plain = causal_yes_no_logits(model, ids, torch.ones_like(ids), 3, 4)
        left_padded = causal_yes_no_logits(model, padded, mask, 3, 4)
    assert plain.item() == pytest.approx((full[3] - full[4]).item(), abs=1e-5)
    assert left_padded.item() == pytest.approx(plain.item(), abs=1e-4)


def test_cross_encoder_teacher_requests_raw_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: dict[str, Any] = {}

    class FakeCrossEncoder:
        def __init__(self, name: str, **kwargs: Any) -> None:
            created.update(kwargs)
            self.tokenizer = WordTokenizer()

        def predict(self, pairs: list[TextPair], **kwargs: Any) -> NDArray[np.float32]:
            return np.array(
                [float(len(document)) for _, document in pairs],
                dtype=np.float32,
            )

    monkeypatch.setattr("sentence_transformers.CrossEncoder", FakeCrossEncoder)
    teacher = create_teacher(TeacherConfig(model_name="BAAI/bge-reranker-base"))
    assert teacher.backend == "cross_encoder"
    assert isinstance(created["activation_fn"], torch.nn.Identity)
    assert teacher.score_pairs([("q", "ab"), ("q", "abcd")])[0].tolist() == [
        2.0,
        4.0,
    ]
    assert teacher.score_pairs([])[0].size == 0


def test_row_cosine_handles_zero_vectors() -> None:
    left = [[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]
    right = [[2.0, 0.0], [1.0, -1.0], [1.0, 0.0]]
    assert row_cosine(left, right).tolist() == pytest.approx([1.0, 0.0, 0.0])


class LengthTeacher:
    config = TeacherConfig()
    backend: TeacherBackend = "transformers"

    def score_pairs(self, pairs: Sequence[TextPair]) -> tuple[FloatArray, TruncationStats]:
        logits = np.array([float(len(document)) for _, document in pairs])
        return logits, TruncationStats(num_pairs=len(pairs))


@pytest.fixture
def scored() -> tuple[pd.DataFrame, ScoredPoolMetadata]:
    spec = DatasetSplitSpec(name="scifact", split="train")
    dataset = RetrievalDataset(
        name=spec.name,
        split=spec.split,
        corpus={
            "a": Document(doc_id="a", title="red", text="fox"),
            "b": Document(doc_id="b", text="blue"),
        },
        queries={"q": "red fox"},
        qrels={"q": {"a": 1.0}},
    )
    frame, _ = score_candidate_pool(
        dataset,
        InvertedIndex(dataset.corpus),
        {"q": ["b", "a"]},
        LengthTeacher(),
    )
    metadata = ScoredPoolMetadata(
        dataset=spec,
        candidate_source="bm25_top100",
        seed=42,
        max_queries=None,
        teacher=LengthTeacher.config,
        teacher_backend="transformers",
        static_embed_model=None,
        bm25=BM25Params(),
        query_weighting="binary",
    )
    return frame, metadata


def test_scored_pool_aligns_targets_with_features(
    scored: tuple[pd.DataFrame, ScoredPoolMetadata],
) -> None:
    frame, _ = scored
    assert frame["doc_id"].tolist() == ["b", "a"]
    assert frame["teacher_logit"].tolist() == [4.0, 7.0]
    assert frame["cov"].tolist() == [0.0, 1.0]


def test_parquet_cache_round_trip(
    scored: tuple[pd.DataFrame, ScoredPoolMetadata], tmp_path: Path
) -> None:
    frame, metadata = scored
    path = tmp_path / "nested" / "pool.parquet"
    save_scored_pool(path, frame, metadata)
    loaded, loaded_metadata = load_scored_pool(path, expected=metadata)
    pd.testing.assert_frame_equal(loaded, frame)
    assert loaded_metadata == metadata
    assert [p.name for p in path.parent.iterdir()] == ["pool.parquet"]


def test_parquet_cache_rejects_stale_or_malformed_data(
    scored: tuple[pd.DataFrame, ScoredPoolMetadata], tmp_path: Path
) -> None:
    frame, metadata = scored
    path = tmp_path / "pool.parquet"
    save_scored_pool(path, frame, metadata)
    with pytest.raises(ValueError, match=r"different settings: \['seed'\]"):
        load_scored_pool(path, expected=metadata.model_copy(update={"seed": 1}))
    with pytest.raises(ValueError, match="teacher_logit"):
        save_scored_pool(path, frame.drop(columns="teacher_logit"), metadata)
    with pytest.raises(ValueError, match="duplicate"):
        save_scored_pool(path, pd.concat([frame, frame]), metadata)
    frame.to_parquet(path)
    with pytest.raises(ValueError, match="no BM26 metadata"):
        load_scored_pool(path)


def test_default_budget_fits_long_queries() -> None:
    config = TeacherConfig()
    assert (config.max_total_tokens, config.max_query_tokens, config.min_document_tokens) == (
        1024,
        256,
        256,
    )


def test_saturation_audit_counts_clipped_and_tied_logits() -> None:
    audit = audit_saturation(probability_to_logit([0.0, 1.0, 1.0, 0.5]))
    assert audit.fraction_clipped == 0.75
    assert audit.fraction_tied == 0.25
    assert audit_saturation([-3.0, 2.0]).fraction_clipped == 0.0


def test_parity_audit_ignores_clipped_pairs_for_differences_only() -> None:
    top = float(probability_to_logit([1.0])[0])
    audit = audit_parity([1.0, 2.0, 3.0, 20.0], [1.5, 2.0, 1.0, top])
    assert audit.max_abs_logit_difference == pytest.approx(2.0)
    assert audit.pairwise_disagreement == pytest.approx(2 / 6)
    with pytest.raises(ValueError, match="equally long"):
        audit_parity([1.0], [1.0])
