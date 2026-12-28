"""Neural reranker teachers, static embeddings, and Parquet caching of scored pools.

Every teacher returns unsaturated relevance logits (log-odds), whichever backend runs it.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from model2vec import StaticModel
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict
from scipy.stats import spearmanr

from bm26.config import (
    BM25Params,
    DatasetSplitSpec,
    QueryWeighting,
    TeacherBackend,
    TeacherConfig,
)
from bm26.datasets import RetrievalDataset
from bm26.index import InvertedIndex, LexicalFeatures

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
TextPair = tuple[str, str]

# Probabilities arrive as float32, whose spacing just below 1 is about 6e-8. Clipping
# here bounds recovered logits to about +/-16.1.
PROBABILITY_EPS = 1e-7

_CACHE_METADATA_KEY = b"bm26"
_KEY_COLUMNS = ("query_id", "doc_id")

_QWEN_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
_QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def probability_to_logit(probabilities: ArrayLike, eps: float = PROBABILITY_EPS) -> FloatArray:
    """Invert a sigmoid, clipping to [eps, 1 - eps] so that the logits stay finite."""
    if not 0.0 < eps < 0.5:
        msg = "eps must lie in (0, 0.5)."
        raise ValueError(msg)
    p = np.asarray(probabilities, dtype=np.float64)
    if not np.all((p >= 0.0) & (p <= 1.0)):
        msg = "Expected probabilities in [0, 1]; the backend may be returning raw logits."
        raise ValueError(msg)
    clipped = np.clip(p, eps, 1.0 - eps)
    logits: FloatArray = np.log(clipped) - np.log1p(-clipped)
    return logits


class SaturationAudit(BaseModel):
    """How many teacher targets are censored by probability clipping or tied."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_pairs: int
    fraction_clipped: float
    fraction_tied: float
    min_logit: float
    max_logit: float


class ParityAudit(BaseModel):
    """Agreement of two backends on the same pairs, ignoring clipped ones for differences."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_pairs: int
    spearman: float
    pairwise_disagreement: float
    # None if every pair is clipped by at least one backend.
    max_abs_logit_difference: float | None


def _is_clipped(logits: FloatArray, eps: float) -> NDArray[np.bool_]:
    limit = float(np.log1p(-eps) - np.log(eps))
    clipped: NDArray[np.bool_] = np.abs(logits) >= limit * (1.0 - 1e-9)
    return clipped


def audit_saturation(logits: ArrayLike, eps: float = PROBABILITY_EPS) -> SaturationAudit:
    """Measure clipping: a clipped logit is a bound on the true margin, not its value."""
    z = np.asarray(logits, dtype=np.float64)
    if z.size == 0:
        msg = "Cannot audit an empty set of logits."
        raise ValueError(msg)
    return SaturationAudit(
        num_pairs=int(z.size),
        fraction_clipped=float(np.mean(_is_clipped(z, eps))),
        fraction_tied=1.0 - np.unique(z).size / z.size,
        min_logit=float(z.min()),
        max_logit=float(z.max()),
    )


def audit_parity(
    reference: ArrayLike, candidate: ArrayLike, eps: float = PROBABILITY_EPS
) -> ParityAudit:
    """Compare a backend with a reference that scored the same pairs in the same order."""
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        msg = "Parity needs two equally long vectors with at least two logits."
        raise ValueError(msg)
    left, right = np.triu_indices(a.size, k=1)
    usable = ~(_is_clipped(a, eps) | _is_clipped(b, eps))
    return ParityAudit(
        num_pairs=int(a.size),
        spearman=float(spearmanr(a, b).statistic),
        pairwise_disagreement=float(
            np.mean(np.sign(a[left] - a[right]) != np.sign(b[left] - b[right]))
        ),
        max_abs_logit_difference=(
            float(np.max(np.abs(a - b)[usable])) if bool(usable.any()) else None
        ),
    )


# ---------------------------------------------------------------------------- truncation


class TruncationStats(BaseModel):
    """How much input the truncation policy removed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_pairs: int = 0
    queries_truncated: int = 0
    documents_truncated: int = 0
    document_tokens_original: int = 0
    document_tokens_kept: int = 0


class PairTruncator:
    """Cap the query first, then give the document all of the remaining token budget."""

    def __init__(
        self,
        encode: Callable[[str], list[int]],
        decode: Callable[[list[int]], str],
        overhead_tokens: int,
        config: TeacherConfig,
    ) -> None:
        self._encode = encode
        self._decode = decode
        self._max_query = config.max_query_tokens
        self._budget = config.max_total_tokens - overhead_tokens
        if self._budget - self._max_query < config.min_document_tokens:
            msg = (
                f"The prompt template uses {overhead_tokens} of {config.max_total_tokens} tokens, "
                f"leaving fewer than min_document_tokens={config.min_document_tokens} after a "
                f"{self._max_query}-token query."
            )
            raise ValueError(msg)

    def _cut(self, text: str, limit: int) -> tuple[str, int, int]:
        ids = self._encode(text)
        if len(ids) <= limit:
            return text, len(ids), len(ids)
        return self._decode(ids[:limit]), limit, len(ids)

    def truncate(self, pairs: Sequence[TextPair]) -> tuple[list[TextPair], TruncationStats]:
        """Truncate pairs, log a summary, and return them with the statistics."""
        result: list[TextPair] = []
        queries_cut = docs_cut = tokens_original = tokens_kept = 0
        for query, document in pairs:
            short_query, query_kept, query_total = self._cut(query, self._max_query)
            short_doc, doc_kept, doc_total = self._cut(document, self._budget - query_kept)
            result.append((short_query, short_doc))
            queries_cut += query_kept < query_total
            docs_cut += doc_kept < doc_total
            tokens_original += doc_total
            tokens_kept += doc_kept
        stats = TruncationStats(
            num_pairs=len(result),
            queries_truncated=queries_cut,
            documents_truncated=docs_cut,
            document_tokens_original=tokens_original,
            document_tokens_kept=tokens_kept,
        )
        logger.info("Teacher truncation: %s", stats)
        return result, stats


def _hf_truncator(tokenizer: Any, overhead: int, config: TeacherConfig) -> PairTruncator:  # noqa: ANN401
    return PairTruncator(
        encode=lambda text: list(tokenizer.encode(text, add_special_tokens=False)),
        decode=lambda ids: str(tokenizer.decode(ids, skip_special_tokens=True)),
        overhead_tokens=overhead,
        config=config,
    )


# ------------------------------------------------------------------------------ teachers


class Teacher(Protocol):
    """A reranker mapping (query, document) texts to raw relevance logits."""

    @property
    def config(self) -> TeacherConfig:
        """Configuration the teacher was created with."""
        ...

    @property
    def backend(self) -> TeacherBackend:
        """Backend that actually runs, after resolving "auto"."""
        ...

    def score_pairs(self, pairs: Sequence[TextPair]) -> tuple[FloatArray, TruncationStats]:
        """Return one finite logit per pair, plus truncation statistics."""
        ...


def _checked_logits(values: ArrayLike, n_pairs: int) -> FloatArray:
    logits = np.asarray(values, dtype=np.float64)
    if logits.shape != (n_pairs,):
        msg = f"Expected one logit for each of {n_pairs} pairs, got shape {logits.shape}."
        raise ValueError(msg)
    if not np.all(np.isfinite(logits)):
        msg = "The teacher produced non-finite logits."
        raise ValueError(msg)
    return logits


def _qwen_query_part(query: str, instruction: str) -> str:
    return f"{_QWEN_PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n"


def _qwen_document_part(document: str) -> str:
    return f"<Document>: {document}{_QWEN_SUFFIX}"


def _qwen_truncator(tokenizer: Any, config: TeacherConfig) -> PairTruncator:  # noqa: ANN401
    template = _qwen_query_part("", config.instruction) + _qwen_document_part("")
    overhead = len(tokenizer.encode(template, add_special_tokens=False))
    return _hf_truncator(tokenizer, overhead, config)


class VllmQwenTeacher:
    """Qwen3-Reranker served by vLLM as a yes/no sequence classifier."""

    backend: TeacherBackend = "vllm"

    def __init__(self, config: TeacherConfig) -> None:
        self.config = config
        vllm = importlib.import_module("vllm")
        engine_args = importlib.import_module("vllm.engine.arg_utils").EngineArgs
        # Newer vLLM releases replaced `task="score"` with `runner="pooling"`.
        has_task = any(field.name == "task" for field in dataclass_fields(engine_args))
        mode = {"task": "score"} if has_task else {"runner": "pooling"}
        logger.info("Loading %s with vLLM (%s)", config.model_name, mode)
        self._llm: Any = vllm.LLM(
            model=config.model_name,
            # Re-tokenizing truncated text can add a few tokens at the cut.
            max_model_len=config.max_total_tokens + 32,
            gpu_memory_utilization=config.gpu_memory_utilization,
            hf_overrides={
                "architectures": ["Qwen3ForSequenceClassification"],
                "classifier_from_token": ["no", "yes"],
                "is_original_qwen3_reranker": True,
            },
            **mode,
        )
        self._truncator = _qwen_truncator(self._llm.get_tokenizer(), config)

    def score_pairs(self, pairs: Sequence[TextPair]) -> tuple[FloatArray, TruncationStats]:
        """Score pairs; vLLM returns p = sigmoid(yes - no), which is inverted to a logit."""
        truncated, stats = self._truncator.truncate(pairs)
        if not truncated:
            return np.zeros(0, dtype=np.float64), stats
        outputs = self._llm.score(
            [_qwen_query_part(query, self.config.instruction) for query, _ in truncated],
            [_qwen_document_part(document) for _, document in truncated],
        )
        logits = probability_to_logit([float(out.outputs.score) for out in outputs])
        return _checked_logits(logits, len(truncated)), stats


def causal_yes_no_logits(
    model: Any,  # noqa: ANN401
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    yes_id: int,
    no_id: int,
) -> torch.Tensor:
    """Return logit("yes") - logit("no") at the last position of left-padded inputs.

    Only the two needed rows of the output layer are applied, in float32. Reading them
    from half-precision logits would round them and create artificial ties.
    """
    hidden = model.base_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    last = hidden.last_hidden_state[:, -1].float()
    weight = model.get_output_embeddings().weight
    direction = weight[yes_id].float() - weight[no_id].float()
    scores: torch.Tensor = last @ direction
    return scores


def _select_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.bfloat16


class TransformersQwenTeacher:
    """Qwen3-Reranker as a causal language model, for machines without vLLM."""

    backend: TeacherBackend = "transformers"

    def __init__(self, config: TeacherConfig) -> None:
        self.config = config
        transformers: Any = importlib.import_module("transformers")
        self._device, dtype = _select_device()
        logger.info("Loading %s on %s (%s)", config.model_name, self._device, dtype)
        self._tokenizer: Any = transformers.AutoTokenizer.from_pretrained(
            config.model_name, padding_side="left"
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(config.model_name, dtype=dtype)
        self._model: Any = model.to(self._device).eval()
        self._yes_id = self._single_token_id("yes")
        self._no_id = self._single_token_id("no")
        self._truncator = _qwen_truncator(self._tokenizer, config)

    def _single_token_id(self, word: str) -> int:
        ids = self._tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            msg = f"{word!r} is not a single token for {self.config.model_name}."
            raise ValueError(msg)
        return int(ids[0])

    def score_pairs(self, pairs: Sequence[TextPair]) -> tuple[FloatArray, TruncationStats]:
        """Score pairs in length-sorted batches and restore the input order."""
        truncated, stats = self._truncator.truncate(pairs)
        prompts = [
            _qwen_query_part(query, self.config.instruction) + _qwen_document_part(document)
            for query, document in truncated
        ]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
        logits = np.zeros(len(prompts), dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, len(order), self.config.batch_size):
                rows = order[start : start + self.config.batch_size]
                batch = self._tokenizer(
                    [prompts[i] for i in rows],
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to(self._device)
                scores = causal_yes_no_logits(
                    self._model,
                    batch["input_ids"],
                    batch["attention_mask"],
                    self._yes_id,
                    self._no_id,
                )
                logits[rows] = scores.cpu().numpy()
        return _checked_logits(logits, len(prompts)), stats


class CrossEncoderTeacher:
    """Single-logit sequence classifiers such as BGE rerankers and MS MARCO MiniLM."""

    backend: TeacherBackend = "cross_encoder"

    def __init__(self, config: TeacherConfig) -> None:
        self.config = config
        sentence_transformers: Any = importlib.import_module("sentence_transformers")
        self._model: Any = sentence_transformers.CrossEncoder(
            config.model_name,
            max_length=config.max_total_tokens,
            # The default activation is a sigmoid, which would saturate the targets.
            activation_fn=torch.nn.Identity(),
        )
        tokenizer = self._model.tokenizer
        overhead = int(tokenizer.num_special_tokens_to_add(pair=True))
        self._truncator = _hf_truncator(tokenizer, overhead, config)

    def score_pairs(self, pairs: Sequence[TextPair]) -> tuple[FloatArray, TruncationStats]:
        """Score pairs with the identity activation."""
        truncated, stats = self._truncator.truncate(pairs)
        if not truncated:
            return np.zeros(0, dtype=np.float64), stats
        logits = self._model.predict(
            truncated, batch_size=self.config.batch_size, show_progress_bar=False
        )
        return _checked_logits(logits, len(truncated)), stats


def is_qwen_reranker(model_name: str) -> bool:
    """Return whether a model uses the Qwen3-Reranker yes/no prompt format."""
    return "qwen3-reranker" in model_name.lower()


def resolve_backend(config: TeacherConfig) -> TeacherBackend:
    """Choose a backend for "auto", and reject backends that cannot run the model."""
    qwen = is_qwen_reranker(config.model_name)
    if config.backend != "auto":
        if qwen == (config.backend == "cross_encoder"):
            msg = f"Backend {config.backend!r} does not support {config.model_name!r}."
            raise ValueError(msg)
        return config.backend
    if not qwen:
        return "cross_encoder"
    if importlib.util.find_spec("vllm") is not None:
        return "vllm"
    logger.warning("vLLM is not installed; running %s with transformers.", config.model_name)
    return "transformers"


def create_teacher(config: TeacherConfig) -> Teacher:
    """Load the configured teacher. Load errors propagate instead of switching backend."""
    backend = resolve_backend(config)
    if backend == "vllm":
        return VllmQwenTeacher(config)
    if backend == "transformers":
        return TransformersQwenTeacher(config)
    return CrossEncoderTeacher(config)


# --------------------------------------------------------------------- static embeddings


def row_cosine(left: ArrayLike, right: ArrayLike) -> FloatArray:
    """Return row-wise cosine similarity; rows with a zero vector score zero."""
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    dots = np.sum(a * b, axis=1)
    cosine: FloatArray = np.divide(dots, norms, out=np.zeros_like(dots), where=norms > 0.0)
    return cosine


class Model2VecScorer:
    """Fast CPU cosine similarity between static text embeddings."""

    def __init__(self, model_name: str = "minishlab/potion-base-8M") -> None:
        self.model_name = model_name
        self._model = StaticModel.from_pretrained(model_name, force_download=False)

    def score_pairs(self, pairs: Sequence[TextPair]) -> FloatArray:
        """Return one cosine similarity per pair, embedding each distinct text once."""
        if not pairs:
            return np.zeros(0, dtype=np.float64)
        rows = {text: i for i, text in enumerate(dict.fromkeys(t for pair in pairs for t in pair))}
        embeddings = self._model.encode(list(rows))
        return row_cosine(
            embeddings[[rows[query] for query, _ in pairs]],
            embeddings[[rows[document] for _, document in pairs]],
        )


# ------------------------------------------------------------------------- scored pools


class ScoredPoolMetadata(BaseModel):
    """Everything that determines the contents of a scored candidate pool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: DatasetSplitSpec
    # Free-form label of the candidate generator, e.g. "bm25_top100".
    candidate_source: str
    seed: int
    max_queries: int | None
    teacher: TeacherConfig
    teacher_backend: TeacherBackend
    static_embed_model: str | None
    bm25: BM25Params
    query_weighting: QueryWeighting
    feature_columns: tuple[str, ...] = tuple(LexicalFeatures.model_fields)


def score_candidate_pool(
    dataset: RetrievalDataset,
    index: InvertedIndex,
    candidates: Mapping[str, Sequence[str]],
    teacher: Teacher,
    static_scorer: Model2VecScorer | None = None,
    *,
    bm25: BM25Params | None = None,
    weighting: QueryWeighting = "binary",
) -> tuple[pd.DataFrame, TruncationStats]:
    """Score every (query, candidate) pair into one row of teacher targets and features."""
    keys: list[tuple[str, str]] = []
    features: list[dict[str, float]] = []
    for qid, doc_ids in candidates.items():
        if len(set(doc_ids)) != len(doc_ids):
            msg = f"Candidate pool for query {qid!r} contains duplicate document IDs."
            raise ValueError(msg)
        keys.extend((qid, doc_id) for doc_id in doc_ids)
        rows = index.extract_features_batch(
            dataset.queries[qid], doc_ids, bm25, weighting=weighting
        )
        features.extend(row.model_dump() for row in rows)

    pairs = [(dataset.queries[qid], dataset.corpus[doc_id].full_text) for qid, doc_id in keys]
    logits, stats = teacher.score_pairs(pairs)
    frame = pd.DataFrame(keys, columns=list(_KEY_COLUMNS))
    frame["teacher_logit"] = logits
    if static_scorer is not None:
        frame["static_cos"] = static_scorer.score_pairs(pairs)
    feature_frame = pd.DataFrame(features, columns=list(LexicalFeatures.model_fields))
    return pd.concat([frame, feature_frame.astype(np.float64)], axis=1), stats


def save_scored_pool(path: Path, frame: pd.DataFrame, metadata: ScoredPoolMetadata) -> None:
    """Write a scored pool and its metadata to one Parquet file, atomically."""
    required = {*_KEY_COLUMNS, "teacher_logit", *metadata.feature_columns}
    if metadata.static_embed_model is not None:
        required.add("static_cos")
    missing = sorted(required - set(frame.columns))
    if missing:
        msg = f"Scored pool is missing columns: {missing}"
        raise ValueError(msg)
    if frame.duplicated(list(_KEY_COLUMNS)).any():
        msg = "Scored pool contains duplicate (query_id, doc_id) rows."
        raise ValueError(msg)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _CACHE_METADATA_KEY: metadata.model_dump_json().encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp")
    pq.write_table(table, partial)
    partial.replace(path)


def load_scored_pool(
    path: Path, expected: ScoredPoolMetadata | None = None
) -> tuple[pd.DataFrame, ScoredPoolMetadata]:
    """Read a scored pool, raising if it was produced under different settings."""
    table = pq.read_table(path)
    raw = (table.schema.metadata or {}).get(_CACHE_METADATA_KEY)
    if raw is None:
        msg = f"{path} has no BM26 metadata."
        raise ValueError(msg)
    metadata = ScoredPoolMetadata.model_validate_json(raw)
    if expected is not None and metadata != expected:
        found, wanted = metadata.model_dump(), expected.model_dump()
        changed = [name for name in wanted if found[name] != wanted[name]]
        msg = f"{path} was cached under different settings: {changed}"
        raise ValueError(msg)
    return table.to_pandas(), metadata
