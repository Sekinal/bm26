"""BM26-MicroCross v3: small long-context cross-encoders as the base of a ranking.

The raw logit is a property of one (query, document) pair. Its z-score and margin depend on
which candidates were scored, and must be recomputed whenever a cascade scores fewer.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from bm26.micro_v2 import zscore_by_query

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

MicroSize = Literal["17m", "32m"]
MICRO_V3_MODELS: dict[MicroSize, str] = {
    "17m": "christianengel/rerank-mini-17m",
    "32m": "christianengel/rerank-mini-32m",
}
DEFAULT_MAX_LENGTH = 2048
DEFAULT_TOKEN_BUDGET = 16_384
MAX_BATCH = 256
# [CLS] query [SEP] document [SEP]
_SPECIAL_TOKENS = 3
# Batches of many different shapes fragment the MPS allocator.
_MPS_CACHE_INTERVAL = 64

# ------------------------------------------------------------------------------ scoring


def auto_device() -> str:
    """Return the fastest available device."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def token_budget_batches(
    lengths: Sequence[int], token_budget: int, max_batch: int = MAX_BATCH
) -> list[IntArray]:
    """Group rows of similar length so that no padded batch exceeds the token budget.

    The longest rows come first, so that running out of memory shows at once. A single row
    beyond the budget still gets its own batch.
    """
    if token_budget < 1 or max_batch < 1:
        msg = "token_budget and max_batch must be positive."
        raise ValueError(msg)
    sizes = np.asarray(lengths, dtype=np.int64)
    order = np.argsort(-sizes, kind="stable")
    batches = []
    start = 0
    while start < order.size:
        longest = max(int(sizes[order[start]]), 1)
        stop = start + min(max(token_budget // longest, 1), max_batch)
        batches.append(order[start:stop])
        start = stop
    return batches


def _use_full_precision(layer: Any) -> None:  # noqa: ANN401
    """Exempt a layer from autocast.

    A BF16 logit near 5 has a resolution of 1/32, which would tie many candidates. Only the
    output layer is exempted, so that logits are as fine as the hidden state permits.
    """
    forward = layer.forward

    def full_precision(hidden: torch.Tensor) -> Any:  # noqa: ANN401
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return forward(hidden.float())

    layer.forward = full_precision


class ModernBertCrossScorer:
    """A ModernBERT cross-encoder that returns raw logits, in half precision on GPUs."""

    def __init__(
        self,
        model: str = "17m",
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        device: str | None = None,
    ) -> None:
        """`model` is "17m", "32m", or the name of any other cross-encoder."""
        self.model_name = next((n for size, n in MICRO_V3_MODELS.items() if size == model), model)
        self.max_length = max_length
        self.token_budget = token_budget
        self.device = device or auto_device()
        sentence_transformers: Any = importlib.import_module("sentence_transformers")
        self._model: Any = sentence_transformers.CrossEncoder(
            self.model_name,
            max_length=max_length,
            activation_fn=torch.nn.Identity(),
            device=self.device,
        )
        if self._half_precision is not None:
            _use_full_precision(self._model.model.classifier)

    @property
    def num_parameters(self) -> int:
        """Number of model parameters."""
        return sum(int(p.numel()) for p in self._model.model.parameters())

    @property
    def _half_precision(self) -> torch.dtype | None:
        """Autocast type of the device, or None to stay in FP32."""
        if self.device.startswith("cuda"):
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float16 if self.device.startswith("mps") else None

    def _autocast(self) -> AbstractContextManager[Any]:
        dtype = self._half_precision
        if dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.split(":")[0], dtype=dtype)

    def pair_lengths(self, pairs: Sequence[tuple[str, str]]) -> list[int]:
        """Return the length of every encoded pair after truncation, in tokens."""
        texts = list(dict.fromkeys(text for pair in pairs for text in pair))
        encoded = self._model.tokenizer(
            texts, add_special_tokens=False, truncation=True, max_length=self.max_length
        )["input_ids"]
        size = {text: len(ids) for text, ids in zip(texts, encoded, strict=True)}
        return [min(size[q] + size[d] + _SPECIAL_TOKENS, self.max_length) for q, d in pairs]

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> FloatArray:
        """Return raw logits in input order, raising if any is not finite."""
        logits = np.zeros(len(pairs), dtype=np.float64)
        if not pairs:
            return logits
        batches = token_budget_batches(self.pair_lengths(pairs), self.token_budget)
        for i, rows in enumerate(batches, start=1):
            with self._autocast():
                scores = np.asarray(
                    self._model.predict(
                        [pairs[int(row)] for row in rows],
                        batch_size=len(rows),
                        show_progress_bar=False,
                    ),
                    dtype=np.float64,
                )
            if scores.shape != (len(rows),) or not np.all(np.isfinite(scores)):
                msg = f"{self.model_name} did not return one finite logit per pair."
                raise ValueError(msg)
            logits[rows] = scores
            if self.device.startswith("mps") and i % _MPS_CACHE_INTERVAL == 0:
                torch.mps.empty_cache()
        return logits


# ----------------------------------------------------------------------------- features


def compute_micro_features(df: pd.DataFrame, raw_col: str = "micro_ce_logit") -> pd.DataFrame:
    """Add `micro_ce_z` and `micro_ce_margin` = logit - max logit, both within each query.

    All rows of `df` count as scored candidates.
    """
    logits = df[raw_col].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(logits)):
        msg = f"{raw_col} is not finite for every candidate."
        raise ValueError(msg)
    query_ids = df["query_id"].to_numpy(dtype=object)
    best = pd.Series(logits).groupby(query_ids).transform("max").to_numpy(dtype=np.float64)
    return df.assign(
        micro_ce_z=zscore_by_query([str(q) for q in query_ids], logits),
        micro_ce_margin=logits - best,
    )


def cascade_top_k(df: pd.DataFrame, k: int, score_col: str = "nano_v3") -> IntArray:
    """Return row positions of each query's k best candidates by (-score, doc_id)."""
    if k < 1:
        msg = "k must be positive."
        raise ValueError(msg)
    ordered = pd.DataFrame(
        {
            "query_id": df["query_id"].to_numpy(),
            "doc_id": df["doc_id"].to_numpy(),
            "negated": -df[score_col].to_numpy(dtype=np.float64),
        }
    ).sort_values(["negated", "doc_id"], kind="stable")
    ranks = ordered.groupby("query_id").cumcount().to_numpy()
    result: IntArray = np.sort(ordered.index.to_numpy(dtype=np.int64)[ranks < k])
    return result


def recompute_cascade_micro_features(
    df: pd.DataFrame, top_k_indices: IntArray, raw_col: str = "micro_ce_logit"
) -> pd.DataFrame:
    """Return only the selected rows, with statistics that no dropped candidate influences.

    Dropped rows may hold any logit, including NaN: a real cascade never computes it.
    """
    kept = df.iloc[np.asarray(top_k_indices, dtype=np.int64)].reset_index(drop=True)
    return compute_micro_features(kept, raw_col)
