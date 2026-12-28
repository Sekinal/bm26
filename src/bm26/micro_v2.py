"""BM26-MicroCross v2: a 4.4M-parameter cross-encoder as one input of an equation."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

DEFAULT_MICRO_MODEL = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
# Lower bound on a query's logit spread, so that near-ties are not blown up.
MIN_SPREAD = 1e-3


class MicroScorer(Protocol):
    """Anything that returns one raw logit per (query, document) pair."""

    model_name: str

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> FloatArray:
        """Return raw logits in input order."""
        ...


class MicroCrossScorer:
    """Sentence Transformers cross-encoder without its saturating sigmoid."""

    def __init__(
        self,
        model_name: str = DEFAULT_MICRO_MODEL,
        *,
        batch_size: int = 256,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._batch_size = batch_size
        sentence_transformers: Any = importlib.import_module("sentence_transformers")
        self._model: Any = sentence_transformers.CrossEncoder(
            model_name, max_length=max_length, activation_fn=torch.nn.Identity(), device=device
        )

    @property
    def num_parameters(self) -> int:
        """Number of model parameters."""
        return sum(int(p.numel()) for p in self._model.model.parameters())

    @property
    def device(self) -> str:
        """Device that runs the model."""
        return str(self._model.model.device)

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> FloatArray:
        """Return raw logits in input order, raising if any is not finite."""
        if not pairs:
            return np.zeros(0, dtype=np.float64)
        logits = np.asarray(
            self._model.predict(list(pairs), batch_size=self._batch_size, show_progress_bar=False),
            dtype=np.float64,
        )
        if logits.shape != (len(pairs),) or not np.all(np.isfinite(logits)):
            msg = f"{self.model_name} did not return one finite logit per pair."
            raise ValueError(msg)
        return logits


def zscore_by_query(query_ids: Sequence[str], logits: FloatArray) -> FloatArray:
    """Standardize logits within each query's candidates.

    This is the only v2 feature that depends on the candidate set. The order it induces
    does not, but its weight against other features does, so compare systems on equal
    candidates only.
    """
    grouped = pd.Series(logits).groupby(np.asarray(query_ids, dtype=object))
    mean = grouped.transform("mean").to_numpy(dtype=np.float64)
    spread = grouped.transform("std", ddof=0).to_numpy(dtype=np.float64)
    result: FloatArray = (logits - mean) / np.maximum(spread, MIN_SPREAD)
    return result
