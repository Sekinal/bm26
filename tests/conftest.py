"""A small synthetic BEIR-like world shared by the pipeline tests."""

import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from bm26.baselines import ClassicalGrids
from bm26.config import (
    CandidatePoolConfig,
    DatasetName,
    DatasetSplitSpec,
    PairwiseLoss,
    PipelineConfig,
    PolishConfig,
    PySRConfig,
    TeacherBackend,
    TeacherConfig,
)
from bm26.datasets import Document, RetrievalDataset
from bm26.evolve import DistillationData, RawEquation
from bm26.index import tokenize
from bm26.teacher import FloatArray, TextPair, TruncationStats

N_TOPICS = 12
FILLER = [f"filler{i}" for i in range(60)]


def make_dataset(name: DatasetName, split: str, n_queries: int, n_docs: int) -> RetrievalDataset:
    """Documents about a topic use its words often and early; some others mention them."""
    corpus_rng = np.random.default_rng(zlib.crc32(name.encode()))
    corpus: dict[str, Document] = {}
    topics: dict[str, int] = {}
    for i in range(n_docs):
        doc_id, topic = f"d{i:03d}", int(corpus_rng.integers(N_TOPICS))
        about = [f"topic{topic}a", f"topic{topic}b"] * int(corpus_rng.integers(1, 4))
        noise = list(corpus_rng.choice(FILLER, size=int(corpus_rng.integers(5, 50))))
        stray = [f"topic{int(corpus_rng.integers(N_TOPICS))}a"] * int(corpus_rng.integers(0, 4))
        title = f"topic{topic}b" if corpus_rng.random() < 0.5 else ""
        corpus[doc_id] = Document(
            doc_id=doc_id, title=title, text=" ".join([*about, *noise, *stray])
        )
        topics[doc_id] = topic
    query_rng = np.random.default_rng(zlib.crc32(f"{name}/{split}".encode()))
    queries, qrels = {}, {}
    for i in range(n_queries):
        topic = int(query_rng.integers(N_TOPICS))
        filler = query_rng.choice(FILLER)
        queries[f"{split}{i:02d}"] = f"topic{topic}a topic{topic}b {filler}"
        qrels[f"{split}{i:02d}"] = {
            d: float(query_rng.integers(1, 3)) for d, t in topics.items() if t == topic
        }
    return RetrievalDataset(name=name, split=split, corpus=corpus, queries=queries, qrels=qrels)


class OverlapTeacher:
    """A deterministic teacher that rewards topical words and adds text-dependent noise."""

    backend: TeacherBackend = "transformers"

    def __init__(self, config: TeacherConfig) -> None:
        self.config = config

    def score_pairs(self, pairs: Sequence[TextPair]) -> tuple[FloatArray, TruncationStats]:
        logits = []
        for query, document in pairs:
            counts = Counter(tokenize(document))
            matched = [counts[t] / (counts[t] + 1.0) for t in tokenize(query) if "topic" in t]
            noise = zlib.crc32(f"{query}|{document}".encode()) / 2**32 - 0.5
            logits.append(6.0 * sum(matched) - 5.0 + noise)
        return np.array(logits), TruncationStats(num_pairs=len(pairs))


class OverlapStatic:
    """Jaccard overlap in place of static embeddings."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def score_pairs(self, pairs: Sequence[TextPair]) -> FloatArray:
        sets = [(set(tokenize(q)), set(tokenize(d))) for q, d in pairs]
        return np.array([len(q & d) / max(1, len(q | d)) for q, d in sets])


def scripted_search(
    data: DistillationData, _config: PySRConfig, _loss: PairwiseLoss, _seed: int
) -> list[RawEquation]:
    """Return plausible PySR output, including equations that must be rejected."""
    if "tf" in data.features:
        prefix = "idf * " if "idf" in data.features else ""
        saturated = "pdiv(tf * 0.8, dl_ratio * 0.731)"
        texts = [
            f"{prefix}0.5",
            f"{prefix}tf",
            f"{prefix}sat({saturated})",
            f"{prefix}(1.234 * sat({saturated}))",
            f"{prefix}logp(tf * lnorm(dl_ratio))",
            f"{prefix}(tf - dl_ratio)",
        ]
        if "burst" in data.features:
            texts.append(f"{prefix}sat(pdiv({saturated}, burst * 0.4))")
        if "tf_pos" in data.features:
            texts.append(f"{prefix}sat(pdiv(tf_pos, dl_ratio * 0.5))")
    else:
        first = data.features[0]
        texts = [first, f"{first} + 0.3712 * title_cov", f"{first} + root(idf_cov) * 0.25"]
        if "static_cos" in data.features:
            texts.append(f"{first} + 0.5 * static_cos")
    return [RawEquation(equation=text, loss=1.0 / (i + 1)) for i, text in enumerate(texts)]


@pytest.fixture
def pipeline_options() -> dict[str, Callable[..., object] | ClassicalGrids]:
    """Offline replacements for datasets, models, and PySR."""

    def load(
        spec: DatasetSplitSpec, *, max_queries: int | None = None, seed: int = 42
    ) -> RetrievalDataset:
        return make_dataset(spec.name, spec.split, n_queries=12, n_docs=90)

    return {
        "load_dataset": load,
        "teacher_factory": OverlapTeacher,
        "static_factory": OverlapStatic,
        "search": scripted_search,
        "grids": ClassicalGrids(
            k1=(0.9, 1.5),
            b=(0.3, 0.75),
            bm25_plus_delta=(1.0,),
            bm25l_delta=(0.5,),
            mu=(100.0, 1000.0),
            w_title=(1.0, 3.0),
            lgd_c=(1.0, 2.0),
            star_a=(1.2,),
            star_b=(0.75,),
            star_c=(0.0, 0.5),
        ),
    }


@pytest.fixture
def pipeline_config(tmp_path: Path) -> PipelineConfig:
    """Two sources and two targets with small search budgets."""
    return PipelineConfig(
        eval_datasets=(
            DatasetSplitSpec(name="scifact", split="test"),
            DatasetSplitSpec(name="arguana", split="test"),
        ),
        top_k_candidates=30,
        candidate_pool=CandidatePoolConfig(
            n_bm25=15, n_bm25_alt=5, n_ql_dirichlet=5, n_bm25_deep=0, n_random=5
        ),
        polish=PolishConfig(n_sobol=4, n_refine=1, powell_max_evals=8),
        max_finalists=3,
        artifacts_dir=tmp_path / "artifacts",
    )
