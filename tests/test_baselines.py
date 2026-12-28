"""Exact sweeps, source tuning, and learned baselines."""

import itertools

import numpy as np
import pandas as pd
import pytest

from bm26.baselines import (
    ClassicalGrids,
    RankerSpec,
    RetrievalSplit,
    fit_learned_baselines,
    relevance_bins,
    retrieve_all,
    teacher_ranks,
    tune_classical_baselines,
    tune_linear_ranker,
    tune_ranker,
)
from bm26.index import InvertedIndex
from bm26.objectives import (
    AffineQuery,
    PoolSplit,
    affine_ndcg_sweep,
    affine_queries,
    mean_ndcg,
    rank_frame,
)
from conftest import make_dataset


def random_pool(
    seed: int, n_queries: int = 6, n_docs: int = 25
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Return candidates whose relevance follows x0 + 0.5 * x1, with noise features."""
    rng = np.random.default_rng(seed)
    rows = n_queries * n_docs
    frame = pd.DataFrame(
        {
            "query_id": np.repeat([f"q{i}" for i in range(n_queries)], n_docs),
            "doc_id": np.tile([f"d{i:02d}" for i in range(n_docs)], n_queries),
            **{f"x{i}": rng.uniform(size=rows) for i in range(3)},
            "bm25": rng.uniform(size=rows),
        }
    )
    frame["teacher_logit"] = 6.0 * frame["x0"] + 3.0 * frame["x1"] - 4.0
    relevant = frame["teacher_logit"] > 2.0
    qrels: dict[str, dict[str, float]] = {f"q{i}": {} for i in range(n_queries)}
    for qid, doc_id in frame.loc[relevant, ["query_id", "doc_id"]].itertuples(index=False):
        qrels[qid][doc_id] = float(1 + int(doc_id[1:]) % 2)
    return frame, qrels


# ------------------------------------------------------------------------- affine sweep


def ndcg_at(frame: pd.DataFrame, qrels: dict[str, dict[str, float]], alpha: float) -> float:
    scores = (frame["x0"] + alpha * frame["x1"]).to_numpy()
    return mean_ndcg(qrels, rank_frame(frame, scores))


@pytest.mark.parametrize("seed", range(4))
def test_affine_sweep_finds_the_global_optimum(seed: int) -> None:
    frame, qrels = random_pool(seed)
    queries = affine_queries(frame, qrels, frame["x0"].to_numpy(), frame["x1"].to_numpy())
    result = affine_ndcg_sweep([queries], 0.0, 3.0)
    dense = [ndcg_at(frame, qrels, alpha) for alpha in np.linspace(0.0, 3.0, 400)]
    assert result.ndcg >= max(dense) - 1e-12
    assert result.interval_low < result.alpha < result.interval_high
    assert ndcg_at(frame, qrels, result.alpha) == pytest.approx(result.ndcg)
    # NDCG is constant throughout the reported interval.
    width = result.interval_high - result.interval_low
    for fraction in (0.01, 0.99):
        value = ndcg_at(frame, qrels, result.interval_low + fraction * width)
        assert value == pytest.approx(result.ndcg)


def test_affine_sweep_of_a_hand_computed_crossing() -> None:
    # The relevant document (slope 1) overtakes the other one at alpha = 2.
    query = AffineQuery(
        base=np.array([2.0, 0.0]),
        slope=np.array([0.0, 1.0]),
        gains=np.array([0.0, 1.0]),
        ideal_dcg=1.0,
    )
    result = affine_ndcg_sweep([[query]], 0.0, 6.0)
    assert (result.interval_low, result.interval_high) == (2.0, 6.0)
    assert (result.alpha, result.ndcg, result.num_breakpoints) == (4.0, 1.0, 1)
    before = affine_ndcg_sweep([[query]], 0.0, 1.5)
    assert before.ndcg == pytest.approx(1 / np.log2(3))


def test_affine_sweep_weights_datasets_equally() -> None:
    def crossing(at: float, relevant_first: bool) -> AffineQuery:
        gains = np.array([1.0, 0.0]) if relevant_first else np.array([0.0, 1.0])
        return AffineQuery(np.array([at, 0.0]), np.array([0.0, 1.0]), gains, 1.0)

    # Three queries want alpha < 1 but share a dataset; the tie favors the wider interval.
    small = [crossing(1.0, relevant_first=False)]
    large = [crossing(1.0, relevant_first=True)] * 3
    assert affine_ndcg_sweep([small, large], 0.0, 5.0).interval_low == pytest.approx(1.0)


# ------------------------------------------------------------------------------- tuning


def retrieval_split(split: str = "dev") -> RetrievalSplit:
    dataset = make_dataset("nfcorpus", split, n_queries=10, n_docs=80)
    return RetrievalSplit(
        dataset.name, InvertedIndex(dataset.corpus), dataset.queries, dataset.qrels, {}
    )


def test_tuning_selects_the_best_grid_entry() -> None:
    split = retrieval_split()
    specs = [
        RankerSpec(method="bm25", params={"k1": k1, "b": b})
        for k1, b in itertools.product((0.3, 1.2, 4.0), (0.0, 1.0))
    ]
    tuned = tune_ranker("bm25", specs, [split])
    scores = [mean_ndcg(split.qrels, retrieve_all(spec, split, 10)) for spec in specs]
    assert tuned.macro_ndcg == max(scores)
    assert tuned.spec == specs[int(np.argmax(scores))]


def test_all_classical_baselines_are_tuned_consistently() -> None:
    grids = ClassicalGrids(k1=(0.6, 2.0), b=(0.3,), star_a=(1.2,), star_b=(0.75,))
    tuned = tune_classical_baselines([retrieval_split()], grids)
    assert list(tuned) == [
        "bm25_default",
        "bm25_tuned",
        "bm25_plus",
        "bm25l",
        "ql_dirichlet",
        "bm25f",
        "dfr_lgd",
        "bm26_star",
    ]
    assert tuned["bm25_tuned"].macro_ndcg >= tuned["bm25_default"].macro_ndcg
    # BM26-star contains tuned BM25 (c = 0), so it can never be worse on the tuning data.
    assert tuned["bm26_star"].macro_ndcg >= tuned["bm25_tuned"].macro_ndcg
    best_k1 = tuned["bm25_tuned"].spec.params["k1"]
    assert tuned["bm25_plus"].spec.params["k1"] == best_k1


def test_linear_tuning_recovers_a_useful_weight_and_ignores_noise() -> None:
    frame, qrels = random_pool(1, n_queries=12)
    splits = [PoolSplit("nfcorpus", frame, qrels)]
    ranker = tune_linear_ranker("law", splits, ("x1", "x2"), base="x0")
    base_only = mean_ndcg(qrels, rank_frame(frame, frame["x0"].to_numpy()))
    assert ranker.macro_ndcg > base_only
    assert ranker.weights["x1"] > ranker.weights["x2"]
    assert mean_ndcg(qrels, rank_frame(frame, ranker.score(frame))) == ranker.macro_ndcg


# --------------------------------------------------------------------- learned baselines


def test_teacher_ranks_and_bins() -> None:
    frame = pd.DataFrame(
        {
            "query_id": ["q", "p", "q", "q"],
            "doc_id": ["b", "z", "a", "c"],
            "teacher_logit": [1.0, 0.0, 1.0, 5.0],
        }
    )
    assert teacher_ranks(frame).tolist() == [3, 1, 2, 1]
    ranks = np.array([1, 5, 6, 10, 11, 20, 21, 50, 51])
    assert relevance_bins(ranks).tolist() == [4, 4, 3, 3, 2, 2, 1, 1, 0]


def test_learned_baselines_learn_the_teacher_and_are_deterministic() -> None:
    train = [random_pool(seed, n_queries=20, n_docs=40)[0] for seed in (10, 11)]
    test, qrels = random_pool(99, n_queries=15)
    features = ("x0", "x1", "x2")
    models = fit_learned_baselines(train, features, n_estimators=60)
    assert set(models) == {
        "ridge",
        "pairwise_logistic",
        "lightgbm_regressor",
        "lightgbm_lambdarank",
    }
    # Relevance grades vary among teacher-relevant documents, so the teacher is not perfect.
    teacher = mean_ndcg(qrels, rank_frame(test, test["teacher_logit"].to_numpy()))
    for model in models.values():
        assert mean_ndcg(qrels, rank_frame(test, model.score(test))) > 0.93 * teacher
    # The teacher is linear with a weight ratio of 2, which the pairwise model recovers.
    unit = models["pairwise_logistic"].predict(np.eye(3))
    assert unit[0] / unit[1] == pytest.approx(2.0, rel=0.15)
    assert abs(unit[2]) < 0.1 * unit[1]
    again = fit_learned_baselines(train, features, n_estimators=60)
    for name, model in models.items():
        assert np.array_equal(model.score(test), again[name].score(test))
