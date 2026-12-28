"""Symbolic distillation: pair sampling, PySR search, constant polishing, and selection."""

from __future__ import annotations

import importlib
import logging
import math
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.optimize import minimize
from scipy.stats import qmc

from bm26.certificate import check_term_monotonicity
from bm26.config import (
    ExperimentMode,
    PairSamplerConfig,
    PairwiseLoss,
    PolishConfig,
    PySRConfig,
    QueryWeighting,
    TermFamily,
    feature_columns_for_mode,
    is_term_mode,
)
from bm26.grammar import (
    MONOTONE_V2_OPERATORS,
    OPERATORS,
    SIGNED_V2_FEATURES,
    CompiledEquation,
    certify_monotone,
    compile_equation,
    equation_string,
    expression_complexity,
    feature_symbol,
    parameter_symbol,
    parse_equation,
    tidy_equation,
    tunable_constants,
)
from bm26.index import InvertedIndex
from bm26.objectives import AffineQuery, Objective, affine_ndcg_sweep, macro_average

__all__ = [
    "AffineQuery",
    "DistillationData",
    "EquationRecord",
    "EvolutionResult",
    "NoValidEquationError",
    "RankingPairs",
    "RawEquation",
    "TemplatePolishResult",
    "TrainingPool",
    "affine_ndcg_sweep",
    "behavioral_fingerprint",
    "build_distillation_data",
    "check_term_monotonicity",
    "deduplicate_equations",
    "evolve_equations",
    "instantiate_template",
    "is_valid_equation",
    "normalize_teacher_targets",
    "pairwise_loss",
    "polish_constants",
    "polish_template",
    "run_bm25_rediscovery",
    "run_symbolic_search",
    "sample_ranking_pairs",
    "select_best_equation",
]

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# ------------------------------------------------------------------------- pair sampling


@dataclass(frozen=True, slots=True)
class RankingPairs:
    """Document pairs as row numbers; the teacher prefers `left` in every pair."""

    left: IntArray
    right: IntArray
    # Difference of normalized teacher targets, clipped; always positive.
    margin: FloatArray
    weight: FloatArray


def normalize_teacher_targets(logits: FloatArray, config: PairSamplerConfig) -> FloatArray:
    """Center and scale one query's logits by z-score, or by median and MAD."""
    if config.normalization == "zscore":
        center, scale = float(np.mean(logits)), float(np.std(logits))
    else:
        center = float(np.median(logits))
        scale = 1.4826 * float(np.median(np.abs(logits - center)))
    result: FloatArray = (logits - center) / max(scale, config.min_scale)
    return result


def _query_pairs(
    doc_ids: NDArray[np.object_],
    logits: FloatArray,
    bm25: FloatArray,
    config: PairSamplerConfig,
    rng: np.random.Generator,
) -> RankingPairs:
    """Sample stratified pairs among one query's candidates."""
    order = np.lexsort((doc_ids.astype(str), -logits))
    # Zero-based teacher ranks of each pair, with better < worse.
    better, worse = np.triu_indices(order.size, k=1)
    left, right = order[better], order[worse]
    available = logits[left] > logits[right]
    chosen: list[IntArray] = []

    def take(stratum: NDArray[np.bool_], quota: int) -> None:
        pool = np.flatnonzero(stratum & available)
        picks = np.sort(rng.choice(pool, size=min(quota, pool.size), replace=False))
        available[picks] = False
        chosen.append(picks)

    take((better < 5) & (worse >= 5) & (worse < 20), config.n_top5_vs_20)
    take((better < 10) & (worse >= 20) & (worse < 100), config.n_top10_vs_100)
    take(worse < 10, config.n_within_top10)
    take(bm25[left] < bm25[right], config.n_bm25_disagreement)
    shortfall = config.pairs_per_query - sum(picks.size for picks in chosen)
    take(np.ones(better.size, dtype=np.bool_), shortfall)

    rows = np.concatenate(chosen)
    left, right = left[rows], right[rows]
    targets = normalize_teacher_targets(logits, config)
    margin = np.clip(targets[left] - targets[right], 0.0, config.margin_clip)
    confidence = np.tanh((logits[left] - logits[right]) / (2.0 * config.temperature))
    discount = 1.0 / np.log2(np.arange(2, order.size + 2))
    weight = confidence * (discount[better[rows]] - discount[worse[rows]])
    return RankingPairs(left, right, margin, weight)


def sample_ranking_pairs(
    frames: Sequence[pd.DataFrame], config: PairSamplerConfig | None = None
) -> RankingPairs:
    """Sample pairs for every query of each dataset's scored pool.

    Row numbers refer to the concatenation of `frames`. Weights sum to one, split equally
    among datasets and then among each dataset's queries.
    """
    cfg = config or PairSamplerConfig()
    parts: list[RankingPairs] = []
    offset = 0
    for frame in frames:
        doc_ids = frame["doc_id"].to_numpy(dtype=object)
        logits = frame["teacher_logit"].to_numpy(dtype=np.float64)
        bm25 = frame["bm25"].to_numpy(dtype=np.float64)
        dataset_parts: list[RankingPairs] = []
        for qid, positions in frame.groupby("query_id", sort=False).indices.items():
            rows = np.asarray(positions, dtype=np.int64)
            rng = np.random.default_rng([cfg.seed, zlib.crc32(str(qid).encode())])
            pairs = _query_pairs(doc_ids[rows], logits[rows], bm25[rows], cfg, rng)
            total = float(pairs.weight.sum())
            if total > 0.0:
                dataset_parts.append(
                    RankingPairs(
                        offset + rows[pairs.left],
                        offset + rows[pairs.right],
                        pairs.margin,
                        pairs.weight / total,
                    )
                )
        if not dataset_parts:
            msg = "A scored pool has no query with two distinguishable candidates."
            raise ValueError(msg)
        share = 1.0 / (len(frames) * len(dataset_parts))
        parts.extend(
            RankingPairs(p.left, p.right, p.margin, p.weight * share) for p in dataset_parts
        )
        offset += len(frame)
    if not parts:
        msg = "Cannot sample pairs without any scored pool."
        raise ValueError(msg)
    return RankingPairs(
        np.concatenate([p.left for p in parts]).astype(np.int64),
        np.concatenate([p.right for p in parts]).astype(np.int64),
        np.concatenate([p.margin for p in parts]),
        np.concatenate([p.weight for p in parts]),
    )


def pairwise_loss(scores: FloatArray, pairs: RankingPairs, kind: PairwiseLoss) -> float:
    """Return the weighted pairwise loss, exactly as the Julia objective computes it.

    The logistic loss divides score differences by their weighted root mean square.
    Multiplying an equation by a constant therefore cannot lower its loss.
    """
    delta = scores[pairs.left] - scores[pairs.right]
    total = float(pairs.weight.sum())
    if kind == "margin_mse":
        return float(pairs.weight @ (delta - pairs.margin) ** 2) / total
    rms = math.sqrt(float(pairs.weight @ delta**2) / total)
    if rms == 0.0:
        return math.log(2.0)
    return float(pairs.weight @ np.logaddexp(0.0, -delta / rms)) / total


# ------------------------------------------------------------------------- training data


@dataclass(frozen=True, slots=True)
class TrainingPool:
    """One source dataset's teacher-scored pool, with the index its terms come from."""

    name: str
    frame: pd.DataFrame
    index: InvertedIndex
    queries: dict[str, str]


@dataclass(frozen=True, slots=True)
class DistillationData:
    """Search inputs. Document d scores sum(row_weight * f(x)) over its feature rows."""

    # Inputs visible to the search; structured term equations do not see idf.
    features: tuple[str, ...]
    x: FloatArray
    # Rows of document d are doc_offsets[d]:doc_offsets[d + 1].
    doc_offsets: IntArray
    row_weight: FloatArray
    pairs: RankingPairs
    # Known factor that completes a discovered equation: idf, or 1.
    prefactor: sp.Expr

    def document_scores(self, equation: CompiledEquation) -> FloatArray:
        """Aggregate an equation over `features` into document scores."""
        values = np.broadcast_to(equation(*self.x.T), self.row_weight.shape) * self.row_weight
        cumulative = np.concatenate([[0.0], np.cumsum(values)])
        result: FloatArray = np.diff(cumulative[self.doc_offsets])
        return result


def _limit_queries(
    query_ids: NDArray[np.object_], rows_per_doc: IntArray, budget: int, seed: int
) -> NDArray[np.bool_]:
    """Select whole random queries until their feature rows would exceed the budget."""
    names, codes = np.unique(query_ids.astype(str), return_inverse=True)
    rows_per_query = np.bincount(codes, weights=rows_per_doc, minlength=names.size)
    order = np.random.default_rng(seed).permutation(names.size)
    fits = np.cumsum(rows_per_query[order]) <= budget
    fits[0] = True
    keep = np.zeros(names.size, dtype=np.bool_)
    keep[order[fits]] = True
    return keep[codes]


def build_distillation_data(
    pools: Sequence[TrainingPool],
    mode: ExperimentMode,
    *,
    sampler: PairSamplerConfig | None = None,
    family: TermFamily = "structured",
    weighting: QueryWeighting = "binary",
    max_rows: int | None = None,
    seed: int = 42,
) -> DistillationData:
    """Assemble features and pairs; `max_rows` is divided equally among the datasets."""
    names = feature_columns_for_mode(mode)
    term_mode = is_term_mode(mode)
    structured = term_mode and family == "structured"
    features = tuple(n for n in names if n != "idf") if structured else names
    frames, matrices, lengths, weights = [], [], [], []
    for pool in pools:
        frame = pool.frame.reset_index(drop=True)
        if term_mode:
            keys = list(
                zip(frame["query_id"].astype(str), frame["doc_id"].astype(str), strict=True)
            )
            segments = pool.index.extract_term_segments(keys, pool.queries, weighting=weighting)
            matrix = np.column_stack(segments.columns(features))
            row_weight = segments.query_weight * (segments.idf if structured else 1.0)
            rows_per_doc = np.diff(segments.doc_offsets)
        else:
            matrix = frame[list(features)].to_numpy(dtype=np.float64)
            row_weight = np.ones(len(frame))
            rows_per_doc = np.ones(len(frame), dtype=np.int64)
        if max_rows is not None and matrix.shape[0] > max_rows // len(pools):
            keep = _limit_queries(
                frame["query_id"].to_numpy(dtype=object),
                rows_per_doc,
                max_rows // len(pools),
                seed,
            )
            row_keep = np.repeat(keep, rows_per_doc)
            frame, matrix, row_weight = frame[keep], matrix[row_keep], row_weight[row_keep]
            rows_per_doc = rows_per_doc[keep]
            logger.info(
                "%s: training on %d of %d queries to respect max_train_rows.",
                pool.name,
                frame["query_id"].nunique(),
                pool.frame["query_id"].nunique(),
            )
        frames.append(frame)
        matrices.append(matrix)
        lengths.append(rows_per_doc)
        weights.append(row_weight)
    return DistillationData(
        features=features,
        x=np.concatenate(matrices),
        doc_offsets=np.concatenate([[0], np.cumsum(np.concatenate(lengths))]).astype(np.int64),
        row_weight=np.concatenate(weights),
        pairs=sample_ranking_pairs(frames, sampler),
        prefactor=feature_symbol("idf") if structured else sp.Integer(1),
    )


# --------------------------------------------------------------------------- PySR search

# The loss closes over concretely typed arrays instead of Julia globals, which would be
# slow. It allocates one score buffer per call, so concurrent evaluations cannot interact.
JULIA_LOSS_MODULE = """
module BM26Distill
using SymbolicRegression: Dataset, eval_tree_array

function build(
    offsets::Vector{Int}, row_weight::Vector{Float64}, left::Vector{Int}, right::Vector{Int},
    margin::Vector{Float64}, weight::Vector{Float64}, logistic::Bool
)
    total = sum(weight)
    n_docs = length(offsets) - 1
    function loss(tree, dataset::Dataset{T,L}, options)::L where {T,L}
        values, ok = eval_tree_array(tree, dataset.X, options)
        (ok && all(isfinite, values)) || return L(Inf)
        scores = zeros(Float64, n_docs)
        @inbounds for d in 1:n_docs
            s = 0.0
            for i in (offsets[d] + 1):offsets[d + 1]
                s += row_weight[i] * values[i]
            end
            scores[d] = s
        end
        accumulated = 0.0
        if !logistic
            @inbounds for k in eachindex(left)
                error = scores[left[k]] - scores[right[k]] - margin[k]
                accumulated += weight[k] * error * error
            end
            return L(accumulated / total)
        end
        square = 0.0
        @inbounds for k in eachindex(left)
            square += weight[k] * (scores[left[k]] - scores[right[k]])^2
        end
        rms = sqrt(square / total)
        rms > 0 || return L(log(2.0))
        @inbounds for k in eachindex(left)
            z = -(scores[left[k]] - scores[right[k]]) / rms
            accumulated += weight[k] * (max(z, 0.0) + log1p(exp(-abs(z))))
        end
        return L(accumulated / total)
    end
    return loss
end

make_loss(offsets, row_weight, left, right, margin, weight, logistic) = build(
    Vector{Int}(offsets), Vector{Float64}(row_weight), Vector{Int}(left), Vector{Int}(right),
    Vector{Float64}(margin), Vector{Float64}(weight), Bool(logistic)
)
end
"""


class RawEquation(BaseModel):
    """One equation reported by the search, over the search's own inputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    equation: str
    loss: float


SearchBackend = Callable[[DistillationData, PySRConfig, PairwiseLoss, int], list[RawEquation]]


def _legacy_grammar_options() -> dict[str, Any]:
    # Outer operator -> operators that may not appear anywhere inside it.
    forbidden = {
        "logp": ("logp", "root", "lnorm"),
        "root": ("root", "logp", "lnorm"),
        "sat": ("sat", "hsat"),
        "hsat": ("sat", "hsat"),
        "lnorm": ("lnorm", "logp", "root", "sat", "hsat"),
    }
    return {
        "binary_operators": ["+", "-", "*", OPERATORS["pdiv"].julia],
        "unary_operators": [op.julia for op in OPERATORS.values() if op.arity == 1],
        "extra_sympy_mappings": {name: op.to_sympy for name, op in OPERATORS.items()},
        "constraints": {
            "pdiv": (-1, 9),
            "logp": 9,
            "root": 7,
            "sat": 13,
            "hsat": 13,
            "lnorm": 5,
        },
        "nested_constraints": {
            # One nested division suffices for a product of two protected denominators.
            "pdiv": {"pdiv": 1},
            **{outer: dict.fromkeys(inner, 0) for outer, inner in forbidden.items()},
        },
        "complexity_of_operators": {
            "+": 1,
            "-": 1,
            "*": 1,
            **{name: op.complexity for name, op in OPERATORS.items()},
        },
    }


def _monotone_grammar_options() -> dict[str, Any]:
    """Every operator is nondecreasing, but products and negative constants still are not.

    The search may therefore propose equations that `certify_monotone` must reject.
    """
    names = tuple(MONOTONE_V2_OPERATORS)
    return {
        "binary_operators": ["+", "*"],
        "unary_operators": [op.julia for op in MONOTONE_V2_OPERATORS.values()],
        "extra_sympy_mappings": {name: op.to_sympy for name, op in MONOTONE_V2_OPERATORS.items()},
        "constraints": dict.fromkeys(names, 9),
        "nested_constraints": {outer: dict.fromkeys(names, 0) for outer in names},
        "complexity_of_operators": {
            "+": 1,
            "*": 1,
            **{name: op.complexity for name, op in MONOTONE_V2_OPERATORS.items()},
        },
    }


def pysr_options(config: PySRConfig, seed: int) -> dict[str, Any]:
    """Return the `PySRRegressor` arguments that define the grammar and search budget."""
    grammar = (
        _monotone_grammar_options() if config.grammar == "monotone" else _legacy_grammar_options()
    )
    parallelism = (
        {"parallelism": "serial", "deterministic": True}
        if config.deterministic
        else {"parallelism": "multithreading"}
    )
    return {
        **grammar,
        "complexity_of_constants": 2,
        "niterations": config.niterations,
        "populations": config.populations,
        "population_size": config.population_size,
        "maxsize": config.maxsize,
        "maxdepth": config.maxdepth,
        "parsimony": config.parsimony,
        "timeout_in_seconds": config.timeout_seconds,
        "model_selection": "accuracy",
        "batching": False,
        "precision": 32,
        "random_state": seed,
        "progress": False,
        "verbosity": 0,
        "temp_equation_file": True,
        **parallelism,
    }


def run_symbolic_search(
    data: DistillationData, config: PySRConfig, loss: PairwiseLoss, seed: int
) -> list[RawEquation]:
    """Run one PySR search and return its whole complexity-loss frontier."""
    pysr: Any = importlib.import_module("pysr")
    jl: Any = pysr.jl
    jl.seval(JULIA_LOSS_MODULE)
    jl.bm26_pairwise_loss = jl.BM26Distill.make_loss(
        data.doc_offsets,
        data.row_weight,
        data.pairs.left + 1,
        data.pairs.right + 1,
        data.pairs.margin,
        data.pairs.weight,
        loss == "logistic",
    )
    model = pysr.PySRRegressor(loss_function="bm26_pairwise_loss", **pysr_options(config, seed))
    # The objective ignores y: its targets are the pair margins.
    model.fit(data.x, np.zeros(data.x.shape[0]), variable_names=list(data.features))
    return [
        RawEquation(equation=str(text), loss=float(value))
        for text, value in zip(model.equations_["equation"], model.equations_["loss"], strict=True)
    ]


# ------------------------------------------------------------- behavioral deduplication


def behavioral_fingerprint(expr: sp.Expr, features: Sequence[str]) -> FloatArray | None:
    """Return a scale-free response vector, or None if it is constant or not finite.

    Per-term equations are compared up to a positive factor on a (tf, L, idf, burst)
    grid. Document-level ones are compared up to a positive affine map on fixed
    quasi-random feature vectors. Neither transformation changes a ranking.
    """
    term_level = "tf" in features
    if term_level:
        earliness = (0.2, 1.0) if "tf_pos" in features else (1.0,)
        axes = (
            (1, 2, 3, 5, 10, 30, 100),
            (0.1, 0.3, 1, 3, 10),
            (0.1, 1, 3, 6, 10),
            (1, 1.5, 3, 10, 50),
            earliness,
        )
        grids = np.meshgrid(*(np.asarray(a, dtype=np.float64) for a in axes), indexing="ij")
        tf, dl_ratio, idf, mean_tf, early = (g.ravel() for g in grids)
        columns = {
            "tf": tf,
            "dl_ratio": dl_ratio,
            "idf": idf,
            "burst": np.log(mean_tf),
            "tf_pos": tf * early,
        }
    else:
        points = qmc.Sobol(len(features), scramble=False).random_base2(8)
        columns = {
            name: 2.0 * points[:, i] - 1.0 if name in SIGNED_V2_FEATURES else points[:, i]
            for i, name in enumerate(features)
        }
    size = next(iter(columns.values())).size
    values = np.broadcast_to(
        compile_equation(expr, features)(*(columns[name] for name in features)), (size,)
    )
    if not np.all(np.isfinite(values)) or np.ptp(values) <= 1e-12 * np.abs(values).max():
        return None
    centered = values if term_level else values - values.mean()
    result: FloatArray = centered / np.abs(centered).max()
    return result


def deduplicate_equations(
    equations: Sequence[sp.Expr], features: Sequence[str], tolerance: float = 1e-3
) -> list[sp.Expr]:
    """Keep the simplest equation of each behavior, dropping unusable ones."""
    ordered = sorted(equations, key=lambda e: (expression_complexity(e), equation_string(e)))
    kept: list[sp.Expr] = []
    fingerprints: list[FloatArray] = []
    for expr in ordered:
        fingerprint = behavioral_fingerprint(expr, features)
        if fingerprint is None:
            continue
        if any(np.abs(fingerprint - other).max() <= tolerance for other in fingerprints):
            continue
        kept.append(expr)
        fingerprints.append(fingerprint)
    return kept


# -------------------------------------------------------------------- constant polishing


class PolishResult(BaseModel):
    """An equation whose constants were optimized for macro NDCG@10 and then rounded."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expression: str
    initial_ndcg: float
    ndcg: float
    num_evaluations: int


def strip_global_multiplier(expr: sp.Expr) -> sp.Expr:
    """Remove a positive constant factor, which cannot affect any ranking."""
    factor, rest = expr.as_coeff_Mul()
    if rest.is_number or factor == 0:
        return expr
    return rest if factor > 0 else -rest


def _round_constants(expr: sp.Expr, digits: int) -> sp.Expr:
    return expr.xreplace(
        {c: sp.Float(float(f"{float(c):.{digits}g}")) for c in tunable_constants(expr)}
    )


def _multistart(
    negated: Callable[[FloatArray], float],
    points: FloatArray,
    bounds: Sequence[tuple[float, float]],
    config: PolishConfig,
) -> None:
    """Evaluate all points, then refine the best ones; `negated` records what it sees."""
    ranked = np.argsort([negated(p) for p in points], kind="stable")
    for i in ranked[: config.n_refine]:
        minimize(
            negated,
            points[i],
            method="Powell",
            bounds=bounds,
            options={"maxfev": config.powell_max_evals, "xtol": 1e-2, "ftol": 1e-5},
        )


def _sobol_unit(dimensions: int, config: PolishConfig) -> FloatArray:
    sampler = qmc.Sobol(dimensions, rng=np.random.default_rng(config.seed))
    unit: FloatArray = sampler.random_base2(math.ceil(math.log2(config.n_sobol)))
    return unit[: config.n_sobol]


def _choose_rounded(
    candidates: Sequence[sp.Expr],
    best_value: float,
    evaluate: Callable[[sp.Expr], float],
    is_valid: Callable[[sp.Expr], bool],
    config: PolishConfig,
) -> tuple[int, float] | None:
    """Return the index and value of the first valid candidate that loses next to nothing.

    If each loses more than the tolerance, the best one is returned; if none is valid, None.
    """
    choices: list[tuple[int, float]] = []
    for i, candidate in enumerate(candidates):
        if is_valid(candidate):
            value = evaluate(candidate)
            if value >= best_value - config.rounding_tolerance:
                return i, value
            choices.append((i, value))
    return max(choices, key=lambda choice: choice[1], default=None)


def polish_constants(
    expr: sp.Expr,
    features: Sequence[str],
    objective: Objective,
    config: PolishConfig | None = None,
    is_valid: Callable[[sp.Expr], bool] = lambda _: True,
) -> PolishResult:
    """Maximize macro NDCG@10 over an equation's constants, then round them.

    NDCG is piecewise constant, so a bounded Sobol multistart explores and Powell only
    refines the best starts. Constants keep their sign, and invalid equations are never
    returned. Equations with more than `max_constants` constants are only rounded.
    """
    cfg = config or PolishConfig()
    expr = strip_global_multiplier(expr)
    if not is_valid(expr):
        msg = f"Refusing to polish an invalid equation: {equation_string(expr)}"
        raise ValueError(msg)
    evaluations = 0

    def evaluate(candidate: sp.Expr) -> float:
        nonlocal evaluations
        evaluations += 1
        return macro_average(objective(compile_equation(candidate, features), features))

    initial = best_value = evaluate(expr)
    best = expr
    constants = tunable_constants(expr)
    if 0 < len(constants) <= cfg.max_constants:
        symbols = [sp.Symbol(f"theta_{i}", real=True) for i in range(len(constants))]
        template = expr.xreplace(dict(zip(constants, symbols, strict=True)))
        start = np.array([float(c) for c in constants])
        compiled = compile_equation(template, features, symbols)
        reach = math.log(cfg.max_ratio)

        def constants_at(point: FloatArray) -> FloatArray:
            result: FloatArray = start * np.exp(point)
            return result

        def instantiate(point: FloatArray) -> sp.Expr:
            values = [sp.Float(float(v)) for v in constants_at(point)]
            return template.xreplace(dict(zip(symbols, values, strict=True)))

        def negated(point: FloatArray) -> float:
            nonlocal evaluations, best, best_value
            theta = constants_at(point)
            evaluations += 1
            value = macro_average(objective(lambda *columns: compiled(*columns, *theta), features))
            if value > best_value:
                candidate = instantiate(point)
                if not is_valid(candidate):
                    return 0.0
                best, best_value = candidate, value
            return -value

        unit = _sobol_unit(len(constants), cfg)
        points = np.vstack([np.zeros(len(constants)), reach * (2.0 * unit - 1.0)])
        _multistart(negated, points, [(-reach, reach)] * len(constants), cfg)

    rounded = [_round_constants(best, 2), _round_constants(best, 3), _round_constants(expr, 3)]
    choice = _choose_rounded(rounded, best_value, evaluate, is_valid, cfg)
    # If rounding broke validity every time, keep full precision rather than fail.
    final, final_value = (best, best_value) if choice is None else (rounded[choice[0]], choice[1])
    return PolishResult(
        expression=equation_string(final),
        initial_ndcg=initial,
        ndcg=final_value,
        num_evaluations=evaluations,
    )


class TemplatePolishResult(PolishResult):
    """A polished template with the values chosen for its named parameters."""

    params: dict[str, float]


def instantiate_template(expr: sp.Expr, values: Mapping[str, float]) -> sp.Expr:
    """Substitute named parameters; 0 and 1 become exact, so neutral terms disappear."""
    return expr.xreplace(
        {
            parameter_symbol(name): sp.Integer(int(v)) if v in (0.0, 1.0) else sp.Float(float(v))
            for name, v in values.items()
        }
    )


def polish_template(
    expr: sp.Expr,
    features: Sequence[str],
    params: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    objective: Objective,
    config: PolishConfig | None = None,
    is_valid: Callable[[sp.Expr], bool] = lambda _: True,
) -> TemplatePolishResult:
    """Maximize macro NDCG@10 over named parameters within inclusive bounds, then round.

    `expr` comes from `parse_equation(..., parameters=...)` and `params` holds initial
    values. Unlike in `polish_constants`, each parameter is searched on a linear scale over
    its own range, and equal values are never tied. The configuration's `max_ratio` and
    `max_constants` do not apply. Invalid equations are never returned.
    """
    cfg = config or PolishConfig()
    names = tuple(params)
    symbols = [parameter_symbol(name) for name in names]
    free = {str(s) for s in expr.free_symbols - {feature_symbol(f) for f in features}}
    if not names or set(names) != free or set(names) != set(bounds):
        msg = f"Need values and bounds of exactly {sorted(free)}; got {names} and {list(bounds)}."
        raise ValueError(msg)
    for name, value in params.items():
        low, high = bounds[name]
        if not (math.isfinite(low) and math.isfinite(high) and low <= value <= high):
            msg = f"Parameter {name}={value} is outside its bounds [{low}, {high}]."
            raise ValueError(msg)
    lows = np.array([bounds[name][0] for name in names], dtype=np.float64)
    highs = np.array([bounds[name][1] for name in names], dtype=np.float64)
    spans = highs - lows
    evaluations = 0

    def evaluate(candidate: sp.Expr) -> float:
        nonlocal evaluations
        evaluations += 1
        return macro_average(objective(compile_equation(candidate, features), features))

    best = {name: float(value) for name, value in params.items()}
    start = instantiate_template(expr, best)
    if not is_valid(start):
        msg = f"Refusing to polish an invalid equation: {equation_string(start)}"
        raise ValueError(msg)
    initial = best_value = evaluate(start)
    compiled = compile_equation(expr, features, symbols)

    def negated(unit: FloatArray) -> float:
        nonlocal evaluations, best, best_value
        theta = np.clip(lows + spans * unit, lows, highs)
        evaluations += 1
        value = macro_average(objective(lambda *columns: compiled(*columns, *theta), features))
        if value > best_value:
            values = dict(zip(names, theta.tolist(), strict=True))
            if not is_valid(instantiate_template(expr, values)):
                return 0.0
            best, best_value = values, value
        return -value

    origin = (np.array(list(params.values())) - lows) / np.where(spans > 0.0, spans, 1.0)
    points = np.vstack([origin, _sobol_unit(len(names), cfg)])
    _multistart(negated, points, [(0.0, 1.0)] * len(names), cfg)

    def rounded(values: Mapping[str, float], digits: int) -> dict[str, float]:
        return {
            # Rounding may step over a bound that has more digits.
            name: min(max(float(f"{value:.{digits}g}"), bounds[name][0]), bounds[name][1])
            for name, value in values.items()
        }

    options = [rounded(best, 2), rounded(best, 3), rounded(params, 3)]
    choice = _choose_rounded(
        [instantiate_template(expr, values) for values in options],
        best_value,
        evaluate,
        is_valid,
        cfg,
    )
    final, final_value = (best, best_value) if choice is None else (options[choice[0]], choice[1])
    return TemplatePolishResult(
        expression=equation_string(instantiate_template(expr, final)),
        initial_ndcg=initial,
        ndcg=final_value,
        num_evaluations=evaluations,
        params=final,
    )


# ----------------------------------------------------------------------------- selection


class EquationRecord(BaseModel):
    """A validated equation and its NDCG@10 on the source selection split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: ExperimentMode
    expression: str
    complexity: int
    ndcg_by_dataset: dict[str, float]

    @property
    def macro_ndcg(self) -> float:
        """NDCG@10 averaged over datasets with equal weight."""
        return macro_average(self.ndcg_by_dataset)

    @property
    def features(self) -> tuple[str, ...]:
        """Inputs of the equation, in call order."""
        return feature_columns_for_mode(self.mode)

    def compiled(self) -> CompiledEquation:
        """Return the equation as a NumPy function of `features`."""
        return compile_equation(parse_equation(self.expression, self.features), self.features)


def select_best_equation(
    records: Sequence[EquationRecord], tolerance: float = 0.002
) -> EquationRecord:
    """Return the simplest equation within `tolerance` macro NDCG@10 of the best one."""
    if not records:
        msg = "No valid symbolic equation to select from."
        raise ValueError(msg)
    threshold = max(r.macro_ndcg for r in records) - tolerance
    finalists = [r for r in records if r.macro_ndcg >= threshold]
    return min(finalists, key=lambda r: (r.complexity, -r.macro_ndcg, r.expression))


class EvolutionResult(BaseModel):
    """The selected equation of one mode, with every polished finalist."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: ExperimentMode
    selected: EquationRecord
    finalists: tuple[EquationRecord, ...]
    num_raw_equations: int
    num_valid_equations: int


class NoValidEquationError(ValueError):
    """A search found nothing that is usable as a ranker."""


def is_valid_equation(expr: sp.Expr, mode: ExperimentMode, require_monotone: bool = False) -> bool:
    """Whether an equation is finite, not constant, and (per term) properly monotone.

    With `require_monotone`, it must also pass the structural `certify_monotone`, which is
    meant for document-level v2 modes and proves nothing about per-term equations.
    """
    if require_monotone and not certify_monotone(expr):
        return False
    features = feature_columns_for_mode(mode)
    if is_term_mode(mode):
        return check_term_monotonicity(compile_equation(expr, features), features).passed
    return behavioral_fingerprint(expr, features) is not None


def evolve_equations(
    mode: ExperimentMode,
    pools: Sequence[TrainingPool],
    polish_objective: Objective,
    selection_objective: Objective,
    *,
    pysr: PySRConfig | None = None,
    sampler: PairSamplerConfig | None = None,
    polish: PolishConfig | None = None,
    weighting: QueryWeighting = "binary",
    max_finalists: int = 10,
    tolerance: float = 0.002,
    search: SearchBackend = run_symbolic_search,
    require_monotone: bool = False,
) -> EvolutionResult:
    """Search, filter, deduplicate, polish, and select equations for one mode.

    Discovery uses `pools`, constants use `polish_objective`, and the final choice uses
    `selection_objective`. The three should cover disjoint source queries. With
    `require_monotone`, only equations certified by `certify_monotone` are admitted, and
    polishing cannot leave that set.
    """
    cfg = pysr or PySRConfig()
    features = feature_columns_for_mode(mode)
    families: tuple[TermFamily, ...] = cfg.term_families if is_term_mode(mode) else ("structured",)
    equations: list[sp.Expr] = []
    for family in families:
        data = build_distillation_data(
            pools,
            mode,
            sampler=sampler,
            family=family,
            weighting=weighting,
            max_rows=cfg.max_train_rows,
        )
        for loss in cfg.losses:
            for seed in cfg.seeds:
                found = search(data, cfg, loss, seed)
                logger.info("%s/%s/%s seed %d: %d equations", mode, family, loss, seed, len(found))
                equations.extend(
                    tidy_equation(data.prefactor * parse_equation(raw.equation, data.features))
                    for raw in found
                )

    def is_valid(expr: sp.Expr) -> bool:
        return is_valid_equation(expr, mode, require_monotone)

    # Certify before deduplicating, which could otherwise keep only the uncertified one of
    # two equations with similar behavior.
    admitted = [e for e in equations if certify_monotone(e)] if require_monotone else equations
    valid = [expr for expr in deduplicate_equations(admitted, features) if is_valid(expr)]
    if not valid:
        msg = f"{mode}: none of the {len(equations)} discovered equations is a valid ranker."
        raise NoValidEquationError(msg)

    def polish_ndcg(expr: sp.Expr) -> float:
        return macro_average(polish_objective(compile_equation(expr, features), features))

    # A stable sort keeps the simpler equation first among equals.
    promising = sorted(valid, key=polish_ndcg, reverse=True)[:max_finalists]
    polished = [
        parse_equation(
            polish_constants(expr, features, polish_objective, polish, is_valid).expression,
            features,
        )
        for expr in promising
    ]
    finalists = tuple(
        EquationRecord(
            mode=mode,
            expression=equation_string(expr),
            complexity=expression_complexity(expr),
            ndcg_by_dataset=selection_objective(compile_equation(expr, features), features),
        )
        for expr in deduplicate_equations(polished, features)
    )
    return EvolutionResult(
        mode=mode,
        selected=select_best_equation(finalists, tolerance),
        finalists=finalists,
        num_raw_equations=len(equations),
        num_valid_equations=len(valid),
    )


# --------------------------------------------------------------------- rediscovery check


class RediscoveryReport(BaseModel):
    """Whether the search recovers BM25 from labels that BM25 itself produced."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    equation: str
    # Fraction of all within-query document pairs ordered as BM25 orders them.
    pairwise_agreement: float
    num_equations: int


def make_bm25_rediscovery_data(
    *, k1: float = 1.2, b: float = 0.75, n_queries: int = 40, n_docs: int = 40, seed: int = 0
) -> tuple[DistillationData, pd.DataFrame]:
    """Simulate per-term statistics whose teacher logits are exact BM25 scores."""
    rng = np.random.default_rng(seed)
    n_terms = rng.integers(1, 4, size=n_queries * n_docs)
    offsets = np.concatenate([[0], np.cumsum(n_terms)]).astype(np.int64)
    n_rows = int(offsets[-1])
    tf = rng.geometric(0.35, size=n_rows).astype(np.float64)
    idf = rng.uniform(0.5, 8.0, size=n_rows)
    dl_ratio = np.repeat(rng.lognormal(0.0, 0.6, size=n_terms.size), n_terms)

    def total(values: FloatArray) -> FloatArray:
        result: FloatArray = np.add.reduceat(values, offsets[:-1])
        return result

    frame = pd.DataFrame(
        {
            "query_id": np.repeat([f"q{i:03d}" for i in range(n_queries)], n_docs),
            "doc_id": [f"d{i:05d}" for i in range(n_terms.size)],
            "teacher_logit": total(idf * (k1 + 1.0) * tf / (tf + k1 * (1.0 - b + b * dl_ratio))),
            # The "disagreement" stratum compares the target with a cruder scorer.
            "bm25": total(idf * np.log1p(tf)),
        }
    )
    data = DistillationData(
        features=("tf", "dl_ratio"),
        x=np.column_stack([tf, dl_ratio]),
        doc_offsets=offsets,
        row_weight=idf,
        pairs=sample_ranking_pairs([frame], PairSamplerConfig(seed=seed)),
        prefactor=feature_symbol("idf"),
    )
    return data, frame


def run_bm25_rediscovery(
    config: PySRConfig | None = None, *, search: SearchBackend = run_symbolic_search
) -> RediscoveryReport:
    """Search on simulated BM25 labels and report the equation agreeing best with BM25."""
    cfg = config or PySRConfig()
    data, frame = make_bm25_rediscovery_data()
    found = search(data, cfg, cfg.losses[0], cfg.seeds[0])
    logits = frame["teacher_logit"].to_numpy()
    n_docs = int((frame["query_id"] == frame["query_id"].iloc[0]).sum())
    left, right = np.triu_indices(n_docs, k=1)

    def agreement(equation: str) -> float:
        expr = parse_equation(equation, data.features)
        scores = data.document_scores(compile_equation(expr, data.features))
        truth, guess = logits.reshape(-1, n_docs), scores.reshape(-1, n_docs)
        same = np.sign(truth[:, left] - truth[:, right]) == np.sign(
            guess[:, left] - guess[:, right]
        )
        return float(same.mean())

    scored = [(agreement(raw.equation), raw.equation) for raw in found]
    best_agreement, best = max(scored, key=lambda item: item[0])
    return RediscoveryReport(
        equation=equation_string(
            tidy_equation(data.prefactor * parse_equation(best, data.features))
        ),
        pairwise_agreement=best_agreement,
        num_equations=len(found),
    )
