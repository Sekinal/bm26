"""Safety certificates that make a per-term equation usable with WAND pruning.

Pruning needs contributions that are nonnegative, non-decreasing in term frequency, and
non-increasing in document length. Every property is tested on an extreme numerical grid,
and SymPy then attempts a proof from the signs of the features. The grid can refute a
property but not prove it, so a certificate records which kind of evidence it has.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import sympy as sp
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from bm26.grammar import (
    CompiledEquation,
    compile_equation,
    equation_string,
    feature_symbol,
    parse_equation,
    tidy_equation,
)

FloatArray = NDArray[np.float64]
Evidence = Literal["symbolic", "numeric_grid", "refuted"]

TF_GRID = (1, 2, 3, 5, 10, 20, 50, 100, 500, 1000)
IDF_GRID = (0.001, 0.1, 0.5, 1, 2, 5, 10, 15, 20)
DL_GRID = (0.01, 0.1, 0.25, 0.5, 1, 2, 5, 10, 100)
MEAN_TF_GRID = (1, 1.5, 3, 10, 50)
# Mean occurrence earliness tf_pos / tf, down to the smallest stored code.
EARLINESS_GRID = (1 / 255, 0.1, 0.5, 1.0)

_RELATIVE_TOLERANCE = 1e-9


class MonotonicityReport(BaseModel):
    """Behavior of a per-term function on the extreme grid."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finite: bool
    nonnegative: bool
    tf_monotone: bool
    length_antitone: bool
    # Desirable for interpretation only: pruning treats every query term separately.
    idf_monotone: bool
    # Whether tf matters for every kind of term. This rejects constants, and laws such as
    # burst * log(1 + tf) that give no credit at all to terms with mean tf 1.
    varies_with_tf: bool

    @property
    def passed(self) -> bool:
        """Whether the function behaves like a retrieval function on the grid."""
        return all(self.model_dump().values())

    @property
    def wand_safe(self) -> bool:
        """Whether nothing on the grid contradicts the WAND requirements."""
        return self.finite and self.nonnegative and self.tf_monotone and self.length_antitone


def _never_decreases(values: FloatArray, axis: int) -> bool:
    lower = np.take(values, range(values.shape[axis] - 1), axis=axis)
    upper = np.take(values, range(1, values.shape[axis]), axis=axis)
    slack = _RELATIVE_TOLERANCE * np.maximum(1.0, np.abs(lower))
    return bool(np.all(upper - lower >= -slack))


def check_term_monotonicity(
    term_fn: CompiledEquation, features: Sequence[str]
) -> MonotonicityReport:
    """Check a function of the named per-term features on the extreme grid.

    For BM26-Pos, tf and tf_pos are varied one at a time, and both must be monotone.
    """
    positional = "tf_pos" in features
    earliness = EARLINESS_GRID if positional else (1.0,)
    axes = (TF_GRID, earliness, IDF_GRID, DL_GRID, MEAN_TF_GRID)
    grids = np.meshgrid(*(np.asarray(axis, dtype=np.float64) for axis in axes), indexing="ij")
    tf, early, idf, dl_ratio, mean_tf = grids

    def evaluate(tf_pos: FloatArray) -> FloatArray:
        columns = {
            "tf": tf,
            "idf": idf,
            "dl_ratio": dl_ratio,
            "burst": np.log(mean_tf),
            "tf_pos": tf_pos,
        }
        values = np.asarray(term_fn(*(columns[name] for name in features)), dtype=np.float64)
        return np.broadcast_to(values, tf.shape)

    values = evaluate(tf * early)
    if not np.all(np.isfinite(values)):
        return MonotonicityReport(
            finite=False,
            nonnegative=False,
            tf_monotone=False,
            length_antitone=False,
            idf_monotone=False,
            varies_with_tf=False,
        )
    tf_monotone = _never_decreases(values, axis=0)
    if positional:
        # Hold tf_pos fixed (at a value feasible for every tf) while tf alone rises.
        tf_monotone &= _never_decreases(values, axis=1)
        fixed = evaluate(early)
        tf_monotone &= bool(np.all(np.isfinite(fixed))) and _never_decreases(fixed, axis=0)
    spread = np.ptp(values, axis=0)
    return MonotonicityReport(
        finite=True,
        nonnegative=bool(np.all(values >= -_RELATIVE_TOLERANCE)),
        tf_monotone=tf_monotone,
        length_antitone=_never_decreases(-values, axis=3),
        idf_monotone=_never_decreases(values, axis=2),
        varies_with_tf=bool(np.all(spread > _RELATIVE_TOLERANCE * np.abs(values).max(axis=0))),
    )


# ------------------------------------------------------------------------ symbolic proof


def _all_terms_nonnegative(expr: sp.Expr) -> bool:
    """Prove expr >= 0 from the sign of each term, after using tf >= 1."""
    if expr.is_nonnegative:
        return True
    excess = sp.Symbol("tf_minus_1", nonnegative=True)
    candidates = (expr, expr.subs(feature_symbol("tf"), 1 + excess))
    return any(
        all(bool(term.is_nonnegative) for term in sp.Add.make_args(sp.expand(candidate)))
        for candidate in candidates
    )


def _proves_nonnegative(expr: sp.Expr) -> bool:
    if expr.is_nonnegative:
        return True
    numerator, denominator = sp.fraction(sp.together(expr))
    return (_all_terms_nonnegative(numerator) and _all_terms_nonnegative(denominator)) or (
        _all_terms_nonnegative(-numerator) and _all_terms_nonnegative(-denominator)
    )


def _evidence(holds_on_grid: bool, claims: Sequence[sp.Expr]) -> Evidence:
    if not holds_on_grid:
        return "refuted"
    return "symbolic" if all(_proves_nonnegative(claim) for claim in claims) else "numeric_grid"


# ------------------------------------------------------------------------------- bounds


def _global_bound(expr: sp.Expr) -> sp.Expr | None:
    """Return the supremum over tf -> oo and dl_ratio -> 0, or None if there is no finite one."""
    tf, dl_ratio = feature_symbol("tf"), feature_symbol("dl_ratio")
    # tf_pos never exceeds tf, so tf_pos = tf is the extreme case.
    extreme = sp.nsimplify(expr.subs(feature_symbol("tf_pos"), tf), rational=True)
    try:
        bound = sp.limit(sp.limit(extreme, dl_ratio, 0, "+"), tf, sp.oo)
    except (NotImplementedError, ValueError, TypeError, RecursionError):
        return None
    if not bound.is_finite or bound.has(sp.Limit, sp.AccumBounds, tf, dl_ratio):
        return None
    bound = tidy_equation(sp.simplify(bound))
    return bound.xreplace({q: sp.Float(q) for q in bound.atoms(sp.Rational) if q.q != 1})


def _bound_holds_on_grid(
    bound: sp.Expr, term_fn: CompiledEquation, features: Sequence[str]
) -> bool:
    names = ("idf", "burst")
    evaluate = compile_equation(bound, names)
    for idf, mean_tf in itertools.product(IDF_GRID, MEAN_TF_GRID):
        extreme = {
            "tf": TF_GRID[-1],
            "tf_pos": TF_GRID[-1],
            "idf": idf,
            "dl_ratio": DL_GRID[0],
            "burst": math.log(mean_tf),
        }
        value = float(term_fn(*(float(extreme[name]) for name in features)))
        limit = float(evaluate(float(idf), math.log(mean_tf)))
        if not value <= limit + _RELATIVE_TOLERANCE * max(1.0, abs(limit)):
            return False
    return True


class WANDCertificate(BaseModel):
    """Machine-readable pruning certificate of one per-term equation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expression: str
    features: tuple[str, ...]
    nonnegative: bool
    tf_monotone: bool
    length_antitone: bool
    # How each property was established. Only "symbolic" is a mathematical proof.
    evidence: dict[str, Evidence]
    # Supremum over all documents, or None if the contribution is unbounded in tf. Then
    # evaluate the block bound at the term's largest tf and the shortest document.
    global_upper_bound: str | None
    block_upper_bound: str
    # Whether positions are read at indexing time; none are needed at query time.
    requires_positions: bool
    extra_bytes_per_posting: int

    @property
    def certified(self) -> bool:
        """Whether all WAND requirements hold on the grid, and none was refuted."""
        return self.nonnegative and self.tf_monotone and self.length_antitone

    @property
    def proven(self) -> bool:
        """Whether every WAND requirement was also proved symbolically."""
        return all(kind == "symbolic" for kind in self.evidence.values())

    def to_sympy(self) -> sp.Expr:
        """Return the certified expression."""
        return parse_equation(self.expression, self.features)

    def block_bound(
        self, *, tf_max: float, dl_ratio_min: float, idf: float, burst: float = 0.0
    ) -> float:
        """Bound the contribution of any posting in a block, rounded up conservatively."""
        if not self.certified:
            msg = "An uncertified equation has no safe upper bound."
            raise ValueError(msg)
        inputs: Mapping[str, float] = {
            "tf": tf_max,
            "tf_pos": tf_max,
            "dl_ratio": dl_ratio_min,
            "idf": idf,
            "burst": burst,
        }
        term_fn = compile_equation(self.to_sympy(), self.features)
        value = float(term_fn(*(inputs[name] for name in self.features)))
        # Leaves room for rounding differences between the bound and the scored value.
        return value + abs(value) * 1e-12 + 1e-300


def certify_term_equation(equation: str | sp.Expr, features: Sequence[str]) -> WANDCertificate:
    """Check the WAND requirements of a per-term equation and derive its upper bounds."""
    expr = parse_equation(equation, features) if isinstance(equation, str) else equation
    term_fn = compile_equation(expr, features)
    report = check_term_monotonicity(term_fn, features)

    frequencies = [feature_symbol(name) for name in ("tf", "tf_pos") if name in features]
    evidence: dict[str, Evidence] = {
        "nonnegative": _evidence(report.nonnegative, [expr]),
        "tf_monotone": _evidence(report.tf_monotone, [sp.diff(expr, f) for f in frequencies]),
        "length_antitone": _evidence(
            report.length_antitone, [-sp.diff(expr, feature_symbol("dl_ratio"))]
        ),
    }
    bound = _global_bound(expr) if report.wand_safe else None
    if bound is not None and not _bound_holds_on_grid(bound, term_fn, features):
        bound = None
    extremes = {
        feature_symbol("tf"): sp.Symbol("tf_max", positive=True),
        feature_symbol("tf_pos"): sp.Symbol("tf_max", positive=True),
        feature_symbol("dl_ratio"): sp.Symbol("dl_ratio_min", positive=True),
    }
    positional = feature_symbol("tf_pos") in expr.free_symbols
    return WANDCertificate(
        expression=equation_string(expr),
        features=tuple(features),
        nonnegative=report.nonnegative,
        tf_monotone=report.tf_monotone,
        length_antitone=report.length_antitone,
        evidence=evidence,
        global_upper_bound=None if bound is None else equation_string(bound),
        block_upper_bound=equation_string(expr.subs(extremes, simultaneous=True)),
        requires_positions=positional,
        extra_bytes_per_posting=int(positional),
    )
