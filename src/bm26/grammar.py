"""The shared symbolic grammar: operators, parsing, compilation, and complexity.

Each search operator is defined once, as Julia source for PySR and as an exactly
equivalent SymPy function. The definitions agree on the whole real line, not only on
the positive inputs that ranking features take.

`OPERATORS` is the grammar of v1 and v2. `MONOTONE_V2_OPERATORS` is that of v2.1, whose
equations must also pass `certify_monotone`: no evidence may lower a score. v3 keeps that
grammar, adds features, and lets the certificate see through `exp`.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp
from numpy.typing import NDArray
from sympy.printing.str import StrPrinter

FloatArray = NDArray[np.float64]
CompiledEquation = Callable[..., FloatArray]

_POSITIVE_FEATURES = frozenset({"tf", "idf", "dl_ratio", "tf_pos"})
# Inputs of the v2 and v3 equations that can be negative. Unlike for static_cos, whose v1
# treatment is kept, equations over them are also compared on negative values.
SIGNED_V2_FEATURES = frozenset(
    {
        "ql_norm",
        "ql_contrast",
        "static_lead_cos",
        "static_best_pass_cos",
        "static_max_win_cos",
        "micro_ce_z",
        # v3
        "static_mrl_cos",
        "static_mrl_best_pass_cos",
        "micro_ce_logit",
        "micro_ce_margin",
    }
)
_SIGNED_FEATURES = SIGNED_V2_FEATURES | {"static_cos"}


@dataclass(frozen=True, slots=True)
class Operator:
    """A search operator with matching Julia and SymPy definitions."""

    julia: str
    to_sympy: Callable[..., sp.Expr]
    arity: int
    complexity: int


# Complexities charge the expanded arithmetic, so no operator hides a cheap formula.
OPERATORS: dict[str, Operator] = {
    "pdiv": Operator("pdiv(x, y) = x / (1 + abs(y))", lambda x, y: x / (1 + sp.Abs(y)), 2, 2),
    "logp": Operator("logp(x) = log1p(abs(x))", lambda x: sp.log(1 + sp.Abs(x)), 1, 2),
    "root": Operator("root(x) = sqrt(abs(x))", lambda x: sp.sqrt(sp.Abs(x)), 1, 2),
    "sat": Operator("sat(x) = x / (1 + abs(x))", lambda x: x / (1 + sp.Abs(x)), 1, 3),
    "hsat": Operator("hsat(x) = x / sqrt(1 + x * x)", lambda x: x / sp.sqrt(1 + x**2), 1, 4),
    # log(1 + 1/L): the DFR length normalization, infinite (hence rejected) at zero.
    "lnorm": Operator("lnorm(x) = log1p(1 / abs(x))", lambda x: sp.log(1 + 1 / sp.Abs(x)), 1, 3),
}


# The v2.1 primitives stay opaque to SymPy, so that no simplification can rewrite them into
# a form that is no longer recognizably monotone.
class pos_sqrt(sp.Function):  # type: ignore[misc]
    """sqrt(max(0, x))."""

    nargs = 1


class pos_log1p(sp.Function):  # type: ignore[misc]
    """log(1 + max(0, x))."""

    nargs = 1


class sigmoid(sp.Function):  # type: ignore[misc]
    """1 / (1 + exp(-x))."""

    nargs = 1


class softplus(sp.Function):  # type: ignore[misc]
    """log(1 + exp(x))."""

    nargs = 1


MONOTONE_V2_OPERATORS: dict[str, Operator] = {
    "pos_sqrt": Operator("pos_sqrt(x) = sqrt(max(zero(x), x))", pos_sqrt, 1, 2),
    "pos_log1p": Operator("pos_log1p(x) = log1p(max(zero(x), x))", pos_log1p, 1, 2),
    "sigmoid": Operator(
        "sigmoid(x) = x >= zero(x) ? inv(one(x) + exp(-x)) : exp(x) / (one(x) + exp(x))",
        sigmoid,
        1,
        4,
    ),
    "softplus": Operator(
        "softplus(x) = x > zero(x) ? x + log1p(exp(-x)) : log1p(exp(x))", softplus, 1, 4
    ),
}
# NumPy definitions of the opaque functions; none overflows on a finite input.
MONOTONE_NUMPY: dict[str, Callable[[Any], Any]] = {
    "pos_sqrt": lambda x: np.sqrt(np.maximum(0.0, x)),
    "pos_log1p": lambda x: np.log1p(np.maximum(0.0, x)),
    "sigmoid": lambda x: np.exp(-np.logaddexp(0.0, -x)),
    "softplus": lambda x: np.logaddexp(0.0, x),
}
# Beyond this exponent `exp` is constant, so that no finite input overflows.
MAX_EXPONENT = 80.0


def _safe_exp(x: Any) -> Any:  # noqa: ANN401
    """Return exp(x) with a clipped exponent; it is nondecreasing, positive, and finite."""
    return np.exp(np.clip(x, -MAX_EXPONENT, MAX_EXPONENT))


# Document-level v2 features that are never negative.
NONNEGATIVE_V2 = frozenset(
    {
        "bm25_norm",
        "bm25f_norm",
        "early_ev",
        "max_pass_bm25",
        "pass_lift",
        "ordered_prox",
        "char4_residual",
        "idf_cov",
        "query_gate",
        "static_res_maxsim",
    }
)
# The same for v3, which only adds features.
NONNEGATIVE_V3 = NONNEGATIVE_V2 | {
    "idf_cov_all",
    "static_mrl_res_maxsim",
    "static_res_agree",
    "lex_v2_1",
    "pos_potion",
    "pos_mrl",
    "pos_mrl_pass",
    "static_agree",
    "static_res_mean",
    "nano_v3",
    # GraphAttn
    "joint_coverage",
    "bridge_1",
    "bridge_1_raw",
    "bridge_1_pos",
    "bridge_2",
    "semantic_order",
    "attention_concentration",
    "distilled_residual",
}

# Plain mathematical functions, accepted so that simplified equations parse again.
_FUNCTIONS: dict[str, tuple[int, Callable[..., sp.Expr]]] = {
    **{name: (op.arity, op.to_sympy) for name, op in OPERATORS.items()},
    "log": (1, sp.log),
    "log1p": (1, lambda x: sp.log(1 + x)),
    "sqrt": (1, sp.sqrt),
    "exp": (1, sp.exp),
    "abs": (1, sp.Abs),
    "Abs": (1, sp.Abs),
    **{name: (op.arity, op.to_sympy) for name, op in MONOTONE_V2_OPERATORS.items()},
}
_BINARY: dict[type[ast.operator], Callable[[sp.Expr, sp.Expr], sp.Expr]] = {
    ast.Add: lambda x, y: x + y,
    ast.Sub: lambda x, y: x - y,
    ast.Mult: lambda x, y: x * y,
    ast.Div: lambda x, y: x / y,
    ast.Pow: lambda x, y: x**y,
}


def feature_symbol(name: str) -> sp.Symbol:
    """Return a feature's symbol, carrying the sign that the feature is known to have."""
    if name in _POSITIVE_FEATURES:
        return sp.Symbol(name, positive=True)
    if name in _SIGNED_FEATURES:
        return sp.Symbol(name, real=True)
    return sp.Symbol(name, nonnegative=True)


def parameter_symbol(name: str) -> sp.Symbol:
    """Return the symbol of a named free parameter, about which only realness is known."""
    return sp.Symbol(name, real=True)


def parse_equation(text: str, features: Sequence[str], parameters: Sequence[str] = ()) -> sp.Expr:
    """Parse an equation over a whitelisted grammar; the text is never evaluated as code.

    Float literals become tunable constants. Integer literals stay exact, because they
    come from operator definitions such as the 1 in x / (1 + x). Names in `parameters`
    become free symbols, to be passed to `compile_equation` or substituted.
    """
    ambiguous = sorted(set(parameters) & {*features, *_FUNCTIONS})
    if ambiguous:
        msg = f"Parameters {ambiguous} are also features or functions."
        raise ValueError(msg)

    def convert(node: ast.expr) -> sp.Expr:
        match node:
            case ast.Constant(value=bool()):
                pass
            case ast.Constant(value=int(number)):
                return sp.Integer(number)
            case ast.Constant(value=float(number)):
                return sp.Float(number)
            case ast.Name(id=name) if name in features:
                return feature_symbol(name)
            case ast.Name(id=name) if name in parameters:
                return parameter_symbol(name)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return -convert(operand)
            case ast.UnaryOp(op=ast.UAdd(), operand=operand):
                return convert(operand)
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
                return _BINARY[type(op)](convert(left), convert(right))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
                arity, function = _FUNCTIONS[name]
                if len(args) == arity:
                    return function(*(convert(arg) for arg in args))
            case _:
                pass
        msg = f"Unsupported syntax in equation: {ast.unparse(node)!r} (features: {features})."
        raise ValueError(msg)

    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as error:
        msg = f"Malformed equation {text!r}."
        raise ValueError(msg) from error
    expr = convert(tree.body)
    if expr.has(sp.nan, sp.zoo, sp.oo, sp.I):
        msg = f"Equation {text!r} is not a finite real expression."
        raise ValueError(msg)
    return expr


class _ExactPrinter(StrPrinter):  # type: ignore[misc]
    """Print constants with the shortest decimal that restores the same double."""

    def _print_Float(self, expr: sp.Float) -> str:
        return repr(float(expr))


def equation_string(expr: sp.Expr) -> str:
    """Print an expression so that `parse_equation` reads the same one back."""
    return str(_ExactPrinter().doprint(expr))


def tunable_constants(expr: sp.Expr) -> list[sp.Float]:
    """Return the distinct floating-point constants in a deterministic order."""
    return sorted(expr.atoms(sp.Float), key=lambda c: (float(c), str(c)))


def compile_equation(
    expr: sp.Expr, features: Sequence[str], parameters: Sequence[sp.Symbol] = ()
) -> CompiledEquation:
    """Compile to a NumPy function of the features, followed by any free parameters."""
    arguments = [*(feature_symbol(name) for name in features), *parameters]
    unknown = expr.free_symbols - set(arguments)
    if unknown:
        msg = f"Equation uses unavailable inputs: {sorted(str(s) for s in unknown)}."
        raise ValueError(msg)
    modules = [{**MONOTONE_NUMPY, "exp": _safe_exp}, "numpy"]
    function: Any = sp.lambdify(arguments, expr, modules=modules, cse=True)

    def evaluate(*columns: FloatArray | float) -> FloatArray:
        # Callers reject non-finite scores explicitly, so NumPy need not warn as well.
        with np.errstate(all="ignore"):
            result: FloatArray = np.asarray(function(*columns), dtype=np.float64)
        return result

    return evaluate


def expression_complexity(expr: sp.Expr) -> int:
    """Count operations and leaves of the fully expanded formula; constants cost 2.

    This is applied to simplified SymPy expressions, which makes raw, polished, and
    hand-written equations comparable whatever operators first produced them.
    """
    if expr.is_Symbol:
        return 1
    if expr.is_Number:
        return 2 if expr.is_Float else 1
    children = sum(expression_complexity(arg) for arg in expr.args)
    opaque = MONOTONE_V2_OPERATORS.get(expr.func.__name__)
    if opaque is not None:
        return children + opaque.complexity
    if expr.is_Mul:
        # A leading -1 is a subtraction, already charged by the enclosing sum.
        return children + len(expr.args) - 1 - 2 * int(expr.args[0] == -1)
    if expr.is_Add:
        return children + len(expr.args) - 1
    if expr.is_Pow and expr.exp == -1:
        # The enclosing product charges the division itself.
        return expression_complexity(expr.base)
    return children + 1


def tidy_equation(expr: sp.Expr) -> sp.Expr:
    """Return the least complex of a few algebraically equal forms.

    Nested saturations such as (x/k) / (1 + x/k) become x / (k + x).
    """
    forms = [expr, sp.together(expr), sp.cancel(expr)]
    return min(forms, key=lambda form: (expression_complexity(form), str(form)))


# ------------------------------------------------------------- monotonicity certificate


@dataclass(frozen=True, slots=True)
class _Shape:
    """What the certificate has proven about a subexpression."""

    # Nondecreasing in every feature.
    monotone: bool
    # Never negative on the feature domain.
    nonnegative: bool
    # Contains a symbol, rather than being a constant.
    dependent: bool


def _shape(node: sp.Expr, nonnegative_features: frozenset[str]) -> _Shape:
    if node.is_Symbol:
        return _Shape(True, node.name in nonnegative_features, True)
    if node.is_number and not node.atoms(sp.Function):
        return _Shape(bool(node.is_real and node.is_finite), bool(node.is_nonnegative), False)

    parts = [_shape(arg, nonnegative_features) for arg in node.args]
    dependent = any(part.dependent for part in parts)
    unproven = _Shape(False, False, dependent)
    if not parts or not all(part.monotone for part in parts):
        return unproven
    nonnegative = all(part.nonnegative for part in parts)

    if node.is_Add:
        return _Shape(True, nonnegative, dependent)
    if node.is_Mul:
        # A varying factor keeps its direction only if all others are nonnegative.
        for i, part in enumerate(parts):
            others = parts[:i] + parts[i + 1 :]
            if part.dependent and not all(other.nonnegative for other in others):
                return unproven
        return _Shape(True, nonnegative, dependent)
    if isinstance(node, (pos_sqrt, pos_log1p, sigmoid, softplus)):
        return _Shape(True, True, dependent)
    if isinstance(node, sp.exp):
        # Positive whatever the sign of its argument, which is already known to be monotone.
        return _Shape(True, True, dependent)
    if isinstance(node, sp.log) and nonnegative:
        # Such as log(1 + x), which is what log1p(x) parses to.
        terms = sp.Add.make_args(node.args[0])
        offset = sum(term for term in terms if term.is_Number)
        if offset > 0:
            return _Shape(True, bool(offset >= 1), dependent)
        return unproven
    if node.is_Pow and parts[0].nonnegative and node.exp.is_number and node.exp.is_positive:
        return _Shape(True, True, dependent)
    return unproven


def certify_monotone(expr: sp.Expr, nonnegative_features: frozenset[str] = NONNEGATIVE_V3) -> bool:
    """Prove that an equation is finite-valued and nondecreasing in each feature.

    The certificate is structural and conservative: False means "not proven", and some
    monotone equations are rejected. Free parameters count as signed inputs, so templates
    must be certified after substituting their values.
    """
    return _shape(expr, nonnegative_features).monotone


def certify_nonnegative(
    expr: sp.Expr, nonnegative_features: frozenset[str] = NONNEGATIVE_V3
) -> bool:
    """Prove that an equation is monotone and never negative, so it may scale other evidence."""
    shape = _shape(expr, nonnegative_features)
    return shape.monotone and shape.nonnegative
