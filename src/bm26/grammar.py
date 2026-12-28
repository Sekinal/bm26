"""The shared symbolic grammar: operators, parsing, compilation, and complexity.

Each search operator is defined once, as Julia source for PySR and as an exactly
equivalent SymPy function. The definitions agree on the whole real line, not only on
the positive inputs that ranking features take.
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
# Inputs of the v2 equations that can be negative. Unlike for static_cos, whose v1
# treatment is kept, equations over them are also compared on negative values.
SIGNED_V2_FEATURES = frozenset(
    {
        "ql_norm",
        "ql_contrast",
        "static_lead_cos",
        "static_best_pass_cos",
        "static_max_win_cos",
        "micro_ce_z",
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

# Plain mathematical functions, accepted so that simplified equations parse again.
_FUNCTIONS: dict[str, tuple[int, Callable[..., sp.Expr]]] = {
    **{name: (op.arity, op.to_sympy) for name, op in OPERATORS.items()},
    "log": (1, sp.log),
    "log1p": (1, lambda x: sp.log(1 + x)),
    "sqrt": (1, sp.sqrt),
    "exp": (1, sp.exp),
    "abs": (1, sp.Abs),
    "Abs": (1, sp.Abs),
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


def parse_equation(text: str, features: Sequence[str]) -> sp.Expr:
    """Parse an equation over a whitelisted grammar; the text is never evaluated as code.

    Float literals become tunable constants. Integer literals stay exact, because they
    come from operator definitions such as the 1 in x / (1 + x).
    """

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
    function: Any = sp.lambdify(arguments, expr, modules="numpy", cse=True)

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
