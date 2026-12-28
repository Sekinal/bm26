# BM26 v2 — LLM-guided symbolic architecture

**Recommendation:** Preserve PySR’s strongest discoveries, repair the two genuine monotonicity violations, and run a constrained second search around 15 deliberately chosen hypotheses.

The progression from 0.2979 → 0.3169 → 0.3305 suggests that PySR has found useful complementary evidence at each model tier. The biggest opportunity now is improving the mathematical structure of that evidence while limiting the freedom to overfit three source domains.

I verified all three selected expressions against `artifacts/v2/equations/*.json` and inspected only the permitted source files. I did not access target evaluation results, use web search, or inspect `config.py`. All feature names below are verified against the permitted feature extractors and pipeline.

## 1. Ruthless audit of the evolved equations

### Track A — BM26-Lexical v2

```text
char4_residual + sqrt(bm25_norm + early_ev*idf_cov)
```

**Verdict: mathematically sound on its feature domain, with several structural weaknesses.**

| Finding | Severity | Analysis |
|---|---|---|
| Square-root domain | Safe | All three inputs to the radicand are nonnegative. |
| Monotonicity | Safe | Increasing any individual feature cannot decrease the score. |
| `early_ev*idf_cov` | Medium | Early evidence already incorporates matched IDF mass. Multiplying by coverage introduces additional suppression of partial matches. |
| `char4_residual` | High | An approximate match can lose its residual contribution when it becomes an exact match. |
| Missing passage evidence | High | `max_pass_bm25` provides localized relevance that document-level BM25 can dilute. |
| Missing field evidence | Medium | `bm25f_norm` explicitly distinguishes title and body evidence. |
| Missing query adaptation | Medium | The formula treats short keyword queries and verbose queries identically. |
| Root sensitivity | Medium | The derivative diverges as the radicand approaches zero. |

#### The subtle residual problem

From `lexical_v2.py`, character evidence is computed exclusively over unmatched query tokens:

```python
result += tokens.mass[i] * np.where(matched[i], 0.0, best)
```

Consequently, the formula is coordinatewise monotone while potentially violating a desirable retrieval property when several features change together.

Suppose an approximate match contributes 0.15 to `char4_residual`. Replacing it with an exact match increases the lexical root from 0.70 to 0.80.

```text
Approximate match: 0.15 + 0.70 = 0.85
Exact match:       0.00 + 0.80 = 0.80
```

This is an illustrative counterexample at the feature level. Its empirical frequency remains unknown.

**Design response:** retain residual matching, constrain its weight, and test explicit coverage compensation.

---

### Track B — BM26-NanoHybrid v2

```text
idf_cov + static_cos + sqrt(static_res_maxsim)
+ log(early_ev + 1) + sqrt(Abs(static_lead_cos))
```

**Verdict: one definite mathematical defect and one potentially significant residual-calibration problem.**

#### Critical defect — negative lead cosine rewarded

The problematic function is

\[
f(x)=\sqrt{|x|}
\]

For \(x<0\),

\[
f'(x)=-\frac{1}{2\sqrt{-x}}<0.
\]

| `static_lead_cos` | Current root | Positive root | Shifted root |
|---:|---:|---:|---:|
| -0.81 | 0.900 | 0.000 | 0.436 |
| -0.25 | 0.500 | 0.000 | 0.866 |
| 0.00 | 0.000 | 0.000 | 1.000 |
| 0.25 | 0.500 | 0.500 | 1.118 |
| 0.81 | 0.900 | 0.900 | 1.345 |

The shifted root here is \(\sqrt{1+x}\), valid for cosine inputs clipped to \([-1,1]\).

The existing equation gives a lead cosine of −0.81 exactly the same contribution as +0.81.

This defect is directly confirmed by `static_v2.py`, where cosine similarities are clipped to `[-1.0, 1.0]`, and `grammar.py`, where `root` expands to `sqrt(abs(x))`.

#### Second defect — residual amplification

`static_res_maxsim` is thresholded, clipped, IDF-weighted semantic evidence over unmatched query tokens.

Its range is nonnegative, so the square root is mathematically valid. However:

| Residual | Square-root contribution | Amplification |
|---:|---:|---:|
| 0.0001 | 0.010 | 100× |
| 0.0100 | 0.100 | 10× |
| 0.0400 | 0.200 | 5× |
| 0.2500 | 0.500 | 2× |

A token representing 4% of query mass can contribute as much as 0.20 through the residual root. An exact match might replace that contribution with only 0.04 of additional coverage, holding other evidence fixed.

This motivates a **linear-residual control** and a **finite-slope residual transform**.

#### Missing semantic localization

The extractor exposes three distinct local semantic views:

- `static_lead_cos` measures the opening passage.
- `static_best_pass_cos` measures the passage selected by lexical BM25.
- `static_max_win_cos` measures the strongest semantic window.

The second is especially interesting because it combines lexical localization with semantic verification.

`static_max_win_cos` also deserves testing, although taking a maximum across more windows can favor longer documents through additional opportunities for an extreme score.

---

### Track C — BM26-MicroCross v2

```text
idf_cov + static_cos + static_lead_cos
+ sqrt(static_res_maxsim)
+ sqrt(Abs(2*micro_ce_z + 7.9))
```

**Verdict: the most important mathematical repair in v2.**

Define

\[
g(z)=\sqrt{|2z+7.9|}.
\]

Its turning point is

\[
z_*=-3.95.
\]

For \(z<-3.95\), the derivative is negative. Increasing cross-encoder relevance actually decreases the score throughout that region.

| `micro_ce_z` | Current contribution | Repaired positive root |
|---:|---:|---:|
| -8.00 | 2.846 | 0.000 |
| -6.00 | 2.025 | 0.000 |
| -5.00 | 1.449 | 0.000 |
| -3.95 | 0.000 | 0.000 |
| -3.00 | 1.378 | 1.378 |
| -1.00 | 2.429 | 2.429 |
| 0.00 | 2.811 | 2.811 |
| 1.00 | 3.146 | 3.146 |
| 3.00 | 3.728 | 3.728 |

An extremely poor candidate at \(z=-8\) receives more cross-encoder evidence than an average candidate at \(z=0\).

The source implementation uses population standard deviation with a `1e-3` floor. It does not clip standardized logits. The reversal is therefore mathematically reachable for sufficiently large candidate pools. Its actual incidence has not been measured.

#### The useful discovery hidden inside PySR’s equation

Around \(z=0\),

\[
\sqrt{7.9+2z}
\approx 2.8107+0.3558z-0.0225z^2.
\]

The additive constant has no effect on within-query ranking.

PySR effectively discovered:

- A cross-encoder weight of approximately **0.356** near the query mean.
- Concave compression of positive evidence.
- Stronger sensitivity to moderately negative evidence.

We can preserve these properties using globally monotone functions.

Particularly attractive replacements are:

\[
0.356z
\]

\[
1.424\,\sigma(z)
\]

\[
0.712\tanh(0.5z)
\]

\[
0.712\,\operatorname{softplus}(z).
\]

Each has approximately the same derivative at zero. Their tail behavior differs substantially, making them useful controlled experiments.

One caveat is that the sigmoid and tanh forms above are ranking-equivalent when identically scaled within the same additive backbone. I would avoid spending two candidates on that redundancy.

---

## 2. Feature audit and design constraints

The permitted extractors establish the following feature semantics.

| Feature | Domain | Proposed treatment |
|---|---|---|
| `bm25_norm` | Nonnegative, bounded | Lexical backbone |
| `bm25f_norm` | Nonnegative, bounded | Field-aware alternative |
| `early_ev` | Nonnegative, bounded | Additive or coverage interaction |
| `max_pass_bm25` | Nonnegative, bounded | Local lexical relevance |
| `pass_lift` | Nonnegative | Optional concentration evidence |
| `ql_norm` | Signed | Sigmoid or bounded monotone transform |
| `ql_contrast` | Signed | Exclude initially |
| `ordered_prox` | Nonnegative | Phrase-sensitive evidence |
| `char4_residual` | Nonnegative | Controlled residual contribution |
| `idf_cov` | Nonnegative, bounded | Exact-match anchor |
| `query_gate` | `[0,1]` | Query-dependent interaction |
| `static_cos` | `[-1,1]` | Signed semantic evidence |
| `static_lead_cos` | `[-1,1]` | Signed or positive-root evidence |
| `static_best_pass_cos` | `[-1,1]` | Lexically anchored semantic evidence |
| `static_max_win_cos` | `[-1,1]` | Semantic localization |
| `static_res_maxsim` | `[0,1]` | Root, linear, or smoothed root |
| `micro_ce_z` | Signed | Monotone cross-encoder fusion |

### Three important constraints

**1. Query gating must interact with document evidence.**

The implementation defines

\[
q=\frac{m^2}{m^2+16^2},
\]

where \(m\) is the number of known query tokens used by the extractor.

Adding `query_gate` alone cannot change rankings within a query.

A useful monotone interaction is:

```text
query_gate * sigmoid(ql_norm)
```

The source `core.json` reports verbose-query shares of only 0%, 2%, and approximately 0.37%. I would therefore test gating in a limited number of formulas and keep its shape fixed.

**2. Signed features must retain their direction.**

No absolute-value transforms of cosine, query likelihood, or cross-encoder evidence.

**3. Monotonicity must survive polishing.**

All candidate parameters below have nonnegative bounds. Multiplication is restricted to nonnegative feature interactions or nonnegative coefficients.

The guarantee is coordinatewise nondecreasing scoring over valid feature vectors. It does not establish monotonicity under arbitrary document edits, changes to candidate pools, or changes to multiple dependent features simultaneously.

---

# 3. Fifteen candidate equations

Notation used below:

\[
R(x)=\sqrt{\max(0,x)}
\]

\[
S(x)=\frac{1}{1+\exp(-x)}
\]

\[
P(x)=\log(1+\exp(x)).
\]

All numerical values in the following equations are initializations. The JSON at the end specifies exactly which constants are tunable.

## A. Lexical v2

### L1 — Calibrated PySR incumbent

```text
0.70*char4_residual
+ pos_sqrt(bm25_norm + 1.00*early_ev*idf_cov)
```

**2 parameters.** Establishes whether PySR’s original structure benefits from recalibrating character evidence and the coverage interaction.

### L2 — Passage-aware lexical fusion ★

```text
0.65*char4_residual
+ pos_sqrt(bm25_norm + 1.00*early_ev*idf_cov)
+ 0.55*max_pass_bm25
```

**3 parameters.** My first lexical challenger. Preserves the existing discovery and introduces direct evidence for a concentrated relevant passage.

### L3 — Field-aware passage retrieval

```text
0.55*char4_residual
+ pos_sqrt(bm25_norm + 0.50*bm25f_norm + 0.85*early_ev*idf_cov)
+ 0.45*max_pass_bm25
```

**4 parameters.** Tests title/body specialization while retaining BM25 as the scale anchor.

### L4 — Query-adaptive likelihood

```text
0.60*char4_residual
+ pos_sqrt(bm25_norm + early_ev*idf_cov)
+ 0.45*max_pass_bm25
+ 0.80*query_gate*sigmoid(ql_norm)
```

**3 parameters.** Adds bounded likelihood evidence whose influence increases with query verbosity.

### L5 — Explicit coverage and proximity

```text
0.45*char4_residual
+ pos_sqrt(bm25_norm + 0.70*early_ev)
+ 0.45*idf_cov
+ 0.25*ordered_prox
```

**4 parameters.** Tests whether explicit coverage can replace the implicit coverage interaction and compensate for residual evidence disappearing on exact matches.

---

## B. NanoHybrid v2

### N1 — Surgical monotonicity repair

```text
idf_cov
+ static_cos
+ 1.00*pos_sqrt(static_res_maxsim)
+ log1p(early_ev)
+ 1.00*pos_sqrt(static_lead_cos)
```

**2 parameters.** The essential controlled repair. At initialization it reproduces the incumbent exactly wherever `static_lead_cos >= 0`.

### N2 — Signed lead evidence

```text
idf_cov
+ 1.00*static_cos
+ 0.85*static_lead_cos
+ 0.80*pos_sqrt(static_res_maxsim)
+ log1p(early_ev)
```

**3 parameters.** Preserves distinctions between negative lead similarities and removes the singular derivative on lead cosine.

### N3 — Lexically anchored semantic verification ★

```text
idf_cov
+ 1.00*static_cos
+ 0.80*static_best_pass_cos
+ 0.80*pos_sqrt(static_res_maxsim)
+ log1p(early_ev)
+ 0.45*max_pass_bm25
```

**4 parameters.** My preferred NanoHybrid challenger. It explicitly scores the relevance of the passage that BM25 identifies.

### N4 — Maximum semantic window with linear residual

```text
idf_cov
+ 0.90*static_cos
+ 0.75*static_max_win_cos
+ 1.00*static_res_maxsim
+ log1p(early_ev)
+ 0.35*max_pass_bm25
```

**4 parameters.** Tests semantic localization alongside removal of residual-root amplification.

### N5 — Smooth residual and complementary passage views

```text
idf_cov
+ static_cos
+ 0.45*static_lead_cos
+ 0.55*static_best_pass_cos
+ 0.90*pos_sqrt(static_res_maxsim + 0.04)
+ log1p(early_ev)
```

**4 parameters**, including the smoothing offset.

For initial offset 0.04, the unweighted residual derivative at zero is 2.5 instead of infinity.

Subtracting the root of the offset would merely introduce a ranking-neutral constant, so the formula omits it.

---

## C. MicroCross v2

### M1 — Exact tail repair

```text
idf_cov
+ static_cos
+ static_lead_cos
+ pos_sqrt(static_res_maxsim)
+ pos_sqrt(2*micro_ce_z + 7.90)
```

**1 parameter.** The most important control.

At initialization it reproduces the existing score exactly for every candidate with `micro_ce_z >= -3.95`. Worse candidates receive zero cross-encoder contribution.

The coefficient `2` remains an exact integer.

### M2 — Linear standardized evidence

```text
idf_cov
+ static_cos
+ 0.90*static_lead_cos
+ 0.85*pos_sqrt(static_res_maxsim)
+ 0.356*micro_ce_z
```

**3 parameters.** Tests whether the nonlinear cross-encoder transform contributes anything beyond its local slope.

### M3 — Bounded sigmoid fusion ★

```text
idf_cov
+ static_cos
+ 0.90*static_lead_cos
+ 0.85*pos_sqrt(static_res_maxsim)
+ 1.424*sigmoid(1.00*micro_ce_z)
```

**4 parameters.** My preferred robustness candidate. The cross-encoder has bounded influence, including on extreme standardized logits.

### M4 — Smooth softplus fusion

```text
idf_cov
+ static_cos
+ 0.90*static_lead_cos
+ 0.85*pos_sqrt(static_res_maxsim)
+ 0.712*softplus(1.00*micro_ce_z)
```

**4 parameters.** Smoothly suppresses very negative logits while allowing highly relevant candidates to receive further positive evidence. Unlike the incumbent, its CE response is convex.

### M5 — Passage-aware bounded cross-encoder ★

```text
idf_cov
+ static_cos
+ 0.70*static_best_pass_cos
+ 0.75*pos_sqrt(static_res_maxsim)
+ 0.40*max_pass_bm25
+ 1.424*sigmoid(micro_ce_z)
```

**4 parameters.** Combines lexical passage evidence, localized semantic verification, and bounded cross-encoder evidence.

This is my highest-priority exploratory MicroCross formula.

---

# 4. Exact PySR grammar fix

The current `grammar.py` contains several operators that warrant separate treatment.

| Operator | Existing definition | Monotonicity status |
|---|---|---|
| `root` | `sqrt(abs(x))` | Unsafe |
| `logp` | `log1p(abs(x))` | Unsafe |
| `pdiv` | `x/(1+abs(y))` | Unsafe for unrestricted inputs |
| `sat` | `x/(1+abs(x))` | Monotone, despite internal absolute value |
| `hsat` | `x/sqrt(1+x*x)` | Monotone |
| `lnorm` | `log1p(1/abs(x))` | Unsuitable for this evidence grammar |

Replacing `root` alone will leave other routes to non-monotone expressions.

## 4.1 Introduce a dedicated v2 monotone grammar

I recommend preserving existing operator definitions for historical equation reproducibility and defining a separate operator registry for the new search.

The following implementation uses opaque SymPy functions so that the monotone primitives survive parsing, printing, simplification, and numerical compilation.

```python
# grammar.py
import numpy as np
import sympy as sp


class pos_sqrt(sp.Function):
    nargs = 1


class pos_log1p(sp.Function):
    nargs = 1


class sigmoid(sp.Function):
    nargs = 1


class softplus(sp.Function):
    nargs = 1


MONOTONE_V2_OPERATORS: dict[str, Operator] = {
    "pos_sqrt": Operator(
        "pos_sqrt(x) = sqrt(max(zero(x), x))",
        pos_sqrt,
        1,
        2,
    ),
    "pos_log1p": Operator(
        "pos_log1p(x) = log1p(max(zero(x), x))",
        pos_log1p,
        1,
        2,
    ),
    "sigmoid": Operator(
        (
            "sigmoid(x) = x >= zero(x) ? "
            "inv(one(x) + exp(-x)) : "
            "exp(x) / (one(x) + exp(x))"
        ),
        sigmoid,
        1,
        4,
    ),
    "softplus": Operator(
        (
            "softplus(x) = x > zero(x) ? "
            "x + log1p(exp(-x)) : log1p(exp(x))"
        ),
        softplus,
        1,
        4,
    ),
}

_FUNCTIONS.update({
    name: (op.arity, op.to_sympy)
    for name, op in MONOTONE_V2_OPERATORS.items()
})

MONOTONE_NUMPY = {
    "pos_sqrt": lambda x: np.sqrt(np.maximum(0.0, x)),
    "pos_log1p": lambda x: np.log1p(np.maximum(0.0, x)),
    "sigmoid": lambda x: np.exp(-np.logaddexp(0.0, -x)),
    "softplus": lambda x: np.logaddexp(0.0, x),
}
```

Modify the existing `compile_equation` lambdification call:

```python
function: Any = sp.lambdify(
    arguments,
    expr,
    modules=[MONOTONE_NUMPY, "numpy"],
    cse=True,
)
```

The current complexity counter also needs a small adjustment because opaque functions otherwise count as one operation regardless of their implementation.

Insert this after computing `children` in `expression_complexity`:

```python
name = expr.func.__name__

if name in MONOTONE_V2_OPERATORS:
    return children + MONOTONE_V2_OPERATORS[name].complexity
```

The numerical definitions above avoid overflow for extreme finite logits. In particular, avoid implementing softplus as an unprotected `np.log1p(np.exp(x))`.

## 4.2 Restrict the actual PySR search space

Use the following operator settings in the PySR construction path:

```python
binary_operators = ["+", "*"]

unary_operators = [
    op.julia
    for op in MONOTONE_V2_OPERATORS.values()
]

extra_sympy_mappings = {
    name: op.to_sympy
    for name, op in MONOTONE_V2_OPERATORS.items()
}

complexity_of_operators = {
    "+": 1,
    "*": 1,
    **{
        name: op.complexity
        for name, op in MONOTONE_V2_OPERATORS.items()
    },
}
```

For this v2 search, exclude:

```text
root
logp
abs
Abs
pdiv
lnorm
-
/
^
```

Keep legacy parsing available for auditing the existing incumbents.

**Important:** this operator whitelist eliminates the original absolute-value reversal, but it cannot independently guarantee monotonicity of every evolved expression.

For example, all of these remain problematic under unrestricted multiplication or real-valued constants:

```text
static_cos * static_lead_cos
micro_ce_z * micro_ce_z
-0.5 * idf_cov
pos_sqrt(-1.0 * micro_ce_z)
```

## 4.3 Enforce a monotonicity certificate

For a genuine guarantee, apply a structural certificate to every candidate before admission and after polishing.

A minimal conservative verifier is:

```python
def certify_monotone(
    expr: sp.Expr,
    nonnegative_features: frozenset[str],
) -> bool:
    """Accept a conservative monotone expression subset."""

    def visit(node: sp.Expr) -> tuple[bool, bool, bool]:
        # Returns:
        # monotone, nonnegative, feature_dependent

        if node.is_Number:
            return (
                bool(node.is_finite and node.is_real),
                bool(node.is_nonnegative),
                False,
            )

        if node.is_Symbol:
            return True, str(node) in nonnegative_features, True

        parts = [visit(arg) for arg in node.args]

        if not all(ok for ok, _, _ in parts):
            return False, False, True

        dependent = any(dep for _, _, dep in parts)

        if node.is_Add:
            return (
                True,
                all(nn for _, nn, _ in parts),
                dependent,
            )

        if node.is_Mul:
            for i, (_, _, dep) in enumerate(parts):
                if dep and not all(
                    nn
                    for j, (_, nn, _) in enumerate(parts)
                    if i != j
                ):
                    return False, False, dependent

            return (
                True,
                all(nn for _, nn, _ in parts),
                dependent,
            )

        if node.func in (
            pos_sqrt,
            pos_log1p,
            sigmoid,
            softplus,
        ):
            return True, True, dependent

        if node.func == sp.log and parts[0][1]:
            if node.args[0].is_positive is True:
                return True, False, dependent

        if node.is_Pow:
            base, exponent = node.args
            if (
                parts[0][1]
                and exponent.is_number
                and exponent.is_positive
            ):
                return True, True, dependent

        return False, False, dependent

    return visit(expr)[0]
```

Use an explicit whitelist of nonnegative features:

```python
NONNEGATIVE_V2 = frozenset({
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
})
```

Run the certificate on expressions with numerical constants substituted, including the final polished result. Also reject nonfinite numerical evaluations.

This deliberately conservative rule may reject some mathematically valid expressions. Its advantage is that every accepted expression in this subset has a straightforward monotonicity argument.

For guaranteed monotonicity **during generation**, the same structural rules must be enforced in Julia's candidate generation or custom objective. A Python-side filter guarantees that unsafe candidates cannot be selected, while permitting PySR to generate and subsequently discard them.

I have not inspected the search worker or configuration implementation because they fall outside the supplied file whitelist. The grammar changes are proposed integration code and have not been executed.

---

# 5. Source-dev comparison protocol

The existing equation artifacts confirm that all three incumbents used `dev_pools="union"`. Preserve that setting for direct comparison.

The inspected pipeline already splits each source dev set into disjoint polishing and selection halves. Keep that separation.

### Recommended experiment matrix

| Experiment | Purpose |
|---|---|
| Existing frozen equations | Historical reference |
| L1, N1, M1 at initial values | Isolate structural repairs |
| All 15 candidates at initial values | Measure architectural effects |
| All 15 candidates polished | Measure calibration effects |
| Monotone PySR search | Discover additional structures |
| Monotone PySR with proposed seeds | Test LLM-guided search |

### Selection rules

1. Polish constants on the polishing half only.
2. Use identical candidate sets for every comparison, particularly MicroCross.
3. Evaluate all finalists on the untouched source selection half.
4. Report macro nDCG@10, per-domain changes, worst-domain change, and expression complexity.
5. Prefer the simpler monotone formula when performance differences fall inside the configured selection tolerance.
6. Freeze before inspecting any target results.

I would also record these source-only diagnostics:

```text
fraction(static_lead_cos < 0)
fraction(micro_ce_z < -3.95)
fraction(static_res_maxsim > 0)
fraction(0 < static_res_maxsim < 0.01)
fraction(query_gate > 0.5)
correlation(static_lead_cos, static_best_pass_cos)
correlation(static_best_pass_cos, static_max_win_cos)
```

These distinguish genuine operational defects from mathematical defects that may be rare in the actual candidate distribution.

### Implementation caveat for the current parser

`grammar.py` treats distinct floating-point literals as tunable constants and exact integers as fixed constants. Repeated equal floating-point values can therefore become tied unintentionally.

For the JSON below, use named parameter symbols and pass them explicitly through `compile_equation(..., parameters=...)`. Extend the parser to recognize those names, or substitute them using an AST-aware adapter. Do not rely on replacing all occurrences of identical float literals.

The JSON is a candidate manifest for that adapter. It is not an existing BM26 configuration schema.

---

# 6. Final candidate manifest

My priority order for the first comparison is **L2, N3, M3, M5**, with **N1 and M1 mandatory as surgical controls**.

All 15 templates below have at most four free parameters. Bounds are inclusive, and all fixed integer literals remain exact. The initial values are architectural proposals, with no performance claims until source-dev evaluation.

```json
{
  "schema": "bm26_v2_monotone_candidates_v1",
  "evaluation": {
    "dev_pools": "union",
    "polish_scope": "source_dev_polishing_half",
    "selection_scope": "source_dev_selection_half",
    "max_free_constants": 4,
    "require_coordinatewise_monotonicity": true,
    "require_finite_scores": true,
    "identical_candidate_pools": true
  },
  "operators": {
    "pos_sqrt": "sqrt(max(0,x))",
    "sigmoid": "1/(1+exp(-x))",
    "softplus": "logaddexp(0,x)",
    "log1p": "log(1+x)"
  },
  "tracks": {
    "bm26_lexical_v2": [
      {
        "id": "L1",
        "name": "calibrated_incumbent",
        "formula": "a*char4_residual + pos_sqrt(bm25_norm + b*early_ev*idf_cov)",
        "params": {
          "a": {"init": 0.70, "bounds": [0.0, 1.5]},
          "b": {"init": 1.00, "bounds": [0.1, 3.0]}
        }
      },
      {
        "id": "L2",
        "name": "passage_aware_lexical",
        "formula": "a*char4_residual + pos_sqrt(bm25_norm + b*early_ev*idf_cov) + c*max_pass_bm25",
        "params": {
          "a": {"init": 0.65, "bounds": [0.0, 1.5]},
          "b": {"init": 1.00, "bounds": [0.1, 3.0]},
          "c": {"init": 0.55, "bounds": [0.0, 2.0]}
        }
      },
      {
        "id": "L3",
        "name": "field_aware_passage",
        "formula": "a*char4_residual + pos_sqrt(bm25_norm + b*bm25f_norm + c*early_ev*idf_cov) + d*max_pass_bm25",
        "params": {
          "a": {"init": 0.55, "bounds": [0.0, 1.5]},
          "b": {"init": 0.50, "bounds": [0.0, 2.0]},
          "c": {"init": 0.85, "bounds": [0.1, 3.0]},
          "d": {"init": 0.45, "bounds": [0.0, 2.0]}
        }
      },
      {
        "id": "L4",
        "name": "query_adaptive_likelihood",
        "formula": "a*char4_residual + pos_sqrt(bm25_norm + early_ev*idf_cov) + b*max_pass_bm25 + c*query_gate*sigmoid(ql_norm)",
        "params": {
          "a": {"init": 0.60, "bounds": [0.0, 1.5]},
          "b": {"init": 0.45, "bounds": [0.0, 2.0]},
          "c": {"init": 0.80, "bounds": [0.0, 3.0]}
        }
      },
      {
        "id": "L5",
        "name": "coverage_and_proximity",
        "formula": "a*char4_residual + pos_sqrt(bm25_norm + b*early_ev) + c*idf_cov + d*ordered_prox",
        "params": {
          "a": {"init": 0.45, "bounds": [0.0, 1.0]},
          "b": {"init": 0.70, "bounds": [0.1, 3.0]},
          "c": {"init": 0.45, "bounds": [0.0, 2.0]},
          "d": {"init": 0.25, "bounds": [0.0, 1.5]}
        }
      }
    ],
    "bm26_nanohybrid_v2": [
      {
        "id": "N1",
        "name": "surgical_lead_repair",
        "formula": "idf_cov + static_cos + a*pos_sqrt(static_res_maxsim) + log1p(early_ev) + b*pos_sqrt(static_lead_cos)",
        "params": {
          "a": {"init": 1.00, "bounds": [0.0, 2.0]},
          "b": {"init": 1.00, "bounds": [0.0, 2.0]}
        }
      },
      {
        "id": "N2",
        "name": "signed_lead_evidence",
        "formula": "idf_cov + a*static_cos + b*static_lead_cos + c*pos_sqrt(static_res_maxsim) + log1p(early_ev)",
        "params": {
          "a": {"init": 1.00, "bounds": [0.0, 2.5]},
          "b": {"init": 0.85, "bounds": [0.0, 2.5]},
          "c": {"init": 0.80, "bounds": [0.0, 2.0]}
        }
      },
      {
        "id": "N3",
        "name": "lexically_anchored_semantics",
        "formula": "idf_cov + a*static_cos + b*static_best_pass_cos + c*pos_sqrt(static_res_maxsim) + log1p(early_ev) + d*max_pass_bm25",
        "params": {
          "a": {"init": 1.00, "bounds": [0.0, 2.5]},
          "b": {"init": 0.80, "bounds": [0.0, 2.5]},
          "c": {"init": 0.80, "bounds": [0.0, 2.0]},
          "d": {"init": 0.45, "bounds": [0.0, 2.0]}
        }
      },
      {
        "id": "N4",
        "name": "maximum_window_linear_residual",
        "formula": "idf_cov + a*static_cos + b*static_max_win_cos + c*static_res_maxsim + log1p(early_ev) + d*max_pass_bm25",
        "params": {
          "a": {"init": 0.90, "bounds": [0.0, 2.5]},
          "b": {"init": 0.75, "bounds": [0.0, 2.0]},
          "c": {"init": 1.00, "bounds": [0.0, 1.0]},
          "d": {"init": 0.35, "bounds": [0.0, 2.0]}
        }
      },
      {
        "id": "N5",
        "name": "smooth_residual_dual_passage",
        "formula": "idf_cov + static_cos + a*static_lead_cos + b*static_best_pass_cos + c*pos_sqrt(static_res_maxsim + d) + log1p(early_ev)",
        "params": {
          "a": {"init": 0.45, "bounds": [0.0, 2.0]},
          "b": {"init": 0.55, "bounds": [0.0, 2.0]},
          "c": {"init": 0.90, "bounds": [0.0, 2.0]},
          "d": {"init": 0.04, "bounds": [0.01, 0.25]}
        }
      }
    ],
    "bm26_microcross_v2": [
      {
        "id": "M1",
        "name": "surgical_cross_encoder_repair",
        "formula": "idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(2*micro_ce_z + a)",
        "params": {
          "a": {"init": 7.90, "bounds": [2.0, 16.0]}
        }
      },
      {
        "id": "M2",
        "name": "linear_standardized_cross_encoder",
        "formula": "idf_cov + static_cos + a*static_lead_cos + b*pos_sqrt(static_res_maxsim) + c*micro_ce_z",
        "params": {
          "a": {"init": 0.90, "bounds": [0.0, 2.5]},
          "b": {"init": 0.85, "bounds": [0.0, 2.0]},
          "c": {"init": 0.356, "bounds": [0.02, 1.5]}
        }
      },
      {
        "id": "M3",
        "name": "bounded_sigmoid_cross_encoder",
        "formula": "idf_cov + static_cos + a*static_lead_cos + b*pos_sqrt(static_res_maxsim) + c*sigmoid(d*micro_ce_z)",
        "params": {
          "a": {"init": 0.90, "bounds": [0.0, 2.5]},
          "b": {"init": 0.85, "bounds": [0.0, 2.0]},
          "c": {"init": 1.424, "bounds": [0.1, 4.0]},
          "d": {"init": 1.00, "bounds": [0.25, 3.0]}
        }
      },
      {
        "id": "M4",
        "name": "smooth_softplus_cross_encoder",
        "formula": "idf_cov + static_cos + a*static_lead_cos + b*pos_sqrt(static_res_maxsim) + c*softplus(d*micro_ce_z)",
        "params": {
          "a": {"init": 0.90, "bounds": [0.0, 2.5]},
          "b": {"init": 0.85, "bounds": [0.0, 2.0]},
          "c": {"init": 0.712, "bounds": [0.05, 2.0]},
          "d": {"init": 1.00, "bounds": [0.25, 3.0]}
        }
      },
      {
        "id": "M5",
        "name": "passage_aware_bounded_cross_encoder",
        "formula": "idf_cov + static_cos + a*static_best_pass_cos + b*pos_sqrt(static_res_maxsim) + c*max_pass_bm25 + d*sigmoid(micro_ce_z)",
        "params": {
          "a": {"init": 0.70, "bounds": [0.0, 2.5]},
          "b": {"init": 0.75, "bounds": [0.0, 2.0]},
          "c": {"init": 0.40, "bounds": [0.0, 2.0]},
          "d": {"init": 1.424, "bounds": [0.1, 4.0]}
        }
      }
    ]
  }
}
```