"""Pruning certificates, safe bounds, and cross-language golden vectors."""

import itertools
import math
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bm26.certificate import DL_GRID, IDF_GRID, MEAN_TF_GRID, TF_GRID, certify_term_equation
from bm26.config import CORE_FEATURES, POS_FEATURES
from bm26.export import LANGUAGES, Language, export_all, export_kernel, render_expression
from bm26.grammar import compile_equation, parse_equation

STAR = "idf * tf / (tf + 1.2 * (0.25 + 0.75 * dl_ratio) * (1 + 0.5 * burst))"
CERTIFIABLE = [
    STAR,
    "idf * logp(tf * lnorm(dl_ratio))",
    "idf * hsat(pdiv(tf, 0.7 * dl_ratio))",
    "root(idf) * root(tf) + 2.5e-05 * idf",
    "idf * (1 + 1.5 * (tf - 1) / (tf - 1 + 0.7 * exp(burst) * dl_ratio ** 0.5))",
]

# ------------------------------------------------------------------------- certificates


def test_bm26_star_certificate_is_proven() -> None:
    certificate = certify_term_equation(STAR, CORE_FEATURES)
    assert certificate.certified
    assert certificate.proven
    assert certificate.global_upper_bound == "idf"
    assert "tf_max" in certificate.block_upper_bound
    assert "dl_ratio_min" in certificate.block_upper_bound
    assert not certificate.requires_positions
    assert certificate.extra_bytes_per_posting == 0


@pytest.mark.parametrize(
    ("text", "bound"),
    [
        ("2.2 * idf * tf / (tf + 0.3 + 0.9 * dl_ratio) + 0.5 * idf", "2.7*idf"),
        ("idf * hsat(tf)", "idf"),
        ("idf * logp(tf)", None),
        ("idf * root(tf)", None),
    ],
)
def test_global_bounds(text: str, bound: str | None) -> None:
    certificate = certify_term_equation(text, CORE_FEATURES)
    assert certificate.proven
    assert certificate.global_upper_bound == bound


@pytest.mark.parametrize(
    ("text", "violated"),
    [
        ("idf * (tf - dl_ratio)", "nonnegative"),
        ("idf / tf", "tf_monotone"),
        ("idf * tf * dl_ratio", "length_antitone"),
    ],
)
def test_violations_are_refuted_and_not_exportable(text: str, violated: str) -> None:
    certificate = certify_term_equation(text, CORE_FEATURES)
    assert certificate.evidence[violated] == "refuted"
    assert not certificate.certified
    assert certificate.global_upper_bound is None
    with pytest.raises(ValueError, match="uncertified"):
        export_kernel(certificate, "python")
    with pytest.raises(ValueError, match="uncertified"):
        certificate.block_bound(tf_max=1.0, dl_ratio_min=1.0, idf=1.0)


def test_unproven_equations_are_labelled_as_numeric_evidence() -> None:
    # Increasing for tf >= 1, but not visibly so from the signs of the derivative's terms.
    certificate = certify_term_equation("idf * (tf * tf - 1.9 * tf + 1.0)", CORE_FEATURES)
    assert certificate.certified
    assert certificate.evidence["tf_monotone"] in {"symbolic", "numeric_grid"}
    wavy = certify_term_equation("idf * (tf + 0.2 * logp(tf - 2.0 * dl_ratio))", CORE_FEATURES)
    assert not wavy.proven


def test_positional_certificate_accounts_for_its_storage() -> None:
    certificate = certify_term_equation("idf * sat(0.3 * tf + 0.7 * tf_pos)", POS_FEATURES)
    assert certificate.proven
    assert certificate.requires_positions
    assert certificate.extra_bytes_per_posting == 1
    with pytest.raises(ValueError, match="BM26-Core inputs only"):
        export_kernel(certificate, "rust")


@pytest.mark.parametrize("text", CERTIFIABLE)
def test_block_bounds_dominate_every_posting(text: str) -> None:
    certificate = certify_term_equation(text, CORE_FEATURES)
    assert certificate.certified
    equation = compile_equation(certificate.to_sympy(), CORE_FEATURES)
    rng = np.random.default_rng(3)
    for _ in range(40):
        tf = rng.geometric(0.2, size=64).astype(np.float64)
        dl_ratio = rng.lognormal(0.0, 0.8, size=64)
        idf, burst = float(rng.uniform(0.1, 12)), float(rng.uniform(0, 3))
        scores = equation(tf, idf, dl_ratio, burst)
        bound = certificate.block_bound(
            tf_max=float(tf.max()), dl_ratio_min=float(dl_ratio.min()), idf=idf, burst=burst
        )
        assert scores.max() <= bound


# ------------------------------------------------------------------------------- export


def golden_inputs() -> list[tuple[float, float, float, float]]:
    return [
        (float(tf), float(idf), float(dl), math.log(mean_tf))
        for tf, idf, dl, mean_tf in itertools.product(
            TF_GRID[::3], IDF_GRID[::3], DL_GRID[::3], MEAN_TF_GRID
        )
    ]


# The kernels use nothing but arithmetic and named functions, so Python can evaluate the
# C, Java, and Rust expressions once those names are bound.
_BINDINGS: dict[Language, dict[str, object]] = {
    "python": {"abs": abs, **{n: getattr(math, n) for n in ("log", "log1p", "sqrt", "exp")}},
    "c": {"fabs": abs, **{n: getattr(math, n) for n in ("log", "log1p", "sqrt", "exp", "pow")}},
    "java": {
        "Math": SimpleNamespace(
            log=math.log, log1p=math.log1p, sqrt=math.sqrt, exp=math.exp, abs=abs, pow=math.pow
        )
    },
    "rust": {
        "f64": SimpleNamespace(
            ln=math.log, ln_1p=math.log1p, sqrt=math.sqrt, exp=math.exp, abs=abs, powf=math.pow
        )
    },
}


@pytest.mark.parametrize("text", CERTIFIABLE)
@pytest.mark.parametrize("language", LANGUAGES)
def test_kernels_reproduce_golden_vectors(text: str, language: Language) -> None:
    certificate = certify_term_equation(text, CORE_FEATURES)
    kernel = render_expression(certificate.to_sympy(), language)
    assert kernel in export_kernel(certificate, language)
    code = kernel.replace("f64::", "f64.")
    expected = compile_equation(certificate.to_sympy(), CORE_FEATURES)
    for row in golden_inputs():
        names = {**_BINDINGS[language], **dict(zip(CORE_FEATURES, row, strict=True))}
        assert eval(code, {"pow": math.pow, **names}) == pytest.approx(  # noqa: S307
            float(expected(*row)), rel=1e-12
        )


def test_every_rust_literal_is_a_float() -> None:
    for text in CERTIFIABLE:
        kernel = render_expression(parse_equation(text, CORE_FEATURES), "rust")
        stripped = re.sub(r"f64::\w+", "", kernel)
        assert not re.search(r"(?<![\w.\-])\d+(?![\w.])", stripped)


def test_python_export_scores_from_collection_statistics() -> None:
    source = export_kernel(certify_term_equation(STAR, CORE_FEATURES), "python")
    namespace: dict[str, object] = {}
    exec(source, namespace)  # noqa: S102
    score = namespace["bm26"]
    assert callable(score)
    idf, burst = math.log(1001 / 10.5), math.log(3.0)
    expected = idf * 4 / (4 + 1.2 * (0.25 + 0.75 * 1.5) * (1 + 0.5 * burst))
    arguments = {"df": 10, "ctf": 30, "dl": 150, "avgdl": 100, "n_docs": 1000}
    assert score(4, **arguments) == pytest.approx(expected)
    assert score(0, **arguments) == 0.0


def test_exports_are_complete_sources() -> None:
    sources = export_all(certify_term_equation(STAR, CORE_FEATURES), name="bm26x")
    assert set(sources) == set(LANGUAGES)
    for source in sources.values():
        assert not re.search(r"@[A-Z]+@", source)
        assert source.count("{") == source.count("}")
        assert source.count("(") == source.count(")")
    assert 'xCreateFunction(fts5, "bm26x"' in sources["c"]
    assert "extends Similarity" in sources["java"]
    assert "pub fn bm26x_term" in sources["rust"]
    with pytest.raises(ValueError, match="function name"):
        export_kernel(certify_term_equation(STAR, CORE_FEATURES), "c", name="a; b")


def _native_program(language: Language, directory: Path) -> tuple[list[str], list[str]]:
    """Write a program that prints the kernel at every golden input; return (build, run)."""
    certificate = certify_term_equation(STAR, CORE_FEATURES)
    calls = [", ".join(repr(value) for value in row) for row in golden_inputs()]
    source = export_kernel(certificate, language)
    binary = directory / "kernel"
    if language == "c":
        body = "".join(f'printf("%.17g\\n", bm26_term({c}));' for c in calls)
        text = f"#define BM26_KERNEL_ONLY\n#include <stdio.h>\n{source}\nint main(void){{{body}}}"
        path = directory / "kernel.c"
        build, run = ["cc", str(path), "-o", str(binary), "-lm"], [str(binary)]
    elif language == "rust":
        body = "".join(f'println!("{{:e}}", bm26_term({c}));' for c in calls)
        text = f"{source}\nfn main() {{{body}}}"
        path = directory / "kernel.rs"
        build, run = ["rustc", str(path), "-o", str(binary)], [str(binary)]
    else:
        kernel = render_expression(certificate.to_sympy(), "java")
        arguments = ", ".join(f"double {name}" for name in CORE_FEATURES)
        body = "".join(f"System.out.println(term({c}));" for c in calls)
        text = (
            f"class Kernel {{ static double term({arguments}) {{ return {kernel}; }}"
            f" public static void main(String[] args) {{{body}}} }}"
        )
        path = directory / "Kernel.java"
        build, run = ["javac", str(path)], ["java", "-cp", str(directory), "Kernel"]
    path.write_text(text)
    return build, run


@pytest.mark.skipif(
    os.environ.get("BM26_COMPILE_TESTS") != "1",
    reason="set BM26_COMPILE_TESTS=1 to build kernels with cc, rustc, and javac",
)
@pytest.mark.parametrize("language", ["c", "rust", "java"])
def test_compiled_kernels_reproduce_golden_vectors(language: Language, tmp_path: Path) -> None:
    build, run = _native_program(language, tmp_path)
    subprocess.run(build, check=True)  # noqa: S603
    output = subprocess.run(run, check=True, capture_output=True, text=True).stdout  # noqa: S603
    expected = compile_equation(parse_equation(STAR, CORE_FEATURES), CORE_FEATURES)
    values = [float(expected(*row)) for row in golden_inputs()]
    assert [float(line) for line in output.split()] == pytest.approx(values, rel=1e-12)
