"""Portable source code for certified BM26-Core equations.

Every kernel computes one term's contribution from tf, idf = ln((N + 1) / (df + 0.5)),
dl_ratio = dl / avgdl, and burst = ln(ctf / df). A document's score is the sum over
matching query terms.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass
from typing import Literal

import sympy as sp

from bm26.certificate import WANDCertificate
from bm26.config import CORE_FEATURES

Language = Literal["python", "java", "c", "rust"]
LANGUAGES: tuple[Language, ...] = ("python", "java", "c", "rust")
FILE_NAMES: dict[Language, str] = {
    "python": "bm26.py",
    "java": "BM26Similarity.java",
    "c": "bm26_fts5.c",
    "rust": "bm26.rs",
}


@dataclass(frozen=True, slots=True)
class _Dialect:
    """How a language spells the mathematical functions that the grammar produces."""

    log: str
    log1p: str
    sqrt: str
    exp: str
    absolute: str
    power: str


_DIALECTS: dict[Language, _Dialect] = {
    "python": _Dialect("log", "log1p", "sqrt", "exp", "abs", "pow"),
    "java": _Dialect("Math.log", "Math.log1p", "Math.sqrt", "Math.exp", "Math.abs", "Math.pow"),
    "c": _Dialect("log", "log1p", "sqrt", "exp", "fabs", "pow"),
    "rust": _Dialect("f64::ln", "f64::ln_1p", "f64::sqrt", "f64::exp", "f64::abs", "f64::powf"),
}


def _literal(value: float) -> str:
    """Print a double exactly, always with a decimal point (Rust requires one)."""
    text = repr(value)
    return text if "." in text else text.replace("e", ".0e")


def render_expression(expr: sp.Expr, language: Language) -> str:
    """Print an expression in double arithmetic, with explicit parentheses."""
    dialect = _DIALECTS[language]

    def product(factors: list[sp.Expr]) -> str:
        return " * ".join(render(f) for f in factors) if factors else "1.0"

    def render(node: sp.Expr) -> str:
        if node.is_Symbol:
            return str(node.name)
        if node.is_Number:
            text = _literal(float(node))
            return f"({text})" if text.startswith("-") else text
        if node.is_Add:
            return "(" + " + ".join(render(arg) for arg in node.args) + ")"
        if node.is_Mul:
            above: list[sp.Expr] = []
            below: list[sp.Expr] = []
            for arg in node.args:
                inverted = arg.is_Pow and arg.exp.is_number and arg.exp.is_negative
                (below if inverted else above).append(1 / arg if inverted else arg)
            if not below:
                return f"({product(above)})"
            # A single factor brings its own parentheses.
            divisor = render(below[0]) if len(below) == 1 else f"({product(below)})"
            return f"({product(above)} / {divisor})"
        if node.is_Pow:
            base, exponent = node.args
            if exponent.is_number and exponent.is_negative:
                return f"(1.0 / {render(1 / node)})"
            if exponent == sp.Rational(1, 2):
                return f"{dialect.sqrt}({render(base)})"
            if exponent == 2:
                return f"({render(base)} * {render(base)})"
            return f"{dialect.power}({render(base)}, {render(exponent)})"
        if isinstance(node, sp.log):
            shifted = node.args[0] - 1
            # log(1 + x) with an exact 1 stays accurate for small x.
            if node.args[0].is_Add and sp.Integer(1) in node.args[0].args:
                return f"{dialect.log1p}({render(shifted)})"
            return f"{dialect.log}({render(node.args[0])})"
        if isinstance(node, sp.exp):
            return f"{dialect.exp}({render(node.args[0])})"
        if isinstance(node, sp.Abs):
            return f"{dialect.absolute}({render(node.args[0])})"
        msg = f"Cannot export the function {node.func.__name__}."
        raise ValueError(msg)

    text = render(expr)
    return text[1:-1] if expr.is_Add or expr.is_Mul else text


_PYTHON = '''"""@NAME@: @EQUATION@"""

from math import exp, log, log1p, sqrt


def @FUNCTION@(tf: float, df: int, ctf: int, dl: float, avgdl: float, n_docs: int) -> float:
    """Score one query term in one document; sum over the matching query terms."""
    if tf <= 0:
        return 0.0
    idf = log((n_docs + 1) / (df + 0.5))
    burst = log(ctf / df)
    dl_ratio = dl / avgdl
    return @FUNCTION@_term(tf, idf, dl_ratio, burst)


def @FUNCTION@_term(tf: float, idf: float, dl_ratio: float, burst: float) -> float:
    """Evaluate the scoring kernel."""
    return @KERNEL@
'''

_JAVA = """// @NAME@: @EQUATION@
// Lucene 9/10 Similarity. Index with this similarity, or with BM25Similarity, whose
// norms are encoded identically (byte4 of the field length).
import org.apache.lucene.index.FieldInvertState;
import org.apache.lucene.search.CollectionStatistics;
import org.apache.lucene.search.TermStatistics;
import org.apache.lucene.search.similarities.Similarity;
import org.apache.lucene.util.SmallFloat;

public final class BM26Similarity extends Similarity {

  /** Scoring kernel for one term. */
  public static double term(double tf, double idf, double dl_ratio, double burst) {
    return @KERNEL@;
  }

  @Override
  public long computeNorm(FieldInvertState state) {
    return SmallFloat.intToByte4(state.getLength() - state.getNumOverlap());
  }

  @Override
  public SimScorer scorer(
      float boost, CollectionStatistics collection, TermStatistics... terms) {
    if (boost < 0f) {
      throw new IllegalArgumentException("BM26 needs a nonnegative boost");
    }
    // A phrase is scored as one pseudo-term: summed IDF, and its least bursty term.
    double idfSum = 0.0;
    double minBurst = Double.POSITIVE_INFINITY;
    for (TermStatistics term : terms) {
      idfSum += Math.log((collection.docCount() + 1.0) / (term.docFreq() + 0.5));
      minBurst =
          Math.min(minBurst, Math.log((double) term.totalTermFreq() / term.docFreq()));
    }
    final double idf = idfSum;
    final double burst = terms.length == 0 ? 0.0 : minBurst;
    final double avgdl = (double) collection.sumTotalTermFreq() / collection.docCount();
    final double[] ratios = new double[256];
    for (int i = 0; i < 256; i++) {
      ratios[i] = SmallFloat.byte4ToInt((byte) i) / avgdl;
    }
    return new SimScorer() {
      @Override
      public float score(float freq, long norm) {
        return (float) (boost * term(freq, idf, ratios[((byte) norm) & 0xFF], burst));
      }
    };
  }
}
"""

_C = """/* @NAME@: @EQUATION@
 *
 * SQLite FTS5 auxiliary function, as a loadable extension:
 *   cc -O2 -fPIC -shared bm26_fts5.c -o bm26_fts5.so -lm    (macOS: -dynamiclib)
 *   SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY @FUNCTION@(docs), rowid LIMIT 10;
 * Scores are negated, like those of the built-in bm25(), so that ascending is best first.
 */
#include <math.h>

double @FUNCTION@_term(double tf, double idf, double dl_ratio, double burst) {
  return @KERNEL@;
}

#ifndef BM26_KERNEL_ONLY
#include <sqlite3ext.h>
#include <string.h>
SQLITE_EXTENSION_INIT1

/* Collection statistics, computed once per query and cached in the cursor. */
typedef struct {
  double avgdl;
  int n_phrases;
  double *idf;   /* n_phrases values */
  double *burst; /* n_phrases values */
  double *tf;    /* n_phrases values, reused for every row */
} Bm26Stats;

typedef struct {
  sqlite3_int64 df;
  sqlite3_int64 ctf;
} Bm26Count;

static int bm26_count(const Fts5ExtensionApi *api, Fts5Context *fts, void *user) {
  Bm26Count *count = (Bm26Count *)user;
  int n = 0;
  int rc = api->xInstCount(fts, &n);
  count->df += 1;
  count->ctf += n;
  return rc;
}

static int bm26_stats(const Fts5ExtensionApi *api, Fts5Context *fts, Bm26Stats **out) {
  Bm26Stats *stats = (Bm26Stats *)api->xGetAuxdata(fts, 0);
  int rc = SQLITE_OK;
  if (stats == 0) {
    int n = api->xPhraseCount(fts);
    sqlite3_int64 rows = 0, tokens = 0;
    sqlite3_uint64 size = sizeof(Bm26Stats) + 3 * (sqlite3_uint64)n * sizeof(double);
    stats = (Bm26Stats *)sqlite3_malloc64(size);
    if (stats == 0) return SQLITE_NOMEM;
    memset(stats, 0, (size_t)size);
    stats->n_phrases = n;
    stats->idf = (double *)&stats[1];
    stats->burst = stats->idf + n;
    stats->tf = stats->burst + n;
    rc = api->xRowCount(fts, &rows);
    if (rc == SQLITE_OK) rc = api->xColumnTotalSize(fts, -1, &tokens);
    stats->avgdl = rows > 0 && tokens > 0 ? (double)tokens / (double)rows : 1.0;
    for (int i = 0; rc == SQLITE_OK && i < n; i++) {
      Bm26Count count = {0, 0};
      rc = api->xQueryPhrase(fts, i, &count, bm26_count);
      if (rc == SQLITE_OK && count.df > 0) {
        stats->idf[i] = log((rows + 1.0) / (count.df + 0.5));
        stats->burst[i] = log((double)count.ctf / (double)count.df);
      }
    }
    if (rc != SQLITE_OK) {
      sqlite3_free(stats);
      return rc;
    }
    /* On failure, FTS5 has already released stats. */
    rc = api->xSetAuxdata(fts, stats, sqlite3_free);
    if (rc != SQLITE_OK) return rc;
  }
  *out = stats;
  return SQLITE_OK;
}

static void bm26_function(const Fts5ExtensionApi *api, Fts5Context *fts,
                          sqlite3_context *ctx, int argc, sqlite3_value **argv) {
  Bm26Stats *stats = 0;
  int n_hits = 0, dl = 0;
  double score = 0.0;
  int rc = bm26_stats(api, fts, &stats);
  (void)argc;
  (void)argv;
  if (rc == SQLITE_OK) {
    memset(stats->tf, 0, sizeof(double) * (size_t)stats->n_phrases);
    rc = api->xInstCount(fts, &n_hits);
  }
  for (int i = 0; rc == SQLITE_OK && i < n_hits; i++) {
    int phrase, column, offset;
    rc = api->xInst(fts, i, &phrase, &column, &offset);
    if (rc == SQLITE_OK) stats->tf[phrase] += 1.0;
  }
  if (rc == SQLITE_OK) rc = api->xColumnSize(fts, -1, &dl);
  if (rc != SQLITE_OK) {
    sqlite3_result_error_code(ctx, rc);
    return;
  }
  for (int i = 0; i < stats->n_phrases; i++) {
    if (stats->tf[i] > 0.0) {
      score += @FUNCTION@_term(stats->tf[i], stats->idf[i], dl / stats->avgdl, stats->burst[i]);
    }
  }
  sqlite3_result_double(ctx, -score);
}

#ifdef _WIN32
__declspec(dllexport)
#endif
int sqlite3_extension_init(sqlite3 *db, char **error, const sqlite3_api_routines *routines) {
  fts5_api *fts5 = 0;
  sqlite3_stmt *stmt = 0;
  int rc;
  SQLITE_EXTENSION_INIT2(routines);
  (void)error;
  rc = sqlite3_prepare_v2(db, "SELECT fts5(?1)", -1, &stmt, 0);
  if (rc != SQLITE_OK) return rc;
  sqlite3_bind_pointer(stmt, 1, (void *)&fts5, "fts5_api_ptr", 0);
  sqlite3_step(stmt);
  rc = sqlite3_finalize(stmt);
  if (rc != SQLITE_OK) return rc;
  if (fts5 == 0) return SQLITE_ERROR;
  return fts5->xCreateFunction(fts5, "@FUNCTION@", 0, bm26_function, 0);
}
#endif
"""

_RUST = """//! @NAME@: @EQUATION@
//!
//! Scoring kernel for a custom Tantivy `Weight`/`Scorer`. Build one `Bm26TermScorer` per
//! query term, passing `FieldNormReader::id_to_fieldnorm` as `id_to_fieldnorm`.

/// Contribution of one term to a document's score.
#[inline(always)]
pub fn @FUNCTION@_term(tf: f64, idf: f64, dl_ratio: f64, burst: f64) -> f64 {
    @KERNEL@
}

/// Per-term statistics with document lengths precomputed for all 256 field-norm IDs.
pub struct Bm26TermScorer {
    idf: f64,
    burst: f64,
    dl_ratio: [f64; 256],
}

impl Bm26TermScorer {
    /// `total_term_freq` is the number of occurrences of the term in the whole collection.
    pub fn new(
        doc_freq: u64,
        total_term_freq: u64,
        num_docs: u64,
        average_fieldnorm: f64,
        id_to_fieldnorm: impl Fn(u8) -> u32,
    ) -> Self {
        let mut dl_ratio = [0.0; 256];
        for id in 0..=255u8 {
            dl_ratio[id as usize] = f64::from(id_to_fieldnorm(id)) / average_fieldnorm;
        }
        Self {
            idf: f64::ln((num_docs as f64 + 1.0) / (doc_freq as f64 + 0.5)),
            burst: f64::ln(total_term_freq as f64 / doc_freq as f64),
            dl_ratio,
        }
    }

    /// Scores one posting. It is also a block's upper bound when given the block's largest
    /// `term_freq` and the ID of its shortest field length.
    #[inline(always)]
    pub fn score(&self, fieldnorm_id: u8, term_freq: u32) -> f32 {
        let dl_ratio = self.dl_ratio[fieldnorm_id as usize];
        @FUNCTION@_term(f64::from(term_freq), self.idf, dl_ratio, self.burst) as f32
    }
}
"""

_TEMPLATES: dict[Language, str] = {"python": _PYTHON, "java": _JAVA, "c": _C, "rust": _RUST}


def _unused_parameters_marked(source: str, kernel: str, language: Language) -> str:
    """Silence unused-parameter warnings where the language has them by default."""
    if language != "rust":
        return source
    unused = [name for name in CORE_FEATURES if not re.search(rf"\b{name}\b", kernel)]
    if not unused:
        return source
    marker = f"let _ = ({', '.join(unused)},);\n    "
    return source.replace(f"    {kernel}\n", f"    {marker}{kernel}\n", 1)


def export_kernel(certificate: WANDCertificate, language: Language, *, name: str = "bm26") -> str:
    """Generate source code for a certified equation that uses only BM26-Core inputs."""
    if not certificate.certified:
        msg = f"Refusing to export an uncertified equation: {certificate.expression}"
        raise ValueError(msg)
    expr = certificate.to_sympy()
    extra = sorted({str(s) for s in expr.free_symbols} - set(CORE_FEATURES))
    if extra:
        msg = f"Portable kernels support BM26-Core inputs only, but the equation uses {extra}."
        raise ValueError(msg)
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", name) or keyword.iskeyword(name):
        msg = f"{name!r} is not a valid function name."
        raise ValueError(msg)
    kernel = render_expression(expr, language)
    source = _TEMPLATES[language]
    for key, value in {
        "NAME": name.upper(),
        "FUNCTION": name,
        "EQUATION": certificate.expression,
        "KERNEL": kernel,
    }.items():
        source = source.replace(f"@{key}@", value)
    return _unused_parameters_marked(source, kernel, language)


def export_all(certificate: WANDCertificate, *, name: str = "bm26") -> dict[Language, str]:
    """Generate the kernel in every supported language."""
    return {language: export_kernel(certificate, language, name=name) for language in LANGUAGES}
