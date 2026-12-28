# BM26

BM26 distills a neural reranker (Qwen3-Reranker-4B) into **one-line lexical ranking equations**
with symbolic regression, and tests them zero-shot on BEIR collections it has never seen.

The resulting per-term laws run on an ordinary inverted index. They need no neural inference
and no embeddings, and each comes with a WAND pruning certificate.

> **Status:** the pipeline is complete and tested on synthetic data. No BEIR results have been
> produced yet, so this README claims none. Run the notebook to get them.

## The idea

BM25 gives every term the same saturation curve. BM26-Core also sees how bursty a term is:
`burst = ln(ctf / df)`, one number per term that needs **no extra posting storage**. The search
starts from scratch, but this hand-written seed (BM26-star, a tuned baseline) shows the shape:

```
score(t, d) = idf * tf / (tf + a * (1 - b + b * dl/avgdl) * (1 + c * burst))      c = 0 is BM25
```

| Mode | Kind | Inputs |
|---|---|---|
| `bm26_core` | retrieval | `tf, idf, dl_ratio, burst` |
| `bm26_term` | retrieval (control) | `tf, idf, dl_ratio` |
| `bm26_pos` | retrieval | core + `tf_pos`, position-decayed tf (1 byte per posting) |
| `bm26_pure`, `bm26_plus` | reranking | lexical features, without or with BM25 |
| `bm26_hybrid` | reranking | `bm26_plus` + Model2Vec cosine |

## Quick start

```bash
uv sync
uv run pytest -q

# Turn any certifiable formula into Python, Java (Lucene), C (SQLite FTS5), or Rust (Tantivy).
uv run bm26 export -l rust -e "idf * tf / (tf + 1.2 * (0.25 + 0.75 * dl_ratio) * (1 + 0.5 * burst))"
```

For the full experiment, open `notebooks/bm26_colab.ipynb` on a GPU runtime, or run the phases
yourself. Each one caches its results in `artifacts/`:

```bash
uv run bm26 audit       # teacher saturation; parity with backends audited earlier
uv run bm26 prepare     # candidate pools, teacher logits, features (needs a GPU)
uv run bm26 baselines   # tune the classical baselines on source dev
uv run bm26 evolve      # PySR search, constant polishing, selection, lock
uv run bm26 evaluate    # locked zero-shot evaluation: tables and figures
uv run bm26 export      # certificates and kernels
```

Options such as `--max-queries 300` go before the command. `--config` takes a JSON file with any
`PipelineConfig` fields.

## Protocol

- **Three disjoint source parts.** Discovery uses the train queries of NFCorpus and FiQA. Constants
  are polished on one half of dev, and equations are selected on the other half. The baselines are
  tuned on all of dev.
- **Locked before evaluation.** `frozen_systems.json` carries a SHA-256 digest that `evaluate`
  verifies. `prepare` does score the target pools with the teacher, but nothing reads them earlier.
- **Strong baselines.** Tuned BM25, BM25+, BM25L, BM25F, QL-Dirichlet, DFR-LGD, BM26-star, an expert
  equation, and a linear hybrid; also ridge, pairwise logistic, and LightGBM on the same features.
- **Honest statistics.** Paired randomization tests with Holm correction, bootstrap intervals,
  wins/ties/losses, and the candidate oracle.

## Limits

- Dev relevance judgments choose the equations, so "zero-shot" refers to the target collections.
- A certificate property marked `numeric_grid` was tested but not proved. Only `symbolic` is a proof.
- ArguAna asks for counterarguments, whereas the teacher scores generic relevance.
- Reported formula latency covers vectorized arithmetic only, not index traversal.
- Multithreaded PySR is not deterministic. Set `pysr.deterministic` for exact, slower reruns.

## Development

```bash
uv run ruff check src tests && uv run ruff format --check src tests && uv run mypy src tests
BM26_JULIA_TESTS=1 uv run pytest tests/test_evolve.py                 # real PySR searches
BM26_COMPILE_TESTS=1 uv run pytest tests/test_certificate_export.py   # needs cc, rustc, javac
uv run python notebooks/build_notebook.py                             # regenerate the notebook
```

The design documents are in `docs/`.
