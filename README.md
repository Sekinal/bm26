# BM26

Experiments distilling neural rerankers (`Qwen/Qwen3-Reranker-4B`) into short, monotone, symbolic ranking equations with PySR, evaluated zero-shot across unseen BEIR datasets.

This repository documents four progressive iterations (`v1`, `v2`, `v2.1`, `v3`) plus a pure-math relational attention ablation (`GraphAttn`). Full per-dataset tables, confidence intervals, and negative controls are checked into [`results/`](results/) and the design notes into [`docs/`](docs/).

---

## Summary of findings

### What worked

1. **Compact monotone equations generalized substantially better than GBDTs zero-shot.**
   Trained on 3 source domains and evaluated across 5–9 unseen BEIR domains, LightGBM LambdaRank overfit the source feature distribution while 0-to-4-constant symbolic laws transferred cleanly:
   - **v2 (Legacy-5, 3,632 queries):** `bm26_nanohybrid_v2` (0 fitted constants) scored `0.4778` vs `lightgbm_lambdarank_nanohybrid_v2` at `0.4429` (`+3.49` NDCG@10 on the exact same features).
   - **v3 (Legacy-5, 3,632 queries):** `bm26_nanohybrid_v3` (0 outer constants) scored `0.4815` vs `lightgbm_lambdarank_nanohybrid_v3` at `0.4363` (`+4.52` NDCG@10).
   - **Pure lexical (Combined-9, 8,488 queries):** `bm26_lexical_v2_1` scored `0.4170` vs `pairwise_logistic_lexical_v2` at `0.4032` (`+1.38` NDCG@10, Holm `p = 0.0006`).

2. **Zero-transformer static lookup + symbolic equations closed ~36% of the BM25 → Qwen3-4B gap.**
   Using two static word-lookup tables (`minishlab/potion-retrieval-32M` + `sentence-transformers/static-retrieval-mrl-en-v1`, zero transformer layers at inference) with the 0-outer-constant law:
   ```text
   bm26_nanohybrid_v3 = lex_v2_1 + sqrt(max(0, potion_cos) * max(0, mrl_cos)) + static_res_maxsim
   ```
   reached **`0.4815`** on Legacy-5 (`+0.0609` over BM25 `0.4206`, Holm `p = 0.0016`, matching `pairwise_logistic_nanohybrid_v3` at `0.4818`).

3. **Pure-math 1-hop cross-attention (`GraphAttn`) added another `+0.0091` to `+0.0099` on source dev in `3.3 ms/query` on CPU — with zero transformer layers.**
   Adding passage-level semantic joint coverage ($J$) and a 1-hop positional clause bridge ($A P A^\top$, where $A = \operatorname{softmax}(Q D^\top / \tau)$) on top of `bm26_nanohybrid_v3` moved source-dev NDCG@10 from `0.3210` to `0.3301` (`A2`) and `0.3309` (`G4-position`), exceeding standalone 16.9M ModernBERT (`0.3270`) on the same source split.

4. **One-line symbolic residual fusion significantly beat standalone 8K-context ModernBERT cross-encoders on 5/5 Legacy-5 datasets.**
   Anchoring on raw cross-encoder logits `l` (`christianengel/rerank-mini-17m` and `rerank-mini-32m`, top-50 cascade over `NanoHybrid v3`):
   - **17M (`M6`: `l + 10.73 * nano_v3`):** `0.4988 → 0.5217` (**`+0.0229`** over standalone `17m`, Holm `p = 0.0002`, 902 wins / 579 losses; significant on all 5 datasets individually; closes **60.4%** of the BM25 → Qwen3-4B gap).
   - **32M (`M9`: `l + 0.5 * nano_v3 + nano_v3 * exp(0.5 * micro_ce_margin)`):** `0.5259 → 0.5312` (**`+0.0053`** over standalone `32m`, Holm `p = 0.0002`, 355 wins / 224 losses; wins 5/5 datasets; closes **66.1%** of the gap).
   - **32M single-constant control (`M6`: `l + 3.35 * nano_v3`):** reached **`0.5341`** (**`+0.0081`** over standalone `32m`, Holm `p = 0.0004`, closing **67.7%** of the gap and beating `pairwise_logistic` at `0.5327`).

### What did not work (negative results)

- **Pure single-stage `(tf, idf, dl)` bag-of-words did not beat BM25.** `bm26_core_b_v2` (query-gated BM25–Dirichlet, WAND-verified on 3.28M scores) tied BM25 across Combined-9 (`0.3929` vs `0.3925`, `+0.0004`, `p = 0.92`). Adding first-position earliness (`bm26_pos2_v2`) did beat BM25 significantly (`+0.0078`, `p = 0.0024`), even beating BM25F on Fresh-4 (`0.3670` vs `0.3637`), but gains without reranking or embeddings remain modest (~1 pt).
- **Unconstrained PySR operators produced real monotonicity defects.** Our v1/v2 grammar defined `root(x) = sqrt(abs(x))`, causing PySR to emit `sqrt(Abs(static_lead_cos))` and `sqrt(Abs(2*micro_ce_z + 7.9))`. Replacing them with opaque monotone primitives (`pos_sqrt`, `pos_log1p`, `sigmoid`, `softplus`) and a structural certificate (`certify_monotone`) fixed this in v2.1.
- **2021 short-query TinyBERT (`ms-marco-TinyBERT-L-2-v2`, 4.4M, 512 tokens) regressed on long queries.** In v2 it lowered ArguAna from `0.4739` to `0.4003`, causing MicroCross v2 (`0.4596`) to lose to zero-transformer NanoHybrid v2 (`0.4778`) on Legacy-5. Switching to 8,192-token ModernBERT rerankers in v3 resolved this (`ArguAna: 0.5422` / `0.5454`).
- **In `GraphAttn`, semantic graph edges (`G`) lost to pure positional proximity (`P`).** The strict promotion gate rejected `G4` (`0.3286`) because the matched position-only control (`G4-position`, `0.3309`) and shuffled-edge control (`G4-shuffled`, `0.3293`) both scored higher. Localizing where query concepts co-occur mattered more than weighting document-internal edges by static cosine similarity.

---

## Main results

### 1. Legacy-5 progression (all 3,632 judged queries: `scifact`, `trec-covid`, `arguana`, `scidocs`, `cqadupstack-programmers`)

| System | Tier / Runtime | NDCG@10 | Delta vs BM25 | Qwen3-4B gap closed | Source report |
|---|---|---:|---:|---:|---|
| `bm25` | Classical 1st-stage (0.8–1.0 ms/q) | `0.4206` | — | `0.0%` | [v2](results/v2_report_9datasets.md) |
| `bm26_pos2_v2` | Pure lexical 1st-stage (1.1 ms/q) | `0.4268` | `+0.0062` | `3.7%` | [v2](results/v2_report_9datasets.md) |
| `bm25f` | Field BM25 (1.2 ms/q) | `0.4332` | `+0.0125` | `7.5%` | [v2](results/v2_report_9datasets.md) |
| `bm26_lexical_v2_1` | Pure lexical rerank (no embeddings, ~2.9 ms/q) | `0.4413` | `+0.0207` | `12.4%` | [v2.1](results/v2_1_report_9datasets.md) |
| `L3` (0-param reference) | Pure lexical rerank (no embeddings) | `0.4458` | `+0.0252` | `15.0%` | [v2](results/v2_report_9datasets.md) |
| `lightgbm_lambdarank_nanohybrid_v3` | GBDT on NanoHybrid v3 features | `0.4363` | `+0.0156` | `9.3%` | [v3](results/v3_report_legacy5.md) |
| `bm26_nanohybrid_v2_1` | Zero-transformer, Potion-32M (0 constants) | `0.4778` | `+0.0571` | `34.1%` | [v2.1](results/v2_1_report_9datasets.md) |
| **`bm26_nanohybrid_v3`** | **Zero-transformer, Potion+MRL (0 outer constants)** | **`0.4815`** | **`+0.0609`** | **`36.4%`** | [v3](results/v3_report_legacy5.md) |
| `micro_ce_raw_17m@50` | Standalone 16.9M ModernBERT (top-50 cascade) | `0.4988` | `+0.0782` | `46.7%` | [v3](results/v3_report_legacy5.md) |
| **`bm26_microcross_v3_17m@50`** | **16.9M ModernBERT + `M6` (1 constant)** | **`0.5217`** | **`+0.1010`** | **`60.4%`** | [v3](results/v3_report_legacy5.md) |
| `micro_ce_raw_32m@50` | Standalone 32.0M ModernBERT (top-50 cascade) | `0.5259` | `+0.1053` | `62.9%` | [v3](results/v3_report_legacy5.md) |
| **`bm26_microcross_v3_32m@50`** | **32.0M ModernBERT + `M9` (two `0.5` constants)** | **`0.5312`** | **`+0.1106`** | **`66.1%`** | [v3](results/v3_report_legacy5.md) |
| **`micro_raw_plus_nano_32m@50`** | **32.0M ModernBERT + `M6` (1 constant)** | **`0.5341`** | **`+0.1134`** | **`67.7%`** | [v3](results/v3_report_legacy5.md) |
| `Qwen/Qwen3-Reranker-4B` | 4B teacher reference (v1, 40q/split) | `0.5881` | — | `100.0%` | [v1](results/v1_report_40q.md) |
| Candidate Union Oracle (`U4`) | `bm25@100 ∪ potion@50 ∪ mrl@50` ceiling | `0.8204` | — | — | [v3](results/v3_report_legacy5.md) |

### 2. Combined-9 evaluation (all 8,488 judged queries: Legacy-5 + Fresh-4 `physics`, `stats`, `english`, `gaming`)

| System | Stage | Legacy-5 (3,632q) | Fresh-4 (4,856q) | Combined-9 (8,488q) | Delta vs BM25 (Holm p) |
|---|---|---:|---:|---:|---|
| `bm25` | retrieval | `0.4206` | `0.3573` | `0.3925` | — |
| `bm26_core_b_v2` | retrieval | `0.4209` | `0.3578` | `0.3929` | `+0.0004` (`0.9221`) |
| `bm26_pos2_v2` | retrieval | `0.4268` | `0.3670` | `0.4002` | `+0.0078` (`0.0024`) |
| `bm25f` | retrieval | `0.4332` | `0.3637` | `0.4023` | `+0.0098` (`0.0024`) |
| `pairwise_logistic_lexical_v2` | rerank | `0.4218` | `0.3800` | `0.4032` | `+0.0107` (`0.0009`) |
| `bm26_lexical_v2_1` | rerank | `0.4413` | `0.3866` | `0.4170` | `+0.0245` (`0.0009`) |
| `lightgbm_lambdarank_nanohybrid_v2` | rerank | `0.4429` | `0.3740` | `0.4123` | `+0.0198` (`0.0024`) |
| `bm26_nanohybrid_v2_1` | rerank | `0.4778` | `0.3938` | `0.4405` | `+0.0480` (`0.0009`) |
| `pairwise_logistic_nanohybrid_v2` | rerank | `0.4842` | `0.4024` | `0.4478` | `+0.0553` (`0.0009`) |

*(Full 9-dataset v2 & v2.1 breakdowns are in [`results/v2_report_9datasets.md`](results/v2_report_9datasets.md) and [`results/v2_1_report_9datasets.md`](results/v2_1_report_9datasets.md). v3 was evaluated on Legacy-5 only.)*

### 3. Per-dataset Legacy-5 breakdown (v3, `U4` union, `K=50` cascade)

| System | `scifact` (300q) | `trec-covid` (50q) | `arguana` (1,406q) | `scidocs` (1,000q) | `programmers` (876q) | **Macro** |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | `0.6637` | `0.5748` | `0.4200` | `0.1524` | `0.2923` | `0.4206` |
| `bm26_lexical_v2_1` | `0.6840` | `0.6319` | `0.4087` | `0.1591` | `0.3228` | `0.4413` |
| `bm26_nanohybrid_v3` | `0.7213` | `0.7163` | `0.4724` | `0.1658` | `0.3320` | `0.4815` |
| `micro_ce_raw_17m@50` | `0.7218` | `0.7265` | `0.5292` | `0.1597` | `0.3569` | `0.4988` |
| `bm26_microcross_v3_17m@50` | `0.7488` | `0.7666` | `0.5422` | `0.1781` | `0.3727` | `0.5217` |
| `micro_ce_raw_32m@50` | `0.7593` | `0.7740` | `0.5332` | `0.1779` | `0.3852` | `0.5259` |
| `bm26_microcross_v3_32m@50` | `0.7665` | `0.7804` | `0.5403` | `0.1797` | `0.3892` | `0.5312` |
| `micro_raw_plus_nano_32m@50` | `0.7652` | `0.7832` | `0.5454` | `0.1823` | `0.3941` | `0.5341` |

### 4. Selected equations

- **Pure lexical (`bm26_lexical_v2_1`, complexity 23):**
  ```text
  0.86*char4_residual + 0.14*idf_cov + 0.2*ordered_prox + pos_sqrt(bm25_norm + 0.61*early_ev)
  ```
- **Zero-transformer NanoHybrid (`bm26_nanohybrid_v3`, outer complexity 5, 0 outer constants):**
  ```text
  lex_v2_1 + static_agree + static_res_maxsim
  ```
  where `static_agree = sqrt(max(0, potion_cos) * max(0, mrl_cos))` and `static_res_maxsim` is IDF-weighted token MaxSim over unmatched query terms only.
- **MicroCross 17M (`bm26_microcross_v3_17m`, `M6`, 1 constant):**
  ```text
  micro_ce_logit + 10.728528745890006*nano_v3
  ```
- **MicroCross 32M (`bm26_microcross_v3_32m`, `M9`, 2 constants):**
  ```text
  micro_ce_logit + 0.5*nano_v3 + nano_v3*exp(0.5*micro_ce_margin)
  ```
  where `micro_ce_margin = micro_ce_logit - max_j(micro_ce_logit)` within the candidate pool.

---

## Methodology & experimental hygiene

- **Source / target split:**
  - **Source train (discovery / teacher distillation):** `nfcorpus/train`, `fiqa/train`, `cqadupstack-android/test` (120 queries total scored with `Qwen/Qwen3-Reranker-4B` via `vllm 0.36.0` on a Colab T4; Gate A parity vs `transformers` on 32 NFCorpus pairs: Spearman `0.9996`, `0.20%` pairwise disagreement, `0.00%` clipped).
  - **Source dev (polishing & selection):** `nfcorpus/dev`, `fiqa/dev`, `cqadupstack-unix/test` — split deterministically into disjoint polishing and selection halves (`split_dev_queries`). Constants are polished on the polishing half; equations are chosen on the selection half as the least complex certified expression within `0.002` macro NDCG@10 of the best candidate.
  - **Targets:** Legacy-5 (`scifact`, `trec-covid`, `arguana`, `scidocs`, `cqadupstack-programmers`) and Fresh-4 (`cqadupstack-physics`, `stats`, `english`, `gaming`).
- **Strict locking & testing:** Selected systems are serialized and SHA-256 hashed before evaluation. Target comparisons use 10,000 paired randomization/bootstrap resamples with Holm-Bonferroni correction.
- **Monotonicity certification (`src/bm26/grammar.py`):** v2.1 and v3 enforce structural coordinatewise monotonicity (`certify_monotone`) over nonnegative and signed feature domains, and `certify_nonnegative` for `NanoHybrid v3` outputs fed into residual neural fusion.
- **Cascade discipline (`src/bm26/micro_v3.py`):** In top-$K$ cascades, query-relative `micro_ce_z` and `micro_ce_margin` are recomputed strictly within the top-$K$ scored rows (no leakage from dropped candidates).
- **WAND pruning certificates (`src/bm26/certificate.py`, `src/bm26/core_v2.py`):** First-stage equations are checked symbolically/numerically for WAND upper bounds and can be exported to Python, Java (Lucene), C (SQLite FTS5), and Rust (Tantivy).

---

## Caveats & limitations

- **Fresh-4 is no longer untouched.** Fresh-4 was genuinely untouched for `v2`, was evaluated again in `v2.1`, and was deliberately not loaded during `v3` (`--group legacy`). Legacy-5 informed the design of v2 and v3 and should be treated as a development benchmark, not a virgin test set.
- **Small teacher training set.** The Qwen3-4B distillation pools contain 120 queries (40 per source domain). This is enough to discover simple symbolic laws, but limits high-parameter baselines (such as `GraphAttn-Distill` and GBDTs).
- **Static embeddings are transformer-free at inference, not ML-free.** `potion-retrieval-32M` (~32M lookup params) and `static-retrieval-mrl-en-v1` (~31M lookup params) run as pure dictionary lookups + dot products with no neural layers at query time, but their tables were distilled offline from transformers once.
- **Parameter accounting in MicroCross v3.** The `17M` / `32M` numbers refer to the contextual cross-encoder (`rerank-mini-17m` / `rerank-mini-32m`) alone; the full dual-static MicroCross pipeline also carries ~63M static embedding table weights plus inverted indexes.
- **Python reference latency.** Wall-clock timings in `results/` reflect this unoptimized Python/NumPy research implementation (e.g., `static_features` computes several unused v3 ablation columns; `bm26_nanohybrid_v3` itself only needs 3 terms).
- **Multithreaded PySR nondeterminism.** Default PySR runs are multithreaded; set `pysr.deterministic = True` for exact reruns.

---

## Reproducing & CLI usage

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -q                          # 407 passing unit & invariant tests

# Static quality gates
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src tests

# Export any certifiable first-stage formula to Python, Java, C, or Rust
uv run bm26 export -l rust -e "idf * tf / (tf + 1.2 * (0.25 + 0.75 * dl_ratio) * (1 + 0.5 * burst))"
```

### Experiment commands

```bash
# v1 (GPU needed for `prepare` via Qwen3-Reranker-4B; see notebooks/bm26_colab.ipynb)
uv run bm26 audit
uv run bm26 prepare
uv run bm26 baselines
uv run bm26 evolve
uv run bm26 evaluate
uv run bm26 export

# v2 & v2.1 (CPU / MPS)
uv run bm26 v2-core
uv run bm26 v2-evolve --dev-pools union
uv run bm26 v2-eval
uv run bm26 v2-astra

# v3 (dual-static NanoHybrid + 8K ModernBERT MicroCross + cascade)
uv run bm26 v3-pools
uv run bm26 v3-nano --pool U4
uv run bm26 v3-micro --models 17m,32m --pool U4
uv run bm26 v3-eval --group legacy --cascade-k 50

# Pure-math GraphAttn ablation on source dev
uv run bm26 v3-graphattn
```

### Checked-in reports & design notes

- [`results/v1_report_40q.md`](results/v1_report_40q.md) — v1 40-query teacher & baseline comparison
- [`results/v2_report_9datasets.md`](results/v2_report_9datasets.md) — v2 full 9-dataset (8,488-query) evaluation
- [`results/v2_1_astra_selection.md`](results/v2_1_astra_selection.md) & [`results/v2_1_report_9datasets.md`](results/v2_1_report_9datasets.md) — v2.1 monotone grammar repair & LLM-PySR selection
- [`results/v3_pool_comparison.md`](results/v3_pool_comparison.md) — U1–U5 candidate union ablation
- [`results/v3_nano_selection.md`](results/v3_nano_selection.md) — NanoHybrid v3 source-dev selection
- [`results/v3_micro_selection.md`](results/v3_micro_selection.md) — MicroCross v3 selection & cascade $K \in \{10..full\}$ frontier
- [`results/v3_report_legacy5.md`](results/v3_report_legacy5.md) — v3 Legacy-5 evaluation vs BM25 and standalone CE
- [`results/v3_graphattn_ablation.md`](results/v3_graphattn_ablation.md) — pure-math multi-hop attention (`A0–A7`) ablation
- [`docs/`](docs/) — architectural critiques, mathematical derivations, and specifications
