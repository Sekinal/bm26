# BM26 Implementation Specification (Synthesized from GPT 6.3 Astra Audit + Leaderboard Check)

## Project Goal
Build **BM26**: a rigorous, reproducible, strictly typed Python package (managed by `uv`) and turnkey Google Colab notebook that distills **`Qwen/Qwen3-Reranker-4B`** (via `vllm`, with `transformers`/`CrossEncoder` fallback) into compact 1-line symbolic search ranking equations using **PySR**, evaluated zero-shot on unseen BEIR benchmarks.

Reference audit: `docs/astra_debate_r1.md`.

## Non-Negotiable Quality Standards
- **Zero sloppy code:** Must pass `uv run ruff check src tests`, `uv run ruff format --check src tests`, `uv run mypy src tests` (strict mode!), and `uv run pytest -q`.
- **Pydantic v2** (`ConfigDict(frozen=True, extra="forbid")`) for all configs, records, and evaluation outputs.
- **No silent fallbacks, no silent data leakage, deterministic tie-breaking everywhere.**

## Required Architecture & Fixes

### 1. `src/bm26/metrics.py` (Fix Phase-0 Evaluation Bugs)
- **TREC/BEIR linear NDCG gains:** Replace `2^rel - 1` with `np.maximum(rel, 0.0)` to match official BEIR (`pytrec_eval` / `trec_eval ndcg_cut`).
- **Reject duplicate document IDs** in any query's ranking (`ValueError`), preventing NDCG > 1 or Recall > 1.
- **Candidate Oracle NDCG@10:** Add `compute_candidate_oracle_ndcg(qrels, candidate_pools, k=10)` so reranking headroom is always reported honestly.
- **Strict Paired Significance Testing:**
  - Require **identical** query ID sets (`ValueError` if mismatched—never silently intersect!).
  - Implement **paired randomization (sign-flip permutation) test** (10,000 resamples default) as primary `p_value`, alongside **paired percentile bootstrap 95% CI** and **wins / ties / losses** counts.
  - Add `holm_bonferroni(p_values)` helper for multiple comparisons.

### 2. `src/bm26/datasets.py` (Fix Split & Sampling Hygiene)
- Remove silent split fallback: raise explicit `ValueError` listing available splits if requested split is missing.
- Make splits explicit via a `DatasetSplitSpec(name: DatasetName, split: str)` config model.
- Preserve **all** qrels (including `<= 0` judged non-relevant docs) in `RetrievalDataset.qrels`, plus helper method `.positive_qrels()` for positive-only views.
- Validate corpus ID uniqueness, query ID uniqueness, and non-empty corpus/queries.
- Replace lexicographical prefix subsampling with **seeded random sampling** (`seed: int = 42`).
- Support **BEIR identical query/doc ID exclusion** (`exclude_identical_ids: bool = True`, critical for ArguAna!).

### 3. `src/bm26/index.py` (Memory-Efficient Field-Aware Positional Index + Classical Baselines)
- **Fix field boundaries & original token positions:**
  - Never concatenate title and body before computing phrase/proximity positions! Store **title** and **body** token streams separately with **original** token positions (keep stopwords for exact positional indexing, or maintain normalized unigram stream + original positional stream so `"red and fox"` NEVER scores as adjacent bigram `"red fox"` and title `"red"` + body `"fox"` NEVER scores as phrase `"red fox"`!).
  - Use integer vocabulary IDs + compact NumPy arrays (`int32` / `float32`) to stay memory-efficient on large corpora like TREC-COVID (171K docs) inside Colab RAM.
- **Deterministic tie-breaking** everywhere (sort by `(-score, doc_id)` including at top-k cutoff).
- **Consistent binary query weighting** (`w_q(t) = 1` default, with option for `log_qtf` or `raw_qtf`), and **known-term query IDF mass** $Z_q^{\text{known}} = \sum_{t \in U(q): df_t > 0} I_t$ (avoiding OOV distortion).
- **Implement ALL required classical first-stage baselines cleanly:**
  1. `retrieve_bm25(query, top_k, params)` — Okapi BM25 ($k_1, b$)
  2. `retrieve_bm25_plus(query, top_k, k1, b, delta)` — BM25+
  3. `retrieve_bm25l(query, top_k, k1, b, delta)` — BM25L
  4. `retrieve_ql_dirichlet(query, top_k, mu)` — Query Likelihood with Dirichlet smoothing (using collection term frequencies `ctf`)
  5. `retrieve_bm25f(query, top_k, k1, w_title, b_title, w_body, b_body)` — genuine field-normalized BM25F
  6. `retrieve_custom_term_fn(query, top_k, term_fn)` — evaluates ANY per-term **BM26-T** function `f(tf, idf, dl_ratio)` directly over the full inverted index!
- **Diversified candidate pool generator** for BM26-T training (`build_diversified_candidates`): combines default BM25 (50), alt BM25 (15), QL-Dirichlet (15), BM25 ranks 101–1000 (10), and random lexical matches (10), deduplicated and refilled, excluding identical query/doc IDs.
- **Upgraded scale-invariant BM26-D features (`LexicalFeatures`)** per Astra's blueprint:
  - `bm25_norm` ($B$): BM25 divided by `(k1 + 1) * (Z_q_known + eps)` (bounded in `[0, 1]`)
  - `logtf_norm` ($A$): $\frac{\sum I_t \log(1 + tf)}{Z_q^{\text{known}} + \epsilon}$
  - `sat_tf_norm` ($A_1$): $\frac{\sum I_t \frac{tf}{tf + 1}}{Z_q^{\text{known}} + \epsilon}$ (query-independent saturation basis)
  - `cov` ($C$): unique known query term coverage
  - `idf_cov` ($C_I$): IDF-weighted known query coverage
  - `title_cov` ($T$): IDF-weighted title coverage
  - `harm_prox` ($H$): IDF-weighted **harmonic proximity** over adjacent query pairs within the SAME field ($\in [0, 1]$, 0 for single-term or missing pairs — fixes singleton pathology!)
  - `early_ev` ($E_{32}$): coverage-weighted early occurrence $\frac{\sum I_t \frac{32}{32 + p_t}}{Z_q^{\text{known}} + \epsilon}$
  - `log_dl`: $\log(1 + L_d)$ where $L_d = |d| / \text{avgdl}$
  - `ordered_bigram_cov`: ordered adjacent bigram coverage using original same-field token positions (ablation)
  - Also retain raw `bm25` and `dl_ratio` for diagnostics/baselines.
- **Per-term segment extractor** (`extract_term_segments`): flattens `(tf, idf, dl_ratio)` rows for a list of `(query_id, doc_id)` candidates plus `doc_offsets` so BM26-T can run directly in PySR's grouped Julia loss!

### 4. `src/bm26/teacher.py` (Qwen3-Reranker-4B via vLLM + Fallbacks + Model2Vec)
- **Primary teacher:** `Qwen/Qwen3-Reranker-4B` using **`vllm.LLM`** with:
  ```python
  hf_overrides={
      "architectures": ["Qwen3ForSequenceClassification"],
      "classifier_from_token": ["no", "yes"],
      "is_original_qwen3_reranker": True,
  }
  ```
  and `task="score"`, converting probability $p$ safely to unsaturated raw logits $\ln(\text{clip}(p)/(1 - \text{clip}(p)))$.
- **Graceful fallbacks:**
  - `transformers` AutoModelForCausalLM (`Qwen3-Reranker-*`) extracting `logit("yes") - logit("no")` in FP16/BF16 when `vllm` isn't installed (e.g., Apple Silicon MPS / CPU).
  - `sentence_transformers.CrossEncoder` with raw logits (`activation_fn=torch.nn.Identity()`) for `BAAI/bge-reranker-*` / `cross-encoder/*` models.
- **Query/document truncation hygiene:** Reserve document token budget (e.g., max 512 total tokens, deterministic query cap) and log truncation stats.
- **Static embeddings (`Model2VecScorer`):** Fast CPU cosine similarity via `minishlab/potion-base-8M` for the **BM26-H** hybrid track.
- **Parquet caching:** Save and load scored candidate pools + features + metadata (model name, split, seed) cleanly to Parquet.

### 5. `src/bm26/baselines.py` (Credible Classical + Tabular Ceilings)
- Global source-dev grid tuning for:
  - Tuned BM25 (`k1`, `b`)
  - BM25+ (`delta`)
  - BM25L (`delta`)
  - QL-Dirichlet (`mu`)
  - BM25F (`w_title`)
  - Expert manual compact formula $B + \alpha C_I + \beta H + \gamma T$
  - Linear hybrid baseline $B + \alpha \cdot \text{static\_cos}$
- Same-feature learned baselines (fit on identical teacher targets & queries):
  - `Ridge` regression (with top-rank sample weights)
  - Pairwise `LogisticRegression` (trained on identical sampled pairs!)
  - `LightGBM` Regressor (continuous weighted target)
  - `LightGBM` LambdaRank (integerized teacher relevance bins, grouped by query!)

### 6. `src/bm26/evolve.py` (PySR Symbolic Distillation — BM26-T, BM26-D, BM26-H)
- **Pairwise Stratified Pair Sampler (`sample_ranking_pairs`)**:
  - 64 deduplicated pairs per query: ranks 1–5 vs 6–20 (20), ranks 1–10 vs 21–100 (20), within top-10 (12), hard BM25 disagreements/random (12).
  - Computes teacher confidence + rank-discount weights $w_{ij} = (1 - \exp(-|z_i - z_j|/\tau_t)) \cdot |D(r_i) - D(r_j)|$, normalized per query and dataset!
  - Computes pairwise target margins $\text{clip}(y_i - y_j, -3, 3)$ where $y_i$ is variance-floored per-query z-scored teacher logit.
- **Safe PySR Grammar** (per Astra):
  - Binary: `["+", "-", "*", "pdiv(x, y) = x / (1 + abs(y))"]`
  - Unary: `["logp(x) = log1p(abs(x))", "root(x) = sqrt(abs(x))"]`
  - Exact `extra_sympy_mappings`, `constraints`, `nested_constraints`, `complexity_of_operators`, `complexity_of_constants=2`, `batching=False`.
- **Custom Grouped Julia Loss (`loss_function`)** for:
  - **BM26-T (Structured `I * g(tf, L)` and Unrestricted `f(tf, I, L)`)**: segment-sums per-term outputs per doc inside Julia, then computes weighted pairwise margin MSE!
  - **BM26-D & BM26-H**: evaluates document scores directly, then computes weighted pairwise margin MSE (plus optional weighted pointwise MSE ablation)!
- **Monotonicity & Sanity Grid Validator (`check_term_monotonicity`)** for BM26-T candidates ($f \ge 0$, $\partial f/\partial tf \ge 0$, $\partial f/\partial I \ge 0$, $\partial f/\partial L \le 0$, finite on extreme grid).
- **Validation NDCG@10 Pareto Selector (`select_best_equation`)** with macro-average source-dev NDCG@10 and simplicity tolerance $\epsilon = 0.002$!
- **Synthetic BM25 Rediscovery Test** helper (sanity check that the PySR BM26-T pipeline can recover BM25 from synthetic BM25 labels!).

### 7. `src/bm26/evaluate.py` & `src/bm26/cli.py`
- `evaluate.py`: Runs locked zero-shot evaluation across target BEIR datasets, computes macro-average NDCG@10, MRR@10, Recall@100, Candidate Oracle NDCG@10, Teacher NDCG@10, Paired Randomization p-value + Holm correction + 95% Bootstrap CI + Wins/Ties/Losses, LightGBM capture ratio $R$, and formula latency microbenchmark!
- `cli.py`: Clean `typer` + `rich` CLI (`bm26 prepare`, `bm26 baselines`, `bm26 evolve`, `bm26 evaluate`, `bm26 run-all`).

### 8. Comprehensive `tests/` Suite
- `tests/test_metrics.py`: Exact verification against TREC linear-gain hand-calculated values (including `[2, 1]` reversed `[1, 2]` = `0.8597`), duplicate doc rejection, paired randomization test, Holm-Bonferroni, oracle NDCG.
- `tests/test_index.py`: Exact BM25/BM25+/BM25L/QL-Dirichlet/BM25F math, title/body boundary phrase non-leakage (`title="red"`, `body="fox"` -> bigram 0.0), stopword-gap phrase non-leakage (`"red and fox"` -> bigram 0.0), harmonic proximity monotonicity (`"red"` < `"red x x fox"` < `"red fox"`), deterministic ties, custom per-term full-index retrieval.
- `tests/test_datasets.py`: Explicit split error, identical ID exclusion, seeded subsampling determinism, preserved negative/zero qrels.
- `tests/test_pipeline.py`: Stratified pair sampling, monotonicity grid validator, Pareto NDCG selector, synthetic end-to-end baseline/LightGBM/Ridge smoke test (without requiring network/GPU).

### 9. Turnkey Google Colab Notebook (`notebooks/bm26_colab.ipynb`)
- Clean, well-structured Jupyter notebook generated via `nbformat` (validated JSON!), ready to run end-to-end in Google Colab:
  1. GPU/CPU hardware detection & optional Google Drive mount for persistent Parquet/equation artifacts.
  2. Installs `uv`, installs the `bm26` project + `vllm` (with CUDA support for `Qwen/Qwen3-Reranker-4B`) cleanly via `uv`.
  3. Phase 0: Runs `pytest` sanity check inside Colab.
  4. Phase 1: Loads BEIR source (`nfcorpus`, `fiqa`) & target (`scifact`, `trec-covid`, `arguana`) datasets, tunes classical baselines (BM25, BM25+, BM25L, QL-Dirichlet, BM25F, manual lexical equation).
  5. Phase 2: Scores candidate pools with **`Qwen/Qwen3-Reranker-4B` via vLLM** (caching raw logits + features to Parquet) and computes `minishlab/potion-base-8M` static cosine scores.
  6. Phase 3: Runs **PySR** evolution for **BM26-T** (structured & unrestricted per-term retrieval laws), **BM26-D** (pure lexical & BM25-plus document rerankers), and **BM26-H** (hybrid lexical + Model2Vec).
  7. Phase 4: Fits same-feature empirical ceilings (Ridge, Pairwise Logistic, LightGBM Regressor, LightGBM LambdaRank).
  8. Phase 5: Locked zero-shot evaluation on unseen BEIR target collections, printing a publication-ready comparison table + Pareto frontier plot (complexity vs. macro NDCG@10) + winning copy-pasteable 1-line BM26 formulas!
