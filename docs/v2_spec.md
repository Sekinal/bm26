# BM26 v2 Implementation Specification (GPT 6.3 Astra Round 4 Blueprint)

## Objective
Build **BM26 v2** to achieve a 2x–4x leap in gain over v1 — closing a massive chunk of the gap between BM25 (`0.4206`) and 4B `Qwen/Qwen3-Reranker-4B` (`0.5881`), while staying strictly typed (`ruff`, `mypy --strict`, `pytest`), fast on CPU/Apple Silicon, and scientifically airtight across **Legacy-5** AND **Fresh-4** untouched BEIR collections.

Reference design: `docs/astra_v2_design.md`.

## Non-Negotiable Quality Standards
- Pass `uv run ruff check src tests`, `uv run ruff format --check src tests`, `uv run mypy src tests`, and `uv run pytest -q` with 0 errors.
- Frozen Pydantic v2 models (`ConfigDict(frozen=True, extra="forbid")`) for all configs and results.
- Deterministic tie-breaking (`(-score, doc_id)`), zero candidate-set normalization leakage, zero target-dataset leakage.

## Modules to Implement

### 1. Extend `src/bm26/config.py`
- Add Fresh-4 dataset names already supported (`cqadupstack-physics`, `cqadupstack-stats`) plus `cqadupstack-english`, `cqadupstack-gaming`, `cqadupstack-mathematica`, `cqadupstack-gis`, `cqadupstack-tex`, `cqadupstack-webmasters`, `cqadupstack-wordpress` to `DatasetName`.
- Define v2 feature tuples:
  - `LEXICAL_V2_FEATURES = ("bm25_norm", "bm25f_norm", "early_ev", "max_pass_bm25", "pass_lift", "ql_norm", "ql_contrast", "ordered_prox", "char4_residual", "idf_cov", "query_gate")`
  - `NANOHYBRID_V2_FEATURES = (*LEXICAL_V2_FEATURES, "static_cos", "static_lead_cos", "static_res_maxsim", "static_best_pass_cos", "static_max_win_cos")`
  - `MICROCROSS_V2_FEATURES = (*NANOHYBRID_V2_FEATURES, "micro_ce_z")`
- Define `FRESH_EVAL_DATASETS = _specs("test", "cqadupstack-physics", "cqadupstack-stats", "cqadupstack-english", "cqadupstack-gaming")`.

### 2. `src/bm26/core_v2.py` (Track 1: First-Stage `BM26-Core v2` & `BM26-Pos v2`)
- **`CoreAParams`** (`k`, `b`, `gamma`, `eta`, `delta`, `rho`):
  $$K_t = k \exp\left(\rho \frac{B_t}{1 + B_t}\right), \quad N(L) = 1 - b + b L^\gamma, \quad F(f) = f^\eta + \delta$$
  $$S_A(q, d) = \sum_{t \in q \cap d} w_t I_t \frac{F(f_{td})}{F(f_{td}) + K_t N(L)}$$
- **`CoreBParams`** (Flagship Query-Gated BM25–Dirichlet, 0 extra posting bytes, WAND-safe!):
  $$g(q) = \frac{m^2}{m^2 + \tau^2}, \quad S_{\text{Core-B}}(q, d) = (1 - \lambda g(q)) \widehat{S_A}(q, d) + \lambda g(q) \widehat{D}_\mu(q, d)$$
  where $\widehat{S_A} = S_A / Z_A$, $\widehat{D}_\mu = D_\mu / Z_D$ with exact QL-Dirichlet length penalty $-W_q \log(1 + |d|/\mu)$ included!
  - Also implement **hard-routing control** (`m < tau` -> `S_A`, `m >= tau` -> `D_mu`).
- **`Pos2Params`** (Length-gated multiplicative earliness, fixes TREC-COVID title-stub spam):
  $$S_{\text{Pos2}}(q, d) = \sum_{t \in q \cap d} w_t I_t g(f, L) \left(1 + \alpha E_{td} \frac{L}{L + c}\right)$$
- **Full-index robust optimizer (`tune_core_v2`)**:
  - Optimizes `Core-A` (nested ladder), `Core-B`, `HardRoute`, and `Pos2` on full source dev splits using **macro NDCG@10 with CVaR / worst-domain penalty** (`0.7 * macro + 0.3 * min_domain` so no single domain can collapse!).
- **WAND upper-bound verification** for `Core-B` (`verify_core_b_upper_bound`: verifies $S_{\text{Core-B}}(q, d) \le \sum_t U_t$ across exhaustive random/adversarial queries!).

### 3. `src/bm26/lexical_v2.py` (Track 2: Pure Zero-Neural Document Reranker Features)
- Implement `LexicalV2Features` (frozen Pydantic model) & fast `LexicalV2Extractor(index, corpus)`:
  1. `bm25_norm`, `bm25f_norm`, `early_ev`, `idf_cov`, `query_gate` ($m^2/(m^2 + 16^2)$)
  2. `max_pass_bm25` ($P_{64}$) & `pass_lift` ($\max(0, P_{64} - \text{mean}_w P_w)$) + `best_window_span: tuple[int, int]` (64-token windows, stride 32, anchored at end, computed from stored reading-order positions without full doc retokenization!)
  3. `ql_norm` ($\widehat{D}_{1500}$) & `ql_contrast` ($\widehat{D}_{250} - \widehat{D}_{1500}$) using exact query-only normalization ($Z_D = \sum w_t \log(1 + 1/(\mu p_t))$).
  4. `ordered_prox`: IDF-weighted ordered proximity over consecutive query terms within distance $0 < p_{i+1} - p_i \le 8$ in the same field.
  5. `char4_residual`: IDF-weighted boundary-aware character 4-gram Jaccard over **unmatched** query tokens ($|t| \ge 4$, $\ge 2$ shared 4-grams), indexed cleanly over corpus vocab for fast lookup!
- Also implement Astra's parameter-free lexical reference ladder (`L0 = B + E`, `L1 = 0.5*(B+F) + E`, `L2 = 0.5*(B+F) + E + P`, `L3 = (1-g)*0.5*(B+F) + g*Q + E + P`).

### 4. `src/bm26/static_v2.py` (Track 3: Zero-Transformer "Static ColBERT" + Candidate Union)
- Implement `StaticV2Scorer(model_name="minishlab/potion-retrieval-32M")` (supports any Model2Vec model including `minishlab/potion-base-8M` for direct 8M vs 32M comparison!):
  - Precomputes normalized token embedding matrix and fast token-ID encoding via the Model2Vec tokenizer + embedding table directly (ZERO transformer forward passes!).
  - Computes 5 localized/residual static features for a `(query, doc, best_window_text)` candidate:
    1. `static_cos`: global mean-pooled cosine
    2. `static_lead_cos`: cosine on title + first 48 tokens
    3. `static_res_maxsim`: **Residual Static MaxSim** — IDF-weighted $\max_{j \in d} \cos(e(q_i), e(d_j))$ computed **ONLY over unmatched query tokens** $q_i \notin d$, thresholded as $\max(0, (m_i - \theta)/(1 - \theta))$ with $\theta = 0.25$!
    4. `static_best_pass_cos`: cosine between query and the exact 64-token passage window $w^*$ selected by `max_pass_bm25`!
    5. `static_max_win_cos`: max cosine across 64-token (stride 32) document windows!
- Implement **`StaticCorpusIndex`** for **Static Candidate Union** (`BM25/Core-B top-100 ∪ Static top-50`):
  - Encodes the entire corpus once via Model2Vec (`float32` normalized matrix `N x D`, takes ~2 seconds on Apple M4 for 50K docs!), retrieves top-k static candidates via vectorized `doc_matrix @ q_vec`, and unions with lexical top-k (excluding identical query/doc IDs!).

### 5. `src/bm26/micro_v2.py` (Track 4: Ultra-Tiny 4.4M Micro-Cross-Encoder Fusion)
- Wraps `cross-encoder/ms-marco-TinyBERT-L-2-v2` (4.39M params, ~1,000x smaller than Qwen3-4B) via `SentenceTransformers.CrossEncoder` with `activation_fn=torch.nn.Identity()`, returning raw logits + per-query z-scored `micro_ce_z` so PySR can fuse it with `BM26-NanoHybrid` in a 1-line symbolic equation!

### 6. `src/bm26/v2_pipeline.py` + CLI Integration (`bm26 v2 ...`)
- **Feature enrichment over cached `Qwen/Qwen3-Reranker-4B` source pools:** Reads our existing 6 cached source Parquets (`nfcorpus-train`, `fiqa-train`, `cqadupstack-android-test`, `nfcorpus-dev`, `fiqa-dev`, `cqadupstack-unix-test`) so we IMMEDIATELY reuse our Colab `Qwen3-4B` teacher logits without paying for re-scoring, enriches them with all v2 features (`LexicalV2`, `StaticV2` on `potion-retrieval-32M`, and optionally `MicroCross` 4.4M), and caches to `artifacts/v2/pools/`.
- **Multi-seed PySR evolution + polishing** (2 seeds, `niterations=80`, `maxsize=20`, both `margin_mse` and `logistic`) for:
  - `bm26_lexical_v2` (pure zero-neural!)
  - `bm26_nanohybrid_v2` (zero-transformer Static ColBERT!)
  - `bm26_microcross_v2` (4.4M TinyBERT-L2 + NanoHybrid fusion!)
- **Full 100%-query learned baselines** on identical v2 features: `Ridge`, `Pairwise Logistic`, `LightGBM Regressor`, `LightGBM LambdaRank` (fit on identical source train/dev, evaluated on 100% of queries!).
- **Full 100%-query zero-shot evaluation** reporting separately:
  - **Legacy-5** (`scifact`, `trec-covid`, `arguana`, `scidocs`, `cqadupstack-programmers`)
  - **Fresh-4** (100% untouched: `cqadupstack-physics`, `cqadupstack-stats`, `cqadupstack-english`, `cqadupstack-gaming`)
  - **Combined-9** macro NDCG@10, Recall@100, Candidate Oracle NDCG@10 (comparing BM25 top-50 vs BM25+Static top-150 union!), paired significance tests, and CPU latency!
  - Writes `artifacts/v2/report_v2.md` and `artifacts/v2/results_v2.json`.
- Expose clean subcommands under `bm26 v2` (`bm26 v2 run`, `bm26 v2 core`, `bm26 v2 eval`).

### 7. Thorough Unit Tests (`tests/test_v2.py`)
- Test `Core-A`, `Core-B` query gating & exact WAND upper-bound validity, `Pos2` stub suppression, `max_pass_bm25` + `pass_lift`, `ordered_prox`, `char4_residual` (zero for exact matches, positive for morphological variants), `StaticV2Scorer` residual MaxSim (zero for exact matches, positive for synonyms using a tiny deterministic stub), `StaticCorpusIndex` union deduplication + identical-ID exclusion, and end-to-end `v2_pipeline` synthetic smoke test.
