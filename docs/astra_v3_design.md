# BM26 v3 — Architecture proposal

My recommendation is to build v3 around **complementary evidence, larger source distillation, and residual neural fusion**.

The most promising opportunity is the combination of three different retrieval mechanisms.

- Lexical retrieval captures exact, localized, ordered evidence.
- Static retrieval captures inexpensive semantic correspondence.
- A small contextual cross-encoder resolves relationships that independent token embeddings cannot represent.

Each successive tier should inherit the previous tier's strongest frozen scorer and demonstrate incremental value through controlled ablation.

## 1. Define the breakthrough correctly

Using your existing Legacy-5 results, define the fraction of the Qwen gap closed as

\[
G(S)=\frac{S-0.4206}{0.5881-0.4206}.
\]

| System | NDCG@10 | Qwen gap closed |
|---|---:|---:|
| BM25 | 0.4206 | 0% |
| BM26-Lexical L3 | 0.4458 | 15.0% |
| NanoHybrid v2 | 0.4778 | 34.1% |
| NanoHybrid logistic v2 | 0.4842 | 38.0% |
| **NanoHybrid v3 target** | **0.5000** | **47.4%** |
| NanoHybrid stretch | 0.5100 | 53.4% |
| MicroCross target | 0.5400 | 71.3% |
| MicroCross target | 0.5500 | 77.3% |
| MicroCross stretch | 0.5700 | 89.2% |
| Qwen3-4B | 0.5881 | 100% |

Breaking 0.50 requires another **1.58 points** over your strongest zero-transformer result. That is ambitious enough to justify a substantial experiment, while remaining a credible research objective.

For MicroCross, 0.5462 and 0.5714 are the precise thresholds for closing 75% and 90% of the gap.

These are objectives, not performance predictions.

---

# TIER 1 — BM26-NanoHybrid v3

## 2. Keep Potion and add MRL as a complementary view

**Do not replace Potion yet.** Run the replacement as a controlled ablation.

The [MRL model card](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1) confirms its 1024-dimensional static architecture, Matryoshka training and substantial query-encoding speed advantage. Its retrieval-oriented training makes it particularly interesting alongside Potion.

There are two important qualifications.

- The advertised encoding speedup does not translate directly into end-to-end retrieval speedup.
- I could verify the MRL architecture and training datasets, but could not independently establish comprehensive BEIR decontamination from its [published training script](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1/blob/main/train.py). Record the precise supporting evidence before making that claim in a paper.

### Recommended feature budget

I inspected `src/bm26/static_v2.py`. You already have a surprisingly good implementation, including whole-word residual MaxSim, reusable passage norms and lexical-window alignment.

Preserve it. Add only three MRL columns initially.

| Feature | Recommendation | Purpose |
|---|---|---|
| `static_mrl_cos` | **Core** | Global semantic relevance |
| `static_mrl_best_pass_cos` | **Core** | Semantic relevance at lexical evidence |
| `static_mrl_res_maxsim` | **Core ablation** | Semantic recovery of missing terms |
| `static_mrl_max_win_cos` | Optional | Independently localized semantics |
| `static_mrl_lead_cos` | Defer | Likely redundant |
| `static_mrl_full_maxsim` | Diagnostic | Measure redundancy with coverage |
| `static_mrl_pass_maxsim` | Experimental | Expensive local token interaction |

This gives the initial search 19 features instead of 16.

### Why residual MaxSim is especially attractive

Let \(w_i\) denote query-term IDF mass, \(Z=\sum_i w_i\), and \(m_i\) indicate whether query term \(i\) appears exactly.

Define

\[
r_i=\max_{t\in d}\cos(e(q_i),e(t))
\]

and

\[
h_\theta(x)=
\operatorname{clip}\left(
\frac{x-\theta}{1-\theta},0,1
\right).
\]

Then

\[
R(q,d)=
\frac{\sum_i w_i(1-m_i)h_\theta(r_i)}{Z}.
\]

This is essentially your existing `residual_maxsim()`.

Define exact coverage using the same denominator,

\[
C=\frac{\sum_iw_im_i}{Z}.
\]

Assuming nonzero identical embeddings for exact matches, full thresholded IDF-MaxSim is simply

\[
\boxed{M_{\text{full}}=C+R.}
\]

Consequently, exposing all three quantities introduces algebraic redundancy.

**Important code-level finding:** `lexical_v2.py` currently normalizes `idf_cov` using known corpus terms, while `static_v2.py` normalizes residual evidence using all query-term mass. Introduce `idf_cov_all` with the shared denominator before relying on this identity.

### One additional feature worth testing

Cross-model residual agreement,

\[
R_{\cap}=
\frac{1}{Z}\sum_iw_i(1-m_i)
\sqrt{h_P(r_{Pi})h_M(r_{Mi})}.
\]

This rewards agreement on the **same missing query term**.

It is more informative than multiplying document-level residual scores, where the two models might explain entirely different terms.

Compute it inside the residual extraction pass. Retain it only if source ablations justify its cost.

---

## 3. Separate retrieval improvement from reranking improvement

Run a small factorial experiment.

| Pool | Candidates | Purpose |
|---|---|---|
| U0 | BM25@100 | Lexical control |
| U1 | BM25@100 ∪ Potion@50 | Existing v2 reference |
| U2 | BM25@100 ∪ MRL@50 | Replacement |
| U3 | BM25@100 ∪ Potion@25 ∪ MRL@25 | Equal retrieval budget |
| U4 | BM25@100 ∪ Potion@50 ∪ MRL@50 | Expanded recall |
| U5 | POS2@100 ∪ Potion@25 ∪ MRL@25 | Improved lexical first stage |

My preferred production hypothesis is **U3**. My preferred high-recall experiment is U4.

U4 can contain up to 200 documents, so measure actual union sizes.

For every pool, report source-dev:

- Recall@100 and recall over the entire union.
- Candidate oracle NDCG@10.
- Actual NDCG@10.
- Unique relevant documents contributed by each retriever.
- Mean and p95 candidate count.
- Retrieval and reranking latency separately.

First compare all feature combinations on the same U1 candidates. Then change retrieval pools with the scorer frozen.

Your existing 0.8121 oracle already suggests enormous reranking headroom. Increasing recall alone may yield relatively little.

---

## 4. Five monotone symbolic laws for NanoHybrid v3

I would seed the monotone grammar with these five candidates after your v2.1 experiment.

Use the following nonnegative inputs.

| Symbol | Definition |
|---|---|
| \(L\) | Frozen, nonnegative lexical v2.1 scorer |
| \(P\) | Positive-part Potion cosine |
| \(M\) | Positive-part MRL cosine |
| \(B\) | Positive-part MRL cosine at the best lexical passage |
| \(R\) | Mean residual evidence across both static models |
| \(C\) | Exact IDF coverage using all query-term mass |
| \(O\) | Ordered proximity |
| \(A\) | \(\sqrt{PM}\), global semantic agreement |

Use nonnegative fitted coefficients throughout.

### N6 — Consensus

\[
\boxed{S=L+a(P+M)+b\sqrt{PM}+cR}
\]

**3 fitted constants.**

Rewards both independent semantic contributions and agreement.

### N7 — Lexically grounded semantics

\[
\boxed{S=L+aM+bP+cB(1+dC)}
\]

**4 fitted constants.**

Local semantic evidence becomes more valuable when the document contains substantial exact evidence.

### N8 — Semantic completion

\[
\boxed{S=L+aA+b(C+R)+c\sqrt{BR}}
\]

**3 fitted constants.**

Combines exact coverage, semantic recovery and passage-level confirmation.

### N9 — Evidence interaction

\[
\boxed{S=L+aA+bR+cLA+dOB}
\]

**4 fitted constants.**

This is my first choice for a compact, interpretable interaction law.

For example,

\[
\frac{\partial S}{\partial L}=1+cA>0,
\qquad
\frac{\partial S}{\partial A}=a+cL\geq0.
\]

The score rewards simultaneous lexical and semantic strength without requiring a learned decision tree.

### N10 — Diminishing returns

\[
\boxed{
S=L+a\log(1+b(P+M))
+c\sqrt{LB}+dR_{\cap}
}
\]

**4 fitted constants.**

Controls increasingly redundant global semantic evidence while rewarding localized agreement.

### Grammar restrictions

Allow:

```python
add(x, y)
mul(nonnegative_x, nonnegative_y)
sqrt(nonnegative_x)
log1p(nonnegative_x)
positive_constant * x
```

Avoid unrestricted subtraction, division, negative coefficients and arbitrary powers.

Two integrity details matter here.

1. Certify monotonicity over the actual feature domains. Negative `ql_contrast` and raw cosine values need appropriate treatment.
2. Count inherited fitted constants. A four-constant fusion on top of a fitted lexical equation is a four-constant **fusion**, with additional inherited parameters.

These laws are coordinatewise monotone in extracted evidence. That does not automatically imply monotonicity under arbitrary document edits, because residual evidence can disappear when an exact match appears.

---

## 5. Yes, expand source distillation substantially

**I would authorize the larger Qwen3-4B distillation experiment.**

However, the 0.0064 logistic advantage does not establish that small-sample noise caused the difference. It could also reflect optimization quality, feature scaling, model capacity or symbolic search instability.

Investigate that with a learning curve.

| Experiment | Queries/source | Total queries | Scored pairs at 100/q |
|---|---:|---:|---:|
| Existing | 40 | 120 | 12,000 |
| D1 | 100 | 300 | 30,000 |
| D2 | 200 | 600 | 60,000 |
| **D3** | **300** | **900** | **90,000** |

Use nested query samples so the smaller experiments are strict subsets of the larger ones.

At 900 queries, sampling uncertainty from independent query variation would ideally shrink by approximately

\[
\sqrt{\frac{120}{900}}=0.365,
\]

or roughly a 2.74-fold improvement in precision, subject to heterogeneity and query dependence.

### The most important implementation issue

Your current `config.py` sets:

```python
max_train_rows = 25_000
```

And `evolve.py::build_distillation_data()` subsamples complete queries to respect that limit.

**You could spend GPU credits generating 90,000 labels and silently discard most of them during PySR training.**

For v3, use a budget covering the realized document rows, for example:

```python
PySRConfig(
    max_train_rows=200_000,
    niterations=120,
    maxsize=24,
    seeds=(42, 43, 44, 45, 46),
    losses=("margin_mse", "logistic"),
)
```

If search becomes too expensive, use balanced query subsets for discovery and rescore the entire symbolic hall of fame on the full training set.

### Teacher pool construction

Sample approximately 100 documents per query from the expanded source union, with deterministic deduplication and backfilling.

| Selection mechanism | Initial quota |
|---|---:|
| BM25 | 30 |
| POS2 | 15 |
| Potion | 15 |
| MRL | 15 |
| Frozen NanoHybrid | 15 |
| Retriever disagreements | 10 |

Include source-train judged positives where appropriate, recording forced inclusion separately. Never inject judged positives into validation retrieval.

For the teacher, retain raw log-odds and use identical prompting and truncation across all experiments.

### Colab budget

Run a representative 50-query pilot first. Measure pairs/second by length bucket, compute units/hour and peak VRAM.

For 90,000 pairs:

| Measured throughput | GPU hours |
|---:|---:|
| 1 pair/s | 25.0 |
| 3 pairs/s | 8.3 |
| 5 pairs/s | 5.0 |
| 10 pairs/s | 2.5 |

Actual compute-unit consumption equals GPU hours multiplied by the observed unit rate. I would not commit all 997 units before measuring that pilot.

### Critical selection change

Your `V2Config` currently defaults to:

```python
dev_pools = "cached"
```

Change v3 to:

```python
dev_pools = "union"
```

Use teacher labels for discovery and real source-dev relevance judgments for selection. Keep query weighting balanced across datasets.

For polishing, prefer train or cross-fitted train folds, reserving source-dev for selecting frozen candidates.

---

## 6. Make the <20 ms CPU constraint real

The dominant risk is memory bandwidth.

A million documents represented by 1024-dimensional float32 MRL vectors require approximately 4.1 GB. A brute-force scan at 50 GB/s would require approximately 82 ms just to read the vectors.

The model's fast encoding cannot overcome that bound.

### Recommended serving architecture

| Component | Production configuration |
|---|---|
| Lexical retrieval | Existing inverted index and pruning |
| MRL retrieval | 128/256-dimensional MRL prefix, ANN |
| Potion retrieval | ANN or existing index, benchmark both |
| Global reranking | Full 1024-dimensional cached vectors |
| Local reranking | Cached passage vectors |
| Residual MaxSim | Batched unique candidate terms |
| Symbolic fusion | Compiled vectorized equation |

Test MRL dimensions of 128, 256, 512 and 1024 on source-dev. Renormalize after truncation.

One opportunity in `static_v2.py` is `_passage_cosines()`, which currently performs a complete vocabulary-table multiplication per query. With two models, benchmark that against cached normalized passage vectors and candidate-only token scoring.

### Proposed latency budget

| Stage | Target ms/q |
|---|---:|
| Lexical retrieval | 3 |
| Dual static retrieval | 5 |
| Lexical feature extraction | 4 |
| Global and local static features | 3 |
| Residual MaxSim | 4 |
| Fusion and sorting | 1 |
| **Total** | **20** |

These are engineering budgets, not measured results.

Report batch-one wall-clock p50 and p95, CPU model, thread count, corpus size, index memory, warm-up policy and index build cost. Include retrieval and feature extraction in the headline latency.

---

# TIER 2 — BM26-MicroCross v3

## 7. The critical issue with `micro_ce_z`

I inspected both `micro_v2.py` and `v2_pipeline.py`.

You already compute and retain:

```python
frame["micro_ce"] = micro.score_pairs(pairs)
frame["micro_ce_z"] = zscore_by_query(...)
```

But `MICROCROSS_V2_FEATURES` exposes only `micro_ce_z`.

This was a reasonable initial design. Query standardization stabilizes the numerical scale presented to symbolic regression.

It also removes potentially useful information.

### Mathematical analysis

For query \(q\), let raw CE logits be \(l_i\). Define

\[
z_i=\frac{l_i-\mu_q}{\max(\sigma_q,\epsilon)}.
\]

Ignoring the numerical floor, for any \(a>0\) and \(b\),

\[
z(al+b)=z(l).
\]

Thus z-scoring destroys two degrees of freedom per query:

- Absolute logit location.
- Absolute logit dispersion.

It preserves ordering and relative standardized margins.

Consider:

| Document | Query A | Query B |
|---|---:|---:|
| 1 | 0.01 | 10 |
| 2 | 0.00 | 0 |
| 3 | −0.01 | −10 |

Both produce:

\[
z=[1.225,0,-1.225].
\]

A nearly tied decision and a strongly separated decision receive identical normalized evidence.

Whether that separation represents actual reliability must be tested on source data. Neural logits are not automatically calibrated confidence estimates.

### What happens during fusion?

Suppose:

\[
S_i=H_i+\lambda z_i,
\]

where \(H_i\) is NanoHybrid.

Then

\[
S_i-S_j =
H_i-H_j+
\frac{\lambda}{\sigma_q}(l_i-l_j).
\]

The effective raw-logit coefficient is

\[
\boxed{\lambda_{\mathrm{eff}}=\frac{\lambda}{\sigma_q}.}
\]

This means z-only fusion amplifies neural disagreements on flat queries and suppresses them on high-dispersion queries.

That may be exactly the wrong behavior when neural dispersion correlates positively with reliability.

### Compare the available transformations

| Representation | Preserves rank | Preserves raw margins | Preserves absolute location | Candidate-dependent |
|---|---|---|---|---|
| Raw logit | Yes | Yes | Yes | No |
| Sigmoid | Yes* | Nonlinearly | Yes | No |
| Softplus | Yes* | Nonlinearly | Yes | No |
| Z-score | Yes | Standardized only | No | Yes |
| Logit minus maximum | Yes | Yes | No | Yes |
| Softmax | Yes* | Recoverable via log ratios | No | Yes |
| Rank percentile | Yes | No | No | Yes |

\*Mathematically, with finite-precision saturation possible.

### My recommended CE feature set

```python
micro_ce_logit
micro_ce_z
micro_ce_margin
```

with

\[
m_i=l_i-\max_jl_j.
\]

Additionally, compute query-level diagnostics:

```python
micro_ce_std
micro_ce_top_gap
micro_ce_entropy
```

Do not expose all of them to PySR immediately.

Raw logits and max-centered margins give identical rankings under additive linear fusion because their difference is query-constant. Including both becomes meaningful when nonlinear interactions are allowed.

**My primary experiment would use raw logit + z-score.**

Test margin-based nonlinear fusion separately.

---

## 8. ModernBERT integration

The [32M model card](https://huggingface.co/christianengel/rerank-mini-32m) confirms the ModernBERT architecture, 8,192-token capacity, Qwen3-Reranker-8B distillation and a training curriculum extending to 4,096 tokens. It also reports SHA-256 deduplication against evaluation sets.

That last distinction matters. Supporting 8,192 tokens architecturally does not establish equal effectiveness throughout that range.

The [17M checkpoint](https://huggingface.co/christianengel/rerank-mini-17m) should enter the same evaluation protocol. I could verify its listing and parameter count, but could not independently inspect its complete model card.

Your current constructor has two settings that require attention:

```python
batch_size = 256
max_length = 512
```

Make both configurable per model.

Use:

```python
max_length = 8192
activation_fn = torch.nn.Identity()
```

Combine this with length-bucketed, token-budgeted batching. A fixed batch of 256 long sequences could exhaust available memory.

Run source-only context ablations at 512, 2048, 4096 and 8192 tokens. Record query truncation, document truncation and total pair lengths.

The v2 TinyBERT failure is consistent with truncation and distribution mismatch, but the existing dataset-level scores alone cannot establish causality. This experiment can distinguish those explanations.

---

## 9. Design fusion around the standalone neural baseline

This is the most important architectural recommendation for Tier 2.

**Treat the neural reranker as the base ranking and learn a constrained hybrid correction.**

Let:

- \(l\) be the raw CE logit.
- \(z\) be its query-standardized version.
- \(H\geq0\) be the frozen NanoHybrid v3 scorer.
- \(L\geq0\) be lexical evidence.
- \(A\geq0\) be cross-model semantic agreement.
- \(p=\sigma(l/T)\).

### M6 — Raw residual fusion

\[
\boxed{S=l+aH}
\]

One fitted constant.

This is the mandatory simple baseline. It may prove difficult for more complicated expressions to beat.

### M7 — Dual-scale residual fusion

\[
\boxed{S=l+az+bH}
\]

Two fitted constants.

Its within-query differences satisfy:

\[
\Delta S=
\left(1+\frac{a}{\sigma_q}\right)\Delta l+
b\Delta H.
\]

This interpolates between raw-margin and standardized-margin behavior.

### M8 — Neural-semantic confirmation

\[
\boxed{S=l+aH+bpA+cL}
\]

Three fitted constants with fixed \(T=1\), four if temperature is fitted.

\[
\frac{\partial S}{\partial l}
=
1+\frac{bA}{T}p(1-p)>0.
\]

A strong contextual score receives additional support when static retrieval agrees.

### M9 — Margin-sensitive correction

Define

\[
u_i=\exp\left(\frac{l_i-l_{\max}}{T}\right).
\]

Then

\[
\boxed{S_i=l_i+aH_i+bH_iu_i}
\]

Three fitted constants including temperature.

The interaction concentrates hybrid evidence among plausible neural contenders.

### M10 — Triple agreement

\[
\boxed{
S=l+az+bH+c\sqrt{pL}+d\sqrt{pA}
}
\]

Four fitted constants with fixed temperature.

All evidence enters monotonically, conditional on query-level normalization statistics.

My preferred testing order is:

**M6 → M7 → M8 → M9 → M10.**

Make PySR compete against these deliberately strong, low-complexity laws.

---

## 10. Can we mathematically guarantee strict neural improvement?

**No universal guarantee is possible.** A standalone neural reranker could already produce the optimal ranking for a query, or the hybrid features could contain no additional relevance information.

But we can guarantee three useful properties.

### Guarantee A — Baseline containment

For

\[
S=l+\lambda H,\qquad \lambda\geq0,
\]

the standalone reranker is recovered exactly at \(\lambda=0\).

Therefore, if selection includes zero,

\[
\max_{\lambda\geq0}
\operatorname{NDCG}_{dev}(l+\lambda H)
\geq
\operatorname{NDCG}_{dev}(l).
\]

This guarantee applies to the selection set only.

You already have the ideal mechanism in `objectives.py`:

```python
affine_ndcg_sweep(...)
```

It enumerates ranking crossover intervals for affine scores. Reuse it to select \(\lambda\), explicitly evaluating the zero endpoint and deterministic ties.

### Guarantee B — Bound neural ranking disruption

For two documents with \(l_i>l_j\), hybrid fusion can reverse them only if

\[
\lambda(H_j-H_i)>l_i-l_j.
\]

If \(H\in[0,1]\), then

\[
l_i-l_j>\lambda
\implies S_i>S_j.
\]

This gives a useful certificate. Large neural margins are protected, and hybrid evidence can resolve close decisions.

A source-fitted or analytically bounded monotone transformation of \(H\) makes this straightforward.

### Guarantee C — Predeclare genuine synergy

For each model size, require:

\[
\Delta_{\mathrm{syn}}=
NDCG@10_{\mathrm{fusion}}
-
NDCG@10_{\mathrm{CE}}>0.
\]

Run a paired, dataset-balanced significance test against the corresponding standalone CE.

My proposed publication criteria:

- Positive macro improvement.
- Paired 95% confidence interval excluding zero.
- Holm-adjusted significance for the two primary model-size comparisons.
- Identical candidate sets, tokenization, context lengths and checkpoints.
- Report individual dataset effects and query-level win/tie/loss counts.

A positive but statistically inconclusive result should be reported as such.

### Mandatory report rows

| System | Purpose |
|---|---|
| BM25 | Reference |
| Frozen NanoHybrid v3 | Zero-transformer baseline |
| `micro_ce_raw_17m` | **Standalone neural baseline** |
| `micro_ce_raw_32m` | **Standalone neural baseline** |
| `micro_ce_z_17m` | Ranking equivalence check |
| `micro_ce_z_32m` | Ranking equivalence check |
| `micro_raw_plus_nano_17m` | Linear residual baseline |
| `micro_raw_plus_nano_32m` | Linear residual baseline |
| `microcross_v3_17m` | Symbolic fusion |
| `microcross_v3_32m` | Symbolic fusion |
| Pairwise logistic fusion | Learned comparator |
| Qwen3-4B | Large-model reference |

Your current `_aggregate()` tests every system against BM25. Extend it to support explicitly designated paired reference systems.

Beating BM25 cannot establish neural fusion synergy.

---

# 11. Cascade design and the latency frontier

**Absolutely test the cascade.** It may be the most commercially useful v3 configuration.

```text
Query
  │
  ├── BM25 / POS2
  ├── Potion
  └── MRL
        │
        ▼
  Candidate union
        │
        ▼
  NanoHybrid v3
        │
        ▼
      Top-K
        │
        ▼
  ModernBERT 17M / 32M
        │
        ▼
  Monotone residual fusion
        │
        ▼
      Top-10
```

Use the following preregistered source-dev grid.

| K | CE pairs vs 150 | Ideal CE-only speedup |
|---:|---:|---:|
| 10 | 6.7% | 15× |
| 20 | 13.3% | 7.5× |
| **30** | **20%** | **5×** |
| 50 | 33.3% | 3× |
| 75 | 50% | 2× |
| 100 | 66.7% | 1.5× |
| Full | 100% | 1× |

### Real end-to-end speedup

Let \(T_N\) be NanoHybrid latency and \(t_C\) the mean neural cost per document.

\[
T(K)=T_N+Kt_C.
\]

Then

\[
\operatorname{speedup}(K)=
\frac{T_N+150t_C}{T_N+Kt_C}.
\]

For an illustrative \(T_N=15\) ms:

| CE cost/document | Full 150 | K=30 | Speedup |
|---:|---:|---:|---:|
| 0.5 ms | 90 ms | 30 ms | 3.0× |
| 1 ms | 165 ms | 45 ms | 3.67× |
| 2 ms | 315 ms | 75 ms | 4.20× |
| 4 ms | 615 ms | 135 ms | 4.56× |

These are analytical examples. Actual batching and sequence lengths will alter the curve.

### Measure the cascade ceiling first

For NanoHybrid's top-\(K\) set \(C_K\),

\[
O_K(q)=\frac{IDCG@10(C_K)}{IDCG@10(q)}.
\]

Every reranker restricted to \(C_K\) satisfies

\[
NDCG@10(q)\leq O_K(q).
\]

Compute this for every \(K\) before investing in neural inference.

Also measure:

- Relevant-document retention.
- Full-CE top-10 retention.
- Full-fusion top-10 retention.
- Actual cascade NDCG loss.
- CPU p50/p95 latency.

### Important cascade pitfall

If you precompute CE logits on the entire union, you can simulate all smaller cascades cheaply.

However, recompute the following **within each selected top-\(K\)**:

```python
micro_ce_z
micro_ce_margin
micro_ce_softmax
micro_ce_entropy
```

Using full-union statistics in a simulated top-30 cascade gives the cascade access to neural information from documents it would never score during deployment.

For each \(K\), compare standalone CE and fusion on exactly the same selected documents. Compare the cascade separately against full-union CE.

My suggested source-dev operating criterion is the smallest \(K\) whose estimated NDCG loss against full fusion is within a preregistered 0.002 tolerance, supported by a paired noninferiority analysis.

---

# 12. Implementation roadmap for your existing repository

I would preserve v2 and add versioned modules.

| File | Change |
|---|---|
| `config.py` | Add NanoHybrid v3 and MicroCross v3 feature groups |
| `static_v3.py` | MRL adapter, dual extraction, shared-denominator residuals |
| `micro_v3.py` | ModernBERT configurations, contextual features, token-budget batching |
| `grammar.py` | Domain-aware monotone primitives and conservative constant counting |
| `objectives.py` | Reuse affine sweep for residual fusion |
| `evolve.py` | Larger query-balanced discovery and full-data rescoring |
| `baselines.py` | Standalone raw CE and linear residual systems |
| `v3_pipeline.py` | Factorial pools, frozen scorers and cascade simulation |
| `metrics.py` | CE-reference paired tests and cascade oracle |
| `tests/test_v3.py` | Invariants, monotonicity, leakage and candidate parity |

Do not assume the MRL checkpoint can be loaded through your existing Model2Vec-specific `StaticV2Scorer`. Implement a common static backend interface and verify tokenizer, pooling and normalization parity against the reference Sentence Transformers encoder.

### Essential regression tests

```python
test_raw_ce_and_z_have_identical_rankings()
test_full_maxsim_equals_coverage_plus_residual()
test_zero_fusion_weight_recovers_raw_ce()
test_monotone_expression_domains()
test_cascade_statistics_use_only_top_k()
test_standalone_and_fusion_share_candidates()
test_mrl_reference_encoder_parity()
test_distillation_retains_requested_query_count()
test_source_selection_never_loads_target_data()
test_legacy_evaluation_never_loads_fresh()
```

### Scientific isolation

One particularly important repository finding is that `v2_pipeline.py::evaluate()` automatically includes both Legacy and Fresh datasets.

For v3, explicitly separate the commands and use:

```python
fresh_datasets = ()
```

during Legacy evaluation. Add a hard assertion on allowed dataset identities before any dataset loader executes.

Your existing source configuration also uses `cqadupstack-android/test` for training and `cqadupstack-unix/test` for development. Document those as deliberately repurposed source partitions. If strict native train/dev-only selection is required, replace them with eligible native source splits.

Freeze and hash:

- Dataset identities and partitions.
- Model revisions and tokenizer revisions.
- Candidate-generation configuration.
- Feature transformations.
- Symbolic expressions and constants.
- Neural context length.
- Cascade \(K\).
- Significance hypotheses.
- Hardware benchmarking protocol.

Once frozen, evaluate Legacy-5 without using its results for subsequent selection. Given that Legacy-5 has already informed the research direction, describe it transparently as an existing development benchmark. Fresh-4 remains untouched for independent confirmation.

---

# 13. Recommended experiment order

| Priority | Experiment | Expected scientific value |
|---:|---|---|
| 1 | Finish v2.1 monotone candidates | Establish strongest inherited scorer |
| 2 | Standalone 17M/32M on source unions | Establish true neural ceiling |
| 3 | MRL global and passage cosine on fixed U1 | Isolate complementary static evidence |
| 4 | Dual residual and agreement features | Test semantic completion |
| 5 | U2–U5 candidate experiments | Separate recall and ranking gains |
| 6 | Qwen3-4B D1–D3 learning curve | Resolve training-data limitations |
| 7 | N6–N10 and monotone PySR | Discover compact NanoHybrid laws |
| 8 | M6–M10 against standalone CE | Demonstrate hybrid synergy |
| 9 | Cascade \(K\) frontier | Optimize production architecture |
| 10 | Freeze and evaluate Legacy-5 | Final benchmark |

One final reporting detail matters. The 125×–236× parameter reduction refers to the **contextual reranker alone**. A complete dual-static MicroCross system also contains approximately 63M static embedding parameters, plus indexes. Report contextual parameters, total learned parameters, index memory and measured CPU latency separately.

## My architectural bets

**NanoHybrid v3**

\[
\boxed{
L+a\sqrt{PM}+bR+cL\sqrt{PM}+dOB
}
\]

Dual static retrieval, complementary residual semantics, four fitted fusion constants, and a source-selected retrieval budget.

**MicroCross v3**

\[
\boxed{
l+az+bH+c\sigma(l)A
}
\]

A raw neural ranking anchor, standardized relative evidence, frozen NanoHybrid evidence and semantic confirmation.

**Production configuration to test first**

BM25@100 ∪ Potion@25 ∪ MRL@25 → NanoHybrid v3 → top-30 → ModernBERT-17M → residual fusion.

The strongest potential research contribution is demonstrating that a compact, interpretable symbolic retrieval law retains statistically significant incremental value even after introducing a capable contextual reranker.

That would establish BM26 as a genuine complementary ranking architecture across both zero-transformer and neural retrieval regimes.

I inspected the existing source implementation and model documentation for this proposal. I did not run evaluations, modify repository files, or inspect Fresh-4 results.