# BM26 v2 — Discover the next lexical ranking law

My strongest recommendation is to change what BM26 is searching for.

**Discover a corpus-adaptive, analytically WAND-safe ranking law that captures neural relevance using only statistics already available in a conventional inverted index.**

The scientific contribution should be the law itself. PySR and Qwen are the discovery machinery.

After reading `implementation_spec.md`, the Round 1 audit, and the current `index.py`, `teacher.py`, and `config.py`, I would make five upgrades, in this order.

| Priority | Upgrade | Potential impact | Effort |
|---|---|---|---|
| P0 | Packed inverted index and compiled equation evaluator | Transform experimental throughput | Medium |
| P0 | Burstiness-aware and DFR-inspired search space | Highest potential for a genuinely new ranking law | Low |
| P0 | Teacher parity and saturation audit | Prevent corrupted distillation targets | Low |
| P1 | Full-index constant polishing and constrained evolution | Close the gap between distillation and retrieval | Medium |
| P1 | Formula compiler, pruning certificate, portable implementations | Make BM26 adoptable worldwide | Medium |

No web search used. The performance and effectiveness predictions below are research hypotheses, not measured results.

---

# 1. The primitives — What BM25 is missing

BM25 essentially assumes that every term shares the same saturation curve, conditioned on document length.

That is an unnecessarily strong assumption.

A term occurring five times in a document where it normally occurs once carries different evidence from a term occurring five times where it normally occurs twelve times.

**The biggest opportunity is learning how saturation should depend on collection statistics.**

## 1.1 Ranked primitives

| Rank | Primitive | Additional storage | Portability | Expected transfer |
|---|---|---:|---|---|
| 1 | Conditional term burstiness | 1 scalar/term | Excellent | High |
| 2 | DFR-style normalized surprise | None beyond corpus statistics | Excellent | High |
| 3 | Position-decayed frequency | 1 scalar/posting | Moderate | Medium–high |
| 4 | Document verbosity | 1 scalar/document | Moderate | Medium |
| 5 | Residual IDF | 1 scalar/term | Excellent | Medium–low |

The ranking reflects my prior for **cross-domain generalization**, not an empirical BEIR result.

### #1 — Conditional burstiness

Define

\[
\mu_t=\frac{ctf_t}{df_t},\qquad
B_t=\log\mu_t.
\]

Because every matching document contains the term at least once, \(\mu_t\ge1\).

I would expose three alternatives in separate search runs:

\[
B_t,\qquad
\frac{tf}{\mu_t},\qquad
\frac{tf-1}{\mu_t}.
\]

The third is particularly interesting. It separates matching from repetition.

Consider this candidate family:

\[
\boxed{
s(t,d)=I_t\left[
1+\alpha
\frac{tf-1}
{tf-1+\beta\mu_t L_d^\gamma}
\right]
}
\]

where \(L_d=dl/\overline{dl}\), and all parameters are positive.

Properties:

- The first occurrence earns full coverage credit.
- Subsequent occurrences face term-specific saturation.
- Repetition of naturally bursty terms receives less additional credit.
- The contribution is bounded by \(I_t(1+\alpha)\).
- Only existing collection statistics are required.

One weakness is that singleton matches receive no length normalization. I would explicitly test a length-normalized coverage component alongside this family.

**This is my favorite research direction for BM26.**

### #2 — DFR-inspired surprise

Introduce the normalized term frequency

\[
x=tf\log\left(1+\frac{c}{L_d}\right).
\]

Then search over these distinct response families:

\[
\begin{aligned}
g_{\text{Okapi}}(x)&=\frac{x}{k+x}\\
g_{\text{LGD-like}}(x)&=\log(1+x/\lambda_t)\\
g_{\text{root}}(x)&=\sqrt{x}\\
g_{\text{hyperbolic}}(x)&=\frac{x}{\sqrt{k^2+x^2}}
\end{aligned}
\]

with

\[
\lambda_t=\frac{ctf_t}{N}.
\]

The LGD-like expression is a search primitive. Implement canonical LGD, DFR and SPL separately as named baselines with their exact definitions.

Why this matters:

- Okapi assumes eventually negligible additional evidence.
- Logarithmic surprise retains diminishing evidence indefinitely.
- Hyperbolic saturation provides a different curvature and tail.

Let the data decide which assumption transfers.

**Do not blindly multiply every DFR expression by IDF.** Collection surprise already contains rarity information. Doubling that signal can overweight rare terms.

### #3 — Position-decayed frequency

Your proposed primitive is good:

\[
P_{td}=\sum_{p\in P(t,d)}
\frac{\tau}{\tau+p}.
\]

I would additionally expose the dimensionless quantity

\[
E_{td}=\frac{P_{td}}{tf}\in(0,1].
\]

It represents average occurrence earliness, separating positional evidence from frequency.

Test

\[
tf_{\mathrm{eff}}=(1-\rho)tf+\rho P_{td},
\qquad 0\le\rho\le1.
\]

This is safer than replacing raw TF completely.

Implementation:

- Compute at indexing time using original positions.
- Keep title and body conventions explicit.
- Quantize \(E_{td}\) to `uint8`.
- Reconstruct \(P_{td}\approx tf\cdot E_{td}/255\) when the stored value is the integer code.
- Freeze \(\tau=32\) initially.

The concern is transfer. Early evidence is valuable in abstracts, news and passages, but less reliable in arguments and long documents.

Also, **zero-join does not imply stock Lucene Similarity compatibility**. Custom posting statistics require index-time encoding or custom scoring infrastructure.

### #4 — Verbosity

Raw verbosity

\[
V_d=\frac{dl}{|\operatorname{unique}(d)|}
\]

is confounded by length through vocabulary growth.

A better decomposition is

\[
dl=U_dV_d,
\]

where \(U_d\) is document scope and \(V_d\) is repetition.

Try learning

\[
L_{\mathrm{eff}}=
\left(\frac{U_d}{\overline U}\right)^a
\left(\frac{V_d}{\overline V}\right)^b.
\]

This allows BM26 to distinguish long documents covering many concepts from long documents repeating the same concepts.

Interesting research ablation, but I would keep it outside the primary portable search.

### #5 — RIDF

Your definition is mathematically sensible:

\[
RIDF_t=
I_t+\log(1-e^{-ctf_t/N}).
\]

However, for rare terms, ignoring smoothing,

\[
RIDF_t
\approx
\log\frac{N}{df_t}+
\log\frac{ctf_t}{N}
=
\log\mu_t.
\]

**RIDF and log burstiness become nearly the same feature for rare terms.**

Avoid wasting symbolic search capacity on both simultaneously. RIDF also needs careful handling of negative values and numerical stability via `expm1`.

## My exact primitive selection

Implement these two search tracks:

| Track | Inputs |
|---|---|
| **BM26-Core** | \(tf,I,L,\log(ctf/df)\), with DFR normalization operators |
| **BM26-Pos** | Core plus \(P_{td}\) |

Keep the original three-input BM26-T as a mandatory control.

The headline result should come from Core if its effectiveness is competitive. That gives you the strongest deployment story.

---

# 2. The engine — Make millions of ranking experiments feasible

The current `index.py` still stores Python positional dictionaries, sets, individual posting arrays, and float64 frequencies. It also constructs an intermediate dictionary of posting tuples.

That architecture should remain available as a correctness reference. Build a separate packed engine for research.

## 2.1 Term-major CSR

Use **terms as rows and documents as columns**.

```python
@dataclass(frozen=True, slots=True)
class PackedIndex:
    indptr: NDArray[np.uint32]    # V + 1
    docids: NDArray[np.uint32]    # P
    tf: NDArray[np.uint16]        # P
    dl_ratio: NDArray[np.float32] # N
    idf: NDArray[np.float32]      # V
    burst: NDArray[np.float32]    # V
```

Here \(P\) is the number of distinct term-document pairs.

Each posting list is a contiguous slice:

```python
a, b = indptr[t], indptr[t + 1]
docs = docids[a:b]
freq = tf[a:b]
```

No Python object per posting. No positional data in the hot path.

### Memory budget

For an illustrative \(P=20\) million, \(V=500{,}000\), \(N=171{,}000\):

| Structure | Memory |
|---|---:|
| Posting document IDs | 80 MB |
| Posting TF | 40 MB |
| Posting offsets | 2 MB |
| IDF + burstiness | 4 MB |
| Document lengths | 0.7 MB |
| Optional quantized early evidence | 20 MB |
| Working buffers | ~5 MB |
| **Numeric subtotal** | **~152 MB** |

That leaves substantial room for vocabulary and identifiers under 400 MB.

These are illustrative counts. The actual gate should be measured peak RSS, including construction and retained Python objects, with a separate baseline for the Python runtime. A loaded 4B teacher obviously needs a separate memory budget.

### Construction

1. Stream documents in deterministic external-ID order.
2. First pass computes vocabulary, DF, CTF and document lengths.
3. Prefix-sum DF into `indptr`.
4. Allocate packed arrays.
5. Second pass fills posting lists using per-term cursors.
6. Persist arrays as `.npy` files and reopen using `mmap_mode="r"`.
7. Keep positional features in a separate cold index for BM26-D.

Check integer overflow explicitly. Never silently clip frequencies.

Sorting documents by external ID also makes integer document IDs a deterministic tie-break key.

## 2.2 The crucial optimization — Compile the expression

NumPy is excellent for correctness. Arbitrary nested PySR expressions create temporaries and repeatedly traverse posting lists.

Generate a fused evaluator from a whitelisted expression AST using Numba, C++, Rust or Julia.

```python
for t in query_terms:
    I = idf[t]
    B = burst[t]
    for j in range(indptr[t], indptr[t + 1]):
        d = docids[j]
        scores[d] += equation(tf[j], I, dl_ratio[d], B)
```

Inside the compiled kernel:

- Hoist term-only subexpressions.
- Precompute document-only subexpressions.
- Fuse arithmetic into one posting traversal.
- Use per-worker score buffers.
- Parallelize across queries.
- Compile constants as runtime parameters during polishing.
- Avoid unsafe algebraic reassociation until ranking parity is tested.

Use generation stamps and a touched-document list to avoid clearing or scanning all \(N\) scores for sparse queries.

For dense queries, benchmark a simple contiguous reset. It may be faster.

For exact top-k, use a compiled size-10 min-heap or partition with explicit cutoff-tie resolution. The current `argpartition` followed by score-only sorting does not guarantee deterministic cutoff ties.

## 2.3 Can 500 queries run in two seconds?

**Yes, as a workload-specific optimization target. No, as a guarantee for arbitrary equations and queries.**

The workload is

\[
M=\sum_q\sum_{t\in U(q)}df_t.
\]

For example:

| Posting visits | Required throughput for 2 s |
|---:|---:|
| 10 million | 5M/s |
| 50 million | 25M/s |
| 200 million | 100M/s |
| 1 billion | 500M/s |

The first two are reasonable targets for optimized compiled kernels on a suitable CPU. The last is a very different problem.

TREC-COVID itself has 50 standard BEIR queries. Define the 500-query workload explicitly, distinguish repeated-query throughput from distinct-query throughput, and report both.

Benchmark warm evaluation separately from compilation, indexing and model loading.

## 2.4 The real accelerator — Query-specialized posting cache

For repeated evaluation of different equations, precompute a sparse execution plan over the union of source-dev query terms.

```text
query_offsets
query_term_ids
posting_ranges
candidate_doc_ids
local_doc_mapping
```

Remap matching documents to compact query-local IDs when beneficial.

This preserves **full-index retrieval** because every matching document remains eligible. It does not freeze BM25 candidates.

Avoid duplicating posting features for every query unless the measured memory budget permits it.

## 2.5 Constant polishing — Optimize ranking directly

PySR's optimized constants minimize a surrogate loss. The published constants should be selected against retrieval effectiveness.

\[
\theta^*=
\arg\max_\theta
\frac1{|\mathcal D|}
\sum_{D\in\mathcal D}
\operatorname{NDCG@10}_D(f_\theta).
\]

I would implement:

1. Retain 10–20 structurally distinct equations.
2. Remove redundant global positive score multipliers.
3. Restrict to 2–4 identifiable constants.
4. Evaluate 32–64 bounded Sobol initializations.
5. Refine promising regions with bounded Powell or small-population CMA-ES.
6. Round constants to 2–3 significant digits.
7. Select the simplest rounded equation within the existing 0.002 tolerance.

NDCG is piecewise constant. Nelder-Mead and Powell can stall on flat regions, so multistart exploration matters more than optimizer sophistication.

### A genuinely interesting algorithmic contribution

For equations affine in one constant,

\[
S_d(\alpha)=A_d+\alpha B_d,
\]

document order changes only at

\[
\alpha_{ij}=\frac{A_j-A_i}{B_i-B_j}.
\]

This enables **exact one-dimensional NDCG polishing**.

For \(\alpha\in[l,h]\), compute

\[
U_d=\max(S_d(l),S_d(h)),
\quad
L_d=\min(S_d(l),S_d(h)).
\]

Let \(T\) be the tenth-largest \(L_d\). Any document with \(U_d<T\) can never enter the top ten anywhere in the interval.

Discard it safely. Enumerate crossings among survivors, evaluate intervals and exact ties, and aggregate NDCG changes across queries.

This gives a globally optimal coordinate update over the bounded interval, subject to numerical handling of crossings. Use it when the survivor set is small enough.

**That algorithm is potentially publishable alongside the discovered equation.**

### Preventing overfitting

The current spec already uses source-dev for selection. Adding hundreds of optimization trials increases selection bias.

Use three independent source partitions:

- **Discovery** for teacher distillation and PySR.
- **Polish** for constant optimization.
- **Selection** for choosing the final equation once.

Also perform NFCorpus → FiQA and FiQA → NFCorpus transfer checks.

Never optimize constants on SciFact, TREC-COVID or ArguAna. Give tuned classical baselines comparable optimization budgets.

---

# 3. Qwen and PySR — Make symbolic discovery actually discover

## 3.1 Qwen audit

The current `teacher.py` is already considerably better than the original specification in several respects. It accounts for vLLM API changes, explicitly constructs the prompt, and computes an FP32 output-head difference in the Transformers fallback.

I would add four mandatory gates.

### Gate A — Token-level backend parity

The intended serialized prompt is:

```text
<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
<Instruct>: {instruction}
<Query>: {query}
<Document>: {document}<|im_end|>
<|im_start|>assistant
<think>

</think>

```

Verify the actual final token sequence consumed by vLLM against the Transformers reference.

The current code passes query and document prompt fragments separately to `.score()`. Depending on the installed backend's preprocessing, this can introduce separators, duplicated special tokens or different boundary tokenization.

Do not assume that concatenating the strings and scoring the pair are equivalent.

Pin the model revision, tokenizer revision and vLLM version.

### Gate B — Probability recovery

The actual desired target is

\[
z=\ell_{\text{yes}}-\ell_{\text{no}}.
\]

When the backend returns precisely \(p=\sigma(z)\),

\[
z=\log p-\log(1-p).
\]

But the current `1e-7` clipping only provides a finite surrogate beyond approximately \(\pm16.1\).

**Clipping cannot recover saturated logits.**

On a fixed source-only audit sample, log:

- Fraction of exact zeros and ones.
- Fraction clipped.
- Rank correlation against the causal-LM reference.
- Pairwise disagreement rate.
- Absolute logit differences on unsaturated examples.

Prefer directly obtaining pre-sigmoid margins when the backend supports them. Otherwise recover saturated examples through the reference implementation or treat them as censored observations.

### Gate C — Calibration

Avoid arbitrary generation temperatures. This is discriminative yes/no scoring.

For distillation, use

\[
y_i=\frac{z_i-\operatorname{median}(z_q)}
{\max(1.4826\,MAD(z_q),s_{\min})}.
\]

Compare this robust normalization against the existing z-score approach.

For pairwise confidence, use

\[
w_{ij}=
\tanh\left(\frac{|z_i-z_j|}{2T}\right)
|D(r_i)-D(r_j)|.
\]

Choose \(T\) using source data only. Normalize weights per query.

This separates teacher ranking from teacher confidence.

### Gate D — ArguAna and long queries

The current defaults of 512 total tokens and 128 query tokens are aggressive for argument retrieval.

Test a fixed long-input policy:

- 1,024 total tokens.
- Up to 448 query tokens.
- Reserve at least 384 document tokens where available.
- Head-tail query truncation.
- Preserve the complete assistant suffix.
- Verify final serialized lengths after retokenization.

For ArguAna specifically, generic relevance and counterargument retrieval are different objectives. A model can prefer a supporting paraphrase over a relevant opposing argument.

Report that mismatch explicitly. Keep the headline zero-shot protocol free of target-specific prompt tuning.

## 3.2 Preventing PySR from rediscovering BM25+

BM25+ is an attractive local optimum because a per-match additive constant is a cheap way to improve coverage.

The current grammar encourages exactly that behavior.

I would run **independent evolutionary populations with different mathematical constraints**.

| Population | Family |
|---|---|
| A | Standard \(I\,g(tf,L)\) |
| B | Burstiness-conditioned saturation |
| C | DFR-style surprise |
| D | Separate first occurrence and repetition |
| E | Bounded hyperbolic saturation |
| F | Unrestricted compact expressions |

Allocate equal evaluation budgets initially.

Seed some populations with known formulas and leave others entirely random. Avoid seeding every population with BM25.

### Add three operators

\[
\operatorname{sat}(x)=\frac{x}{1+x}
\]

\[
\operatorname{hsat}(x)=\frac{x}{\sqrt{1+x^2}}
\]

\[
\operatorname{lnorm}(L)=\log(1+1/L)
\]

Restrict these definitions to their valid positive input domains.

Charge their expanded mathematical complexity when comparing equations. Otherwise a custom operator makes its family artificially competitive.

### Use three complementary losses

**1. Teacher margin matching**

\[
\mathcal L_m=\sum w_{ij}
(\Delta s_{ij}-\Delta y_{ij})^2.
\]

**2. Pairwise ordering**

\[
\mathcal L_r=\sum w_{ij}
\log(1+\exp(-\operatorname{sign}(\Delta y_{ij})
\Delta s_{ij}/T_s)).
\]

Control score scale for this loss to prevent unbounded multiplicative growth.

**3. Source-domain robustness**

\[
\mathcal L_{\rm robust}=
\operatorname{mean}_D \mathcal L_D+
\lambda\operatorname{std}_D\mathcal L_D.
\]

Run separate searches and merge their archives into a shared external Pareto frontier. No need to force PySR's native complexity-loss frontier to represent every objective.

### Preserve behavioral diversity

Two different symbolic trees can produce nearly identical rankings.

Fingerprint each equation on a fixed synthetic grid covering:

```text
tf       = 1, 2, 3, 5, 10, 30, 100
L        = .1, .3, 1, 3, 10
IDF      = .1, 1, 3, 6, 10
mean_tf  = 1, 1.5, 3, 10, 50
```

Normalize overall score scale, then cluster by response shape and source ranking agreement.

Keep the simplest representative of each behavior.

That is a much better novelty mechanism than simply increasing `niterations`.

### Multi-teacher consensus

I would add this after establishing the Qwen-only result.

Use Qwen and an architecturally distinct cross-encoder. Combine normalized pairwise preferences, downweighting disagreements.

Do not average raw logits from unrelated models.

Also include a teacher-free source-qrels search control. Otherwise the project cannot establish whether distillation contributes anything beyond symbolic optimization.

---

# 4. The viral artifact — A ranking law with a pruning certificate

The release should contain a frozen, exceptionally small reference implementation.

Here is the **illustrative candidate I would use to design the entire deployment pipeline**:

\[
\boxed{
BM26^\star(q,d)=
\sum_{t\in q\cap d}
I_t
\frac{tf}
{tf+a(1-b+bL_d)(1+c\log\mu_t)}
}
\]

with

\[
a>0,\quad 0\le b\le1,\quad c\ge0.
\]

This is a proposed search seed, not a discovered winner. It has the useful property that \(c=0\) recovers BM25 ranking up to a global multiplier.

It is deliberately simple enough to demonstrate the deployment architecture.

## 4.1 Python reference

```python
from math import log

def bm26(tf, df, ctf, dl, avgdl, N, a=1.2, b=.75, c=.5):
    if tf == 0:
        return 0.0
    idf = log((N + 1) / (df + .5))
    burst = log(ctf / df)
    norm = 1 - b + b * dl / avgdl
    return idf * tf / (tf + a * norm * (1 + c * burst))
```

The constants above are illustrative.

## 4.2 Lucene Similarity

The essential single-term `SimScorer` implementation is:

```java
double idf = Math.log((collection.docCount() + 1.0)
                      / (term.docFreq() + 0.5));
double burst = Math.log((double) term.totalTermFreq()
                        / term.docFreq());
double avgdl = (double) collection.sumTotalTermFreq()
               / collection.docCount();
double k = a * (1.0 + c * burst);

return new SimScorer() {
    @Override
    public float score(float freq, long norm) {
        double dl = SmallFloat.byte4ToInt((byte) norm);
        double z = k * (1.0 - b + b * dl / avgdl);
        return (float) (boost * idf * freq / (freq + z));
    }
};
```

Production requirements:

- Use compatible BM25-style norm encoding.
- Validate frequency and collection statistics availability.
- Handle multi-term and phrase scoring explicitly.
- Define nonnegative boosts.
- Test against Lucene's quantized lengths, including extreme synthetic frequencies.

Precompute a 256-entry normalization lookup table per scorer for speed.

## 4.3 SQLite FTS5

The scoring kernel in a C auxiliary function is equally small:

```c
static double bm26_term(
    double tf, double idf, double burst,
    double dl, double avgdl,
    double a, double b, double c
) {
    double norm = 1.0 - b + b * dl / avgdl;
    return idf * tf / (tf + a * norm * (1.0 + c * burst));
}
```

The adapter should:

- Obtain document length through `xColumnSize`.
- Obtain query-term occurrences using the FTS5 extension API.
- Cache corpus DF and CTF statistics using `xSetAuxdata` or a precomputed vocabulary statistics table.
- Return the negative summed score for ascending FTS-style ranking.

```sql
SELECT rowid, bm26(docs) AS score
FROM docs
WHERE docs MATCH ?
ORDER BY score ASC, rowid ASC
LIMIT 10;
```

Important distinction: FTS5 auxiliary ranking does not automatically gain Block-Max WAND execution. Its ordinary occurrence APIs may also enumerate position instances to recover TF. A genuinely frequency-only SQLite implementation requires appropriate stored statistics or a lower-level postings engine.

## 4.4 Tantivy / Rust

```rust
#[inline(always)]
fn bm26(tf: f32, len_ratio: f32,
        idf: f32, burst: f32,
        a: f32, b: f32, c: f32) -> f32 {
    let norm = 1.0 - b + b * len_ratio;
    let k = a * (1.0 + c * burst);
    idf * tf / (tf + k * norm)
}
```

Integrate through a custom query weight/scorer with precomputed term statistics and decoded field norms. The stock Python binding may require a Rust extension for this level of customization.

These are exact scoring kernels for the proposed seed. A complete release still needs version-pinned registration adapters and integration tests for each engine.

## 4.5 WAND proof

Write

\[
K_t=a(1+c\log\mu_t)>0,\qquad
A_d=1-b+bL_d.
\]

Then

\[
s=I_t\frac{tf}{tf+K_t A_d}.
\]

For matching documents,

\[
\frac{\partial s}{\partial tf}
=\frac{I_tK_t A_d}{(tf+K_t A_d)^2}
\ge0,
\]

\[
\frac{\partial s}{\partial L_d}
=-\frac{I_ttfK_tb}{(tf+K_t A_d)^2}
\le0.
\]

Therefore

\[
0\le s(t,d)\le I_t.
\]

The global term bound is simply

\[
\boxed{UB_t=w_q(t)I_t.}
\]

For a posting block \(B\),

\[
\boxed{
UB_{t,B}=
w_q(t)I_t
\frac{tf_{\max,B}}
{tf_{\max,B}+K_t(1-b+bL_{\min,B})}
}
\]

The extrema need not belong to the same document. Monotonicity guarantees safety.

For an aligned document range, sum the applicable term bounds. Skip when the resulting bound is strictly below the competitive threshold, preserving deterministic ties.

Use conservative floating-point rounding in the implementation.

### Make this automatic

Every exported equation should have a machine-readable certificate containing:

```json
{
  "nonnegative": true,
  "tf_monotone": true,
  "length_antitone": true,
  "global_upper_bound": "idf",
  "block_upper_bound": "f(tf_max,idf,L_min,burst)",
  "requires_positions": false,
  "extra_bytes_per_posting": 0
}
```

The existing monotonicity grid is an excellent rejection test. It is insufficient as a mathematical proof.

Use a constrained positive grammar, symbolic differentiation, or interval bounds to certify final formulas. Uncertified expressions stay in the research archive.

One subtle point: IDF monotonicity is desirable for interpretability, but WAND only requires safe score bounds for each fixed query term. It does not require monotonicity across different terms' IDFs.

---

# 5. The five plots that could make BM26 unforgettable

### 1. **The saturation fingerprint**

Plot term contribution versus TF for BM25 and BM26, stratified by \(\mu_t=1,2,5,10\).

This is the central scientific figure. It should visually explain what Qwen taught the symbolic model.

### 2. **The zero-shot forest plot**

Per-dataset NDCG@10 difference against globally tuned BM25, with paired bootstrap confidence intervals, wins/ties/losses, and macro-average.

Include negative results visibly.

### 3. **The retrieval frontier**

- X-axis: measured CPU p95 latency, logarithmic.
- Y-axis: NDCG@10.
- Bubble size: incremental index storage.
- Color: lexical, hybrid, neural.

Include BM25, BM25+, BM25L, genuine DFR baselines, BM26-Core, BM26-Pos and neural reranking.

### 4. **The pruning plot**

Percentage of postings evaluated versus NDCG@10, comparing exhaustive scoring, WAND and Block-Max WAND.

Require exact ranking agreement with exhaustive scoring under the declared numeric and tie policy.

### 5. **The discovery ablation**

Show incremental effectiveness from:

```text
Tuned BM25
+ symbolic search
+ conditional burstiness
+ DFR operators
+ teacher distillation
+ full-index polishing
+ positional evidence
```

Supplement with leave-one-component-out results to expose interactions.

---

# 6. What I would tell Opus to implement immediately

Preserve the existing Phase 0–5 plan and add these modules:

```text
src/bm26/
    packed_index.py       # Term-major CSR, mmap, two-pass build
    execution.py          # Compiled expression kernels, exact top-k
    primitives.py         # Burstiness, DFR normalization, early TF
    teacher_audit.py      # Prompt parity, saturation, calibration
    search_spaces.py      # Independent symbolic families
    polish.py             # Full-index optimization, affine sweep
    certificate.py        # Analytical bounds and monotonicity
    export.py             # Python, Java, C, Rust code generation
    benchmark.py          # RSS, throughput, latency, pruning parity
```

### Mandatory release gates

| Gate | Requirement |
|---|---|
| Correctness | Packed retrieval matches slow reference |
| Memory | Measured packed-engine RSS below 400 MB on TREC-COVID |
| Speed | Target below 2 s for a published 500-query workload |
| Teacher | Verified prompt and score semantics |
| Generalization | Frozen constants before target evaluation |
| Novelty | Compare against tuned burstiness-aware manual and DFR baselines |
| Pruning | Certified bounds and exhaustive top-k parity |
| Portability | Executable cross-language golden-vector tests |

## Final strategic recommendation

Keep three products:

- **BM26-Core** — the portable one-line lexical ranking law.
- **BM26-Pos** — the higher-ceiling, single-extra-byte-per-posting extension.
- **BM26-Lab** — the open-source symbolic ranking discovery engine.

BM26-D and BM26-H remain important research comparisons.

The strongest possible outcome is discovering that a previously overlooked relationship between **term burstiness, document length, and diminishing relevance evidence** consistently improves first-stage retrieval across domains.

If that happens, the README practically writes itself:

> **BM26 — A neural-distilled lexical ranking function. One equation. No neural inference. No embeddings. No additional posting storage. Exact WAND pruning.**

That is the breakthrough worth optimizing for.