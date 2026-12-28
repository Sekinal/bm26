# BM26 v2 — Breakthrough design verdict

**Build v2 around three discoveries: query-adaptive lexical scoring, localized relevance evidence, and residual semantic matching.** Give each its own controlled experiment before unleashing PySR.

The biggest mistake would be spending 10× more compute searching essentially the same feature space. V1 already demonstrated that remarkably simple equations transfer well. V2 needs substantially better information available to those equations.

I inspected the local implementation, frozen experiment configuration, and evaluation report. All recommendations below are offline, with no web research.

## 1. Define what actually counts as a breakthrough

| System | V1 | Strong v2 | Breakthrough v2 | Stretch |
|---|---:|---:|---:|---:|
| BM25 | 0.4206 | — | — | — |
| BM25F | 0.4257 | — | — | — |
| **BM26-Core** | 0.3978 | 0.4300 | **0.4350** | 0.4400 |
| **BM26-Pos** | — | 0.4350 | **0.4450** | 0.4500 |
| **BM26-Lexical** | 0.4381 | 0.4500 | **0.4600** | 0.4700 |
| **BM26-NanoHybrid** | 0.4488 | 0.4700 | **0.4900** | 0.5100 |

These are proposed acceptance thresholds, not predicted results.

For mathematical precision:

- **2× Plus gain** requires 0.4516. **3×** requires 0.4671.
- **2× Pure gain** requires 0.4556. **3×** requires 0.4731.
- **2× Hybrid gain** requires 0.4770. **3×** requires 0.5052.

I consider **0.460 lexical and 0.490 hybrid** ambitious, defensible engineering targets. I would treat 0.520 hybrid as an extraordinary experimental outcome.

---

# TRACK 1 — BM26-Core v2

## 2. Why Core v1 actually failed

The discovered equation was

\[
s_1(t,d)=I_t\frac{f+1}{f+1+L}
\]

where \(L=|d|/\overline{|d|}\).

Compare its behavior against BM25 with its document-independent scale removed:

\[
s_B(t,d)=I_t\frac{f}{f+1.2(0.25+0.75L)}
\]

For a singleton match:

| Length ratio \(L\) | BM25 normalized | Core v1 |
|---:|---:|---:|
| 0.1 | 0.719 | 0.952 |
| 0.5 | 0.571 | 0.800 |
| 1.0 | 0.455 | 0.667 |
| 2.0 | 0.323 | 0.500 |
| 5.0 | 0.172 | 0.286 |

The absolute scale is immaterial to ranking. The relative behavior matters.

V1 has three structural problems:

1. **TF compression.** At average length, increasing TF from one to five multiplies v1 evidence by only 1.286×, versus 1.774× for BM25.
2. **No length-normalization intercept.** As \(L\rightarrow0\), every matched term approaches its maximum contribution regardless of TF.
3. **No query adaptation.** A three-word scientific query and a 150-word argument receive the same scoring policy.

The TREC-COVID collapse is consistent with these problems, although the actual cause requires a title-only versus full-abstract error analysis.

More PySR iterations alone cannot reliably fix this.

## 3. My recommended first-stage equation

### BM26-Core-A — adaptive saturation

Define:

\[
\begin{aligned}
L&=\frac{|d|}{\overline{|d|}}\\
B_t&=\log\frac{ctf_t}{df_t}\\
K_t&=k\exp\left(\rho\frac{B_t}{1+B_t}\right)\\
N(L)&=1-b+bL^\gamma\\
F(f)&=f^\eta+\delta
\end{aligned}
\]

Then, for matched terms only:

\[
\boxed{
S_A(q,d)=
\sum_{t\in q\cap d}
w_t I_t
\frac{F(f_{td})}
{F(f_{td})+K_tN(L)}
}
\]

Use standard positive Lucene IDF and initially binary query weights.

### Search space

| Parameter | Range | Initial |
|---|---:|---:|
| \(k\) | 0.4–3.0 | 1.2 |
| \(b\) | 0–1 | 0.75 |
| \(\gamma\) | 0.4–1.5 | 1 |
| \(\eta\) | 0.5–1.4 | 1 |
| \(\delta\) | 0–1.5 | 0 |
| \(\rho\) | −1.5–1.5 | 0 |

This family contains both BM25 and Core v1 exactly up to query-independent positive scaling.

**Mandatory nested experiments:**

1. \(k,b\)
2. Add \(\gamma\)
3. Add \(\eta\)
4. Add \(\delta\)
5. Add \(\rho\)

Do not assume six parameters generalize better than three.

### Why burstiness belongs here

A term occurring ten times whenever it appears provides different TF evidence from one normally occurring once.

The existing index already computes `burst`. There is no additional posting cost.

However, burstiness-dependent \(K_t\) can also alter relative term importance. Search both signs of \(\rho\) and require measurable out-of-domain improvement.

---

## 4. The strongest Core experiment — gated BM25 × Dirichlet

**This is my number-one recommendation for Core v2.**

ArguAna's gain suggests a fundamentally different scoring regime for verbose queries.

A true Dirichlet score is:

\[
D_\mu(q,d)=
\sum_{t\in q\cap d}w_t
\log\left(1+\frac{f_{td}}{\mu p_t}\right)
-
W_q\log\left(1+\frac{|d|}{\mu}\right)
\]

where

\[
p_t=\frac{ctf_t}{\sum_u ctf_u},
\qquad
W_q=\sum_{t\in q}w_t.
\]

The document-length penalty is essential. Dropping it would discard a defining property of QL-Dirichlet.

Normalize the two branches using query-only quantities:

\[
\widehat A=\frac{S_A}{\sum_t w_tI_t}
\]

\[
\widehat D_\mu=
\frac{D_\mu}
{\sum_t w_t\log(1+1/(\mu p_t))}
\]

Let \(m\) be the number of distinct in-vocabulary query terms.

\[
g(q)=\frac{m^2}{m^2+\tau^2}
\]

My proposed flagship equation:

\[
\boxed{
S_{\text{Core-B}}=
(1-\lambda g(q))\widehat A+
\lambda g(q)\widehat D_\mu
}
\]

Start with:

\[
\tau=16,\qquad \mu=1000,\qquad\lambda=1.
\]

| Distinct query terms | Dirichlet mixing weight |
|---:|---:|
| 3 | 3.4% |
| 5 | 8.9% |
| 10 | 28.1% |
| 16 | 50.0% |
| 32 | 80.0% |
| 64 | 94.1% |

This gives short queries nearly unchanged BM25 behavior and verbose queries nearly complete Dirichlet behavior.

Test:

- \(\tau \in \{8,16,32,64\}\)
- \(\mu \in \{250,1000,1500,3000\}\)
- \(\lambda \in \{0.5,0.75,1\}\)
- Binary versus logarithmic QTF

Also include a hard-routing baseline:

\[
S=
\begin{cases}
S_{\text{BM25}} & m<16\\
D_{1000} & m\ge16
\end{cases}
\]

That baseline is important. If hard routing achieves the same performance, publish the simpler model.

### Why this could beat BM25F

Suppose we recovered the full ArguAna advantage while preserving BM25 exactly elsewhere.

\[
0.4206+\frac{0.4771-0.4200}{5}
=\boxed{0.43202}
\]

That alone clears BM25F by 0.00632.

The entire ArguAna gain need not transfer. Preserving BM25 elsewhere requires only approximately 45% of that advantage to clear BM25F.

This is the most compelling mathematical argument for pursuing Core-B.

It is also conditional. Query length may be a poor proxy for retrieval regime, and the current development datasets may contain too few verbose queries to learn a reliable gate.

## 5. Exact WAND certification

Core-A is straightforward.

For \(f>0\), \(\eta,\gamma,k>0\), \(0\le b\le1\):

\[
\frac{\partial s_A}{\partial f}\ge0,
\qquad
\frac{\partial s_A}{\partial L}\le0
\]

and

\[
0\le s_A(t,d)\le w_tI_t.
\]

Consequently,

\[
U_t=w_tI_t
\]

is a valid global term upper bound.

For existing block maximum TF and minimum document length statistics, use:

\[
U_{t,B}
=
w_tI_t
\frac{F(f_{\max,B})}
{F(f_{\max,B})+K_tN(L_{\min,B})}.
\]

### Core-B also supports exact pruning

Write:

\[
S_{\text{Core-B}}=\sum_t a_t(d)-P(d)
\]

where \(a_t(d)\ge0\) and \(P(d)\ge0\).

Since:

\[
S_{\text{Core-B}}\le\sum_t a_t(d)
\]

the following global term bound is safe:

\[
U_t=
(1-h)\frac{w_t I_t}{Z_A}
+
h\frac{w_t}{Z_D}
\log\left(1+\frac{f_{t,\max}}{\mu p_t}\right)
\]

with \(h=\lambda g(q)\).

Subtract the exact length penalty when scoring a candidate.

**Important implementation details:**

- Never initialize acceptance thresholds at zero when scores may be negative.
- Handle unmatched documents explicitly if claiming exact full-collection QL. The current implementation restricts QL to documents matching at least one query term.
- Use safe floating-point upper bounds and deterministic tie handling.
- Compare exhaustive and WAND results across randomized queries and adversarial edge cases.
- Measure pruning effectiveness separately from mathematical validity.

Zero extra posting bytes is achievable. Block metadata, term metadata, and document statistics must still be disclosed.

The existing symbolic certificate will need an extension for the query-dependent gate and document-level subtraction.

## 6. DFR and log saturation

Test one additional simple competitor:

\[
S_{\log}=
\sum_t w_t I_t
\log\left(1+\frac{f_{td}}{kN(L)}\right).
\]

Then test a convex mixture of normalized saturation and log evidence.

I would prioritize these below gated Dirichlet. They have less direct empirical motivation from your existing results.

## 7. BM26-Pos v2 — fix the title-stub problem explicitly

Your multiplicative proposal is sound:

\[
S_{\text{Pos}}=
\sum_t w_tI_tg(f,L)(1+\alpha E_{td})
\]

But multiplication alone **does not prevent title stubs from winning**. They can simultaneously receive high normalized TF evidence and maximum earliness.

Test an additional length-aware gate:

\[
R(L)=\frac{L}{L+c}
\]

\[
\boxed{
S_{\text{Pos2}}=
\sum_t w_tI_tg(f,L)
\left(1+\alpha E_{td}R(L)\right)
}
\]

Start with \(c=0.15\), \(\alpha=0.5\).

The positional bonus weakens on extremely short documents.

With \(0\le E,R\le1\), a safe bound is:

\[
U_t=w_tI_t(1+\alpha).
\]

The product may lose monotonicity in document length, so use that conservative bound unless a tighter one is proven.

Also distinguish the two existing positional primitives:

- `early_ev` uses the first occurrence.
- `_post_early` encodes mean occurrence earliness.

They are different signals. Benchmark both with the same byte budget.

---

# TRACK 2 — BM26-Lexical v2

## 8. Prioritize features by independent information

| Priority | Feature | Expected value | Main risk |
|---|---|---|---|
| P0 | Max-passage BM25 | Very high | Long-document opportunity bias |
| P0 | QL-Dirichlet | Very high | Length and domain sensitivity |
| P0 | Ordered positional evidence | High | Verbose-query noise |
| P0 | BM25F | High | Redundancy with early evidence |
| P1 | Character 4-gram residual | High upside | Cost and accidental overlaps |
| P1 | Second QL scale | Moderate | Collinearity |
| P2 | Additional window sizes | Moderate | Feature proliferation |
| P2 | More TF transformations | Low | Redundant with existing primitives |

### Feature 1 — Max-passage BM25

Use 64-token windows, stride 32, with the final window anchored at the document end.

\[
P_{64}(q,d)=
\max_{w\subseteq d}
\frac{1}{Z_q}
\sum_{t\in q\cap w}
w_tI_t
\frac{f_{tw}}{f_{tw}+k_p}
\]

where \(Z_q=\sum_t w_tI_t\).

Keep collection document IDF fixed. Do not introduce independently estimated passage IDF in the first experiment.

Test \(k_p=1.2\).

Also implement a concentration residual:

\[
\boxed{
P_{\text{lift}}=
\max\left(0,P_{64}-\operatorname{mean}_w P_w\right)
}
\]

A document consisting of one short window receives zero concentration lift.

This helps distinguish genuinely concentrated passages from documents that merely repeat broadly relevant vocabulary.

For long documents, maximum-window scores have an opportunity advantage. Evaluate top-two-window averaging and length-stratified score distributions.

**Implementation opportunity:** the current index already stores positions. Compute rolling window TF from matching occurrences where practical, avoiding full document retokenization.

### Feature 2 — Multi-scale Dirichlet

Start with:

\[
Q_{250},\quad Q_{1500}
\]

and include \(Q_{1000}\) to reproduce the existing implementation.

My preferred feature parameterization is:

\[
Q_{\text{base}}=\widehat D_{1500}
\]

\[
Q_{\text{contrast}}=
\widehat D_{250}-\widehat D_{1500}.
\]

The contrast measures sensitivity to smoothing.

Keep the second feature only if ablation shows genuine incremental value.

**Do not min-max normalize against the candidate set by default.** Candidate expansion would then silently change the scores of existing candidates. Use query-only normalization or explicitly evaluate rank-based transformations as a separate family.

### Feature 3 — Character overlap, redesigned

Raw character 4-gram cosine is likely to spend much of its capacity rediscovering exact lexical matches.

The more interesting feature is **residual character matching for unmatched query tokens**.

Let \(G(x)\) be boundary-aware character four-grams.

\[
J_4(x,y)=
\frac{\sum_{g\in G(x)\cap G(y)}I_g}
{\sum_{g\in G(x)\cup G(y)}I_g}
\]

Then:

\[
\boxed{
C_{\text{res}}=
\frac{
\sum_{t\in q\setminus d}
w_tI_t\max_{u\in d}J_4(t,u)
}{Z_q}
}
\]

Require sufficient overlap and a minimum token length. Start with four-character tokens and two shared grams where feasible.

This captures morphology and variants while minimizing double counting.

Test separately:

- Unicode normalization and case folding.
- Identifier splitting for underscores, camelCase and digit boundaries.
- Character overlap before stemming.
- Ordinary whole-document character cosine.

Measure memory. Corpus character IDF requires additional statistics even though inference uses no neural model.

An efficient implementation should use query gram lookup and candidate token filtering, avoiding exhaustive token-pair comparisons.

### Feature 4 — ordered proximity

The existing `harm_prox` already captures proximity. Add information about order.

For consecutive analyzed query terms:

\[
O(q,d)=
\frac{
\sum_i a_i
\max_{0<p_{i+1}-p_i\le8}
\frac{1}{p_{i+1}-p_i}
}{
\sum_i a_i
}
\]

where

\[
a_i=\sqrt{I_iI_{i+1}}.
\]

An exact adjacent ordered match contributes one. Missing or reversed pairs contribute zero.

Set the result to zero for queries with fewer than two analyzed terms.

This is a compact way to capture phrases, entities, biomedical terminology and technical concepts.

## 9. The lexical equation I would actually build first

Before PySR, evaluate a parameter-free reference equation.

Define:

- \(B\) = normalized BM25.
- \(F\) = normalized BM25F.
- \(E\) = `early_ev`.
- \(P\) = normalized maximum passage BM25.
- \(Q\) = normalized Dirichlet.
- \(O\) = ordered proximity.
- \(C\) = residual character matching.

Start with:

\[
L_0=B+E
\]

\[
L_1=\frac{B+F}{2}+E
\]

\[
L_2=\frac{B+F}{2}+E+P
\]

Then test:

\[
\boxed{
L_3=
(1-g(q))\frac{B+F}{2}
+g(q)Q
+E+P
}
\]

Finally introduce \(O\) and \(C\) individually.

These equations are experimental starting points. Their feature scales still need validation.

### My preferred final symbolic vocabulary

```text
bm25_norm
bm25f_norm
early_ev
max_pass_bm25
ql_norm
ordered_prox
char4_residual
idf_cov
query_gate
```

Restrict final equations to approximately **four to six active features**.

Preserve a separate BM26-Pure track if claiming discovery without precomputed BM25. BM25F and passage BM25 disqualify that particular claim, even though they remain entirely lexical.

Also distinguish zero learned inference parameters from zero hyperparameters. Manually selected window sizes, smoothing constants and gates are still design decisions.

---

# TRACK 3 — BM26-NanoHybrid v2

## 10. Static MaxSim is promising, but the raw version has a serious defect

With static embeddings, an identical token has cosine similarity essentially equal to one.

Therefore:

\[
M(q,d)=
\frac{1}{Z_q}
\sum_i w_iI_i\max_j\cos(e_i,e_j)
\]

implicitly contains lexical coverage.

For a consistent tokenization and embedding vocabulary:

\[
M=\operatorname{IDFCov}+M_{\text{unmatched}}
\]

This is particularly important because v1 Hybrid already contains `idf_cov`.

Raw MaxSim may primarily rediscover the existing lexical feature.

It also suffers from extreme-value bias. A long document has many more opportunities to produce accidental high cosine matches.

## 11. My highest-upside Hybrid feature — residual semantic matching

For unmatched query tokens:

\[
m_i(d)=\max_{j\in d}\cos(e_i,e_j)
\]

Define:

\[
\boxed{
M_{\text{res}}=
\frac{1}{Z_q}
\sum_{i:q_i\notin d}
w_i I_i
\left[
\frac{m_i(d)-\theta}{1-\theta}
\right]_+
}
\]

Start by evaluating \(\theta\in\{0,0.25,0.4\}\).

This directly measures semantic evidence unavailable to an exact lexical scorer.

Use a consistent mapping between analyzed lexical terms and static-model tokens. Subword tokenization otherwise breaks the clean coverage decomposition.

### Stronger version — correct for accidental matches

Estimate a null score for query token \(i\) and document token count \(n\):

\[
b_i(n)=
\mathbb E_{d'\sim\text{background},\ |d'|\approx n}
\left[\max_j\cos(e_i,e_j)\right].
\]

Then:

\[
M_{\text{corrected}}=
\frac{1}{Z_q}
\sum_{i:q_i\notin d}
w_i I_i
\left[
\frac{m_i(d)-b_i(n)}{1-b_i(n)}
\right]_+.
\]

Estimate background statistics offline using unsupervised corpus samples and coarse length buckets.

This is the experiment I would be most interested in scientifically. It directly addresses static late interaction's biggest statistical weakness while preserving neural-network-free query-time computation.

Keep the simpler thresholded version unless correction earns its complexity.

## 12. Localized semantic evidence

Benchmark these in order:

| Feature | Priority | Rationale |
|---|---|---|
| Global static cosine | P0 | Existing proven signal |
| Residual Static MaxSim | P0 | Semantic term-level recall |
| Max-window cosine | P0 | Localized topical evidence |
| Title/lead cosine | P0 | Topic identification |
| Top-two MaxSim | P1 | Resistance to accidental matches |
| Null-corrected MaxSim | P1 | Length-bias correction |
| Softmax pooling | P2 | Additional temperature sensitivity |

For semantic passage matching:

\[
W(q,d)=
\max_{w\in\mathcal W_{64}(d)}
\cos\left(\bar e_q,\bar e_w\right).
\]

Precompute normalized window means when memory permits.

For static lead evidence:

\[
H(q,d)=\cos(\bar e_q,\bar e_{d_{1:48}}).
\]

Evaluate actual title cosine separately when title fields exist.

### One particularly useful additional feature

**Compute semantic similarity on the lexically strongest passage.**

\[
w^*=\arg\max_w P(q,w)
\]

\[
\boxed{
X(q,d)=\cos(\bar e_q,\bar e_{w^*})
}
\]

This forces lexical and semantic evidence to agree on the same region.

It is cheaper than scoring all semantic windows when selecting the passage lexically, and it avoids combining lexical evidence from one paragraph with unrelated semantic evidence from another.

I would test this before elaborate soft-MaxSim variants.

## 13. Upgrade the embedding table

Run the proposed comparison between:

- `minishlab/potion-base-8M`
- `minishlab/potion-retrieval-32M`

Verify checkpoint availability, actual embedding dimensions, tokenizer behavior, pooling procedure, licensing and retrieval suitability locally before treating the latter as the production choice. I have not independently verified the checkpoint offline.

Evaluate the following matrix:

| Experiment | 8M | 32M |
|---|:---:|:---:|
| Mean cosine only | ✓ | ✓ |
| Lead cosine | ✓ | ✓ |
| Max-window cosine | ✓ | ✓ |
| Raw MaxSim | ✓ | ✓ |
| Residual MaxSim | ✓ | ✓ |
| Final symbolic equation | ✓ | ✓ |
| ANN candidate retrieval | ✓ | ✓ |

Measure model size, index size, memory bandwidth, and latency.

A larger lookup table may improve pooled retrieval while degrading term-level matching. Retrieval distillation and token-level interaction reward different embedding geometry.

## 14. Ruthless latency reality check

**Table lookup is \(O(n)\). Static MaxSim is not.**

For \(K\) candidates, \(m\) query tokens, \(n\) document tokens, and dimension \(D\):

\[
\operatorname{Cost}_{\text{MaxSim}}=O(KmnD).
\]

Illustrative workload:

\[
K=100,\quad m=12,\quad n=200,\quad D=256.
\]

This requires:

\[
100\times12\times200\times256
=61.44\text{ million MACs}
\]

or approximately 123 million floating-point operations.

At one millisecond, this implies approximately 123 GFLOP/s of effective throughput, before token processing, memory access, aggregation and ranking.

With float32 vectors, reading those document vectors once involves approximately 20.5 MB.

**Sub-millisecond full-pool MaxSim is an optimization target requiring measurement.** Long ArguAna queries make the problem substantially worse.

### Recommended two-stage reranking cascade

```text
BM25 / Core top-100
        +
Static ANN top-50
        ↓
Deduplicated union, ≤150 documents
        ↓
Cheap lexical + pooled static features
        ↓
Top-20
        ↓
Residual MaxSim + passage interaction
        ↓
Final top-10
```

At 20 documents, eight selected query tokens, 96 selected document tokens and 256 dimensions:

\[
20\times8\times96\times256
=3.93\text{ million MACs}.
\]

That is a much more credible production target.

Use:

- Precomputed normalized static token embeddings.
- Vocabulary-ID sequences per document.
- Deduplication of repeated token IDs.
- IDF-based query token selection.
- Lexically strongest passage selection.
- Contiguous batched matrix operations.
- FP16 or INT8 only after quality validation.
- Native Rust/C++ or optimized numerical kernels for final benchmarking.

Publish an unrestricted **NanoHybrid-Quality** and a separately budgeted **NanoHybrid-Fast**.

Do not claim the latency of one and the quality of the other as a single result.

---

# TRACK 3B — Candidate expansion

## 15. This deserves its own research track

The existing implementation confirms that evaluation reranks BM25 candidates, while training uses diversified candidate pools.

The frozen 40-query report provides a useful diagnostic.

| Dataset | BM25 | Hybrid | Teacher | Candidate oracle |
|---|---:|---:|---:|---:|
| SciFact | 0.6212 | 0.6363 | 0.7577 | 0.8903 |
| TREC-COVID | 0.5937 | 0.6598 | 0.8203 | 0.9419 |
| ArguAna | 0.4501 | 0.4304 | 0.7868 | 0.9500 |
| SciDocs | 0.1393 | 0.1448 | 0.2169 | 0.3329 |
| Programmers | 0.3076 | 0.3167 | 0.3587 | 0.5030 |

These are the matched 40-query results from `artifacts/report.md`, distinct from your full 3,632-query evaluation.

### What they imply

**SciDocs:** prioritize candidate generation. The existing candidate oracle is extremely restrictive.

**Programmers:** pursue candidate expansion alongside identifier-aware lexical matching.

**ArguAna:** prioritize reranking. The existing candidate set already contains exceptional potential.

**TREC-COVID:** prioritize evidence localization and ranking quality.

**SciFact:** pursue both, with particular attention to precision among strong lexical candidates.

**FiQA:** measure independently. The present pipeline uses FiQA as a training and development source, so it cannot serve as a fresh zero-shot target under that protocol.

## 16. Essential correction — Recall@50 is not the NDCG ceiling

For candidate set \(C_q\):

\[
O_q(C)=
\frac{\operatorname{DCG@10}
(\operatorname{sort}_{rel}(C_q))}
{\operatorname{IDCG@10}(q)}
\]

This is the actual candidate oracle.

A query with hundreds of relevant documents can have very low Recall@50 while still achieving perfect NDCG@10.

TREC-COVID demonstrates exactly why this distinction matters.

Measure:

\[
\boxed{
\Delta O=
\operatorname{mean}_q
[O_q(C_{\text{union}})-O_q(C_{\text{BM25-50}})]
}
\]

The actual value cannot be inferred from the existing numbers.

### Candidate experiment matrix

| ID | Candidate set | Purpose |
|---|---|---|
| C0 | BM25@50 | Exact v1 control |
| C1 | BM25@100 | Depth benefit |
| C2 | BM25@150 | Equal maximum budget |
| C3 | BM25@100 ∪ QL@50 | Pure lexical expansion |
| C4 | BM25@100 ∪ BM25F@50 | Field expansion |
| C5 | BM25@100 ∪ Static@50 | Semantic expansion |
| C6 | Core@100 ∪ Static@50 | Full v2 |
| C7 | BM25@75 ∪ QL@25 ∪ Static@50 | Three-source expansion |

For each report:

- Recall@50/100 where applicable and recall of the complete union.
- Candidate oracle NDCG@10.
- Unique relevant documents contributed.
- Candidate overlap and actual union size.
- Judged fraction and unjudged fraction.
- Final reranked NDCG@10.
- ANN recall relative to exact static retrieval.
- Latency and index memory.

Run exact static retrieval offline first to establish whether ANN engineering is worthwhile.

**Candidate expansion can decrease actual NDCG** by introducing convincing distractors, even when oracle NDCG increases. Train and evaluate on the same candidate-generation policy.

---

# TRACK 4 — Scientific rigor and anti-overfitting

## 17. Fix the experiment architecture before expanding compute

The local `PipelineConfig` currently uses:

| Role | Collections |
|---|---|
| Train | NFCorpus train, FiQA train, CQADupStack Android |
| Dev | NFCorpus dev, FiQA dev, CQADupStack Unix |
| Evaluation | SciFact, TREC-COVID, ArguAna, SciDocs, Programmers |

The existing `max_queries_per_dataset=40` in `artifacts/colab_config.json` is a major limitation.

Replace it with independent controls:

```python
max_teacher_train_queries_per_dataset = 200
max_dev_queries_per_dataset = None
max_eval_queries_per_dataset = None
max_teacher_eval_queries_per_dataset = 40
```

**Decouple teacher scoring from ordinary evaluation.**

The current pipeline constructs evaluation targets from teacher-scored pools and expects `teacher_logit` during evaluation. That architecture unnecessarily ties ordinary retrieval evaluation to expensive teacher inference.

Split the caches:

```text
candidate_ids
lexical_features
static_features
teacher_logits
qrels
```

Each cache should have its own fingerprint.

This enables full-query experiments without repeatedly invoking Qwen.

## 18. Yes, increase Qwen training to 200 queries per source

I would authorize this immediately within the stated compute budget.

At three training collections:

\[
3\times200\times50=30,000
\]

teacher-scored query-document pairs.

At 100 candidates:

\[
3\times200\times100=60,000.
\]

Prefer increasing query diversity before increasing documents per query.

Recommended first run:

- 200 queries per training collection.
- 64 diversified candidates per query.
- 38,400 teacher pairs.
- Fixed nested subsets of 40, 100 and 200 queries for sample-efficiency curves.
- Sampling stratified by query length, difficulty and lexical disagreement.

Include static-only candidates and QL-only candidates in distillation.

The estimated eight compute units should be verified against a small throughput pilot, especially if candidate depth or token budgets change.

### Most important training-data issue

Your current sources may poorly represent the long argumentative queries that motivate gated Dirichlet.

Before fitting anything, report the query-term-count distributions for every training and development collection.

If the verbose regime is absent, use a fixed, preregistered gate or introduce a genuinely separate verbose-query development source.

Do not optimize the gate against ArguAna test labels and then declare zero-shot transfer.

## 19. Robust Core optimization objective

Optimize improvement over a baseline, rather than raw worst-domain NDCG.

Let:

\[
\Delta_j(\theta)=
N_j(\theta)-N_j(\text{BM25}).
\]

Raw worst-domain optimization would disproportionately reward intrinsically difficult collections.

Use:

\[
\boxed{
J(\theta)=
0.7\operatorname{mean}_j\Delta_j
+
0.3\operatorname{CVaR}^{\text{lower}}_{1/3}
(\Delta_j)
}
\]

With three dev domains, the lower-third CVaR is simply the worst domain.

Add an explicit selection constraint:

\[
\min_j\Delta_j\ge-0.005
\]

and optionally:

\[
\Delta\operatorname{Recall@100}_{macro}\ge-0.005.
\]

Keep BM25 in the candidate family so there is always a feasible fallback.

Also report results against BM25F and tuned BM25.

CVaR reduces observed development risk. It cannot guarantee safety on unseen domains such as TREC-COVID.

## 20. Give symbolic regression a fair fight

I would use this search hierarchy:

### Stage A — deterministic equations

Evaluate all proposed manual equations and controls.

### Stage B — constrained parametric optimization

Use Sobol sampling or differential evolution followed by derivative-free refinement.

For Core, this is more directly aligned with the objective than unconstrained symbolic search.

### Stage C — PySR discovery

Start with:

```text
Seeds                  8
Iterations             200–400
Populations            24–32
Population size        40–64
Maximum expression     20–24 nodes
Maximum depth          6
Final active features  ≤6 preferred
```

Use teacher pairwise preferences to propose equations, then rank surviving candidates by full-development retrieval quality.

Keep an explicit Pareto frontier over:

- Macro NDCG.
- Worst-domain improvement.
- Expression complexity.
- Inference cost.

Select the simplest equation within one estimated standard error of the best robust candidate.

### Avoid a subtle selection leak

V1 already splits development queries into polishing and selection halves in `pipeline.py`.

Preserve this separation or implement cross-fitted development selection. Using all development queries should mean full coverage across folds, not repeatedly optimizing and validating on identical labels.

## 21. Learned baselines are mandatory

The local frozen report contains an uncomfortable result:

| 40-query hybrid system | Macro NDCG@10 |
|---|---:|
| Pairwise Logistic | **0.4474** |
| Ridge | 0.4469 |
| Linear Hybrid | 0.4443 |
| BM26-Hybrid | 0.4376 |
| LightGBM LambdaRank | 0.4116 |

V1 establishes compelling evidence for simple transferable equations. It does not yet establish symbolic regression superiority.

For every final lexical and hybrid feature set, evaluate:

1. Manual equal-weight equation.
2. Tuned linear combination.
3. Ridge regression.
4. Pairwise logistic regression.
5. LightGBM regression.
6. LightGBM LambdaRank.
7. PySR symbolic equation.
8. Frozen v1 equation.

Use identical candidates, available features, teacher-label budgets, and evaluation queries.

Include both teacher-distilled and direct-qrels baselines where training labels permit.

If Ridge wins by 0.001 while requiring 20 coefficients and your equation uses three operations, BM26 still has a credible interpretability and efficiency contribution.

## 22. New untouched evaluation collections

My preferred four:

| Collection | Purpose |
|---|---|
| CQADupStack Physics | Technical terminology |
| CQADupStack English | Lexical precision and language |
| Touché-2020 | Long argumentative retrieval |
| A separate non-CQA BEIR collection such as DBPedia-Entity | Entity-oriented transfer |

Verify prior experiment history before designating any collection untouched.

I would avoid using four CQADupStack subsets as the entire confirmation suite. Android and Unix already contribute to training and development, so those additional subsets offer weaker evidence of cross-domain transfer.

Physics and Stats already appear in the local configuration's supported dataset names. English, Touché and DBPedia will require loader/configuration support.

### Reporting protocol

Publish three distinct aggregates:

- **Legacy-5:** all 3,632 previously evaluated queries.
- **Fresh-4:** all eligible queries from preregistered untouched collections.
- **Combined-9:** macro-average across all nine collections.

Freeze equations, model selection, preprocessing, candidate settings and seeds before opening Fresh-4 results.

Use paired within-collection query resampling for fixed-suite confidence intervals, Holm correction for preregistered system comparisons, and separate collection-level consistency reporting.

Nine datasets remain a small sample for claims about arbitrary future retrieval domains.

---

# 23. The five experiments most likely to change the result

If Opus can only implement five substantial experiments, these are my choices.

| Rank | Experiment | Why |
|---:|---|---|
| **1** | Query-gated BM25–Dirichlet | Most direct route to rescuing Core |
| **2** | Maximum-passage lexical scoring | New local relevance evidence |
| **3** | Residual Static MaxSim | Semantic matching beyond exact coverage |
| **4** | Static ANN candidate union | Addresses candidate starvation |
| **5** | Lexically selected passage cosine | Local lexical-semantic agreement |

Only after these would I spend heavily on additional symbolic operators, extensive multi-scale windows, or temperature-sensitive pooling schemes.

---

# 24. Concrete implementation order for Opus 5.6

## Phase 0 — Evaluation infrastructure

**Files:** `config.py`, `pipeline.py`, `evaluate.py`, `metrics.py`

- Separate query caps.
- Separate candidate caches from teacher labels.
- Enable full-query learned baseline evaluation.
- Implement candidate oracle deltas.
- Add dataset manifests and immutable experiment fingerprints.
- Reproduce v1 before modifying scoring.

## Phase 1 — Core rescue

**Files:** `index.py`, `objectives.py`, `certificate.py`, `baselines.py`

- Implement Core-A nested family.
- Implement exact normalized QL and Core-B.
- Implement hard routing.
- Add robust macro/CVaR objective.
- Add multiplicative and length-gated positional scoring.
- Extend symbolic upper-bound certificates.
- Verify retrieval against exhaustive ranking.

**Exit criterion:** beat default BM25 and BM25F on the frozen development protocol, without catastrophic domain regressions.

## Phase 2 — Lexical breakthrough

**New module:** `lexical_v2.py`

- Passage BM25.
- Passage concentration.
- Dirichlet base and contrast.
- BM25F normalization.
- Ordered proximity.
- Residual character matching.
- Feature ablation and incremental latency.

**Exit criterion:** demonstrate improvement beyond the frozen v1 equations using identical candidates.

## Phase 3 — NanoHybrid

**New modules:** `static_v2.py`, `candidate_union.py`

- Static-model comparison.
- Cached token representations.
- Lead and window cosine.
- Residual Static MaxSim.
- Lexically selected passage cosine.
- Exact static retrieval followed by ANN.
- Two-stage relevance cascade.

**Exit criterion:** demonstrate independent improvements from reranking and candidate expansion.

## Phase 4 — Distillation and discovery

- Generate expanded Qwen training labels.
- Train all learned controls.
- Run constrained symbolic discovery.
- Produce cross-domain Pareto frontiers.
- Freeze finalists.

## Phase 5 — Locked evaluation

- Legacy-5.
- Fresh-4.
- Combined-9.
- Paired uncertainty.
- Candidate and feature ablations.
- Streaming and warm-cache CPU benchmarks.
- Index-size accounting.
- Final equations and certificates.

---

# 25. Final recommendation

The most interesting possible BM26 v2 paper would have three independently valuable results.

### BM26-Core

\[
\boxed{
(1-g(q))\widehat{\mathrm{BM25}}+
g(q)\widehat{\mathrm{QL}}
}
\]

A query-adaptive, exact, WAND-compatible first-stage scorer requiring zero additional posting bytes.

### BM26-Lexical

\[
\boxed{
\text{adaptive lexical evidence}
+\text{earliness}
+\text{local passage evidence}
+\text{ordered matching}
}
\]

A compact, interpretable document reranker with no neural inference.

### BM26-NanoHybrid

\[
\boxed{
\text{lexical evidence}
+\text{global semantic similarity}
+\text{residual semantic matching}
+\text{localized agreement}
}
\]

A static-embedding reranker that recovers a meaningful fraction of transformer-level relevance improvements on CPU.

**My strongest conviction is that the query-adaptive Dirichlet branch and residual semantic matching deserve disproportionate effort.** Both exploit weaknesses visible in v1, and both have clear mathematical mechanisms that can be tested independently.

If v2 delivers **0.435 Core, 0.460 Lexical, and 0.490 NanoHybrid**, with gains surviving untouched evaluation and fair learned baselines, that would represent a genuinely substantial advance over v1.

The decisive evidence will be whether those improvements survive the new collections, identical-candidate controls, and measured CPU budgets.