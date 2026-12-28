# BM26-GraphAttn — Zero-Transformer Mathematical Attention

**My verdict: absolutely worth investigating.** The strongest opportunity is to discover a mathematical law describing how different pieces of query evidence support one another inside a document.

BM26-NanoHybrid v3 already measures lexical relevance, semantic agreement and missing-concept recovery. What it largely lacks is **relational relevance**.

Two documents can contain equally strong evidence for every query concept while expressing completely different relationships between them.

That is where mathematical attention could contribute.

I would pursue this as a falsifiable research program, with a particularly strong emphasis on query-conditioned graph propagation and symbolic regression.

---

# 1. Honest mathematical critique

## 1.1 Attention is already pure mathematics

Standard attention is

\[
\operatorname{Attn}(Q,K,V)=
\operatorname{softmax}
\left(\frac{QK^\top}{\sqrt d}\right)V.
\]

Nothing requires a transformer to calculate it.

The difficult part is that transformers learn:

- Context-dependent representations.
- Different similarity geometries across heads.
- Successive nonlinear transformations.
- Which relationships matter for the prediction task.

Replacing these with static embeddings and analytical kernels gives us a legitimate attention mechanism, but removes substantial learned representational capacity.

**PySR can potentially discover compact mathematical approximations to the relevance function.** Recovering the full internal computation of Qwen3-Reranker-4B from document-level logits is fundamentally underdetermined.

Fortunately, retrieval only requires a good ranking function.

## 1.2 Document graph attention

Let \(D\in\mathbb R^{n\times d}\) contain normalized static token vectors.

Define

\[
W_{jk}=
\mathbf1[0<|p_j-p_k|\leq b]
\exp\left(
\frac{d_j^\top d_k}{\tau_g}
-\frac{|p_j-p_k|}{\lambda}
\right)
\]

and

\[
G=\operatorname{diag}(W\mathbf1)^{-1}W.
\]

Use zero rows for isolated nodes.

This is equivalent to a masked attention kernel with an additive relative-position bias.

I recommend multiplicative positional and semantic affinities, followed by normalization. Simply adding independently normalized semantic attention and unnormalized positional decay creates an uncontrolled mixture.

Remove self-loops because \(d_j^\top d_j=1\) can otherwise dominate the neighborhood.

### What diffusion actually does

\[
D^{(1)}=((1-\alpha)I+\alpha G)D
\]

\[
D^{(2)}=G^2D.
\]

The first is residual neighborhood smoothing. The second is a two-step random-walk expectation.

Neither automatically produces contextual language understanding.

For a connected, aperiodic graph,

\[
\lim_{t\rightarrow\infty}G^tD
=\mathbf1\pi^\top D,
\]

where

\[
\pi_j=\frac{\sum_kW_{jk}}{\sum_{u,v}W_{uv}}.
\]

All token representations converge to the same degree-weighted document vector.

More precisely, because \(W\) is symmetric, \(G\) is similar to a symmetric normalized adjacency matrix. Each spectral component is multiplied by \(\mu_\ell^t\). Residual diffusion changes this multiplier to \(1-\alpha+\alpha\mu_\ell\) per step.

Two important qualifications:

- Finite diffusion does **not** necessarily reduce algebraic rank. It can substantially reduce effective rank.
- Removing self-loops permits periodic graphs, for which convergence can fail. Residual diffusion with \(0<\alpha<1\) resolves periodicity on connected components.

### The killer observation

Without renormalizing the diffused embeddings, for any query vector \(q\),

\[
\max_j q^\top(GD)_j
\leq\max_j q^\top d_j.
\]

Every diffused representation is a convex combination of existing representations, assuming stochastic rows.

Consequently, diffusion cannot improve raw MaxSim. It can only preserve or decrease it.

Renormalization breaks this inequality, but can amplify weak or ambiguous directions.

**Recommendation:** retain original MaxSim. Treat diffused MaxSim as a diagnostic ablation, never the centerpiece.

---

## 1.3 Multi-hop query-concept bridges

This is substantially more promising.

Define query-document similarities

\[
S=QD^\top,
\qquad
a_{ij}=
\frac{\exp(S_{ij}/\tau_q)}
{\sum_l\exp(S_{il}/\tau_q)}.
\]

Write \(A\in\mathbb R^{m\times n}\) for the attention matrix.

Then

\[
B^{(0)}=AA^\top,
\]

\[
B^{(1)}=AGA^\top,
\]

\[
B^{(2)}=AG^2A^\top.
\]

These have precise interpretations.

| Quantity | Actual interpretation |
|---|---|
| \(B^{(0)}_{ik}\) | Probability that independent attention samples select the same position |
| \(B^{(1)}_{ik}\) | Probability that one graph transition lands on an independently sampled endpoint |
| \(B^{(2)}_{ik}\) | Corresponding probability after two transitions |

For example,

\[
B^{(2)}_{ik}
=\sum_{j,u,l}a_{ij}G_{ju}G_{ul}a_{kl}.
\]

The intermediate position \(u\) provides a mathematically explicit bridge.

But there are four serious traps.

### Trap A — Softmax invents evidence

Even when a query concept is completely absent,

\[
\sum_j a_{ij}=1.
\]

Every concept receives an attention distribution.

Use v3-compatible confidence:

\[
c_i=
\operatorname{clip}\left(
\frac{\max_j S_{ij}-0.25}{0.75},0,1
\right).
\]

Override \(c_i=1\) for exact lexical matches within the scored region.

Weight every concept pair by \(c_ic_k\).

### Trap B — Document-length bias

With uniform attention over \(n\) nodes and stochastic \(G\),

\[
a_i^\top G^h a_k=\frac1n.
\]

Short documents receive larger bridge scores even under complete irrelevance.

Use fixed-size windows, and compare against a graph-aware null distribution.

### Trap C — Two-hop backtracking

The path

\[
j\rightarrow u\rightarrow j
\]

does not establish a relationship between two distinct positions.

Remove its contribution:

\[
\widetilde B^{(2)}
=A\left[G^2-\operatorname{diag}(G^2)\right]A^\top.
\]

This removes immediate returns, although it does not guarantee an independent semantic bridge.

### Trap D — Locality is not reasoning

For bandwidth \(b\),

\[
(G^2)_{jk}=0
\quad\text{when}\quad
|p_j-p_k|>2b.
\]

A bandwidth of eight permits a maximum two-hop displacement of sixteen tokens.

Calling this cross-sentence entity reasoning would be unjustified. Genuine long-range bridges require additional sparse edges linking repeated entities or semantically related distant mentions.

**Verdict:** one-hop attention deserves immediate experimentation. Two-hop attention must earn its inclusion through incremental ablation.

---

## 1.4 Directional asymmetric attention

For consecutive query concepts, define

\[
K^+_{jl}
=\mathbf1[0<p_l-p_j\leq b]
e^{-(p_l-p_j)/\lambda},
\]

\[
K^-=(K^+)^\top.
\]

Then

\[
F_{ik}=a_i^\top K^+a_k,
\qquad
R_{ik}=a_i^\top K^-a_k.
\]

A useful directional feature is

\[
O_{ik}=[F_{ik}-R_{ik}]_+.
\]

This captures soft semantic ordering.

It can distinguish evidence arrangements such as:

> drug inhibits enzyme

versus

> enzyme inhibits drug

provided the static embeddings and positions retain the relevant distinctions.

The existing `lexical_v2.py` already implements `ordered_prox` using exact consecutive query terms, inverse gaps and a maximum gap of eight.

Therefore, the most interesting incremental feature is **semantic order involving at least one unmatched query term**.

Using only \(j^*(i)=\arg\max_jS_{ij}\) is cheaper, but throws away repeated occurrences and makes the feature unstable. Prefer top-four attention positions.

---

## 1.5 Tiny asymmetric bilinear attention

This is the highest-ceiling learned extension.

\[
s_\theta(q,d)
=q^\top(I+UV^\top)d
\]

with

\[
U,V\in\mathbb R^{d\times r}.
\]

Equivalently,

\[
s_\theta(q,d)
=q^\top d+(U^\top q)^\top(V^\top d).
\]

For \(d=512\):

| Rank | Learned parameters |
|---:|---:|
| 16 | 16,384 |
| 32 | 32,768 |

The identity term preserves the existing embedding geometry at initialization.

The asymmetric correction can learn relationships such as query terminology versus answer terminology.

### Distillation objective

Use the existing source-train teacher logits.

Let \(T_{qd}\) be the Qwen score, and define a smooth token aggregation

\[
H_\theta(q,D)=
\sum_iw_i\tau
\log\left(
\frac1n\sum_j e^{s_\theta(q_i,d_j)/\tau}
\right).
\]

Train the residual

\[
f_\theta=B+\gamma(H_\theta-H_0),
\]

where \(B\) is frozen v3.

Minimize within-query teacher margin error:

\[
\mathcal L=
\mathbb E_{q,a,b}
\left[
(f_{\theta,qa}-f_{\theta,qb})
-\beta(T_{qa}-T_{qb})
\right]^2
+\eta(\|U\|_F^2+\|V\|_F^2).
\]

Use source-train-only validation, hard negatives and query-balanced sampling.

Initialize one factor randomly and the other at zero. Initializing both at zero produces zero gradients.

Two scientific qualifications:

- Inference is closed-form linear algebra. Training this factorization is generally nonconvex.
- Document-level teacher logits cannot uniquely identify token-level attention or asymmetric relations.

Precompute \(V^\top d_j\) per vocabulary term. The additional inference work becomes \(O(mnr)\) after projection.

I would publish this separately as **GraphAttn-Distill**, preserving a genuinely training-free attention track.

---

# 2. The six features worth testing

Let

\[
w_i=\frac{\operatorname{mass}_i}
{\sum_k\operatorname{mass}_k},
\]

using the existing v3 query weighting, including unseen query terms.

For distinct concept pairs define

\[
\mathcal P(X)=
\frac{\sum_{i<k}w_iw_kc_ic_kX_{ik}}
{\sum_{i<k}w_iw_k+\epsilon}.
\]

Use zero for queries with fewer than two concepts.

| Priority | Feature | Expected value |
|---|---|---|
| 1 | Local semantic joint coverage | High |
| 2 | Confidence-gated one-hop bridge | High |
| 3 | Semantic residual order | Medium–high |
| 4 | Low-rank distilled alignment | High ceiling, transfer risk |
| 5 | Non-returning two-hop bridge | Experimental |
| 6 | Attention concentration | Supporting feature |

These are research priors, not measured improvements.

### F1 — Local semantic joint coverage \(J\)

For each window \(u\), compute v3-style concept evidence \(c_{iu}\).

\[
\boxed{
J=\max_u
\frac{
\sum_{i<k}w_iw_kc_{iu}c_{ku}
}{
\sum_{i<k}w_iw_k+\epsilon
}}
\]

This is my favorite first experiment.

It rewards documents that explain multiple query concepts together within one passage.

It also has an \(O(m)\) implementation per window:

\[
\sum_{i<k}x_ix_k
=\frac{(\sum_ix_i)^2-\sum_ix_i^2}{2}.
\]

No graph is required. It provides a critical control for deciding whether graph attention adds anything beyond localized evidence.

### F2 — One-hop bridge \(H_1\)

Let \(P\) be a position-only transition matrix with the same support and normalization as \(G\).

Define

\[
\boxed{
H_1=\mathcal P\left(
\left[\operatorname{sym}(AGA^\top-APA^\top)\right]_+
\right)
}
\]

where \(\operatorname{sym}(X)=(X+X^\top)/2\).

This isolates the incremental contribution of semantic edge weights over positional proximity.

Also retain raw \(AGA^\top\) as an ablation. Subtraction might remove useful locality.

### F3 — Semantic residual order \(O\)

\[
\boxed{
O=
\frac{\sum_{(i,k)\in C}
\sqrt{w_iw_k}\,c_ic_k
(1-M_iM_k)[F_{ik}-R_{ik}]_+}
{\sum_{(i,k)\in C}\sqrt{w_iw_k}+\epsilon}
}
\]

Here \(C\) contains consecutive query occurrences and \(M_i\) indicates exact document matching.

This targets the coverage gap left by `ordered_prox`.

### F4 — Distilled residual \(L\)

\[
\boxed{L=[H_\theta-H_0]_+}
\]

Use an out-of-fold trained bilinear kernel for source-train feature generation.

Also test the signed residual separately. Clipping preserves nonnegative fusion inputs but loses the ability to penalize misleading matches.

### F5 — Two-hop bridge \(H_2\)

Define

\[
\mathcal R(G)=G^2-\operatorname{diag}(G^2).
\]

Then

\[
\boxed{
H_2=\mathcal P\left(
\left[
\operatorname{sym}
\left(A[\mathcal R(G)-\mathcal R(P)]A^\top\right)
\right]_+
\right)
}
\]

The position-only control is essential.

### F6 — Attention concentration \(C_a\)

\[
\boxed{
C_a=\sum_iw_ic_i
\left(1-\frac{\mathcal H(a_i)}{\log n}\right)
}
\]

Use zero for \(n\leq1\), and compute entropy before top-\(k\) truncation.

This measures how localized the semantic evidence is.

I would test it primarily as a confidence modifier. Repeated valid evidence can have high entropy, while accidental rare matches can have low entropy.

### What I would reject initially

- Full dense document self-attention.
- More than two propagation steps.
- Diffused embeddings as replacements for original embeddings.
- Ungated softmax bridge probabilities.
- Arbitrary graph centrality features.
- Claims that attention concentration measures reasoning or factual correctness.

For argumentative retrieval specifically, these mechanisms can recover related evidence while remaining blind to stance, negation and entailment.

---

# 3. Concrete CPU implementation

## 3.1 What the repository actually supports

I inspected all three requested modules.

| Existing structure | Implication |
|---|---|
| `LexicalV2Batch.query.mass` | Reuse exact query weighting |
| `batch.token_matched` | Reuse exact-match residual masks |
| `batch.best_window` | Existing 64-token passage selection |
| `batch.best_window_index` | Align graph and static passages |
| `lexical.forward(docs)` | Distinct vocabulary terms, **not occurrence order** |
| `StaticV2Extractor._term_vectors` | Already encoded normalized vocabulary vectors |
| `DualStaticV3Extractor._evidence()` | Already computes whole-word similarities |
| `RESIDUAL_THETA` | Frozen at 0.25 |
| `window_spans()` | 64 tokens, stride 32, final anchored window |

The most important implementation detail is that `forward()` cannot directly construct the graph. It discards occurrence order.

Build a compact occurrence-level side index from the original positional postings, retaining unfiltered positions and field boundaries.

Reuse the vocabulary embeddings. Do not tokenize every candidate again.

## 3.2 The latency constraint is already violated

The existing [pool comparison](artifacts/v3/pool_comparison.md) reports:

| U4 measurement | Value |
|---|---:|
| Mean candidates | 136.3 |
| Reported p95 candidate count | 165.6 |
| Retrieval | 4.7 ms/query |
| Feature extraction | 44.9 ms/query |
| Combined estimate | **49.6 ms/query** |

Feature extraction is prorated from the larger union, so this is an estimate rather than a direct isolated U4 benchmark.

**A sub-15 ms end-to-end system requires optimizing v3 itself.** Adding a fast graph alone cannot accomplish it.

Fortunately, frozen P2 uses only:

```python
lex_v2_1 + static_agree + static_res_maxsim
```

The current extractor additionally computes several unused features, including MRL residuals, lead cosines and passage cosines.

Implement a specialized P2 inference path:

1. Compute only required lexical columns.
2. Reuse whole-document Potion and MRL retrieval scores, filling missing source scores from cached document vectors.
3. Compute only Potion residual MaxSim.
4. Reuse its similarity computations for graph attention.
5. Compute graph features on a frozen v3 top-32 cascade initially.

Verify numerical and ranking parity before adding graph features.

## 3.3 Recommended initial configuration

| Parameter | Initial value |
|---|---:|
| Graph backend | Potion |
| Graph reranking depth | 32 |
| Window length | 64 |
| Windows per document | 1 initially |
| Query concepts | Up to 8 highest-mass |
| Attention endpoints | Top 4 per concept |
| Graph bandwidth | 8 |
| \(\lambda\) | 4 |
| \(\tau_q\) | 0.08 |
| \(\tau_g\) | 0.15 |
| Precision | float32 |
| Propagation depth | 2 maximum |

These are proposed engineering defaults, not discovered constants.

Long queries should retain all terms in v3. Cap only the graph computation, preserving original query order and full-query normalization.

A second window selected by static evidence is a worthwhile ablation because the lexical best window can miss semantic-only evidence.

## 3.4 Banded NumPy propagation

Store only the upper diagonal bands of the symmetric affinity matrix \(W\).

```python
import numpy as np


def band_operator(W):
    """
    W: [B, N, b]
    W[:, j, h-1] = affinity(j, j+h)

    Invalid, padded and cross-field edges are zero.
    """
    B, N, width = W.shape

    degree = W.sum(axis=2)

    for h in range(1, width + 1):
        degree[:, h:] += W[:, :-h, h - 1]

    inv = np.divide(
        1.0,
        degree,
        out=np.zeros_like(degree),
        where=degree > 0,
    )

    def step(X):
        # X: [B, N, M]
        Y = np.zeros_like(X)

        for h in range(1, width + 1):
            w = W[:, :-h, h - 1, None]

            Y[:, :-h] += w * X[:, h:]
            Y[:, h:] += w * X[:, :-h]

        return Y * inv[:, :, None]

    # Exact diagonal of G² without constructing G².
    returns = np.zeros_like(degree)

    for h in range(1, width + 1):
        w = W[:, :-h, h - 1]

        r = w**2 * inv[:, :-h] * inv[:, h:]

        returns[:, :-h] += r
        returns[:, h:] += r

    return step, returns


def bridges(A, W):
    """
    A: [B, N, M], attention over N positions
    W: [B, N, b], symmetric graph bands
    """
    step, returns = band_operator(W)

    A1 = step(A)
    A2 = step(A1) - returns[:, :, None] * A

    AT = A.swapaxes(1, 2)

    return AT @ A, AT @ A1, AT @ A2
```

I checked the propagation and return-removal calculation numerically against explicit dense matrices on a synthetic batch. Maximum float64 discrepancy was approximately \(1.4\times10^{-17}\).

That verifies the algebra, not production latency.

### Constructing the bands

For contiguous occurrence slots with original positions `pos`:

```python
def graph_bands(E, pos, valid, field,
                width=8, tau=0.15, lam=4.0):
    B, N, _ = E.shape
    W = np.zeros((B, N, width), dtype=np.float32)

    for h in range(1, width + 1):
        gap = pos[:, h:] - pos[:, :-h]

        keep = (
            valid[:, :-h]
            & valid[:, h:]
            & (field[:, :-h] == field[:, h:])
            & (gap > 0)
            & (gap <= width)
        )

        sim = np.einsum(
            "bnd,bnd->bn",
            E[:, :-h],
            E[:, h:],
        )

        W[:, :-h, h - 1] = np.where(
            keep,
            np.exp((sim - 1.0) / tau - gap / lam),
            0.0,
        )

    return W
```

Subtracting one inside the exponential is numerically convenient and cancels under row normalization.

Precompute these unnormalized affinities offline. Window extraction must zero outgoing edges and renormalize the remaining graph.

### Complexity

Let \(C\) be the number of scored documents.

| Operation | Complexity |
|---|---:|
| Dense graph construction | \(O(Cn^2d)\) |
| Banded graph construction, offline | \(O(Cnbd)\) |
| Query similarity | \(O(Cmnd)\) |
| Each propagation | \(O(Cnbm)\) |
| Bridge aggregation | \(O(Cnm^2)\) |
| Stored graph affinities | \(O(Cnb)\) |

At \(C=32,n=64,m=8,b=8\), two propagation steps require approximately 524,288 directed edge-channel contributions.

This is modest. Memory access, vocabulary gathering, Python allocation and the existing v3 feature path are likely more important than arithmetic throughput.

Benchmark with fixed CPU thread counts and warm caches. Report both incremental graph latency and total retrieval-to-ranking latency.

---

# 4. PySR discovery strategy

## 4.1 Search over attention invariants first

Freeze

\[
B=\texttt{bm26\_nanohybrid\_v3}.
\]

Give PySR the following inputs:

```text
B
joint_coverage
bridge_1
bridge_2
semantic_order
attention_concentration
distilled_residual   # separate experiment
```

For the first search, preserve v3 as an explicit additive anchor:

\[
f=B+g(J,H_1,H_2,O,C_a).
\]

This makes incremental value identifiable and prevents symbolic regression from simply rediscovering different lexical weighting.

Use positive affine combinations, products, square roots and `log1p`, with certified nonnegative domains.

## 4.2 Five strictly monotone candidate laws

All coefficients below are strictly positive. Strict monotonicity refers to each included independent feature on its nonnegative domain. It does not imply monotonicity in the underlying token similarities after softmax normalization.

### G1 — Joint coverage

\[
\boxed{B+aJ}
\]

One constant. The essential cheap control.

### G2 — Local relational evidence

\[
\boxed{B+aJ+bH_1+cO}
\]

Three constants. **My preferred initial GraphAttn candidate.**

### G3 — Diminishing returns

\[
\boxed{
B+a\sqrt J+b\sqrt{H_1}+c\sqrt{H_2}+dO
}
\]

Four constants. Tests whether weak bridge evidence is disproportionately informative.

### G4 — Cross-depth agreement

\[
\boxed{
B+aJ+bH_1+cH_2+d\sqrt{H_1H_2}
}
\]

Four constants. The positive linear terms preserve strict monotonicity even when the other hop is zero.

### G5 — Confidence-modulated attention

\[
\boxed{
B+aJ+b(H_1+H_2)(1+C_a)+cO+dC_a
}
\]

Four constants. Strictly increasing even when bridge evidence vanishes.

Also test the zero-fitted-constant reference:

\[
\boxed{B+J+H_1+O}
\]

The original P2 is zero-constant at the outer fusion level. It still inherits fitted lexical coefficients, a residual threshold and trained static embeddings. Apply the same accounting honestly to GraphAttn.

### Search protocol

- Use source-train Qwen teacher margins.
- Balance datasets and queries.
- Reuse the v3 search budget of five seeds, two losses and 80 iterations initially.
- Limit fitted constants to four.
- Reject uncertified expressions.
- Penalize measured execution cost alongside symbolic complexity.
- Polish coefficients on the existing polishing half only.
- Select one challenger before opening the evaluation half.

For distilled features, use cross-fitting to prevent PySR from rewarding in-sample teacher memorization.

---

## 4.3 Can PySR evolve the attention kernel itself?

**Yes. This is arguably the more original research direction.**

Define edge variables

\[
x=\frac{1+\cos(d_j,d_k)}2,
\quad
p=\frac1{1+|p_j-p_k|},
\quad
z=\operatorname{normalizedIDF}(d_k).
\]

Search for a nonnegative kernel

\[
W_{jk}=\phi(x,p,z).
\]

Possible symbolic discoveries include

\[
\phi_1=x^2p,
\]

\[
\phi_2=p\sqrt{xz},
\]

\[
\phi_3=xp(1+az),
\]

\[
\phi_4=p^2\log(1+ax),
\]

\[
\phi_5=\sqrt{xp}+bzp.
\]

These can even eliminate exponential attention.

However, there is a crucial distinction:

**Qwen document logits are not edge labels.** Ordinary row-wise PySR regression cannot learn this kernel correctly by assigning the document score to every edge.

Each candidate expression must be evaluated through the complete ranking computation:

```text
PySR expression φ
      ↓
Evaluate cached document edges
      ↓
Normalize graph rows
      ↓
Compute query-conditioned bridges
      ↓
Compute document scores
      ↓
Compute within-query teacher margin loss
      ↓
Return scalar fitness to PySR
```

PySR supports custom Julia objectives through `loss_function`, as implemented in its [official source](https://github.com/MilesCranmer/PySR/blob/master/pysr/sr.py). This requires a grouped graph-level objective with cached query, edge and document offsets.

Three additional constraints matter:

1. **Scale non-identifiability.** For every \(c>0\), row normalization gives \(G(cW)=G(W)\). Remove redundant multiplicative constants.
2. **Asymmetry.** Destination IDF produces directed affinities. Either symmetrize the IDF input or adapt the optimized symmetric-band implementation.
3. **Monotonicity.** Increasing one edge weight decreases other normalized transition probabilities. Monotone kernels do not guarantee globally monotone ranking scores.

I would first search over precomputed invariants, then conduct direct kernel evolution on a smaller source-train subset with the fusion law frozen.

Searching the kernel and fusion simultaneously would introduce excessive freedom and complicate attribution.

---

# 5. Scientific pass/fail gate

## 5.1 The actual frozen baseline

From [frozen_nano_v3.json](artifacts/v3/frozen_nano_v3.json):

| Dataset | P2 selection NDCG@10 |
|---|---:|
| NFCorpus | 0.353600 |
| FiQA | 0.277320 |
| CQADupStack-Unix | 0.332109 |
| **Macro** | **0.321010** |

One important correction from the [selection report](artifacts/v3/nano_selection.md): P2 was selected for simplicity within the 0.002 tolerance. N9-polished actually achieved 0.3219.

A more complex graph model must justify its complexity.

## 5.2 Mandatory ablation ladder

Use exactly the same U4 candidates, query IDs, relevance judgments, exclusions and tie-breaking.

| ID | System | Scientific question |
|---|---|---|
| A0 | Frozen P2 | Baseline |
| A1 | P2 + joint coverage | Does passage-level conjunction suffice? |
| A2 | A1 + position-only attention | Does proximity suffice? |
| A3 | A2 + semantic one-hop | Do semantic edges help? |
| A4 | A3 + residual order | Does semantic direction help? |
| A5 | A4 + two-hop | Does depth help? |
| A6 | A4 + distilled kernel | Does learned asymmetry help? |
| A7 | A4 + shuffled semantic edges | Negative control |
| A8 | A4 + diffused MaxSim | Does contextual smoothing help? |

Shuffle semantic affinities within distance bins to preserve the locality distribution.

For a cascade, evaluate its actual ranking with the original v3 tail preserved. Never compare a full-pool experimental ranking against a different candidate set.

## 5.3 Proposed preregistered promotion criterion

I would impose the following gate.

For each dataset \(s\) and query \(q\),

\[
\delta_{sq}
=\operatorname{NDCG@10}_{sq}(G)
-\operatorname{NDCG@10}_{sq}(P2).
\]

Define

\[
\Delta=\frac13\sum_s
\frac1{|Q_s|}\sum_{q\in Q_s}\delta_{sq}.
\]

Promote only if **all** conditions pass:

| Criterion | Required result |
|---|---|
| Macro improvement | \(\Delta\geq0.0030\) |
| Absolute macro NDCG@10 | \(\geq0.324010\) |
| Paired uncertainty | 95% bootstrap lower bound \(>0\) |
| Dataset consistency | At least 2 of 3 improve |
| Worst dataset regression | No worse than −0.0030 |
| Increment over G1 | At least +0.0010 macro |
| Semantic graph validity | Beats matched position-only and shuffled controls |
| Two-hop inclusion | At least +0.0010 over matched one-hop variant |
| CPU latency | Warm end-to-end p95 below 15 ms/query |

Use 20,000 paired bootstrap resamples, independently sampling queries within each dataset and retaining equal dataset weights.

These thresholds are proposed acceptance criteria, not results.

If multiple challengers are tested for promotion on the same half, apply multiplicity correction. Prefer locking one primary challenger beforehand.

### The unavoidable holdout issue

The existing selection half is **already used**. The v3 pipeline explicitly chose P2 using its scores, and the current research question is informed by those results.

It can remain untouched during GraphAttn fitting, but it cannot become a historically independent test set again.

Use the existing split for comparable provisional promotion. Require a genuinely fresh locked evaluation for confirmation, with no target-driven equation revisions.

For zero-shot BEIR, retain the repository's distinction between development-informed legacy datasets and genuinely fresh targets. Report long-query and multi-concept strata separately, with their definitions frozen beforehand.

---

# 6. Final research recommendation

I would prioritize the following architecture:

\[
\boxed{
\begin{aligned}
\operatorname{BM26\text{-}GraphAttn}
={}&\underbrace{
\text{lex}_{v2.1}
+\sqrt{[P]_+[M]_+}
+R_P}_{\text{frozen NanoHybrid v3}}\\
&+\underbrace{aJ+bH_1+cO}_{\text{query-conditioned relational evidence}}.
\end{aligned}
}
\]

Then let two-hop attention, low-rank distillation and symbolic kernel discovery compete independently for additional improvement.

My strongest hypothesis is that **local joint semantic coverage and confidence-gated one-hop attention will contribute more transferable relevance than embedding diffusion or deeper graph walks.**

If the simple joint-coverage control matches the graph, keep the simpler law.

If semantic edges beat positional controls, and two-hop paths independently improve ranking, then BM26 has discovered something genuinely interesting: a compact, explicit mathematical mechanism for relational retrieval with zero transformer layers at inference.

That would be a meaningful result even if PySR ultimately discovers an equation only a few operators long.