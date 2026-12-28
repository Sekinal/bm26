# BM26 — adversarial research design review

**My verdict: the current implementation is a promising lexical reranking experiment, but it is not yet a credible successor to BM25.**

The distinction matters enormously. You could discover a beautiful equation that beats BM25 on every benchmark you selected and still have demonstrated nothing about whether it is a better first-stage retrieval function.

I inspected all five requested files, checked the installed PySR 2.7.3 interface, and reproduced several feature and evaluation problems with synthetic examples. I also checked the BEIR evaluator, TREC metric implementation, and teacher documentation.

There are three problems I would address before spending a single Colab GPU-hour on distillation.

1. Your evaluation metric disagrees with BEIR on graded relevance.
2. Your symbolic search currently has no representation capable of discovering a genuine per-term retrieval law.
3. Your training distribution is conditional on BM25 already succeeding.

All three are fixable.

---

# 1. Per-term versus document-level formulation

## You should build both, with different scientific claims

I would restructure BM26 into three explicitly distinct experiments.

| Model | Formulation | Intended contribution | Priority |
|---|---|---|---|
| **BM26-T** | Additive per-term equation | First-stage retrieval function | Primary |
| **BM26-D** | Document-level lexical equation | Lightweight lexical reranker | Primary |
| **BM26-H** | Lexical equation plus static similarity | Hybrid reranker | Secondary |

Your existing `bm26_pure` and `bm26_plus` modes are both variants of BM26-D.

Calling the first one *pure* is reasonable in terms of its inputs, but potentially misleading scientifically. It already contains substantial human-designed retrieval structure through IDF-weighted aggregation, logarithmic TF, proximity, and coverage.

## 1.1 BM26-T — the genuinely interesting research problem

Start with

\[
S_\theta(q,d)=
\sum_{t\in U(q)\cap d}
w_q(t)\,
f_\theta\left(
tf_{t,d}, I_t, L_d
\right)
\]

where

\[
I_t=\log\frac{N+1}{df_t+0.5},
\qquad
L_d=\frac{|d|}{\operatorname{avgdl}}
\]

and \(U(q)\) is the set of unique analyzed query terms.

Initially, use \(w_q(t)=1\). Benchmark raw query frequency and logarithmic query frequency separately.

This formulation allows PySR to rediscover BM25-like saturation, invent alternative normalization functions, and potentially find something genuinely new.

I would run two search families.

### Family A — unrestricted additive discovery

\[
S(q,d)=\sum_t f_\theta(tf,I,L)
\]

This permits nonlinear IDF transformations and interactions between rarity, frequency, and document length.

### Family B — structured additive discovery

\[
S(q,d)=\sum_t I_t\,g_\theta(tf,L)
\]

I expect Family B to generalize better under your computational budget. It removes an enormous amount of unnecessary search complexity while retaining the central unsolved design question of TF saturation versus document length.

Include the following as a sanity-check target that PySR should be able to rediscover from synthetic BM25 labels.

\[
g(tf,L)=\frac{tf}{tf+a+bL}
\]

With positive constants, this already represents the ranking-equivalent BM25 family.

**If your search cannot rediscover BM25 when BM25 itself is the teacher, do not trust its failure to find something better with BGE.**

## 1.2 Can PySR actually evolve a per-term equation?

Yes. You need a custom grouped objective.

The incorrect approach would be to create one training row per matching term and assign every term the teacher's document score. That creates systematically incorrect supervision.

Instead, flatten the matching terms into a matrix and maintain segment boundaries.

```text
Term features             Document        Query
tf    idf    dl_ratio
3     5.2    1.4          d0              q0
1     2.1    1.4          d0              q0
2     5.2    0.8          d1              q0
1     3.3    1.1          d2              q1
...
```

Each candidate expression is evaluated vectorially.

\[
v_i=f_\theta(X_i)
\]

Then reduce by document.

\[
s_j=\sum_{i\in\operatorname{segment}(j)}v_i
\]

Finally, compute the ranking loss over documents belonging to the same query.

The installed PySR interface supports a full custom Julia `loss_function`, including `eval_tree_array`. It also supports `loss_function_expression` for expression-level control.

The critical implementation requirements are:

- Keep document offsets and query offsets in Julia-accessible arrays.
- Never expose document IDs, query IDs, or teacher ranks as searchable features.
- Disable ordinary row-level batching.
- If batching is necessary, sample complete queries and reconstruct their segments.
- Keep the grouped objective inside Julia. Python callbacks per candidate expression will destroy throughput.
- Apply the same aggregation during inference and validation.

There is no fundamental need to fork PySR for this.

## 1.3 BM26-D — allow non-additive interactions

Some of the strongest lexical signals cannot be expressed as a sum of independent unigram contributions.

\[
S(q,d)=
F_\theta(
B,C,C_I,T,P,H,L
)
\]

For example, an equation could reward lexical coverage only when matching terms occur near one another.

An illustrative hypothesis is

\[
S(q,d)=
\widehat{BM25}
\left(1+\alpha C_I\right)
+\beta H
\]

That is a valid compact reranking equation. It is also a different class of model from BM25.

## 1.4 Can PySR discover both levels jointly?

Yes, through a structured architecture.

\[
S(q,d)=
h_\phi\left(
\sum_t f_\theta(tf,I,L),
C_I,H,T
\right)
\]

There are three ways to implement this:

| Approach | Difficulty | Recommendation |
|---|---|---|
| Evolve \(f\), freeze it, evolve \(h\) | Moderate | Start here |
| Alternate optimization of \(f\) and \(h\) | High | Later experiment |
| Joint structured expression with custom reduction | High | Research extension |

Use out-of-fold predictions from the first stage when fitting the second if you want an unbiased stacking experiment.

I would avoid joint evolution initially. It introduces identifiability problems, increases the search space, and makes interpretation substantially harder.

## 1.5 Be precise about Lucene and SQLite compatibility

A per-term equation is necessary for straightforward inverted-index integration, but insufficient to guarantee drop-in compatibility.

Lucene's standard similarity scorer receives frequency and encoded document norms. Arbitrary token positions are not directly available through that interface. Its scoring contract also imposes restrictions relevant to efficient competitive scoring. [Lucene Similarity implementation](https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/search/similarities/Similarity.java)

SQLite FTS5 supports custom auxiliary ranking functions that can access match information, including positional information with appropriate indexing configuration. [SQLite FTS5 documentation](https://www.sqlite.org/fts5.html)

Therefore, separate these tracks:

- **BM26-T0** uses TF, IDF, and document length.
- **BM26-TP** additionally uses positions or fields.
- **BM26-D** uses document-wide interactions.

For T0, enforce or verify

\[
f\geq0,\qquad
\frac{\partial f}{\partial tf}\geq0,\qquad
\frac{\partial f}{\partial I}\geq0,\qquad
\frac{\partial f}{\partial L}\leq0.
\]

Also require zero contribution for absent terms by construction.

Otherwise, your winning equation may be difficult to deploy efficiently with standard pruning implementations.

---

# 2. Feature engineering — audit of all 12 features

The current feature set is better than a naive lexical feature set, but it contains redundancy, subtle biases, and two especially problematic positional definitions.

## 2.1 Feature-by-feature verdict

| Feature | Verdict | Problem | Recommendation |
|---|---|---|---|
| `bm25` | Keep | Query-dependent magnitude | Add normalized version |
| `sum_idf_logtf` | Modify | Unbounded TF and query scale | Normalize by query IDF mass |
| `sum_idf` | Remove from compact set | Redundant with `idf_cov` within query | Retain for ablation |
| `dl_ratio` | Keep | Heavy right tail | Add compressed alternative |
| `cov` | Keep | Treats rare and common terms equally | Useful complementary signal |
| `idf_cov` | Essential | OOV terms distort denominator | Define denominator explicitly |
| `title_cov` | Modify | Missing fields and duplicated title evidence | Add field-aware features |
| `mean_first_pos` | Modify | Conditional on matched terms, relative-length bias | Use coverage-weighted early evidence |
| `prox` | Replace | Arbitrary singleton score and coverage pathology | Pairwise harmonic proximity |
| `bigram_hit` | Fix | Artificial adjacency and field crossings | Preserve original token offsets |
| `max_idf_tf` | Modify | Scale varies, name inaccurate | Normalize and rename |
| `q_len` | Remove initially | Query-only shortcut and domain fingerprint | Reintroduce in interaction ablation |

## 2.2 The scale problem is real, but be mathematically precise

Your IDF at `index.py:163` simplifies to

\[
I_t=\log\frac{N+1}{df_t+0.5}.
\]

If \(df_t/N\) remains constant as the corpus grows, IDF is approximately invariant.

The problematic regime is rare terms with small absolute document frequency. Their IDF can grow approximately as \(\log N\).

So I would **not** automatically divide every IDF by \(\log N\). That changes the interpretation of terms whose relative frequency is stable across collections.

Instead, define

\[
Z_q=\sum_{t\in U(q)}w_q(t)I_t.
\]

With \(w_q(t)=1\), define the following features.

### Normalized BM25

\[
B=
\frac{
\sum_{t\in q\cap d}
I_t
\frac{(k_1+1)tf}{tf+k_1(1-b+bL)}
}{
Z_q+\epsilon
}
\]

This is bounded by \(k_1+1\).

Divide again by \(k_1+1\) if you want a feature bounded by one.

### Normalized logarithmic TF evidence

\[
A=
\frac{\sum_{t\in q\cap d}I_t\log(1+tf)}
{Z_q+\epsilon}.
\]

### IDF coverage

\[
C_I=
\frac{\sum_{t\in q\cap d}I_t}
{Z_q+\epsilon}.
\]

This normalization preserves the original within-query ranking when applied to an individual score. Its value becomes apparent when PySR combines different features across queries.

Otherwise PySR has to discover how a BM25 score of 20 on a long query relates to a score of 4 on a short query.

That is wasted search capacity.

## 2.3 `sum_idf` is mathematically redundant

At `index.py:295–306`, you calculate

\[
\texttt{sum\_idf}
=
\texttt{idf\_cov}\cdot Z_q.
\]

For a fixed query, these features induce exactly the same ranking.

They differ only in query-dependent scale.

Giving both to PySR enables it to reconstruct query statistics indirectly through division and exploit collection-specific patterns.

Remove `sum_idf` from the compact document-level search.

## 2.4 Your proximity feature has a concrete ranking pathology

At `index.py:310–317`, you define

\[
P=
\begin{cases}
0 & m=0\\
0.5 & m=1\\
\frac{1}{1+\log(1+s-m)} & m\geq2
\end{cases}
\]

where \(m\) is the number of matched unique query terms and \(s\) is the minimum span covering them.

I reproduced this with the query `red fox`.

| Document | `prox` |
|---|---:|
| `red` | 0.5000 |
| `red x x fox` | 0.4765 |
| `red fox` | 1.0000 |

A document matching only one term receives a higher proximity score than a document matching both terms two intervening tokens apart.

There is another issue. Adding one distant matching term can collapse the proximity score of an otherwise excellent local match.

The `_min_term_span` algorithm itself looks correct. The feature definition is the problem.

### Replace it with IDF-weighted harmonic proximity

For query-adjacent pairs, define

\[
\delta_i(d)=
\min_{p\in P(t_i),\,r\in P(t_{i+1})}|p-r|
\]

with distinct token occurrences and same-field matching.

Define

\[
a_i=\sqrt{I_{t_i}I_{t_{i+1}}}.
\]

Then

\[
H(q,d)=
\frac{
\sum_{i=1}^{m-1}
a_i\frac{1}{\max(1,\delta_i(d))}
}{
\sum_{i=1}^{m-1}a_i+\epsilon
}.
\]

Missing pairs contribute zero. Queries with fewer than two terms receive zero.

Advantages:

- Bounded between zero and one.
- No artificial singleton evidence.
- Missing query pairs are penalized naturally.
- A distant match does not destroy all existing local evidence.
- Adjacent query-pair evaluation scales better than all-pairs evaluation for long queries.

Also test an ordered version using \(r>p\).

## 2.5 `bigram_hit` currently invents phrases

Two independent problems exist at `index.py:137–144` and `319–332`.

First, you concatenate title and body before constructing positions.

Second, you remove stopwords before assigning positions.

I reproduced both failures.

| Query | Title | Body | Current `bigram_hit` |
|---|---|---|---:|
| `red fox` | `red` | `fox` | 1.0 |
| `red fox` | Empty | `red and fox` | 1.0 |

Neither contains the literal phrase within a field.

Maintain two representations:

- A normalized unigram stream for retrieval.
- Original token positions and field identities for phrase matching.

Separately expose:

\[
\text{ordered\_bigram\_coverage}
\]

\[
\text{exact\_phrase\_hit}
\]

\[
\text{longest\_ordered\_run}/|q|.
\]

For long ArguAna queries, full-query phrase matching will often be useless. Ordered bigram coverage is much more transferable.

## 2.6 `mean_first_pos` rewards the wrong kind of evidence

Currently you calculate

\[
P_{\text{first}}=
\frac{\sum_{t\in M}I_t p_t/|d|}
{\sum_{t\in M}I_t}.
\]

A document matching only one query term at position zero receives the best possible score.

Also, a match at token 50 looks considerably earlier in a document of 10,000 tokens than in a document of 100 tokens.

Try this instead:

\[
E_\tau=
\frac{
\sum_{t\in M} I_t
\frac{\tau}{\tau+p_t}
}{
Z_q+\epsilon
}.
\]

Start with \(\tau=32\) tokens.

This combines early occurrence with query coverage and avoids making every position relative to a potentially enormous document.

## 2.7 `q_len` is a shortcut waiting to happen

`q_len` is constant across documents belonging to the same query.

By itself, it cannot improve ranking.

In a pointwise regression objective, however, it can help PySR predict query-specific target distributions. It can also act as a proxy for dataset identity.

Your training collections contain very different query distributions from ArguAna.

I would initially exclude `q_len` and allow it only in an explicit interaction experiment.

The same reasoning applies to corpus size, average document length, and other query- or collection-only statistics.

## 2.8 Additional implementation issues

### Inconsistent query-term frequency

At `index.py:291–296`, BM25 and logarithmic TF use raw query frequency, while coverage features use unique terms.

This is defensible if deliberately designed, but repeated words in long argumentative queries can dominate the score.

Benchmark

\[
w_q(t)\in
\left\{
1,\quad
1+\log qtf,\quad
qtf
\right\}.
\]

My default is binary query weighting.

### OOV handling

`term_idf()` gives unseen terms maximum IDF.

Consequently, an unseen technical term can dominate the denominator of `idf_cov` even though no indexed document can match it.

Compare:

\[
Z_q^{\text{known}}=
\sum_{t\in U(q):df_t>0}I_t
\]

against the current all-query normalization.

Use known-term normalization as the primary version and record OOV mass separately.

### Tokenization

`[a-z0-9]+` is an aggressive scientific tokenizer.

It loses Greek symbols, decomposes scientific expressions, and handles chemical and biomedical terms crudely.

Your stopword fallback also makes tokenization context-dependent. An all-stopword field retains its stopwords while an ordinary field removes them.

Freeze a consistent analyzer and benchmark an established English retrieval analyzer separately.

### Tie handling

`np.argpartition()` followed by `argsort()` at `index.py:219–226` does not provide a deterministic document-ID tie policy at the candidate boundary.

This matters when the symbolic formula discovers coarse features such as coverage.

Use a documented deterministic secondary key, including at the cutoff.

---

## 2.9 Missing lexical signals worth implementing

I would prioritize these in order.

### A. BM25F — genuine field normalization

Your current `title_cov` is a weak approximation of field-aware retrieval.

Define

\[
TF_F(t,d)=
\sum_{f\in\{\text{title,body}\}}
\frac{w_f tf_{t,f}}
{1-b_f+b_f|d_f|/\overline{|d_f|}}
\]

and

\[
BM25F=
\sum_t I_t
\frac{(k_1+1)TF_F}{k_1+TF_F}.
\]

Start with title weights \(\{1,2,4\}\).

Keep separate field lengths and frequencies. Your current title-term frozenset is insufficient for BM25F.

Report field-aware results separately because title availability varies across datasets.

### B. Query likelihood with Dirichlet smoothing

This is probably the most valuable missing classical baseline.

\[
QL_\mu(q,d)=
\sum_{t\in q}
qtf_t
\log\frac{tf_{t,d}+\mu p(t|C)}{|d|+\mu}.
\]

Its ranking-equivalent form is

\[
\sum_{t\in q\cap d}
qtf_t
\log\left(1+\frac{tf_{t,d}}{\mu p(t|C)}\right)
-
|q|\log\left(1+\frac{|d|}{\mu}\right).
\]

You need collection term frequencies, which are currently absent as an explicit statistic but can be obtained from postings.

Test \(\mu\in\{250,500,1000,1500,2000,3000\}\).

Use the same in-vocabulary query policy throughout.

### C. BM25+

For matched terms,

\[
BM25^+=
\sum_{t\in M}
I_t
\left[
\frac{(k_1+1)tf}
{tf+k_1(1-b+bL)}
+\delta
\right].
\]

Notice something important.

\[
BM25^+=BM25+\delta\cdot\texttt{sum\_idf}
\]

under consistent query weighting.

**Your existing features already almost contain BM25+.**

With normalized features, the corresponding equation is simply

\[
B+\delta C_I.
\]

This should be a mandatory baseline. Otherwise PySR could rediscover BM25+ and you might mistakenly claim novelty.

### D. Query-independent TF saturation

Add a cheap saturation basis:

\[
A_c=
\frac{1}{Z_q}
\sum_{t\in M}
I_t\frac{tf}{tf+c}.
\]

Start with \(c=1\).

This isolates frequency saturation from document-length normalization and makes it easier for PySR to discover alternative interactions.

### E. Document verbosity and scope

Consider

\[
V_d=\frac{|d|}{|\operatorname{unique}(d)|}.
\]

Two documents of equal length can differ substantially in repetition versus topical breadth.

This is a more interesting experimental length feature than another arbitrary IDF-normalized document-length ratio.

I would give it one ablation, without putting it into the initial search.

---

# 3. Distillation target and loss

## Your weighted z-score MSE is a good engineering baseline

It should not be your only objective.

Let the teacher logit for candidate document \(i\) be \(z_{qi}\). Define

\[
y_{qi}=
\frac{z_{qi}-\mu_q}
{\sigma_q+\epsilon}.
\]

Your proposed weighting is

\[
w_{qi}=\frac{1}{\log_2(r_{qi}+2)}
\]

for zero-based teacher rank.

Use query-normalized weights:

\[
\mathcal L_{\mathrm{MSE}}
=
\frac{1}{|Q|}
\sum_q
\frac{
\sum_i w_{qi}(s_{qi}-y_{qi})^2
}{
\sum_i w_{qi}
}.
\]

I would additionally balance datasets equally.

### The fundamental problem

NDCG is invariant under strictly increasing transformations of the predicted scores.

MSE is not.

A formula with perfect ranking can have terrible MSE. Another formula can produce excellent MSE while systematically reversing the first two documents.

There is a second problem. Standardizing teacher logits independently for every query forces a compact symbolic expression to recover the conditional score distribution of its candidate pool.

That requirement is unnecessary for ranking.

## 3.1 My preferred objective — weighted within-query pairwise logistic

Construct pairs with \(z_i>z_j\).

\[
\mathcal L_{\text{pair}}=
\frac{1}{|Q|}
\sum_q
\frac{
\sum_{(i,j)\in P_q}
w_{ij}\operatorname{softplus}
\left(-\frac{s_i-s_j}{\tau_s}\right)
}{
\sum_{(i,j)\in P_q}w_{ij}
}.
\]

Use

\[
D(r)=
\frac{\mathbf1[r\leq10]}
{\log_2(r+1)}
\]

for one-based ranks.

Define a teacher confidence weight

\[
c_{ij}=
1-\exp\left(
-\frac{|z_i-z_j|}{\tau_t}
\right).
\]

Then

\[
w_{ij}=c_{ij}|D(r_i)-D(r_j)|.
\]

This concentrates the objective on disagreements that matter near the top of the teacher ranking.

It is a fixed teacher-rank discount surrogate, **not true LambdaRank**. Actual LambdaRank uses score-dependent swap changes.

### Pair sampling for Colab

Do not evaluate all 4,950 pairs per 100-document query during every expression evaluation.

Start with 64 sampled pairs per query.

| Pair stratum | Pairs |
|---|---:|
| Teacher ranks 1–5 versus 6–20 | 20 |
| Teacher ranks 1–10 versus 21–100 | 20 |
| Within teacher top 10 | 12 |
| Random and hard disagreements with BM25 | 12 |

Deduplicate, skip teacher ties, and keep sampled pairs fixed within a search run.

Calculate each candidate document score once, then gather score differences using pair indices.

A caution: unregularized logistic ranking loss can reward arbitrarily large score scales when the pairs are separable. Bound constants, regularize score magnitude, or normalize score differences during training.

## 3.2 An even better PySR-friendly alternative — pairwise margin MSE

This is the objective I would implement first after pointwise MSE.

\[
\mathcal L_{\Delta}=
\frac{1}{|Q|}
\sum_q
\frac{
\sum_{i,j}
w_{ij}
\left[
(s_i-s_j)-
\operatorname{clip}(y_i-y_j,-3,3)
\right]^2
}{
\sum_{i,j}w_{ij}
}.
\]

Advantages:

- Invariant to query-specific additive offsets.
- Retains teacher confidence information.
- Avoids the unbounded scale incentive of hard-label logistic loss.
- Cheap arithmetic.
- Compatible with constant optimization.
- Straightforward to implement in Julia.

I suspect this will be highly competitive under a constrained symbolic search budget.

## 3.3 Comparison of all proposed targets

| Objective | Main strength | Main weakness | Priority |
|---|---|---|---|
| Weighted z-score MSE | Simple and stable | Wastes capacity on score calibration | Mandatory baseline |
| Pairwise margin MSE | Efficient, preserves score gaps | Sensitive to teacher margin quality | **First choice** |
| Pairwise logistic | Direct preference learning | Scale and sampling sensitivity | **Second choice** |
| ListNet | Whole-query distribution | Temperature sensitive | Ablation |
| Plackett–Luce / ListMLE | Optimizes permutations | Overweights arbitrary tail ordering unless truncated | Later |
| Sigmoid teacher scores | Bounded targets | Saturation destroys logit differences | Avoid initially |
| Teacher rank percentile | Robust to calibration | Discards confidence | Useful control |
| Direct teacher NDCG@10 | Metric alignment | Piecewise constant, expensive sorting | Validation or late search |

No objective is strictly better in general. You have a compact hypothesis class, noisy teacher, and finite evolutionary budget.

The best theoretical surrogate can lose because PySR cannot efficiently optimize it.

### A warning about teacher rank normalization

Mapping the teacher's best document to 1 and its worst to 0 forces every query to have an excellent candidate.

Some candidate pools contain no relevant documents.

A teacher that assigns uniformly poor logits is giving you useful uncertainty information. Rank normalization discards it. Per-query z-scoring can also amplify noise when the logit standard deviation is tiny.

Use a variance floor and investigate low-confidence queries separately.

---

# 4. Teacher choice, candidate depth, and BEIR splits

## 4.1 BGE-reranker-base is reasonable, with qualifications

`BAAI/bge-reranker-base` is a defensible starting teacher for Colab.

The official model card demonstrates extracting raw logits and using a 512-token maximum input length. [BGE reranker model card](https://huggingface.co/BAAI/bge-reranker-base)

I would use raw logits, with explicit activation control if using a `CrossEncoder` wrapper.

```python
scores = model(**inputs).logits.view(-1).float()
```

Do not accidentally apply sigmoid before collecting your distillation dataset.

However, there are two major risks.

### Teacher contamination

You cannot establish that the teacher has never seen BEIR-related examples merely from your student dataset split.

Your defensible claim is:

> Zero-shot transfer of a symbolic student trained without target-collection relevance judgments.

A stronger claim about the entire teacher-student pipeline requires verified teacher training provenance.

### Teacher mismatch

A neural cross-encoder may rank documents highly for semantic relationships that your lexical features cannot express.

Symbolic regression cannot restore information absent from its input.

Measure the teacher–student gap on a fixed candidate pool and compare it with a strong nonlinear model trained on exactly the same features.

If LightGBM also fails to reproduce the teacher, your feature representation deserves more scrutiny than PySR.

## 4.2 Your maximum training size is much smaller than it sounds

`config.py:85` contains

```python
max_train_rows = 25_000
```

At 100 documents per query, that is only **250 complete queries**.

If sampled evenly, approximately 125 per training dataset.

That is a reasonable smoke test. It is an extremely small foundation for a claim about universal retrieval behavior.

Worse, randomly sampling 25,000 independent rows would break the grouped ranking structure.

Replace this configuration with explicit budgets:

```python
max_train_queries_per_dataset = 500
candidates_per_query = 100
pairs_per_query = 64
max_term_rows = ...
```

A practical progression:

| Experiment | Queries per dataset | Total teacher pairs |
|---|---:|---:|
| Smoke test | 50 | 10,000 |
| Main Colab run | 500 | 100,000 |
| Expanded | 1,500 | 300,000 |

Cache all logits and features to Parquet so evolutionary experiments require no further teacher inference.

## 4.3 Top-100 BM25 introduces selection bias

Your training distribution is

\[
p(d\mid q,d\in\operatorname{Top100}_{BM25}).
\]

A first-stage retrieval model must operate on a broader distribution.

If you only train on BM25's favorite documents, you are teaching BM26 how to rearrange BM25's choices.

You are also excluding documents for which BM25's existing inductive biases are particularly wrong.

### Recommended candidate generation

For BM26-D, keep the standard fixed BM25 top-100 pool.

For BM26-T, construct a diversified training pool.

| Source | Candidates |
|---|---:|
| Default BM25 top documents | 50 |
| Alternative BM25 parameters | 15 |
| Query likelihood | 15 |
| BM25 ranks 101–1000 | 10 |
| Random lexical matches | 10 |

Deduplicate and refill the pool.

Avoid inserting gold-positive documents in the main teacher-only distillation experiment. If you do, label it as a separately supervised candidate-mining experiment.

For evaluation:

- BM26-T retrieves directly from the entire index.
- BM26-D reranks exactly the same candidate IDs as its competing rerankers.
- Test depth sensitivity at 50, 100, 200, and 1000 where practical.

### Critical metric consequence

If BM26-D reranks exactly 100 documents, its Recall@100 is mathematically identical to the candidate generator's Recall@100.

Reporting an improvement there would indicate a bug or a different pool.

Instead calculate the candidate oracle:

\[
\operatorname{OracleNDCG@10}(C_q)=
\frac{\operatorname{DCG@10}
(\operatorname{sort}_{rel} C_q)}
{\operatorname{IDCG@10}(Qrels_q)}.
\]

This tells you how much headroom reranking actually has.

## 4.4 Your dataset split is defensible but statistically fragile

The official BEIR dataset inventory supports the proposed source splits and shows the substantial differences in collection size and judgments. [BEIR dataset inventory](https://github.com/beir-cellar/beir)

| Dataset | Role | Test queries | Main challenge |
|---|---|---:|---|
| NFCorpus | Source | 323 | Specialized medical vocabulary |
| FiQA | Source | 648 | Financial QA, natural language |
| SciFact | Target | 300 | Scientific claim retrieval |
| TREC-COVID | Target | 50 | Graded relevance, pooled judgments |
| ArguAna | Target | 1,406 | Long argumentative queries, counterarguments |

I would retain these for the first experiment.

However, NFCorpus, SciFact, and TREC-COVID have overlapping scientific and biomedical characteristics. This is cross-collection transfer, with less domain diversity than the dataset count suggests.

Your `DatasetName` already contains `scidocs`. Add it as a fourth held-out benchmark if resources permit.

### Recommended split protocol

| Purpose | Data |
|---|---|
| Teacher distillation | NFCorpus train + FiQA train |
| Equation selection | NFCorpus dev + FiQA dev |
| Source generalization | NFCorpus test + FiQA test |
| Locked zero-shot evaluation | SciFact, TREC-COVID, ArguAna, optionally SCIDOCS |

Use the official development splits where available in the pinned dataset revision. Otherwise create a fixed source-training query holdout.

For stronger evidence, run a leave-one-source-out experiment:

1. Train on NFCorpus, validate transfer on FiQA.
2. Train on FiQA, validate transfer on NFCorpus.
3. Freeze the search design.
4. Fit the combined-source model.
5. Evaluate the untouched target collections.

Do not change operators or feature definitions after inspecting target results and continue describing those same targets as untouched.

## 4.5 ArguAna deserves special treatment

ArguAna is a stress test for your entire pipeline.

- Query term repetition becomes significant.
- Full-query phrase features become nearly meaningless.
- Raw BM25 magnitude grows substantially.
- Minimum-span proximity becomes increasingly pathological.
- The teacher may truncate substantial portions of the input.
- Lexical agreement may retrieve supporting arguments instead of counterarguments.

Explicitly enforce identical query/document ID exclusion in accordance with the BEIR evaluation protocol. The official evaluator enables this by default. [BEIR evaluation code](https://github.com/beir-cellar/beir/blob/main/beir/retrieval/evaluation.py)

Apply the exclusion before the candidate cutoff and refill candidates when necessary.

Track teacher truncation rates, including the number of retained document tokens.

I would reserve a minimum document token budget and use a deterministic query truncation policy. Compare against standard longest-first truncation on source validation data.

## 4.6 TREC-COVID exposes a real evaluation bug

At `metrics.py:43`:

```python
gains = np.power(2.0, rel) - 1.0
```

BEIR uses `pytrec_eval` with `ndcg_cut`. The underlying `trec_eval` implementation uses the positive relevance grade itself as the gain. [BEIR evaluator](https://github.com/beir-cellar/beir/blob/main/beir/retrieval/evaluation.py) · [TREC ndcg_cut implementation](https://github.com/usnistgov/trec_eval/blob/master/m_ndcg_cut.c)

For binary relevance, these agree.

For graded relevance, they disagree.

Consider two documents with ideal grades `[2, 1]`, returned as `[1, 2]`.

| Gain function | NDCG |
|---|---:|
| Current implementation | 0.7967 |
| TREC linear gains | 0.8597 |

The current metric exaggerates the penalty for reversing the two documents relative to BEIR.

Change the gain calculation to

```python
gains = np.maximum(rel, 0.0)
```

Better still, use the official evaluator as the reference implementation and test your NumPy version against it.

Also remember that TREC-COVID has only 50 queries and includes varying judgment grades. Report paired confidence intervals and avoid overinterpreting small score differences. [MTEB TREC-COVID qrels](https://huggingface.co/datasets/mteb/trec-covid)

---

# 5. Other serious evaluation and dataset bugs

These deserve their own section because they can invalidate otherwise excellent research.

## 5.1 Silent dataset split fallback

`datasets.py:59`:

```python
chosen_split = (
    split if split in qrels_dict
    else next(iter(qrels_dict.keys()))
)
```

This is unacceptable for a reproducible benchmark.

A misspelled or unavailable split silently becomes another split.

Replace it with an explicit error.

```python
if split not in qrels_dict:
    raise ValueError(
        f"{name}: requested {split!r}, "
        f"available splits: {list(qrels_dict)}"
    )
```

Also, `load_beir_dataset()` defaults to `"test"`.

Your configuration declares training dataset names without training split names. A future pipeline could easily train on source test sets unintentionally.

Make split names explicit in the configuration.

## 5.2 Duplicate documents can produce NDCG above 1

I reproduced this directly using `metrics.py`.

```python
qrels = {"q": {"a": 1}}
rankings = {"q": ["a", "a"]}
```

Your implementation returns approximately

\[
NDCG@10=1.63093.
\]

Recall can exceed one for the same reason.

Reject duplicate document IDs before evaluating rankings.

## 5.3 Qrel filtering discards judgment information

`datasets.py:67` keeps only positive judgments.

This preserves the usual positive-only relevance calculations, but destroys the distinction between explicitly judged nonrelevant and unjudged documents.

That distinction matters for pooled benchmarks and diagnostics.

Keep original qrels, including zero and negative grades, and derive positive relevance views as needed.

Validate:

- Every required query ID exists.
- Every positive judgment references an indexed document.
- Corpus IDs are unique.
- Query IDs are unique.
- Expected query and corpus counts match the pinned revision.

## 5.4 Query subsampling is biased

`datasets.py:77`:

```python
selected_qids = sorted(all_queries.keys())[:max_queries]
```

This selects a deterministic prefix of lexicographically ordered IDs.

Use seeded random sampling, preferably stratified by query length and relevance density for development experiments.

Always evaluate final benchmark results on all eligible target queries.

## 5.5 The bootstrap test is insufficiently defensive

`metrics.py:147` silently intersects query IDs.

A broken ranker that fails to produce scores for difficult queries can therefore escape comparison on those queries.

Require identical query sets.

Keep the paired percentile bootstrap confidence interval, but use a paired randomization test as the primary significance test.

For observed per-query differences \(d_i\),

\[
p=
\frac{
1+\sum_{b=1}^{B}
\mathbf1[
|\operatorname{mean}(\epsilon_i^{(b)}d_i)|
\geq|\bar d|
]
}{
B+1
}
\]

where \(\epsilon_i\) are independent random signs.

Use 10,000 or more permutations and Holm correction for multiple primary comparisons.

Report per-query wins, ties, and losses alongside significance.

---

# 6. Baselines required for a credible paper

I would reject a paper comparing BM26 exclusively against default BM25 and its neural teacher.

The obvious reviewer objection would be that symbolic regression merely rediscovered known modifications of BM25.

## 6.1 Classical baselines

| Baseline | Purpose |
|---|---|
| Default BM25, \(k_1=1.2,b=0.75\) | Conventional reference |
| Globally tuned BM25 | Tests whether gains are parameter tuning |
| BM25 with binary query TF | Controls long-query effects |
| BM25+ | Controls additive IDF coverage |
| BM25L | Controls lower-bound length normalization |
| QL-Dirichlet | Strong alternative retrieval family |
| BM25F | Controls field weighting |
| BM25 plus proximity | Controls positional feature engineering |
| Pivoted length normalization | Optional historical comparison |

Recommended tuning grid:

```python
k1 = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2,
      1.5, 2.0, 2.5, 3.0]

b = [0.0, 0.2, 0.4, 0.6, 0.75, 0.9, 1.0]

delta = [0.1, 0.25, 0.5, 1.0, 2.0]

mu = [250, 500, 1000, 1500, 2000, 3000]
```

That gives 70 BM25 configurations.

Tune globally on the source development collections and freeze parameters.

A per-target tuned BM25 can be shown as an explicitly labeled oracle diagnostic, outside the primary zero-shot comparison.

## 6.2 Learned baselines using identical features

You specifically mentioned “linear LambdaMART.” These are separate model families.

LambdaMART is a boosted decision-tree ranking algorithm. A linear model should be evaluated independently.

| Model | What it establishes |
|---|---|
| Ridge regression | Value of linear feature combinations |
| Weighted linear regression | Value of top-heavy targets |
| Pairwise logistic regression | Strong linear ranking comparator |
| LightGBM regression | Nonlinear teacher imitation |
| LightGBM LambdaRank | Nonlinear ranking comparator |
| Small MLP | Optional flexible approximation |
| PySR | Accuracy versus interpretability |

All models should receive the same:

- Training queries.
- Candidate documents.
- Teacher outputs.
- Feature definitions.
- Validation queries.
- Target evaluation pools.

For LightGBM LambdaRank, convert teacher scores into ordered nonnegative integer relevance bins and explicitly configure gains. Preserve query groups.

Also fit a LightGBM regressor to the exact continuous teacher target used by PySR so the objective comparison is fair.

A qrel-supervised LambdaMART model is informative, but belongs in a separately labeled supervised experiment.

### LightGBM is an empirical reference, not a mathematical ceiling

Define the fraction of the observed nonlinear improvement captured:

\[
R=
\frac{
NDCG_{\text{PySR}}-NDCG_{\text{BM25}}
}{
NDCG_{\text{LightGBM}}-NDCG_{\text{BM25}}
}.
\]

Only report this when the denominator is meaningfully positive.

For example, using hypothetical numbers:

| Model | NDCG@10 |
|---|---:|
| BM25 | 0.450 |
| PySR | 0.477 |
| LightGBM | 0.485 |

Then PySR captures approximately 77% of the observed improvement.

That is a compelling interpretability result, even if PySR does not win outright.

## 6.3 Neural and candidate references

Include:

- BM25 candidate oracle.
- BGE-reranker-base on the identical candidate pool.
- Optional independent teacher, such as a compact MS MARCO cross-encoder.
- Static cosine alone for the hybrid track.
- BM25 plus linearly interpolated static cosine.

Otherwise your hybrid model could report gains entirely attributable to adding embeddings.

## 6.4 The most important baseline you haven't proposed

**An expert-designed compact lexical equation.**

For example,

\[
S_{\text{manual}}=
B+\alpha C_I+\beta H+\gamma T.
\]

Tune the three coefficients globally on source validation data.

If PySR cannot beat that, the paper should explain whether its contribution is automatic discovery, simplicity, runtime, or transfer stability.

A symbolic equation does not become scientifically interesting merely because an evolutionary algorithm generated it.

---

# 7. PySR search space and constraints

Your current defaults at `config.py:79–87` are a reasonable initial computational budget.

The main missing piece is a carefully defined grammar.

## 7.1 Start with a deliberately small operator set

Recommended primitives:

\[
+,\;-,\;\times,\;\operatorname{pdiv},
\;\operatorname{log1pabs},\;\operatorname{sqrtabs}.
\]

For nonnegative retrieval inputs, I would start with these numerically safe operators:

```python
binary_operators = [
    "+",
    "-",
    "*",
    "pdiv(x, y) = x / (1 + abs(y))",
]

unary_operators = [
    "logp(x) = log1p(abs(x))",
    "root(x) = sqrt(abs(x))",
]
```

The protected division deliberately encodes a saturation-friendly denominator.

\[
\operatorname{pdiv}(x,y)=\frac{x}{1+|y|}.
\]

It avoids near-zero denominator exploits.

However, it also injects a structural prior. Run ordinary division as a separately controlled search with appropriate invalid-expression handling.

### Exclude initially

- `sin`, `cos`, `tan`.
- Unrestricted powers.
- `exp`.
- Nested reciprocals.
- Conditional operators.
- Arbitrary thresholds.
- Dataset IDs.
- Teacher ranks.
- Candidate ranks.

These operators provide many ways to fit accidental score distributions.

## 7.2 Proposed PySR configuration

The installed version supports the relevant custom loss, nesting, and equation-selection interfaces.

```python
import sympy as sp
from pysr import PySRRegressor

model = PySRRegressor(
    niterations=120,
    populations=24,
    population_size=40,

    binary_operators=[
        "+",
        "-",
        "*",
        "pdiv(x, y) = x / (1 + abs(y))",
    ],

    unary_operators=[
        "logp(x) = log1p(abs(x))",
        "root(x) = sqrt(abs(x))",
    ],

    extra_sympy_mappings={
        "pdiv": lambda x, y: x / (1 + sp.Abs(y)),
        "logp": lambda x: sp.log(1 + sp.Abs(x)),
        "root": lambda x: sp.sqrt(sp.Abs(x)),
    },

    constraints={
        "pdiv": (-1, 7),
        "logp": 5,
        "root": 5,
    },

    nested_constraints={
        "pdiv": {"pdiv": 0},
        "logp": {"logp": 0, "root": 0},
        "root": {"root": 0, "logp": 0},
    },

    complexity_of_operators={
        "+": 1,
        "-": 1,
        "*": 1,
        "pdiv": 2,
        "logp": 2,
        "root": 2,
    },

    complexity_of_constants=2,

    maxsize=18,
    maxdepth=6,

    parsimony=0.002,
    batching=False,
    precision=32,

    model_selection="accuracy",
    random_state=42,
)
```

Treat this as a proposed starting configuration. I have verified the relevant local API surface, but have not executed a Julia evolutionary run.

Use `model_selection="accuracy"` only as a default internal choice. It must not determine the published equation.

### Search budget by model family

| Parameter | BM26-T | BM26-D | BM26-H |
|---|---:|---:|---:|
| Max complexity | 15–18 | 18–22 | 18–22 |
| Max depth | 5–6 | 6 | 6 |
| Input features | 2–4 | 6–9 | 7–10 |
| Populations | 24 | 24 | 24 |
| Iterations | 120–200 | 120–200 | 120–200 |
| Independent seeds | 5 | 5 | 3–5 |

Tune parsimony against the actual loss scale. `0.002` does not have the same effect on normalized MSE, pairwise logistic loss, and raw regression MSE.

Also, a seed alone does not guarantee deterministic parallel evolutionary search. Use serial deterministic runs for reproducibility checks and report variation across independent seeds.

## 7.3 Custom grouped Julia objective

Here is the core architecture I would use for per-term margin distillation.

```julia
function grouped_loss(tree, dataset, options)
    values, ok = eval_tree_array(
        tree, dataset.X, options
    )

    ok || return Inf
    all(isfinite, values) || return Inf

    scores = zeros(eltype(values), N_DOCS)

    @inbounds for d in 1:N_DOCS
        s = zero(eltype(values))

        for i in OFFSETS[d]:(OFFSETS[d + 1] - 1)
            s += TERM_WEIGHTS[i] * values[i]
        end

        scores[d] = s
    end

    loss = zero(eltype(values))

    @inbounds for k in eachindex(PAIR_I)
        margin = scores[PAIR_I[k]] - scores[PAIR_J[k]]
        err = margin - TARGET_MARGIN[k]

        loss += PAIR_WEIGHT[k] * err * err
    end

    return loss / TOTAL_WEIGHT
end
```

This is an implementation skeleton. `OFFSETS`, `PAIR_I`, `PAIR_J`, and the other arrays must be initialized in the Julia execution context, with one-based indexing and consistent numeric types.

Precompute normalized pair weights so each query and each training dataset contributes its intended total weight.

For the structured additive family, use

```julia
TERM_WEIGHTS[i] = idf[i] * query_weight[i]
```

and expose only `tf` and `dl_ratio` to the expression.

For BM26-D, the Julia objective can omit the segment reduction and use the expression outputs directly as document scores.

Performance optimizations should follow correctness testing. In particular, avoid shared mutable score buffers across concurrent expression evaluations.

## 7.4 Enforce retrieval behavior

PySR will happily discover formulas that exploit pathological feature ranges.

For each promising per-term expression, test a held-out numerical grid covering

```python
tf = [1, 2, 3, 5, 10, 20, 50, 100, 500, 1000]
idf = [0.001, 0.1, 0.5, 1, 2, 5, 10, 15, 20]
dl_ratio = [0.01, 0.1, 0.25, 0.5, 1, 2, 5, 10, 100]
```

Reject candidates exhibiting:

- NaN or infinity.
- Negative term contributions.
- Decreasing score as TF increases.
- Decreasing score as IDF increases.
- Increasing score as document length increases, holding TF fixed.
- Extreme growth outside the training distribution.

For the finalists, verify monotonicity analytically where practical.

A finite grid is a diagnostic, not a mathematical proof.

## 7.5 Select on validation NDCG@10

This is absolutely essential.

PySR's built-in model selection chooses among equations using loss and complexity. It does not know your relevance judgments or retrieval protocol.

Export the entire available Pareto frontier across all seeds.

For each expression:

1. Check numerical validity.
2. Evaluate on source development queries.
3. Aggregate document scores by query.
4. Apply the intended retrieval or reranking protocol.
5. Compute true qrel-based NDCG@10.
6. Compute complexity and runtime.
7. Record results separately for each source dataset.

For source collections \(A\) and \(B\), use

\[
J(e)=\frac{
NDCG_A(e)+NDCG_B(e)
}{2}.
\]

Equal dataset weighting prevents the larger dataset from dominating selection.

Use a simplicity tolerance:

\[
\mathcal E_\epsilon=
\left\{
e:J(e)\geq J_{\max}-0.002
\right\}.
\]

Then select the least complex valid expression in that set.

Illustrative Python logic:

```python
def select_equation(records, tolerance=0.002):
    valid = [
        r for r in records
        if r["finite"] and r["constraints_pass"]
    ]

    if not valid:
        raise ValueError("No valid symbolic equations")

    best = max(r["macro_ndcg"] for r in valid)

    finalists = [
        r for r in valid
        if r["macro_ndcg"] >= best - tolerance
    ]

    return min(
        finalists,
        key=lambda r: (
            r["complexity"],
            -r["macro_ndcg"],
            r["latency_us"],
        ),
    )
```

The installed PySR interface supports evaluation of individual frontier equations:

```python
for index, row in model.equations_.iterrows():
    predictions = model.predict(X_dev, index=index)
```

For BM26-T, those predictions are term contributions and must be reduced by document. The strongest finalists must then be evaluated using retrieval over the entire development index.

**Never select a per-term retrieval equation exclusively by its performance on BM25-generated validation candidates.**

One further caveat: PySR's loss-based Pareto frontier can discard expressions with inferior training loss but superior validation NDCG. Save intermediate frontiers across iterations and seeds when computationally feasible.

### Distillation versus supervision

Selecting expressions using source development qrels is a form of relevance supervision.

It is perfectly legitimate for zero-shot target transfer, but disclose it.

An interesting additional experiment would select equations using teacher-ranking agreement only. That would support a stronger claim about relevance-label-free distillation.

---

# 8. Engineering and Colab feasibility

## 8.1 Your index will become memory-intensive

`index.py` currently stores both NumPy postings and Python dictionaries containing position lists for every indexed document.

For TREC-COVID's approximately 171,000 documents, that can be a serious Colab RAM problem.

There is additional duplication during construction because the original Python postings and converted NumPy postings coexist.

I would implement:

- Integer vocabulary IDs.
- Packed `int32` document IDs and positions.
- Compact posting offsets.
- `float32` feature arrays.
- Precomputed document-length normalization.
- Separate title and body statistics.
- One collection loaded at a time.

Also, `retrieve_bm25()` allocates and processes arrays over the entire corpus for every query. That is acceptable for prototyping, but should not be used to make production retrieval latency claims.

Measure optimized scoring and feature-extraction time separately.

## 8.2 `pyproject.toml` needs research infrastructure

The installed environment contains PySR 2.7.3, NumPy 2.5.5, and Torch 2.16.0. The project has a `uv.lock`, which is a good foundation.

However, the declared dependencies omit some essential experiment components.

I would add:

```toml
"lightgbm",
"pytrec-eval-terrier",
"sympy",
```

Test availability and lock compatible versions in the actual Colab runtime.

Also record:

- Hugging Face model revision.
- Dataset repository revision.
- Julia version.
- SymbolicRegression.jl version.
- Hardware and thread count.
- Tokenization configuration.
- Random seeds.
- Candidate-generation parameters.
- Feature schema version.

The current package entry point points to `bm26.cli:app`, but `src/bm26/cli.py` does not exist yet. The configured `tests/` directory is also absent.

I would implement metric parity and feature regression tests before adding the training pipeline.

## 8.3 A one-line formula can hide enormous complexity

Consider

\[
BM26=B+0.5H.
\]

That looks extremely cheap.

But if \(H\) requires fetching hundreds of positional postings, merging them, and performing Python-level pairwise operations, the real cost can dominate BM25.

Report separately:

| Measurement | Why |
|---|---|
| Symbolic expression complexity | Interpretability |
| Number of fitted constants | Statistical complexity |
| Feature extraction latency | Actual deployment cost |
| Formula evaluation latency | Arithmetic cost |
| Index memory | Storage requirements |
| End-to-end p50/p95 latency | User-visible performance |
| Documents scored per second | Retrieval throughput |

Count the complexity of engineered features in the scientific discussion. A five-node expression containing a precomputed BM25F and positional language model is not a five-operation retrieval algorithm.

---

# 9. Final recommended blueprint

This is the experiment I would actually run.

## Phase 0 — establish correctness

Before distillation:

- [ ] Replace exponential NDCG gains with TREC-compatible linear gains.
- [ ] Validate metrics against `pytrec_eval`.
- [ ] Reject duplicate document IDs.
- [ ] Remove silent split fallback.
- [ ] Implement identical-ID filtering.
- [ ] Preserve field boundaries and original token positions.
- [ ] Implement deterministic tie handling.
- [ ] Validate qrels, corpus IDs, and split counts.
- [ ] Add synthetic BM25 rediscovery tests.

## Phase 1 — establish classical baselines

Implement and tune:

1. Default BM25.
2. Global tuned BM25.
3. BM25+.
4. BM25L.
5. QL-Dirichlet.
6. BM25F.
7. BM25 with harmonic proximity.
8. Hand-designed linear lexical combination.

Freeze the analyzer and tuning protocol.

## Phase 2 — generate teacher labels

| Setting | Recommendation |
|---|---|
| Teacher | `BAAI/bge-reranker-base` |
| Training datasets | NFCorpus train, FiQA train |
| Initial query count | 500 per dataset |
| Documents per query | 100 |
| Total initial teacher evaluations | 100,000 per candidate-pool design |
| Teacher maximum length | 512 tokens |
| Teacher output | Raw FP32 logits |
| Inference batch size | Adaptive, start at 16–32 |
| Storage | Parquet with immutable candidate IDs |
| Statistical unit | Complete query |

Your current hardcoded batch size of 64 may work for short inputs, but should adapt to token length and available GPU memory.

## Phase 3 — run the core symbolic experiments

| Experiment | Features | Objective |
|---|---|---|
| T1 | \(tf,L\), fixed IDF multiplier | Pairwise margin |
| T2 | \(tf,I,L\) | Pairwise margin |
| D1 | Normalized pure lexical aggregates | Weighted MSE |
| D2 | Normalized pure lexical aggregates | Pairwise margin |
| D3 | BM25 plus complementary features | Pairwise margin |
| D4 | Same as D3 | Pairwise logistic |
| H1 | D3 plus static cosine | Pairwise margin |

My preferred compact BM26-D feature set is

\[
\boxed{
\left[
B,\;
A,\;
C,\;
C_I,\;
T,\;
H,\;
E_{32},\;
\log(1+L)
\right]
}
\]

where:

- \(B\) is normalized BM25.
- \(A\) is normalized IDF-weighted logarithmic TF.
- \(C\) is unique-term coverage.
- \(C_I\) is IDF coverage.
- \(T\) is title IDF coverage.
- \(H\) is harmonic proximity.
- \(E_{32}\) is early matching evidence.
- \(L\) is relative document length.

For the pure discovery track, remove \(B\) and add the simple saturation basis \(A_1\).

Keep exact phrase and ordered bigram features as additional ablations.

## Phase 4 — establish empirical ceilings

Fit the same-feature:

- Ridge regression.
- Pairwise logistic regression.
- LightGBM regression.
- LightGBM LambdaRank.

Determine whether symbolic regression is limited by its search procedure, its expression complexity, or the lexical representation itself.

## Phase 5 — lock and evaluate

Primary metric:

\[
\boxed{\text{Macro-average NDCG@10 across target collections}}
\]

Secondary metrics:

- Per-collection NDCG@10.
- MRR@10.
- Recall@100 and Recall@1000 for first-stage retrieval.
- Candidate oracle NDCG@10.
- Paired confidence intervals.
- Statistical significance.
- Complexity.
- End-to-end latency.

Publish one frozen equation per model family, applied unchanged to all target collections.

Report independent search-seed variability separately.

---

# 10. What would actually constitute a successful BM26?

I would establish these decision criteria before running the experiment.

### Exceptional result

A compact additive equation using only TF, IDF, and relative document length beats globally tuned BM25, BM25+, and QL-Dirichlet on macro-average unseen-collection NDCG@10, with comparable retrieval cost and consistent improvements.

That would justify a serious claim about a new retrieval function.

### Strong result

A compact document-level equation substantially improves BM25 reranking, beats manually designed lexical combinations, and captures most of the same-feature LightGBM improvement.

That would be a strong result in interpretable learning to rank.

### Interesting negative result

PySR repeatedly rediscovers BM25-like saturation and BM25+-like coverage terms across heterogeneous neural teachers and datasets.

That could support a compelling investigation of why classical retrieval functions emerge from neural relevance signals.

### Weak result

A symbolic equation containing BM25, positional signals, static embeddings, and many fitted constants beats untuned BM25 by a small margin on three collections.

That result will be difficult to defend against serious IR reviewers.

---

## My strongest recommendation

Make **BM26-T the scientific centerpiece and BM26-D the practical fallback**.

The most interesting research question is:

> Can a neural cross-encoder's relevance preferences be compressed into a universal, interpretable, additive term-scoring function that transfers across unseen collections?

That question remains interesting even if the winning equation resembles BM25.

I would invest the first engineering effort in the grouped Julia objective, evaluation correctness, and synthetic rediscovery tests. Everything else depends on those foundations.

I have not modified the repository or run full BEIR experiments. The numerical bug examples above were verified with isolated local tests, using a stub for the dataset-loading dependency because the read-only execution environment prevented its normal temporary-directory initialization. The proposed search configurations and expected research outcomes remain hypotheses to test.