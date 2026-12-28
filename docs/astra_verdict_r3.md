## 1. Verdict — **STRONG, unequivocally.**

You achieved the Round-1 **Strong** outcome and exceeded its expectations for interpretable reranking.

- **BM26-Plus** delivers +3.69% relative NDCG@10 with zero fitted constants.
- **BM26-Pure** delivers +4.16% without explicitly using BM25.
- **BM26-Hybrid** delivers +6.70%, winning all five unseen collections with reported statistical significance.

The most scientifically elegant discovery is arguably **BM26-Plus**. Its reciprocal transformation is ranking-equivalent to simply adding normalized BM25 and early evidence.

**Exceptional remains unachieved.** Core loses 5.42% relative to default BM25. Its symbolic WAND certificate establishes computational deployability, not retrieval superiority.

## 2. Why did symbolic regression beat LambdaRank?

**The leading hypothesis is structural regularization under distribution shift.**

LambdaRank can learn collection-specific thresholds, feature interactions and teacher peculiarities that transfer poorly across domains. Compact symbolic equations impose a much stronger inductive bias, favoring continuous relationships between transferable relevance signals.

The frozen equations independently emphasize `early_ev`, suggesting that early lexical evidence is the central transferable discovery.

However, the report contains an uncomfortable counterexample. On the 40-query evaluation, pairwise logistic hybrid scored **0.4474**, beating symbolic Hybrid's **0.4376**. Even linear hybrid scored 0.4443.

Your evidence supports **low-complexity scoring functions generalizing better than boosted trees**. Symbolic regression's unique superiority remains unproven. Run all learned baselines on the complete 3,632-query evaluation before claiming otherwise.

## 3. The single sharpest Core experiment

**Decouple TF saturation from length normalization through constrained symbolic regression.**

Search the following nested family:

\[
s(t,d)=\mathrm{IDF}(t)
\frac{tf+\delta}
{tf+\delta+k[(1-b)+b\,r^\gamma]}
\]

where \(r=dl/\overline{dl}\).

Current Core fixes \(\delta=k=b=\gamma=1\). This jointly imposes aggressive length normalization and weak discrimination between repeated and singleton matches. Both are plausible liabilities for biomedical abstracts.

Optimize these parameters using **full-index, worst-domain development NDCG**, retaining monotonicity, WAND certification and zero additional posting bytes. Include BM25 as a nested control.

Freeze before evaluation. TREC-COVID is now diagnostic, so require fresh biomedical holdouts for confirmation.

**Bottom line:** You discovered a credible family of transferable, interpretable rerankers. The universal first-stage BM25 successor remains an open research problem.