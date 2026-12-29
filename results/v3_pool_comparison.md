# BM26 v3 candidate pools on source dev

All pools are ranked by the frozen v2.1 NanoHybrid equation `idf_cov + static_cos + log(early_ev + 1) + pos_sqrt(static_lead_cos) + pos_sqrt(static_res_maxsim)`; no target was read. Values are macro averages over nfcorpus, fiqa, cqadupstack-unix. Recall@100 is that of the ranked pool.

| Pool | Candidates | NDCG@10 | Recall@100 | Union recall | Oracle NDCG@10 | Mean size | p95 size | Retrieval ms/q | Features ms/q |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U1 | bm25@100 U potion@50 | 0.3120 | 0.4688 | 0.4802 | 0.6078 | 120.1 | 142.3 | 2.0 | 40.0 |
| U2 | bm25@100 U mrl@50 | 0.3105 | 0.4650 | 0.4753 | 0.6012 | 119.9 | 143.3 | 3.2 | 40.0 |
| U3 | bm25@100 U potion@25 U mrl@25 | 0.3120 | 0.4609 | 0.4675 | 0.5952 | 108.7 | 131.3 | 4.7 | 36.3 |
| U4 | bm25@100 U potion@50 U mrl@50 | 0.3125 | 0.4803 | 0.4968 | 0.6255 | 136.3 | 165.6 | 4.7 | 44.9 |
| U5 | pos2@100 U potion@25 U mrl@25 | 0.3131 | 0.4647 | 0.4710 | 0.5984 | 109.5 | 131.7 | 5.1 | 36.6 |

Feature time is measured on the union of all pools and prorated by candidate count.

## Relevant documents that only one source of the pool retrieves

| Pool | Source | nfcorpus | fiqa | cqadupstack-unix |
|---|---|---:|---:|---:|
| U1 | bm25 | 625 | 175 | 292 |
| U1 | potion | 617 | 62 | 108 |
| U2 | bm25 | 616 | 177 | 312 |
| U2 | mrl | 545 | 68 | 95 |
| U3 | bm25 | 746 | 218 | 334 |
| U3 | potion | 134 | 8 | 14 |
| U3 | mrl | 97 | 16 | 18 |
| U4 | bm25 | 524 | 149 | 267 |
| U4 | potion | 245 | 21 | 30 |
| U4 | mrl | 173 | 27 | 17 |
| U5 | pos2 | 763 | 229 | 340 |
| U5 | potion | 138 | 10 | 14 |
| U5 | mrl | 97 | 17 | 19 |

## NDCG@10 by dataset

| Pool | nfcorpus | fiqa | cqadupstack-unix |
|---|---:|---:|---:|
| U1 | 0.3391 | 0.2741 | 0.3230 |
| U2 | 0.3352 | 0.2747 | 0.3215 |
| U3 | 0.3388 | 0.2745 | 0.3227 |
| U4 | 0.3394 | 0.2751 | 0.3230 |
| U5 | 0.3388 | 0.2773 | 0.3231 |
