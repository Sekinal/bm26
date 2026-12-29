# BM26 v2.1 evaluation

Locked selection: `3e47cb12c11a60ed`; v2 systems: `c5490e78712a1181`. All judged queries of every target are evaluated. All rerankers score the candidate pools cached by the v2 evaluation, from which the BM25 run is recovered as well.

The v2.1 winners were chosen on source data only. The targets are not untouched, however: v2 was evaluated on all of them, Fresh included, before v2.1 was designed.

## Equations

- `bm26_lexical_v2`: `char4_residual + sqrt(bm25_norm + early_ev*idf_cov)`
- `bm26_lexical_v2_1`: `0.86*char4_residual + 0.14*idf_cov + 0.2*ordered_prox + pos_sqrt(bm25_norm + 0.61*early_ev)`
- `bm26_nanohybrid_v2`: `idf_cov + static_cos + sqrt(static_res_maxsim) + log(early_ev + 1) + sqrt(Abs(static_lead_cos))`
- `bm26_nanohybrid_v2_1`: `idf_cov + static_cos + log(early_ev + 1) + pos_sqrt(static_lead_cos) + pos_sqrt(static_res_maxsim)`
- `bm26_microcross_v2`: `idf_cov + static_cos + static_lead_cos + sqrt(static_res_maxsim) + sqrt(Abs(2*micro_ce_z + 7.9))`
- `bm26_microcross_v2_1`: `idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(micro_ce_z + ql_norm)`

## Legacy-5 macro average

scifact, trec-covid, arguana, scidocs, cqadupstack-programmers. Candidate oracle NDCG@10: BM25@50 0.7203, BM25@100 0.7616, union 0.8121.

| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) |
|---|---|---:|---:|---:|---|---:|
| pairwise_logistic_nanohybrid_v2 | rerank | 0.4842 | 0.5249 | 0.6111 | +0.0635 [+0.0529, +0.0742] | 0.0009 |
| bm26_nanohybrid_v2 | rerank | 0.4778 | 0.5201 | 0.6113 | +0.0571 [+0.0458, +0.0686] | 0.0009 |
| bm26_nanohybrid_v2_1 | rerank | 0.4778 | 0.5201 | 0.6113 | +0.0571 [+0.0458, +0.0686] | 0.0009 |
| pairwise_logistic_microcross_v2 | rerank | 0.4727 | 0.5139 | 0.6120 | +0.0521 [+0.0408, +0.0635] | 0.0009 |
| bm26_microcross_v2_1 | rerank | 0.4656 | 0.5095 | 0.6126 | +0.0450 [+0.0331, +0.0568] | 0.0009 |
| bm26_microcross_v2 | rerank | 0.4596 | 0.5047 | 0.6104 | +0.0389 [+0.0262, +0.0517] | 0.0009 |
| bm26_lexical_v2_1 | rerank | 0.4413 | 0.4896 | 0.5855 | +0.0207 [+0.0106, +0.0308] | 0.0009 |
| bm26_lexical_v2 | rerank | 0.4341 | 0.4851 | 0.5833 | +0.0134 [+0.0043, +0.0233] | 0.0138 |
| pairwise_logistic_lexical_v2 | rerank | 0.4218 | 0.4769 | 0.5849 | +0.0011 [-0.0082, +0.0108] | 0.8451 |
| bm25 | retrieval | 0.4206 | 0.4645 | 0.5656 | - | - |

## Fresh-4 macro average

cqadupstack-physics, cqadupstack-stats, cqadupstack-english, cqadupstack-gaming. Candidate oracle NDCG@10: BM25@50 0.5803, BM25@100 0.6361, union 0.6961.

| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) |
|---|---|---:|---:|---:|---|---:|
| pairwise_logistic_microcross_v2 | rerank | 0.4052 | 0.4030 | 0.6704 | +0.0479 [+0.0417, +0.0544] | 0.0009 |
| pairwise_logistic_nanohybrid_v2 | rerank | 0.4024 | 0.4008 | 0.6693 | +0.0451 [+0.0392, +0.0514] | 0.0009 |
| bm26_microcross_v2_1 | rerank | 0.3965 | 0.3931 | 0.6689 | +0.0392 [+0.0327, +0.0459] | 0.0009 |
| bm26_nanohybrid_v2 | rerank | 0.3938 | 0.3907 | 0.6692 | +0.0366 [+0.0302, +0.0433] | 0.0009 |
| bm26_nanohybrid_v2_1 | rerank | 0.3938 | 0.3907 | 0.6692 | +0.0366 [+0.0302, +0.0433] | 0.0009 |
| bm26_microcross_v2 | rerank | 0.3936 | 0.3904 | 0.6687 | +0.0363 [+0.0293, +0.0434] | 0.0009 |
| bm26_lexical_v2_1 | rerank | 0.3866 | 0.3881 | 0.6449 | +0.0293 [+0.0247, +0.0340] | 0.0009 |
| bm26_lexical_v2 | rerank | 0.3810 | 0.3809 | 0.6454 | +0.0237 [+0.0190, +0.0285] | 0.0009 |
| pairwise_logistic_lexical_v2 | rerank | 0.3800 | 0.3810 | 0.6489 | +0.0227 [+0.0185, +0.0273] | 0.0009 |
| bm25 | retrieval | 0.3573 | 0.3583 | 0.6208 | - | - |

## Combined-9 macro average

scifact, trec-covid, arguana, scidocs, cqadupstack-programmers, cqadupstack-physics, cqadupstack-stats, cqadupstack-english, cqadupstack-gaming. Candidate oracle NDCG@10: BM25@50 0.6581, BM25@100 0.7058, union 0.7606.

| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) |
|---|---|---:|---:|---:|---|---:|
| pairwise_logistic_nanohybrid_v2 | rerank | 0.4478 | 0.4697 | 0.6370 | +0.0553 [+0.0488, +0.0618] | 0.0009 |
| pairwise_logistic_microcross_v2 | rerank | 0.4427 | 0.4646 | 0.6379 | +0.0503 [+0.0434, +0.0573] | 0.0009 |
| bm26_nanohybrid_v2 | rerank | 0.4405 | 0.4625 | 0.6370 | +0.0480 [+0.0411, +0.0551] | 0.0009 |
| bm26_nanohybrid_v2_1 | rerank | 0.4405 | 0.4625 | 0.6370 | +0.0480 [+0.0411, +0.0551] | 0.0009 |
| bm26_microcross_v2_1 | rerank | 0.4349 | 0.4578 | 0.6376 | +0.0424 [+0.0352, +0.0497] | 0.0009 |
| bm26_microcross_v2 | rerank | 0.4302 | 0.4539 | 0.6363 | +0.0377 [+0.0299, +0.0457] | 0.0009 |
| bm26_lexical_v2_1 | rerank | 0.4170 | 0.4445 | 0.6119 | +0.0245 [+0.0186, +0.0305] | 0.0009 |
| bm26_lexical_v2 | rerank | 0.4105 | 0.4388 | 0.6109 | +0.0180 [+0.0124, +0.0239] | 0.0009 |
| pairwise_logistic_lexical_v2 | rerank | 0.4032 | 0.4343 | 0.6134 | +0.0107 [+0.0051, +0.0165] | 0.0009 |
| bm25 | retrieval | 0.3925 | 0.4173 | 0.5901 | - | - |

Deltas above are relative to BM25; p-values are Holm-adjusted within each group.

## v2.1 against v2 and the learned baseline

Paired tests with 10000 resamples, Holm-adjusted within each group.

| Targets | System | Baseline | Delta [95% CI] | p | p (Holm) |
|---|---|---|---|---:|---:|
| legacy | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0073 [+0.0014, +0.0130] | 0.0136 | 0.0396 |
| legacy | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0195 [+0.0139, +0.0251] | 0.0001 | 0.0006 |
| legacy | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| legacy | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0064 [-0.0112, -0.0017] | 0.0098 | 0.0392 |
| legacy | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0060 [+0.0014, +0.0107] | 0.0132 | 0.0396 |
| legacy | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0071 [-0.0116, -0.0028] | 0.0013 | 0.0065 |
| fresh | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0056 [+0.0029, +0.0083] | 0.0001 | 0.0006 |
| fresh | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0066 [+0.0038, +0.0093] | 0.0001 | 0.0006 |
| fresh | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| fresh | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0085 [-0.0117, -0.0054] | 0.0001 | 0.0006 |
| fresh | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0029 [+0.0008, +0.0051] | 0.0096 | 0.0192 |
| fresh | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0087 [-0.0118, -0.0058] | 0.0001 | 0.0006 |
| combined | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0065 [+0.0031, +0.0099] | 0.0002 | 0.0006 |
| combined | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0138 [+0.0104, +0.0171] | 0.0001 | 0.0006 |
| combined | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| combined | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0073 [-0.0103, -0.0044] | 0.0001 | 0.0006 |
| combined | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0047 [+0.0020, +0.0074] | 0.0010 | 0.0020 |
| combined | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0079 [-0.0107, -0.0051] | 0.0001 | 0.0006 |

## NDCG@10 by dataset

| System | scifact | trec-covid | arguana | scidocs | cqadupstack-programmers | cqadupstack-physics | cqadupstack-stats | cqadupstack-english | cqadupstack-gaming |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| queries | 300 | 50 | 1406 | 1000 | 876 | 1039 | 652 | 1570 | 1595 |
| oracle BM25@50 | 0.8755 | 0.9332 | 0.8905 | 0.3764 | 0.5262 | 0.5716 | 0.4997 | 0.5292 | 0.7206 |
| oracle union | 0.9645 | 0.9750 | 0.9687 | 0.4888 | 0.6637 | 0.7177 | 0.6059 | 0.6434 | 0.8175 |
| union size | 128.6 | 139.5 | 123.2 | 125.2 | 130.7 | 126.4 | 130.5 | 131.6 | 126.1 |
| bm25 | 0.6637 | 0.5748 | 0.4200 | 0.1524 | 0.2923 | 0.3220 | 0.2868 | 0.3468 | 0.4735 |
| bm26_lexical_v2 | 0.6851 | 0.6337 | 0.3778* | 0.1557 | 0.3181* | 0.3499* | 0.3065* | 0.3627* | 0.5048* |
| bm26_lexical_v2_1 | 0.6840 | 0.6318 | 0.4087 | 0.1590 | 0.3231* | 0.3554* | 0.3151* | 0.3695* | 0.5063* |
| bm26_nanohybrid_v2 | 0.7241* | 0.6999* | 0.4694* | 0.1646* | 0.3309* | 0.3708* | 0.3039 | 0.3799* | 0.5207* |
| bm26_nanohybrid_v2_1 | 0.7241* | 0.6999* | 0.4694* | 0.1646* | 0.3309* | 0.3708* | 0.3039 | 0.3799* | 0.5207* |
| bm26_microcross_v2 | 0.7008 | 0.6972* | 0.4024 | 0.1618 | 0.3356* | 0.3777* | 0.3038 | 0.3727* | 0.5200* |
| bm26_microcross_v2_1 | 0.7105* | 0.7232* | 0.3967 | 0.1620 | 0.3356* | 0.3786* | 0.3057 | 0.3781* | 0.5236* |
| pairwise_logistic_lexical_v2 | 0.6803 | 0.6634* | 0.2926* | 0.1562 | 0.3163* | 0.3472* | 0.3047* | 0.3644* | 0.5038* |
| pairwise_logistic_nanohybrid_v2 | 0.7346* | 0.7165* | 0.4739* | 0.1659* | 0.3300* | 0.3753* | 0.3130* | 0.3895* | 0.5317* |
| pairwise_logistic_microcross_v2 | 0.7228* | 0.7315* | 0.4003 | 0.1657* | 0.3435* | 0.3845* | 0.3147* | 0.3902* | 0.5316* |

`*`: differs from BM25, Holm-adjusted p < 0.05 over all dataset-system pairs.

## v2.1 against v2 and the learned baseline, by dataset

Holm-adjusted over all rows of this table.

| Targets | System | Baseline | Delta [95% CI] | p | p (Holm) |
|---|---|---|---|---:|---:|
| scifact | bm26_lexical_v2_1 | bm26_lexical_v2 | -0.0011 [-0.0124, +0.0096] | 0.8389 | 1.0000 |
| scifact | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0036 [-0.0064, +0.0135] | 0.4802 | 1.0000 |
| scifact | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| scifact | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0105 [-0.0229, +0.0012] | 0.0910 | 1.0000 |
| scifact | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0097 [+0.0011, +0.0192] | 0.0316 | 1.0000 |
| scifact | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0123 [-0.0233, -0.0018] | 0.0242 | 0.8469 |
| trec-covid | bm26_lexical_v2_1 | bm26_lexical_v2 | -0.0018 [-0.0269, +0.0229] | 0.8924 | 1.0000 |
| trec-covid | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | -0.0316 [-0.0553, -0.0090] | 0.0134 | 0.5359 |
| trec-covid | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| trec-covid | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0165 [-0.0354, +0.0017] | 0.0885 | 1.0000 |
| trec-covid | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0260 [+0.0063, +0.0462] | 0.0162 | 0.6155 |
| trec-covid | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0083 [-0.0252, +0.0091] | 0.3613 | 1.0000 |
| arguana | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0310 [+0.0255, +0.0365] | 0.0001 | 0.0054 |
| arguana | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.1162 [+0.1064, +0.1262] | 0.0001 | 0.0054 |
| arguana | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| arguana | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0045 [-0.0086, -0.0005] | 0.0319 | 1.0000 |
| arguana | bm26_microcross_v2_1 | bm26_microcross_v2 | -0.0057 [-0.0087, -0.0027] | 0.0006 | 0.0294 |
| arguana | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0035 [-0.0081, +0.0010] | 0.1279 | 1.0000 |
| scidocs | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0033 [+0.0003, +0.0064] | 0.0288 | 0.9791 |
| scidocs | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0027 [+0.0001, +0.0054] | 0.0387 | 1.0000 |
| scidocs | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| scidocs | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0013 [-0.0042, +0.0017] | 0.3980 | 1.0000 |
| scidocs | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0001 [-0.0015, +0.0018] | 0.8826 | 1.0000 |
| scidocs | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0037 [-0.0061, -0.0013] | 0.0028 | 0.1288 |
| cqadupstack-programmers | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0050 [-0.0007, +0.0107] | 0.0868 | 1.0000 |
| cqadupstack-programmers | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0068 [+0.0010, +0.0127] | 0.0235 | 0.8459 |
| cqadupstack-programmers | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| cqadupstack-programmers | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | +0.0010 [-0.0057, +0.0074] | 0.7732 | 1.0000 |
| cqadupstack-programmers | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0000 [-0.0040, +0.0042] | 0.9878 | 1.0000 |
| cqadupstack-programmers | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0078 [-0.0137, -0.0021] | 0.0072 | 0.3096 |
| cqadupstack-physics | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0055 [+0.0004, +0.0108] | 0.0426 | 1.0000 |
| cqadupstack-physics | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0082 [+0.0031, +0.0135] | 0.0016 | 0.0752 |
| cqadupstack-physics | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| cqadupstack-physics | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0044 [-0.0110, +0.0021] | 0.1846 | 1.0000 |
| cqadupstack-physics | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0009 [-0.0029, +0.0047] | 0.6365 | 1.0000 |
| cqadupstack-physics | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0059 [-0.0118, -0.0001] | 0.0506 | 1.0000 |
| cqadupstack-stats | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0087 [+0.0020, +0.0158] | 0.0127 | 0.5206 |
| cqadupstack-stats | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0104 [+0.0031, +0.0182] | 0.0067 | 0.2948 |
| cqadupstack-stats | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| cqadupstack-stats | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0091 [-0.0166, -0.0018] | 0.0144 | 0.5615 |
| cqadupstack-stats | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0019 [-0.0038, +0.0076] | 0.5288 | 1.0000 |
| cqadupstack-stats | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0090 [-0.0166, -0.0018] | 0.0178 | 0.6585 |
| cqadupstack-english | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0068 [+0.0025, +0.0114] | 0.0029 | 0.1305 |
| cqadupstack-english | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0051 [+0.0005, +0.0097] | 0.0311 | 1.0000 |
| cqadupstack-english | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| cqadupstack-english | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0096 [-0.0149, -0.0045] | 0.0003 | 0.0150 |
| cqadupstack-english | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0054 [+0.0014, +0.0094] | 0.0087 | 0.3654 |
| cqadupstack-english | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0121 [-0.0176, -0.0066] | 0.0001 | 0.0054 |
| cqadupstack-gaming | bm26_lexical_v2_1 | bm26_lexical_v2 | +0.0015 [-0.0029, +0.0060] | 0.5007 | 1.0000 |
| cqadupstack-gaming | bm26_lexical_v2_1 | pairwise_logistic_lexical_v2 | +0.0025 [-0.0019, +0.0068] | 0.2559 | 1.0000 |
| cqadupstack-gaming | bm26_nanohybrid_v2_1 | bm26_nanohybrid_v2 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 |
| cqadupstack-gaming | bm26_nanohybrid_v2_1 | pairwise_logistic_nanohybrid_v2 | -0.0110 [-0.0161, -0.0059] | 0.0001 | 0.0054 |
| cqadupstack-gaming | bm26_microcross_v2_1 | bm26_microcross_v2 | +0.0036 [+0.0003, +0.0069] | 0.0331 | 1.0000 |
| cqadupstack-gaming | bm26_microcross_v2_1 | pairwise_logistic_microcross_v2 | -0.0080 [-0.0129, -0.0032] | 0.0014 | 0.0672 |
