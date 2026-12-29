# BM26 v3 evaluation: legacy

Locked systems: `abc72fe6bbe77389`. Candidates: U4 (bm25@100 U potion@50 U mrl@50). All judged queries are evaluated. Cross-encoders score only the top 50 of NanoHybrid v3 (`@K`).

All equations were chosen on source data only. Legacy-5 has informed the design of v3; it is a development benchmark.

## Equations

- `bm26_nanohybrid_v3`: `lex_v2_1 + static_agree + static_res_maxsim`
- `bm26_microcross_v3_17m`: `micro_ce_logit + 10.728528745890006*nano_v3`
- `bm26_microcross_v3_32m`: `micro_ce_logit + nano_v3*exp(0.5*micro_ce_margin) + 0.5*nano_v3`
- `17m` is `christianengel/rerank-mini-17m`
- `32m` is `christianengel/rerank-mini-32m`

## Legacy-5 macro average

scifact, trec-covid, arguana, scidocs, cqadupstack-programmers. Candidate oracle NDCG@10: BM25@50 0.7203, BM25@100 0.7616, union 0.8204.

| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) |
|---|---|---:|---:|---:|---|---:|
| micro_raw_plus_nano_32m@50 | rerank | 0.5341 | 0.5715 | 0.6155 | +0.1134 [+0.1003, +0.1270] | 0.0016 |
| pairwise_logistic_micro_v3_32m@50 | rerank | 0.5327 | 0.5659 | 0.6155 | +0.1120 [+0.0990, +0.1254] | 0.0016 |
| bm26_microcross_v3_32m@50 | rerank | 0.5312 | 0.5670 | 0.6155 | +0.1106 [+0.0971, +0.1246] | 0.0016 |
| micro_ce_raw_32m@50 | rerank | 0.5259 | 0.5572 | 0.6155 | +0.1053 [+0.0915, +0.1195] | 0.0016 |
| micro_ce_z_32m@50 | rerank | 0.5259 | 0.5572 | 0.6155 | +0.1053 [+0.0915, +0.1195] | 0.0016 |
| bm26_microcross_v3_17m@50 | rerank | 0.5217 | 0.5618 | 0.6155 | +0.1010 [+0.0890, +0.1135] | 0.0016 |
| micro_raw_plus_nano_17m@50 | rerank | 0.5217 | 0.5618 | 0.6155 | +0.1010 [+0.0890, +0.1135] | 0.0016 |
| pairwise_logistic_micro_v3_17m@50 | rerank | 0.5207 | 0.5635 | 0.6155 | +0.1000 [+0.0877, +0.1126] | 0.0016 |
| micro_ce_raw_17m@50 | rerank | 0.4988 | 0.5340 | 0.6155 | +0.0782 [+0.0651, +0.0913] | 0.0016 |
| micro_ce_z_17m@50 | rerank | 0.4988 | 0.5340 | 0.6155 | +0.0782 [+0.0651, +0.0913] | 0.0016 |
| pairwise_logistic_nanohybrid_v3 | rerank | 0.4818 | 0.5193 | 0.6160 | +0.0612 [+0.0501, +0.0723] | 0.0016 |
| bm26_nanohybrid_v3 | rerank | 0.4815 | 0.5244 | 0.6155 | +0.0609 [+0.0481, +0.0733] | 0.0016 |
| bm26_nanohybrid_v2_1 | rerank | 0.4777 | 0.5201 | 0.6153 | +0.0570 [+0.0457, +0.0685] | 0.0016 |
| ridge_nanohybrid_v3 | rerank | 0.4670 | 0.5047 | 0.6138 | +0.0464 [+0.0329, +0.0597] | 0.0016 |
| bm26_lexical_v2_1 | rerank | 0.4413 | 0.4895 | 0.5862 | +0.0207 [+0.0107, +0.0307] | 0.0016 |
| lightgbm_lambdarank_nanohybrid_v3 | rerank | 0.4363 | 0.4805 | 0.6144 | +0.0156 [+0.0049, +0.0262] | 0.0088 |
| bm25 | retrieval | 0.4206 | 0.4645 | 0.5656 | - | - |

Deltas above are relative to BM25; p-values are Holm-adjusted within each group.

## Share of the Qwen3-4B gap closed on Legacy-5

(NDCG@10 - 0.4206) / (0.5881 - 0.4206), with the endpoints of the v3 design document. Qwen3-4B was not run again.

| System | Gap closed |
|---|---:|
| micro_raw_plus_nano_32m@50 | 67.7% |
| pairwise_logistic_micro_v3_32m@50 | 66.9% |
| bm26_microcross_v3_32m@50 | 66.1% |
| micro_ce_raw_32m@50 | 62.9% |
| micro_ce_z_32m@50 | 62.9% |
| micro_raw_plus_nano_17m@50 | 60.4% |
| bm26_microcross_v3_17m@50 | 60.4% |
| pairwise_logistic_micro_v3_17m@50 | 59.7% |
| micro_ce_raw_17m@50 | 46.7% |
| micro_ce_z_17m@50 | 46.7% |
| pairwise_logistic_nanohybrid_v3 | 36.5% |
| bm26_nanohybrid_v3 | 36.4% |
| bm26_nanohybrid_v2_1 | 34.1% |
| ridge_nanohybrid_v3 | 27.7% |
| bm26_lexical_v2_1 | 12.4% |
| lightgbm_lambdarank_nanohybrid_v3 | 9.3% |
| bm25 | 0.0% |

## Fusion against the standalone cross-encoder

Paired tests with 10000 resamples. The primary family compares each MicroCross v3 with its own raw cross-encoder on identical candidates. Holm adjusts within each family and group.

| Family | Targets | System | Baseline | Delta [95% CI] | p | p (Holm) | Win/tie/loss |
|---|---|---|---|---|---:|---:|---:|
| primary | legacy | bm26_microcross_v3_17m@50 | micro_ce_raw_17m@50 | +0.0229 [+0.0156, +0.0303] | 0.0001 | 0.0002 | 902/2151/579 |
| primary | legacy | bm26_microcross_v3_32m@50 | micro_ce_raw_32m@50 | +0.0053 [+0.0030, +0.0077] | 0.0001 | 0.0002 | 355/3053/224 |
| secondary | legacy | micro_raw_plus_nano_17m@50 | micro_ce_raw_17m@50 | +0.0229 [+0.0156, +0.0303] | 0.0001 | 0.0004 | 902/2151/579 |
| secondary | legacy | bm26_microcross_v3_17m@50 | bm26_nanohybrid_v3 | +0.0401 [+0.0311, +0.0494] | 0.0001 | 0.0004 | 1076/2019/537 |
| secondary | legacy | micro_raw_plus_nano_32m@50 | micro_ce_raw_32m@50 | +0.0081 [+0.0037, +0.0128] | 0.0002 | 0.0004 | 681/2458/493 |
| secondary | legacy | bm26_microcross_v3_32m@50 | bm26_nanohybrid_v3 | +0.0497 [+0.0372, +0.0622] | 0.0001 | 0.0004 | 1168/1751/713 |

## NDCG@10 by dataset

| System | scifact | trec-covid | arguana | scidocs | cqadupstack-programmers |
|---|---:|---:|---:|---:|---:|
| queries | 300 | 50 | 1406 | 1000 | 876 |
| oracle BM25@50 | 0.8755 | 0.9332 | 0.8905 | 0.3764 | 0.5262 |
| oracle union | 0.9645 | 0.9793 | 0.9730 | 0.5016 | 0.6839 |
| union size | 145.3 | 151.7 | 131.0 | 138.8 | 144.6 |
| bm25 | 0.6637 | 0.5748 | 0.4200 | 0.1524 | 0.2923 |
| bm26_lexical_v2_1 | 0.6840 | 0.6319 | 0.4087* | 0.1591* | 0.3228* |
| bm26_nanohybrid_v2_1 | 0.7241* | 0.6993* | 0.4694* | 0.1647* | 0.3309* |
| bm26_nanohybrid_v3 | 0.7213* | 0.7163* | 0.4724* | 0.1658* | 0.3320* |
| pairwise_logistic_nanohybrid_v3 | 0.7170* | 0.7232* | 0.4682* | 0.1672* | 0.3333* |
| ridge_nanohybrid_v3 | 0.7051* | 0.6375 | 0.5032* | 0.1631* | 0.3264* |
| lightgbm_lambdarank_nanohybrid_v3 | 0.6998* | 0.6573* | 0.3495* | 0.1573 | 0.3175* |
| micro_ce_raw_17m@50 | 0.7218* | 0.7265* | 0.5292* | 0.1597 | 0.3569* |
| micro_ce_z_17m@50 | 0.7218* | 0.7265* | 0.5292* | 0.1597 | 0.3569* |
| micro_raw_plus_nano_17m@50 | 0.7488* | 0.7666* | 0.5422* | 0.1781* | 0.3727* |
| bm26_microcross_v3_17m@50 | 0.7488* | 0.7666* | 0.5422* | 0.1781* | 0.3727* |
| pairwise_logistic_micro_v3_17m@50 | 0.7488* | 0.7679* | 0.5386* | 0.1782* | 0.3698* |
| micro_ce_raw_32m@50 | 0.7593* | 0.7740* | 0.5332* | 0.1779* | 0.3852* |
| micro_ce_z_32m@50 | 0.7593* | 0.7740* | 0.5332* | 0.1779* | 0.3852* |
| micro_raw_plus_nano_32m@50 | 0.7652* | 0.7832* | 0.5454* | 0.1823* | 0.3941* |
| bm26_microcross_v3_32m@50 | 0.7665* | 0.7804* | 0.5403* | 0.1797* | 0.3892* |
| pairwise_logistic_micro_v3_32m@50 | 0.7641* | 0.7805* | 0.5452* | 0.1811* | 0.3924* |

`*`: differs from BM25, Holm-adjusted p < 0.05 over all dataset-system pairs.

## Fusion against the standalone cross-encoder, by dataset

Holm-adjusted over all rows of this table.

| Family | Targets | System | Baseline | Delta [95% CI] | p | p (Holm) | Win/tie/loss |
|---|---|---|---|---|---:|---:|---:|
| primary | scifact | bm26_microcross_v3_17m@50 | micro_ce_raw_17m@50 | +0.0270 [+0.0093, +0.0453] | 0.0034 | 0.0238 | 52/222/26 |
| primary | scifact | bm26_microcross_v3_32m@50 | micro_ce_raw_32m@50 | +0.0072 [+0.0003, +0.0146] | 0.0417 | 0.1002 | 22/270/8 |
| primary | trec-covid | bm26_microcross_v3_17m@50 | micro_ce_raw_17m@50 | +0.0400 [+0.0122, +0.0697] | 0.0088 | 0.0438 | 32/3/15 |
| primary | trec-covid | bm26_microcross_v3_32m@50 | micro_ce_raw_32m@50 | +0.0064 [-0.0006, +0.0147] | 0.1202 | 0.1202 | 13/25/12 |
| primary | arguana | bm26_microcross_v3_17m@50 | micro_ce_raw_17m@50 | +0.0130 [+0.0035, +0.0225] | 0.0078 | 0.0438 | 377/738/291 |
| primary | arguana | bm26_microcross_v3_32m@50 | micro_ce_raw_32m@50 | +0.0071 [+0.0030, +0.0114] | 0.0010 | 0.0090 | 149/1164/93 |
| primary | scidocs | bm26_microcross_v3_17m@50 | micro_ce_raw_17m@50 | +0.0184 [+0.0137, +0.0231] | 0.0001 | 0.0010 | 287/559/154 |
| primary | scidocs | bm26_microcross_v3_32m@50 | micro_ce_raw_32m@50 | +0.0018 [+0.0002, +0.0034] | 0.0334 | 0.1002 | 113/804/83 |
| primary | cqadupstack-programmers | bm26_microcross_v3_17m@50 | micro_ce_raw_17m@50 | +0.0158 [+0.0060, +0.0256] | 0.0018 | 0.0144 | 154/629/93 |
| primary | cqadupstack-programmers | bm26_microcross_v3_32m@50 | micro_ce_raw_32m@50 | +0.0039 [+0.0011, +0.0070] | 0.0073 | 0.0438 | 58/790/28 |

## Latency

Mean wall-clock milliseconds per query of this Python implementation, measured when a step was first computed. Cross-encoders use the fastest available device; everything else runs on the CPU. Their time is the mean cost per pair times the pairs scored.

| Step | ms/query |
|---|---:|
| retrieve_bm25 | 1.01 |
| retrieve_potion | 2.09 |
| retrieve_mrl | 3.52 |
| lexical_features | 2.83 |
| static_features | 42.54 |
| nano_fusion | 0.01 |
| cross_encoder_17m@50 | 188.24 |
| cross_encoder_32m@50 | 424.33 |
