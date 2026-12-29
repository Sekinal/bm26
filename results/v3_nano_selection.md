# BM26-NanoHybrid v3 selection on source dev

Lock: `598da112368eab0f`. Candidates: U4 (bm25@100 U potion@50 U mrl@50). No target was read. Monotone PySR ran 80 iterations for each of 5 seeds and 2 losses on at most 200000 training rows.

Constants are polished on one half of the source dev queries. The winner is the least complex equation within 0.002 macro NDCG@10 of the best one on the other half, among those certified monotone and nonnegative. Learned baselines are fit on source train.

Winner: **P2** `lex_v2_1 + static_agree + static_res_maxsim`

| ID | Name | Certified | Complexity | Polish half | Selection half | nfcorpus | fiqa | cqadupstack-unix |
|---|---|---|---:|---:|---:|---:|---:|---:|
| N9-polished | evidence_interaction | yes | 25 | 0.3140 | 0.3219 | 0.3489 | 0.2816 | 0.3353 |
| P4 | monotone_search | yes | 15 | 0.3126 | 0.3217 | 0.3511 | 0.2826 | 0.3316 |
| P5 | monotone_search | no | 16 | 0.3139 | 0.3213 | 0.3521 | 0.2812 | 0.3306 |
| N6-polished | consensus | yes | 21 | 0.3150 | 0.3211 | 0.3508 | 0.2794 | 0.3331 |
| **P2** | monotone_search | yes | 5 | 0.3158 | 0.3210 | 0.3536 | 0.2773 | 0.3321 |
| P10 | monotone_search | yes | 29 | 0.3140 | 0.3201 | 0.3590 | 0.2691 | 0.3321 |
| N8-polished | semantic_completion | yes | 25 | 0.3176 | 0.3195 | 0.3472 | 0.2714 | 0.3399 |
| N10-polished | diminishing_returns | yes | 31 | 0.3164 | 0.3182 | 0.3501 | 0.2737 | 0.3309 |
| P1 | monotone_search | yes | 5 | 0.3129 | 0.3181 | 0.3514 | 0.2756 | 0.3273 |
| P8 | monotone_search | yes | 19 | 0.3119 | 0.3180 | 0.3511 | 0.2680 | 0.3349 |
| N8 | semantic_completion | yes | 25 | 0.3152 | 0.3180 | 0.3487 | 0.2693 | 0.3361 |
| P9 | monotone_search | yes | 25 | 0.3119 | 0.3179 | 0.3509 | 0.2706 | 0.3323 |
| bm26_nanohybrid_v2_1 | baseline | - | - | 0.3073 | 0.3177 | 0.3530 | 0.2668 | 0.3333 |
| P3 | monotone_search | yes | 13 | 0.3118 | 0.3170 | 0.3523 | 0.2701 | 0.3286 |
| P7 | monotone_search | yes | 18 | 0.3132 | 0.3168 | 0.3496 | 0.2744 | 0.3264 |
| pairwise_logistic_nanohybrid_v3 | baseline | - | - | 0.3146 | 0.3165 | 0.3407 | 0.2763 | 0.3325 |
| P6 | monotone_search | yes | 17 | 0.3114 | 0.3164 | 0.3512 | 0.2659 | 0.3321 |
| N9 | evidence_interaction | yes | 25 | 0.3092 | 0.3153 | 0.3526 | 0.2682 | 0.3252 |
| N7-polished | lexically_grounded_semantics | yes | 23 | 0.3102 | 0.3147 | 0.3448 | 0.2676 | 0.3317 |
| N10 | diminishing_returns | yes | 25 | 0.3119 | 0.3139 | 0.3525 | 0.2672 | 0.3221 |
| N6 | consensus | yes | 21 | 0.3026 | 0.3082 | 0.3543 | 0.2563 | 0.3140 |
| N7 | lexically_grounded_semantics | yes | 23 | 0.3012 | 0.3074 | 0.3450 | 0.2590 | 0.3183 |
| bm26_lexical_v2_1 | baseline | - | - | 0.2917 | 0.3039 | 0.3249 | 0.2581 | 0.3288 |
| ridge_nanohybrid_v3 | baseline | - | - | 0.2948 | 0.3035 | 0.3377 | 0.2512 | 0.3216 |
| lightgbm_lambdarank_nanohybrid_v3 | baseline | - | - | 0.2920 | 0.2995 | 0.3433 | 0.2467 | 0.3083 |

- N6: `lex_v2_1 + 0.7*pos_mrl + 0.7*pos_potion + 0.5*static_agree + 0.8*static_res_mean`
- N6-polished: `lex_v2_1 + 0.31*pos_mrl + 0.31*pos_potion + 0.32*static_agree + 0.72*static_res_mean`
- N7: `lex_v2_1 + 0.8*pos_mrl + 0.5*pos_mrl_pass*(0.5*idf_cov_all + 1) + 0.8*pos_potion`
- N7-polished: `lex_v2_1 + 0.51*pos_mrl + 0.12*pos_mrl_pass*(1.5*idf_cov_all + 1) + 0.57*pos_potion`
- N8: `0.5*idf_cov_all + lex_v2_1 + 1.5*static_agree + 0.5*static_res_mean + 0.5*pos_sqrt(pos_mrl_pass*static_res_mean)`
- N8-polished: `0.427*idf_cov_all + lex_v2_1 + 1.15*static_agree + 0.427*static_res_mean + 0.501*pos_sqrt(pos_mrl_pass*static_res_mean)`
- N9: `0.5*lex_v2_1*static_agree + lex_v2_1 + 0.3*ordered_prox*pos_mrl_pass + 1.5*static_agree + 0.8*static_res_mean`
- N9-polished: `0.57*lex_v2_1*static_agree + lex_v2_1 + 0.019*ordered_prox*pos_mrl_pass + 0.6*static_agree + 0.82*static_res_mean`
- N10: `lex_v2_1 + 0.8*static_res_agree + 1.5*log(pos_mrl + pos_potion + 1) + 0.5*pos_sqrt(lex_v2_1*pos_mrl_pass)`
- N10-polished: `lex_v2_1 + 0.807*static_res_agree + 1.13*log(0.993*pos_mrl + 0.993*pos_potion + 1) + 0.438*pos_sqrt(lex_v2_1*pos_mrl_pass)`
- P1: `lex_v2_1 + pos_mrl + static_res_maxsim`
- P2: `lex_v2_1 + static_agree + static_res_maxsim`
- P3: `idf_cov + pos_mrl + pos_log1p(early_ev + static_lead_cos) + pos_sqrt(static_res_maxsim)`
- P4: `lex_v2_1*(idf_cov_all + query_gate) + pos_mrl + pos_log1p(static_lead_cos) + pos_sqrt(static_res_mean)`
- P5: `3.5*lex_v2_1 + 3.5*static_agree + static_lead_cos + 3.5*static_res_mean`
- P6: `idf_cov_all + pos_log1p(early_ev + static_agree) + pos_log1p(static_agree + static_lead_cos) + pos_sqrt(static_res_mean)`
- P7: `idf_cov_all*lex_v2_1 + pos_log1p(2*pos_mrl + static_lead_cos - 0.18) + pos_sqrt(static_res_mean)`
- P8: `idf_cov + pos_log1p(early_ev) + pos_log1p(pos_mrl) + pos_log1p(static_agree + static_lead_cos) + pos_sqrt(static_res_mean)`
- P9: `bm25f_norm + early_ev + 2*idf_cov + static_agree + 2.2*pos_log1p(pos_mrl + static_lead_cos) + 2.2*pos_sqrt(static_res_mean)`
- P10: `early_ev + 1.1*idf_cov + 1.1*pos_mrl + 1.1*pos_sqrt(static_res_maxsim) + pos_sqrt(pos_potion + 2*static_lead_cos - 0.13)`
