# BM26 v2.1 selection on source dev

Locked selection: `3e47cb12c11a60ed`; v2 systems: `c5490e78712a1181`. No target was read. Monotone PySR ran 80 iterations for each of 2 seeds and 2 losses.

Constants are polished on one half of the source dev queries. The winner is the least complex certified monotone equation within 0.002 macro NDCG@10 of the best certified one on the other half. A v2 incumbent takes part if it is certified.

## Source feature diagnostics

| Diagnostic | nfcorpus | fiqa | cqadupstack-unix |
|---|---:|---:|---:|
| candidate rows | 31174 | 65204 | 143210 |
| `fraction(static_lead_cos < 0)` | 3.403% | 1.204% | 0.327% |
| `fraction(micro_ce_z < -3.95)` | 0.000% | 0.000% | 0.000% |
| `fraction(static_res_maxsim > 0)` | 53.205% | 79.698% | 67.254% |
| `fraction(0 < static_res_maxsim < 0.01)` | 7.394% | 12.801% | 14.988% |
| `fraction(query_gate > 0.5)` | 0.000% | 0.802% | 0.085% |
| `corr(static_lead_cos, static_best_pass_cos)` | 0.816 | 0.714 | 0.858 |
| `corr(static_best_pass_cos, static_max_win_cos)` | 0.932 | 0.957 | 0.962 |

## bm26_lexical_v2

Winner: **L5-polished** `0.86*char4_residual + 0.14*idf_cov + 0.2*ordered_prox + pos_sqrt(bm25_norm + 0.61*early_ev)`

| ID | Name | Monotone | Complexity | Polish half | Selection half | vs v2 | Worst domain vs v2 | nfcorpus | fiqa | cqadupstack-unix |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **L5-polished** | coverage_and_proximity | yes | 23 | 0.2910 | 0.3040 | +0.0062 | +0.0034 | 0.3253 | 0.2581 | 0.3288 |
| P10 | monotone_search | yes | 20 | 0.2887 | 0.2984 | +0.0005 | -0.0053 | 0.3244 | 0.2576 | 0.3131 |
| P1 | monotone_search | yes | 9 | 0.2850 | 0.2981 | +0.0003 | -0.0017 | 0.3222 | 0.2530 | 0.3193 |
| P4 | monotone_search | yes | 11 | 0.2860 | 0.2981 | +0.0002 | -0.0022 | 0.3217 | 0.2524 | 0.3201 |
| v2 | frozen_incumbent | yes | 9 | 0.2860 | 0.2979 | +0.0000 | +0.0000 | 0.3205 | 0.2546 | 0.3185 |
| P3 | monotone_search | yes | 9 | 0.2860 | 0.2979 | +0.0000 | +0.0000 | 0.3205 | 0.2546 | 0.3185 |
| P8 | monotone_search | yes | 19 | 0.2886 | 0.2976 | -0.0003 | -0.0042 | 0.3242 | 0.2504 | 0.3182 |
| P9 | monotone_search | yes | 20 | 0.2898 | 0.2975 | -0.0003 | -0.0092 | 0.3244 | 0.2589 | 0.3093 |
| L2-polished | passage_aware_lexical | yes | 20 | 0.2878 | 0.2971 | -0.0008 | -0.0033 | 0.3188 | 0.2574 | 0.3152 |
| P5 | monotone_search | yes | 18 | 0.2884 | 0.2970 | -0.0009 | -0.0062 | 0.3220 | 0.2565 | 0.3123 |
| P2 | monotone_search | yes | 9 | 0.2844 | 0.2968 | -0.0011 | -0.0036 | 0.3170 | 0.2577 | 0.3157 |
| L1-polished | calibrated_incumbent | yes | 15 | 0.2876 | 0.2966 | -0.0013 | -0.0020 | 0.3207 | 0.2527 | 0.3165 |
| L4-polished | query_adaptive_likelihood | yes | 28 | 0.2884 | 0.2966 | -0.0013 | -0.0056 | 0.3224 | 0.2544 | 0.3129 |
| L1 | calibrated_incumbent | yes | 12 | 0.2857 | 0.2954 | -0.0025 | -0.0038 | 0.3197 | 0.2517 | 0.3147 |
| L3-polished | field_aware_passage | yes | 25 | 0.2873 | 0.2953 | -0.0026 | -0.0055 | 0.3203 | 0.2491 | 0.3165 |
| P7 | monotone_search | yes | 19 | 0.2884 | 0.2946 | -0.0033 | -0.0174 | 0.3222 | 0.2605 | 0.3010 |
| P6 | monotone_search | yes | 19 | 0.2882 | 0.2940 | -0.0039 | -0.0166 | 0.3225 | 0.2576 | 0.3018 |
| L4 | query_adaptive_likelihood | yes | 28 | 0.2810 | 0.2914 | -0.0065 | -0.0085 | 0.3176 | 0.2461 | 0.3103 |
| L3 | field_aware_passage | yes | 25 | 0.2821 | 0.2913 | -0.0066 | -0.0090 | 0.3183 | 0.2456 | 0.3099 |
| L2 | passage_aware_lexical | yes | 17 | 0.2825 | 0.2911 | -0.0068 | -0.0095 | 0.3184 | 0.2451 | 0.3098 |
| L5 | coverage_and_proximity | yes | 23 | 0.2768 | 0.2898 | -0.0080 | -0.0144 | 0.3164 | 0.2403 | 0.3129 |

- v2: `char4_residual + sqrt(bm25_norm + early_ev*idf_cov)`
- L1: `0.7*char4_residual + pos_sqrt(bm25_norm + early_ev*idf_cov)`
- L1-polished: `0.92*char4_residual + pos_sqrt(bm25_norm + 0.8*early_ev*idf_cov)`
- L2: `0.65*char4_residual + 0.55*max_pass_bm25 + pos_sqrt(bm25_norm + early_ev*idf_cov)`
- L2-polished: `1.14*char4_residual + 0.465*max_pass_bm25 + pos_sqrt(bm25_norm + 0.66*early_ev*idf_cov)`
- L3: `0.55*char4_residual + 0.45*max_pass_bm25 + pos_sqrt(bm25_norm + 0.5*bm25f_norm + 0.85*early_ev*idf_cov)`
- L3-polished: `1.1*char4_residual + 0.17*max_pass_bm25 + pos_sqrt(bm25_norm + 1.4*bm25f_norm + 1.8*early_ev*idf_cov)`
- L4: `0.6*char4_residual + 0.45*max_pass_bm25 + 0.8*query_gate*sigmoid(ql_norm) + pos_sqrt(bm25_norm + early_ev*idf_cov)`
- L4-polished: `1.1*char4_residual + 0.095*max_pass_bm25 + 2.5*query_gate*sigmoid(ql_norm) + pos_sqrt(bm25_norm + early_ev*idf_cov)`
- L5: `0.45*char4_residual + 0.45*idf_cov + 0.25*ordered_prox + pos_sqrt(bm25_norm + 0.7*early_ev)`
- L5-polished: `0.86*char4_residual + 0.14*idf_cov + 0.2*ordered_prox + pos_sqrt(bm25_norm + 0.61*early_ev)`
- P1: `char4_residual + pos_log1p(bm25_norm + early_ev + max_pass_bm25)`
- P2: `char4_residual + pos_log1p(early_ev + ql_contrast + ql_norm)`
- P3: `char4_residual + pos_sqrt(bm25_norm + early_ev*idf_cov)`
- P4: `pos_log1p(bm25_norm + 2*char4_residual + early_ev + max_pass_bm25)`
- P5: `pos_log1p(2*ql_norm) + 4.3*pos_sqrt(bm25_norm + 2*char4_residual + early_ev)`
- P6: `2.6*char4_residual + pos_log1p(2*ql_norm) + 2.6*pos_sqrt(bm25_norm + early_ev)`
- P7: `char4_residual + pos_sqrt(ql_norm) + 1.6*pos_sqrt(bm25_norm + char4_residual + early_ev - 0.15)`
- P8: `pos_log1p(11.0*ql_norm) + 12.0*pos_log1p(bm25_norm + 2*char4_residual + early_ev)`
- P9: `5.6*char4_residual + pos_log1p(8.2*ql_norm) + 5.6*pos_log1p(bm25_norm + early_ev)`
- P10: `pos_log1p(idf_cov + 2*ql_norm) + 3.8*pos_log1p(bm25_norm + 2*char4_residual + early_ev)`

## bm26_nanohybrid_v2

Winner: **N1** `idf_cov + static_cos + log(early_ev + 1) + pos_sqrt(static_lead_cos) + pos_sqrt(static_res_maxsim)`

| ID | Name | Monotone | Complexity | Polish half | Selection half | vs v2 | Worst domain vs v2 | nfcorpus | fiqa | cqadupstack-unix |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 | frozen_incumbent | no | 17 | 0.3072 | 0.3169 | +0.0000 | +0.0000 | 0.3524 | 0.2650 | 0.3333 |
| **N1** | surgical_lead_repair | yes | 16 | 0.3072 | 0.3169 | +0.0000 | +0.0000 | 0.3524 | 0.2650 | 0.3333 |
| N5-polished | smooth_residual_dual_passage | yes | 28 | 0.3165 | 0.3166 | -0.0003 | -0.0037 | 0.3487 | 0.2659 | 0.3353 |
| N5 | smooth_residual_dual_passage | yes | 28 | 0.3094 | 0.3165 | -0.0004 | -0.0039 | 0.3496 | 0.2705 | 0.3294 |
| P5 | monotone_search | yes | 17 | 0.3071 | 0.3163 | -0.0006 | -0.0022 | 0.3501 | 0.2631 | 0.3356 |
| N2 | signed_lead_evidence | yes | 20 | 0.3066 | 0.3160 | -0.0009 | -0.0027 | 0.3497 | 0.2668 | 0.3316 |
| P6 | monotone_search | yes | 17 | 0.3093 | 0.3158 | -0.0011 | -0.0018 | 0.3506 | 0.2652 | 0.3315 |
| P10 | monotone_search | yes | 23 | 0.3088 | 0.3157 | -0.0012 | -0.0031 | 0.3525 | 0.2619 | 0.3328 |
| N1-polished | surgical_lead_repair | yes | 22 | 0.3118 | 0.3154 | -0.0015 | -0.0036 | 0.3487 | 0.2635 | 0.3340 |
| P4 | monotone_search | yes | 16 | 0.3090 | 0.3153 | -0.0015 | -0.0028 | 0.3512 | 0.2643 | 0.3305 |
| P7 | monotone_search | yes | 18 | 0.3102 | 0.3148 | -0.0020 | -0.0037 | 0.3495 | 0.2654 | 0.3296 |
| P9 | monotone_search | yes | 20 | 0.3114 | 0.3146 | -0.0022 | -0.0053 | 0.3471 | 0.2649 | 0.3320 |
| P2 | monotone_search | yes | 13 | 0.3096 | 0.3146 | -0.0023 | -0.0052 | 0.3503 | 0.2654 | 0.3281 |
| P3 | monotone_search | yes | 15 | 0.3105 | 0.3138 | -0.0031 | -0.0062 | 0.3510 | 0.2633 | 0.3271 |
| N3 | lexically_anchored_semantics | yes | 25 | 0.3070 | 0.3132 | -0.0037 | -0.0074 | 0.3449 | 0.2617 | 0.3329 |
| P8 | monotone_search | yes | 20 | 0.3108 | 0.3129 | -0.0039 | -0.0085 | 0.3439 | 0.2654 | 0.3295 |
| N4-polished | maximum_window_linear_residual | yes | 26 | 0.3072 | 0.3119 | -0.0050 | -0.0078 | 0.3474 | 0.2629 | 0.3255 |
| N4 | maximum_window_linear_residual | yes | 23 | 0.3060 | 0.3116 | -0.0053 | -0.0078 | 0.3476 | 0.2617 | 0.3255 |
| N2-polished | signed_lead_evidence | yes | 23 | 0.3125 | 0.3115 | -0.0054 | -0.0066 | 0.3467 | 0.2583 | 0.3295 |
| P1 | monotone_search | yes | 11 | 0.3061 | 0.3112 | -0.0057 | -0.0093 | 0.3511 | 0.2585 | 0.3240 |
| N3-polished | lexically_anchored_semantics | yes | 28 | 0.3110 | 0.3112 | -0.0057 | -0.0065 | 0.3458 | 0.2603 | 0.3275 |

- v2: `idf_cov + static_cos + sqrt(static_res_maxsim) + log(early_ev + 1) + sqrt(Abs(static_lead_cos))`
- N1: `idf_cov + static_cos + log(early_ev + 1) + pos_sqrt(static_lead_cos) + pos_sqrt(static_res_maxsim)`
- N1-polished: `idf_cov + static_cos + log(early_ev + 1) + 0.51*pos_sqrt(static_lead_cos) + 1.1*pos_sqrt(static_res_maxsim)`
- N2: `idf_cov + static_cos + 0.85*static_lead_cos + log(early_ev + 1) + 0.8*pos_sqrt(static_res_maxsim)`
- N2-polished: `idf_cov + 1.4*static_cos + 0.24*static_lead_cos + log(early_ev + 1) + 1.1*pos_sqrt(static_res_maxsim)`
- N3: `idf_cov + 0.45*max_pass_bm25 + 0.8*static_best_pass_cos + static_cos + log(early_ev + 1) + 0.8*pos_sqrt(static_res_maxsim)`
- N3-polished: `idf_cov + 0.504*max_pass_bm25 + 0.549*static_best_pass_cos + 1.31*static_cos + log(early_ev + 1) + 1.23*pos_sqrt(static_res_maxsim)`
- N4: `idf_cov + 0.35*max_pass_bm25 + 0.9*static_cos + 0.75*static_max_win_cos + static_res_maxsim + log(early_ev + 1)`
- N4-polished: `idf_cov + 0.094*max_pass_bm25 + 0.93*static_cos + 0.76*static_max_win_cos + 0.99*static_res_maxsim + log(early_ev + 1)`
- N5: `idf_cov + 0.55*static_best_pass_cos + static_cos + 0.45*static_lead_cos + log(early_ev + 1) + 0.9*pos_sqrt(static_res_maxsim + 0.04)`
- N5-polished: `idf_cov + 0.458*static_best_pass_cos + static_cos + 0.0532*static_lead_cos + log(early_ev + 1) + 1.9*pos_sqrt(static_res_maxsim + 0.106)`
- P1: `bm25f_norm + idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim)`
- P2: `idf_cov + static_cos + pos_log1p(early_ev + static_lead_cos) + pos_sqrt(static_res_maxsim)`
- P3: `idf_cov + static_cos + pos_log1p(char4_residual + early_ev + static_lead_cos) + pos_sqrt(static_res_maxsim)`
- P4: `idf_cov + static_cos + pos_log1p(early_ev + static_lead_cos - 0.11) + pos_sqrt(static_res_maxsim)`
- P5: `idf_cov + pos_log1p(early_ev) + pos_log1p(static_lead_cos) + pos_sqrt(static_cos) + pos_sqrt(static_res_maxsim)`
- P6: `idf_cov + static_cos + pos_log1p(2*early_ev + static_cos + static_lead_cos) + pos_sqrt(static_res_maxsim)`
- P7: `idf_cov + static_cos + pos_log1p(char4_residual + early_ev + static_lead_cos - 0.42) + pos_sqrt(static_res_maxsim)`
- P8: `idf_cov + static_cos + pos_log1p(bm25_norm + early_ev + static_lead_cos - 0.71) + pos_sqrt(char4_residual + static_res_maxsim)`
- P9: `idf_cov + static_cos + pos_log1p(early_ev + static_lead_cos - 0.47) + pos_sqrt(char4_residual*query_gate + static_res_maxsim)`
- P10: `early_ev + 1.03*idf_cov + 1.03*static_cos + 1.03*static_lead_cos + 1.03*pos_sqrt(static_res_maxsim)`

## bm26_microcross_v2

Winner: **P3** `idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(micro_ce_z + ql_norm)`

| ID | Name | Monotone | Complexity | Polish half | Selection half | vs v2 | Worst domain vs v2 | nfcorpus | fiqa | cqadupstack-unix |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M4-polished | smooth_softplus_cross_encoder | yes | 27 | 0.3196 | 0.3314 | +0.0010 | -0.0008 | 0.3593 | 0.2930 | 0.3420 |
| v2 | frozen_incumbent | no | 19 | 0.3144 | 0.3305 | +0.0000 | +0.0000 | 0.3562 | 0.2938 | 0.3414 |
| M1 | surgical_cross_encoder_repair | yes | 18 | 0.3144 | 0.3305 | +0.0000 | +0.0000 | 0.3562 | 0.2938 | 0.3414 |
| M1-polished | surgical_cross_encoder_repair | yes | 18 | 0.3144 | 0.3305 | +0.0000 | +0.0000 | 0.3562 | 0.2938 | 0.3414 |
| M2 | linear_standardized_cross_encoder | yes | 20 | 0.3141 | 0.3304 | -0.0000 | -0.0028 | 0.3563 | 0.2910 | 0.3440 |
| P4 | monotone_search | yes | 16 | 0.3141 | 0.3303 | -0.0001 | -0.0007 | 0.3555 | 0.2937 | 0.3418 |
| M2-polished | linear_standardized_cross_encoder | yes | 20 | 0.3195 | 0.3302 | -0.0003 | -0.0046 | 0.3586 | 0.2951 | 0.3367 |
| **P3** | monotone_search | yes | 15 | 0.3143 | 0.3300 | -0.0004 | -0.0015 | 0.3561 | 0.2941 | 0.3399 |
| P6 | monotone_search | yes | 17 | 0.3143 | 0.3299 | -0.0006 | -0.0020 | 0.3559 | 0.2943 | 0.3394 |
| P9 | monotone_search | yes | 20 | 0.3154 | 0.3297 | -0.0007 | -0.0037 | 0.3593 | 0.2921 | 0.3377 |
| P7 | monotone_search | yes | 18 | 0.3147 | 0.3292 | -0.0012 | -0.0052 | 0.3582 | 0.2886 | 0.3409 |
| P10 | monotone_search | yes | 20 | 0.3150 | 0.3290 | -0.0014 | -0.0045 | 0.3587 | 0.2893 | 0.3391 |
| M4 | smooth_softplus_cross_encoder | yes | 24 | 0.3083 | 0.3277 | -0.0027 | -0.0090 | 0.3533 | 0.2847 | 0.3451 |
| P2 | monotone_search | yes | 14 | 0.3118 | 0.3276 | -0.0029 | -0.0109 | 0.3576 | 0.2829 | 0.3423 |
| P8 | monotone_search | yes | 19 | 0.3180 | 0.3273 | -0.0031 | -0.0083 | 0.3524 | 0.2964 | 0.3331 |
| M3 | bounded_sigmoid_cross_encoder | yes | 24 | 0.3111 | 0.3258 | -0.0047 | -0.0056 | 0.3531 | 0.2883 | 0.3358 |
| P5 | monotone_search | yes | 17 | 0.3157 | 0.3251 | -0.0053 | -0.0109 | 0.3486 | 0.2963 | 0.3305 |
| P1 | monotone_search | yes | 9 | 0.3043 | 0.3236 | -0.0069 | -0.0100 | 0.3462 | 0.2892 | 0.3354 |
| M5-polished | passage_aware_bounded_cross_encoder | yes | 29 | 0.3181 | 0.3235 | -0.0069 | -0.0092 | 0.3470 | 0.2892 | 0.3343 |
| M5 | passage_aware_bounded_cross_encoder | yes | 29 | 0.3151 | 0.3216 | -0.0088 | -0.0103 | 0.3468 | 0.2835 | 0.3346 |
| M3-polished | bounded_sigmoid_cross_encoder | yes | 27 | 0.3201 | 0.3205 | -0.0099 | -0.0108 | 0.3471 | 0.2830 | 0.3314 |

- v2: `idf_cov + static_cos + static_lead_cos + sqrt(static_res_maxsim) + sqrt(Abs(2*micro_ce_z + 7.9))`
- M1: `idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(2*micro_ce_z + 7.9)`
- M1-polished: `idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(2*micro_ce_z + 7.9)`
- M2: `idf_cov + 0.356*micro_ce_z + static_cos + 0.9*static_lead_cos + 0.85*pos_sqrt(static_res_maxsim)`
- M2-polished: `idf_cov + 0.12*micro_ce_z + static_cos + 0.47*static_lead_cos + 0.96*pos_sqrt(static_res_maxsim)`
- M3: `idf_cov + static_cos + 0.9*static_lead_cos + 0.85*pos_sqrt(static_res_maxsim) + 1.424*sigmoid(micro_ce_z)`
- M3-polished: `idf_cov + static_cos + 0.36*static_lead_cos + 0.76*pos_sqrt(static_res_maxsim) + 0.85*sigmoid(0.27*micro_ce_z)`
- M4: `idf_cov + static_cos + 0.9*static_lead_cos + 0.85*pos_sqrt(static_res_maxsim) + 0.712*softplus(micro_ce_z)`
- M4-polished: `idf_cov + static_cos + 0.36*static_lead_cos + 0.73*pos_sqrt(static_res_maxsim) + 0.83*softplus(0.27*micro_ce_z)`
- M5: `idf_cov + 0.4*max_pass_bm25 + 0.7*static_best_pass_cos + static_cos + 0.75*pos_sqrt(static_res_maxsim) + 1.424*sigmoid(micro_ce_z)`
- M5-polished: `idf_cov + 0.75*max_pass_bm25 + 0.52*static_best_pass_cos + static_cos + 1.1*pos_sqrt(static_res_maxsim) + 2.0*sigmoid(micro_ce_z)`
- P1: `static_cos + static_res_maxsim + pos_log1p(micro_ce_z + ql_norm)`
- P2: `idf_cov + static_cos + static_lead_cos + static_res_maxsim + pos_sqrt(micro_ce_z + 3.1)`
- P3: `idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(micro_ce_z + ql_norm)`
- P4: `idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(micro_ce_z + 0.81)`
- P5: `(idf_cov + pos_sqrt(static_cos) + pos_sqrt(static_res_maxsim))*sigmoid(micro_ce_z + ordered_prox)`
- P6: `idf_cov + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(micro_ce_z + ql_norm + query_gate)`
- P7: `idf_cov + max_pass_bm25 + static_cos + static_lead_cos + pos_sqrt(static_res_maxsim) + pos_sqrt(micro_ce_z + 3.7)`
- P8: `(idf_cov + pos_sqrt(static_cos + static_lead_cos))*sigmoid(micro_ce_z + ordered_prox) + pos_sqrt(static_res_maxsim)`
- P9: `idf_cov + max_pass_bm25 + static_cos + static_lead_cos + pos_sqrt(2*static_res_maxsim) + pos_sqrt(micro_ce_z + 3.7)`
- P10: `idf_cov + max_pass_bm25 + static_lead_cos + pos_sqrt(static_cos) + pos_sqrt(static_res_maxsim) + pos_sqrt(micro_ce_z + 3.7)`
