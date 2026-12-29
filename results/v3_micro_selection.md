# BM26-MicroCross v3 selection on source dev

Lock: `abc72fe6bbe77389`; NanoHybrid v3: `598da112368eab0f`. No target was read. The monotone PySR search was skipped.

M6 is fitted by an exact sweep that includes zero, so on the polish half it cannot be worse than the standalone cross-encoder. The winner is the least complex certified equation within 0.002 of the best one on the selection half. If it is worse there than the standalone cross-encoder, `M6-zero` is locked instead.

## bm26_microcross_v3_17m

`christianengel/rerank-mini-17m`, at most 2048 tokens. Winner: **M6** `micro_ce_logit + 10.728528745890006*nano_v3`

| ID | Name | Certified | Complexity | Polish half | Selection half | nfcorpus | fiqa | cqadupstack-unix |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **M6** | raw_residual | yes | 6 | 0.3440 | 0.3577 | 0.3700 | 0.3275 | 0.3755 |
| pairwise_logistic_micro_v3_17m | baseline | - | - | 0.3410 | 0.3570 | 0.3694 | 0.3246 | 0.3769 |
| M7-polished | dual_scale_residual | yes | 11 | 0.3435 | 0.3565 | 0.3681 | 0.3263 | 0.3752 |
| M9-polished | margin_sensitive_correction | yes | 17 | 0.3442 | 0.3561 | 0.3695 | 0.3239 | 0.3749 |
| M10-polished | triple_agreement | yes | 32 | 0.3413 | 0.3548 | 0.3675 | 0.3241 | 0.3728 |
| M8-polished | neural_semantic_confirmation | yes | 22 | 0.3440 | 0.3543 | 0.3668 | 0.3231 | 0.3731 |
| M8 | neural_semantic_confirmation | yes | 16 | 0.3231 | 0.3390 | 0.3406 | 0.3109 | 0.3654 |
| M9 | margin_sensitive_correction | yes | 14 | 0.3178 | 0.3349 | 0.3346 | 0.3050 | 0.3651 |
| M10 | triple_agreement | yes | 34 | 0.3198 | 0.3342 | 0.3339 | 0.3058 | 0.3630 |
| M7 | dual_scale_residual | yes | 5 | 0.3172 | 0.3333 | 0.3316 | 0.3042 | 0.3641 |
| micro_ce_raw_17m | baseline | - | - | 0.3113 | 0.3270 | 0.3242 | 0.2990 | 0.3579 |
| micro_ce_z_17m | baseline | - | - | 0.3113 | 0.3270 | 0.3242 | 0.2990 | 0.3579 |
| M6-zero | standalone_cross_encoder | yes | 1 | 0.3113 | 0.3270 | 0.3242 | 0.2990 | 0.3579 |
| bm26_nanohybrid_v3 | baseline | - | - | 0.3158 | 0.3210 | 0.3536 | 0.2773 | 0.3321 |

- M6-zero: `micro_ce_logit`
- M6: `micro_ce_logit + 10.728528745890006*nano_v3`
- M7: `micro_ce_logit + micro_ce_z + nano_v3`
- M7-polished: `micro_ce_logit + 0.062*micro_ce_z + 9.7*nano_v3`
- M8: `0.5*lex_v2_1 + micro_ce_logit + nano_v3 + static_agree*sigmoid(micro_ce_logit)`
- M8-polished: `2.8*lex_v2_1 + micro_ce_logit + 6.4*nano_v3 + 0.84*static_agree*sigmoid(micro_ce_logit)`
- M9: `micro_ce_logit + nano_v3*exp(0.5*micro_ce_margin) + 0.5*nano_v3`
- M9-polished: `micro_ce_logit + 0.87*nano_v3*exp(1.9*micro_ce_margin) + 9.3*nano_v3`
- M10: `micro_ce_logit + 0.5*micro_ce_z + nano_v3 + 0.5*pos_sqrt(lex_v2_1*sigmoid(micro_ce_logit)) + 0.5*pos_sqrt(static_agree*sigmoid(micro_ce_logit))`
- M10-polished: `micro_ce_logit + 8.5*nano_v3 + 4.1*pos_sqrt(lex_v2_1*sigmoid(micro_ce_logit)) + 1.2*pos_sqrt(static_agree*sigmoid(micro_ce_logit))`

### Cascade frontier of 17m

On the selection half. NanoHybrid v3 picks the top K; z-scores and margins are recomputed within it. The ceiling bounds the NDCG@10 of any reranker of these documents.

| K | Pairs/q | Ceiling | Raw CE | Fusion | Loss vs full [95% CI] | Noninferior | Relevant kept | CE top-10 kept | Fusion top-10 kept |
|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| 10 | 10.0 | 0.4046 | 0.3321 | 0.3402 | -0.0175 [-0.0247, -0.0112] | no | 55.3% | 38.9% | 67.0% |
| 20 | 20.0 | 0.4736 | 0.3332 | 0.3523 | -0.0053 [-0.0098, -0.0014] | no | 67.3% | 55.0% | 86.0% |
| 30 | 30.0 | 0.5124 | 0.3347 | 0.3546 | -0.0030 [-0.0068, +0.0001] | no | 74.9% | 65.1% | 92.6% |
| 50 | 50.0 | 0.5588 | 0.3328 | 0.3577 | +0.0001 [-0.0010, +0.0011] | yes | 84.5% | 78.1% | 97.5% |
| 75 | 74.9 | 0.5869 | 0.3285 | 0.3578 | +0.0001 [-0.0008, +0.0010] | yes | 90.8% | 87.9% | 99.3% |
| 100 | 97.8 | 0.6010 | 0.3276 | 0.3580 | +0.0003 [+0.0000, +0.0009] | yes | 94.6% | 94.0% | 99.7% |
| full | 136.1 | 0.6253 | 0.3270 | 0.3577 | +0.0000 [+0.0000, +0.0000] | yes | 100.0% | 100.0% | 100.0% |

The smallest depth with an estimated loss of at most 0.002 is K=50. `Noninferior` asks for more: the whole confidence interval within that tolerance.

## bm26_microcross_v3_32m

`christianengel/rerank-mini-32m`, at most 2048 tokens. Winner: **M9** `micro_ce_logit + nano_v3*exp(0.5*micro_ce_margin) + 0.5*nano_v3`

| ID | Name | Certified | Complexity | Polish half | Selection half | nfcorpus | fiqa | cqadupstack-unix |
|---|---|---|---:|---:|---:|---:|---:|---:|
| M8 | neural_semantic_confirmation | yes | 16 | 0.3589 | 0.3694 | 0.3555 | 0.3605 | 0.3922 |
| **M9** | margin_sensitive_correction | yes | 14 | 0.3579 | 0.3683 | 0.3525 | 0.3612 | 0.3910 |
| M9-polished | margin_sensitive_correction | yes | 17 | 0.3658 | 0.3682 | 0.3588 | 0.3540 | 0.3918 |
| pairwise_logistic_micro_v3_32m | baseline | - | - | 0.3617 | 0.3675 | 0.3572 | 0.3508 | 0.3945 |
| M10 | triple_agreement | yes | 34 | 0.3584 | 0.3673 | 0.3504 | 0.3598 | 0.3917 |
| M6 | raw_residual | yes | 6 | 0.3652 | 0.3672 | 0.3562 | 0.3511 | 0.3943 |
| M10-polished | triple_agreement | yes | 37 | 0.3652 | 0.3669 | 0.3547 | 0.3535 | 0.3925 |
| M7-polished | dual_scale_residual | yes | 11 | 0.3645 | 0.3665 | 0.3571 | 0.3504 | 0.3920 |
| M8-polished | neural_semantic_confirmation | yes | 22 | 0.3650 | 0.3664 | 0.3540 | 0.3524 | 0.3929 |
| M7 | dual_scale_residual | yes | 5 | 0.3565 | 0.3654 | 0.3500 | 0.3565 | 0.3896 |
| micro_ce_raw_32m | baseline | - | - | 0.3513 | 0.3600 | 0.3397 | 0.3548 | 0.3854 |
| micro_ce_z_32m | baseline | - | - | 0.3513 | 0.3600 | 0.3397 | 0.3548 | 0.3854 |
| M6-zero | standalone_cross_encoder | yes | 1 | 0.3513 | 0.3600 | 0.3397 | 0.3548 | 0.3854 |
| bm26_nanohybrid_v3 | baseline | - | - | 0.3158 | 0.3210 | 0.3536 | 0.2773 | 0.3321 |

- M6-zero: `micro_ce_logit`
- M6: `micro_ce_logit + 3.347827200731248*nano_v3`
- M7: `micro_ce_logit + micro_ce_z + nano_v3`
- M7-polished: `micro_ce_logit + 0.45*micro_ce_z + 5.9*nano_v3`
- M8: `0.5*lex_v2_1 + micro_ce_logit + nano_v3 + static_agree*sigmoid(micro_ce_logit)`
- M8-polished: `0.96*lex_v2_1 + micro_ce_logit + 4.0*nano_v3 + 3.8*static_agree*sigmoid(micro_ce_logit)`
- M9: `micro_ce_logit + nano_v3*exp(0.5*micro_ce_margin) + 0.5*nano_v3`
- M9-polished: `micro_ce_logit + 9.5*nano_v3*exp(0.5*micro_ce_margin) + 6.8*nano_v3`
- M10: `micro_ce_logit + 0.5*micro_ce_z + nano_v3 + 0.5*pos_sqrt(lex_v2_1*sigmoid(micro_ce_logit)) + 0.5*pos_sqrt(static_agree*sigmoid(micro_ce_logit))`
- M10-polished: `micro_ce_logit + 0.077*micro_ce_z + 4.8*nano_v3 + 3.1*pos_sqrt(lex_v2_1*sigmoid(micro_ce_logit)) + 2.8*pos_sqrt(static_agree*sigmoid(micro_ce_logit))`

### Cascade frontier of 32m

On the selection half. NanoHybrid v3 picks the top K; z-scores and margins are recomputed within it. The ceiling bounds the NDCG@10 of any reranker of these documents.

| K | Pairs/q | Ceiling | Raw CE | Fusion | Loss vs full [95% CI] | Noninferior | Relevant kept | CE top-10 kept | Fusion top-10 kept |
|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| 10 | 10.0 | 0.4046 | 0.3425 | 0.3428 | -0.0255 [-0.0356, -0.0159] | no | 55.3% | 44.5% | 48.9% |
| 20 | 20.0 | 0.4736 | 0.3553 | 0.3576 | -0.0107 [-0.0184, -0.0040] | no | 67.3% | 61.7% | 66.6% |
| 30 | 30.0 | 0.5124 | 0.3577 | 0.3615 | -0.0068 [-0.0123, -0.0016] | no | 74.9% | 71.0% | 76.0% |
| 50 | 50.0 | 0.5588 | 0.3601 | 0.3660 | -0.0022 [-0.0055, +0.0008] | no | 84.5% | 82.1% | 86.1% |
| 75 | 74.9 | 0.5869 | 0.3599 | 0.3671 | -0.0011 [-0.0033, +0.0009] | no | 90.8% | 90.1% | 93.1% |
| 100 | 97.8 | 0.6010 | 0.3595 | 0.3679 | -0.0004 [-0.0022, +0.0011] | no | 94.6% | 95.1% | 96.8% |
| full | 136.1 | 0.6253 | 0.3600 | 0.3683 | +0.0000 [+0.0000, +0.0000] | yes | 100.0% | 100.0% | 100.0% |

The smallest depth with an estimated loss of at most 0.002 is K=75. `Noninferior` asks for more: the whole confidence interval within that tolerance.
