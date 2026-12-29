# BM26-GraphAttn ablation on source dev

NanoHybrid v3 (B): `lex_v2_1 + static_agree + static_res_maxsim`, lock `598da112368eab0f`. Candidates: U4 (bm25@100 U potion@50 U mrl@50). Laws rerank the top 32 of B; the tail keeps its order. No transformer runs, and no target was read.

Constants and the challenger were chosen on the polishing half. All NDCG@10 values, deltas against B, and intervals (20000 paired bootstrap resamples) are from the selection half: nfcorpus (162), fiqa (250), cqadupstack-unix (536).

The selection half already served to choose NanoHybrid v3. A promotion is therefore provisional until it is confirmed on fresh data.

## Decision

Challenger **G4** `3.53*bridge_1 + 1.25*bridge_2 + 0.41*joint_coverage + nano_v3 + 9.0*pos_sqrt(bridge_1*bridge_2)`: **not promoted**.

| Criterion | Required | Observed | Passed |
|---|---|---:|---|
| macro_improvement | >= +0.0030 | +0.0076 | yes |
| ci_lower_bound | > 0 | +0.0020 | yes |
| share_of_datasets_improving | >= 0.67 | +0.6667 | yes |
| worst_dataset | >= -0.0030 | -0.0034 | no |
| gain_over_G1 | >= +0.0010 | +0.0016 | yes |
| gain_over_position_only | > 0 | -0.0023 | no |
| gain_over_shuffled | > 0 | -0.0007 | no |
| gain_over_one_hop | >= +0.0010 | +0.0001 | no |

The 15 ms end-to-end target of the design is not part of this gate: only the time that GraphAttn adds was measured.

## Ablation ladder

| ID | Name | Polish | Macro | nfcorpus | fiqa | cqadupstack-unix | Delta [95% CI] | Win/tie/loss | Added ms/query | Equation |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| A0 | frozen_p2 | 0.3158 | 0.3210 | 0.3536 | 0.2773 | 0.3321 | +0.0000 [+0.0000, +0.0000] | 0/948/0 | 0.00 | `nano_v3` |
| A1 | joint_coverage | 0.3215 | 0.3270 | 0.3494 | 0.2920 | 0.3397 | +0.0060 [+0.0009, +0.0112] | 106/752/90 | 1.36 | `0.43*joint_coverage + nano_v3` |
| A2 | position_only_attention | 0.3224 | 0.3301 | 0.3485 | 0.2961 | 0.3458 | +0.0091 [+0.0035, +0.0150] | 120/735/93 | 3.29 | `3.0*bridge_1_pos + 0.32*joint_coverage + nano_v3` |
| A3 | semantic_one_hop | 0.3237 | 0.3294 | 0.3487 | 0.2933 | 0.3461 | +0.0083 [+0.0031, +0.0138] | 116/743/89 | 3.29 | `1.5*bridge_1 + 2.0*bridge_1_pos + 0.27*joint_coverage + nano_v3` |
| A3-raw | raw_one_hop | 0.3235 | 0.3304 | 0.3505 | 0.2946 | 0.3462 | +0.0094 [+0.0038, +0.0153] | 116/736/96 | 3.29 | `2.8*bridge_1_raw + 0.27*joint_coverage + nano_v3` |
| A4 | residual_order | 0.3231 | 0.3291 | 0.3490 | 0.2935 | 0.3449 | +0.0081 [+0.0028, +0.0137] | 116/738/94 | 3.29 | `1.5*bridge_1 + 2.1*bridge_1_pos + 0.3*joint_coverage + nano_v3 + 0.063*semantic_order` |
| A5 | two_hop | 0.3226 | 0.3293 | 0.3474 | 0.2958 | 0.3448 | +0.0083 [+0.0024, +0.0145] | 122/716/110 | 3.29 | `0.94*bridge_1 + 2.3*bridge_1_pos + 5.5*bridge_2 + 0.43*joint_coverage + nano_v3 + 0.64*semantic_order` |
| A6 | distilled_kernel | 0.3227 | 0.3273 | 0.3469 | 0.2942 | 0.3409 | +0.0063 [+0.0005, +0.0123] | 117/719/112 | 3.09 | `0.45*bridge_1 + 1.8*bridge_1_pos + 0.73*distilled_residual + 0.47*joint_coverage + nano_v3 + 1.6*semantic_order` |
| A7 | shuffled_semantic_edges | 0.3235 | 0.3280 | 0.3460 | 0.2982 | 0.3399 | +0.0070 [+0.0002, +0.0143] | 124/703/121 | 3.29 | `5.3*bridge_1 + 2.8*bridge_1_pos + 0.45*joint_coverage + nano_v3 + 1.2*semantic_order` |

## Candidate laws

| ID | Name | Polish | Macro | nfcorpus | fiqa | cqadupstack-unix | Delta [95% CI] | Win/tie/loss | Added ms/query | Equation |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| G0 | zero_constant | 0.3168 | 0.3206 | 0.3453 | 0.2874 | 0.3290 | -0.0004 [-0.0072, +0.0065] | 112/699/137 | 3.29 | `bridge_1 + joint_coverage + nano_v3 + semantic_order` |
| G1 | joint_coverage | 0.3215 | 0.3270 | 0.3494 | 0.2920 | 0.3397 | +0.0060 [+0.0009, +0.0112] | 106/752/90 | 1.36 | `0.43*joint_coverage + nano_v3` |
| G2 | local_relational_evidence | 0.3218 | 0.3268 | 0.3490 | 0.2911 | 0.3403 | +0.0058 [+0.0003, +0.0115] | 106/736/106 | 3.29 | `5.9*bridge_1 + 0.31*joint_coverage + nano_v3 + 1.7*semantic_order` |
| G3 | diminishing_returns | 0.3225 | 0.3264 | 0.3439 | 0.2943 | 0.3411 | +0.0054 [-0.0004, +0.0114] | 115/721/112 | 3.29 | `nano_v3 + semantic_order + 1.1*pos_sqrt(bridge_1) + 0.3*pos_sqrt(bridge_2) + 0.37*pos_sqrt(joint_coverage)` |
| G4 | cross_depth_agreement | 0.3230 | 0.3286 | 0.3502 | 0.2947 | 0.3408 | +0.0076 [+0.0020, +0.0134] | 115/734/99 | 3.29 | `3.53*bridge_1 + 1.25*bridge_2 + 0.41*joint_coverage + nano_v3 + 9.0*pos_sqrt(bridge_1*bridge_2)` |
| G5 | confidence_modulated_attention | 0.3221 | 0.3263 | 0.3489 | 0.2918 | 0.3382 | +0.0053 [-0.0002, +0.0109] | 113/728/107 | 3.29 | `0.019*attention_concentration + 0.41*joint_coverage + nano_v3 + 1.9*semantic_order + (1.4*attention_concentration + 1.4)*(bridge_1 + bridge_2)` |

## Matched controls of the challenger

| ID | Name | Polish | Macro | nfcorpus | fiqa | cqadupstack-unix | Delta [95% CI] | Win/tie/loss | Added ms/query | Equation |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| G4-position | position_control | 0.3226 | 0.3309 | 0.3498 | 0.2932 | 0.3497 | +0.0099 [+0.0043, +0.0157] | 121/733/94 | 3.29 | `2.7*bridge_1 + 1.9*bridge_2 + 0.24*joint_coverage + nano_v3 + 0.063*pos_sqrt(bridge_1*bridge_2)` |
| G4-shuffled | shuffled_control | 0.3222 | 0.3293 | 0.3517 | 0.2925 | 0.3438 | +0.0083 [+0.0029, +0.0139] | 111/745/92 | 3.29 | `0.0797*bridge_1 + 3.82*bridge_2 + 0.366*joint_coverage + nano_v3 + 8.28*pos_sqrt(bridge_1*bridge_2)` |
| G4-one-hop | one-hop_control | 0.3220 | 0.3285 | 0.3507 | 0.2938 | 0.3410 | +0.0075 [+0.0026, +0.0127] | 104/754/90 | 3.29 | `2.2*bridge_1 + 9.0*bridge_2 + 0.35*joint_coverage + nano_v3 + 9.7*pos_sqrt(bridge_1*bridge_2)` |

In A7 and in the controls, `bridge_1` and `bridge_2` stand for the features that replace them: position-only bridges, bridges over semantic affinities shuffled within each distance lag, or zero for the one-hop variant. Their constants are fitted anew.

## Latency

Warm CPU milliseconds per query for the features of the reranked candidates. Their lexical features are given, because NanoHybrid v3 has already computed them.

| Stage | Mean | p50 | p95 | Queries |
|---|---:|---:|---:|---:|
| joint | 1.36 | 1.31 | 2.39 | 600 |
| graph | 3.29 | 3.06 | 5.26 | 600 |
| distill | 3.09 | 3.02 | 4.51 | 600 |

## GraphAttn-Distill

A rank-16 kernel fitted to teacher margins of 119 source-train queries. With 5-fold cross-fitting, the weighted squared margin error is 0.0628, against 0.0644 without the kernel. It only enters A6 and cannot be promoted here.
