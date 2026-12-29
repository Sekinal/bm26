# BM26 v2 evaluation

Locked systems: `c5490e78712a1181`. Reference: `bm25`. All judged queries of every target are evaluated.

Rerankers score bm25 top-100 united with static top-50 (`minishlab/potion-retrieval-32M`). `micro_ce_z` is standardized within these candidates, so it alone depends on the candidate set.

## Equations

- `bm26_lexical_v2`: `char4_residual + sqrt(bm25_norm + early_ev*idf_cov)` (selected on union dev pools)
- `bm26_nanohybrid_v2`: `idf_cov + static_cos + sqrt(static_res_maxsim) + log(early_ev + 1) + sqrt(Abs(static_lead_cos))` (selected on union dev pools)
- `bm26_microcross_v2`: `idf_cov + static_cos + static_lead_cos + sqrt(static_res_maxsim) + sqrt(Abs(2*micro_ce_z + 7.9))` (selected on union dev pools)
- `bm26_core_a_v2`: `{"family":"core_a","k":0.9,"b":0.9,"gamma":1.0,"eta":1.0,"delta":0.0,"rho":0.0}`
- `bm26_core_b_v2`: `{"family":"core_b","core_a":{"family":"core_a","k":0.9,"b":0.9,"gamma":1.0,"eta":1.0,"delta":0.0,"rho":0.0},"tau":32.0,"mu":1000.0,"lam":0.75}`
- `bm26_hard_route_v2`: `{"family":"hard_route","core_a":{"family":"core_a","k":0.9,"b":0.9,"gamma":1.0,"eta":1.0,"delta":0.0,"rho":0.0},"tau":16.0,"mu":1000.0}`
- `bm26_pos2_v2`: `{"family":"pos2","core_a":{"family":"core_a","k":0.9,"b":0.9,"gamma":1.0,"eta":1.0,"delta":0.0,"rho":0.0},"alpha":1.0,"c":1.0}`

## Legacy-5 macro average

scifact, trec-covid, arguana, scidocs, cqadupstack-programmers. Candidate oracle NDCG@10: BM25@50 0.7203, BM25@100 0.7616, union 0.8121.

| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) |
|---|---|---:|---:|---:|---|---:|
| pairwise_logistic_nanohybrid_v2 | rerank | 0.4842 | 0.5249 | 0.6111 | +0.0635 [+0.0529, +0.0742] | 0.0024 |
| bm26_nanohybrid_v2 | rerank | 0.4778 | 0.5201 | 0.6113 | +0.0571 [+0.0458, +0.0686] | 0.0024 |
| pairwise_logistic_microcross_v2 | rerank | 0.4727 | 0.5139 | 0.6120 | +0.0521 [+0.0408, +0.0635] | 0.0024 |
| ridge_nanohybrid_v2 | rerank | 0.4684 | 0.5164 | 0.6107 | +0.0477 [+0.0351, +0.0605] | 0.0024 |
| bm26_microcross_v2 | rerank | 0.4596 | 0.5047 | 0.6104 | +0.0389 [+0.0262, +0.0517] | 0.0024 |
| ridge_microcross_v2 | rerank | 0.4503 | 0.5020 | 0.6081 | +0.0296 [+0.0171, +0.0425] | 0.0024 |
| L3: (1-g)(B+F)/2 + gQ + E + P | rerank | 0.4458 | 0.4909 | 0.5844 | +0.0252 [+0.0157, +0.0342] | 0.0024 |
| L2: (B+F)/2 + E + P | rerank | 0.4438 | 0.4955 | 0.5810 | +0.0231 [+0.0133, +0.0323] | 0.0024 |
| lightgbm_lambdarank_microcross_v2 | rerank | 0.4433 | 0.4959 | 0.6107 | +0.0227 [+0.0106, +0.0349] | 0.0084 |
| lightgbm_lambdarank_nanohybrid_v2 | rerank | 0.4429 | 0.4879 | 0.6100 | +0.0223 [+0.0112, +0.0335] | 0.0084 |
| L1: (B+F)/2 + E | rerank | 0.4410 | 0.4961 | 0.5838 | +0.0203 [+0.0111, +0.0293] | 0.0024 |
| L0: B + E | rerank | 0.4369 | 0.4899 | 0.5838 | +0.0163 [+0.0067, +0.0258] | 0.0132 |
| bm26_lexical_v2 | rerank | 0.4341 | 0.4851 | 0.5833 | +0.0134 [+0.0043, +0.0233] | 0.0690 |
| bm25f | retrieval | 0.4332 | 0.4784 | 0.5653 | +0.0125 [+0.0069, +0.0185] | 0.0024 |
| lightgbm_regressor_microcross_v2 | rerank | 0.4286 | 0.4756 | 0.6064 | +0.0079 [-0.0060, +0.0219] | 1.0000 |
| bm26_pos2_v2 | retrieval | 0.4268 | 0.4748 | 0.5653 | +0.0062 [+0.0011, +0.0113] | 0.1600 |
| lightgbm_lambdarank_lexical_v2 | rerank | 0.4241 | 0.4654 | 0.5889 | +0.0035 [-0.0065, +0.0135] | 1.0000 |
| pairwise_logistic_lexical_v2 | rerank | 0.4218 | 0.4769 | 0.5849 | +0.0011 [-0.0082, +0.0108] | 1.0000 |
| bm26_core_b_v2 | retrieval | 0.4209 | 0.4646 | 0.5706 | +0.0003 [-0.0030, +0.0035] | 1.0000 |
| bm25 | retrieval | 0.4206 | 0.4645 | 0.5656 | - | - |
| bm26_hard_route_v2 | retrieval | 0.4170 | 0.4620 | 0.5711 | -0.0036 [-0.0085, +0.0009] | 0.9969 |
| bm26_core_a_v2 | retrieval | 0.4148 | 0.4633 | 0.5634 | -0.0059 [-0.0094, -0.0023] | 0.0627 |
| ridge_lexical_v2 | rerank | 0.4091 | 0.4605 | 0.5971 | -0.0116 [-0.0247, +0.0012] | 0.5273 |
| lightgbm_regressor_nanohybrid_v2 | rerank | 0.4074 | 0.4491 | 0.6068 | -0.0132 [-0.0264, -0.0004] | 0.3402 |
| lightgbm_regressor_lexical_v2 | rerank | 0.4028 | 0.4484 | 0.5903 | -0.0178 [-0.0309, -0.0043] | 0.0801 |

## Fresh-4 macro average

cqadupstack-physics, cqadupstack-stats, cqadupstack-english, cqadupstack-gaming. Candidate oracle NDCG@10: BM25@50 0.5803, BM25@100 0.6361, union 0.6961.

| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) |
|---|---|---:|---:|---:|---|---:|
| pairwise_logistic_microcross_v2 | rerank | 0.4052 | 0.4030 | 0.6704 | +0.0479 [+0.0417, +0.0544] | 0.0024 |
| pairwise_logistic_nanohybrid_v2 | rerank | 0.4024 | 0.4008 | 0.6693 | +0.0451 [+0.0392, +0.0514] | 0.0024 |
| bm26_nanohybrid_v2 | rerank | 0.3938 | 0.3907 | 0.6692 | +0.0366 [+0.0302, +0.0433] | 0.0024 |
| bm26_microcross_v2 | rerank | 0.3936 | 0.3904 | 0.6687 | +0.0363 [+0.0293, +0.0434] | 0.0024 |
| ridge_microcross_v2 | rerank | 0.3921 | 0.3896 | 0.6663 | +0.0348 [+0.0277, +0.0418] | 0.0024 |
| lightgbm_lambdarank_microcross_v2 | rerank | 0.3856 | 0.3812 | 0.6671 | +0.0283 [+0.0219, +0.0351] | 0.0024 |
| ridge_nanohybrid_v2 | rerank | 0.3855 | 0.3816 | 0.6683 | +0.0282 [+0.0209, +0.0360] | 0.0024 |
| bm26_lexical_v2 | rerank | 0.3810 | 0.3809 | 0.6454 | +0.0237 [+0.0190, +0.0285] | 0.0024 |
| ridge_lexical_v2 | rerank | 0.3804 | 0.3803 | 0.6581 | +0.0231 [+0.0171, +0.0293] | 0.0024 |
| pairwise_logistic_lexical_v2 | rerank | 0.3800 | 0.3810 | 0.6489 | +0.0227 [+0.0185, +0.0273] | 0.0024 |
| lightgbm_regressor_microcross_v2 | rerank | 0.3752 | 0.3688 | 0.6655 | +0.0179 [+0.0106, +0.0255] | 0.0024 |
| L2: (B+F)/2 + E + P | rerank | 0.3745 | 0.3770 | 0.6341 | +0.0172 [+0.0134, +0.0211] | 0.0024 |
| lightgbm_lambdarank_nanohybrid_v2 | rerank | 0.3740 | 0.3686 | 0.6670 | +0.0167 [+0.0103, +0.0231] | 0.0024 |
| L0: B + E | rerank | 0.3732 | 0.3744 | 0.6373 | +0.0159 [+0.0120, +0.0198] | 0.0024 |
| L1: (B+F)/2 + E | rerank | 0.3725 | 0.3740 | 0.6375 | +0.0152 [+0.0112, +0.0193] | 0.0024 |
| L3: (1-g)(B+F)/2 + gQ + E + P | rerank | 0.3718 | 0.3738 | 0.6334 | +0.0145 [+0.0109, +0.0183] | 0.0024 |
| bm26_pos2_v2 | retrieval | 0.3670 | 0.3692 | 0.6273 | +0.0097 [+0.0070, +0.0126] | 0.0024 |
| bm25f | retrieval | 0.3637 | 0.3648 | 0.6234 | +0.0064 [+0.0035, +0.0094] | 0.0024 |
| lightgbm_lambdarank_lexical_v2 | rerank | 0.3601 | 0.3594 | 0.6429 | +0.0028 [-0.0022, +0.0080] | 1.0000 |
| bm26_core_b_v2 | retrieval | 0.3578 | 0.3585 | 0.6210 | +0.0005 [-0.0013, +0.0022] | 1.0000 |
| bm26_hard_route_v2 | retrieval | 0.3573 | 0.3577 | 0.6224 | +0.0000 [-0.0019, +0.0020] | 1.0000 |
| bm25 | retrieval | 0.3573 | 0.3583 | 0.6208 | - | - |
| bm26_core_a_v2 | retrieval | 0.3573 | 0.3576 | 0.6225 | -0.0000 [-0.0020, +0.0019] | 1.0000 |
| lightgbm_regressor_nanohybrid_v2 | rerank | 0.3388 | 0.3320 | 0.6628 | -0.0185 [-0.0264, -0.0105] | 0.0024 |
| lightgbm_regressor_lexical_v2 | rerank | 0.3174 | 0.3128 | 0.6431 | -0.0399 [-0.0471, -0.0326] | 0.0024 |

## Combined-9 macro average

scifact, trec-covid, arguana, scidocs, cqadupstack-programmers, cqadupstack-physics, cqadupstack-stats, cqadupstack-english, cqadupstack-gaming. Candidate oracle NDCG@10: BM25@50 0.6581, BM25@100 0.7058, union 0.7606.

| System | Stage | NDCG@10 | MRR@10 | Recall@100 | Delta [95% CI] | p (Holm) |
|---|---|---:|---:|---:|---|---:|
| pairwise_logistic_nanohybrid_v2 | rerank | 0.4478 | 0.4697 | 0.6370 | +0.0553 [+0.0488, +0.0618] | 0.0024 |
| pairwise_logistic_microcross_v2 | rerank | 0.4427 | 0.4646 | 0.6379 | +0.0503 [+0.0434, +0.0573] | 0.0024 |
| bm26_nanohybrid_v2 | rerank | 0.4405 | 0.4625 | 0.6370 | +0.0480 [+0.0411, +0.0551] | 0.0024 |
| ridge_nanohybrid_v2 | rerank | 0.4316 | 0.4565 | 0.6363 | +0.0391 [+0.0313, +0.0469] | 0.0024 |
| bm26_microcross_v2 | rerank | 0.4302 | 0.4539 | 0.6363 | +0.0377 [+0.0299, +0.0457] | 0.0024 |
| ridge_microcross_v2 | rerank | 0.4244 | 0.4521 | 0.6339 | +0.0319 [+0.0243, +0.0396] | 0.0024 |
| lightgbm_lambdarank_microcross_v2 | rerank | 0.4177 | 0.4449 | 0.6357 | +0.0252 [+0.0179, +0.0325] | 0.0024 |
| L2: (B+F)/2 + E + P | rerank | 0.4130 | 0.4428 | 0.6046 | +0.0205 [+0.0148, +0.0259] | 0.0024 |
| L3: (1-g)(B+F)/2 + gQ + E + P | rerank | 0.4129 | 0.4389 | 0.6061 | +0.0204 [+0.0150, +0.0257] | 0.0024 |
| lightgbm_lambdarank_nanohybrid_v2 | rerank | 0.4123 | 0.4349 | 0.6354 | +0.0198 [+0.0130, +0.0266] | 0.0024 |
| L1: (B+F)/2 + E | rerank | 0.4105 | 0.4418 | 0.6077 | +0.0181 [+0.0126, +0.0235] | 0.0024 |
| bm26_lexical_v2 | rerank | 0.4105 | 0.4388 | 0.6109 | +0.0180 [+0.0124, +0.0239] | 0.0024 |
| L0: B + E | rerank | 0.4086 | 0.4386 | 0.6076 | +0.0161 [+0.0105, +0.0218] | 0.0024 |
| lightgbm_regressor_microcross_v2 | rerank | 0.4049 | 0.4281 | 0.6327 | +0.0124 [+0.0039, +0.0209] | 0.0324 |
| pairwise_logistic_lexical_v2 | rerank | 0.4032 | 0.4343 | 0.6134 | +0.0107 [+0.0051, +0.0165] | 0.0042 |
| bm25f | retrieval | 0.4023 | 0.4279 | 0.5911 | +0.0098 [+0.0064, +0.0134] | 0.0024 |
| bm26_pos2_v2 | retrieval | 0.4002 | 0.4279 | 0.5928 | +0.0078 [+0.0046, +0.0109] | 0.0024 |
| ridge_lexical_v2 | rerank | 0.3963 | 0.4249 | 0.6242 | +0.0039 [-0.0039, +0.0114] | 0.9221 |
| lightgbm_lambdarank_lexical_v2 | rerank | 0.3957 | 0.4183 | 0.6129 | +0.0032 [-0.0027, +0.0093] | 0.9221 |
| bm26_core_b_v2 | retrieval | 0.3929 | 0.4174 | 0.5930 | +0.0004 [-0.0016, +0.0023] | 0.9221 |
| bm25 | retrieval | 0.3925 | 0.4173 | 0.5901 | - | - |
| bm26_hard_route_v2 | retrieval | 0.3905 | 0.4157 | 0.5939 | -0.0020 [-0.0048, +0.0006] | 0.8851 |
| bm26_core_a_v2 | retrieval | 0.3892 | 0.4163 | 0.5896 | -0.0033 [-0.0054, -0.0011] | 0.0470 |
| lightgbm_regressor_nanohybrid_v2 | rerank | 0.3769 | 0.3970 | 0.6317 | -0.0155 [-0.0236, -0.0076] | 0.0024 |
| lightgbm_regressor_lexical_v2 | rerank | 0.3649 | 0.3881 | 0.6138 | -0.0276 [-0.0355, -0.0195] | 0.0024 |

## NDCG@10 by dataset

| System | scifact | trec-covid | arguana | scidocs | cqadupstack-programmers | cqadupstack-physics | cqadupstack-stats | cqadupstack-english | cqadupstack-gaming |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| queries | 300 | 50 | 1406 | 1000 | 876 | 1039 | 652 | 1570 | 1595 |
| oracle BM25@50 | 0.8755 | 0.9332 | 0.8905 | 0.3764 | 0.5262 | 0.5716 | 0.4997 | 0.5292 | 0.7206 |
| oracle union | 0.9645 | 0.9750 | 0.9687 | 0.4888 | 0.6637 | 0.7177 | 0.6059 | 0.6434 | 0.8175 |
| union size | 128.6 | 139.5 | 123.2 | 125.2 | 130.7 | 126.4 | 130.5 | 131.6 | 126.1 |
| bm25 | 0.6637 | 0.5748 | 0.4200 | 0.1524 | 0.2923 | 0.3220 | 0.2868 | 0.3468 | 0.4735 |
| bm25f | 0.6702 | 0.6170 | 0.4199 | 0.1573* | 0.3015 | 0.3274 | 0.2957 | 0.3516 | 0.4802 |
| bm26_core_a_v2 | 0.6671 | 0.5328* | 0.4338* | 0.1519 | 0.2883 | 0.3242 | 0.2884 | 0.3433 | 0.4732 |
| bm26_core_b_v2 | 0.6650 | 0.5425* | 0.4543* | 0.1523 | 0.2906 | 0.3230 | 0.2881 | 0.3454 | 0.4747 |
| bm26_hard_route_v2 | 0.6678 | 0.5219* | 0.4552* | 0.1519 | 0.2883 | 0.3245 | 0.2884 | 0.3433 | 0.4731 |
| bm26_pos2_v2 | 0.6681 | 0.5710 | 0.4355* | 0.1560 | 0.3034 | 0.3285 | 0.3006* | 0.3545* | 0.4845* |
| L0: B + E | 0.6644 | 0.5938 | 0.4504* | 0.1602* | 0.3158* | 0.3392* | 0.3099* | 0.3561 | 0.4875* |
| L1: (B+F)/2 + E | 0.6654 | 0.6147 | 0.4491* | 0.1597 | 0.3160* | 0.3388* | 0.3089* | 0.3562 | 0.4860 |
| L2: (B+F)/2 + E + P | 0.6646 | 0.6229 | 0.4564* | 0.1605* | 0.3145* | 0.3395* | 0.3098* | 0.3605* | 0.4881* |
| L3: (1-g)(B+F)/2 + gQ + E + P | 0.6640 | 0.6321 | 0.4591* | 0.1608* | 0.3130* | 0.3371* | 0.3038 | 0.3602* | 0.4861* |
| bm26_lexical_v2 | 0.6851 | 0.6337 | 0.3778* | 0.1557 | 0.3181* | 0.3499* | 0.3065 | 0.3627* | 0.5048* |
| bm26_nanohybrid_v2 | 0.7241* | 0.6999* | 0.4694* | 0.1646* | 0.3309* | 0.3708* | 0.3039 | 0.3799* | 0.5207* |
| bm26_microcross_v2 | 0.7008 | 0.6972* | 0.4024 | 0.1618 | 0.3356* | 0.3777* | 0.3038 | 0.3727* | 0.5200* |
| ridge_lexical_v2 | 0.6522 | 0.6209 | 0.3171* | 0.1431 | 0.3123 | 0.3490* | 0.3067 | 0.3652* | 0.5008* |
| pairwise_logistic_lexical_v2 | 0.6803 | 0.6634* | 0.2926* | 0.1562 | 0.3163* | 0.3472* | 0.3047 | 0.3644* | 0.5038* |
| lightgbm_regressor_lexical_v2 | 0.6158 | 0.5746 | 0.4197 | 0.1202* | 0.2839 | 0.2848* | 0.2544* | 0.2991* | 0.4314* |
| lightgbm_lambdarank_lexical_v2 | 0.6642 | 0.6062 | 0.3960* | 0.1484 | 0.3058 | 0.3262 | 0.2870 | 0.3461 | 0.4812 |
| ridge_nanohybrid_v2 | 0.7148 | 0.6513 | 0.4854* | 0.1588 | 0.3315* | 0.3595* | 0.3052 | 0.3712* | 0.5062* |
| pairwise_logistic_nanohybrid_v2 | 0.7346* | 0.7165* | 0.4739* | 0.1659* | 0.3300* | 0.3753* | 0.3130 | 0.3895* | 0.5317* |
| lightgbm_regressor_nanohybrid_v2 | 0.6507 | 0.6095 | 0.3598* | 0.1308* | 0.2865 | 0.3111 | 0.2741 | 0.3179* | 0.4521 |
| lightgbm_lambdarank_nanohybrid_v2 | 0.6976 | 0.6519 | 0.3932 | 0.1592 | 0.3126 | 0.3444 | 0.2896 | 0.3580 | 0.5038* |
| ridge_microcross_v2 | 0.6861 | 0.7218* | 0.3562* | 0.1562 | 0.3310* | 0.3757* | 0.3085 | 0.3647 | 0.5193* |
| pairwise_logistic_microcross_v2 | 0.7228* | 0.7315* | 0.4003 | 0.1657* | 0.3435* | 0.3845* | 0.3147* | 0.3902* | 0.5316* |
| lightgbm_regressor_microcross_v2 | 0.6789 | 0.6632 | 0.3265* | 0.1511 | 0.3232* | 0.3624* | 0.2993 | 0.3414 | 0.4978* |
| lightgbm_lambdarank_microcross_v2 | 0.7062 | 0.6715 | 0.3480* | 0.1602 | 0.3309* | 0.3659* | 0.3039 | 0.3645 | 0.5081* |

`*`: differs from BM25, Holm-adjusted p < 0.05 over all dataset-system pairs.

## Latency

Mean wall-clock milliseconds per query of this Python implementation. Feature rows cover all candidates of a query; `static_features` includes tokenizing each document the first time it is a candidate. The micro cross-encoder uses the default device of Sentence Transformers, which may be a GPU; everything else runs on the CPU.

| Step | ms/query |
|---|---:|
| bm25 | 0.82 |
| bm25f | 1.17 |
| bm26_core_a_v2 | 1.11 |
| bm26_core_b_v2 | 1.51 |
| bm26_hard_route_v2 | 1.01 |
| bm26_pos2_v2 | 1.10 |
| static_retrieval | 1.71 |
| lexical_features | 2.04 |
| static_features | 11.36 |
| micro_scoring | 77.16 |

- `bm26_lexical_v2` arithmetic: 0.8 ns per candidate
- `bm26_nanohybrid_v2` arithmetic: 5.4 ns per candidate
- `bm26_microcross_v2` arithmetic: 2.5 ns per candidate
