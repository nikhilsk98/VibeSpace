# Two-tower v2.1: results (same prepared split, same users)

Split hash `b2c72a1124a2b4da…`. Validation decides; test is reported.
Coverage@100 = share of catalog movies appearing in any top-100 list; popularity pct = mean
popularity percentile of the top-10 movies (1 = most popular); long-tail share = share of
top-10 slots taken by the bottom 80% of movies by popularity; group ratios = smaller / larger
mean validation NDCG@10 of light vs heavy and English vs international users (gate: >= 0.8).

| model | val_recall_at_50 | val_recall_at_100 | val_ndcg_at_10 | val_coverage_at_100 | val_mean_popularity_pct_top10 | test_recall_at_50 | test_recall_at_100 | test_ndcg_at_10 | test_coverage_at_100 | test_mean_popularity_pct_top10 | long_tail_top10_share | non_english_top10_share | history_group_ratio | language_group_ratio | bias_gate | gates | epochs | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| registry champion v20261205-072351-da68598 | 0.3247 | 0.4593 | 0.1082 | 0.6825 | 0.9626 | 0.2870 | 0.4143 | 0.0943 | 0.7020 | 0.9596 | 0.0246 | 0.0447 | 0.8043 | 0.8341 | pass |  |  |  |
| baseline | 0.3264 | 0.4632 | 0.1103 | 0.6762 | 0.9643 | 0.2908 | 0.4176 | 0.0958 | 0.7044 | 0.9617 | 0.0216 | 0.0536 | 0.7909 | 0.8035 | FAIL | pass | 22 | 59.3000 |
| tuned | 0.3732 | 0.5077 | 0.1358 | 0.7034 | 0.9534 | 0.3311 | 0.4620 | 0.1191 | 0.7192 | 0.9498 | 0.0376 | 0.0531 | 0.7157 | 0.7460 | FAIL | pass | 17 | 900.9000 |
| tuned_focus | 0.3632 | 0.4997 | 0.1290 | 0.7758 | 0.9503 | 0.3210 | 0.4538 | 0.1115 | 0.7928 | 0.9463 | 0.0452 | 0.0517 | 0.7557 | 0.7395 | FAIL | pass | 21 | 716.5000 |
| tuned_rw05 | 0.3646 | 0.4985 | 0.1304 | 0.6856 | 0.9516 | 0.3201 | 0.4516 | 0.1120 | 0.7006 | 0.9478 | 0.0375 | 0.0541 | 0.6828 | 0.6924 | FAIL | pass | 20 | 1074.9000 |
| users100k | 0.3463 | 0.4841 | 0.1205 | 0.5383 | 0.9644 | 0.3081 | 0.4383 | 0.1048 | 0.5585 | 0.9619 | 0.0185 | 0.0683 | 0.7831 | 0.7639 | FAIL | pass | 21 | 139.1000 |
| users100k_all | 0.3600 | 0.4950 | 0.1268 | 0.6120 | 0.9602 | 0.3192 | 0.4495 | 0.1095 | 0.6376 | 0.9571 | 0.0256 | 0.0568 | 0.7436 | 0.7577 | FAIL | pass | 14 | 270.7000 |
| users100k_all_rw1 | 0.3310 | 0.4632 | 0.1117 | 0.6035 | 0.9621 | 0.2958 | 0.4227 | 0.0990 | 0.6186 | 0.9590 | 0.0283 | 0.0744 | 0.7838 | 0.7112 | FAIL | pass | 26 | 496.9000 |
| users100k_hardneg8 | 0.3535 | 0.4909 | 0.1229 | 0.5112 | 0.9658 | 0.3118 | 0.4439 | 0.1064 | 0.5323 | 0.9633 | 0.0163 | 0.0534 | 0.7949 | 0.7638 | FAIL | pass | 25 | 361.4000 |
| users100k_recency20 | 0.3668 | 0.5026 | 0.1317 | 0.6008 | 0.9628 | 0.3248 | 0.4569 | 0.1155 | 0.6271 | 0.9599 | 0.0231 | 0.0574 | 0.7717 | 0.7496 | FAIL | pass | 30 | 191.5000 |
| users100k_recency20_rw1 | 0.3190 | 0.4515 | 0.1051 | 0.4879 | 0.9705 | 0.2877 | 0.4134 | 0.0944 | 0.5067 | 0.9681 | 0.0129 | 0.0939 | 0.8583 | 0.8691 | pass | pass | 13 | 81.9000 |
| users100k_wide | 0.3574 | 0.4956 | 0.1247 | 0.6684 | 0.9571 | 0.3166 | 0.4480 | 0.1069 | 0.6823 | 0.9537 | 0.0322 | 0.0612 | 0.7356 | 0.7543 | FAIL | pass | 33 | 247.1000 |

## Decision

Candidate **tuned**: **not adopted**; validation Recall@100 0.5077 vs champion 0.4593 (+0.0485); quality gates passed; bias gate FAILED
