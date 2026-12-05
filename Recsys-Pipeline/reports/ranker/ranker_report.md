# LightGBM LambdaRank ranker: results

Best iteration 129 · split hash `b2c72a1124a2b4da`

| Query set | Queries | With a relevant candidate | Rows | Positive rows |
|---|---|---|---|---|
| train | 24,035 | 20,436 | 2,403,500 | 76,799 |
| val | 5,965 | 5,081 | 596,500 | 19,073 |
| test | 30,000 | 24,846 | 3,000,000 | 88,901 |

| Order | Split | NDCG@10 | MAP@10 | Recall@10 |
|---|---|---|---|---|
| ranker | val | 0.1724 | 0.1051 | 0.2435 |
| two_tower | val | 0.1546 | 0.0920 | 0.2245 |
| popularity | val | 0.1014 | 0.0576 | 0.1483 |
| ranker | test | 0.1679 | 0.1017 | 0.2392 |
| two_tower | test | 0.1430 | 0.0852 | 0.2078 |
| popularity | test | 0.1044 | 0.0603 | 0.1521 |

**Gate (validation):** NDCG@10 0.1724 = 1.115 x two-tower order (pass, needs >= 1.05).

Metrics are computed on queries with at least one relevant candidate (graded labels 2 / 1 / 0).

## Top features

| Feature | Gain share | | Feature | Mean abs SHAP |
|---|---|---|---|---|
| two_tower_rank | 0.334 | | two_tower_rank | 0.1925 |
| two_tower_score | 0.108 | | dna_dist_target | 0.0734 |
| movie_age | 0.085 | | movie_age | 0.0697 |
| dna_dist_target | 0.074 | | vote_average | 0.0669 |
| vote_average | 0.071 | | log_popularity | 0.0590 |
| log_popularity | 0.071 | | genre_overlap | 0.0381 |
| user_history_len | 0.045 | | user_history_len | 0.0348 |
| genre_overlap | 0.035 | | two_tower_score | 0.0336 |
