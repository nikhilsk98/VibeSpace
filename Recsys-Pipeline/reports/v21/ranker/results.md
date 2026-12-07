# Ranker v2.1: app-like mood targets + serving-time features

Split hash `b2c72a1124a2b4da` · two-tower candidates from `v20261205-072351-da68598` · champion ranker `v20261205-181122-d85759e` · signals: D1 movie_signals.parquet (movie_signals.parquet); trailers movie_details.parquet; tiers movie_details.parquet + app ProviderCatalog + provider_tiers.yaml.

`app` = app-like session queries (what serving sees), `history` = the v2 queries. Ratio = NDCG@10 / two-tower order on the same candidates (gate >= 1.05).

| Model | app val NDCG@10 | app val ratio | app test ratio | history val NDCG@10 | history val ratio | history / language ratio (app) | bias gate (app) | long-tail top-10 (app) | non-English top-10 (app) |
|---|---|---|---|---|---|---|---|---|---|
| champion | 0.1116 | 0.9905 | 1.0117 | 0.1741 | 1.1431 | 0.5039 / 0.8516 | FAIL | 0.0158 | 0.0350 |
| v2_retrained | 0.1158 | 1.0282 | 1.0165 | 0.1777 | 1.1668 | 0.5061 / 0.9042 | FAIL | 0.0133 | 0.0414 |
| app_legacy | 0.1181 | 1.0481 | 1.1239 | 0.1411 | 0.9266 | 0.6331 / 0.9151 | FAIL | 0.0258 | 0.0525 |
| history_full | 0.1149 | 1.0203 | 1.0179 | 0.1763 | 1.1574 | 0.5035 / 0.8601 | FAIL | 0.0135 | 0.0414 |
| app_full | 0.1276 | 1.1324 | 1.1989 | 0.1512 | 0.9925 | 0.6374 / 0.9922 | FAIL | 0.0282 | 0.0446 |
| app_full_rw | 0.1266 | 1.1240 | 1.1803 | 0.1551 | 1.0183 | 0.6444 / 0.8304 | FAIL | 0.0276 | 0.0454 |

## Decision

Candidate **app_full**: **not adopted** (app validation ratio 1.1324 vs champion 0.9905; ratio_improves pass, ratio_gate pass, bias_gate FAIL, long_tail_exposure pass, non_english_exposure pass).

## Feature skew (PSI of training rows vs simulated app sessions after 5 likes / 5 passes; < 0.1 small, > 0.25 large)

| Feature | before (v2 queries) | after (app queries) |
|---|---|---|
| two_tower_score | 1.111 | 1.099 |
| two_tower_rank | 1.394 | 1.394 |
| dna_dist_profile | 1.042 | 1.022 |
| dna_dist_target | 1.233 | 1.166 |
| dna_absdiff_energy | 0.088 | 0.169 |
| dna_absdiff_intensity | 0.183 | 0.236 |
| dna_absdiff_pace | 0.133 | 0.219 |
| dna_absdiff_humor | 0.052 | 0.090 |
| dna_absdiff_darkness | 0.296 | 0.363 |
| dna_absdiff_hopefulness | 0.578 | 0.468 |
| dna_absdiff_emotional_intensity | 0.290 | 0.205 |
| dna_absdiff_romance | 0.417 | 0.266 |
| dna_absdiff_suspense | 0.082 | 0.142 |
| dna_absdiff_complexity | 0.113 | 0.135 |
| dna_absdiff_realism | 0.169 | 0.214 |
| dna_absdiff_inspiration | 0.388 | 0.271 |
| plot_sim_profile | 0.590 | 0.169 |
| genre_overlap | 1.265 | 0.787 |
| language_match | 0.023 | 0.023 |
| year_gap | 0.227 | 0.297 |
| log_popularity | 0.394 | 0.453 |
| vote_average | 0.184 | 0.286 |
| movie_age | 3.606 | 3.466 |
| user_history_len | 9.526 | 9.970 |
| has_dna_labels | 0.000 | 0.000 |
| dna_dist_session | 2.008 | 1.731 |
| complexity_kw_score | 0.174 | 0.217 |
| mindbend_flag | 0.079 | 0.119 |
| has_playable_trailer | 0.043 | 0.042 |
| provider_tier | 0.016 | 0.022 |
| **mean** | **0.857** | **0.835** |

| Feature group | before | after |
|---|---|---|
| candidates | 1.252 | 1.247 |
| movie | 0.562 | 0.576 |
| user state | 0.935 | 0.897 |
