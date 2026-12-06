# Ranker v2.1: app-like mood targets, serving-time features, mood-session evaluation

v2.1 Part B, third prompt. The goal was to train Model 3, the LightGBM LambdaRank ranker, on the inputs the app
actually sends, to add serving-time features, and to measure the result in simulated app sessions. The
comparison uses the same prepared split (`b2c72a1124a2…`), the two-tower champion `v20261205-072351-da68598`
for candidates, and the ranker champion `v20261205-181122-d85759e`. Owner: VibeSpace team.

Results: [`reports/v21/ranker/results.md`](../reports/v21/ranker/results.md) (also `results.csv`,
`models.json`, `decision.json`, `feature_skew.csv`). Mood sessions:
[`reports/v21/ranker/mood_eval.md`](../reports/v21/ranker/mood_eval.md). Code: `app_sessions.py`, `signals.py`,
`mood_eval.py`, `ranker_v21.py`, and serving changes in `serving.py`.

```bash
.venv/bin/python -m vibespace_recsys.experiments_v21 ranker \
  --two-tower-dir <two-tower champion>/model --champion-dir <ranker champion bundle>   # about 7 minutes
```

## Outcome

**Not adopted.** On app sessions, the candidate is clearly better at ranking than the champion:

- NDCG@10 relative to the two-tower order rises from 0.990 to **1.132** on validation and from 1.012 to
  **1.199** on test.
- Long-tail and non-English exposure go up.

It fails the bias gate, however. On app-like queries, heavy-history users get NDCG@10 0.107 against 0.168 for
light-history users, a ratio of 0.637 below the 0.8 gate. The champion is worse on the same queries (0.504),
but the rule requires the candidate to pass. Weighting training queries by history group did not close the
gap.

As a result:

- `configs/recsys_config.yaml` keeps `ranker.feature_set: legacy` and `ranker.training_queries: history`.
- CI retrains the v2 recipe, and nothing was pushed to the registry.
- The candidate bundle exists only locally (`artifacts/v21/ranker/app_full`).

Champions are promoted by CI after merge.

## 1. App-like training queries (`app_sessions.py`)

The v2 ranker trained on queries whose target was the mean DNA of the user's last 5 likes, with uniform
weights, a long MovieLens history and no session vector. The app (`app/api/service.py`) sends something else:

- the **resolved UI mood target and weights**: 1–3 moods of `Deployment/configs/mood_mapping_ui.yaml`
  averaged, optionally clipped by a feeling;
- a **session vector**: the target replayed through the swipes with the app rates (like 0.3, skip 0.15);
- the session's own likes and passes;
- the stored profile for signed-in users, or the mood target for everyone else.

`AppSessionSampler` builds the same inputs for each MovieLens user:

- **Session:** the last 5–20 likes and 0–5 dislikes of the training history. Two-tower candidates are
  retrieved from that session, as in the app.
- **Moods:** 1–3 moods, drawn with probability ∝ exp(−distance(mood target, recent likes)/0.05), because
  people pick moods they then like.
- **Feeling:** added with probability 0.5.
- **Profile:** for half of the users, the long-run mean liked DNA (signed in); for the rest, the mood target.

The draws are seeded per user, so every compared model sees identical sessions. Labels are unchanged: the
held-out ratings (≥ 4.5 → 2, ≥ 4.0 → 1). Settings live in `ranker.app_sessions`. The mood resolution and the
session update mirror `AppMoods.resolve` and `session_math.update_session`, and the tests check them with
hand-computed values.

## 2. Serving-time features (contract D3)

Five columns were appended to `FEATURE_COLUMNS`. The old 25 columns are `LEGACY_FEATURE_COLUMNS`, an
unchanged prefix:

| Feature | Source (catalog column) | Safe default |
|---|---|---|
| `dna_dist_session` | weighted distance to `UserState.session_dna` (the app's session vector) | the target |
| `complexity_kw_score` | D1 `movie_signals.parquet` | NaN (missing for LightGBM) |
| `mindbend_flag` | D1 `movie_signals.parquet` | False |
| `has_playable_trailer` | `has_playable_trailer`, else `trailer_key` (+ `trailer_embeddable`) | NaN |
| `provider_tier` | best D1 tier among stream offers: major 3, free with ads 2, library 1, other or none 0 | NaN |

**Training side (`signals.py`).** The D1 file is used first. If it is missing, the D1 formula is computed
from the TMDB keywords:

- keyword sources: the full lists in C1 `movies_catalog.parquet`, else `movie_details.parquet`, which caps
  them at 20;
- keyword list: `complexity_keywords.yaml`;
- check: on the 13,666 genome movies the fallback is identical to the D1 file (0 differences).

Provider ids are canonicalised with the app's own `ProviderCatalog` (loaded from
`Deployment/app/api/providers.py`, as Data-Pipeline does) and mapped with `provider_tiers.yaml`. The ranker
bundle's `catalog.parquet` now carries the four signal columns.

**Serving side (backward compatible):**

- `Ranker` loads both rankers trained on `FEATURE_COLUMNS` and pre-v2.1 rankers, and scores each on its own
  columns.
- `RankerCatalog.from_frame` accepts the backend's snapshot (`movie_id`, DNA under the bare dimension names,
  `popularity`, `dna_source`, `trailer_key`, the D1 columns).
- Plot embeddings may come from the ranker bundle's catalog (`plot_source`). Without them,
  `plot_sim_profile` is NaN rather than 0.

**Backend bug found and fixed.** With `RANKER=lightgbm`, `Deployment/app/v2/recommend/rankers.py` passed the
bare snapshot to `build_ranker_features`. That call raised (missing `dna_*` columns, no plot embeddings), so
every request quietly fell back to the score ranker; the Deployment test only used a fake module. Now:

- the plug-in builds a `RankerCatalog` once per snapshot version, with the bundle's plot embeddings;
- `Deployment/tests/v2/test_recsys_ranker_real.py` runs the real serving module against a real LightGBM
  bundle.

## 3. Results (`reports/v21/ranker/results.md`)

Variants:

- `app_legacy`: app queries with the v2 features;
- `history_full`: v2 queries with the v2.1 features;
- `app_full`: both changes; this is the candidate;
- `app_full_rw`: the candidate with training queries weighted share(history group)^−1.

| Model | app val NDCG@10 | app val ratio | app test ratio | v2-query val NDCG@10 | history / language ratio (app) | long-tail / non-English top-10 (app) |
|---|---|---|---|---|---|---|
| champion | 0.1116 | 0.990 | 1.012 | 0.1741 | 0.504 / 0.852 | 0.016 / 0.035 |
| v2 recipe retrained | 0.1158 | 1.028 | 1.017 | 0.1777 | 0.506 / 0.904 | 0.013 / 0.041 |
| app_legacy | 0.1181 | 1.048 | 1.124 | 0.1411 | 0.633 / 0.915 | 0.026 / 0.053 |
| history_full | 0.1149 | 1.020 | 1.018 | 0.1763 | 0.504 / 0.860 | 0.014 / 0.041 |
| **app_full** | **0.1276** | **1.132** | **1.199** | 0.1512 | 0.637 / 0.992 | 0.028 / 0.045 |
| app_full_rw | 0.1266 | 1.124 | 1.180 | 0.1551 | 0.644 / 0.830 | 0.028 / 0.045 |

What the table shows:

- **Training queries matter most.** The serving-time features help only together with app-like queries
  (`app_legacy` 1.048 → `app_full` 1.132). On v2 queries they change little (`history_full`).
- **The champion is miscalibrated for app sessions.** On app queries it ranks no better than the two-tower
  order it re-ranks (ratio 0.990), although it reached 1.143 on the v2 queries it was trained for. This is the
  train/serve skew the prompt set out to fix.
- **The candidate is worse on v2 queries** (0.151 against 0.174). That is the expected cost of training for
  the other distribution.
- **Bias gate.** Every model fails the light-vs-heavy ratio on app queries; the candidate improves it from
  0.504 to 0.637. An app session holds 5–20 recent likes, but a heavy MovieLens user's held-out future covers a
  far broader taste. The gap therefore comes largely from the query design rather than from the ranker, and
  query weighting does not remove it. The gate was not changed. Whether the bias gate should be judged on app
  queries, or as "no group worse than the champion", is a team decision; prompt 2 raised the same question.

### Feature skew (`feature_skew.csv`)

Feature skew is measured as the PSI of the training rows against simulated app sessions after 5 likes and
5 passes. The bins are the distinct quantiles of both samples, so discrete features get one bin per value.

| Feature group | before (v2 queries) | after (app queries) |
|---|---|---|
| user state (target / profile / session distances, plot similarity, genre overlap, …) | 0.935 | 0.897 |
| candidates (two-tower score and rank) | 1.252 | 1.247 |
| movie | 0.562 | 0.576 |

Per feature:

- **Large improvements:** the features the app-like targets were meant to fix improve the most:
  `plot_sim_profile` 0.59 → 0.17, `genre_overlap` 1.27 → 0.79, `dna_dist_session` 2.01 → 1.73,
  `dna_dist_target` 1.23 → 1.17.
- **Mixed:** the per-dimension `dna_absdiff_*` features.
- **Two remaining skews:** they need their own fix and were left out of scope:
  - `user_history_len`: the simulated sessions all have 10 swipes;
  - `movie_age`: training measures it from the year of the user's last rating (often the 2000s), serving
    from the current year.
- **Candidate generation differs:** the app also adds DNA-neighbour candidates beyond the two-tower top 100.

## 4. Mood-session evaluator (`mood_eval.py`, non-blocking in CI)

The evaluator simulates one session per UI mood, both without a feeling and with each feeling:

1. Start as a new viewer, with target, session and profile all equal to the mood target.
2. Retrieve candidates: the 150 nearest movies by weighted DNA distance plus the two-tower top 100.
3. Show the model's top 10.
4. An intent-driven viewer likes the 5 cards that fit best (an intent genre of the mood first, then the
   closest DNA) and passes the other 5.
5. Re-rank and measure the top 20.

| After the swipes (mean over moods and feelings) | genre fit | diversity | playable trailers | major services | complexity kw |
|---|---|---|---|---|---|
| two-tower order | 0.771 | 0.792 | 1.000 | 0.641 | 0.144 |
| champion | 0.929 | 0.795 | 0.993 | 0.685 | 0.222 |
| v2 recipe retrained | 0.906 | 0.800 | 0.997 | 0.693 | 0.242 |
| app_full | **0.952** | 0.797 | 0.998 | 0.664 | 0.206 |

Mean `complexity_kw_score` of the top 20:

- **Mind-blown:** champion 0.378 → app_full **0.482**;
- **Thoughtful:** champion 0.243 → app_full 0.196. The app's keyword boost still applies after the ranker.

In CI, `ci-run` writes this report for the new ranker against the champion it would replace, after the
bias check and **before** promotion; failures are only recorded (`mood_eval` in `state.json`). The
`recsys-train.yml` step "Mood-session report (non-blocking)" adds it to the job summary. To run it by hand:

```bash
python -m vibespace_recsys mood-eval --two-tower-dir <tt>/model --ranker-dir <ranker>/model \
  [--champion-dir <bundle> | --no-champion]
```

## 5. Other changes

- **SHAP plot:** `shap.summary_plot(..., rng=np.random.default_rng(seed))`. The plot used NumPy's global RNG,
  which raised a FutureWarning. A test now turns FutureWarning into an error around `explain`.
- **CI inputs:** `recsys-train.yml` also pulls `movie_signals.parquet` and `movie_details.parquet`, and runs when
  the keyword list, provider tiers or the app's mood file change.
- **mypy:** two errors from the prompt 2 push were fixed at the root cause (see the bug log in the PR).
