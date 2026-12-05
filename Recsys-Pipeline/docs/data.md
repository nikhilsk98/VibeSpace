# Recsys datasets (step 5.1)

Built by `python -m vibespace_recsys prepare-data` (DVC stage `prepare_data` in `Recsys-Pipeline/dvc.yaml`),
pushed to the team DVC remote `gs://vibespace-dvc-nsk`. Fixed seed 42; a rerun on the same inputs writes
byte-identical files (tested).

## Inputs (read only, never changed)

| Input | Where | Notes |
|---|---|---|
| MovieLens 25M ratings | `Data-Pipeline/data/raw/movielens/ml-25m/ratings.csv` | DVC output `data/raw/movielens` |
| Catalog | `catalog: genome` → `data/processed/movies_clean.parquet` ∩ plot embeddings; `catalog: full` → C1 `data/processed/catalog_full/` | config switch |
| Movie DNA | `dna_source: labels` → `movie_dna_labels.parquet`; `dna_source: catalog` → C2 catalog DNA parquet (`paths.catalog_dna_file`) | config switch |
| Plot embeddings | `plot_embeddings.npy` + `plot_embeddings_index.parquet` (384-d, `all-MiniLM-L6-v2`) | rows referenced, not copied |

The four genome-stage files are checked against `Data-Pipeline/dvc.lock` on every run; the result is
recorded in `data_summary.json` (`inputs.genome_inputs_match_dvc_lock`).

## Rules

* Like = rating ≥ 4.0 (`label` 1), dislike = rating ≤ 2.5 (`label` −1), otherwise neutral (`label` 0).
* Only ratings of catalog movies that have a plot embedding are kept.
* Users with ≥ 20 likes are eligible; 30,000 of them are sampled with seed 42 (`data.sample_users`).
* **Temporal split per user**, ordered by (timestamp, movieId): the last 10% of the user's interactions
  (at least 2) → test, the previous 10% (at least 2) → validation, the rest → train.
* Checks (the run stops on failure): no (user, movie) pair in two splits; for every user the first
  validation timestamp is ≥ the last train timestamp and the first test timestamp is ≥ the last validation
  timestamp. MovieLens timestamps have one-second resolution, so equal timestamps at a boundary can occur
  (5,574 of 60,000 boundaries on the real data); they are ordered by movieId.
* `split_hash` = SHA-256 of the sorted (split, userId, movieId) assignment; it is stored in every model card
  and bundle.

## Real dataset (genome catalog, labels)

| Item | Value |
|---|---|
| Ratings in MovieLens 25M | 25,000,095 |
| Ratings on catalog movies | 24,624,290 |
| Eligible users (≥ 20 likes) | 124,265 |
| Sampled users | 30,000 |
| Catalog movies | 13,666 (all with Tag Genome DNA labels and plot embeddings) |
| Interactions train / val / test | 4,550,753 / 568,798 / 568,798 |
| Likes train / val / test | 2,336,039 / 266,074 / 269,836 |
| Dislikes train / val / test | 775,343 / 108,257 / 107,839 |
| History groups (train size terciles) | light 10,075 · medium 9,937 · heavy 9,988 |
| Language groups (≥ 20% non-English likes) | english 28,164 · international 1,836 |
| Ranker user split | ranker_train 24,035 · ranker_val 5,965 |
| Split hash | `b2c72a1124a2b4da3b9694e0239a636a81df4b9d0a359b0b1be73e3629881970` |

## Output schemas (`Recsys-Pipeline/data/`)

### `interactions_{train,val,test}.parquet`

| Column | Type | Meaning |
|---|---|---|
| `userId` | int64 | MovieLens user id |
| `movieId` | int64 | MovieLens movie id (catalog movie) |
| `rating` | float32 | 0.5–5.0 |
| `timestamp` | int64 | Unix seconds |
| `label` | int8 | 1 like, −1 dislike, 0 neutral |

Rows are sorted by (userId, timestamp, movieId).

### `users.parquet`

| Column | Type | Meaning |
|---|---|---|
| `userId` | int64 | |
| `n_interactions`, `n_likes`, `n_dislikes` | int | over all three splits |
| `n_train`, `n_val`, `n_test` | int | interactions per split |
| `first_timestamp`, `last_timestamp` | int64 | |
| `history_group` | str | `light` / `medium` / `heavy` by train-size terciles |
| `preferred_language` | str | most frequent language among train likes |
| `non_english_like_share` | float | share of train likes that are not English |
| `language_group` | str | `international` when `non_english_like_share` ≥ 0.2, else `english` |
| `ranker_split` | str | `ranker_train` / `ranker_val` (20% of users, seed 42) |

### `movies_features.parquet`

| Column | Type | Meaning |
|---|---|---|
| `movieId` | int64 | |
| `dna_energy` … `dna_inspiration` | float64 | 12 Movie DNA scores in [0, 1] (labels or C2 DNA; 0.5 when missing) |
| `plot_row` | int64 | row of the movie in the catalog's `plot_embeddings.npy` |
| `genres` | list[str] | canonical genres |
| `language` | str | ISO 639-1 code or `unknown` |
| `year`, `runtime` | float64 | NaN when unknown |
| `popularity`, `log_popularity` | float64 | TMDB popularity and `log1p` of it |
| `vote_average`, `vote_count` | float64 | TMDB |
| `has_dna_labels` | bool | True when the DNA comes from Tag Genome labels |

### `data_summary.json` (Git, DVC metric)

Counts above, split checks, split hash, settings, seed and input versions (`ratings_dvc_md5`, the four
genome-stage MD5s, `data_version_id`). It holds no timestamps, so `dvc status` stays clean on reruns.


## App feedback

The deployed app stores every swipe of a signed-in user (`swipes`) and every "seen it" answer
(`seen_ratings`) in Cloud SQL. `Deployment/scripts/export_swipes.py` turns them into MovieLens-format rows,
daily, through `.github/workflows/refresh-providers.yml`:

| app signal | rating | label |
|---|---|---|
| super like | 5.0 | like |
| like, seen "Loved it" | 4.5 | like |
| pass, seen "Not for me" | 1.0 | dislike |

* **Anonymised:** `userId = 1,000,000,000 + sha256(salt:uid) mod 10^9` (stable, fits int32, never a MovieLens
  id); no uid, email or name leaves the database. Test accounts (`smoke-`, `loadtest-`) are dropped.
* **One row per (user, movie):** the latest signal wins; a "seen" answer wins over a swipe.
* **Versioned:** `app_ratings.csv` + `manifest.json` (counts, sha256) in the object-versioned registry bucket
  under `feedback/app_swipes/`, plus a dated copy under `daily/YYYY-MM-DD/`.
* **Training:** when the manifest reports ≥ 2,000 swipes, `recsys-train.yml` checks the sha256, appends the rows
  to `ratings.csv` and points `paths.ratings_file` at the combined file (`VIBESPACE_RECSYS_OVERRIDES`).
  Data prep treats app users like MovieLens users (same like threshold, temporal split); `select_users` always
  keeps eligible app users when it samples. The candidates go through the unchanged gates and are promoted only
  if they beat the champions. Below the threshold, runs train on MovieLens only, and the weekly schedule skips.
