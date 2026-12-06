# VibeSpace data contract (C1, D1)

This document is the contract between the data pipeline (Part 1) and its consumers: the Movie DNA model
(Part 2), the ranking model (Part 3) and serving (Part 4). It lists every file they may read, its schema,
row counts and guarantees, how it is versioned and how to load it.

Owner: VibeSpace team, data pipeline. Change this contract only through integration (Part 5), with every
consumer informed. All paths are relative to `Data-Pipeline/`.

| # | File | Rows | Produced by (DVC stage) | Consumers |
|---|---|---|---|---|
| 1 | `data/processed/movies_clean.parquet` | 13,666 | `clean` | Part 2 |
| 2 | `data/processed/movie_dna_labels.parquet` | 13,816 | `build_dna_labels` | Part 2 |
| 3 | `data/processed/plot_embeddings.npy` | 13,666 × 384 | `encode_plots` | Part 2 |
| 4 | `data/processed/plot_embeddings_index.parquet` | 13,666 | `encode_plots` | Part 2 |
| 5 | `data/processed/catalog_full/movies_catalog.parquet` | 61,404 | `build_catalog_full` | Parts 2, 3, 4 |
| 6 | `data/processed/catalog_full/plot_embeddings.npy` | 61,306 × 384 | `encode_catalog_full` | Parts 2, 3, 4 |
| 7 | `data/processed/catalog_full/plot_embeddings_index.parquet` | 61,306 | `encode_catalog_full` | Parts 2, 3, 4 |
| 8 | `data/raw/movielens/ml-25m/ratings.csv` | 25,000,095 | `download_movielens` | Part 3 |
| 9 | `data/processed/catalog_full/movie_signals.parquet` | 61,404 | `build_movie_signals` | v2.1 Parts B, C (D1) |
| 10 | `configs/complexity_keywords.yaml` | 57 + 12 keywords | `movie_signals derive` (committed) | v2.1 Parts B, C (D1) |
| 11 | `configs/provider_tiers.yaml` | 242 providers | `provider_tiers sync` (committed), checked by `build_provider_tiers` | v2.1 Parts B, C (D1) |
| 12 | `data/processed/catalog_full/movie_details.parquet` (trailer fields) | 61,404 | `enrich_catalog_details` | v2.1 Parts B, C (D1) |

Files 1–4 are the **genome-stage model inputs**. They are frozen: their content and their `dvc.lock`
hashes do not change in Phase 4. Files 5–7 are the **full catalog**, built as separate outputs so that
files 1–4 are never rewritten. Files 9–12 are the **v2.1 data signals (contract D1)**, section 6; they are
new files or new values in existing columns, so nothing that reads files 1–8 changes.

---

## 1. Versioning

- Every file above is a DVC output declared in [`dvc.yaml`](../dvc.yaml). Its MD5 is recorded in
  [`dvc.lock`](../dvc.lock), which is committed to Git. A Git commit therefore pins one exact version of
  every file.
- The data is stored in the private DVC remote `gcs` (`gs://vibespace-dvc-nsk/dvc`). Access: see *Team
  setup* in the [README](../README.md#team-setup-access-to-the-data-no-pipeline-run-needed).
- Reruns from the caches are byte-identical (outputs use `persist: true` and unchanged content is never
  rewritten), so a rerun does not create a new version unless the data really changed.
- CI (`.github/workflows/data-ci.yml`) fails when `dvc.lock` is stale for any code or config dependency.
- Consumers should check the MD5 of what they load against `dvc.lock` (Part 2 already does this for
  files 1–4) and record the hash in their own run metadata.

Current hashes (`dvc.lock`, `md5` of the file bytes):

| File | MD5 | Size (bytes) |
|---|---|---|
| `movies_clean.parquet` | `2a2e7097ef7c8ba4f429349ca9067706` | 5,133,423 |
| `movie_dna_labels.parquet` | `ac419d82fd6f60128b46da2580dbfaf5` | 2,060,806 |
| `plot_embeddings.npy` | `67727ce8bdcf92620cb8cdffbb5bfb06` | 20,991,104 |
| `plot_embeddings_index.parquet` | `aab2f99eb838a4abe623af59a8ffb2d6` | 737,123 |
| `catalog_full/movies_catalog.parquet` | `6d697775e6b65e5d882ec0651ff59ab8` | 22,289,283 |
| `catalog_full/plot_embeddings.npy` | `c198d47dd67989d6d6834faa326f8941` | 94,166,144 |
| `catalog_full/plot_embeddings_index.parquet` | `a112cf736fac057729d041e348632b21` | 3,263,074 |
| `data/raw/movielens` (folder, includes `ratings.csv`) | `9d63a5be2c367eac7addf17a1d383ac6.dir` | 1,418,650,298 |
| `catalog_full/movie_signals.parquet` | `e95a537654849fa2bb4cb52ac947340e` | 428,154 |
| `catalog_full/movie_details.parquet` | `ab1814172d6be5032069ed557eb0666c` | 52,598,533 |

Download only what you need:

```bash
cd Data-Pipeline
.venv/bin/dvc pull clean build_dna_labels encode_plots                 # files 1-4
.venv/bin/dvc pull build_catalog_full encode_catalog_full              # files 5-7
.venv/bin/dvc pull data/raw/movielens/ml-25m/ratings.csv               # file 8 only (≈680 MB)
.venv/bin/dvc pull build_movie_signals \
    data/processed/catalog_full/movie_details.parquet                   # files 9 and 12 (9-11: YAML in Git)
```

---

## 2. Genome-stage model inputs (files 1–4, frozen)

### 2.1 `movies_clean.parquet`

13,666 Tag Genome movies that joined to TMDB and passed cleaning. One row per `movieId`, sorted by
`movieId`. The columns are the same as in `movies_catalog.parquet` (section 3.1) except `has_dna_labels`
and `trailer_key`. Here `popularity_bucket` is computed among these 13,666 movies.

### 2.2 `movie_dna_labels.parquet`

13,816 rows, one per Tag Genome movie (a superset of the 13,666 in `movies_clean`; join on `movieId`).

| Column | Type | Range / values |
|---|---|---|
| `movieId` | int64 | unique |
| `energy`, `intensity`, `pace`, `humor`, `darkness`, `hopefulness`, `emotional_intensity`, `romance`, `suspense`, `complexity`, `realism`, `inspiration` | float64 | percentile in [0, 1], no nulls |
| the same 12 names with suffix `_raw` | float64 | raw score before the percentile transform |
| `mapping_version` | string | `v1` (`configs/movie_dna_mapping_v1.yaml`) |

The labels are training targets only. The Tag Genome is never a model input.

### 2.3 `plot_embeddings.npy` and `plot_embeddings_index.parquet`

- `plot_embeddings.npy`: float32, shape (13,666, 384), every row L2-normalised. Encoder
  `sentence-transformers/all-MiniLM-L6-v2` (frozen, no fine-tuning), input = the TMDB overview.
- `plot_embeddings_index.parquet`: columns `row` (int64), `movieId` (int64), `text_sha1` (string),
  `encoder` (string). Row `i` of the index describes row `i` of the array (`row == i`), and `movieId` is
  unique.

---

## 3. Full catalog (files 5–7)

The genome movies plus the ≈48,600 MovieLens movies without Tag Genome data (TMDB stage `rest`), built with
the same join and cleaning rules as `movies_clean`.

Row counts of the current version:
- 62,423 MovieLens movies; 61,423 joined to TMDB (match rate 98.40%).
- Join quarantine: 107 with no TMDB id, 34 duplicate TMDB ids, 859 missing at TMDB. Cleaning quarantine:
  19 adult titles.
- **61,404 catalog movies**: 13,666 with `has_dna_labels = true` (exactly the movies of
  `movies_clean.parquet`) and 47,738 without.
- **61,306 embeddings**: every catalog movie except the 98 without an overview.

### 3.1 `catalog_full/movies_catalog.parquet`

One row per catalog movie, sorted by `movieId` (genome and rest movies are interleaved).

| Column | Type | Nulls | Range / values |
|---|---|---|---|
| `movieId` | int64 | 0 | unique, 1 – 209,171 (MovieLens id) |
| `tmdbId` | int64 | 0 | unique |
| `imdb_id` | string | 11 | `tt…` |
| `title` | string | 0 | TMDB title |
| `ml_title` | string | 0 | MovieLens title with year, e.g. `Toy Story (1995)` |
| `original_title` | string | 0 | |
| `year` | int64 | 12 | 1874 – 2026; TMDB year, MovieLens year when TMDB has none |
| `year_raw`, `ml_year`, `tmdb_year` | float64 | 12 / 358 / 15 | the year candidates used to build `year` |
| `release_date` | string | 15 | `YYYY-MM-DD` |
| `overview` | string | 98 | TMDB plot summary (input of the embeddings) |
| `runtime` | float64 | 0 | minutes, 0 – 803; 0 means unknown (`flag_missing_runtime`) |
| `language`, `original_language` | string | 0 | ISO 639-1 code or `unknown` |
| `language_group` | string | 0 | `english` 39,378 · `other_international` 20,370 · `hindi` 881 · `indian_regional` 670 · `unknown` 105 |
| `era` | string | 0 | `pre_1980` 16,900 · `1980_1999` 11,642 · `2000_plus` 32,850 · `unknown` 12 |
| `genres` | list<string> | 0 | canonical genres from a 20-genre snake_case vocabulary (`action` … `western`, incl. `science_fiction`, `tv_movie`, `film_noir`); empty list for 250 movies |
| `primary_genre` | string | 0 | first canonical genre, or `unknown` (250) |
| `ml_genres` | string | 0 | MovieLens genres, `|`-separated |
| `tmdb_genres`, `keywords`, `production_countries`, `spoken_languages` | list<string> | 0 | may be empty lists |
| `popularity` | float64 | 0 | TMDB popularity, ≥ 0 |
| `vote_average` | float64 | 0 | 0 – 10 |
| `vote_count` | float64 | 0 | ≥ 0 |
| `popularity_bucket` | string | 0 | `high` (top 20% by `vote_count`), `mid`, `low` (bottom 40%); **computed over the whole catalog** |
| `poster_path` | string | 608 | TMDB image path, e.g. `/abc.jpg`; prefix with `https://image.tmdb.org/t/p/w500` |
| `trailer_youtube_key` | string | 23,877 | YouTube video key of the trailer |
| `flag_missing_overview`, `flag_short_overview`, `flag_missing_runtime`, `flag_runtime_outlier`, `flag_invalid_year`, `flag_missing_year`, `flag_unknown_language`, `flag_year_mismatch` | bool | 0 | data-quality flags; flagged rows are kept |
| `has_dna_labels` | bool | 0 | true for the 13,666 genome movies |
| `trailer_key` | string | 23,877 | same value as `trailer_youtube_key` (C1 name); `https://www.youtube.com/watch?v=<key>` |

### 3.2 `catalog_full/plot_embeddings.npy` and `plot_embeddings_index.parquet`

- `plot_embeddings.npy`: float32, shape (61,306, 384), every row L2-normalised (|norm − 1| ≤ 2e-7), all
  values finite. Same frozen encoder as file 3.
- `plot_embeddings_index.parquet`: columns `row` (int64), `movieId` (int64), `encoder` (string,
  `sentence-transformers/all-MiniLM-L6-v2`), `text_sha1` (string, SHA-1 of the encoded text). Row `i`
  describes array row `i`; rows are sorted by `movieId`; every `movieId` is in `movies_catalog.parquet`.

### 3.3 Guarantees (checked on every run)

The step fails, and nothing is versioned, when one of these does not hold:

1. **Genome rows are identical.** The `has_dna_labels` rows of `movies_catalog.parquet` equal
   `movies_clean.parquet` in every column, value for value. The only exception is `popularity_bucket`,
   which is relative to the catalog it is computed on (the same movie can be `high` among genome movies
   and `mid` in the full catalog). Use `movies_clean.parquet` buckets when you need the genome-relative ones.
2. **Genome vectors are identical.** For each of the 13,666 genome movies, its row in
   `catalog_full/plot_embeddings.npy` is bit-identical to its row in `plot_embeddings.npy`
   (max absolute difference 0.0). Match the rows by `movieId`, not by position.
3. Array rows = index rows, index `row` is 0…n−1, `movieId` unique in both files.
4. Great Expectations suites `catalog_full_catalog`, `catalog_full_embeddings` and `catalog_full_contract`
   (`gx/expectations/`) pass: 88 of 88 expectations on the current version.
5. Anomaly checks report no critical and no warning anomaly (`data/metrics/catalog_full/anomalies.json`).

Statistics, drift against the genome catalog and slice counts are in
[`reports/catalog_full_report.md`](../reports/catalog_full_report.md) and `data/metrics/catalog_full/`.

---

## 4. Ratings (file 8)

`data/raw/movielens/ml-25m/ratings.csv` is the unmodified MovieLens 25M file (archive verified by MD5 on
download). Columns: `userId` (int), `movieId` (int), `rating` (float, 0.5 – 5.0 in steps of 0.5),
`timestamp` (int, Unix seconds). 25,000,095 rows, 162,541 users. It contains movies that are not in the
catalog (no TMDB match or quarantined); inner-join on `movieId` with `movies_catalog.parquet` to keep only
catalog movies (24,943,881 ratings remain). MovieLens license terms apply (no redistribution).

Note: context.md names this path `data/raw/ml-25m/ratings.csv`. The DVC output has always been
`data/raw/movielens/` and the file is at `data/raw/movielens/ml-25m/ratings.csv`.

---

## 5. Loading the files

```python
"""Load the C1 files (run from Data-Pipeline/ or set DATA to its data/ folder)."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DATA = Path("Data-Pipeline/data")
CATALOG = DATA / "processed" / "catalog_full"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_md5(path: Path, lock: Path = Path("Data-Pipeline/dvc.lock")) -> str:
    rel = path.relative_to(lock.parent).as_posix()
    for stage in yaml.safe_load(lock.read_text())["stages"].values():
        for out in stage.get("outs", []):
            if out["path"] == rel:
                return out["md5"]
    raise KeyError(rel)


# Full catalog (Parts 2, 3, 4)
catalog = pd.read_parquet(CATALOG / "movies_catalog.parquet")
vectors = np.load(CATALOG / "plot_embeddings.npy")                  # (61306, 384) float32
index = pd.read_parquet(CATALOG / "plot_embeddings_index.parquet")
assert len(index) == len(vectors) and (index["row"].to_numpy() == np.arange(len(index))).all()
for f in (CATALOG / "movies_catalog.parquet", CATALOG / "plot_embeddings.npy"):
    assert md5(f) == expected_md5(f), f"{f} does not match dvc.lock"

row_of = pd.Series(index["row"].to_numpy(), index=index["movieId"])  # movieId -> array row
vec = vectors[row_of[1]]                                             # vector of Toy Story (movieId 1)

# Movies the Movie DNA model must score (no labels) that have a plot vector
to_score = catalog.loc[~catalog["has_dna_labels"] & catalog["movieId"].isin(row_of.index), "movieId"]
X = vectors[row_of[to_score].to_numpy()]

# Genome-stage training data (Part 2, frozen)
movies = pd.read_parquet(DATA / "processed" / "movies_clean.parquet")
labels = pd.read_parquet(DATA / "processed" / "movie_dna_labels.parquet")
train = movies.merge(labels, on="movieId", how="inner")              # 13,666 rows

# Ratings (Part 3): read only the columns you need
ratings = pd.read_csv(
    DATA / "raw" / "movielens" / "ml-25m" / "ratings.csv",
    dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
)
ratings = ratings[ratings["movieId"].isin(catalog["movieId"])]
```

Load the arrays fully (`np.load`) or with `mmap_mode="r"` to save memory. Do not re-encode plots
yourself to fill gaps: a re-encode gives float differences (≈3e-7) and new hashes. Ask the data pipeline
for a new version instead.

---

## 6. v2.1 data signals (contract D1)

Produced by v2.1 Part A for Part B (model accuracy) and Part C (backend). All four are additive: no column of
files 1–8 changed and the genome-stage hashes above are unchanged.

### 6.1 `catalog_full/movie_signals.parquet` (file 9): complexity keyword signal

One row per catalog movie (61,404), sorted by `movieId`. Method and validation: [movie_signals.md](movie_signals.md).

| Column | Type | Nulls | Range / values |
|---|---|---|---|
| `movieId` | int64 | 0 | unique; same ids as `movies_catalog.parquet` |
| `complexity_kw_score` | float64 | 0 | 0 – 1; saturating keyword evidence plus a genre prior of at most 0.12 |
| `complexity_keywords` | list<string> | 0 | matched positive keywords, highest weight first; empty for 58,080 movies |
| `mindbend_flag` | bool | 0 | `complexity_kw_score >= 0.6` and at least 2 matched keywords; true for 735 |
| `signals_version` | string | 0 | `version` of `complexity_keywords.yaml` (`1.0`) |

Guarantees (GX suite `movie_signals`, stage gates): unique `movieId`, score in [0, 1], genre AUC ≥ 0.70
(0.969), curated-film accuracy ≥ 0.90 (96.7%). Movies without TMDB keywords get the genre prior only, so a
missing signal is a low score, never a null. Use it as an extra feature or a re-ranking signal; it does not
replace the Movie DNA `complexity` dimension.

### 6.2 `configs/complexity_keywords.yaml` (file 10)

`version`, `method` (derivation rule and parameters), `scoring` (constants of the score), `positive` and
`negative` (keyword → weight; 57 and 12 entries), and the curated film lists with their `movieId`s. Read it
only to explain a score (which keywords count, how much); compute scores from file 9.

### 6.3 `configs/provider_tiers.yaml` (file 11): provider tiers

`providers: {<canonical provider id>: {name, tier}}`, one entry per canonical provider (242).
`tier` is one of:

| Tier | Meaning | Providers |
|---|---|---|
| `major_subscription` | large paid streaming services (Netflix, Prime Video, Max, Hulu, Disney+, Apple TV+, Peacock, Paramount+, …) | 13 |
| `free_ad_supported` | free with ads (Tubi, Pluto TV, Plex, The Roku Channel, …) | 32 |
| `library` | free with a library card (Kanopy, Hoopla) | 2 |
| `other` | everything else: niche subscriptions, channel add-ons, rent/buy stores | 195 |

Ids are **canonical** ids as the app's `ProviderCatalog.canonical()` returns them
(`Deployment/app/api/providers.py` with `Deployment/configs/providers_us.yaml`): canonicalise TMDB's
`provider_id` first (e.g. "Netflix Standard with Ads" → Netflix), then look up the tier. The stage
`build_provider_tiers` fails when any canonical provider in `movie_details.parquet` has no tier, so every id
you meet in the current data is in the file. For an id that is not (new at TMDB after this version), use
`other`. Streamable share by tier (movies with at least one flatrate/free/ads provider of that tier): major
23.4%, free 33.0%, library 19.4%, other 35.6% (`reports/provider_tiers_report.md`).

### 6.4 `catalog_full/movie_details.parquet` (file 12): trailer fields

Same columns and dtypes as before; v2.1 changes only the values (more movies have a playable trailer).

| Column | Type | Nulls | Meaning |
|---|---|---|---|
| `trailer_candidates` | list<string> | 0 | YouTube keys of up to 8 TMDB videos (Trailer, Teaser, Clip, Featurette in English, no language or the original language), best first; empty when TMDB has none |
| `trailer_key` | string | 21,237 | first candidate that YouTube reports as embeddable; play it as `https://www.youtube.com/embed/<key>` |
| `trailer_embeddable` | boolean | 20,419 | true: `trailer_key` plays embedded; false: candidates exist but none is embeddable (818, `trailer_key` null); null: no candidate |

Coverage: **40,167 of 61,404 movies (65.4%) have a playable trailer**, up from 28,777 (46.9%); by vote count
200+ 97.2%, 20–199 73.3%, 1–19 37.5% (`reports/trailer_coverage_report.md`). Show the trailer only when
`trailer_embeddable` is true. `movies_catalog.parquet`'s `trailer_key` / `trailer_youtube_key` (C1) are
unchanged; prefer the details table for playback.

### 6.5 IMDb ratings (backend table, not a DVC file)

IMDb ratings are not in the DVC data. They live in the Cloud SQL table `omdb_ratings` (`imdb_id`,
`imdb_rating`, `imdb_votes`, `status` `ok` | `not_found`, `fetched_at`), joined to movies on
`movie_details.imdb_id`. Two daily GitHub Actions runs fill it (`refresh-providers.yml` 06:15 UTC and
`omdb-fill.yml` 18:40 UTC, 450 OMDb lookups each, most popular movies without an answer first, then the
oldest answers); the API fills the rest on the first details request. At 900 a day, the ~60,800 eligible movies
(IMDb id, poster, not adult) take about 68 days to fill once, and after that each rating is refreshed about
every 68 days. Each run's summary reports the coverage and the days left. A missing rating means "not fetched
yet", not "no rating".

### 6.6 Loading (Parts B and C)

```python
import pandas as pd
import yaml

CATALOG = "Data-Pipeline/data/processed/catalog_full"

# Part B: complexity signal as a feature (0.0 for a movie that is not in the file)
signals = pd.read_parquet(f"{CATALOG}/movie_signals.parquet")
features = catalog.merge(signals[["movieId", "complexity_kw_score", "mindbend_flag"]], on="movieId", how="left")
features["complexity_kw_score"] = features["complexity_kw_score"].fillna(0.0)
features["mindbend_flag"] = features["mindbend_flag"].fillna(False).astype(bool)

# Part C: provider tier of a TMDB provider (canonicalise first, as the app does)
tiers = {int(pid): e["tier"] for pid, e in
         yaml.safe_load(open("Data-Pipeline/configs/provider_tiers.yaml"))["providers"].items()}
def tier_of(provider: dict, kind: str, catalog_providers) -> str:  # catalog_providers: app ProviderCatalog
    service = catalog_providers.canonical(provider["provider_id"], provider["provider_name"],
                                          provider.get("logo_path"), kind)  # kind: flatrate, free, ads, rent, buy
    return tiers.get(service.id, "other")

# Part C: playable trailers only
details = pd.read_parquet(f"{CATALOG}/movie_details.parquet",
                          columns=["movieId", "trailer_key", "trailer_embeddable", "trailer_candidates"])
playable = details[details["trailer_embeddable"].fillna(False)]
embed_url = "https://www.youtube.com/embed/" + playable["trailer_key"]
```

Check the hashes against `dvc.lock` as in section 5 (`md5(f) == expected_md5(f)`).

---

## 7. Changing the contract

- Adding a column or a new file: allowed, with this document updated and consumers informed.
- Renaming or removing a column, changing a dtype, a value set or the encoder, or changing files 1–4: a
  contract change; it goes through integration (Part 5) with all owners.
- A new data version (new TMDB fetch, new MovieLens release) keeps the schema; its row counts and hashes
  are updated here and in `dvc.lock` in the same pull request.
