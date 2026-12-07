# VibeSpace Recsys-Pipeline: two-tower retrieval + LightGBM LambdaRank ranker

Models 2 and 3 of VibeSpace (Phase 4, Part 3), owned by the VibeSpace team. Package `vibespace_recsys`.

* **Model 2, two-tower retrieval:** narrows the catalog to ~200 candidates per user or session. No user
  ids: the user tower reads the movies a person liked and skipped, so it works for a brand-new app user
  straight from their swipes.
* **Model 3, LightGBM LambdaRank ranker:** re-orders the candidates using DNA distances to the profile and
  the mood target, plot similarity, genre and language match, popularity and the two-tower score.
* **Serving package (contract C3):** `vibespace_recsys.serving` needs only numpy, pandas, lightgbm and
  onnxruntime (no PyTorch). The user tower is exported to ONNX.

No LLMs anywhere; the only pretrained model involved is the plot encoder `all-MiniLM-L6-v2`, whose
embeddings come from the data pipeline.

## Contents

1. [Results](#1-results)
2. [Setup](#2-setup)
3. [Running the pipeline](#3-running-the-pipeline)
4. [Serving example (contract C3)](#4-serving-example-contract-c3)
5. [How it works](#5-how-it-works)
6. [Registry, champions and rollback](#6-registry-champions-and-rollback)
7. [CI/CD](#7-cicd)
8. [Docker](#8-docker)
9. [MLflow](#9-mlflow)
10. [Testing](#10-testing)
11. [Configuration](#11-configuration)
12. [Folder structure](#12-folder-structure)
13. [Known limitations](#13-known-limitations)

## 1. Results

Measured on the real data (genome catalog, 13,666 movies; 30,000 users; split hash `b2c72a11…`), Apple
M4 laptop (two-tower trained on `mps` in 190 s, ranker on CPU in 77 s). Full reports:
[`reports/two_tower/`](reports/two_tower/two_tower_report.md), [`reports/ranker/`](reports/ranker/ranker_report.md),
[`reports/bias/`](reports/bias/bias_report.md), [`reports/tuning/`](reports/tuning/).

**Two-tower retrieval** (validation / test; history excluded from retrieval):

| Model | Recall@50 | Recall@100 | NDCG@10 | Coverage@100 |
|---|---|---|---|---|
| **Two-tower** | **0.327 / 0.290** | **0.462 / 0.416** | **0.110 / 0.095** | 0.661 / 0.680 |
| Popularity | 0.157 / 0.143 | 0.237 / 0.222 | 0.052 / 0.050 | 0.062 / 0.069 |
| DNA similarity | 0.010 / 0.010 | 0.022 / 0.022 | 0.002 / 0.002 | 0.526 / 0.515 |
| Plot similarity | 0.009 / 0.009 | 0.017 / 0.016 | 0.002 / 0.002 | 0.444 / 0.423 |

Gate: Recall@100 = **1.95 × popularity** (needs ≥ 1.2) and far above DNA similarity: **pass**. ONNX vs
PyTorch max difference 3.0e-7 on 1,000 users (≤ 1e-5).

**LambdaRank ranker** (same top-100 two-tower candidates; queries with a relevant candidate):

| Order | NDCG@10 val / test | MAP@10 val / test | Recall@10 val / test |
|---|---|---|---|
| **Ranker** | **0.172 / 0.168** | **0.105 / 0.102** | **0.244 / 0.239** |
| Two-tower order | 0.155 / 0.143 | 0.092 / 0.085 | 0.225 / 0.208 |
| Popularity order | 0.101 / 0.104 | 0.058 / 0.060 | 0.148 / 0.152 |

Gate: NDCG@10 = **1.115 × two-tower order** (needs ≥ 1.05): **pass**. Top features (gain and SHAP):
two-tower rank, DNA distance to the target, movie age, vote average, log popularity, genre overlap.

**Bias (validation, gate ratio ≥ 0.8):** two-tower light/heavy 0.824, english/international 0.811; ranker
0.889 and 0.887: **pass**, no mitigation needed. Exposure is popularity-heavy: long-tail movies (80% of the
catalog) take 1.8% (two-tower) and 1.2% (ranker) of top-10 slots; non-English films (17.1%) take 4.8% /
4.3%. See [`docs/bias.md`](docs/bias.md) for the popularity-penalty trade-off.

**Serving latency** (laptop, p95, `benchmark`; [`reports/serving_benchmark.json`](reports/serving_benchmark.json)):
`encode_user` 0.04 ms (target < 5), `top_k` over 62,000 movies 0.61 ms (< 20), features + score for 200
candidates 1.15 ms (< 30).

**Champions (contract C3):** two-tower `v20261205-040430-d961f28`, ranker `v20261205-040527-d961f28`
(first champions; published, pulled back and verified).

## 2. Setup

Python 3.11, macOS (Apple Silicon or Intel) or Linux. On macOS install `libomp` first
(`brew install libomp`). The data comes from the Data-Pipeline's DVC remote (needs
`gcloud auth application-default login` with an account that can read `gs://vibespace-dvc-nsk`).

```bash
# from the repository root
C=https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt
cd Data-Pipeline && python3.11 -m venv .venv && .venv/bin/pip install --upgrade pip \
  && .venv/bin/pip install "dvc[gs]==3.59.1" --constraint $C && cd ..

# recsys environment (separate venv; reuses the Model-Pipeline package for registry + tracking code)
cd Recsys-Pipeline
python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install --no-deps -e ../Model-Pipeline
.venv/bin/pip install --no-deps -e .

# tests (offline, synthetic fixtures; ~1 minute)
.venv/bin/python -m pytest -q
```

Data for real runs (either pull the prepared recsys datasets, or pull the inputs and rebuild them):

```bash
cd ..   # repository root
Data-Pipeline/.venv/bin/dvc pull Recsys-Pipeline/dvc.yaml:prepare_data     # prepared datasets (~42 MB)
Data-Pipeline/.venv/bin/dvc pull Data-Pipeline/data/raw/movielens \
  Data-Pipeline/data/processed/movies_clean.parquet Data-Pipeline/data/processed/movie_dna_labels.parquet \
  Data-Pipeline/data/processed/plot_embeddings.npy Data-Pipeline/data/processed/plot_embeddings_index.parquet
# v2.1 ranker inputs (contract D1 signals, trailers, providers; the mood file is Deployment/configs/mood_mapping_ui.yaml)
Data-Pipeline/.venv/bin/dvc pull Data-Pipeline/data/processed/catalog_full/movie_signals.parquet \
  Data-Pipeline/data/processed/catalog_full/movie_details.parquet
```

The serving module alone (for the backend) installs with `pip install -r requirements-serving.txt` and
`pip install --no-deps -e Recsys-Pipeline`.

## 3. Running the pipeline

All commands: `.venv/bin/python -m vibespace_recsys [--config FILE] [--json-logs] <command>`
(run from `Recsys-Pipeline/`).

| Command | What it does |
|---|---|
| `prepare-data` | 5.1: interactions, temporal split, users and movie features into `data/` (+ MLflow run) |
| `train-two-tower [--out DIR] [--no-tuned]` | 5.2: train, baselines, gate, bias, ONNX export + parity → `artifacts/two_tower/` |
| `train-ranker [--two-tower-dir DIR]` | 5.3: candidates, features, LambdaRank, gate, bias, SHAP → `artifacts/ranker/` |
| `tune [--model two_tower\|ranker\|both]` | Optuna (≤ 20 trials / 30 min and ≤ 30 min) → `configs/tuned_params.yaml` |
| `report` | `reports/bias/bias_report.md` from both model cards |
| `run-all [--out DIR] [--prepare]` | prepare (if needed) → both models → bias report |
| `push --model M [--dry-run]` | package, push and apply the promotion rule |
| `champion` / `list-versions` / `verify` / `pull` / `rollback` `--model M` | registry operations |
| `ci-run [--dry-run] [--out DIR]` | the CI sequence: prepare → two-tower → ranker → gates → bias → promote |
| `benchmark --two-tower-dir D --ranker-dir D` | serving latency p50 / p95 |

Exit codes: 0 success (also "not promoted"), 2 config error, 3 data error, 4 a gate failed.

Typical full run (laptop, Apple Silicon `mps` for the two-tower, ~1.5 h with tuning):

```bash
.venv/bin/python -m vibespace_recsys prepare-data
.venv/bin/python -m vibespace_recsys tune --model two_tower
.venv/bin/python -m vibespace_recsys train-two-tower
.venv/bin/python -m vibespace_recsys tune --model ranker
.venv/bin/python -m vibespace_recsys train-ranker
.venv/bin/python -m vibespace_recsys report
.venv/bin/python -m vibespace_recsys push --model two_tower     # GCP; add --dry-run for a local folder
.venv/bin/python -m vibespace_recsys push --model ranker
```

`dvc.yaml` tracks the prepared datasets. Reproduce them without re-running the Data-Pipeline stages:
`PATH="$PWD/.venv/bin:$PATH" ../Data-Pipeline/.venv/bin/dvc repro --single-item dvc.yaml:prepare_data`.

## 4. Serving example (contract C3)

```python
import numpy as np
from vibespace_recsys.serving import (
    FEATURE_COLUMNS,
    Ranker,
    RankerCatalog,
    TwoTowerEncoder,
    UserState,
    apply_hard_filters,
    build_ranker_features,
)

enc = TwoTowerEncoder.load("bundles/two_tower")  # bundle root or its model/ folder
catalog = RankerCatalog.load("bundles/ranker")  # or RankerCatalog.from_frame(df, plot_embeddings)
ranker = Ranker.load("bundles/ranker")

state = UserState(
    liked_ids=[318, 858, 2959],  # MovieLens movieIds, oldest first
    loved_ids=[4993],
    skipped_ids=[1721],
    session_dna=None,  # 12 floats each, DNA_DIMENSIONS order; None -> derived from likes
    profile_dna=None,
    target_dna=mood_target,  # e.g. the mood's DNA target
    target_weights=mood_weights,
    languages=["en"],
    max_runtime=150,
    exclude_genres=["horror"],
)
u = enc.encode_user(state)  # np.ndarray[64], L2-normalised
ids, scores = enc.top_k(u, k=200, exclude=state.seen_ids())  # dot-product retrieval
keep = np.isin(ids, apply_hard_filters(state, ids, catalog))  # languages, runtime, genres, seen
ids, scores = ids[keep], scores[keep]
feats = build_ranker_features(state, ids, catalog, two_tower_scores=scores)  # DataFrame, FEATURE_COLUMNS
order = np.argsort(-ranker.score(feats))
top = ids[order][:20]  # then MMR (λ = 0.7) in the orchestrator
```

* Candidates from another source (e.g. pgvector DNA-KNN) get their two-tower score with
  `enc.score(u, ids)`, or pass `encoder=enc` to `build_ranker_features`.
* `FEATURE_COLUMNS` (30, fixed order): `two_tower_score, two_tower_rank, dna_dist_profile, dna_dist_target,
  dna_absdiff_<12 dimensions>, plot_sim_profile, genre_overlap, language_match, year_gap, log_popularity,
  vote_average, movie_age, user_history_len, has_dna_labels` (= `LEGACY_FEATURE_COLUMNS`, the 25 columns of
  pre-v2.1 rankers, which still load and score), then the v2.1 columns `dna_dist_session, complexity_kw_score,
  mindbend_flag, has_playable_trailer, provider_tier` (contract D3). `build_ranker_features` always returns all 30;
  `Ranker.score` uses the columns its model was trained on.
* The catalog may be the backend's snapshot (`movie_id`, DNA under the bare dimension names, `popularity`,
  `dna_source`, `trailer_key`, D1 `complexity_kw_score` / `mindbend_flag`): `RankerCatalog.from_frame(frame,
  plot_source=RankerCatalog.load(ranker_bundle))` takes the plot embeddings from the ranker bundle. Missing
  signal columns get safe defaults (NaN, or False for `mindbend_flag`).
* Bundles: Artifact Registry `vibespace-models` packages `two-tower` and `ranker`; champion pointers
  `gs://vibespace-model-registry-nsk/recsys/two_tower/champion.json` and `recsys/ranker/champion.json`;
  movie vectors `recsys/two_tower/<version>/movie_vectors.npy` (float32 n × 64) + `movie_ids.parquet`.
  Download a champion with `python -m vibespace_recsys pull --model two_tower --dest DIR`.
* Measured laptop latencies are in [Results](#1-results).

## 5. How it works

**Data (5.1, [`docs/data.md`](docs/data.md)).** MovieLens 25M ratings on catalog movies; like ≥ 4.0,
dislike ≤ 2.5; 30,000 users with ≥ 20 likes (seed 42); per-user temporal split (last 10% test, previous
10% validation, min 2 each), leakage and ordering checks, split hash.

**Two-tower (5.2).**
* Movie tower: MLP on [12 DNA, 384 plot embedding, genres multi-hot, top-12 language one-hot + other,
  scaled year, scaled log popularity] → 64-d, L2-normalised.
* User tower: MLP on [mean movie-tower input of the last 50 likes, same for the last 50 dislikes, profile
  DNA] → 64-d, L2-normalised.
* Training examples: for each user, up to 12 sampled train-period likes, each with only the earlier
  history. Loss: in-batch sampled softmax, logits `u·v/τ − log Q(item)` (logQ popularity correction),
  learnable temperature, accidental in-batch hits masked; AdamW, batch 1024, early stopping on validation
  Recall@100 (5,000 users), 60-minute cap, `mps`/CUDA when available.
* Baselines: popularity (train-period likes), DNA similarity (profile DNA → nearest DNA), plot similarity
  (mean liked plot embedding → cosine).
* Gate: validation Recall@100 ≥ 1.2 × popularity and ≥ DNA similarity.
* Export: movie vectors for every catalog movie, ONNX user tower; parity vs PyTorch ≤ 1e-5 on 1,000 users.

**Ranker (5.3).** Queries never see their future: `train` = ranker-train users (80%), history = train
period, labels from the validation period; `val` = the other 20% of users, same periods; `test` = every
user, history = train + validation, labels from the test period. Candidates = top-100 two-tower movies
(history excluded); labels: rating ≥ 4.5 → 2, ≥ 4.0 → 1, else 0. The features come from the same
`build_ranker_features` the backend calls. LightGBM `lambdarank`, early stopping on validation NDCG@10.
Gate: NDCG@10 ≥ 1.05 × two-tower order (validation). Explainability: gain importance and SHAP on 2,000 rows
([`reports/ranker/explain/`](reports/ranker/explain/)).

**Bias (5.4, [`docs/bias.md`](docs/bias.md)).** Long-tail and non-English exposure in the top-10;
NDCG@10 ratio light vs heavy users and english vs international users (gate ≥ 0.8); popularity-penalty
mitigation trade-off, adopted only when a gate fails and accuracy drops ≤ 2%.

**Tuning ([`docs/tuning.md`](docs/tuning.md)).** Optuna TPE (seed 42). CI never tunes; it trains with
`configs/tuned_params.yaml`.

**Two-tower v2.1 experiments ([`docs/two_tower_v21.md`](docs/two_tower_v21.md), [`reports/v21/results.md`](reports/v21/results.md)).** Optional `two_tower` settings, all off by default: `extra_train_users` (training-period-only users outside the evaluated sample, so the split is unchanged), `hard_negatives` (mined from the model's ranks 10–200), `recency_half_life` (recency-weighted history means, stored in `encoder.json` and applied by serving), `group_reweight` and `extra_train_focus`. `python -m vibespace_recsys.experiments_v21 tune` ran a 40-trial search. The best model reaches validation Recall@100 0.508 against the champion's 0.459, but it fails the bias gate, so it was not adopted and CI keeps the champion recipe.

**Ranker v2.1 ([`docs/ranker_v21.md`](docs/ranker_v21.md), [`reports/v21/ranker/results.md`](reports/v21/ranker/results.md)).** Optional `ranker.training_queries: app` trains on app-like mood sessions (UI mood target and weights, optional feeling, session vector, the last 5–20 likes; `app_sessions.py`). `ranker.feature_set: full` adds `dna_dist_session`, the D1 `complexity_kw_score` / `mindbend_flag`, `has_playable_trailer` and `provider_tier`; `serving.build_ranker_features` computes them from catalog columns with safe defaults, and pre-v2.1 rankers keep working (D3). On app sessions the candidate's NDCG@10 ratio to the two-tower order is 1.13, against the champion's 0.99. It fails the light/heavy-history bias gate (0.64 < 0.8; the champion gets 0.50), so it was not adopted and CI keeps `legacy` / `history`. `mood_eval.py` simulates app sessions per UI mood; `ci-run` adds this non-blocking report before promotion.

## 6. Registry, champions and rollback

Reuses `vibespace_model.registry` (bundle format with SHA-256 checksums, champion history, protected
copies) through a recsys view (`vibespace_recsys.registry`):

| Item | Location |
|---|---|
| Bundles | Artifact Registry `vibespace-models`, packages `two-tower`, `ranker` (`<version>.tar.gz` + `.sha256`) |
| Bucket copy of every bundle | `gs://vibespace-model-registry-nsk/recsys/<model>/bundles/<package>/<version>/` |
| Protected champion copies | `recsys/<model>/bundles/<package>-champions/<version>/` + `recsys/<model>/champions/<version>.json` |
| Champion pointer + history | `recsys/<model>/champion.json`, `recsys/<model>/champion_history.jsonl` |
| Version metadata | `recsys/<model>/versions/<version>.json` (gate metric, decision, split hash) |
| Movie vectors (C3) | `recsys/two_tower/<version>/movie_vectors.npy` + `movie_ids.parquet` |

* Bundle = `model/` (serving files), `features.json`, `model_card.json`, `metrics.json`,
  `bias_summary.json`, `split.json`, `data_version.json`, `manifest.json`, `checksums.sha256`.
* **Promotion rule:** a candidate becomes champion only if it passes its quality gate and the bias gate
  and its gate metric (two-tower: validation Recall@100; ranker: validation NDCG@10) is not worse than the
  champion's by more than 0.005. The first passing model becomes champion.
* **Why the bucket copy:** the repository's cleanup policy keeps only `movie-dna*` packages, so
  `two-tower` / `ranker` versions older than a day would disappear from Artifact Registry. `pull` and
  `rollback` fall back to the bucket copy (bucket versioning on).
* `rollback --model M [--to VERSION]` restores the previous (or a given) champion after verifying its
  checksums; `verify --model M` pulls the champion and checks every member.

## 7. CI/CD

* **`.github/workflows/recsys-ci.yml`:** pull requests and pushes touching `Recsys-Pipeline/**`: ruff,
  ruff format, mypy, the full offline test suite with coverage ≥ 85%. No GCP access.
* **`.github/workflows/recsys-train.yml`:** pushes to `main` touching `Recsys-Pipeline/**` or
  `Data-Pipeline/dvc.lock`, plus manual dispatch with `dry_run`. Workload Identity (repository variables
  `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT`), DVC pull of only the raw ratings and the four
  genome-stage files, `ci-run` (data prep → tuned training, no Optuna → gates → bias → promote or keep),
  job summary, run outputs as an artifact, and a GitHub issue with the headline. Under `act`, the GCP steps
  are skipped and the run uses synthetic fixtures with a local registry.
* **App feedback loop:** the app's swipes are exported daily (anonymised) to
  `gs://vibespace-model-registry-nsk/feedback/app_swipes/` by `.github/workflows/refresh-providers.yml`.
  Once that export holds ≥ 2,000 swipes, `recsys-train.yml` (also scheduled weekly, Mondays 07:30 UTC)
  appends it to the MovieLens ratings and retrains; the same gates decide whether the new models are
  promoted. See [docs/data.md](docs/data.md#app-feedback).
* All actions are pinned to commit SHAs.

## 8. Docker

Multi-stage, CPU-only, non-root trainer image; build from the repository root:

```bash
docker build -f Recsys-Pipeline/Dockerfile -t vibespace-recsys-trainer .
docker run --rm -v "$PWD/Data-Pipeline:/app/Data-Pipeline:ro" \
  -v "$PWD/Recsys-Pipeline/data:/app/Recsys-Pipeline/data" vibespace-recsys-trainer run-all
```

## 9. MLflow

Runs for data prep, both models and every tuning trial (nested), tagged with the data version id, the
ratings DVC hash, the split hash and the Git commit. Local SQLite store `mlflow/mlflow.db` by default; set
`MLFLOW_TRACKING_URI` to use the team server (`gcloud run services proxy vibespace-mlflow --region us-east1
--port 5000`, then `export MLFLOW_TRACKING_URI=http://localhost:5000`). UI for the local store:
`.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5001`.

## 10. Testing

`.venv/bin/python -m pytest -q` runs the offline suite on synthetic fixtures (`tests/fixtures/build_fixtures.py`):
split correctness and leakage, temporal ordering, feature columns and values on toy data, metrics vs
hand-computed examples, logQ correction, ONNX parity ≤ 1e-5, bias metrics, registry and promotion rule,
CLI and an end-to-end run (prepare → two-tower → ranker → bundles → registry → serving). Latency
benchmarks are marked and run only on request: `.venv/bin/python -m pytest -m benchmark`.
Quality: `ruff check .`, `ruff format --check .`, `mypy`.

## 11. Configuration

`configs/recsys_config.yaml` (data rules, model settings, gates, bias, tuning, registry) and
`configs/tuned_params.yaml` (written by `tune`). Environment overrides:

| Variable | Effect |
|---|---|
| `VIBESPACE_RECSYS_CATALOG` | `genome` (now) or `full` (C1 `catalog_full`, once Part 1 is merged) |
| `VIBESPACE_RECSYS_DNA_SOURCE` | `labels` (now) or `catalog` (C2 catalog DNA; set `paths.catalog_dna_file`) |
| `VIBESPACE_RECSYS_SAMPLE_USERS` | number of users (`all` for every eligible user) |
| `VIBESPACE_RECSYS_DATA_PIPELINE_DIR`, `..._DATA_DIR`, `..._ARTIFACTS_DIR`, `..._REPORTS_DIR`, `..._MLFLOW_DIR` | folders |
| `VIBESPACE_RECSYS_OVERRIDES` | JSON deep-merged into the config, e.g. `{"two_tower": {"max_epochs": 2}}` |
| `RANDOM_SEED` | seed (default 42) |
| `MLFLOW_TRACKING_URI` | MLflow server instead of the local store |

## 12. Folder structure

```text
Recsys-Pipeline/
├── configs/            recsys_config.yaml, tuned_params.yaml
├── data/               DVC-tracked datasets (+ data_summary.json in Git)
├── docs/               data.md, bias.md, tuning.md
├── reports/            committed full-run reports: two_tower/, ranker/ (+ explain/), bias/, tuning/
├── src/vibespace_recsys/
│   ├── config.py  errors.py  data.py  features.py  evaluate.py
│   ├── two_tower.py  ranker.py  bias.py  tuning.py  pipeline.py
│   ├── tracking.py  registry.py  serving.py  benchmark.py  cli.py
├── tests/              offline tests + fixtures
├── dvc.yaml  dvc.lock  Dockerfile  pyproject.toml  pytest.ini  ruff.toml
└── requirements.txt  requirements-dev.txt  requirements-serving.txt
```

Git-ignored: `.venv/`, `artifacts/`, `mlflow/`, `ci-out/`, `data/*.parquet`.

## 13. Known limitations

* Trained on MovieLens ratings, not VibeSpace swipes: "like" is a rating ≥ 4.0 and the mood target is
  stood in by the mean DNA of the last 5 likes. Retrain on app interactions once they exist (the user tower
  and the features already take swipes).
* Genome catalog only (13,666 movies) until Part 1 merges `catalog_full` (C1) and Part 2 publishes catalog
  DNA (C2); switch with `data.catalog: full` and `data.dna_source: catalog`, then retrain.
* Strong popularity bias in exposure (long-tail share of top-10 under 2%); left to the MMR step and online
  monitoring (see `docs/bias.md`).
* Heavy users and users with many non-English likes are served worse (ratios 0.81–0.82 for the two-tower,
  close to the 0.8 gate).
* The more accurate v2.1 two-tower (more users, hard negatives, recency) improves every user group but
  widens these ratios to 0.72–0.75, so the bias gate blocks it (see `docs/two_tower_v21.md`).
* The two-tower tuning used 6-epoch trials, which did not beat the defaults after full training; the
  defaults are kept.
* Ranker metrics count only queries with at least one relevant candidate (83–85% of queries).
* The v2 ranker is trained on whole-history queries but serves short mood sessions; on app-like queries it
  re-ranks no better than the two-tower order (ratio 0.99). The app-session ranker fixes this but waits for the
  bias-gate decision (`docs/ranker_v21.md`). `movie_age` is still measured from the last rating year in training.
* `two-tower` and `ranker` Artifact Registry versions are removed after a day by the repository cleanup
  policy (it keeps only `movie-dna*`); the bucket copies under `recsys/` are what `pull` and `rollback` rely
  on. A Keep rule for the recsys packages needs the platform owner.
* Training on `mps` vs CPU gives slightly different weights; CI retrains on CPU, so its metrics can differ a
  little from the laptop run.
