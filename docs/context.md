# VibeSpace handoff notes (v2.1)

What a new team member needs to pick the project up: where everything lives, how the parts connect, how to
run and release, and what is still open. No secrets are in this file. Credentials come from Secret Manager
or an untracked `.env`; Google access comes from your own login with the role the project owner grants.

## 1. Repository

GitHub `nikhilsk98/VibeSpace`. `main` is production. `v2.0` (tag on `4777078`) is live as revision
`vibespace-api-00022-key` (`main` `404246b`). v2.1 is built on `v21-integration`, created from `main`, with one
branch per part:

| Part | Owner | Branch | What |
|---|---|---|---|
| A | Sushant | `v21/data-signals` | keyword complexity signal, provider tiers, trailer coverage, IMDb daily fill, Airflow `dvc push` without keys |
| B | Nikhil SH | `v21/model-accuracy` | encoder fine-tune, two-tower and ranker improvements, Model 1 calibration |
| C | Nikhil KH | `v21/backend-fixes` | seen-it exclusion everywhere, smarter match meter, deduplicated vibe tags, provider preference, `model_versions`, guest swipe logging |
| D | Nikhil SK | `v21/frontend-release` | frontend for the new fields, PR checks into `main`, cleanup, docs, release |

Parts are merged into `v21-integration` in the order A → C → B → D. Then `v21-integration` goes to `main` through a
pull request with a merge commit, the canary releases it and it is tagged `v2.1`. No squash, rebase or force-push.
The `phase4/*` and `fix/v2-release-*` branches are fully merged into `main` and kept for history.

| Folder | What | Start here |
|---|---|---|
| `Data-Pipeline/` | Airflow DAG: TMDB + MovieLens + Tag Genome ingestion, validation, cleaning, plot embeddings, DVC | `Data-Pipeline/README.md` |
| `Model-Pipeline/` | Model 1, Movie DNA: training, tuning, gates, bias check, registry, `model-train.yml` | `Model-Pipeline/README.md` |
| `Recsys-Pipeline/` | Models 2 and 3, two-tower retrieval + LightGBM ranker; light serving API `vibespace_recsys.serving` (installed in the serving image) | `Recsys-Pipeline/README.md` |
| `Deployment/` | serving API (Cloud Run), CI/CD with canary, monitoring, retraining loop, catalog loader | `Deployment/README.md` |
| `frontend/` | React app (mood check, swipe deck with trailers, match, details, matches, profile), built into the serving image and served by the API on the same origin; `/api` layer in `Deployment/app/api/` | `frontend/README.md` |
| `.github/workflows/` | `model-train`, `deploy` (the only production deployer), `monitor`, `frontend-ci` and `deployment-ci` (checks on every pull request into `main` and `v21-integration`), `deploy-staging`, `refresh-providers`, `omdb-fill` (+ data/recsys workflows of their parts) | the header comment of each file |

## 2. Google Cloud

Project `vibespace-mlops`, region `us-east1`. Use a named gcloud configuration
(`gcloud config configurations create vibespace`) so other projects on your machine are not touched.

| Resource | Name |
|---|---|
| DVC remote | `gs://vibespace-dvc-nsk` |
| Model registry | Artifact Registry `vibespace-models` (packages `movie-dna`, `movie-dna-champions`; Phase 4 adds `two-tower`, `ranker`) + bucket `gs://vibespace-model-registry-nsk` (champion pointers, catalog DNA) |
| Images | Artifact Registry `vibespace-images` |
| API | Cloud Run `vibespace-api` (`https://vibespace-api-jx7ktsdmqa-ue.a.run.app`), runtime service account `vibespace-run` |
| CI access | Workload Identity Federation; repository variables `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT` |
| Monitoring | dashboard "VibeSpace API", alerts (5xx rate, p95 latency, uptime, like-rate), uptime check on `/health`, log-based metrics `vibespace_swipes`, `vibespace_likes`, `vibespace_session_length`, `vibespace_room_completions` |
| Frontend hosting | served by `vibespace-api` itself (`FRONTEND_DIST`, image stage `frontend`); the browser reads its Firebase web config from `GET /api/config` (`FIREBASE_WEB_API_KEY`, `FIREBASE_WEB_APP_ID`, see `Deployment/deploy/firebase_web.sh`) |
| Database | Cloud SQL `vibespace-db` (PostgreSQL 15 + pgvector), database `vibespace`; API v2 tables from the Alembic migrations (`movies`, `catalog_versions`, `sessions`, `swipes`, `rooms`, ...), catalog loaded with `Deployment/scripts/load_catalog.py`; URL in the secret `vibespace-db-url`. The older table `catalog_movies` (an early Part 5 load) is unused |

## 3. Integration contracts

| Contract | From → to | Summary |
|---|---|---|
| C1 data | Part 1 → 2, 3, 4 | DVC outputs in `Data-Pipeline/data/processed/`. The four Model 1 inputs (`movies_clean.parquet`, `movie_dna_labels.parquet`, `plot_embeddings.npy`, `plot_embeddings_index.parquet`) and their `dvc.lock` hashes never change. Adds `catalog_full/` (all catalog movies, 384-d `all-MiniLM-L6-v2` embeddings). |
| C2 Model 1 | Part 2 → 4, 5 | champion bundle in `vibespace-models/movie-dna` (older bundles still load); catalog DNA `catalog/catalog_dna_<version>.parquet` + pointer `catalog/current.json` |
| C3 recsys | Part 3 → 4, 5 | package `vibespace_recsys.serving` (`TwoTowerEncoder`, `Ranker`, `build_ranker_features`, `FEATURE_COLUMNS`); bundles `two-tower`, `ranker`; pointers `recsys/two_tower/champion.json`, `recsys/ranker/champion.json` |
| C4 API v2 | Part 4 → 5 | `Deployment/openapi.json`; `/v2` sessions, swipes, cards, me, likes, rooms, movies; Bearer Firebase ID token; flags `RETRIEVER=two_tower\|dna`, `RANKER=lightgbm\|score` |
| C5 frontend | Part 5 | `frontend/`, same origin as the API (`/api`, types from `Deployment/openapi.json`), runtime config from `GET /api/config` |
| D1 signals (v2.1) | A → B, C | `movie_signals.parquet` (DVC): `complexity_kw_score`, `complexity_keywords`, `mindbend_flag`, `signals_version`; `configs/complexity_keywords.yaml`, `configs/provider_tiers.yaml` |
| D2 API (v2.1) | C → D | `meter: { percent, ready, reason, components: { fit, consistency, lead } }` on recommendation and match responses; `model_versions` on `/model-info` and `/api/health`; seen, passed, liked and super-liked movies are never suggested. Backward compatible. The frontend feature-detects it. |
| D3 models (v2.1) | B → C, D | registry formats C2/C3 unchanged; new ranker features computed in `build_ranker_features` with safe defaults; `FEATURE_COLUMNS` stays the single source of truth |

Recommendation flow: mood → target DNA → blend with the session vector and the long-term profile → candidates
(two-tower top-200 ∪ DNA nearest neighbours) → hard filters → ranker (fallback: weighted-distance score) → MMR
(λ = 0.7) → cards with "why". Session update: like +0.3, love +0.5, skip −0.15 towards/away from the movie,
clipped to [0, 1]. Group fairness: mean member match − 0.5 · max(0, 0.5 − min member match).

## 4. Release flow

1. A new Model 1 champion (or a push to `main` under `Deployment/`) starts `deploy.yml`.
2. `deploy.sh` pulls every champion (Movie DNA, catalog DNA, two-tower, ranker), builds the image, deploys a
   revision with no traffic and the tag `candidate`, and runs the smoke test on the tag URL.
3. Canary 10% → 50% → 100%, each step watched for 10 minutes (5xx share and p95 from probes and Cloud
   Monitoring, compared with the stable revision). A breach rolls back to the stable revision and opens the
   issue "Canary rolled back: <reason>".
4. `monitor.yml` runs daily: input drift and model decay (Model 1) and recommender quality from swipes
   (like-rate, online NDCG@10, ranker-feature drift). It starts `model-train.yml` or `recsys-train.yml` and
   opens an issue when a threshold is crossed.

Rollback by hand: `gcloud run services update-traffic vibespace-api --region us-east1 --to-revisions <previous>=100`.

## 5. Working rules

- No LLMs or LLM wrappers anywhere; the only pretrained model is `all-MiniLM-L6-v2`.
- Data only through DVC, models only through the registry, secrets only through Secret Manager or an
  untracked `.env`. Never commit data, model binaries, virtual environments or `.env` files.
- Keep contracts C1–C5 as written; never change the Model 1 input files or their `dvc.lock` hashes.
- No new paid services without a team decision; never delete existing cloud resources or data.
- Commits and pull requests carry no tool or vendor names; where an owner is needed write "VibeSpace team".

## 6. Open items at handoff

| Item | Needs |
|---|---|
| Google sign-in in production | the Google provider needs an OAuth client created by the project owner in the console; email-link sign-in and guest mode work without it |
| Unused table `catalog_movies` (deferred) | left in `vibespace-db` (13,666 rows, from an early Part 5 load); API v2 reads `movies`. Deferred in v2.1. When it is picked up, back it up to `gs://vibespace-model-registry-nsk/backups/`, then run `Deployment/scripts/drop_catalog_movies.py --confirm` through the Cloud SQL Auth Proxy |
| Team alert address | re-run `bash Deployment/deploy/setup_monitoring.sh --email <team address>`; the alerts still use the original channel until then |
| Unused scaffold files (audit F16) | remove after the team confirms in the release pull request |
