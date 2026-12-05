# VibeSpace handoff notes (v2)

What a new team member needs to pick the project up: where everything lives, how the parts connect, how to
run and release, and what is still open. No secrets are in this file. Credentials come from Secret Manager
or an untracked `.env`; Google access comes from your own login with the role the project owner grants.

## 1. Repository

GitHub `nikhilsk98/VibeSpace`. Phase 4 work goes into `phase4-integration` through one branch per part,
`phase4/<part>`, with pull requests into `phase4-integration`. The release merges `phase4-integration` into
`main` with a merge commit and tags `v2.0`.

| Folder | What | Start here |
|---|---|---|
| `Data-Pipeline/` | Airflow DAG: TMDB + MovieLens + Tag Genome ingestion, validation, cleaning, plot embeddings, DVC | `Data-Pipeline/README.md` |
| `Model-Pipeline/` | Model 1, Movie DNA: training, tuning, gates, bias check, registry, `model-train.yml` | `Model-Pipeline/README.md` |
| `Recsys-Pipeline/` | Models 2 and 3, two-tower retrieval + LightGBM ranker; light serving API `vibespace_recsys.serving` (installed in the serving image) | `Recsys-Pipeline/README.md` |
| `Deployment/` | serving API (Cloud Run), CI/CD with canary, monitoring, retraining loop, catalog loader | `Deployment/README.md` |
| `Frontend/` | React app (mood, swipe deck, taste radar, rooms, settings), Firebase Hosting | `Frontend/README.md` |
| `.github/workflows/` | `model-train`, `deploy`, `monitor`, `frontend-ci`, `frontend-deploy` (+ data/recsys workflows of their parts) | the header comment of each file |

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
| Frontend hosting | Firebase Hosting site `vibespace-app` (enabled with the repository variable `FIREBASE_HOSTING_ENABLED=true`) |
| Database | Cloud SQL `vibespace-db` (PostgreSQL 15 + pgvector), database `vibespace`; API v2 tables from the Alembic migrations (`movies`, `catalog_versions`, `sessions`, `swipes`, `rooms`, ...), catalog loaded with `Deployment/scripts/load_catalog.py`; URL in the secret `vibespace-db-url`. The older table `catalog_movies` (an early Part 5 load) is unused |

## 3. Integration contracts

| Contract | From → to | Summary |
|---|---|---|
| C1 data | Part 1 → 2, 3, 4 | DVC outputs in `Data-Pipeline/data/processed/`. The four Model 1 inputs (`movies_clean.parquet`, `movie_dna_labels.parquet`, `plot_embeddings.npy`, `plot_embeddings_index.parquet`) and their `dvc.lock` hashes never change. Adds `catalog_full/` (all catalog movies, 384-d `all-MiniLM-L6-v2` embeddings). |
| C2 Model 1 | Part 2 → 4, 5 | champion bundle in `vibespace-models/movie-dna` (older bundles still load); catalog DNA `catalog/catalog_dna_<version>.parquet` + pointer `catalog/current.json` |
| C3 recsys | Part 3 → 4, 5 | package `vibespace_recsys.serving` (`TwoTowerEncoder`, `Ranker`, `build_ranker_features`, `FEATURE_COLUMNS`); bundles `two-tower`, `ranker`; pointers `recsys/two_tower/champion.json`, `recsys/ranker/champion.json` |
| C4 API v2 | Part 4 → 5 | `Deployment/openapi.json`; `/v2` sessions, swipes, cards, me, likes, rooms, movies; Bearer Firebase ID token; flags `RETRIEVER=two_tower\|dna`, `RANKER=lightgbm\|score` |
| C5 frontend | Part 5 | `Frontend/`, site `vibespace-app`, config `VITE_API_BASE_URL`, `VITE_FIREBASE_*` |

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
| Firebase project and Hosting site `vibespace-app` | enable Firebase on `vibespace-mlops`, create the web app, set the `VITE_FIREBASE_*` repository variables and `FIREBASE_HOSTING_ENABLED=true` |
| Production API v2 | `deploy.sh` does not yet attach Cloud SQL, Redis and the Firebase project to `vibespace-api`; staging (`deploy_staging.sh`) does. Wire these into `deploy.sh`, then roll v2 out through the canary |
| API v2 CORS origins | `Deployment/configs/v2.yaml` allows `vibespace-web.web.app`, but the hosting site (C5) is `vibespace-app`; set `CORS_ALLOW_ORIGINS` (or change the YAML) before the frontend goes live |
| Unused table `catalog_movies` | left in `vibespace-db` (13,666 rows from an early Part 5 load); API v2 reads `movies`. Drop it after a team decision |
| Team alert address | re-run `bash Deployment/deploy/setup_monitoring.sh --email <team address>`; the alerts still use the original channel until then |
| Cloud Monitoring signal in the canary from CI | grant `roles/monitoring.viewer` to the CI service account (the canary runs on probes alone without it) |
| Unused scaffold files (audit F16) | remove after the team confirms in the release pull request |
