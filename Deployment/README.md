# VibeSpace Deployment: serving API, CI/CD, monitoring and retraining

The Movie DNA champion from [`Model-Pipeline/`](../Model-Pipeline/) is served as a public HTTPS API and web
page on **Google Cloud Run** (`vibespace-api`, project `vibespace-mlops`, region `us-east1`). Releases go
through a no-traffic-first rollout with an automatic smoke test and rollback. Cloud Monitoring watches the
service, and a daily drift and decay monitor starts retraining when the data moves.

**Live service:** <https://vibespace-api-jx7ktsdmqa-ue.a.run.app> (web page at `/`, API docs at `/docs`)

| Item | Value |
|---|---|
| Model served | `v20261123-005112-62822a4` (MLP, validation MAE 0.1542, test MAE 0.1563) |
| Catalog | 13,666 movies with predicted DNA (built into the image) |
| Image | `us-east1-docker.pkg.dev/vibespace-mlops/vibespace-images/vibespace-api:<version>-<commit>`, 0.65 GB compressed / 1.9 GB unpacked |
| Startup | 4.0 s locally (model load 1.2 s); 19 s on a Cloud Run cold start (1 vCPU, CPU boost) |
| Latency | `/predict` p50 21 ms / p95 28 ms in the container; about 150 ms end to end from a laptop |
| Scaling | min 0 / max 2 instances, concurrency 10, 1 vCPU, 2 GiB; scales to zero (no cost when idle) |

The API and the web page are run by the VibeSpace team.

---

## Contents

- [Architecture](#architecture)
- [Why Cloud Run](#why-cloud-run)
- [API](#api)
- [How the parts work](#how-the-parts-work)
- [Replicate from scratch (Cloud Shell)](#replicate-from-scratch-cloud-shell)
- [Local development](#local-development)
- [CI/CD workflows](#cicd-workflows)
- [Monitoring, drift and retraining](#monitoring-drift-and-retraining)
- [Notifications](#notifications)
- [Costs](#costs)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Folder layout](#folder-layout)

---

## Architecture

```mermaid
flowchart LR
    subgraph GH["GitHub Actions"]
        MT["model-train.yml<br/>train - validate - bias - promote"]
        DY["deploy.yml<br/>deploy.sh"]
        MO["monitor.yml<br/>daily 07:17 UTC"]
    end
    subgraph GCP["Google Cloud (vibespace-mlops, us-east1)"]
        REG[("Model registry<br/>AR vibespace-models + GCS")]
        DVC[("DVC remote<br/>gs://vibespace-dvc-nsk")]
        CB["Cloud Build / buildx<br/>image build"]
        AR[("Artifact Registry<br/>vibespace-images")]
        CR["Cloud Run<br/>vibespace-api"]
        LOG[("Cloud Logging<br/>JSON request logs")]
        MON["Cloud Monitoring<br/>dashboard, alerts, uptime"]
    end
    U(["Users / browser"]) -->|HTTPS| CR
    MT -->|new champion| REG
    MT -->|workflow_run| DY
    DY -->|pull champion| REG
    DY -->|dvc pull| DVC
    DY --> CB --> AR -->|revision, no traffic, tag| CR
    DY -->|smoke test tagged URL, shift traffic or keep previous| CR
    CR --> LOG
    CR --> MON
    MON -->|email| E(["nikkh27@gmail.com"])
    MO -->|read logs| LOG
    MO -->|reference from serving image| AR
    MO -->|drift or decay: issue + workflow_dispatch| MT
```

Inside the image everything the API needs is baked in at build time: the champion bundle, the sentence
encoder (`all-MiniLM-L6-v2`), the catalog with predicted DNA, and the drift reference. At runtime the
service needs no network access to the registry, DVC or the model hub.

```mermaid
flowchart TB
    subgraph IMG["Docker image (build stage)"]
        A["pull_champion.py<br/>bundle + sha256 check"] --> B["download_encoder.py<br/>all-MiniLM-L6-v2"]
        B --> C["build_catalog_dna.py<br/>DNA for 13,666 movies"]
        C --> D["build_reference.py<br/>train + val reference"]
        D --> E["check_parity.py<br/>serving = training features"]
        E --> F["build_mood_mapping.py --check"]
    end
    F --> R["runtime stage: non-root, offline, python -m app"]
```

---

## Why Cloud Run

- **Cloud, not edge.** The model needs a 90 MB sentence encoder plus PyTorch, and users reach it from a
  browser, so it runs as a managed HTTPS service and not on devices.
- **Scale to zero.** With min 0 instances the service costs nothing when idle, which suits a demo with
  bursty traffic. Vertex AI endpoints and GKE keep nodes running all the time.
- **Revisions and traffic tags.** Every deploy creates an immutable revision. `--no-traffic --tag` gives a
  private URL for the smoke test, and switching traffic or rolling back is one command, with no load
  balancer to manage.
- **Built-in observability.** stdout JSON goes straight to Cloud Logging, and the request, latency,
  instance and memory metrics feed Cloud Monitoring with no agent.
- **One container for API and web page.** FastAPI serves both, so there is a single image, a single URL and
  a single rollout.

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web page: mood buttons, filters, recommendation cards with posters and trailers, DNA predictor |
| POST | `/predict` | 12 Movie DNA scores (0 to 1) for one movie description |
| POST | `/recommend` | Movies for a mood (optionally with a current mood), with filters and "why" explanations |
| GET | `/moods` | The 10 target moods (with examples) and the 6 current moods |
| GET | `/health` | `200` once the model and catalog are loaded, `503` otherwise |
| GET | `/model-info` | Served version, metrics, data version, build info, parity result |
| GET | `/docs` | Interactive OpenAPI documentation |

Every response carries a `request_id` (also in the `X-Request-ID` header). Invalid input returns `422`
with readable messages, for example an empty overview, an unknown genre or a runtime above 1,000 minutes.

```bash
URL=https://vibespace-api-jx7ktsdmqa-ue.a.run.app

curl -s $URL/health
# {"status":"ok","model_version":"v20261123-005112-62822a4","catalog_size":13666}

curl -s -X POST $URL/predict -H 'content-type: application/json' -d '{
  "title": "John Wick",
  "overview": "An ex-hitman comes out of retirement to track down the gangsters that took everything from him.",
  "genres": ["action", "thriller"], "runtime": 101, "release_year": 2014, "language": "en"}'
# {"title":"John Wick","dna":{"energy":0.8795,"intensity":0.88,"pace":0.806,"humor":0.3581,
#   "darkness":0.6554, ... "inspiration":0.6364},"model_version":"v20261123-005112-62822a4","request_id":"..."}

curl -s -X POST $URL/recommend -H 'content-type: application/json' \
  -d '{"mood": "cozy", "current_mood": "stressed", "k": 3, "languages": ["en"], "max_runtime": 130}'
# {"mood":"cozy","current_mood":"stressed","results":[{"title":"Christopher Robin","year":2018,
#   "match_score":0.9538,"poster_url":"https://image.tmdb.org/t/p/w342/...","trailer_url":"https://www.youtube.com/watch?v=...",
#   "why":[{"text":"hopeful (hopefulness 0.89, mood wants 0.90)"}, ...]}, ...]}

curl -s $URL/moods | python3 -m json.tool | head
curl -s $URL/model-info | python3 -m json.tool | head -20
```

`/predict` fields: `overview` (required, 1 to 5,000 characters), `title`, `genres` (TMDB genre names; aliases
such as `sci-fi` are normalised), `runtime` (minutes), `release_year`, `language` (ISO 639-1), `popularity`,
`vote_count`, `vote_average`. Missing optional fields are handled the way the training features handle
them (the same flags as the Data-Pipeline cleaning step).

`/recommend` fields: `mood` (one of `/moods`), `current_mood` (optional), `k` (1 to 30, default 10),
`languages`, `max_runtime`, `exclude_genres`. Movies with fewer than 50 TMDB votes are left out
(`configs/serving.yaml`).

---

## How the parts work

**Serving (`app/`).** FastAPI with pydantic v2 validation. At startup the app loads the champion bundle
(`app/model.py`, using the Model-Pipeline `FeatureBuilder` and model loader, so features match training
exactly), the encoder and the catalog DNA table. `/predict` encodes the overview (normalised embeddings,
like the Data-Pipeline) and runs the model. The build fails unless `check_parity.py` finds identical
features and predictions within 1e-3 of the training pipeline on sampled catalog rows (measured: 2.4e-7).

**Recommendations (`app/recommend.py`, `configs/mood_mapping_v1.yaml`).** Each of the 10 moods is a target
DNA profile computed from 8 or 9 hand-picked example movies (mean DNA; weight per dimension
`1 / (std + 0.05)`, so dimensions the examples agree on matter more). A movie's match score is
`1 - weighted L1 distance`. A current mood (anxious, sad, tired, stressed, restless, happy) adds caps, for
example "anxious" penalises darkness above 0.45 and suspense or intensity above 0.5. The best 200 candidates are re-ranked with
MMR (lambda 0.75) for diversity. A small rating-quality term (0.05) breaks ties. "Why" explains the three
dimensions that matter most for the mood. `scripts/build_mood_mapping.py --check` verifies the stored
targets against the champion in every build.

**Structured logs (`app/logging_utils.py`).** One JSON line per request (Cloud Logging reads `severity`,
`message` and the trace field): endpoint, status, `latency_ms`, `request_id`, `model_version`, and for
`/predict` an input summary (language group, genres, runtime, year, overview length and flags, never the
free text) plus the predicted DNA. The `X-VibeSpace-Simulation` header becomes a `simulation` label, so
smoke-test, uptime and demo traffic can be separated from real traffic.

**Deployment (`deploy/deploy.sh`).** The script runs eight steps, and every step prints what it does.

1. Prerequisites.
2. Pull the champion: `scripts/pull_champion.py` checks the sha256 against the registry.
3. DVC data: the four processed files, with MD5s checked against `Data-Pipeline/dvc.lock`.
4. Stage the build context: `deploy/stage_context.sh` (29 MB).
5. Build and push the image: Cloud Build with `deploy/cloudbuild.yaml`, or `docker buildx` in CI.
6. `gcloud run deploy --no-traffic --tag candidate`.
7. `deploy/smoke_test.sh` against the tagged URL. It checks health, the model version, 12 DNA scores in
   [0, 1], recommendations, moods and the web page.
8. Traffic: if the smoke test passes, the new revision gets 100% of the traffic. If it fails, traffic
   stays on the previous revision and the script exits with 1.

The result is written to `deploy/last_deploy.json`. Useful options:

- `--if-changed`: do nothing when the live `/model-info` already serves the champion.
- `--dry-run`: print the plan without changing anything.
- `--version`, `--skip-build --image-tag`, `--set-env`, `--tag`.

**Rollback (tested 2026-12-02).** A deliberately broken TEST revision (`--set-env VIBESPACE_FAIL_HEALTH=1
--tag test-broken`) was deployed. Its `/health` returned 503, so the smoke test failed and the script exited
with 1. `vibespace-api-00001-xux` kept 100% of the traffic the whole time. The TEST tag and revision were
removed afterwards.

---

## Replicate from scratch (Cloud Shell)

You need a Google Cloud project with billing. The model registry (`vibespace-models`,
`gs://vibespace-model-registry-nsk`) and the DVC remote (`gs://vibespace-dvc-nsk`) must already exist; the
Model-Pipeline and Data-Pipeline READMEs set them up.

**Prerequisites:** `gcloud` (logged in as a project owner or editor), git, curl, and Python 3.10+ with
`venv`. Docker is not needed, because images are built by Cloud Build. Cloud Shell has all of these. On a
bare machine or container such as `google/cloud-sdk:slim`, run
`apt-get install -y git curl python3 python3-venv` first. `deploy.sh` installs DVC into
`Deployment/build/dvc-venv` by itself.

```bash
git clone https://github.com/nikhilsk98/VibeSpace.git && cd VibeSpace
gcloud config set project vibespace-mlops

# 1. APIs, service accounts, least-privilege IAM, build staging bucket (idempotent)
bash Deployment/deploy/gcp_setup_deploy.sh

# 2. Build (Cloud Build), deploy with no traffic, smoke test, shift traffic (about 6 minutes)
bash Deployment/deploy/deploy.sh

# 3. Dashboard, alert policies, uptime check, email channel (idempotent)
bash Deployment/deploy/setup_monitoring.sh --email you@example.com

# 4. Try it
URL=$(gcloud run services describe vibespace-api --region us-east1 --format='value(status.url)')
curl -s $URL/health && bash Deployment/deploy/smoke_test.sh "$URL" "$(curl -s $URL/model-info | python3 -c 'import json,sys;print(json.load(sys.stdin)["model_version"])')"
```

`gcp_setup_deploy.sh` creates or grants:

| Identity | Roles (scope) | Why |
|---|---|---|
| `vibespace-run` (runtime service account) | none | the API reads only files baked into its image |
| Cloud Build service account | `artifactregistry.writer` (repo `vibespace-images`), `logging.logWriter`, `storage.objectViewer` (bucket `vibespace-mlops_cloudbuild`) | push images, write build logs, read the uploaded source |
| `vibespace-ci` (GitHub Actions, keyless WIF) | `run.developer` (project), `logging.viewer` (project), `iam.serviceAccountUser` (only on `vibespace-run`), `artifactregistry.writer` (repo `vibespace-images`) | deploy revisions, read request logs for the monitor, act as the runtime account, push images |

The script does not create any keys. It also creates the source staging bucket
`gs://vibespace-mlops_cloudbuild`, which deletes objects after 7 days.

The fresh-environment test (`google/cloud-sdk` container: clone, set up, deploy, smoke test) passed. See
[`docs/requirements_checklist.md`](docs/requirements_checklist.md).

---

## Local development

```bash
cd Deployment
python3.11 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/pip install --no-deps -e ../Model-Pipeline

.venv/bin/python -m pytest              # 158 tests, offline (fake encoder, tiny model), coverage >= 85%
.venv/bin/ruff check . && .venv/bin/ruff format --check .
shellcheck deploy/*.sh && actionlint ../.github/workflows/deploy.yml ../.github/workflows/monitor.yml

# run the real image locally (needs the processed data: dvc pull in Data-Pipeline)
.venv/bin/python scripts/pull_champion.py                 # into assets/model
bash deploy/stage_context.sh build/context
docker build -t vibespace-api:local build/context
docker run --rm -p 8080:8080 vibespace-api:local          # http://localhost:8080
```

The drift monitor needs its own environment, because Evidently 0.7 does not support pandas 3 yet:
`python3.11 -m venv .venv-monitor && .venv-monitor/bin/pip install -r requirements-monitor.txt`.

---

## CI/CD workflows

| Workflow | Triggers | What it does |
|---|---|---|
| [`deploy.yml`](../.github/workflows/deploy.yml) | `model-train` finished successfully on `main` (deploys only if the champion changed); push to `main` touching `Deployment/**` except docs; manual run with `force` and `dry_run` | Job **lint and tests** (ruff, 158 offline tests), then WIF login and `deploy.sh --builder docker`. Writes a job summary, opens the issue "New model deployed: <version>" or "Deployment rolled back: <reason>", sends an optional Slack message and uploads `last_deploy.json` |
| [`monitor.yml`](../.github/workflows/monitor.yml) | daily cron `17 7 * * *`; manual run (`since`, `simulation`, `trigger_retraining`) | Copies the model and reference out of the serving image, runs the decay check (DVC data) and the drift monitor (Cloud Logging, Evidently), writes a job summary and uploads the report artifact. On drift or decay it opens "Retraining triggered: <reasons>" and starts `model-train.yml` |
| [`model-train.yml`](../.github/workflows/model-train.yml) | Model-Pipeline (unchanged) | Train, validate, bias check, promote; a new champion triggers `deploy.yml` |

Both new workflows have narrow permissions (`deploy.yml`: `contents: read`, `id-token: write`,
`issues: write`; `monitor.yml` adds `actions: write`). Each has a concurrency group, so two deploys never
overlap. Under [`act`](https://github.com/nektos/act) every Google Cloud step is skipped and a dry-run path
runs instead:

- `act workflow_dispatch -W .github/workflows/deploy.yml`
- `act workflow_dispatch -W .github/workflows/monitor.yml`: uses synthetic skewed traffic, gets the decision
  drift, and prints the `gh workflow run model-train.yml` and `gh issue create` commands.

Repository settings the workflows need (one-time, see [`docs/after_push.md`](docs/after_push.md)):
variables `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT` (already used by model-train), and the
optional secret `SLACK_WEBHOOK_URL`.

---

## Monitoring, drift and retraining

**Cloud Monitoring** ([`deploy/setup_monitoring.sh`](deploy/setup_monitoring.sh); the definitions are in
[`deploy/monitoring/`](deploy/monitoring/) and are applied through the REST API by
`deploy/monitoring_api.py`):

| Resource | Definition |
|---|---|
| Dashboard "VibeSpace API" | requests/s by response class, latency p50/p95, 5xx per minute, instances (active/idle), memory utilisation p95, container startup latency p95 |
| Alert: 5xx rate | 5xx share of requests > 5% over 5 minutes (PromQL), severity ERROR |
| Alert: p95 latency | p95 request latency > 3 s over a 10-minute window, severity WARNING |
| Alert: uptime | the `/health` check fails in more than one region for 10 minutes, severity CRITICAL |
| Uptime check | `GET /health` every 5 minutes from Virginia, Oregon and Iowa; must contain `"status":"ok"` |
| Channel | email to nikkh27@gmail.com |

**Drift and decay monitor** (`monitoring/monitor.py`, `monitoring/decay.py`; thresholds in
[`configs/monitoring.yaml`](configs/monitoring.yaml)):

| Check | Data | Rule |
|---|---|---|
| Data drift, PSI | language group, genre mix, runtime, release year, overview length of `/predict` requests vs the champion's train + validation rows (reference decile bins) | any PSI > 0.20 |
| Data drift, Evidently | 9 input features, `DataDriftPreset` (K-S / chi-square per column) | share of drifted features >= 0.30 |
| Prediction drift | mean of each of the 12 predicted DNA scores vs the reference predictions | largest absolute mean shift > 0.10 |
| Model decay | `Data-Pipeline/dvc.lock` vs the champion's data version; if new labelled movies exist, the champion's MAE on them | MAE > 1.10 x validation MAE (at least 50 new movies) |
| Minimum data | `/predict` requests in the last 7 days (smoke and uptime traffic excluded) | fewer than 200: `insufficient_data`, nothing judged |

Decision priority: `decay` > `drift` > `ok`. Exit codes: 0 ok, 2 drift, 3 decay, 4 insufficient data,
1 error. Outputs: `decision.json`, `report.html`, and the Evidently reports `evidently_input_drift.html`
and `evidently_prediction_drift.html`.

**End-to-end check (2026-12-02, live service, labelled SIMULATION traffic).**
`monitoring/simulate_traffic.py` is capped at 300 requests per run and 10 requests per second.

| Run | Requests | PSI (language / genres / runtime / year / overview) | Evidently drifted share | Max DNA shift | Decision |
|---|---|---|---|---|---|
| normal (catalog movies as they are) | 220 | 0.004 / 0.019 / 0.045 / 0.023 / 0.050 | 0.11 | below 0.1 | **ok** |
| skewed (non-English dramas, +45 min, 1950s, first sentence only) | 220 | 8.95 / 0.34 / 5.25 / 8.38 / 2.80 | 0.67 | 0.40 (hopefulness) | **drift** |

The decay check on the current data reported "no new labelled data: dvc.lock matches the champion's training
data", as expected.

Reproduce it:

```bash
cd Deployment
.venv/bin/python -m monitoring.simulate_traffic --url $URL --mode normal --n 220
.venv/bin/python -m monitoring.simulate_traffic --url $URL --mode skewed --n 220
.venv-monitor/bin/python -m monitoring.monitor --since <start time> --simulation normal --out build/m-normal   # exit 0
.venv-monitor/bin/python -m monitoring.monitor --since <start time> --simulation skewed --out build/m-skewed   # exit 2
```

**Retraining loop.** When `monitor.yml` finds drift or decay, it opens the issue "Retraining triggered:
<reasons>" and runs `gh workflow run model-train.yml --ref main`. It skips the dispatch if a model-train run
is already queued or running. Model-train promotes a new model only if it passes the validation and bias
gates. A new champion then triggers `deploy.yml`, which deploys it with the smoke test and rollback.

---

## Notifications

| Event | Channel | Sent by |
|---|---|---|
| New model deployed: <version> | GitHub issue (watchers get email), optional Slack | `deploy.yml` |
| Deployment rolled back: <reason> / Deployment failed | GitHub issue, optional Slack | `deploy.yml` |
| Retraining triggered: <reasons> (drift or decay, retraining started) | GitHub issue, optional Slack | `monitor.yml` |
| Drift/decay detected: <reasons> (manual run with `trigger_retraining: false`) | GitHub issue, optional Slack | `monitor.yml` |
| 5xx rate, p95 latency, uptime check | email to nikkh27@gmail.com | Cloud Monitoring alert policies |

The issue texts come from `monitoring/notify.py`, a standard-library script. Slack posts are skipped unless
the repository secret `SLACK_WEBHOOK_URL` exists. Each issue lists the reasons, the thresholds and a link to
the workflow run with the HTML reports.

---

## Costs

Estimated for this project's traffic (demo use, a few deploys per week). Prices are for us-east1 in December 2026.

| Item | Usage | Monthly cost |
|---|---|---|
| Cloud Run | scales to zero; uptime checks (about 26k requests/month) and demo traffic stay inside the free tier (2M requests, 180k vCPU-seconds, 360k GiB-seconds) | about $0 |
| Cloud Build | e2-highcpu-8, about 3.5 minutes per image, about 10 builds/month | about $0.60 |
| Artifact Registry `vibespace-images` | cleanup policy keeps the 3 newest versions (about 2 GB) | about $0.20 |
| Cloud Logging | well under the 50 GiB/month free allotment | $0 |
| Cloud Monitoring | system metrics and uptime checks are free; 3 alert conditions | about $0.30 |
| Cloud Storage (build staging, 7-day lifecycle) | under 100 MB | under $0.01 |
| GitHub Actions | about 30 monitor runs (about 10 min each) plus deploys | free on a public repository |
| **Total** | | **about $1 to $2 per month** |

Nothing is always on: no minimum instances, VMs, clusters, databases or endpoints. To stop all costs,
delete the service (`gcloud run services delete vibespace-api --region us-east1`) and the alert policies.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `deploy.sh` stops at step 2 "champion bundle" | No access to the model registry: `gcloud auth login` (locally) or check WIF variables (CI). `pull_champion.py --print-version` shows what it resolves |
| Step 3: `hash mismatch` during the build | The processed files do not match `Data-Pipeline/dvc.lock`; run `dvc pull` for the four files (deploy.sh installs DVC into `build/dvc-venv` automatically) |
| Smoke test fails: `/health` 503 or the revision never becomes ready | `/health` answers 503 until the model, catalog and encoder are loaded; a load error stops the container (traceback in `gcloud logging read 'resource.labels.service_name="vibespace-api" AND severity>=ERROR' --limit 5`). A healthy start logs `startup complete` with `startup_seconds`. Traffic stays on the previous revision |
| Smoke test fails on `model-info` | The image serves another version than the one pulled (stale `assets/model`); rebuild without `--skip-build` |
| First request after idle is slow (about 20 s) | Cold start after scale to zero (model and encoder load). Expected with min instances 0; the uptime check keeps it warm most of the time |
| `gcloud run revisions delete` says the latest created revision cannot be deleted | Cloud Run keeps the newest revision as the service template. Create a clean one first: `gcloud run services update vibespace-api --region us-east1 --remove-env-vars VIBESPACE_FAIL_HEALTH --no-traffic`, then delete the old one |
| Manual rollback | `gcloud run revisions list --service vibespace-api --region us-east1`, then `gcloud run services update-traffic vibespace-api --region us-east1 --to-revisions <revision>=100` (only the 3 newest images are kept) |
| `gcp_setup_deploy.sh`: `SERVICE_DISABLED cloudresourcemanager.googleapis.com` | gcloud is using application-default credentials that name a quota project, so the IAM calls are billed to your project. Log in normally with `gcloud auth login`, or enable the API with `gcloud services enable cloudresourcemanager.googleapis.com` |
| Monitor says `insufficient_data` | Fewer than 200 `/predict` requests in the window; run it with `--since` or wait for more traffic |
| Monitor fails with `PERMISSION_DENIED` on logging | The identity needs `roles/logging.viewer` (granted to `vibespace-ci` by `gcp_setup_deploy.sh`) |
| `ImportError: infer_dtype_from_object` | Evidently imported with pandas 3; use `.venv-monitor` (`requirements-monitor.txt`) |
| macOS: segmentation fault (exit 139) in tests or `monitoring.decay` | Two OpenMP runtimes (PyTorch and LightGBM). `pytest.ini` loads the Model-Pipeline OpenMP plugin; the CLIs call `ensure_single_openmp()` |
| `act`: setup-python fails with `Cannot mkdir: Function not implemented` | Do not pass `--container-architecture linux/amd64` on Apple silicon; run the native image |

---

## Limitations

- **Drift does not fix itself by retraining.** Retraining uses the labelled data in DVC. If live inputs
  drift but no new labelled data exists, model-train produces a similar model. The issue still tells the
  team that the inputs have moved.
- **Decay needs new labels.** Movie DNA labels come from the Data-Pipeline. Without a new data version,
  decay cannot be measured. It is reported as "no new labelled data", not as healthy.
- **Monitoring needs volume.** Drift is judged only with at least 200 `/predict` requests in 7 days. With
  little real traffic, most daily runs return `insufficient_data`.
- **Cold starts.** Scaling to zero keeps costs near zero but makes the first request take about 20 s.
- **Rollback depth.** The image repository keeps the 3 newest images, so a manual rollback can go back at
  most 3 builds. Older revisions can still be redeployed by rebuilding their version
  (`deploy.sh --version <v>`).
- **Mood mapping v1 is hand-curated.** Mood targets come from example movies, not from user feedback.
  Session learning, group rooms and personalised ranking (root README, Models 2 and 3) are future work.
- **Public, unauthenticated API.** It has no rate limiting beyond Cloud Run's maximum of 2 instances with
  concurrency 10.

---

## Folder layout

```text
Deployment/
├── app/                    FastAPI service: main.py (routes, middleware), model.py (champion + encoder),
│   │                       recommend.py (moods, MMR), schemas.py, logging_utils.py, settings.py
│   └── static/index.html   web page
├── configs/                serving.yaml, mood_mapping_v1.yaml, monitoring.yaml
├── scripts/                build-time: pull_champion, download_encoder, build_catalog_dna, build_reference,
│                           check_parity, build_mood_mapping, common
├── deploy/                 gcp_setup_deploy.sh, deploy.sh, smoke_test.sh, stage_context.sh, cloudbuild.yaml,
│   │                       helpers.py, setup_monitoring.sh, monitoring_api.py
│   └── monitoring/         dashboard, alert policy, uptime check and channel definitions (JSON)
├── monitoring/             monitor.py, drift.py, decay.py, features.py, notify.py, simulate_traffic.py,
│                           demo_inputs.py
├── tests/                  offline tests (fixtures/factory.py: fake encoder, tiny champion, synthetic data)
├── docs/                   video_script.md, requirements_checklist.md, after_push.md
├── Dockerfile              base -> build (assets, parity) -> runtime (non-root, offline)
└── requirements*.txt       serving (pinned), dev, monitor (Evidently, pandas 2.3)
```
