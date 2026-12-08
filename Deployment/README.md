# VibeSpace Deployment: serving API, CI/CD, monitoring and retraining

The Movie DNA champion from [`Model-Pipeline/`](../Model-Pipeline/) is served as a public HTTPS API and web
page on **Google Cloud Run** (`vibespace-api`, project `vibespace-mlops`, region `us-east1`). Releases go
through a no-traffic-first rollout with an automatic smoke test and rollback. Cloud Monitoring watches the
service, and a daily drift and decay monitor starts retraining when the data moves.

**Live service:** <https://vibespace-api-jx7ktsdmqa-ue.a.run.app> (web page at `/`, API docs at `/docs`)

**Staging (API v1 + v2):** <https://vibespace-api-staging-jx7ktsdmqa-ue.a.run.app> (see [API v2](#api-v2-contract-c4);
platform in [`infra/terraform/`](../infra/terraform/README.md))

| Item | Value |
|---|---|
| Model served | `v20261205-175732-d85759e` (MLP, validation MAE 0.155, test MAE 0.156, test Spearman 0.709); two-tower `v20261205-072351-da68598`, ranker `v20261205-181122-d85759e` |
| Catalog | 61,404 movies in Cloud SQL `movies` (60,716 on the deck, 28,776 with a playable trailer); Model 1 trained on 13,666 |
| Image | `us-east1-docker.pkg.dev/vibespace-mlops/vibespace-images/vibespace-api:<version>-<commit>`, 0.65 GB compressed / 1.9 GB unpacked |
| Startup | 4.0 s locally (model load 1.2 s); 19 s on a Cloud Run cold start (1 vCPU, CPU boost) |
| Latency | `/predict` p50 21 ms / p95 28 ms in the container; about 150 ms end to end from a laptop |
| Scaling | min 0 / max 2 instances, concurrency 40 (10 before Part 5b; the app's page loads send parallel bursts), 1 vCPU, 2 GiB; scales to zero (no cost when idle) |

The API and the web page are run by the VibeSpace team.

---

## Contents

- [Architecture](#architecture)
- [Why Cloud Run](#why-cloud-run)
- [API](#api)
- [API v2 (contract C4)](#api-v2-contract-c4)
- [How the parts work](#how-the-parts-work)
- [Replicate from scratch (Cloud Shell)](#replicate-from-scratch-cloud-shell)
- [Local development](#local-development)
- [Canary rollout](#canary-rollout)
- [Production wiring and feature flags](#production-wiring-and-feature-flags)
- [CI/CD workflows](#cicd-workflows)
- [Monitoring, drift and retraining](#monitoring-drift-and-retraining)
- [Notifications](#notifications)
- [Load test](#load-test)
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
    MT -->|promoted: gh workflow run| DY
    DY -->|pull champion| REG
    DY -->|dvc pull| DVC
    DY --> CB --> AR -->|revision, no traffic, tag| CR
    DY -->|smoke test tagged URL, canary 10% / 50% / 100% or roll back| CR
    CR --> LOG
    CR --> MON
    MON -->|email| E(["team alert channel"])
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

## API v2 (contract C4)

API v2 adds Tinder-style swipe sessions, long-term taste profiles and group rooms under `/v2`, on top of the
v1 endpoints above (which keep working unchanged). The contract is the committed
[`openapi.json`](openapi.json) (OpenAPI 3.1, version `2.0.0`); a test fails whenever the code and the file
drift apart, and schemathesis checks every `/v2` operation against it.

**Staging:** <https://vibespace-api-staging-jx7ktsdmqa-ue.a.run.app> (`/docs`, `/v2/health`). Production
`vibespace-api` does not serve v2 yet: without `DATABASE_URL` every `/v2` route answers `503 unavailable`.

### Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/v2/health` | public | Database, Redis, catalog version and size, active retriever / ranker plug-ins (`503` when degraded) |
| GET | `/v2/moods` | optional | Target moods and current moods (same shape as v1 `/moods`) |
| GET | `/v2/movies/{movie_id}` | optional | One movie with its Movie DNA, poster and trailer |
| POST | `/v2/sessions` | required | Start a solo session for a mood (optional current mood, filters, `k`); returns the first cards |
| GET | `/v2/sessions/{session_id}/cards` | required | Next cards (`k` 1 to 30, default 10); never repeats a swiped movie |
| POST | `/v2/sessions/{session_id}/swipes` | required | `like`, `love` or `skip` one card; updates the session and profile, returns the next cards. Idempotent: the same swipe again is a safe retry (`replayed: true`), a different action on the same movie is `409` |
| GET | `/v2/me` | required | Profile (running mean DNA of liked movies, `n_likes`, history weight) and counts |
| GET | `/v2/me/likes` | required | Liked and loved movies, newest first (`page_size` 1 to 100, `page_token`) |
| DELETE | `/v2/me` | required | Delete the account and everything that belongs to it (`204`) |
| POST | `/v2/rooms` | required | Open a group room (6-character code, up to 8 members) |
| POST | `/v2/rooms/{code}/join` | required | Join (idempotent) and get your cards |
| POST | `/v2/rooms/{code}/swipes` | required | A member's swipe; room swipes do not change long-term profiles |
| GET | `/v2/rooms/{code}/results` | required | Movies ranked by the group fairness score, with every member's match |

**Auth.** `Authorization: Bearer <Firebase ID token>` (project `vibespace-mlops`; Google sign-in on the web
app). The API verifies the token with the Firebase Admin SDK (signature, expiry, revocation) and creates the
user row on the first call. A token on a public route is optional and only raises the rate limit.
Custom-token sign-ins (no Google account) are accepted only for uids starting `smoke-` or `loadtest-`: the
staging smoke test and the load test use them.

**Errors.** Every `/v2` error has one shape, with a stable code:
`{"error": {"code": "...", "message": "...", "details": ...}, "request_id": "..."}`. Codes: `bad_request`
(400, malformed JSON), `unauthenticated` (401, with `WWW-Authenticate: Bearer`), `forbidden` (403),
`not_found` (404; malformed ids also answer 404), `conflict` (409), `validation_error` (422, including
unknown query parameters), `rate_limited` (429, with `Retry-After`), `unavailable` (503), `internal` (500).

**Rate limits** (Redis, shared by all instances): 60 requests / minute per signed-in user and 20 / minute per
client IP without a token on `/v2`; 300 / minute per IP on v1 `POST /predict` and `/recommend`. Limited
responses carry `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset`.

**CORS.** `https://vibespace-web.web.app`, `https://vibespace-web.firebaseapp.com` (Firebase Hosting, Part 5)
and `http://localhost:5173` (Vite dev server); methods GET, POST, DELETE; no cookies.

```bash
URL=https://vibespace-api-staging-jx7ktsdmqa-ue.a.run.app
TOKEN=...   # a Firebase ID token (web app sign-in, or: python deploy/staging.py users create --count 1 --file u.json)

curl -s $URL/v2/health
curl -s -X POST $URL/v2/sessions -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"mood": "cozy", "current_mood": "stressed", "filters": {"languages": ["en"], "max_runtime": 130}, "k": 5}'
# {"session_id":"…","cards":[{"movie_id":…,"title":"…","match_score":0.95,"rank_score":0.95,
#   "why":[…],"poster_url":"…","trailer_url":"…"}, …],"meta":{"retrievers":["dna_knn"],"ranker":"score",…}}
curl -s -X POST $URL/v2/sessions/<session_id>/swipes -H "Authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"movie_id": 862, "action": "love"}'
curl -s $URL/v2/me -H "Authorization: Bearer $TOKEN"
```

### How recommendations work

```text
mood target (+ current-mood caps)
  -> query vector q = caps((1 - h) s + h p)       s: session vector, p: profile DNA, h = n / (n + 5)
  -> candidates: pgvector DNA-KNN top 100 (HNSW, iterative scan) U two-tower top 200 (C3, RETRIEVER=two_tower)
  -> filters: has DNA, language, runtime, excluded genres, already swiped, at least 50 TMDB votes
  -> ranker: score = 1 - weighted DNA distance (+ small quality tie-break), or LightGBM LambdaRank (C3, RANKER=lightgbm)
  -> MMR (lambda 0.7) for variety -> cards with "why" (the 3 dimensions that contribute most)
```

- **Session.** Starts at the mood target. like: `s <- s + 0.3 (m - s)`; love: `s <- s + 0.5 (m - s)`;
  skip: `s <- s - 0.15 (m - s)`, clipped to [0, 1] (`m` is the swiped movie's DNA). Sessions and rooms live in
  Redis for 24 hours (refreshed on every swipe); concurrent swipes on one session never lose an update
  (optimistic `WATCH`/`MULTI` with retries).
- **Profile.** Running mean DNA of every liked and loved movie in Postgres. Its weight grows with history
  (`h = n / (n + 5)`); a new user gets the mood target alone.
- **Rooms.** Each member keeps a personal vector. Results score each candidate by
  `mean match - 0.5 * max(0, 0.5 - min match)`, so a movie one member would hate drops. Explicit room
  swipes nudge that member's match (love +0.15, like +0.10, skip -0.30).
- **Plug-ins and fallbacks.** The two-tower retriever and the LightGBM ranker load from Part 3's bundles when
  `RETRIEVER` / `RANKER` and their bundle folders are set. A missing bundle, a failing plug-in or an
  unreachable registry never fails a request: the DNA retriever and the score ranker stand in, and the
  fallback is reported in `meta.fallbacks` and in `/v2/health`.
- **Catalog.** `scripts/load_catalog.py` loads C1 (catalog) + C2 (catalog DNA from the registry) + C3 (two-tower
  movie vectors) into Postgres, falling back to the labelled DNA when C2 is not published. It writes a
  content-hashed `catalog_versions` row and skips the load when nothing changed; running instances pick up a
  new version within 5 minutes. On staging: 13,666 movies, DNA from C2 `v20261123-005112-62822a4`, tower
  vectors from C3 `v20261205-040430-d961f28`.

**Data model** (Alembic migration `0001`): `users`, `profiles`, `movies` (`dna vector(12)` with an HNSW
index, `tower vector`), `catalog_versions`, `sessions`, `swipes` (unique per session and movie), `rooms`,
`room_members`, `room_swipes`. Deleting a user cascades to everything they own.

### Configuration

Defaults live in [`configs/v2.yaml`](configs/v2.yaml); every value below can be overridden by an environment
variable. Secrets come from Secret Manager on Cloud Run and from local `.env` files (never committed) elsewhere.

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | unset (v2 off) | Postgres URL; enables v2. Cloud Run: `postgresql+asyncpg://…@/vibespace?host=/cloudsql/<instance>` (secret `vibespace-db-url`) |
| `REDIS_URL` | unset (in-memory, dev only) | Sessions, rooms and rate limits (secret `vibespace-redis-url`, Upstash, TLS) |
| `FIREBASE_PROJECT_ID` / `GOOGLE_CLOUD_PROJECT` | unset | Project whose ID tokens are accepted |
| `FIREBASE_AUTH_EMULATOR_HOST` | unset | Local Firebase Auth emulator (never set on Cloud Run) |
| `VIBESPACE_V1` | `on` | `on`, `off`, or `auto` (v1 only when its model assets exist; staging uses `auto`) |
| `VIBESPACE_ENV` | `dev` | Environment name in logs and `/v2/health` |
| `RETRIEVER` / `TWO_TOWER_BUNDLE_DIR` | `dna` / unset | `two_tower` adds the C3 retriever when its bundle folder exists |
| `RANKER` / `RANKER_BUNDLE_DIR` | `score` / unset | `lightgbm` uses the C3 ranker when its bundle folder exists |
| `RATE_LIMITS_ENABLED` | `true` | Turn the limits off (tests only) |
| `RATE_LIMIT_AUTHENTICATED` / `RATE_LIMIT_ANONYMOUS` / `RATE_LIMIT_V1` | `60/minute` / `20/minute` / `300/minute` | Limits |
| `CORS_ALLOW_ORIGINS` | the three origins above | Comma-separated list |
| `TRACING` / `TRACE_SAMPLE_RATIO` | `off` / `0.1` | `cloud_trace` (staging) or `console`; FastAPI, SQLAlchemy and Redis spans |
| `VIBESPACE_CONFIG_DIR` | `configs/` | Folder with `v2.yaml` |

### Local development

```bash
cd Deployment
make install            # .venv with the serving + dev requirements (CPU PyTorch)
make dev                # Postgres + pgvector, Redis, Firebase Auth emulator and the API on http://localhost:8080
                        # (migrations and the catalog load first: the DVC catalog when Data-Pipeline/data/processed
                        #  has it, else a synthetic fixture)
make dev-services       # only the three services; then `make migrate load-catalog serve` runs the API from .venv
make dev-down           # stop everything and delete the database volume
make lint               # ruff, ruff format --check, mypy (app.v2)
make test               # unit + contract tests on fakes; the integration tests also run when `make dev-services` is up
make test-integration   # integration tests only (fails when the services are down)
make openapi            # regenerate openapi.json after an API change (the tests fail until you do)
```

Emulator tokens for local calls: sign up a user against the emulator
(`POST http://localhost:9099/identitytoolkit.googleapis.com/v1/accounts:signUp?key=fake` with an email and a
password) and send its `idToken`.

**Tests.** Unit and API tests run offline on fakes (in-memory repository, fakeredis, a fake token verifier);
schemathesis drives every `/v2` operation from `openapi.json` (valid and invalid inputs, every documented
status, no 5xx). Integration tests (`tests/integration`) run the migrations up and down, the repository,
pgvector recall against brute force, the Redis store and the full flow with Firebase emulator tokens against
the docker-compose services. Coverage on `app` and `scripts` is above 95%.

### Typed client for Part 5

Generate the web app's client from the committed contract, not from a running server:

```bash
npx openapi-typescript Deployment/openapi.json -o web/src/api/schema.d.ts   # types only, use with openapi-fetch
# or a full client: npx @hey-api/openapi-ts -i Deployment/openapi.json -o web/src/api
```

Regenerate whenever `openapi.json` changes. Operation ids are stable FastAPI names (for example
`create_session_v2_sessions_post`); errors always use the `ErrorResponse` schema.

### Staging deploy

`bash deploy/deploy_staging.sh` (or the `deploy-staging` workflow) builds the image into
`vibespace-images/vibespace-api-staging`, runs the migrations and the catalog loader through the Cloud SQL Auth
Proxy (pinned and checksum-verified), deploys a new `vibespace-api-staging` revision (image only: Terraform
owns the rest of the service) and smoke tests v1 and v2. The v2 smoke test signs in a fresh `smoke-*`
Firebase test user (custom token signed by the `vibespace-smoke` service account through IAM, no key file),
walks session, swipe, cards, profile, likes and a room, and deletes the user. `--dry-run` prints the plan.
Infrastructure: [`infra/terraform/README.md`](../infra/terraform/README.md).

**Load test** (`make load-test`): Locust, 50 users for 5 minutes against staging, run from a laptop. Each user
signs in as a throwaway `loadtest-*` test user, which is deleted afterwards. Every user waits 1 to 3 s between
actions:
- new session ×1
- swipe ×8
- cards ×2
- profile, likes, movie and room ×1 each

Results on 2026-12-05 (staging: max 2 instances, concurrency 40; Cloud SQL `db-f1-micro`):

| Run | Change before the run | Requests | Errors | req/s | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| 1 | none | 4,872 | 0 | 16.3 | 1.3 s | 2.1 s | 2.6 s |
| 2 | rate-limit Redis calls moved off the event loop | 4,853 | 0 | 16.2 | 350 ms | 4.8 s | 6.4 s |
| 3 | 23 → 13 database round trips per swipe | 5,211 | 1 (0.02%) | 17.4 | 550 ms | 3.5 s | 4.9 s |

**How to read it:**
- **Run 1** queued on the event loop: slowapi's synchronous Redis calls took about 45 ms per request, with the CPU at 37%.
- **Runs 2 and 3** show the real limit, the database tier. While the shared-core `db-f1-micro` still has CPU burst, the API serves about 24 req/s at a p50 of about 185 ms and a p95 of about 400 ms, measured server-side over the first ~100 s of run 3. Then the database is capped near its baseline CPU, and requests wait on it.
- **The run 3 error** was a Cloud Run 500 ("waiting too long for an available instance"). It happened while a second instance was starting, which takes about 40 s.
- **For sustained traffic**, raise the database tier (`db_tier` in `infra/terraform`; `db-g1-small` is about +$17/month). That is the owner's budget call.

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
8. Traffic: if the smoke test passes, the canary moves traffic in steps (see [Canary rollout](#canary-rollout)).
   If the smoke test fails, traffic stays on the previous revision and the script exits with 1; a canary
   breach sends traffic back to the previous revision and exits with 3.

The result is written to `deploy/last_deploy.json`. Useful options:

- `--if-changed`: do nothing when the live `/model-info` already serves the champion.
- `--dry-run`: print the plan without changing anything.
- `--no-canary`: shift 100% right after the smoke test (the first deployment of a new service always does).
- `--version`, `--skip-build --image-tag`, `--set-env`, `--tag`.

**Rollback (tested 2026-12-02).** A deliberately broken TEST revision (`--set-env VIBESPACE_FAIL_HEALTH=1
--tag test-broken`) was deployed. Its `/health` returned 503, so the smoke test failed and the script exited
with 1. `vibespace-api-00001-xux` kept 100% of the traffic the whole time. The TEST tag and revision were
removed afterwards.

---

## Replicate from scratch (Cloud Shell)

This deploys VibeSpace v2.1 (tag [`v2.1`](https://github.com/nikhilsk98/VibeSpace/releases/tag/v2.1)) on a fresh
machine or in Google Cloud Shell. The live service is https://vibespace-api-jx7ktsdmqa-ue.a.run.app.

**Prerequisites:**
- `gcloud`, git, curl, and Python 3.10+ with `venv`. Cloud Shell has all of them. On a bare machine or a
  `google/cloud-sdk:slim` container, run `apt-get update && apt-get install -y git curl python3 python3-venv`.
- Docker is optional. Images are built by Cloud Build, and `deploy.sh` installs DVC into `Deployment/build/dvc-venv`
  itself.

**Permissions:**

| Task | Roles needed |
|---|---|
| Read-only verification (step 4) | none: the URLs are public |
| Deploy into the existing project `vibespace-mlops` (steps 2–4) | `run.admin`, `iam.serviceAccountUser` on `vibespace-run`, `cloudbuild.builds.editor`, `artifactregistry.reader` on `vibespace-models`, `storage.objectViewer` on `gs://vibespace-model-registry-nsk` and `gs://vibespace-dvc-nsk`, `secretmanager.secretAccessor`, `cloudsql.client` |
| Set up a new project (steps 0–1) | project Owner |

**Secrets** (names only; values live in Secret Manager and are mounted on Cloud Run):
`vibespace-db-url`, `vibespace-redis-url`, `vibespace-tmdb-key`, `vibespace-omdb-key`. Terraform creates the first
two. Create the API keys once with `printf %s "$KEY" | gcloud secrets create vibespace-tmdb-key --data-file=-`, and
the same for `vibespace-omdb-key`.

```bash
git clone https://github.com/nikhilsk98/VibeSpace.git && cd VibeSpace && git checkout v2.1
gcloud config set project vibespace-mlops        # or your own project
# the canary step (deploy/canary.py) needs PyYAML; deploy.sh uses Deployment/.venv when it exists
python3 -m venv Deployment/.venv && Deployment/.venv/bin/pip install -q pyyaml

# 0. New project only: the platform (Cloud SQL, Redis, secrets, staging, Firebase) as code. See infra/terraform/README.md.
#    The existing project already has it: skip to step 1.
#    (cd infra/terraform && terraform init && terraform apply)

# 1. APIs, service accounts, least-privilege IAM, build staging bucket (idempotent)
bash Deployment/deploy/gcp_setup_deploy.sh

# 2. One command: pulls the current champions from the registry (movie DNA, catalog DNA, two-tower, ranker; checksums
#    verified), builds the image, runs migrations, loads the catalog, deploys with no traffic, smoke test, then the
#    canary 10% -> 50% -> 100% (about 30 min). Preview it first with --dry-run (changes nothing).
bash Deployment/deploy/deploy.sh --dry-run
bash Deployment/deploy/deploy.sh

# 3. Dashboard, log-based metrics, alert policies, uptime check, alert channel (idempotent)
bash Deployment/deploy/setup_monitoring.sh --email <team alert address>
```

**4. Verify:**

```bash
URL=$(gcloud run services describe vibespace-api --region us-east1 --format='value(status.url)')
# or URL=https://vibespace-api-jx7ktsdmqa-ue.a.run.app for read-only verification without gcloud access
curl -s $URL/api/health                      # {"status":"ok", ... model_versions}
curl -s $URL/model-info                      # movie_dna, two_tower, ranker, catalog_dna versions; retriever two_tower, ranker score
curl -s -X POST $URL/api/recommendations -H 'Content-Type: application/json' \
  -d '{"moods":["cozy","laughing","thoughtful"],"count":5}' \
  | python3 -c 'import json,sys;[print(c["match_percent"],c["title"]) for c in json.load(sys.stdin)["cards"]]'
open "$URL" 2>/dev/null || echo "Open $URL in a browser: Find my movie -> pick moods -> swipe -> match"
```

`gcp_setup_deploy.sh` creates or grants:

| Identity | Roles (scope) | Why |
|---|---|---|
| `vibespace-run` (runtime service account) | none from this script; Terraform (`infra/terraform/iam.tf`) adds `cloudsql.client`, `cloudtrace.agent` and `secretmanager.secretAccessor` on its secrets | reach Cloud SQL, write traces, read its secrets |
| Cloud Build service account | `artifactregistry.writer` (repo `vibespace-images`), `logging.logWriter`, `storage.objectViewer` (bucket `vibespace-mlops_cloudbuild`) | push images, write build logs, read the uploaded source |
| `vibespace-ci` (GitHub Actions, keyless WIF) | `run.developer` (project), `logging.viewer` (project), `iam.serviceAccountUser` (only on `vibespace-run`), `artifactregistry.writer` (repo `vibespace-images`) | deploy revisions, read request logs for the monitor, act as the runtime account, push images |

The script does not create any keys. It also creates the source staging bucket `gs://vibespace-mlops_cloudbuild`,
which deletes objects after 7 days. A clean-container run of these steps is recorded in
[`docs/fresh_environment_run.md`](docs/fresh_environment_run.md).

---

## Local development

```bash
cd Deployment
python3.11 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/pip install --no-deps -e ../Model-Pipeline

.venv/bin/python -m pytest              # v1 + v2 tests, offline (fakes), coverage >= 85% (API v2: see `make` targets)
.venv/bin/ruff check . && .venv/bin/ruff format --check .
shellcheck deploy/*.sh && actionlint ../.github/workflows/*.yml

# run the real image locally (needs the processed data: dvc pull in Data-Pipeline)
.venv/bin/python scripts/pull_champion.py                 # into assets/model
bash deploy/stage_context.sh build/context
docker build -t vibespace-api:local build/context
docker run --rm -p 8080:8080 vibespace-api:local          # http://localhost:8080
```

The drift monitor needs its own environment, because Evidently 0.7 does not support pandas 3 yet:
`python3.11 -m venv .venv-monitor && .venv-monitor/bin/pip install -r requirements-monitor.txt`.

---

## Canary rollout

After the smoke test passes, [`deploy/canary.py`](deploy/canary.py) (settings in
[`configs/canary.yaml`](configs/canary.yaml)) moves the traffic in steps and judges every step before going on:

| Step | Candidate traffic | Watch |
|---|---|---|
| 1 | 10% | 10 minutes |
| 2 | 50% | 10 minutes |
| 3 | 100% | promoted |

Signals in every watch window, compared with thresholds and with the stable revision:

| Signal | Source | Breach |
|---|---|---|
| 5xx share | probes of the candidate tag URL (`/health`, `/moods`, `/recommend`, header `X-VibeSpace-Simulation: canary`) and Cloud Monitoring `request_count` per revision | > 5%, or > stable + 2 points (at least 20 requests) |
| p95 latency | probes, and Cloud Monitoring `request_latencies` per revision | > 3 s, or > 1.5 x stable |

The watch window ends early on a clear probe breach. Any breach sets 100% back on the stable revision
(`gcloud run services update-traffic --to-revisions <stable>=100`), removes the candidate tag, records
`canary_rolled_back` in `last_deploy.json` and exits with 3; `deploy.yml` then opens the issue
"Canary rolled back: <reason>". Cloud Monitoring signals need `roles/monitoring.viewer`; without it the canary
runs on probes alone and reports `monitoring: unavailable`. Canary probe traffic is excluded from drift data.
Overrides: `CANARY_STEPS="10,50,100"`, `CANARY_WATCH_SECONDS`, `CANARY_PROBE_INTERVAL_SECONDS`.

**Canary rollback drill (2026-12-04, production `vibespace-api`).** A TEST revision was built from this
branch and deployed through the normal flow with a fault switch that exists only for drills:
`bash Deployment/deploy/deploy.sh --tag canary-drill --set-env VIBESPACE_FAULT_RATE=0.5 --set-env
VIBESPACE_FAULT_AFTER_REQUESTS=10` (and `CANARY_WATCH_SECONDS=180`). The switch answers 500 for every second
non-health request after the first 10, so the smoke test passes and only the canary can catch it.

| Stage | Result |
|---|---|
| Smoke test on `canary-drill---vibespace-api-...run.app` (revision `vibespace-api-00010-zay`) | all 6 checks passed |
| Canary step 10% | 21 probes, 4 answered 5xx (19.0%): breach "probes: 5xx rate 19.0% > 5%"; the window ended early |
| Rollback | 100% back on `vibespace-api-00008-nak`, tag `canary-drill` removed, `deploy.sh` exit code 3 |
| Issue text (`monitoring/notify.py`) | "Canary rolled back: 10% step: probes: 5xx rate 19.0% > 5% (4/21)" |

`VIBESPACE_FAULT_RATE` (0 to 1) and `VIBESPACE_FAULT_AFTER_REQUESTS` are off by default and never set by
the workflows.

---

## Production wiring and feature flags

The image build pulls every champion the registry has (`scripts/pull_recsys.py`, run by `deploy.sh` step 2):

| Component | Champion pointer | Into the image | Missing |
|---|---|---|---|
| Movie DNA model (C2) | `champion.json` | `assets/model/` | the build stops |
| Catalog DNA (C2) | `catalog/current.json` (SHA-256 checked) | `assets/recsys/catalog/catalog_dna_c2.parquet` | the catalog DNA predicted at build time is used |
| Two-tower (C3) | `recsys/two_tower/champion.json`, package `two-tower`, movie vectors | `assets/recsys/two_tower/` | `RETRIEVER` falls back to `dna` |
| Ranker (C3) | `recsys/ranker/champion.json`, package `ranker` | `assets/recsys/ranker/` | `RANKER` falls back to `score` |

A pointer that exists but whose files fail a checksum stops the build. The versions and every fallback reason
are in `assets/recsys_manifest.json`, in the startup log line and in `GET /model-info` under `recsys`:

```json
"recsys": {"retriever": "dna", "ranker": "score", "requested_retriever": "two_tower", "requested_ranker": "lightgbm",
           "versions": {"catalog_dna": null, "two_tower": null, "ranker": null},
           "fallbacks": ["two-tower bundle missing from the image; RETRIEVER falls back to dna", "..."]}
```

| Variable | Default | Meaning |
|---|---|---|
| `RETRIEVER` | `dna` (`two_tower` set by `deploy.sh`) | `two_tower` or `dna` (automatic fallback to `dna`); also read by API v2 |
| `RANKER` | `score` (also what `deploy.sh` sets in v2.1) | `lightgbm` or `score` (automatic fallback to `score`); also read by API v2. v2.1 keeps LightGBM off: the C3 ranker orders the deck by viewing history and ignores tonight's mood, so the match meter does not fill. Request-time plugin failures are listed in `/model-info` `runtime_fallbacks` |
| `VIBESPACE_LOG_SALT` | `vibespace` | salt of the hashed user id in swipe events |
| `VIBESPACE_FAULT_RATE`, `VIBESPACE_FAULT_AFTER_REQUESTS` | off | canary drills only (see above) |
| `CANARY_STEPS`, `CANARY_WATCH_SECONDS`, `CANARY_PROBE_INTERVAL_SECONDS` | `configs/canary.yaml` | canary overrides for `deploy.sh` |

**Catalog in PostgreSQL / pgvector.** The catalog is loaded by Part 4's
[`scripts/load_catalog.py`](scripts/load_catalog.py) into the API v2 tables `movies` (`dna vector(12)` with an
HNSW index, `tower vector`) and `catalog_versions` (see "Catalog" in the API v2 section). It joins C1, C2 (the
catalog DNA behind `catalog/current.json`, sha256-checked, else the labelled + predicted DNA) and C3 (two-tower
movie vectors); a re-run with the same content changes nothing. `DATABASE_URL` comes from Secret Manager in
production and is never printed.

```bash
cd Deployment
.venv/bin/python scripts/load_catalog.py --dry-run                      # C1 + C2/C3 from the registry, writes nothing
.venv/bin/python scripts/load_catalog.py --dry-run --no-registry \
  --processed-dir ../Data-Pipeline/data/processed                       # offline: labelled + predicted DNA
.venv/bin/python scripts/load_catalog.py --dry-run --no-registry \
  --dna-file catalog_dna_<version>.parquet --tower-dir <two-tower bundle> # local C2 / C3 files
DATABASE_URL=postgresql+asyncpg://... .venv/bin/python scripts/load_catalog.py
```

`deploy/deploy_staging.sh` runs it on every staging deploy (step 5, through the Cloud SQL Auth Proxy).

**Swipe events and monitoring.** API v2 logs one line per swipe (`event="swipe"`, with `kind` solo/room,
`mood`, `action`, `movie_id`, `position`, `replayed`). The log-based metrics and the recommender quality check
read these lines: like-rate is the share of `like` and `love`, and replayed swipes are counted once.
[`app/events.py`](app/events.py) defines the optional fields the monitoring also understands (session id, hashed
user, retriever/ranker versions, ranker features) and the `session_end` / `room_completed` events; until API v2
logs them, NDCG, the per-version panels, session length and room completions stay empty.

---

## CI/CD workflows

| Workflow | Triggers | What it does |
|---|---|---|
| [`deploy.yml`](../.github/workflows/deploy.yml) | `model-train` finished successfully on `main` (deploys only if the champion changed); push to `main` touching `Deployment/**` except docs; manual run with `force` and `dry_run` | Job **lint and tests** (ruff, offline tests), then WIF login and `deploy.sh --builder docker`: no-traffic revision, smoke test, canary 10% → 50% → 100% with automatic rollback. Writes a job summary, opens the issue "New model deployed: <version>", "Deployment rolled back: <reason>" or "Canary rolled back: <reason>", sends an optional Slack message and uploads `last_deploy.json`, the smoke and canary results |
| [`monitor.yml`](../.github/workflows/monitor.yml) | daily cron `17 7 * * *`; manual run (`since`, `simulation`, `trigger_retraining`) | Copies the model and reference out of the serving image, runs the decay check (DVC data) and the drift monitor (Cloud Logging, Evidently), writes a job summary and uploads the report artifact. On drift or decay it opens "Retraining triggered: <reasons>" and starts `model-train.yml`. Job **recsys**: like-rate, online NDCG@10 and ranker-feature drift from the swipe logs; on a quality drop or drift it opens "Recsys retraining triggered: <reasons>" and starts `recsys-train.yml` (when that workflow exists) |
| [`deploy-staging.yml`](../.github/workflows/deploy-staging.yml) | manual run (`dry_run`, `skip_catalog`); pull requests into `phase4-integration` from `phase4/*` (dry run) | Job **lint and tests** (ruff, mypy, OpenAPI drift check, unit, contract and integration tests against the docker-compose services), then WIF login and `deploy_staging.sh --builder docker`: image, migrations, catalog, new `vibespace-api-staging` revision, v1 + v2 smoke test, job summary. Never touches production |
| [`deployment-ci.yml`](../.github/workflows/deployment-ci.yml) | pull requests into `main` or `v21-integration` touching `Deployment/**`, `Model-Pipeline/**` or `infra/**` | Job **lint, types and tests** (ruff, ruff format, mypy, OpenAPI drift check, unit, contract and integration tests against Postgres + pgvector, Redis and the Auth emulator). Deploys nothing; `deploy.yml` is the only workflow that deploys to production |
| [`model-train.yml`](../.github/workflows/model-train.yml) | Model-Pipeline (unchanged) | Train, validate, bias check, promote; a new champion triggers `deploy.yml` |

Both new workflows have narrow permissions (`deploy.yml`: `contents: read`, `id-token: write`,
`issues: write`; `monitor.yml` adds `actions: write`). Each has a concurrency group, so two deploys never
overlap. Under [`act`](https://github.com/nektos/act) every Google Cloud step is skipped and a dry-run path
runs instead:

- `act workflow_dispatch -W .github/workflows/deploy.yml`
- `act workflow_dispatch -W .github/workflows/monitor.yml`: uses synthetic skewed traffic, gets the decision
  drift, and prints the `gh workflow run model-train.yml` and `gh issue create` commands. The recsys job uses
  synthetic swipes with a like-rate drop, gets `quality_drop`, and prints the `recsys-train.yml` dispatch.
- The artifact upload steps are skipped under `act` (its artifact server does not support `upload-artifact` v7).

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
| Dashboard "VibeSpace API" | requests/s by response class, latency p50/p95, 5xx per minute, instances (active/idle), memory utilisation p95, container startup latency p95; swipes per hour by mood, like-rate by mood, like-rate by retriever/ranker version, like-rate last hour vs 7-day baseline, session length p50/p95, room completions per hour |
| Log-based metrics | `vibespace_swipes` and `vibespace_likes` (labels: mood, action, retriever, retriever_version, ranker, ranker_version), `vibespace_session_length` (distribution of swipes per session, by mood), `vibespace_room_completions`; built from the event lines of [`app/events.py`](app/events.py), simulation traffic excluded |
| Alert: 5xx rate | 5xx share of requests > 5% over 5 minutes (PromQL), severity ERROR |
| Alert: p95 latency | p95 request latency > 3 s over a 10-minute window, severity WARNING |
| Alert: uptime | the `/health` check fails in more than one region for 10 minutes, severity CRITICAL |
| Alert: like-rate | like-rate of the last hour < 0.7 x like-rate of the previous 24 hours, with more than 50 swipes in the hour, severity WARNING. Cloud Monitoring allows at most a 1d1h lookback for PromQL alerts on log-based metrics, so the 7-day-baseline rule runs daily in `monitor.yml` (below) |
| Uptime check | `GET /health` every 5 minutes from Virginia, Oregon and Iowa; must contain `"status":"ok"` |
| Channel | the team alert address (`setup_monitoring.sh --email`, or an existing channel with `--channel`); there is no personal default |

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

**Recommender quality with delayed labels** (`monitoring/recsys_quality.py`, thresholds in
[`configs/recsys_monitoring.yaml`](configs/recsys_monitoring.yaml)). Swipes are the labels the recommender gets
back. The last day is compared with the 7 days before it:

| Check | Rule |
|---|---|
| Like-rate (like or love / all swipes), overall, per mood and per retriever/ranker version | last day < 0.70 x 7-day baseline: `quality_drop` |
| Online NDCG@10 per session (love 2, like 1, skip 0, in served order) | last day < 0.85 x baseline: `quality_drop` |
| Ranker-feature drift (the `features` logged with each swipe) | any PSI > 0.20, or Evidently drifted share >= 0.30: `drift` |
| Minimum data | fewer than 300 swipes in the last day or 1,000 in the baseline: `insufficient_data` |

Decision priority: `quality_drop` > `drift` > `ok`. Local run on a file of events:
`python -m monitoring.recsys_quality --events swipes.jsonl --now 2026-12-04T00:00:00Z --out build/recsys`.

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
| Canary rolled back: <reason> (a canary step breached a threshold, traffic back on the stable revision) | GitHub issue, optional Slack | `deploy.yml` |
| Recsys retraining triggered / Recsys quality drop: <reasons> | GitHub issue, optional Slack | `monitor.yml` (job recsys) |
| 5xx rate, p95 latency, uptime check, like-rate | email to the team alert address | Cloud Monitoring alert policies |

The issue texts come from `monitoring/notify.py`, a standard-library script. Slack posts are skipped unless
the repository secret `SLACK_WEBHOOK_URL` exists. Each issue lists the reasons, the thresholds and a link to
the workflow run with the HTML reports.

---

## Load test

[`loadtest/locustfile.py`](loadtest/locustfile.py) sends the traffic mix of a swiping user (`/recommend`,
`/predict`, `/moods`, `/health`; with `VIBESPACE_ID_TOKEN` also the v2 session flow). Every request carries
`X-VibeSpace-Simulation: load-test`, so monitoring ignores it. [`loadtest/check_results.py`](loadtest/check_results.py)
passes a run when every endpoint has at most 1% failures and a p95 of at most 3 s.

```bash
cd Deployment
python3 -m venv build/loadtest-venv && build/loadtest-venv/bin/pip install -r requirements-loadtest.txt
build/loadtest-venv/bin/locust -f loadtest/locustfile.py --headless -u 50 -r 5 -t 10m --host $URL --csv build/loadtest/prod
.venv/bin/python -m loadtest.check_results build/loadtest/prod_stats.csv
```

Result on production after the canary drill (2026-12-04, 50 users, 10 minutes):

| Endpoint | Requests | Failures | p50 ms | p95 ms | req/s |
|---|---|---|---|---|---|
| GET /health | 1,137 | 0 | 43 | 57 | 1.9 |
| GET /moods | 1,147 | 0 | 44 | 59 | 1.9 |
| POST /predict | 2,224 | 0 | 76 | 100 | 3.7 |
| POST /recommend | 5,577 | 0 | 49 | 66 | 9.3 |
| All | 10,085 | 0 | 49 | 86 | 16.8 |

---

## Costs

Estimated for this project's traffic (demo use, a few deploys per week). Prices are for us-east1 in December 2026.

| Item | Usage | Monthly cost |
|---|---|---|
| Cloud Run | scales to zero; uptime checks (about 26k requests/month) and demo traffic stay inside the free tier (2M requests, 180k vCPU-seconds, 360k GiB-seconds) | about $0 |
| Cloud Build | e2-highcpu-8, about 3.5 minutes per image, about 10 builds/month (a canary deploy adds about 20 minutes of GitHub Actions time, not Cloud Build) | about $0.60 |
| Artifact Registry `vibespace-images` | cleanup policy keeps the 3 newest versions (about 2 GB) | about $0.20 |
| Cloud Logging | well under the 50 GiB/month free allotment | $0 |
| Cloud Monitoring | system metrics and uptime checks are free; 4 alert conditions; 4 log-based metrics (low volume, inside the free monthly allotment) | about $0.40 |
| Cloud Storage (build staging, 7-day lifecycle) | under 100 MB | under $0.01 |
| GitHub Actions | about 30 monitor runs (about 10 min each) plus deploys | free on a public repository |
| **Total** | | **about $1 to $2 per month** |

Nothing in `Deployment/` is always on: no minimum instances, VMs or clusters. Phase 4 adds the Cloud SQL
instance `vibespace-db` (`db-f1-micro`, always on, about $9 to $10 per month; provisioned for the v2 backend)
and two more Cloud Run services that scale to zero (`vibespace-api-staging`, `vibespace-mlflow`). Cost check
on 2026-12-04: billing budget "VibeSpace MLOps budget" $10/month (raised to $25/month on 2026-12-06 for v2.1, alerts
at 50%, 90% and 100%, since Cloud SQL alone is about $9 to $10); no Compute Engine VMs and no Memorystore
(both APIs disabled); all Cloud Run services have minimum instances 0; images 3.4 GB, DVC bucket 1.6 GB,
registry bucket under 1 MB. Cloud SQL is the largest item; a demo-mode hour (`demo_mode.sh on`) adds about $0.10
to $0.20. To stop all costs,
delete the service (`gcloud run services delete vibespace-api --region us-east1`) and the alert policies.

### Demo mode and cold starts (v2.1)

A new instance needs about a minute before it answers (container start and imports about 25 s, the v1 model
about 15 s, the catalog about 6 s, the card facts about 12 s). Startup CPU boost is on for production and staging
(`deploy.sh --cpu-boost`, Terraform `startup_cpu_boost`). With `VIBESPACE_V1=lazy` (staging since v2.1;
production through the next canary) the v1 model loads in a background thread after `/v2` and `/api` are up, so the
app is not held back by a model it does not use; v1 routes answer 503 until it is loaded and `/health` reports
`model_version: "v1-loading"` meanwhile. For a live demo keep one instance warm and switch it back afterwards:

```bash
bash Deployment/deploy/demo_mode.sh on        # min instances 1 on vibespace-api (about $0.10-0.20 per hour)
bash Deployment/deploy/demo_mode.sh off       # back to 0 after the demo
bash Deployment/deploy/demo_mode.sh status    # --service vibespace-api-staging for staging; --dry-run prints only
```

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
- **Mood mapping v1 is hand-curated.** Mood targets come from example movies, not from user feedback. API v2
  adapts to swipes within a session and to a user's likes over time, but the mood targets themselves are not
  learned yet.
- **v1 stays public.** `POST /predict` and `/recommend` need no token (the demo page and the drift simulator use
  them); they are limited to 300 requests / minute per IP. `/v2` needs a Firebase token except on health, moods
  and movie details.

---

## Folder layout

```text
Deployment/
├── app/                    FastAPI service: main.py (routes, middleware), model.py (champion + encoder),
│   │                       recommend.py (moods, MMR), schemas.py, logging_utils.py, settings.py
│   ├── v2/                 API v2: api.py (routes), service.py, config.py, auth.py (Firebase), store.py (Redis),
│   │                       ratelimit.py, errors.py, tracing.py, catalog.py, schemas.py,
│   │                       db/ (SQLAlchemy models, repository), recommend/ (retrievers, rankers, pipeline,
│   │                       session math, fairness)
│   └── static/index.html   web page
├── migrations/, alembic.ini  API v2 database schema (Alembic)
├── openapi.json            contract C4 (generated: make openapi)
├── docker-compose.dev.yml, dev/   local stack (Postgres + pgvector, Redis, Firebase Auth emulator, API)
├── Makefile                dev, test, lint, migrate, load-catalog, openapi, load-test
├── configs/                serving.yaml, mood_mapping_v1.yaml, monitoring.yaml, v2.yaml
├── scripts/                build-time: pull_champion, download_encoder, build_catalog_dna, build_reference,
│                           check_parity, build_mood_mapping, common; load_catalog (v2), export_openapi
├── deploy/                 gcp_setup_deploy.sh, deploy.sh, smoke_test.sh, stage_context.sh, cloudbuild.yaml,
│   │                       helpers.py, setup_monitoring.sh, monitoring_api.py; deploy_staging.sh, staging.py
│   └── monitoring/         dashboard, alert policy, uptime check and channel definitions (JSON)
├── monitoring/             monitor.py, drift.py, decay.py, features.py, notify.py, simulate_traffic.py,
│                           demo_inputs.py
├── tests/                  offline tests (fixtures/factory.py: fake encoder, tiny champion, synthetic data);
│                           v2/ (fakes, API, contract), integration/ (docker-compose services), load/ (Locust)
├── docs/                   video_script.md, requirements_checklist.md, after_push.md
├── Dockerfile              base -> build (assets, parity) -> runtime (non-root, offline)
└── requirements*.txt       serving (pinned), dev, monitor (Evidently, pandas 2.3), load (Locust)
```
