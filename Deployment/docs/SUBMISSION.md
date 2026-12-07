# VibeSpace: model deployment submission

| | |
|---|---|
| Live app and API | <https://vibespace-api-jx7ktsdmqa-ue.a.run.app> (Google Cloud Run `vibespace-api`, `us-east1`) |
| Repository | <https://github.com/nikhilsk98/VibeSpace> |
| Release | tag [`v2.1`](https://github.com/nikhilsk98/VibeSpace/releases/tag/v2.1) (`e7f2cd7`); production revision `vibespace-api-00031-rix` (v2.1 code with the Movie DNA retrained on 2026-12-07) |
| Requirements checklist | [`requirements_checklist.md`](requirements_checklist.md): every guideline item mapped to files, tests and evidence |
| Video | link to be added after recording (shot list: [`video_script.md`](video_script.md)) |

## What is deployed

VibeSpace picks tonight's movie from your mood. You pick up to three moods, swipe trailers, and get a match with
a match percent and a reason. The API serves four models from the model registry:

- **Movie DNA:** scores each movie on mood dimensions.
- **Catalog DNA:** the scored catalog.
- **Two-tower retriever:** finds candidates.
- **Ranker:** orders them. The champion is registered; v2.1 serves the mood score ranker.

The API also serves the web UI. Data lives in Cloud SQL Postgres and Redis, secrets in Secret Manager, and sign-in
uses Firebase Auth.

## How to replicate

Follow [README, Replicate from scratch](../README.md#replicate-from-scratch-cloud-shell). The one command is
`bash Deployment/deploy/deploy.sh`. It pulls the current champions, builds, migrates, loads the catalog, smoke-tests
a no-traffic revision, then runs a canary with automatic rollback. A clean-container run of these steps is in
[`fresh_environment_run.md`](fresh_environment_run.md).

## How monitoring and retraining work

- **Service health:** a Cloud Monitoring dashboard, 3 alert policies (5xx rate, p95 latency, uptime) and an uptime
  check, all with email alerts.
- **Data shift and decay:** `monitor.yml` runs daily. It compares live request features against the champion's
  training data (Evidently data drift, PSI, predicted-DNA shift) and checks decay on newly labelled movies.
- **On drift or decay:**
  1. It opens a "Retraining triggered" issue and starts `model-train.yml` (`recsys-train.yml` for the recommender).
  2. Training validates the new model and runs a bias gate. The new model is promoted only if it is better;
     otherwise the champion stays.
  3. A new champion redeploys through `deploy.yml` with the canary, and the deploy opens "New model deployed".
- **Live evidence:** [`retraining_evidence.md`](retraining_evidence.md), with the run and issue links for each step.

## Where things are

| What | Where |
|---|---|
| Deployment scripts | `Deployment/deploy/` (`deploy.sh`, `canary.py`, `gcp_setup_deploy.sh`, `setup_monitoring.sh`, `smoke_test.sh`) |
| CI/CD | `.github/workflows/` (`deploy.yml`, `deploy-staging.yml`, `deployment-ci.yml`, `monitor.yml`, `model-train.yml`, `recsys-train.yml`) |
| Monitoring and retraining | `Deployment/monitoring/`, `Deployment/configs/monitoring.yaml` |
| Infrastructure as code | `infra/terraform/` |
| Full documentation | [`Deployment/README.md`](../README.md) |
