# Model Deployment Submission Guidelines: requirements checklist (v2.1)

This checklist maps every item of the course guidelines to the files that implement it, the tests that cover it,
and the evidence that it works. Paths are relative to `Deployment/` unless they start with `.github/`, `infra/` or
a top-level folder.

- **Live service:** <https://vibespace-api-jx7ktsdmqa-ue.a.run.app>
- **Release:** tag [`v2.1`](https://github.com/nikhilsk98/VibeSpace/releases/tag/v2.1) (`e7f2cd7`)
- **Recorded:** 2026-12-07

Status: **all applicable items are done.** Section 4 (edge deployment) and criterion 8.3 (edge optimisation) are not
applicable: this is a cloud deployment.

## 2. Cloud vs. edge

| Requirement | Implementation | Evidence |
|---|---|---|
| Cloud or edge; provider and service | **Cloud**: Google Cloud **Cloud Run** service `vibespace-api` in `us-east1`, project `vibespace-mlops`. Postgres on Cloud SQL, Redis, Secret Manager, Firebase Auth. Reasons: [README, Why Cloud Run](../README.md#why-cloud-run) | live URL; `gcloud run services describe vibespace-api --region us-east1` |

## 3. Cloud deployment

| Requirement | Implementation | Tests | Evidence |
|---|---|---|---|
| 3.1 Deployment service and configuration | Cloud Run with 1 vCPU, 2 GiB, concurrency 40, min 0 / max 2 instances and CPU boost. Runtime SA `vibespace-run`, Cloud SQL connector, four Secret Manager secrets, `RETRIEVER=two_tower`, `RANKER=score` (`deploy/deploy.sh` step 6). App: FastAPI `app/` (v1, `/v2`, `/api`), web UI `../frontend/` served by the API. Image: `Dockerfile`. Platform as code: `../infra/terraform/` | `tests/` (524 passed, 97% coverage) | v2.1 went out as `vibespace-api-00027-dej` ([deploy run 47803358406](https://github.com/nikhilsk98/VibeSpace/actions/runs/47803358406)); after the retraining loop `vibespace-api-00031-rix` serves 100% ([deploy run 47816862450](https://github.com/nikhilsk98/VibeSpace/actions/runs/47816862450)) |
| 3.2 Automation: pull the latest model from the registry | `scripts/pull_champion.py` (Movie DNA champion, sha256 checked) and `scripts/pull_recsys.py` (catalog DNA, two-tower and ranker champions) from Artifact Registry + GCS. `deploy/deploy.sh` step 2 | `tests/test_pull_champion.py`, `tests/test_recsys_wiring.py` | `/model-info`: movie_dna `v20261207-115523-e7f2cd7` (retrained and promoted on 2026-12-07), two_tower `v20261205-072351-da68598`, ranker `v20261205-181122-d85759e` |
| 3.2 Automation: deploy or update the service | `deploy/deploy.sh`: build (Cloud Build or buildx), migrations and catalog (`deploy/db_prepare.sh`), deploy with `--no-traffic --tag candidate`, smoke test, then the canary `deploy/canary.py` (`configs/canary.yaml`: 10% → 50% → 100%, judged on Cloud Monitoring + probes, automatic rollback) | `tests/test_deploy_helpers.py`, `tests/test_canary.py` | the v2.1 canary was promoted with no breach; issue [#71](https://github.com/nikhilsk98/VibeSpace/issues/71) |
| 3.2 Automation: monitor and log the deployment status | `deploy/last_deploy.json` (status, revision, smoke checks), `build/canary_result.json`, job summary, issues "New model deployed" / "Deployment rolled back" / "Canary rolled back" (`monitoring/notify.py`) | `tests/test_notify.py` | [#71](https://github.com/nikhilsk98/VibeSpace/issues/71), [#47](https://github.com/nikhilsk98/VibeSpace/issues/47) |
| 3.3 Connection to the repository | `.github/workflows/deploy.yml`: runs on a push to `main` touching `Deployment/**`, when `model-train` / `recsys-train` promote a new champion on `main` (the training job starts it with `gh workflow run`), and by manual dispatch, with keyless Workload Identity Federation. PRs into `main` run `deployment-ci.yml`, `frontend-ci.yml`, `model-ci.yml`, `recsys-ci.yml` and `data-ci.yml`. Staging: `deploy-staging.yml` | actionlint clean | the v2.1 merge ([#70](https://github.com/nikhilsk98/VibeSpace/pull/70)) deployed production by itself |
| 3.4 Replication: environment setup | `deploy/gcp_setup_deploy.sh` (APIs, service accounts, least-privilege IAM, build bucket; idempotent), `../infra/terraform/`, pinned `requirements*.txt` | second run changes nothing | [README, Replicate from scratch](../README.md#replicate-from-scratch-cloud-shell) |
| 3.4 Replication: running the scripts | `deploy/deploy.sh` (one command; `--dry-run` plans every step), `deploy/setup_monitoring.sh` | `--dry-run` of both | clean `google/cloud-sdk:slim` container: [`fresh_environment_run.md`](fresh_environment_run.md) |
| 3.4 Replication: verifying the deployment | `deploy/smoke_test.sh` (health, version, predictions, recommend, moods, web page) and the API v2 smoke test; curl checks in the README (`/api/health`, `/model-info`, `/api/recommendations` with 3 moods, the UI) | `tests/test_deploy_helpers.py` | smoke 8/8 on the candidate; production Playwright 30 passed, 8 skipped |

## 4. Edge deployment

Not applicable: cloud deployment.

## 5. Monitoring and retraining

| Requirement | Implementation | Tests | Evidence |
|---|---|---|---|
| 5.1 Monitoring for model decay and data shift | Decay: `monitoring/decay.py` (new labelled movies, MAE against 1.10 × validation MAE). Recommender quality from delayed labels (swipes). Service health: Cloud Monitoring dashboard `1b736411-e25b-4ce3-a405-67627850a2c3`, 3 alert policies (5xx rate, p95 latency, uptime), uptime check `vibespace-api-health-sbM2_xbwjaY` (`deploy/setup_monitoring.sh`, `deploy/monitoring/*.json`) | `tests/test_decay.py`, `tests/test_monitoring_api.py` | [`retraining_evidence.md`](retraining_evidence.md) |
| 5.2 Detecting data shift | `monitoring/monitor.py` + `monitoring/drift.py`: Evidently `DataDriftPreset` on 9 input features, PSI on 5 key features, predicted-DNA mean shift. Reference: the champion's training and validation rows (`scripts/build_reference.py`). Live features come from structured request logs (`app/logging_utils.py`, `monitoring/features.py`) | `tests/test_monitor.py` | skewed SIMULATION traffic → **drift**: PSI language_group 8.948, runtime 5.186, genre_mix 0.340 ([monitor run 47813810954](https://github.com/nikhilsk98/VibeSpace/actions/runs/47813810954)) |
| 5.3 Thresholds for retraining | `configs/monitoring.yaml`: drifted share ≥ 0.30, PSI > 0.20, DNA mean shift > 0.10, decay MAE > 1.10 × validation, at least 200 requests | `tests/test_monitor.py` | exit codes 0 / 2 / 3 / 4 |
| 5.4 Automated retraining pipeline | `.github/workflows/monitor.yml` (daily cron + manual): drift or decay → `gh workflow run model-train.yml` (train, validate, bias gate, promote only if better); recommender drift → `recsys-train.yml` (two-tower and ranker, quality + bias gates). A new champion triggers `deploy.yml` (canary, rollback); otherwise the existing model stays | actionlint; `act` run of `monitor.yml` | live loop: issue [#73](https://github.com/nikhilsk98/VibeSpace/issues/73) → model-train [run 47814420839](https://github.com/nikhilsk98/VibeSpace/actions/runs/47814420839) (gates passed, promoted) → canary [run 47816862450](https://github.com/nikhilsk98/VibeSpace/actions/runs/47816862450) → [#74](https://github.com/nikhilsk98/VibeSpace/issues/74); kept-champion case: [#72](https://github.com/nikhilsk98/VibeSpace/issues/72); earlier [#42](https://github.com/nikhilsk98/VibeSpace/issues/42) → [#46](https://github.com/nikhilsk98/VibeSpace/issues/46) → [#47](https://github.com/nikhilsk98/VibeSpace/issues/47); full chain in [`retraining_evidence.md`](retraining_evidence.md) |
| 5.5 Notifications | GitHub issues "Retraining triggered", "Drift/decay detected", "Recsys training: …", "New model deployed", "Deployment rolled back" (`monitoring/notify.py`). Cloud Monitoring email to the team alert channel (`setup_monitoring.sh --email`) | `tests/test_notify.py` | [#74](https://github.com/nikhilsk98/VibeSpace/issues/74), [#73](https://github.com/nikhilsk98/VibeSpace/issues/73), [#72](https://github.com/nikhilsk98/VibeSpace/issues/72), [#71](https://github.com/nikhilsk98/VibeSpace/issues/71) |

## 6. Code submission

| Item | Files |
|---|---|
| 6.1 Deployment scripts | `deploy/gcp_setup_deploy.sh`, `deploy/deploy.sh`, `deploy/db_prepare.sh`, `deploy/canary.py`, `deploy/smoke_test.sh`, `deploy/stage_context.sh`, `deploy/cloudbuild.yaml`, `deploy/deploy_staging.sh`, `deploy/demo_mode.sh`, `scripts/pull_champion.py`, `scripts/pull_recsys.py` |
| 6.2 Connection to the repository | `.github/workflows/deploy.yml`, `deploy-staging.yml`, `deployment-ci.yml`, `monitor.yml` (plus `model-train.yml`, `recsys-train.yml`) |
| 6.3 Monitoring and triggering retraining | `monitoring/monitor.py`, `drift.py`, `decay.py`, `features.py`, `notify.py`, `simulate_traffic.py`; `configs/monitoring.yaml`; `scripts/build_reference.py` |
| 6.4 Environment configuration | `Dockerfile`, `.dockerignore`, pinned `requirements*.txt`, `configs/` (`serving.yaml`, `api.yaml`, `v2.yaml`, `canary.yaml`, `monitoring.yaml`), `pyproject.toml`, `pytest.ini`, `ruff.toml`, `../infra/terraform/` |
| 6.5 Logs and monitoring | `app/logging_utils.py` (one JSON line per request, Cloud Logging fields, simulation labels), `deploy/setup_monitoring.sh`, `deploy/monitoring_api.py`, `deploy/monitoring/` (dashboard, 3 alert policies, uptime check, email channel) |

## 7. Video

| Requirement | Plan |
|---|---|
| Fresh environment | Google Cloud Shell ([`video_script.md`](video_script.md)) |
| Setup, deployment scripts, verification | shot list: clone → project → `deploy.sh --dry-run` + the canary in Actions → curl → live UI → Cloud Run and the dashboard → the retraining loop → notifications |
| 5 to 10 minutes | planned 7 to 9 minutes |

## 8. Evaluation criteria

| Criterion | Where it is met |
|---|---|
| 8.1 Correctness and completeness | One command per stage. Smoke test before any traffic, and a canary with automatic rollback. Production checks for v2.1: release checks 0 violations, Playwright 30 passed and 8 skipped, Locust 8,966 requests with 0 failures and p95 380 ms |
| 8.2 Documentation and replication | [README](../README.md) (architecture, replication, curl, CI/CD, monitoring, costs, troubleshooting, limitations); [`fresh_environment_run.md`](fresh_environment_run.md) |
| 8.3 Edge optimisation | not applicable: cloud deployment |
| 8.4 Automated CI/CD | PR checks into `main`, staging deploy, and `deploy.yml` on push to `main` and on new champions; tests gate every deploy |
| 8.5 Logs and monitoring | structured request logs, dashboard, 3 alert policies, uptime check, canary judged on Cloud Monitoring |
| 8.6 Monitoring and retraining | live drift loop with gates (promote if better, otherwise keep the champion): [`retraining_evidence.md`](retraining_evidence.md) |
| 8.7 Video demonstration | [`video_script.md`](video_script.md) |

## Test summary (v2.1)

| Suite | Result |
|---|---|
| Deployment (`python -m pytest`, integration on in CI) | 524 passed, 1 skipped; coverage 97% (minimum 85%) |
| ruff, mypy, OpenAPI drift check | clean |
| Frontend: Vitest, tsc, eslint, prettier | 157 passed; clean |
| Playwright, phone + laptop (CI, local stack) | all passed |
| Playwright against staging / production | 30 passed, 8 skipped (sign-in specs need the emulator) |
