# Model Deployment Submission Guidelines: requirements checklist

Each item of the course guidelines is mapped to the files that implement it, the tests that cover it and
the evidence that it works. Paths are relative to `Deployment/` unless they start with `.github/`. All
evidence was recorded on 2026-12-02 against the live service <https://vibespace-api-jx7ktsdmqa-ue.a.run.app>.

Status: **all applicable items done.** Section 4 (edge deployment) and evaluation criterion 3 (edge
optimisation) do not apply to a cloud deployment.

## 2. Cloud vs. edge

| Requirement | Implementation | Evidence |
|---|---|---|
| Cloud or edge, provider and service | **Cloud**: Google Cloud Platform, **Cloud Run** (serverless containers), service `vibespace-api`, `us-east1`; the reasons are in [README, Why Cloud Run](../README.md#why-cloud-run) | live URL; `gcloud run services describe vibespace-api --region us-east1` |

## 3. Cloud deployment

| Requirement | Implementation | Tests | Evidence |
|---|---|---|---|
| 3.1 Deployment service and configuration | Cloud Run: 1 vCPU, 2 GiB, concurrency 10 (40 since Part 5b), min 0 / max 2, CPU boost, runtime SA without roles (`deploy/deploy.sh` step 6); FastAPI app `app/`; image `Dockerfile` | `tests/test_api.py` (all endpoints), `tests/test_model.py` | first revision `vibespace-api-00001-xux`, now `vibespace-api-00006-dog` (fresh-environment deploy) serving 100%; cold start 19.05 s |
| 3.2 Automation: pull the latest model from the registry | `scripts/pull_champion.py` (champion from Artifact Registry + GCS, sha256 checked); `deploy/deploy.sh` step 2 | `tests/test_pull_champion.py` | deploy log: `model version to deploy: v20261123-005112-62822a4`, sha256 `2e169571…` |
| 3.2 Automation: deploy or update the service | `deploy/deploy.sh` (Cloud Build or buildx, `--no-traffic --tag`, smoke test, traffic switch), `deploy/cloudbuild.yaml`, `deploy/stage_context.sh` | `tests/test_deploy_helpers.py`; shellcheck clean | first deploy: Cloud Build `ab8eb71e…` SUCCESS in 3m18s, "DEPLOYED … now serves 100% of the traffic" |
| 3.2 Automation: monitor and log the deployment status | `deploy/last_deploy.json` (status, revision, smoke checks, latency), job summary, issues "New model deployed" / "Deployment rolled back" (`monitoring/notify.py`) | `tests/test_deploy_helpers.py`, `tests/test_notify.py` | `last_deploy.json` of the real deploy; rollback test record `rolled_back` |
| 3.3 Connection to the repository | `.github/workflows/deploy.yml`: `workflow_run` after `model-train` on main (only if the champion changed), push to `main` touching `Deployment/**`, manual dispatch; keyless WIF | actionlint clean; `act workflow_dispatch -W .github/workflows/deploy.yml` passes (test job: 158 tests; deploy job: dry-run path) | see [`after_push.md`](after_push.md) step 3 for the first real run |
| 3.4 Replication: environment setup | `deploy/gcp_setup_deploy.sh` (APIs, service accounts, least-privilege IAM, staging bucket; idempotent); `requirements*.txt` | run twice: second run changed nothing | [README, Replicate from scratch](../README.md#replicate-from-scratch-cloud-shell) |
| 3.4 Replication: running the scripts | `deploy/deploy.sh`, `deploy/setup_monitoring.sh` | `--dry-run` of both | fresh `google/cloud-sdk` container: clone, `deploy.sh` and smoke test passed (see the end of this file) |
| 3.4 Replication: verifying the deployment | `deploy/smoke_test.sh` (health, version, 12 DNA scores in [0, 1], recommend, moods, web page); curl examples in the README | `tests/test_deploy_helpers.py` | smoke test passed on the tagged candidate URL; curl outputs in the README |

## 5. Monitoring and retraining

| Requirement | Implementation | Tests | Evidence |
|---|---|---|---|
| 5.1 Monitoring for decay and data shift | Decay: `monitoring/decay.py` compares `dvc.lock` with the champion's data version, then computes the MAE on newly labelled movies against 1.10 x the validation MAE. Service health: Cloud Monitoring dashboard and alerts (`deploy/setup_monitoring.sh`, `deploy/monitoring/*.json`) | `tests/test_decay.py`, `tests/test_monitoring_api.py` | decay on current data: "no new labelled data"; dashboard `1b736411-e25b-4ce3-a405-67627850a2c3` |
| 5.2 Detecting data shift | `monitoring/monitor.py` + `monitoring/drift.py`: Evidently `DataDriftPreset` on 9 input features, PSI on 5 key features, predicted-DNA mean shift; reference = champion's train + validation rows (`scripts/build_reference.py`); live features from structured request logs (`app/logging_utils.py`, `monitoring/features.py`) | `tests/test_monitor.py`, `tests/test_build_scripts.py` | normal traffic: **ok** (max PSI 0.05, drifted share 0.11); skewed traffic: **drift** (PSI up to 8.95, drifted share 0.67, DNA shift 0.40) |
| 5.3 Thresholds for retraining | `configs/monitoring.yaml`: drifted share >= 0.30, PSI > 0.20, DNA mean shift > 0.10, decay MAE > 1.10 x validation MAE, at least 200 requests, at least 50 new movies | `tests/test_monitor.py::test_decide_rules` | exit codes 0 / 2 / 3 / 4 |
| 5.4 Automated retraining pipeline | `.github/workflows/monitor.yml` (daily cron + manual): on drift or decay, `gh workflow run model-train.yml` runs Model-Pipeline (pull DVC data, train, validate, bias check, promote only if better). A new champion triggers `deploy.yml` with smoke test and rollback; otherwise the existing model stays | actionlint; act run prints `gh workflow run model-train.yml --ref main` | Model-Pipeline `ci-run --dry-run` on real data: promoted to the dry-run registry (exit 0); `deploy.sh --dry-run` plan printed |
| 5.5 Notifications | GitHub issues "Retraining triggered" / "Drift/decay detected" / "New model deployed" / "Deployment rolled back" (`monitoring/notify.py`); Cloud Monitoring email to the team alert channel (`setup_monitoring.sh --email` / `--channel`); optional Slack | `tests/test_notify.py` | act run shows the issue title "Retraining triggered: PSI language_group 1.621 > 0.2; …" |

## 6. Code submission

| Item | Files |
|---|---|
| 1. Deployment scripts | `deploy/gcp_setup_deploy.sh`, `deploy/deploy.sh`, `deploy/smoke_test.sh`, `deploy/stage_context.sh`, `deploy/cloudbuild.yaml`, `deploy/helpers.py`, `scripts/pull_champion.py` |
| 2. Connection to the repository | `.github/workflows/deploy.yml`, `.github/workflows/monitor.yml` (plus the existing `model-train.yml`) |
| 3. Monitoring and triggering retraining | `monitoring/monitor.py`, `monitoring/drift.py`, `monitoring/decay.py`, `monitoring/features.py`, `monitoring/notify.py`, `monitoring/simulate_traffic.py`, `configs/monitoring.yaml`, `scripts/build_reference.py` |
| 4. Environment configuration | `Dockerfile`, `.dockerignore`, `requirements.txt` (pinned), `requirements-dev.txt`, `requirements-monitor.txt`, `configs/serving.yaml`, `configs/mood_mapping_v1.yaml`, `pyproject.toml`, `pytest.ini`, `ruff.toml`; Cloud Run settings in `deploy/deploy.sh` |
| 5. Logs and monitoring | `app/logging_utils.py` (one JSON line per request, Cloud Logging fields), `deploy/setup_monitoring.sh`, `deploy/monitoring_api.py`, `deploy/monitoring/` (dashboard, 3 alert policies, uptime check, email channel) |

## 7. Video

| Requirement | Plan |
|---|---|
| Fresh environment | Google Cloud Shell from an empty home directory ([`video_script.md`](video_script.md)) |
| Steps: setup, deployment scripts, verification | shot list 0:30 to 4:10 (clone, `gcp_setup_deploy.sh`, `deploy.sh`, web page, curl) |
| Length 5 to 10 minutes | planned 7 to 8 minutes, the build sped up |

## 8. Evaluation criteria

| Criterion | Where it is met |
|---|---|
| 1. Correctness and completeness | one command per stage; smoke test before traffic; rollback test: a broken TEST revision kept 0% traffic and `deploy.sh` exited with 1 |
| 2. Documentation and replication | [`../README.md`](../README.md) (architecture, replication, curl, CI/CD, monitoring, costs, troubleshooting, limitations); fresh-container test passed |
| 3. Edge optimisation | not applicable (cloud deployment) |
| 4. Automated CI/CD | `deploy.yml` triggers on new champions and on code pushes; tests gate the deploy |
| 5. Logs and monitoring | structured request logs, dashboard, 3 alert policies, uptime check passing from 3 regions |
| 6. Monitoring and retraining | drift demo ok vs drift on the live service; `monitor.yml` opens the issue and starts `model-train.yml`; decay check |
| 7. Video demonstration | [`video_script.md`](video_script.md), recorded after the push ([`after_push.md`](after_push.md) step 6) |

## Test summary

| Suite | Result |
|---|---|
| Deployment tests (`python -m pytest`) | 158 passed, coverage 98.4% (minimum 85%) |
| ruff check / ruff format --check | clean |
| shellcheck `deploy/*.sh` | clean |
| actionlint, all workflows | clean |
| act: `deploy.yml`, `monitor.yml` (retraining on and off) | all jobs succeeded |
| Model-Pipeline tests / Data-Pipeline tests | passed (final regression) |

## Fresh-environment test

Run on 2026-12-02 in a clean `google/cloud-sdk:slim` container, following the README steps. Only
read-only application-default credentials were mounted, and they were never printed.

1. Install the prerequisites the README lists: `apt-get install git curl python3 python3-venv`
   (Python 3.13.5).
2. `git clone file://…`, a clone of the working copy, plus the deployment files.
3. `gcp_setup_deploy.sh` found everything already in place and changed nothing.
4. `deploy.sh`:
   - pulled the champion `v20261123-005112-62822a4` (sha256 checked)
   - installed DVC and pulled the 4 processed files
   - built the image with Cloud Build `8e7a80e2…` (SUCCESS, 4m03s)
   - deployed with no traffic: the tagged smoke test PASSED
   - revision `vibespace-api-00006-dog` now serves 100% of the traffic
5. `smoke_test.sh` against the live URL PASSED.

Three problems found by this test were fixed before it passed:

- The README now lists the prerequisites needed outside Cloud Shell.
- `deploy.sh` now installs DVC without Airflow constraints on Python 3.13, where Airflow publishes none,
  and pins `pathspec` instead.
- The README troubleshooting now covers application-default credentials that carry a quota project.
