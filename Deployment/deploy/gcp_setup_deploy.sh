#!/usr/bin/env bash
# Idempotent Google Cloud setup for the VibeSpace serving deployment (run once per project; safe to re-run).
#
#   bash Deployment/deploy/gcp_setup_deploy.sh                 # active gcloud project
#   PROJECT_ID=vibespace-mlops bash Deployment/deploy/gcp_setup_deploy.sh
#
# Prerequisite: Model-Pipeline/infra/gcp_setup.sh has run (Artifact Registry repositories vibespace-models and
# vibespace-images, bucket gs://vibespace-model-registry-nsk, CI service account vibespace-ci + Workload Identity).
#
# What it does (each step is checked first, IAM bindings are additive):
#   1. enables run, cloudbuild, monitoring and logging APIs
#   2. creates the runtime service account vibespace-run with NO project roles (Cloud Run writes stdout logs and
#      metrics itself; the image already contains the model, so the service never calls another Google API)
#   3. lets the Cloud Build service account push to vibespace-images only (repository-level binding), write
#      build logs, and read the build source bucket gs://<project>_cloudbuild (created, 7-day lifecycle)
#   4. grants vibespace-ci what the deploy and monitor workflows need:
#        roles/run.developer        (project)  deploy revisions, tags and traffic of vibespace-api; no IAM changes
#        roles/iam.serviceAccountUser on vibespace-run only   deploy revisions that run as vibespace-run
#        roles/logging.viewer       (project)  read the request logs for the drift monitor
#        roles/artifactregistry.writer on vibespace-images (already granted by gcp_setup.sh; re-checked)
# No keys are created and nothing always-on is started (the Cloud Run service scales to zero).
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-us-east1}"
IMAGES_REPO="${IMAGES_REPO:-vibespace-images}"
RUN_SA_NAME="${RUN_SA_NAME:-vibespace-run}"
CI_SA_NAME="${CI_SA_NAME:-vibespace-ci}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "No project set: run 'gcloud config set project <id>' or pass PROJECT_ID." >&2
  exit 1
fi
RUN_SA="${RUN_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
CI_SA="${CI_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

log() { printf '==> %s\n' "$*"; }

# ------------------------------------------------------------------ APIs
log "Enabling APIs: Cloud Run, Cloud Build, Monitoring, Logging (no-op when already enabled)"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com monitoring.googleapis.com \
  logging.googleapis.com artifactregistry.googleapis.com --project "${PROJECT_ID}"

# ------------------------------------------------------------------ runtime service account
if gcloud iam service-accounts describe "${RUN_SA}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
  log "Service account ${RUN_SA} exists"
else
  log "Creating runtime service account ${RUN_SA} (no roles)"
  gcloud iam service-accounts create "${RUN_SA_NAME}" --project "${PROJECT_ID}" \
    --display-name "VibeSpace API runtime (Cloud Run)" \
    --description "Identity of the vibespace-api Cloud Run service; intentionally has no project roles"
fi

# ------------------------------------------------------------------ Cloud Build -> vibespace-images
BUILD_SA="$(gcloud builds get-default-service-account --project "${PROJECT_ID}" --format='value(serviceAccountEmail)' \
  2>/dev/null | sed 's#.*/serviceAccounts/##')"
if [[ -n "${BUILD_SA}" ]]; then
  log "Cloud Build service account: ${BUILD_SA} -> artifactregistry.writer on ${IMAGES_REPO}, logging.logWriter"
  gcloud artifacts repositories add-iam-policy-binding "${IMAGES_REPO}" --location "${REGION}" \
    --project "${PROJECT_ID}" --member "serviceAccount:${BUILD_SA}" --role roles/artifactregistry.writer \
    --condition None >/dev/null
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" --member "serviceAccount:${BUILD_SA}" \
    --role roles/logging.logWriter --condition None >/dev/null
  # source uploads of `gcloud builds submit` (deploy.sh): one bucket, objects deleted after 7 days
  SOURCE_BUCKET="gs://${PROJECT_ID}_cloudbuild"
  if gcloud storage buckets describe "${SOURCE_BUCKET}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
    log "Build source bucket ${SOURCE_BUCKET} exists"
  else
    log "Creating build source bucket ${SOURCE_BUCKET} (${REGION}, objects deleted after 7 days)"
    gcloud storage buckets create "${SOURCE_BUCKET}" --project "${PROJECT_ID}" --location "${REGION}" \
      --uniform-bucket-level-access
  fi
  lifecycle="$(mktemp)"
  echo '{"rule": [{"action": {"type": "Delete"}, "condition": {"age": 7}}]}' >"${lifecycle}"
  gcloud storage buckets update "${SOURCE_BUCKET}" --lifecycle-file "${lifecycle}" >/dev/null
  rm -f "${lifecycle}"
  gcloud storage buckets add-iam-policy-binding "${SOURCE_BUCKET}" --member "serviceAccount:${BUILD_SA}" \
    --role roles/storage.objectViewer >/dev/null
else
  log "Could not read the Cloud Build default service account (builds may still work with its defaults)"
fi

# ------------------------------------------------------------------ CI service account (GitHub Actions)
if gcloud iam service-accounts describe "${CI_SA}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
  log "Granting ${CI_SA}: run.developer, serviceAccountUser on ${RUN_SA_NAME}, logging.viewer, images writer"
  for role in roles/run.developer roles/logging.viewer; do
    gcloud projects add-iam-policy-binding "${PROJECT_ID}" --member "serviceAccount:${CI_SA}" --role "${role}" \
      --condition None >/dev/null
  done
  gcloud iam service-accounts add-iam-policy-binding "${RUN_SA}" --project "${PROJECT_ID}" \
    --member "serviceAccount:${CI_SA}" --role roles/iam.serviceAccountUser >/dev/null
  gcloud artifacts repositories add-iam-policy-binding "${IMAGES_REPO}" --location "${REGION}" \
    --project "${PROJECT_ID}" --member "serviceAccount:${CI_SA}" --role roles/artifactregistry.writer \
    --condition None >/dev/null
else
  log "No ${CI_SA}: run Model-Pipeline/infra/gcp_setup.sh first if GitHub Actions should deploy"
fi

log "Done. Project ${PROJECT_ID}, region ${REGION}."
echo "    runtime service account : ${RUN_SA} (no roles)"
echo "    CI service account      : ${CI_SA} (run.developer, logging.viewer, actAs ${RUN_SA_NAME}, images writer)"
echo "    Cloud Build account     : ${BUILD_SA:-default} (images writer, log writer)"
echo "Next: bash Deployment/deploy/deploy.sh"
