#!/usr/bin/env bash
# Build and push the MLflow server image with Cloud Build (no local Docker needed):
#   bash infra/mlflow/build.sh            # build + push (skipped when the tag already exists)
#   bash infra/mlflow/build.sh --tag      # print the tag only
#   bash infra/mlflow/build.sh --dry-run  # print the command only
# Tag = <MLflow version>-<first 8 hex of the sha256 of Dockerfile, entrypoint.sh, requirements.txt>, so any change to
# the image gets a new immutable tag. Put that tag in var.mlflow_image_tag (infra/terraform/variables.tf).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ID="${PROJECT_ID:-vibespace-mlops}"
REGION="${REGION:-us-east1}"
VERSION="$(sed -n 's/^mlflow==//p' "${HERE}/requirements.txt")"
HASH="$(cat "${HERE}/Dockerfile" "${HERE}/entrypoint.sh" "${HERE}/requirements.txt" | shasum -a 256 | cut -c1-8)"
TAG="${VERSION}-${HASH}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/vibespace-images/vibespace-mlflow:${TAG}"
cmd=(gcloud builds submit "${HERE}" --project "${PROJECT_ID}" --region "${REGION}" --tag "${IMAGE}" --quiet)
if [[ "${1:-}" == "--tag" ]]; then echo "${TAG}"; exit 0; fi
if [[ "${1:-}" == "--dry-run" ]]; then echo "${cmd[*]}"; exit 0; fi
if gcloud artifacts docker images describe "${IMAGE}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
  echo "${IMAGE} already exists (tags follow the image content)"
  exit 0
fi
"${cmd[@]}"
echo "pushed ${IMAGE}"
