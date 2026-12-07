#!/usr/bin/env bash
# Keep one warm instance for a live demo, then go back to scale-to-zero (no cold start while presenting).
#
#   bash Deployment/deploy/demo_mode.sh on                 # min instances 1 on vibespace-api (before the demo)
#   bash Deployment/deploy/demo_mode.sh off                # min instances 0 again (after the demo)
#   bash Deployment/deploy/demo_mode.sh status             # current min / max instances
#   bash Deployment/deploy/demo_mode.sh on --service vibespace-api-staging --dry-run
#
# Only the service's scaling changes (a new revision with the same image and settings). One warm instance of
# 1 vCPU / 2 GiB with CPU idle costs roughly $0.10-0.20 per hour; remember "off" afterwards.
set -euo pipefail

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; }

MODE="${1:-}"
[[ "${MODE}" =~ ^(on|off|status)$ ]] || { usage; exit 2; }
shift
SERVICE="${SERVICE:-vibespace-api}"
REGION="${REGION:-us-east1}"
PROJECT_ID="${PROJECT_ID:-vibespace-mlops}"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --service) SERVICE="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --project) PROJECT_ID="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

describe() {
  gcloud run services describe "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
    --format='value[separator=","](spec.template.metadata.annotations["autoscaling.knative.dev/minScale"],spec.template.metadata.annotations["autoscaling.knative.dev/maxScale"])'
}

if [[ "${MODE}" == "status" ]]; then
  IFS=, read -r min max <<<"$(describe)"
  echo "${SERVICE}: min instances ${min:-0}, max instances ${max:-?}"
  exit 0
fi

MIN=0
[[ "${MODE}" == "on" ]] && MIN=1
CMD=(gcloud run services update "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" --min-instances "${MIN}" --quiet)
if (( DRY_RUN )); then
  echo "[dry-run] ${CMD[*]}"
  exit 0
fi
"${CMD[@]}"
IFS=, read -r min max <<<"$(describe)"
echo "${SERVICE}: min instances ${min:-0}, max instances ${max:-?} (demo mode ${MODE})"
