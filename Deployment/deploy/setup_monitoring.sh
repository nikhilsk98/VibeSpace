#!/usr/bin/env bash
# Cloud Monitoring for the VibeSpace API (idempotent: safe to re-run).
#
# Creates or updates, from the JSON definitions in deploy/monitoring/:
#   - an email notification channel for the team address (ALERT_EMAIL / --email; alerts are sent as soon as
#     the channel exists), or reuse an existing channel (ALERT_CHANNEL / --channel)
#   - log-based metrics: swipes, likes (like-rate), session length, room completions (app/events.py)
#   - an uptime check on https://<service host>/health every 5 minutes from 3 US regions
#   - alert policies: 5xx rate > 5% over 5 min, p95 latency > 3 s over 10 min, uptime check failing,
#     like-rate down > 30% vs the 7-day baseline
#   - the "VibeSpace API" dashboard: requests, p50/p95 latency, 5xx, instances, memory, startup latency,
#     swipes and like-rate per mood and per retriever/ranker version, session length, room completions
# Resource names are written to deploy/monitoring/resources.json.
#
# Usage: bash Deployment/deploy/setup_monitoring.sh (--email TEAM_ADDRESS | --channel CHANNEL_NAME) [--dry-run]
# Needs: gcloud logged in with monitoring.editor on the project, the service already deployed, python3.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-vibespace-mlops}"
REGION="${REGION:-us-east1}"
SERVICE="${SERVICE:-vibespace-api}"
ALERT_EMAIL="${ALERT_EMAIL:-}"      # the team alert address (no personal default)
ALERT_CHANNEL="${ALERT_CHANNEL:-}"  # or an existing channel: projects/<p>/notificationChannels/<id>
DRY_RUN=0
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

while (($#)); do
  case "$1" in
    --email) ALERT_EMAIL="$2"; shift 2 ;;
    --channel) ALERT_CHANNEL="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "${ALERT_EMAIL}" && -z "${ALERT_CHANNEL}" ]]; then
  echo "set the team alert address: --email TEAM_ADDRESS (or ALERT_EMAIL), or --channel CHANNEL_NAME" >&2
  exit 2
fi
if [[ -n "${ALERT_CHANNEL}" ]]; then target=(--channel "${ALERT_CHANNEL}"); else target=(--email "${ALERT_EMAIL}"); fi

echo "==> APIs (monitoring, logging)"
if (( DRY_RUN )); then
  echo "    [dry-run] gcloud services enable monitoring.googleapis.com logging.googleapis.com"
else
  gcloud services enable monitoring.googleapis.com logging.googleapis.com --project "${PROJECT_ID}" --quiet
fi

echo "==> Service URL"
if (( DRY_RUN )); then
  URL="https://${SERVICE}-<hash>.${REGION}.run.app"
else
  URL="$(gcloud run services describe "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
    --format='value(status.url)')"
  [[ -n "${URL}" ]] || { echo "service ${SERVICE} not found: deploy it first (deploy/deploy.sh)" >&2; exit 1; }
fi
HOST="${URL#https://}"
echo "    ${URL}"

echo "==> Channel, uptime check, alert policies, dashboard"
if (( DRY_RUN )); then
  for f in "${DEPLOY_DIR}"/monitoring/*.json "${DEPLOY_DIR}"/monitoring/metrics/*.json; do
    [[ "$(basename "$f")" == resources.json ]] && continue
    python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$f" && echo "    [dry-run] would apply $(basename "$f")"
  done
  exit 0
fi
MONITORING_TOKEN="$(gcloud auth print-access-token)"
export MONITORING_TOKEN
python3 "${DEPLOY_DIR}/monitoring_api.py" --project "${PROJECT_ID}" --service "${SERVICE}" --region "${REGION}" \
  --host "${HOST}" "${target[@]}"
unset MONITORING_TOKEN

echo
echo "Monitoring ready: https://console.cloud.google.com/monitoring/dashboards?project=${PROJECT_ID}"
