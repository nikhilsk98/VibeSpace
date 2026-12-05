#!/usr/bin/env bash
# Print the public Firebase web config of the project as Cloud Run env assignments (for --set-env-vars):
#
#   FIREBASE_WEB_API_KEY=...,FIREBASE_WEB_APP_ID=...
#
# These are client values the browser receives anyway (GET /api/config), not secrets. Taken from the environment
# when both are set (GitHub Actions: repository variables), else read from the Firebase Management API with the
# current gcloud credentials. Prints nothing (and exits 0) when neither works: the app then runs guest-only.
#
#   PROJECT_ID=vibespace-mlops bash Deployment/deploy/firebase_web.sh
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -n "${FIREBASE_WEB_API_KEY:-}" && -n "${FIREBASE_WEB_APP_ID:-}" ]]; then
  echo "FIREBASE_WEB_API_KEY=${FIREBASE_WEB_API_KEY},FIREBASE_WEB_APP_ID=${FIREBASE_WEB_APP_ID}"
  exit 0
fi
[[ -n "${PROJECT_ID}" ]] || exit 0
token="$(gcloud auth print-access-token 2>/dev/null || true)"
[[ -n "${token}" ]] || exit 0
api="https://firebase.googleapis.com/v1beta1/projects/${PROJECT_ID}/webApps"
apps="$(curl -fsS -H "Authorization: Bearer ${token}" -H "x-goog-user-project: ${PROJECT_ID}" "${api}" 2>/dev/null || true)"
app_id="$(printf '%s' "${apps}" | python3 -c '
import json, sys
try:
    apps = [a for a in json.load(sys.stdin).get("apps", []) if a.get("state", "ACTIVE") == "ACTIVE"]
except ValueError:
    apps = []
print(apps[0]["appId"] if apps else "")
')"
[[ -n "${app_id}" ]] || exit 0
config="$(curl -fsS -H "Authorization: Bearer ${token}" -H "x-goog-user-project: ${PROJECT_ID}" \
  "${api}/${app_id}/config" 2>/dev/null || true)"
key="$(printf '%s' "${config}" | python3 -c '
import json, sys
try:
    print(json.load(sys.stdin).get("apiKey", ""))
except ValueError:
    print("")
')"
[[ -n "${key}" ]] || exit 0
echo "FIREBASE_WEB_API_KEY=${key},FIREBASE_WEB_APP_ID=${app_id}"
