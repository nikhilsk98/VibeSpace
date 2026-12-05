#!/usr/bin/env bash
# Run one command against the Cloud SQL database through the Cloud SQL Auth Proxy (pinned, checksum verified):
#
#   bash Deployment/deploy/with_db.sh <command> [args...]
#
# The proxy listens on a free local port for the duration of the command; DATABASE_URL (read from Secret Manager,
# never printed) is set in the command's environment only. Used by db_prepare.sh (deployments) and the daily data
# jobs (.github/workflows/refresh-providers.yml). Laptop: the gcloud login; CI: Workload Identity credentials.
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVING_DIR="$(cd "${DEPLOY_DIR}/.." && pwd)"
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
SQL_INSTANCE="${SQL_INSTANCE:-vibespace-db}"
DB_SECRET="${DB_SECRET:-vibespace-db-url}"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${SERVING_DIR}/.venv/bin/python" ]]; then PYTHON="${SERVING_DIR}/.venv/bin/python"; else PYTHON=python3; fi
fi
# shellcheck source=proxy_pin.sh
source "${DEPLOY_DIR}/proxy_pin.sh"

(( $# )) || { echo "usage: with_db.sh <command> [args...]" >&2; exit 2; }
[[ -n "${PROJECT_ID}" ]] || { echo "with_db: no Google Cloud project" >&2; exit 1; }
PROXY_PID=""
cleanup() { if [[ -n "${PROXY_PID}" ]]; then kill "${PROXY_PID}" 2>/dev/null || true; fi; }
trap cleanup EXIT
fail() { echo "with_db: $*" >&2; exit 1; }

# proxy
CONNECTION="$(gcloud sql instances describe "${SQL_INSTANCE}" --project "${PROJECT_ID}" --format='value(connectionName)')" \
  || fail "Cloud SQL instance ${SQL_INSTANCE} not found"
os="$(uname -s | tr '[:upper:]' '[:lower:]')"
arch="$(uname -m)"; [[ "${arch}" == "x86_64" ]] && arch=amd64; [[ "${arch}" == "aarch64" ]] && arch=arm64
platform="${os}.${arch}"
PROXY_SUM="$(proxy_sha256 "${platform}")"
[[ -n "${PROXY_SUM}" ]] || fail "no Cloud SQL Auth Proxy build pinned for ${platform}"
PROXY="${SERVING_DIR}/build/bin/cloud-sql-proxy-${PROXY_VERSION}"
if [[ ! -x "${PROXY}" ]]; then
  mkdir -p "$(dirname "${PROXY}")"
  curl -fsSL -o "${PROXY}.download" \
    "https://storage.googleapis.com/cloud-sql-connectors/cloud-sql-proxy/${PROXY_VERSION}/cloud-sql-proxy.${platform}"
  actual="$("${PYTHON}" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' \
    "${PROXY}.download")"
  [[ "${actual}" == "${PROXY_SUM}" ]] || { rm -f "${PROXY}.download"; fail "proxy checksum mismatch"; }
  chmod +x "${PROXY}.download" && mv "${PROXY}.download" "${PROXY}"
fi
PORT="$("${PYTHON}" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
AUTH_FLAG=""  # laptop: the gcloud login; CI: the Workload Identity credentials (GOOGLE_APPLICATION_CREDENTIALS)
[[ -z "${GOOGLE_APPLICATION_CREDENTIALS:-}" ]] && AUTH_FLAG="--gcloud-auth"
# shellcheck disable=SC2086  # AUTH_FLAG is empty or one flag
"${PROXY}" --address 127.0.0.1 --port "${PORT}" ${AUTH_FLAG} --quiet "${CONNECTION}" &
PROXY_PID=$!
"${PYTHON}" - "${PORT}" <<'PY' || fail "the Cloud SQL Auth Proxy did not start"
import socket, sys, time
for _ in range(60):
    try:
        socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=1).close()
        sys.exit(0)
    except OSError:
        time.sleep(0.5)
sys.exit(1)
PY
DB_URL="$(gcloud secrets versions access latest --secret "${DB_SECRET}" --project "${PROJECT_ID}" \
  | "${PYTHON}" "${DEPLOY_DIR}/staging.py" tcp-url --port "${PORT}")" || fail "cannot read secret ${DB_SECRET}"

export DATABASE_URL="${DB_URL}"
DB_URL=""
"$@"
