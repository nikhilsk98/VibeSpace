#!/usr/bin/env bash
# Deploy the API (v1 + v2, contract C4) to the Cloud Run service vibespace-api-staging. Production
# (vibespace-api, deploy.sh) is never touched. Same steps as .github/workflows/deploy-staging.yml.
#
#   bash Deployment/deploy/deploy_staging.sh               # build, migrate, load catalog, deploy, smoke test
#   bash Deployment/deploy/deploy_staging.sh --dry-run     # print every step and command, change nothing
#
# Options:
#   --builder cloudbuild|docker   image build (default cloudbuild; docker = buildx + push, used by GitHub Actions)
#   --image-tag TAG               image tag (default <champion version>-<git sha>)
#   --skip-build                  deploy an existing image (with --image-tag, or the default tag when it exists)
#   --skip-catalog                do not run the catalog loader (it is a no-op when the content is unchanged)
#   --skip-migrations             do not run alembic (staging shares vibespace-db with production: use this when the
#                                 schema must not change yet; the API works on a database one migration behind)
#   --dry-run                     print the plan; nothing is pulled, built, migrated, loaded or deployed
#
# Steps: 1 prerequisites -> 2 image (champion bundle + DVC data -> staged context -> Cloud Build or buildx ->
# vibespace-images/vibespace-api-staging; skipped when the tag exists) -> 3 Cloud SQL Auth Proxy (pinned,
# checksum verified) -> 4 migrations (alembic upgrade head) -> 5 catalog (scripts/load_catalog.py: C1 + C2/C3 from
# the registry, label fallback) -> 6 new revision with the new image only (Terraform owns everything else) ->
# 7 smoke test (v1 smoke_test.sh when v1 is on; v2 flow with a smoke-* Firebase test user, deleted afterwards)
# -> 8 report (printed and written to Deployment/deploy/last_staging_deploy.json, untracked).
# Secrets (the database URL) are read from Secret Manager into memory only and never printed.
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVING_DIR="$(cd "${DEPLOY_DIR}/.." && pwd)"
REPO_DIR="$(cd "${SERVING_DIR}/.." && pwd)"

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${REGION:-us-east1}"
SERVICE="${SERVICE:-vibespace-api-staging}"
IMAGES_REPO="${IMAGES_REPO:-vibespace-images}"
SQL_INSTANCE="${SQL_INSTANCE:-vibespace-db}"
DB_SECRET="${DB_SECRET:-vibespace-db-url}"
STATUS_FILE="${STATUS_FILE:-${DEPLOY_DIR}/last_staging_deploy.json}"
# the full catalog and its details (Part 5b) are what /api serves, as in production (db_prepare.sh)
PROCESSED_FILES=(movies_clean.parquet movie_dna_labels.parquet plot_embeddings.npy plot_embeddings_index.parquet
  catalog_full/movies_catalog.parquet catalog_full/movie_details.parquet)
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${SERVING_DIR}/.venv/bin/python" ]]; then PYTHON="${SERVING_DIR}/.venv/bin/python"; else PYTHON=python3; fi
fi
# Cloud SQL Auth Proxy pin (version + checksums), shared with db_prepare.sh
# shellcheck source=proxy_pin.sh
source "${DEPLOY_DIR}/proxy_pin.sh"

BUILDER="cloudbuild"
DRY_RUN=0
SKIP_BUILD=0
SKIP_CATALOG=0
SKIP_MIGRATIONS=0
IMAGE_TAG=""

usage() { sed -n '2,22p' "$0"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --builder) BUILDER="$2"; shift 2 ;;
    --image-tag) IMAGE_TAG="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-catalog) SKIP_CATALOG=1; shift ;;
    --skip-migrations) SKIP_MIGRATIONS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
WORK="$(mktemp -d)"
PROXY_PID=""
cleanup() {
  if [[ -n "${PROXY_PID}" ]]; then kill "${PROXY_PID}" 2>/dev/null || true; fi
  rm -rf "${WORK}"
}
trap cleanup EXIT

step() { printf '\n==> [%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
fail() { echo "deploy_staging: $*" >&2; exit 1; }
run() {  # run a command, or only print it in dry-run mode
  if (( DRY_RUN )); then printf '    [dry-run] %s\n' "$*"; else "$@"; fi
}

# ------------------------------------------------------------------ 1. prerequisites
step "1/8 Prerequisites"
command -v gcloud >/dev/null || fail "gcloud is not installed (https://cloud.google.com/sdk/docs/install)"
command -v curl >/dev/null || fail "curl is not installed"
[[ -n "${PROJECT_ID}" ]] || fail "no Google Cloud project: run 'gcloud config set project vibespace-mlops'"
gcloud auth print-access-token >/dev/null 2>&1 || fail "not logged in to Google Cloud: run 'gcloud auth login'"
"${PYTHON}" - <<'PY' || fail "${PYTHON} needs the API requirements (pip install -r Deployment/requirements.txt)"
import sys
assert sys.version_info >= (3, 11)
import alembic, asyncpg, pandas, pyarrow, sqlalchemy  # noqa: F401  (migrations + catalog loader)
PY
case "${BUILDER}" in
  cloudbuild) ;;
  docker) command -v docker >/dev/null || fail "--builder docker needs Docker" ;;
  *) fail "--builder must be cloudbuild or docker" ;;
esac
GIT_SHA="$(git -C "${REPO_DIR}" rev-parse --short=7 HEAD 2>/dev/null || echo nogit)"
IMAGE_BASE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${IMAGES_REPO}/${SERVICE}"
echo "    project ${PROJECT_ID}, region ${REGION}, service ${SERVICE}, builder ${BUILDER}, commit ${GIT_SHA}"
(( DRY_RUN )) && echo "    DRY RUN: nothing is pulled, built, migrated, loaded or deployed"
gcloud run services describe "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" --format='value(name)' \
  >/dev/null 2>&1 || fail "service ${SERVICE} does not exist: create it with terraform apply (infra/terraform)"

# ------------------------------------------------------------------ 2. image
step "2/8 Image (${IMAGES_REPO}/${SERVICE})"
VERSION="$("${PYTHON}" "${SERVING_DIR}/scripts/pull_champion.py" --print-version)" \
  || fail "could not read the champion from the registry"
IMAGE_TAG="${IMAGE_TAG:-${VERSION}-${GIT_SHA}}"
IMAGE="${IMAGE_BASE}:${IMAGE_TAG}"
echo "    champion ${VERSION}; image ${IMAGE}"
if gcloud artifacts docker images describe "${IMAGE}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
  echo "    the image already exists: not rebuilt"
  SKIP_BUILD=1
elif (( SKIP_BUILD )); then
  (( DRY_RUN )) || fail "--skip-build: ${IMAGE} does not exist"
fi
if (( ! SKIP_BUILD )); then
  run "${PYTHON}" "${SERVING_DIR}/scripts/pull_champion.py" --version "${VERSION}"
  # C2 catalog DNA + C3 two-tower / ranker champions, as deploy.sh pulls them, so staging serves what production
  # will (missing ones fall back: RETRIEVER=dna, RANKER=score, and /model-info lists the fallback)
  run "${PYTHON}" "${SERVING_DIR}/scripts/pull_recsys.py"
  missing=""
  for name in "${PROCESSED_FILES[@]}"; do
    [[ -f "${REPO_DIR}/Data-Pipeline/data/processed/${name}" ]] || missing="${missing} data/processed/${name}"
  done
  if [[ -n "${missing}" ]]; then
    # a dry run (pull requests) has no DVC data and no dvc: it only prints the pull
    (( DRY_RUN )) || command -v dvc >/dev/null \
      || fail "missing${missing}: run 'dvc pull' in Data-Pipeline (dvc[gs]==3.59.1)"
    run bash -c "cd '${REPO_DIR}/Data-Pipeline' && dvc pull${missing}"
  fi
  run bash "${DEPLOY_DIR}/stage_context.sh" "${SERVING_DIR}/build/context"
  BUILD_TIME="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ "${BUILDER}" == "cloudbuild" ]]; then
    run gcloud builds submit "${SERVING_DIR}/build/context" --project "${PROJECT_ID}" --region "${REGION}" \
      --config "${DEPLOY_DIR}/cloudbuild.yaml" \
      --substitutions "_IMAGE=${IMAGE},_GIT_COMMIT=${GIT_SHA},_BUILD_TIME=${BUILD_TIME}"
  else
    run gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
    run docker buildx build --platform linux/amd64 --push --tag "${IMAGE}" \
      --build-arg "GIT_COMMIT=${GIT_SHA}" --build-arg "IMAGE_BUILD_TIME=${BUILD_TIME}" "${SERVING_DIR}/build/context"
  fi
fi

# ------------------------------------------------------------------ 3. Cloud SQL Auth Proxy
step "3/8 Cloud SQL Auth Proxy ${PROXY_VERSION}"
CONNECTION="$(gcloud sql instances describe "${SQL_INSTANCE}" --project "${PROJECT_ID}" \
  --format='value(connectionName)')" || fail "Cloud SQL instance ${SQL_INSTANCE} not found (terraform apply)"
os="$(uname -s | tr '[:upper:]' '[:lower:]')"
arch="$(uname -m)"; [[ "${arch}" == "x86_64" ]] && arch=amd64; [[ "${arch}" == "aarch64" ]] && arch=arm64
platform="${os}.${arch}"
PROXY_SUM="$(proxy_sha256 "${platform}")"
[[ -n "${PROXY_SUM}" ]] || fail "no Cloud SQL Auth Proxy build pinned for ${platform}"
PROXY="${SERVING_DIR}/build/bin/cloud-sql-proxy-${PROXY_VERSION}"
if [[ ! -x "${PROXY}" ]] && (( ! DRY_RUN )); then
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
echo "    ${CONNECTION} -> 127.0.0.1:${PORT}"
if (( DRY_RUN )); then
  printf '    [dry-run] %s\n' "${PROXY} --address 127.0.0.1 --port ${PORT} ${AUTH_FLAG} ${CONNECTION}"
else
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
fi

# database URL for the proxy: read from Secret Manager into this process only
DB_URL=""
if (( ! DRY_RUN )); then
  DB_URL="$(gcloud secrets versions access latest --secret "${DB_SECRET}" --project "${PROJECT_ID}" \
    | "${PYTHON}" "${DEPLOY_DIR}/staging.py" tcp-url --port "${PORT}")" || fail "cannot read secret ${DB_SECRET}"
fi

# ------------------------------------------------------------------ 4. migrations
step "4/8 Database migrations (alembic upgrade head)"
if (( SKIP_MIGRATIONS )); then
  echo "    skipped (--skip-migrations)"
elif (( DRY_RUN )); then
  printf '    [dry-run] DATABASE_URL=<secret %s via proxy> %s -m alembic upgrade head\n' "${DB_SECRET}" "${PYTHON}"
else
  (cd "${SERVING_DIR}" && DATABASE_URL="${DB_URL}" "${PYTHON}" -m alembic upgrade head)
  MIGRATION="$(cd "${SERVING_DIR}" && DATABASE_URL="${DB_URL}" "${PYTHON}" -m alembic current 2>/dev/null | tail -1)"
  echo "    database at ${MIGRATION}"
fi

# ------------------------------------------------------------------ 5. catalog
step "5/8 Catalog (scripts/load_catalog.py)"
CATALOG_SUMMARY="${WORK}/catalog.txt"
if (( SKIP_CATALOG )); then
  echo "    skipped (--skip-catalog)"
elif (( DRY_RUN )); then
  printf '    [dry-run] DATABASE_URL=<secret> %s scripts/load_catalog.py\n' "${PYTHON}"
else
  (cd "${SERVING_DIR}" && DATABASE_URL="${DB_URL}" "${PYTHON}" scripts/load_catalog.py | tee "${CATALOG_SUMMARY}")
fi
# Part 5b: movie details + US providers for /api (Data-Pipeline stage enrich_catalog_details); a no-op when current
DETAILS_FILE="${REPO_DIR}/Data-Pipeline/data/processed/catalog_full/movie_details.parquet"
if (( SKIP_CATALOG )); then
  :
elif (( DRY_RUN )); then
  printf '    [dry-run] DATABASE_URL=<secret> %s scripts/load_details.py\n' "${PYTHON}"
else
  if [[ ! -f "${DETAILS_FILE}" ]] && command -v dvc >/dev/null; then
    (cd "${REPO_DIR}/Data-Pipeline" && dvc pull data/processed/catalog_full/movie_details.parquet) || true
  fi
  if [[ -f "${DETAILS_FILE}" ]]; then
    (cd "${SERVING_DIR}" && DATABASE_URL="${DB_URL}" "${PYTHON}" scripts/load_details.py --file "${DETAILS_FILE}")
  else
    echo "    WARNING: ${DETAILS_FILE} is missing: /api keeps the details already in the database"
  fi
fi
DB_URL=""

# ------------------------------------------------------------------ 6. deploy
step "6/8 New revision of ${SERVICE} (image only)"
DEPLOYED=1
# the public Firebase web config for GET /api/config (as deploy.sh does); without it the app runs guest-only
# cold starts: the v1 model loads in the background (VIBESPACE_V1=lazy) so /api and /v2 serve as soon as they are
# up (as in infra/terraform/run_staging.tf); one --update-env-vars flag carries every variable
ENV_VARS="VIBESPACE_V1=${STAGING_V1_MODE:-lazy}"
# the same plug-ins production asks for (deploy.sh: two-tower retriever, score ranker)
ENV_VARS="${ENV_VARS},RETRIEVER=${RETRIEVER:-two_tower},RANKER=${RANKER:-score}"
firebase_web="$(PROJECT_ID="${PROJECT_ID}" bash "${DEPLOY_DIR}/firebase_web.sh")"
if [[ -n "${firebase_web}" ]]; then
  ENV_VARS="${ENV_VARS},${firebase_web}"
else
  echo "    WARNING: no Firebase web config found: sign-in stays off on this revision"
fi
run gcloud run services update "${SERVICE}" --image "${IMAGE}" --update-env-vars "${ENV_VARS}" --cpu-boost \
  --region "${REGION}" --project "${PROJECT_ID}" --quiet \
  || DEPLOYED=0  # a revision that fails its startup probe never gets traffic: the previous one keeps serving
URL="$(gcloud run services describe "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
  --format='value(status.url)')"
REVISION="$(gcloud run services describe "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
  --format='value(status.latestReadyRevisionName)')"
echo "    ${URL} (revision ${REVISION})"

# ------------------------------------------------------------------ 7. smoke test
step "7/8 Smoke test"
SMOKE_V1="skipped"
SMOKE_V2="skipped"
if (( ! DEPLOYED )); then
  echo "    the new revision did not become ready: see its logs (gcloud run revisions logs read --service ${SERVICE})"
elif (( ! DRY_RUN )); then
  model="$(curl -sS --max-time 120 "${URL}/health" | "${PYTHON}" -c \
    'import json,sys; print(json.load(sys.stdin).get("model_version",""))' 2>/dev/null || true)"
  if [[ -n "${model}" && "${model}" != "v1-disabled" ]]; then
    if bash "${DEPLOY_DIR}/smoke_test.sh" "${URL}" "${VERSION}" "${WORK}/smoke_v1.json"; then SMOKE_V1="passed"
    else SMOKE_V1="failed"; fi
  else
    echo "    v1 is disabled on this revision (VIBESPACE_V1): v1 smoke test skipped"
  fi
  if "${PYTHON}" "${DEPLOY_DIR}/staging.py" smoke --url "${URL}" --out "${WORK}/smoke_v2.json"; then SMOKE_V2="passed"
  else SMOKE_V2="failed"; fi
fi

# ------------------------------------------------------------------ 8. report
step "8/8 Report"
STATUS="ok"
[[ "${SMOKE_V1}" == "failed" || "${SMOKE_V2}" == "failed" ]] && STATUS="smoke_failed"
(( DEPLOYED )) || STATUS="deploy_failed"
(( DRY_RUN )) && STATUS="dry_run"
SMOKE_V2_FILE="${WORK}/smoke_v2.json" STATUS="${STATUS}" SERVICE="${SERVICE}" URL="${URL}" REVISION="${REVISION}" \
  IMAGE="${IMAGE}" VERSION="${VERSION}" GIT_SHA="${GIT_SHA}" STARTED="${STARTED}" SMOKE_V1="${SMOKE_V1}" \
  SMOKE_V2="${SMOKE_V2}" "${PYTHON}" - "${STATUS_FILE}" <<'PY'
import datetime, json, os, pathlib, sys
e = os.environ
smoke_file = pathlib.Path(e["SMOKE_V2_FILE"])
checks = json.loads(smoke_file.read_text()).get("checks") if smoke_file.exists() else None
record = {
    "status": e["STATUS"], "service": e["SERVICE"], "url": e["URL"], "revision": e["REVISION"],
    "image": e["IMAGE"], "model_version": e["VERSION"], "git_commit": e["GIT_SHA"], "started": e["STARTED"],
    "finished": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "smoke": {"v1": e["SMOKE_V1"], "v2": e["SMOKE_V2"], "v2_checks": checks},
}
if record["status"] != "dry_run":
    pathlib.Path(sys.argv[1]).write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({k: record[k] for k in ("status", "url", "revision", "image")}, indent=2))
PY
[[ "${STATUS}" == "deploy_failed" ]] && fail "the new revision failed to start; ${REVISION} keeps serving"
[[ "${STATUS}" == "smoke_failed" ]] && fail "smoke test failed (v1 ${SMOKE_V1}, v2 ${SMOKE_V2}); revision ${REVISION}"
echo "Staging: ${URL}"
