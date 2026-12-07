#!/usr/bin/env bash
# Deploy the current champion as the Cloud Run service vibespace-api: the one command anyone runs.
# No local Docker needed: the image is built by Cloud Build (or by local Docker with --builder docker, as CI does).
#
#   bash Deployment/deploy/deploy.sh                 # full deploy
#   bash Deployment/deploy/deploy.sh --dry-run       # print every step and command, change nothing
#   bash Deployment/deploy/deploy.sh --if-changed    # skip when the live service already runs the champion
#
# Options:
#   --builder cloudbuild|docker   image build (default cloudbuild; docker = buildx + push, used by GitHub Actions)
#   --version V                   deploy this registry version instead of the champion
#   --set-env KEY=VALUE           extra environment variable for the new revision (repeatable)
#   --tag NAME                    traffic tag of the new revision (default candidate)
#   --image-tag TAG               image tag (default <version>-<git sha>)
#   --skip-build                  reuse an existing image (with --image-tag)
#   --if-changed                  only deploy when the champion differs from the deployed version
#   --no-canary                   after the smoke test move 100% at once (default: canary, configs/canary.yaml)
#   --dry-run                     print the plan; no data pull, build, deploy or traffic change
#
# Steps: prerequisites -> pull champion (checksums verified) -> processed data (DVC) -> stage build context ->
# build + push image -> database (db_prepare.sh: migrations, catalog, details through the Cloud SQL Auth Proxy) ->
# deploy a new revision with NO traffic and a tag (Cloud SQL, Redis, Firebase, secrets from Secret Manager, the same
# wiring as staging) -> smoke test on the tagged URL ->
# pass: canary 10% -> 50% -> 100% (deploy/canary.py) | smoke fail: traffic stays on the previous revision, exit 1
# | canary breach: traffic back to the previous revision (100%), exit 3.
# The result (version, revision, URL, smoke checks) is printed and written to Deployment/deploy/last_deploy.json
# (a dry run writes deploy/last_deploy_dry_run.json, so the record of the real deployment is kept).
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVING_DIR="$(cd "${DEPLOY_DIR}/.." && pwd)"
REPO_DIR="$(cd "${SERVING_DIR}/.." && pwd)"

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${REGION:-us-east1}"
SERVICE="${SERVICE:-vibespace-api}"
IMAGES_REPO="${IMAGES_REPO:-vibespace-images}"
RUN_SA_NAME="${RUN_SA_NAME:-vibespace-run}"
SQL_INSTANCE="${SQL_INSTANCE:-vibespace-db}"
# secrets mounted as environment variables (values never leave Secret Manager): name=secret
RUN_SECRETS="DATABASE_URL=vibespace-db-url:latest,REDIS_URL=vibespace-redis-url:latest"
RUN_SECRETS="${RUN_SECRETS},TMDB_API_KEY=vibespace-tmdb-key:latest,OMDB_API_KEY=vibespace-omdb-key:latest"
PYTHON="${PYTHON:-python3}"
CANARY_PYTHON="${CANARY_PYTHON:-}"  # Python with PyYAML for deploy/canary.py (default: Deployment/.venv, else PYTHON)
DVC_CONSTRAINTS_BASE="https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5"
STATUS_FILE="${STATUS_FILE:-}"  # default: deploy/last_deploy.json (dry runs: last_deploy_dry_run.json)
PROCESSED_FILES=(movies_clean.parquet movie_dna_labels.parquet plot_embeddings.npy plot_embeddings_index.parquet)

BUILDER="cloudbuild"
DRY_RUN=0
IF_CHANGED=0
SKIP_BUILD=0
CANARY=1
VERSION=""
TAG="candidate"
IMAGE_TAG=""
EXTRA_ENV=()

usage() { sed -n '2,23p' "$0"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --builder) BUILDER="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --set-env) EXTRA_ENV+=("$2"); shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --image-tag) IMAGE_TAG="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --if-changed) IF_CHANGED=1; shift ;;
    --no-canary) CANARY=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${STATUS_FILE}" ]]; then
  if (( DRY_RUN )); then STATUS_FILE="${DEPLOY_DIR}/last_deploy_dry_run.json"; else STATUS_FILE="${DEPLOY_DIR}/last_deploy.json"; fi
fi

step() { printf '\n==> [%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
fail() { echo "deploy: $*" >&2; exit 1; }
run() {  # run a command, or only print it in dry-run mode
  if (( DRY_RUN )); then printf '    [dry-run] %s\n' "$*"; else "$@"; fi
}
helpers() { "${PYTHON}" "${DEPLOY_DIR}/helpers.py" "$@"; }
record() { helpers record --file "${STATUS_FILE}" "$@"; }

# ------------------------------------------------------------------ 1. prerequisites
step "1/8 Prerequisites"
command -v gcloud >/dev/null || fail "gcloud is not installed (https://cloud.google.com/sdk/docs/install)"
command -v curl >/dev/null || fail "curl is not installed"
"${PYTHON}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || fail "${PYTHON} must be Python 3.10 or newer"
[[ -n "${PROJECT_ID}" ]] || fail "no Google Cloud project: run 'gcloud config set project vibespace-mlops'"
if ! gcloud auth print-access-token >/dev/null 2>&1; then
  fail "not logged in to Google Cloud: run 'gcloud auth login' (and 'gcloud auth application-default login')"
fi
if [[ -z "${CANARY_PYTHON}" ]]; then
  if [[ -x "${SERVING_DIR}/.venv/bin/python" ]]; then CANARY_PYTHON="${SERVING_DIR}/.venv/bin/python"; else CANARY_PYTHON="${PYTHON}"; fi
fi
if (( CANARY )); then
  "${CANARY_PYTHON}" -c 'import yaml' 2>/dev/null \
    || fail "the canary needs PyYAML: pip install pyyaml (or set CANARY_PYTHON, or pass --no-canary)"
fi
case "${BUILDER}" in
  cloudbuild) ;;
  docker) command -v docker >/dev/null || fail "--builder docker needs Docker" ;;
  *) fail "--builder must be cloudbuild or docker" ;;
esac
GIT_SHA="$(git -C "${REPO_DIR}" rev-parse --short=7 HEAD 2>/dev/null || echo nogit)"
IMAGE_BASE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${IMAGES_REPO}/${SERVICE}"
RUN_SA="${RUN_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
echo "    project ${PROJECT_ID}, region ${REGION}, service ${SERVICE}, builder ${BUILDER}, commit ${GIT_SHA}"
(( DRY_RUN )) && echo "    DRY RUN: nothing is pulled, built, deployed or changed"

SERVICE_JSON="$(gcloud run services describe "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
  --format=json 2>/dev/null || true)"
SERVICE_EXISTS=0; [[ -n "${SERVICE_JSON}" ]] && SERVICE_EXISTS=1
PREVIOUS_REVISION="$(printf '%s' "${SERVICE_JSON}" | helpers serving-revision)"
LIVE_URL="$(printf '%s' "${SERVICE_JSON}" | "${PYTHON}" -c \
  'import json,sys; t=sys.stdin.read().strip(); print((json.loads(t).get("status") or {}).get("url","") if t else "")')"
DEPLOYED_VERSION=""
if [[ -n "${LIVE_URL}" ]]; then
  DEPLOYED_VERSION="$(curl -sS --max-time 90 "${LIVE_URL}/model-info" 2>/dev/null | helpers model-version || true)"
fi
echo "    service exists: $([[ ${SERVICE_EXISTS} == 1 ]] && echo yes || echo no)" \
  "| serving revision: ${PREVIOUS_REVISION:-none} | deployed model: ${DEPLOYED_VERSION:-none}"

# ------------------------------------------------------------------ 2. champion
step "2/8 Champion bundles from the model registry (Movie DNA, catalog DNA, two-tower, ranker)"
if [[ -z "${VERSION}" ]]; then
  VERSION="$("${PYTHON}" "${SERVING_DIR}/scripts/pull_champion.py" --print-version)" \
    || fail "could not read the champion from the registry"
fi
echo "    model version to deploy: ${VERSION}"
if (( IF_CHANGED )) && [[ "$(helpers champion-changed --champion "${VERSION}" --deployed "${DEPLOYED_VERSION}")" == "false" ]]; then
  echo "    the live service already runs ${VERSION}: nothing to deploy (--if-changed)"
  record --status skipped --version "${VERSION}" --revision "${PREVIOUS_REVISION}" --url "${LIVE_URL}" \
    --reason "champion unchanged" >/dev/null
  exit 0
fi
run "${PYTHON}" "${SERVING_DIR}/scripts/pull_champion.py" --version "${VERSION}"
# C2 catalog DNA + C3 two-tower / ranker champions (missing ones fall back: RETRIEVER=dna, RANKER=score)
run "${PYTHON}" "${SERVING_DIR}/scripts/pull_recsys.py"

# ------------------------------------------------------------------ 3. data
step "3/8 Processed catalog data (DVC, gs://vibespace-dvc-nsk)"
missing=0
for name in "${PROCESSED_FILES[@]}"; do
  [[ -f "${REPO_DIR}/Data-Pipeline/data/processed/${name}" ]] || missing=1
done
if (( missing == 0 )); then
  echo "    all four model inputs are present (their MD5s are checked against dvc.lock during the build)"
else
  DVC_BIN="$(command -v dvc || true)"
  if [[ -z "${DVC_BIN}" ]]; then
    DVC_BIN="${SERVING_DIR}/build/dvc-venv/bin/dvc"
    if [[ ! -x "${DVC_BIN}" ]]; then
      py_minor="$("${PYTHON}" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
      constraints="${DVC_CONSTRAINTS_BASE}/constraints-${py_minor}.txt"
      constraint_args=()
      if curl -sfI "${constraints}" > /dev/null 2>&1; then
        constraint_args=(--constraint "${constraints}")
        echo "    installing dvc[gs]==3.59.1 into Deployment/build/dvc-venv (Airflow ${py_minor} constraints)"
      else  # Airflow 2.10.5 publishes constraints for Python 3.8-3.12 only; pin what dvc 3.59.1 needs
        constraint_args=("pathspec==0.12.1")
        echo "    installing dvc[gs]==3.59.1 into Deployment/build/dvc-venv (Python ${py_minor}: no Airflow constraints, pathspec pinned)"
      fi
      run "${PYTHON}" -m venv "${SERVING_DIR}/build/dvc-venv"
      run "${SERVING_DIR}/build/dvc-venv/bin/pip" install --quiet "dvc[gs]==3.59.1" \
        "${constraint_args[@]+"${constraint_args[@]}"}"
    fi
  fi
  targets=()
  for name in "${PROCESSED_FILES[@]}"; do targets+=("Data-Pipeline/data/processed/${name}"); done
  (cd "${REPO_DIR}" && run "${DVC_BIN}" pull "${targets[@]}")
fi

# ------------------------------------------------------------------ 4. build context
step "4/8 Stage the build context"
CONTEXT="${SERVING_DIR}/build/context"
run bash "${DEPLOY_DIR}/stage_context.sh" "${CONTEXT}"

# ------------------------------------------------------------------ 5. image
IMAGE_TAG="${IMAGE_TAG:-${VERSION}-${GIT_SHA}}"
IMAGE="${IMAGE_BASE}:${IMAGE_TAG}"
BUILD_TIME="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
step "5/8 Build and push ${IMAGE}"
if (( SKIP_BUILD )); then
  echo "    --skip-build: reusing ${IMAGE}"
elif [[ "${BUILDER}" == "cloudbuild" ]]; then
  run gcloud builds submit "${CONTEXT}" --project "${PROJECT_ID}" --region "${REGION}" \
    --config "${DEPLOY_DIR}/cloudbuild.yaml" \
    --gcs-source-staging-dir "gs://${PROJECT_ID}_cloudbuild/source" \
    --substitutions "_IMAGE=${IMAGE},_GIT_COMMIT=${GIT_SHA},_BUILD_TIME=${BUILD_TIME}"
else
  run gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
  run docker buildx build --platform linux/amd64 --push --tag "${IMAGE}" \
    --build-arg "GIT_COMMIT=${GIT_SHA}" --build-arg "IMAGE_BUILD_TIME=${BUILD_TIME}" "${CONTEXT}"
fi

# ------------------------------------------------------------------ 5b. database (before any revision can use it)
step "5b/8 Database: migrations, catalog, movie details (db_prepare.sh)"
DB_ARGS=()
(( DRY_RUN )) && DB_ARGS+=(--dry-run)
DVC_BIN="${DVC_BIN:-$(command -v dvc || true)}"
[[ -z "${DVC_BIN}" && -x "${SERVING_DIR}/build/dvc-venv/bin/dvc" ]] && DVC_BIN="${SERVING_DIR}/build/dvc-venv/bin/dvc"
DVC_BIN="${DVC_BIN}" PROJECT_ID="${PROJECT_ID}" SQL_INSTANCE="${SQL_INSTANCE}" \
  bash "${DEPLOY_DIR}/db_prepare.sh" "${DB_ARGS[@]+"${DB_ARGS[@]}"}" \
  || fail "database preparation failed: nothing was deployed, traffic is unchanged"
SQL_CONNECTION="${PROJECT_ID}:${REGION}:${SQL_INSTANCE}"

# ------------------------------------------------------------------ 6. new revision without traffic
step "6/8 Deploy a new revision (tag ${TAG})"
# production asks for the two-tower retriever and the score ranker; the image falls back to dna when a bundle is
# missing. RANKER=lightgbm loads the C3 ranker, which v2.1 keeps off: it orders the deck by viewing history and
# ignores tonight's mood (bug log D07), so the match meter does not fill
env_vars="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},TORCH_THREADS=1"
env_vars="${env_vars},RETRIEVER=${RETRIEVER:-two_tower},RANKER=${RANKER:-score}"
# API v2 + the app (/api): Firebase Auth, tracing (same as staging, infra/terraform/run_staging.tf)
env_vars="${env_vars},VIBESPACE_ENV=production,FIREBASE_PROJECT_ID=${PROJECT_ID},TRACING=cloud_trace,TRACE_SAMPLE_RATIO=0.1"
# public Firebase web config for the browser (GET /api/config); without it the app offers guest mode only
firebase_web="$(PROJECT_ID="${PROJECT_ID}" bash "${DEPLOY_DIR}/firebase_web.sh")"
if [[ -n "${firebase_web}" ]]; then
  env_vars="${env_vars},${firebase_web}"
else
  echo "    WARNING: no Firebase web config found: sign-in stays off (guest mode only)"
fi
for kv in "${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}"; do env_vars="${env_vars},${kv}"; done
# concurrency 40 as on staging: one page load of the app sends a burst of parallel requests (code, posters, /api),
# and at 10 two visitors could already start a second instance and wait for its cold start
deploy_args=(
  run deploy "${SERVICE}" --image "${IMAGE}" --region "${REGION}" --project "${PROJECT_ID}"
  --service-account "${RUN_SA}" --cpu 1 --memory 2Gi --cpu-boost --concurrency 40 --timeout 60
  --min-instances 0 --max-instances 2 --port 8080 --tag "${TAG}"
  --labels "app=vibespace,model-version=${VERSION},commit=${GIT_SHA}"
  --add-cloudsql-instances "${SQL_CONNECTION}" --set-secrets "${RUN_SECRETS}"
  --set-env-vars "${env_vars}" --quiet
)
if (( SERVICE_EXISTS )); then
  deploy_args+=(--no-traffic)
else
  echo "    first deployment: the service is created (public, unauthenticated) and the first revision serves"
  deploy_args+=(--allow-unauthenticated)
fi
run gcloud "${deploy_args[@]}"

if (( DRY_RUN )); then
  CANDIDATE_REVISION="<new revision>"
  CANDIDATE_URL="https://${TAG}---${SERVICE}-<hash>.${REGION}.run.app"
else
  SERVICE_JSON="$(gcloud run services describe "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" --format=json)"
  read -r CANDIDATE_REVISION CANDIDATE_URL <<<"$(printf '%s' "${SERVICE_JSON}" | helpers tag-info --tag "${TAG}")"
  LIVE_URL="$(printf '%s' "${SERVICE_JSON}" | "${PYTHON}" -c 'import json,sys; print(json.load(sys.stdin)["status"]["url"])')"
fi
echo "    new revision ${CANDIDATE_REVISION} at ${CANDIDATE_URL}"

# ------------------------------------------------------------------ 7. smoke test
step "7/8 Smoke test on the tagged URL"
SMOKE_RESULT="${SERVING_DIR}/build/smoke_result.json"
smoke_ok=1
if (( DRY_RUN )); then
  echo "    [dry-run] bash ${DEPLOY_DIR}/smoke_test.sh ${CANDIDATE_URL} ${VERSION}"
else
  mkdir -p "${SERVING_DIR}/build"
  bash "${DEPLOY_DIR}/smoke_test.sh" "${CANDIDATE_URL}" "${VERSION}" "${SMOKE_RESULT}" || smoke_ok=0
fi

# ------------------------------------------------------------------ 8. traffic
step "8/8 Traffic"
CANARY_RESULT="${SERVING_DIR}/build/canary_result.json"
if (( DRY_RUN )); then
  if (( CANARY && SERVICE_EXISTS )); then
    echo "    [dry-run] pass: ${CANARY_PYTHON} ${DEPLOY_DIR}/canary.py (steps from configs/canary.yaml) --candidate-revision <new revision> --stable-revision ${PREVIOUS_REVISION:-<previous>}"
    echo "    [dry-run] canary breach: traffic back to ${PREVIOUS_REVISION:-the previous revision} (100%), exit 3"
  else
    echo "    [dry-run] pass: gcloud run services update-traffic ${SERVICE} --to-revisions <new revision>=100"
  fi
  echo "    [dry-run] fail: traffic stays on ${PREVIOUS_REVISION:-the previous revision}, exit 1"
  record --status dry_run --version "${VERSION}" --image "${IMAGE}" --previous-revision "${PREVIOUS_REVISION}" \
    --url "${LIVE_URL}" --reason "dry run" >/dev/null
  echo "DRY RUN complete: would deploy ${VERSION} as ${IMAGE}"
  exit 0
fi
if (( smoke_ok )) && (( CANARY && SERVICE_EXISTS )) && [[ -n "${PREVIOUS_REVISION}" ]] \
  && [[ "${PREVIOUS_REVISION}" != "${CANDIDATE_REVISION}" ]]; then
  canary_code=0
  "${CANARY_PYTHON}" "${DEPLOY_DIR}/canary.py" --service "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
    --candidate-revision "${CANDIDATE_REVISION}" --stable-revision "${PREVIOUS_REVISION}" \
    --candidate-url "${CANDIDATE_URL}" --out "${CANARY_RESULT}" || canary_code=$?
  if (( canary_code == 0 )); then
    record --status deployed --version "${VERSION}" --revision "${CANDIDATE_REVISION}" \
      --previous-revision "${PREVIOUS_REVISION}" --url "${LIVE_URL}" --candidate-url "${CANDIDATE_URL}" \
      --image "${IMAGE}" --smoke "${SMOKE_RESULT}" --canary "${CANARY_RESULT}"
    echo
    echo "DEPLOYED ${VERSION}: canary passed, revision ${CANDIDATE_REVISION} now serves 100% of the traffic"
    echo "Live URL: ${LIVE_URL}"
    exit 0
  fi
  reason="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["reason"])' "${CANARY_RESULT}" 2>/dev/null \
    || echo "canary did not finish on ${CANDIDATE_REVISION}")"
  if (( canary_code == 3 )); then status="canary_rolled_back"; else status="failed"; fi
  record --status "${status}" --version "${VERSION}" --revision "${PREVIOUS_REVISION}" \
    --previous-revision "${PREVIOUS_REVISION}" --url "${LIVE_URL}" --candidate-url "${CANDIDATE_URL}" \
    --image "${IMAGE}" --reason "${reason}" --smoke "${SMOKE_RESULT}" --canary "${CANARY_RESULT}"
  gcloud run services update-traffic "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
    --remove-tags "${TAG}" --quiet || echo "    could not remove tag ${TAG} (remove it by hand)"
  echo
  echo "CANARY ROLLED BACK: ${reason}"
  echo "    traffic is back on ${PREVIOUS_REVISION} (100%); ${CANDIDATE_REVISION} keeps 0% for debugging"
  if (( canary_code == 3 )); then exit 3; fi
  exit 1
fi
if (( smoke_ok )); then
  gcloud run services update-traffic "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
    --to-revisions "${CANDIDATE_REVISION}=100" --quiet
  record --status deployed --version "${VERSION}" --revision "${CANDIDATE_REVISION}" \
    --previous-revision "${PREVIOUS_REVISION}" --url "${LIVE_URL}" --candidate-url "${CANDIDATE_URL}" \
    --image "${IMAGE}" --smoke "${SMOKE_RESULT}"
  echo
  echo "DEPLOYED ${VERSION}: revision ${CANDIDATE_REVISION} now serves 100% of the traffic"
  echo "Live URL: ${LIVE_URL}"
  exit 0
fi

if (( SERVICE_EXISTS )) && [[ -n "${PREVIOUS_REVISION}" ]]; then
  reason="smoke test failed on ${CANDIDATE_REVISION}; traffic stays on ${PREVIOUS_REVISION}"
  record --status rolled_back --version "${VERSION}" --revision "${PREVIOUS_REVISION}" \
    --previous-revision "${PREVIOUS_REVISION}" --url "${LIVE_URL}" --candidate-url "${CANDIDATE_URL}" \
    --image "${IMAGE}" --reason "${reason}" --smoke "${SMOKE_RESULT}"
  # the failed revision keeps 0% traffic (kept for debugging); its tag URL is removed
  gcloud run services update-traffic "${SERVICE}" --region "${REGION}" --project "${PROJECT_ID}" \
    --remove-tags "${TAG}" --quiet || echo "    could not remove tag ${TAG} (remove it by hand)"
  echo
  echo "ROLLED BACK: ${reason}"
  echo "    the failed revision ${CANDIDATE_REVISION} has no traffic; Cloud Run keeps it as the latest created"
  echo "    revision until the next deploy (see Deployment/README.md, Troubleshooting)"
else
  record --status failed --version "${VERSION}" --revision "${CANDIDATE_REVISION}" --url "${LIVE_URL}" \
    --image "${IMAGE}" --reason "smoke test failed on the first revision" --smoke "${SMOKE_RESULT}"
  echo
  echo "FAILED: the first revision did not pass the smoke test"
fi
exit 1
