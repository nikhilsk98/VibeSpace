#!/usr/bin/env bash
# Prepare the Cloud SQL database before a production rollout (called by deploy.sh before the new revision):
#   alembic upgrade head -> scripts/load_catalog.py -> scripts/load_details.py, through with_db.sh (Cloud SQL Auth
#   Proxy; the database URL comes from Secret Manager and is never printed). Every step is idempotent (the loaders
#   skip content that is already current).
#
#   bash Deployment/deploy/db_prepare.sh [--dry-run] [--skip-catalog]
#
# Needs Python with Deployment/requirements.txt (PYTHON, default Deployment/.venv/bin/python or python3) and the
# processed data: Data-Pipeline/data/processed/catalog_full/{movies_catalog,movie_details}.parquet (pulled with
# DVC when missing and dvc is available; DVC_BIN overrides).
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVING_DIR="$(cd "${DEPLOY_DIR}/.." && pwd)"
REPO_DIR="$(cd "${SERVING_DIR}/.." && pwd)"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${SERVING_DIR}/.venv/bin/python" ]]; then PYTHON="${SERVING_DIR}/.venv/bin/python"; else PYTHON=python3; fi
fi
export PYTHON
DVC_BIN="${DVC_BIN:-$(command -v dvc || true)}"
LOADER_FILES=(catalog_full/movies_catalog.parquet catalog_full/movie_details.parquet)
DETAILS_FILE="${REPO_DIR}/Data-Pipeline/data/processed/catalog_full/movie_details.parquet"

DRY_RUN=0
SKIP_CATALOG=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --skip-catalog) SKIP_CATALOG=1; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
fail() { echo "db_prepare: $*" >&2; exit 1; }

if (( DRY_RUN )); then
  echo "    [dry-run] with_db.sh: alembic upgrade head; scripts/load_catalog.py; scripts/load_details.py"
  exit 0
fi
"${PYTHON}" - <<'PY' || fail "${PYTHON} needs the API requirements (pip install -r Deployment/requirements.txt)"
import alembic, asyncpg, pandas, pyarrow, sqlalchemy  # noqa: F401
PY
missing=()
for name in "${LOADER_FILES[@]}"; do
  [[ -f "${REPO_DIR}/Data-Pipeline/data/processed/${name}" ]] || missing+=("data/processed/${name}")
done
if (( ${#missing[@]} )) && (( ! SKIP_CATALOG )); then
  [[ -n "${DVC_BIN}" ]] || fail "missing ${missing[*]} and no dvc to pull them"
  (cd "${REPO_DIR}/Data-Pipeline" && "${DVC_BIN}" pull "${missing[@]}")
fi

cd "${SERVING_DIR}"
SKIP_CATALOG="${SKIP_CATALOG}" DETAILS_FILE="${DETAILS_FILE}" bash "${DEPLOY_DIR}/with_db.sh" bash -c '
  set -euo pipefail
  echo "    migrations (alembic upgrade head)"
  "${PYTHON}" -m alembic upgrade head
  if [[ "${SKIP_CATALOG}" == 1 ]]; then echo "    catalog and details: skipped (--skip-catalog)"; exit 0; fi
  echo "    catalog (scripts/load_catalog.py)"
  "${PYTHON}" scripts/load_catalog.py
  echo "    details + providers (scripts/load_details.py)"
  "${PYTHON}" scripts/load_details.py --file "${DETAILS_FILE}"
'
echo "    database ready"
