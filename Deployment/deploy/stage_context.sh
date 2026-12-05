#!/usr/bin/env bash
# Stage the Docker build context for the serving image (used by deploy.sh, also for local Docker builds).
#
#   bash Deployment/deploy/stage_context.sh [CONTEXT_DIR]      # default: Deployment/build/context
#
# Copies only what the image needs, in the repository layout the Dockerfile expects:
#   Dockerfile
#   Deployment/{requirements.txt,alembic.ini,app,configs,scripts,monitoring,migrations,assets/model}
#   Deployment/assets/{recsys/,recsys_manifest.json}  (C2/C3 champions from scripts/pull_recsys.py; may be empty)
#   Model-Pipeline/{pyproject.toml,src,configs}
#   Recsys-Pipeline/{pyproject.toml,src}
#   Data-Pipeline/{dvc.lock,data/processed/<4 model inputs>}
#   frontend/ (sources only: no node_modules, dist or test output; the image builds it)
# Requires the champion bundle in Deployment/assets/model (scripts/pull_champion.py) and the processed data
# (dvc pull). Prints the context folder and its size.
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "${DEPLOY_DIR}/.." && pwd)"
CONTEXT="${1:-${DEPLOY_DIR}/build/context}"
PROCESSED_FILES=(movies_clean.parquet movie_dna_labels.parquet plot_embeddings.npy plot_embeddings_index.parquet)

fail() { echo "stage_context: $*" >&2; exit 1; }

[[ -f "${DEPLOY_DIR}/assets/model/champion.json" ]] \
  || fail "no champion bundle in Deployment/assets/model (run: python3 Deployment/scripts/pull_champion.py)"
for name in "${PROCESSED_FILES[@]}"; do
  [[ -f "${REPO_DIR}/Data-Pipeline/data/processed/${name}" ]] \
    || fail "missing Data-Pipeline/data/processed/${name} (run dvc pull, see Deployment/README.md)"
done

# copy a folder without caches / virtual environments
copy_tree() {  # source dest
  mkdir -p "$2"
  (cd "$1" && tar --exclude='__pycache__' --exclude='*.pyc' --exclude='.venv*' --exclude='.pytest_cache' \
    --exclude='.ruff_cache' -cf - .) | (cd "$2" && tar -xf -)
}

rm -rf "${CONTEXT}"
mkdir -p "${CONTEXT}/Deployment/assets" "${CONTEXT}/Model-Pipeline" "${CONTEXT}/Recsys-Pipeline" "${CONTEXT}/Data-Pipeline/data/processed"

cp "${DEPLOY_DIR}/Dockerfile" "${CONTEXT}/Dockerfile"
cp "${DEPLOY_DIR}/requirements.txt" "${CONTEXT}/Deployment/requirements.txt"
cp "${DEPLOY_DIR}/alembic.ini" "${CONTEXT}/Deployment/alembic.ini"
for dir in app configs scripts monitoring migrations; do
  copy_tree "${DEPLOY_DIR}/${dir}" "${CONTEXT}/Deployment/${dir}"
done
copy_tree "${DEPLOY_DIR}/assets/model" "${CONTEXT}/Deployment/assets/model"
# C2/C3 champions pulled by scripts/pull_recsys.py (optional: an empty folder means RETRIEVER/RANKER fall back)
mkdir -p "${CONTEXT}/Deployment/assets/recsys"
if [[ -d "${DEPLOY_DIR}/assets/recsys" ]]; then copy_tree "${DEPLOY_DIR}/assets/recsys" "${CONTEXT}/Deployment/assets/recsys"; fi
if [[ -f "${DEPLOY_DIR}/assets/recsys_manifest.json" ]]; then
  cp "${DEPLOY_DIR}/assets/recsys_manifest.json" "${CONTEXT}/Deployment/assets/recsys_manifest.json"
else
  echo '{"components": {}}' >"${CONTEXT}/Deployment/assets/recsys_manifest.json"
fi

cp "${REPO_DIR}/Model-Pipeline/pyproject.toml" "${CONTEXT}/Model-Pipeline/pyproject.toml"
copy_tree "${REPO_DIR}/Model-Pipeline/src" "${CONTEXT}/Model-Pipeline/src"
copy_tree "${REPO_DIR}/Model-Pipeline/configs" "${CONTEXT}/Model-Pipeline/configs"

cp "${REPO_DIR}/Recsys-Pipeline/pyproject.toml" "${CONTEXT}/Recsys-Pipeline/pyproject.toml"
copy_tree "${REPO_DIR}/Recsys-Pipeline/src" "${CONTEXT}/Recsys-Pipeline/src"

cp "${REPO_DIR}/Data-Pipeline/dvc.lock" "${CONTEXT}/Data-Pipeline/dvc.lock"
for name in "${PROCESSED_FILES[@]}"; do
  cp "${REPO_DIR}/Data-Pipeline/data/processed/${name}" "${CONTEXT}/Data-Pipeline/data/processed/${name}"
done

# the web app sources (the Dockerfile's frontend stage runs npm ci + vite build)
mkdir -p "${CONTEXT}/frontend"
(cd "${REPO_DIR}/frontend" && tar --exclude='./node_modules' --exclude='./dist' --exclude='./coverage' \
  --exclude='./playwright-report' --exclude='./test-results' --exclude='./.lighthouse' --exclude='./.openapi.json' \
  -cf - .) | (cd "${CONTEXT}/frontend" && tar -xf -)

echo "Build context: ${CONTEXT} ($(du -sh "${CONTEXT}" | cut -f1))"
