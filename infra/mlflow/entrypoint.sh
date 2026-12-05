#!/bin/sh
# Start the MLflow server. Required: MLFLOW_BACKEND_STORE_URI (secret), MLFLOW_ARTIFACTS_DESTINATION (gs://...).
# The database schema is created or upgraded by the server on start.
set -eu
: "${MLFLOW_BACKEND_STORE_URI:?MLFLOW_BACKEND_STORE_URI is required}"
: "${MLFLOW_ARTIFACTS_DESTINATION:?MLFLOW_ARTIFACTS_DESTINATION is required}"
exec mlflow server \
  --backend-store-uri "${MLFLOW_BACKEND_STORE_URI}" \
  --artifacts-destination "${MLFLOW_ARTIFACTS_DESTINATION}" \
  --serve-artifacts \
  --host 0.0.0.0 \
  --port "${PORT:-8080}" \
  --workers "${MLFLOW_WORKERS:-1}" \
  ${MLFLOW_EXTRA_ARGS:-}
