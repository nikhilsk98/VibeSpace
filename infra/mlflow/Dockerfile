# MLflow tracking server for VibeSpace (Cloud Run service vibespace-mlflow, private).
# Backend store: Cloud SQL database "mlflow" over the Cloud Run Cloud SQL socket (URL from Secret Manager
# mlflow-db-url). Artifacts: gs://vibespace-mlflow-artifacts, proxied by the server (clients need no bucket access).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080

WORKDIR /srv
COPY requirements.txt entrypoint.sh ./
RUN pip install -r requirements.txt \
    && chmod 0755 entrypoint.sh \
    && useradd --create-home --uid 10001 mlflow
USER mlflow

EXPOSE 8080
ENTRYPOINT ["/srv/entrypoint.sh"]
