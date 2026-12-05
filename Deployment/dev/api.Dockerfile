# Development image of the API (docker-compose.dev.yml): same dependencies and code as the Cloud Run image, but
# without the build-time model assets. v1 endpoints work when Deployment/assets is mounted with a built champion
# bundle and catalog (VIBESPACE_V1=auto); API v2 only needs the database. Build context: the repository root.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/tmp/huggingface \
    TOKENIZERS_PARALLELISM=false \
    PORT=8080

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY Deployment/requirements.txt ./requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
    && pip install -r requirements.txt

COPY Model-Pipeline/pyproject.toml /opt/model-pipeline/pyproject.toml
COPY Model-Pipeline/src /opt/model-pipeline/src
RUN pip install --no-deps /opt/model-pipeline && rm -rf /opt/model-pipeline

COPY Deployment/app ./app
COPY Deployment/configs ./configs
COPY Deployment/scripts ./scripts
COPY Deployment/monitoring ./monitoring
COPY Deployment/migrations ./migrations
COPY Deployment/alembic.ini ./alembic.ini

RUN useradd --create-home --uid 10001 vibespace
USER vibespace
EXPOSE 8080
CMD ["python", "-m", "app"]
