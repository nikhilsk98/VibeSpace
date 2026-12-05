# VibeSpace serving API image (Cloud Run services vibespace-api and vibespace-api-staging). CPU only, non-root.
#
# Build context: the folder staged by deploy/stage_context.sh (same layout as the repository):
#   Deployment/{requirements.txt,alembic.ini,app,configs,scripts,monitoring,migrations,assets/model}
#                                                                                (champion bundle pulled from
#                                                                                the registry before the build)
#   Deployment/assets/{recsys/,recsys_manifest.json}                             C2/C3 champions (pull_recsys.py)
#   Model-Pipeline/{pyproject.toml,src,configs}                                  model + feature code
#   Recsys-Pipeline/{pyproject.toml,src}                                         C3 serving API (vibespace_recsys)
#   Data-Pipeline/{dvc.lock,data/processed/*}                                    DVC-pulled catalog data
#   frontend/{package.json,package-lock.json,index.html,src,public,...}           the web app (built here)
#
# Stages: frontend (npm ci + vite build) | base (dependencies + encoder) -> build (catalog DNA, reference,
# parity check) -> runtime (serves the API and the built web app from frontend/dist).

# ---------------------------------------------------------------------------- web app
FROM node:24-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund --ignore-scripts
COPY frontend/ ./
RUN npx tsc --noEmit && npx vite build && node scripts/check-bundle-size.mjs

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/tmp/huggingface \
    TOKENIZERS_PARALLELISM=false

# libgomp1: OpenMP runtime used by LightGBM and PyTorch
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY Deployment/requirements.txt ./requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
    && pip install -r requirements.txt

# model + feature code from Model-Pipeline (the exact training code), without re-resolving dependencies
COPY Model-Pipeline/pyproject.toml /opt/model-pipeline/pyproject.toml
COPY Model-Pipeline/src /opt/model-pipeline/src
RUN pip install --no-deps /opt/model-pipeline && rm -rf /opt/model-pipeline

# recsys serving API (contract C3: two-tower encoder, LightGBM ranker) from Recsys-Pipeline; only its light
# serving dependency (onnxruntime, pinned as in Recsys-Pipeline/requirements-serving.txt) is added
COPY Recsys-Pipeline/pyproject.toml /opt/recsys-pipeline/pyproject.toml
COPY Recsys-Pipeline/src /opt/recsys-pipeline/src
RUN pip install "onnxruntime==1.32.0" \
    && pip install --no-deps /opt/recsys-pipeline && rm -rf /opt/recsys-pipeline

# sentence encoder, downloaded once at build time (the service never downloads anything at runtime)
COPY Deployment/scripts/download_encoder.py ./scripts/download_encoder.py
# (the weights file is saved owner-only; make the whole folder readable for the non-root runtime user)
RUN python scripts/download_encoder.py --dest /app/assets/encoder \
    && chmod -R a+rX /app/assets

COPY Deployment/app ./app
COPY Deployment/configs ./configs
COPY Deployment/scripts ./scripts
COPY Deployment/monitoring ./monitoring
# API v2 database migrations (alembic upgrade head runs from the deploy scripts, never at container start)
COPY Deployment/alembic.ini ./alembic.ini
COPY Deployment/migrations ./migrations

# ---------------------------------------------------------------------------- build-time artifacts
FROM base AS build

ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}

COPY Model-Pipeline/configs /build/Model-Pipeline/configs
COPY Data-Pipeline /build/Data-Pipeline
COPY Deployment/assets/model /app/assets/model

# catalog DNA (all clean movies) -> monitoring reference (champion's train + val split) -> parity check
# (serving vs offline predictions) -> mood mapping check (examples in the catalog, targets up to date)
RUN set -e; \
    cfg=/build/Model-Pipeline/configs/model_config.yaml; \
    python scripts/build_catalog_dna.py --model-config "$cfg"; \
    python scripts/build_reference.py --model-config "$cfg"; \
    python scripts/check_parity.py --model-config "$cfg"; \
    python scripts/build_mood_mapping.py --check

# ---------------------------------------------------------------------------- runtime
FROM base AS runtime

ARG IMAGE_BUILD_TIME=unknown
ARG GIT_COMMIT=unknown
ENV IMAGE_BUILD_TIME=${IMAGE_BUILD_TIME} \
    IMAGE_GIT_COMMIT=${GIT_COMMIT} \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PORT=8080

COPY --from=build /app/assets/model /app/assets/model
COPY --from=build /app/assets/catalog /app/assets/catalog
COPY --from=build /app/assets/reference /app/assets/reference
COPY --from=build /app/assets/build_info.json /app/assets/build_info.json
# C2/C3 champions (catalog DNA, two-tower, ranker) and their versions; app/recsys_wiring.py picks the flags
COPY Deployment/assets/recsys /app/assets/recsys
COPY Deployment/assets/recsys_manifest.json /app/assets/recsys_manifest.json
# the web app (React build), served by FastAPI with the SPA fallback (app/api/frontend.py)
COPY --from=frontend /frontend/dist /app/frontend/dist
ENV FRONTEND_DIST=/app/frontend/dist
# API v2 plugins (app/v2/service.py build_plugins) read the bundles from these folders; an empty folder or a
# missing vibespace_recsys package falls back to the DNA retriever and the score ranker
ENV TWO_TOWER_BUNDLE_DIR=/app/assets/recsys/two_tower \
    RANKER_BUNDLE_DIR=/app/assets/recsys/ranker

RUN useradd --create-home --uid 10001 vibespace
USER vibespace

EXPOSE 8080
CMD ["python", "-m", "app"]
