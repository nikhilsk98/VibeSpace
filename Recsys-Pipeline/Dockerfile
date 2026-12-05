# VibeSpace recsys trainer image (CPU only, non-root, multi-stage).
# Build from the repository root (the image also needs the Model-Pipeline package):
#   docker build -f Recsys-Pipeline/Dockerfile -t vibespace-recsys-trainer .
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build

# CPU-only PyTorch first (same version as requirements.txt), then the pinned requirements
COPY Recsys-Pipeline/requirements.txt Recsys-Pipeline/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
    && pip install -r Recsys-Pipeline/requirements.txt

COPY Model-Pipeline/pyproject.toml Model-Pipeline/pyproject.toml
COPY Model-Pipeline/src Model-Pipeline/src
COPY Recsys-Pipeline/pyproject.toml Recsys-Pipeline/pyproject.toml
COPY Recsys-Pipeline/src Recsys-Pipeline/src
RUN pip install --no-deps ./Model-Pipeline ./Recsys-Pipeline


FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet \
    MPLBACKEND=Agg \
    PATH=/opt/venv/bin:$PATH

# libgomp1: OpenMP runtime used by LightGBM and PyTorch on Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 vibespace

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app/Recsys-Pipeline
COPY --chown=vibespace:vibespace Recsys-Pipeline/configs ./configs
RUN mkdir -p data artifacts reports mlflow ci-out && chown -R vibespace:vibespace /app

USER vibespace

# Mount the repository's Data-Pipeline/ read-only at /app/Data-Pipeline (paths in configs/ are relative).
ENTRYPOINT ["python", "-m", "vibespace_recsys"]
CMD ["--help"]
