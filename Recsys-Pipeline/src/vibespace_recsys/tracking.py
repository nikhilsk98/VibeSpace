"""MLflow tracking for the recsys runs (reuses Model-Pipeline's helpers).

Local SQLite store ``Recsys-Pipeline/mlflow/mlflow.db`` by default; when ``MLFLOW_TRACKING_URI`` is set
(e.g. the team's ``vibespace-mlflow`` server through ``gcloud run services proxy``) that server is used.
Every run is tagged with the data version id, the split hash and the Git commit.
"""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import contextlib  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from typing import Any  # noqa: E402

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from vibespace_model.tracking import log_artifacts, log_metrics, log_params, tracking_uri  # noqa: E402

from vibespace_recsys.config import RecsysConfig  # noqa: E402

__all__ = ["log_artifacts", "log_metrics", "log_params", "run", "run_tags", "setup_tracking"]


def setup_tracking(cfg: RecsysConfig) -> str:
    """Point MLflow at the configured store and make sure the experiment exists; returns its id."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        mlflow_dir = cfg.paths.mlflow_dir
        (mlflow_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        uri = tracking_uri(mlflow_dir)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(cfg.experiment_name)
    if experiment is None:
        location = (
            None
            if os.environ.get("MLFLOW_TRACKING_URI")
            else (cfg.paths.mlflow_dir / "artifacts").resolve().as_uri()
        )
        experiment_id = client.create_experiment(cfg.experiment_name, artifact_location=location)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return str(experiment_id)


@contextlib.contextmanager
def run(name: str, tags: dict[str, Any] | None = None, nested: bool = False) -> Iterator[Any]:
    """Start a (nested) MLflow run with string tags."""
    with mlflow.start_run(run_name=name, nested=nested) as active:
        if tags:
            mlflow.set_tags({k: str(v) for k, v in tags.items()})
        yield active


def run_tags(cfg: RecsysConfig, data_version: dict[str, Any], step: str) -> dict[str, Any]:
    """Tags shared by every run."""
    return {
        "step": step,
        "data_version_id": data_version.get("data_version_id"),
        "ratings_dvc_md5": data_version.get("ratings_dvc_md5"),
        "split_hash": data_version.get("split_hash"),
        "git_commit": data_version.get("git_commit"),
        "catalog": data_version.get("catalog"),
        "dna_source": data_version.get("dna_source"),
        "seed": cfg.random_seed,
    }
