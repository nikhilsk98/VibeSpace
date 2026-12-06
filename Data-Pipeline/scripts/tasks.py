"""Thin task layer: one function per pipeline step.

Each function takes the Airflow context (``**context``), builds the config from
the environment plus DAG params / trigger conf, runs the pure step function and
returns a small JSON-serialisable summary (stored as an XCom). The same
functions are used by ``scripts.run_pipeline`` to run the pipeline without
Airflow.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from typing import Any

from scripts.config import PIPELINE_ROOT, PipelineConfig, load_config
from scripts.logging_utils import get_logger, log_step, setup_logging
from scripts.run_log import record_step

logger = get_logger(__name__)

# DAG param name -> PipelineConfig field
PARAM_FIELDS = {
    "tmdb_stage": "tmdb_stage",
    "sample_size": "sample_size",
    "use_cache": "use_cache",
    "tmdb_max_workers": "tmdb_max_workers",
    "tmdb_rate_limit": "tmdb_rate_limit",
    "encoder_batch_size": "encoder_batch_size",
    "catalog": "catalog",
}


def _params(context: dict[str, Any]) -> dict[str, Any]:
    """DAG params overlaid with the trigger conf of the current DAG run."""
    params = dict(context.get("params") or {})
    dag_run = context.get("dag_run")
    conf = getattr(dag_run, "conf", None) or {}
    params.update(conf)
    return params


def build_config(context: dict[str, Any] | None = None) -> PipelineConfig:
    """Config for a task: environment first, then DAG params / conf overrides."""
    context = context or {}
    params = _params(context)
    overrides: dict[str, Any] = {}
    for param, field_name in PARAM_FIELDS.items():
        if param in params and (params[param] is not None or param == "sample_size"):
            overrides[field_name] = params[param]
    if "sample_size" in overrides and overrides["sample_size"] is not None:
        overrides["sample_size"] = int(overrides["sample_size"]) or None
    cfg = load_config(**overrides)
    os.environ.setdefault("HF_HOME", str(PIPELINE_ROOT / ".cache" / "huggingface"))
    setup_logging(cfg.logs_dir)
    return cfg


def _run(step: str, context: dict[str, Any], fn: Any, *args: Any) -> dict[str, Any]:
    """Build the config, log the step, run ``fn(cfg, *args)`` and record it in the run log.

    Start time, duration, status and the returned summary go to ``logs/runs/<run_id>.json``
    (untracked), so versioned outputs never carry run-specific values.
    """
    cfg = build_config(context)
    run_id = context.get("run_id")
    logger.info("Step %s | stage=%s sample_size=%s use_cache=%s run_id=%s", step, cfg.tmdb_stage,
                cfg.sample_size, cfg.use_cache, run_id)
    started_at, start = datetime.now(UTC), time.perf_counter()
    status, result = "failed", None
    try:
        with log_step(logger, step):
            result = fn(cfg, *args)
        status = "success"
        return result
    finally:
        try:
            record_step(cfg.logs_dir, run_id, step, started_at=started_at,
                        duration_seconds=time.perf_counter() - start, status=status,
                        details={"sample_size": cfg.sample_size, "tmdb_stage": cfg.tmdb_stage, "result": result})
        except (OSError, TypeError, ValueError) as exc:  # the run log must never fail a step
            logger.warning("Could not write the run log for %s: %s", step, exc)


def download_movielens(**context: Any) -> dict[str, Any]:
    """Download and verify MovieLens 25M."""
    from scripts.acquire_movielens import acquire_movielens

    manifest = _run("download_movielens", context, acquire_movielens)
    return {"zip_md5": manifest["zip_md5"], "skipped": manifest.get("skipped", False)}


def fetch_tmdb(**context: Any) -> dict[str, Any]:
    """Fetch TMDB details for the selected stage into the cache."""
    from scripts.acquire_tmdb import run_fetch_tmdb

    return _run("fetch_tmdb", context, run_fetch_tmdb)


def build_tmdb_table(**context: Any) -> dict[str, Any]:
    """Flatten cached TMDB JSON into a table."""
    from scripts.build_tmdb_table import run_build_tmdb_table

    return _run("build_tmdb_table", context, run_build_tmdb_table)


def validate_raw(**context: Any) -> dict[str, Any]:
    """Great Expectations checks on raw inputs."""
    from scripts.validate import run_validate_raw

    return _run("validate_raw", context, run_validate_raw)


def join_ids(**context: Any) -> dict[str, Any]:
    """Join MovieLens and TMDB."""
    from scripts.join_ids import run_join_ids

    return _run("join_ids", context, run_join_ids)


def clean(**context: Any) -> dict[str, Any]:
    """Clean the joined catalog and derive slice columns."""
    from scripts.clean import run_clean

    return _run("clean", context, run_clean)


def build_dna_labels(**context: Any) -> dict[str, Any]:
    """Build Movie DNA labels from the Tag Genome."""
    from scripts.build_dna_labels import run_build_dna_labels

    return _run("build_dna_labels", context, run_build_dna_labels)


def encode_plots(**context: Any) -> dict[str, Any]:
    """Encode plot overviews into embeddings."""
    from scripts.encode_plots import run_encode_plots

    return _run("encode_plots", context, run_encode_plots)


def validate_processed(**context: Any) -> dict[str, Any]:
    """Great Expectations checks on processed outputs."""
    from scripts.validate import run_validate_processed

    return _run("validate_processed", context, run_validate_processed)


def generate_stats(**context: Any) -> dict[str, Any]:
    """Schema + statistics and drift versus the previous run."""
    from scripts.generate_stats import run_generate_stats

    return _run("generate_stats", context, run_generate_stats, context.get("run_id"))


def detect_anomalies(**context: Any) -> dict[str, Any]:
    """Detect anomalies and alert."""
    from scripts.anomalies import run_detect_anomalies

    return _run("detect_anomalies", context, run_detect_anomalies, context.get("run_id"))


def bias_slicing(**context: Any) -> dict[str, Any]:
    """Slice-based bias analysis and mitigation."""
    from scripts.bias_slicing import run_bias_slicing

    return _run("bias_slicing", context, run_bias_slicing)


def fetch_tmdb_catalog(**context: Any) -> dict[str, Any]:
    """Fetch TMDB details of the non-genome movies (only with ``catalog=full``)."""
    from scripts.catalog_full import run_fetch_tmdb_catalog

    return _run("fetch_tmdb_catalog", context, run_fetch_tmdb_catalog)


def build_catalog_full(**context: Any) -> dict[str, Any]:
    """Build the full movie catalog (only with ``catalog=full``)."""
    from scripts.catalog_full import run_build_catalog_full

    return _run("build_catalog_full", context, run_build_catalog_full)


def encode_catalog_full(**context: Any) -> dict[str, Any]:
    """Encode the full catalog's plot overviews (only with ``catalog=full``)."""
    from scripts.catalog_full import run_encode_catalog_full

    return _run("encode_catalog_full", context, run_encode_catalog_full)


def validate_catalog_full(**context: Any) -> dict[str, Any]:
    """Validate the full catalog and write its report (only with ``catalog=full``)."""
    from scripts.catalog_full import run_validate_catalog_full

    return _run("validate_catalog_full", context, run_validate_catalog_full)


def enrich_catalog_details(**context: Any) -> dict[str, Any]:
    """Enrich the full catalog with TMDB details, providers and playable trailers (only with ``catalog=full``)."""
    from scripts.enrich_details import run_enrich_catalog_details

    return _run("enrich_catalog_details", context, run_enrich_catalog_details)


def build_movie_signals(**context: Any) -> dict[str, Any]:
    """Full catalog: keyword complexity signal (contract D1)."""
    from scripts.movie_signals import run_build_movie_signals

    return _run("build_movie_signals", context, run_build_movie_signals)


def build_provider_tiers(**context: Any) -> dict[str, Any]:
    """Full catalog: every canonical provider has a tier (contract D1)."""
    from scripts.provider_tiers import run_build_provider_tiers

    return _run("build_provider_tiers", context, run_build_provider_tiers)


def dvc_version(**context: Any) -> dict[str, Any]:
    """Commit and push outputs with DVC."""
    from scripts.dvc_versioning import version_outputs

    return _run("dvc_version", context, version_outputs)


# Execution order used outside Airflow (a valid topological order of the DAG).
PIPELINE_STEPS = (
    ("download_movielens", download_movielens),
    ("fetch_tmdb", fetch_tmdb),
    ("build_tmdb_table", build_tmdb_table),
    ("validate_raw", validate_raw),
    ("join_ids", join_ids),
    ("clean", clean),
    ("build_dna_labels", build_dna_labels),
    ("encode_plots", encode_plots),
    ("validate_processed", validate_processed),
    ("generate_stats", generate_stats),
    ("detect_anomalies", detect_anomalies),
    ("bias_slicing", bias_slicing),
    # Full catalog (contract C1): no-ops unless catalog=full; they never touch the genome outputs.
    ("fetch_tmdb_catalog", fetch_tmdb_catalog),
    ("build_catalog_full", build_catalog_full),
    ("encode_catalog_full", encode_catalog_full),
    ("validate_catalog_full", validate_catalog_full),
    ("enrich_catalog_details", enrich_catalog_details),
    ("build_movie_signals", build_movie_signals),
    ("build_provider_tiers", build_provider_tiers),
    ("dvc_version", dvc_version),
)

# Steps that build the full catalog (run after the genome steps).
CATALOG_STEPS = ("fetch_tmdb_catalog", "build_catalog_full", "encode_catalog_full", "validate_catalog_full",
                 "enrich_catalog_details", "build_movie_signals",
                 "build_provider_tiers")
