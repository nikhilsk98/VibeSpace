"""Configuration: ``configs/recsys_config.yaml`` plus environment overrides.

Relative paths are resolved against the Recsys-Pipeline folder (the parent of ``configs/``).
Environment variables:

- ``RANDOM_SEED``: global seed (default 42).
- ``VIBESPACE_RECSYS_CATALOG``: ``genome`` or ``full``.
- ``VIBESPACE_RECSYS_DNA_SOURCE``: ``labels`` or ``catalog``.
- ``VIBESPACE_RECSYS_SAMPLE_USERS``: number of sampled users (``all`` = every eligible user).
- ``VIBESPACE_RECSYS_DATA_PIPELINE_DIR``, ``VIBESPACE_RECSYS_DATA_DIR``, ``VIBESPACE_RECSYS_ARTIFACTS_DIR``,
  ``VIBESPACE_RECSYS_REPORTS_DIR``, ``VIBESPACE_RECSYS_MLFLOW_DIR``: folders.
- ``VIBESPACE_RECSYS_OVERRIDES``: JSON deep-merged into the whole config,
  e.g. ``{"two_tower": {"max_epochs": 2}}``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from vibespace_model.config import DNA_DIMENSIONS, deep_merge

from vibespace_recsys.errors import ConfigError

PATH_KEYS = ("data_pipeline_dir", "data_dir", "artifacts_dir", "reports_dir", "mlflow_dir")
_ENV_PREFIX = "VIBESPACE_RECSYS_"


#: Optional inputs of the v2.1 ranker features and the mood-session evaluator, with their default locations
#: (``{root}`` = Recsys-Pipeline, ``{dp}`` = data_pipeline_dir, ``{full}`` = catalog_full_dir). ``null`` in
#: the YAML disables an input; a missing file falls back as documented in ``signals.py`` /
#: ``app_sessions.py``.
OPTIONAL_PATHS: dict[str, str] = {
    "movie_signals_file": "{full}/movie_signals.parquet",  # contract D1
    "movie_details_file": "{full}/movie_details.parquet",  # trailers, providers (keywords capped at 20)
    "movies_catalog_file": "{full}/movies_catalog.parquet",  # C1: full TMDB keyword lists (D1 fallback)
    "complexity_keywords_file": "{dp}/configs/complexity_keywords.yaml",  # D1 keyword list (fallback scoring)
    "provider_tiers_file": "{dp}/configs/provider_tiers.yaml",  # D1 provider tiers
    "providers_file": "{root}/../Deployment/configs/providers_us.yaml",  # the app's provider canonicaliser
    "providers_module": "{root}/../Deployment/app/api/providers.py",
    "mood_mapping_file": "{root}/../Deployment/configs/mood_mapping_ui.yaml",  # the app's moods and feelings
}


@dataclass
class Paths:
    """Absolute locations used by a run."""

    root: Path
    data_pipeline_dir: Path
    ratings_file: Path
    processed_dir: Path
    catalog_full_dir: Path
    catalog_dna_file: Path | None
    data_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    mlflow_dir: Path
    optional: dict[str, Path | None] = field(default_factory=dict)

    @property
    def dvc_lock(self) -> Path:
        """``Data-Pipeline/dvc.lock``."""
        return self.data_pipeline_dir / "dvc.lock"


@dataclass
class RecsysConfig:
    """Typed view of the YAML configuration."""

    path: Path
    random_seed: int
    experiment_name: str
    paths: Paths
    data: dict[str, Any]
    dimensions: list[str]
    two_tower: dict[str, Any]
    ranker: dict[str, Any]
    gates: dict[str, float]
    bias: dict[str, Any]
    tuning: dict[str, Any]
    registry: dict[str, Any]
    tuned_params_file: Path
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def dna_columns(self) -> list[str]:
        """``dna_<dimension>`` column names, in contract order."""
        return [f"dna_{d}" for d in self.dimensions]

    def artifacts(self, *parts: str) -> Path:
        """A folder under ``artifacts/`` (created)."""
        path = self.paths.artifacts_dir.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def reports(self, *parts: str) -> Path:
        """A folder under ``reports/`` (created)."""
        path = self.paths.reports_dir.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def tuned(self) -> dict[str, Any]:
        """Tuned parameters (``{"two_tower": {...}, "ranker": {...}}``), empty when not tuned yet."""
        if not self.tuned_params_file.is_file():
            return {"two_tower": {}, "ranker": {}}
        content = yaml.safe_load(self.tuned_params_file.read_text(encoding="utf-8")) or {}
        return {
            "two_tower": dict(content.get("two_tower") or {}),
            "ranker": dict(content.get("ranker") or {}),
        }

    def two_tower_params(self, use_tuned: bool = True) -> dict[str, Any]:
        """Two-tower settings with tuned values merged in."""
        return {**self.two_tower, **(self.tuned()["two_tower"] if use_tuned else {})}

    def ranker_params(self, use_tuned: bool = True) -> dict[str, Any]:
        """LightGBM parameters with tuned values merged in."""
        return {**self.ranker["params"], **(self.tuned()["ranker"] if use_tuned else {})}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(content, dict):
        raise ConfigError(f"config file must contain a mapping: {path}")
    return content


def _resolve(root: Path, value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _env_overrides() -> dict[str, Any]:
    text = os.environ.get(f"{_ENV_PREFIX}OVERRIDES", "").strip()
    if not text:
        return {}
    try:
        overrides = json.loads(text)
    except ValueError as exc:
        raise ConfigError(f"{_ENV_PREFIX}OVERRIDES is not valid JSON: {exc}") from exc
    if not isinstance(overrides, dict):
        raise ConfigError(f"{_ENV_PREFIX}OVERRIDES must be a JSON object")
    return overrides


def _single_env(raw: dict[str, Any]) -> None:
    data = raw.setdefault("data", {})
    if os.environ.get(f"{_ENV_PREFIX}CATALOG"):
        data["catalog"] = os.environ[f"{_ENV_PREFIX}CATALOG"]
    if os.environ.get(f"{_ENV_PREFIX}DNA_SOURCE"):
        data["dna_source"] = os.environ[f"{_ENV_PREFIX}DNA_SOURCE"]
    sample = os.environ.get(f"{_ENV_PREFIX}SAMPLE_USERS")
    if sample:
        data["sample_users"] = None if sample.lower() == "all" else int(sample)


def _validate(cfg: RecsysConfig) -> None:
    if list(cfg.dimensions) != list(DNA_DIMENSIONS):
        raise ConfigError(f"dimensions must be the 12 DNA dimensions in order: {list(DNA_DIMENSIONS)}")
    if cfg.data.get("catalog") not in ("genome", "full"):
        raise ConfigError(f"data.catalog must be genome or full, got {cfg.data.get('catalog')!r}")
    if cfg.data.get("dna_source") not in ("labels", "catalog"):
        raise ConfigError(f"data.dna_source must be labels or catalog, got {cfg.data.get('dna_source')!r}")
    if cfg.data["dna_source"] == "catalog" and cfg.paths.catalog_dna_file is None:
        raise ConfigError("data.dna_source=catalog needs paths.catalog_dna_file (the C2 catalog DNA parquet)")
    if not 0 < float(cfg.data["test_fraction"]) < 0.5 or not 0 < float(cfg.data["val_fraction"]) < 0.5:
        raise ConfigError("test_fraction and val_fraction must be in (0, 0.5)")
    if float(cfg.data["dislike_threshold"]) >= float(cfg.data["like_threshold"]):
        raise ConfigError("dislike_threshold must be below like_threshold")
    for key in ("retrieval_vs_popularity", "retrieval_vs_dna", "ranker_vs_two_tower", "promotion_tolerance"):
        if key not in cfg.gates:
            raise ConfigError(f"gates.{key} is required")


def load_config(path: str | os.PathLike[str]) -> RecsysConfig:
    """Load the YAML config and apply environment overrides."""
    path = Path(path).expanduser().resolve()
    raw = deep_merge(_read_yaml(path), _env_overrides())
    _single_env(raw)
    root = path.parent.parent
    raw_paths = raw.get("paths") or {}
    for key in ("ratings_file", "processed_dir", "catalog_full_dir", *PATH_KEYS):
        if key not in raw_paths:
            raise ConfigError(f"missing key 'paths.{key}' in {path}")
    resolved = {
        key: _resolve(root, os.environ.get(f"{_ENV_PREFIX}{key.upper()}") or raw_paths[key])
        for key in PATH_KEYS
    }
    dna_file = raw_paths.get("catalog_dna_file")
    paths = Paths(
        root=root,
        ratings_file=_resolve(root, raw_paths["ratings_file"]),
        processed_dir=_resolve(root, raw_paths["processed_dir"]),
        catalog_full_dir=_resolve(root, raw_paths["catalog_full_dir"]),
        catalog_dna_file=_resolve(root, dna_file) if dna_file else None,
        data_pipeline_dir=resolved["data_pipeline_dir"],
        data_dir=resolved["data_dir"],
        artifacts_dir=resolved["artifacts_dir"],
        reports_dir=resolved["reports_dir"],
        mlflow_dir=resolved["mlflow_dir"],
    )
    if os.environ.get(f"{_ENV_PREFIX}DATA_PIPELINE_DIR"):
        # keep ratings and processed inputs inside an overridden Data-Pipeline folder
        dp = paths.data_pipeline_dir
        paths.ratings_file = dp / "data/raw/movielens/ml-25m/ratings.csv"
        paths.processed_dir = dp / "data/processed"
        paths.catalog_full_dir = dp / "data/processed/catalog_full"
    for key, default in OPTIONAL_PATHS.items():
        value = raw_paths.get(key, default)
        if value is None:
            paths.optional[key] = None
            continue
        text = str(value).format(root=root, dp=paths.data_pipeline_dir, full=paths.catalog_full_dir)
        paths.optional[key] = _resolve(root, text)
    try:
        cfg = RecsysConfig(
            path=path,
            random_seed=int(os.environ.get("RANDOM_SEED", raw.get("random_seed", 42))),
            experiment_name=str(raw.get("experiment_name", "vibespace-recsys")),
            paths=paths,
            data=dict(raw["data"]),
            dimensions=list(raw["dimensions"]),
            two_tower=dict(raw["two_tower"]),
            ranker=dict(raw["ranker"]),
            gates={k: float(v) for k, v in raw["gates"].items()},
            bias=dict(raw["bias"]),
            tuning=dict(raw.get("tuning") or {}),
            registry=dict(raw.get("registry") or {}),
            tuned_params_file=_resolve(root, raw.get("tuned_params_file", "configs/tuned_params.yaml")),
            raw=raw,
        )
    except KeyError as exc:
        raise ConfigError(f"missing section {exc} in {path}") from exc
    _validate(cfg)
    return cfg
