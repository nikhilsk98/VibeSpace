"""Serving settings: ``configs/serving.yaml`` plus environment overrides.

Environment variables (all optional):

- ``VIBESPACE_ASSETS_DIR``: folder with ``model/``, ``encoder/``, ``catalog/`` and ``reference/``
  (default ``Deployment/assets``; ``/app/assets`` in the image).
- ``VIBESPACE_CONFIG_DIR``: folder with ``serving.yaml`` and the mood mapping
  (default ``Deployment/configs``).
- ``VIBESPACE_ENCODER``: encoder folder or model name (default ``<assets>/encoder``).
- ``VIBESPACE_FAIL_HEALTH``: when ``1``, ``/health`` answers 503. Only used by the rollback test, to deploy a
  deliberately broken revision.
- ``IMAGE_BUILD_TIME`` / ``IMAGE_GIT_COMMIT``: written into the image at build time, shown by ``/model-info``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    """Resolved serving settings."""

    assets_dir: Path
    config_dir: Path
    encoder_path: str
    mood_mapping_file: Path
    poster_base_url: str
    trailer_base_url: str
    recommend: dict[str, Any] = field(default_factory=dict)
    limits: dict[str, Any] = field(default_factory=dict)
    torch_threads: int = 2
    fail_health: bool = False
    fault_rate: float = 0.0
    fault_after_requests: int = 0
    flags: dict[str, str] = field(default_factory=dict)
    build_time: str | None = None
    git_commit: str | None = None

    @property
    def model_dir(self) -> Path:
        """Champion bundle folder."""
        return self.assets_dir / "model"

    @property
    def catalog_file(self) -> Path:
        """Catalog DNA table built at image build time."""
        return self.assets_dir / "catalog" / "catalog_dna.parquet"

    @property
    def recsys_manifest_file(self) -> Path:
        """Champion versions of catalog DNA, two-tower and ranker pulled at build time (C2, C3)."""
        return self.assets_dir / "recsys_manifest.json"

    @property
    def build_info_file(self) -> Path:
        """Build metadata written by the image build (catalog size, parity check)."""
        return self.assets_dir / "build_info.json"


def load_settings(env: dict[str, str] | None = None) -> Settings:
    """Read ``serving.yaml`` and apply the environment overrides."""
    env = dict(os.environ if env is None else env)
    config_dir = Path(env.get("VIBESPACE_CONFIG_DIR") or DEPLOYMENT_DIR / "configs")
    assets_dir = Path(env.get("VIBESPACE_ASSETS_DIR") or DEPLOYMENT_DIR / "assets")
    raw = yaml.safe_load((config_dir / "serving.yaml").read_text(encoding="utf-8")) or {}
    return Settings(
        assets_dir=assets_dir,
        config_dir=config_dir,
        encoder_path=env.get("VIBESPACE_ENCODER") or str(assets_dir / "encoder"),
        mood_mapping_file=config_dir / raw.get("mood_mapping_file", "mood_mapping_v1.yaml"),
        poster_base_url=str(raw.get("poster_base_url", "https://image.tmdb.org/t/p/w342")),
        trailer_base_url=str(raw.get("trailer_base_url", "https://www.youtube.com/watch?v=")),
        recommend=dict(raw.get("recommend", {})),
        limits=dict(raw.get("limits", {})),
        torch_threads=int(env.get("TORCH_THREADS") or raw.get("torch_threads", 2)),
        fail_health=env.get("VIBESPACE_FAIL_HEALTH", "") == "1",
        fault_rate=min(1.0, max(0.0, float(env.get("VIBESPACE_FAULT_RATE") or 0.0))),
        fault_after_requests=max(0, int(env.get("VIBESPACE_FAULT_AFTER_REQUESTS") or 0)),
        flags={key: env[key] for key in ("RETRIEVER", "RANKER") if env.get(key)},
        build_time=env.get("IMAGE_BUILD_TIME") or None,
        git_commit=env.get("IMAGE_GIT_COMMIT") or None,
    )
