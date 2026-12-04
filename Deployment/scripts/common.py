"""Shared helpers of the build-time scripts: the DVC-versioned catalog, verified against ``dvc.lock``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from vibespace_model.config import ModelConfig, load_config
from vibespace_model.data_loader import verify_hashes

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_CONFIG = DEPLOYMENT_DIR.parent / "Model-Pipeline" / "configs" / "model_config.yaml"


@dataclass
class Catalog:
    """Clean catalog rows aligned with their plot embeddings."""

    frame: pd.DataFrame
    embeddings: np.ndarray
    hashes: dict[str, str]


def model_config(path: str | Path | None = None) -> ModelConfig:
    """The Model-Pipeline configuration (paths to the processed data and ``dvc.lock``)."""
    return load_config(Path(path) if path else DEFAULT_MODEL_CONFIG)


def load_catalog(cfg: ModelConfig, skip_hash_check: bool = False) -> Catalog:
    """Every catalog movie that has an embedding, after the DVC hash check of the processed files."""
    hashes = {} if skip_hash_check else verify_hashes(cfg)
    processed = cfg.paths.processed_dir
    data = cfg.data
    frame = pd.read_parquet(processed / data["catalog_file"])
    index = pd.read_parquet(processed / data["embedding_index_file"])
    vectors = np.load(processed / data["embeddings_file"])
    rows = index.drop_duplicates("movieId").set_index("movieId")["row"]
    frame = frame[frame["movieId"].isin(rows.index)].sort_values("movieId").reset_index(drop=True)
    embeddings = vectors[rows.loc[frame["movieId"]].to_numpy()].astype(np.float32)
    return Catalog(frame=frame, embeddings=embeddings, hashes=hashes)


def update_build_info(path: Path, key: str, value: Any) -> None:
    """Merge one section into ``assets/build_info.json``."""
    info = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    info[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")


def as_list(value: Any) -> list[str]:
    """Genres stored as a list / array / pipe string -> list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [v for v in value.split("|") if v]
    if isinstance(value, float) and np.isnan(value):
        return []
    return [str(v) for v in value]
