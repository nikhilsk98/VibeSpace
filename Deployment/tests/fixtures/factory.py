"""Offline test data: a miniature catalog, a fake encoder and a tiny champion bundle.

- :class:`FakeEncoder` turns text into a deterministic unit vector (SHA-256 based), so "stored" embeddings
  and freshly encoded ones agree exactly, as they do with the real encoder.
- :func:`write_tree` writes a ``Data-Pipeline/`` tree (the four processed files + a ``dvc.lock`` with their
  real MD5s) and a ``Model-Pipeline/configs/model_config.yaml`` pointing at it.
- :func:`make_bundle` trains a small MLP with the Model-Pipeline code and saves it as a champion bundle.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from vibespace_model.config import DNA_DIMENSIONS
from vibespace_model.features import FeatureBuilder
from vibespace_model.models.mlp import MLPModel

DIM = 16
VERSION = "v20260101-000000-abc1234"
GENRES = ["action", "comedy", "drama", "horror", "romance", "thriller", "animation", "family"]
LANGS = [("en", "english"), ("hi", "hindi"), ("fr", "other_international"), ("ta", "indian_regional")]
PROCESSED = "data/processed"
FILES = (
    "movies_clean.parquet",
    "movie_dna_labels.parquet",
    "plot_embeddings.npy",
    "plot_embeddings_index.parquet",
)
FEATURE_CFG = {
    "genres_column": "genres",
    "runtime_column": "runtime",
    "year_column": "year",
    "language_column": "language_group",
    "popularity_columns": ["popularity", "vote_count"],
    "extra_numeric_columns": ["vote_average"],
    "flag_columns": [
        "flag_short_overview",
        "flag_missing_overview",
        "flag_missing_runtime",
        "flag_runtime_outlier",
        "flag_year_mismatch",
        "flag_unknown_language",
    ],
}


class FakeEncoder:
    """Deterministic text -> unit vector encoder with the SentenceTransformer ``encode`` signature."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.calls = 0

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        """One normalised vector per sentence."""
        self.calls += 1
        rows = []
        for text in sentences:
            seed = int.from_bytes(hashlib.sha256(text.strip().encode("utf-8")).digest()[:8], "little")
            vec = np.random.default_rng(seed).normal(size=self.dim)
            rows.append(vec / np.linalg.norm(vec))
        return np.asarray(rows, dtype=np.float32)


def make_catalog(n: int = 150, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Catalog (data pipeline columns), embeddings (fake encoder of the overview) and labels."""
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1) * 7
    lang = [LANGS[i] for i in rng.choice(len(LANGS), size=n, p=[0.7, 0.15, 0.1, 0.05])]
    genres = [sorted(set(rng.choice(GENRES, size=int(rng.integers(1, 4)), replace=False).tolist())) for _ in ids]
    years = rng.integers(1960, 2024, size=n).astype(float)
    runtime = rng.normal(110, 20, size=n).clip(70, 190).round()
    overviews = [
        f"Movie {i} follows a {g[0]} story about friendship, danger and hope number {i}."
        for i, g in zip(ids, genres, strict=True)
    ]
    catalog = pd.DataFrame(
        {
            "movieId": ids,
            "title": [f"Movie {i}" for i in ids],
            "year": pd.array(years, dtype="Int64"),
            "overview": overviews,
            "runtime": runtime,
            "language": [code for code, _ in lang],
            "language_group": [group for _, group in lang],
            "era": np.where(years < 1980, "pre_1980", np.where(years < 2000, "1980_1999", "2000_plus")),
            "genres": [np.array(g, dtype=object) for g in genres],
            "primary_genre": [g[0] for g in genres],
            "popularity": rng.lognormal(1.5, 0.8, size=n),
            "vote_count": rng.integers(60, 5000, size=n).astype(float),
            "vote_average": rng.uniform(4, 9, size=n),
            "popularity_bucket": rng.choice(["low", "mid", "high"], size=n),
            "poster_path": [f"/poster{i}.jpg" for i in ids],
            "trailer_youtube_key": [f"key{i}" for i in ids],
            "flag_short_overview": np.zeros(n, dtype=bool),
            "flag_missing_overview": np.zeros(n, dtype=bool),
            "flag_missing_runtime": np.zeros(n, dtype=bool),
            "flag_runtime_outlier": np.zeros(n, dtype=bool),
            "flag_year_mismatch": np.zeros(n, dtype=bool),
            "flag_unknown_language": np.zeros(n, dtype=bool),
        }
    )
    embeddings = FakeEncoder().encode(overviews)
    weights = rng.normal(size=(DIM, len(DNA_DIMENSIONS)))
    labels_arr = 1 / (1 + np.exp(-(embeddings @ weights)))
    labels = pd.DataFrame(labels_arr, columns=list(DNA_DIMENSIONS))
    labels.insert(0, "movieId", ids)
    labels["mapping_version"] = "v1"
    return catalog, embeddings, labels


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 - DVC-style content fingerprint


def write_tree(root: Path, n: int = 150) -> dict[str, Any]:
    """Data-Pipeline + Model-Pipeline config tree; returns paths and the in-memory tables."""
    catalog, embeddings, labels = make_catalog(n)
    data_dir = root / "Data-Pipeline"
    processed = data_dir / PROCESSED
    processed.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(processed / FILES[0], index=False)
    labels.to_parquet(processed / FILES[1], index=False)
    np.save(processed / FILES[2], embeddings)
    index = pd.DataFrame({"row": np.arange(n), "movieId": catalog["movieId"], "text_sha1": "x", "encoder": "fake"})
    index.to_parquet(processed / FILES[3], index=False)
    outs = [{"path": f"{PROCESSED}/{f}", "md5": _md5(processed / f)} for f in FILES]
    lock = {
        "schema": "2.0",
        "stages": {"clean": {"outs": outs[:1]}, "labels": {"outs": outs[1:2]}, "encode": {"outs": outs[2:]}},
    }
    (data_dir / "dvc.lock").write_text(yaml.safe_dump(lock), encoding="utf-8")

    config_dir = root / "Model-Pipeline" / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "random_seed": 42,
        "paths": {
            "data_pipeline_dir": str(data_dir),
            "processed_dir": str(processed),
            "reports_dir": str(root / "Model-Pipeline" / "reports"),
            "artifacts_dir": str(root / "Model-Pipeline" / "artifacts"),
            "mlflow_dir": str(root / "Model-Pipeline" / "mlflow"),
        },
        "data": {
            "catalog_file": FILES[0],
            "labels_file": FILES[1],
            "embeddings_file": FILES[2],
            "embedding_index_file": FILES[3],
            "embedding_dim": DIM,
            "hash_checked_files": list(FILES),
        },
        "targets": list(DNA_DIMENSIONS),
        "features": FEATURE_CFG,
        "split": {
            "train": 0.7,
            "val": 0.15,
            "test": 0.15,
            "stratify_on": "language_group",
            "min_stratum_size": 20,
        },
        "slices": ["language_group", "era", "primary_genre", "popularity_bucket"],
        "models": {"mlp": {}},
        "gate": {"min_mae_improvement": 0.15, "min_r2": 0.3},
    }
    config = config_dir / "model_config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return {
        "root": root,
        "config": config,
        "catalog": catalog,
        "embeddings": embeddings,
        "labels": labels,
        "lock": data_dir / "dvc.lock",
        "processed": processed,
    }


def make_bundle(
    dest: Path,
    catalog: pd.DataFrame,
    embeddings: np.ndarray,
    labels: pd.DataFrame,
    version: str = VERSION,
    split_hash: str = "fixture-split",
) -> Path:
    """Train a tiny MLP on the catalog and save it as a champion bundle in ``dest``."""
    builder = FeatureBuilder(FEATURE_CFG, DIM).fit(catalog, embeddings)
    X = builder.transform(catalog, embeddings)
    Y = labels.set_index("movieId").loc[catalog["movieId"], list(DNA_DIMENSIONS)].to_numpy()
    model = MLPModel({"hidden_sizes": [16], "max_epochs": 3, "batch_size": 32, "num_threads": 1}, seed=1)
    model.fit(X, Y)
    dest.mkdir(parents=True, exist_ok=True)
    model.save(dest / "model")
    builder.save(dest / "features.json")
    card = {
        "model_name": "vibespace-movie-dna",
        "stage": "ci-candidate",
        "model_type": "mlp",
        "targets": list(DNA_DIMENSIONS),
        "metrics": {
            "val": {"overall": {"mae": 0.15, "r2": 0.5, "n": 20}},
            "test": {"overall": {"mae": 0.16}},
        },
        "data_version": {
            "data_version_id": "fixture-data",
            "mapping_version": "v1",
            "embedding_encoder": "fake",
            "git_commit": "abc1234",
        },
        "split_hash": split_hash,
        "validation_gate": {"passed": True},
        "bias_gate": {"passed": True},
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    (dest / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    (dest / "manifest.json").write_text(json.dumps({"version": version, "model_type": "mlp"}), encoding="utf-8")
    (dest / "champion.json").write_text(
        json.dumps({"version": version, "is_champion": True, "sha256": "0" * 64}), encoding="utf-8"
    )
    return dest


def catalog_dna_table(catalog: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Catalog DNA table in the shape ``scripts/build_catalog_dna.py`` writes."""
    table = catalog[
        [
            "movieId",
            "title",
            "year",
            "language",
            "language_group",
            "runtime",
            "poster_path",
            "vote_count",
            "vote_average",
            "popularity",
        ]
    ].copy()
    table["genres"] = [list(g) for g in catalog["genres"]]
    table["trailer_key"] = catalog["trailer_youtube_key"]
    for i, d in enumerate(DNA_DIMENSIONS):
        table[d] = scores[:, i]
    return table


def mood_mapping(path: Path, catalog_ids: list[int]) -> Path:
    """A two-mood mapping (targets filled) plus current moods."""
    dims = list(DNA_DIMENSIONS)
    high = dict.fromkeys(dims, 0.8)
    low = dict.fromkeys(dims, 0.2)
    weights = {d: round(1 / len(dims), 6) for d in dims}
    spec = {
        "version": "v1",
        "moods": {
            "beast_mode": {
                "name": "Beast Mode",
                "emoji": "x",
                "description": "action",
                "examples": [
                    {"movie_id": catalog_ids[0], "title": "A"},
                    {"movie_id": catalog_ids[1], "title": "B"},
                ],
                "target": high,
                "weights": {**weights, "energy": 0.5},
            },
            "cozy": {
                "name": "Cozy",
                "examples": [
                    {"movie_id": catalog_ids[2], "title": "C"},
                    {"movie_id": catalog_ids[3], "title": "D"},
                ],
                "target": low,
                "weights": weights,
            },
        },
        "current_moods": {
            "anxious": {"name": "Anxious", "limits": {"darkness": {"max": 0.3}, "suspense": {"max": 0.4}}},
            "restless": {"name": "Restless", "limits": {"pace": {"min": 0.6}}},
            "happy": {"name": "Happy", "limits": {}},
        },
    }
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path
