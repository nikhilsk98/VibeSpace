"""Builder for small synthetic inputs used by the tests (fully offline, seeded).

It writes a miniature ``Data-Pipeline/`` tree (MovieLens-style ``ratings.csv``, the four genome-stage
processed files and a ``dvc.lock`` with their real MD5s) and a ``Recsys-Pipeline/configs/`` folder with tiny
settings. Users have a hidden taste vector; movies have a hidden vector that also drives their DNA, genres
and plot embedding, so the two-tower model and the ranker can learn real signal.

Run directly to inspect a tree: ``python tests/fixtures/build_fixtures.py /tmp/recsys-fixture``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

DIMS = [
    "energy",
    "intensity",
    "pace",
    "humor",
    "darkness",
    "hopefulness",
    "emotional_intensity",
    "romance",
    "suspense",
    "complexity",
    "realism",
    "inspiration",
]
GENRES = ["action", "comedy", "drama", "horror", "romance", "thriller", "animation", "documentary"]
LANGUAGES = ["en", "fr", "ja", "hi", "es"]
EMBEDDING_DIM = 16
REAL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "recsys_config.yaml"
REAL_MOOD_MAPPING = Path(__file__).resolve().parents[3] / "Deployment" / "configs" / "mood_mapping_ui.yaml"


def _tiny_mood_mapping() -> dict[str, Any]:
    """Two moods and two feelings in the app's format (used when the repo's Deployment folder is absent)."""

    def mood(name: str, level: float) -> dict[str, Any]:
        return {
            "name": name,
            "target": {d: round(level + 0.02 * i, 3) for i, d in enumerate(DIMS)},
            "weights": {d: round(1 / len(DIMS), 4) for d in DIMS},
        }

    return {
        "version": "fixture",
        "moods": {"hyped": mood("Hyped", 0.7), "cozy": mood("Cozy", 0.3)},
        "current_moods": {
            "drained": {"name": "Drained", "limits": {"complexity": {"max": 0.5}}},
            "fine_actually": {"name": "Fine, actually", "limits": {}},
        },
    }


def write_signal_inputs(root: Path, tables: dict[str, Any], seed: int = 0) -> None:
    """Synthetic v2.1 inputs: D1 movie_signals, movie_details (trailers, providers), provider tiers, and the
    app's mood mapping (a copy of the real one when available)."""
    rng = np.random.default_rng(seed + 7)
    full = root / "Data-Pipeline" / "data" / "processed" / "catalog_full"
    full.mkdir(parents=True, exist_ok=True)
    ids = tables["catalog"]["movieId"].to_numpy()
    complexity = tables["labels"].set_index("movieId").loc[ids, "complexity"].to_numpy()
    score = np.clip(complexity + rng.normal(scale=0.15, size=len(ids)), 0, 1).round(4)
    pd.DataFrame(
        {
            "movieId": ids,
            "complexity_kw_score": score,
            "complexity_keywords": [["twist"] if v > 0.6 else [] for v in score],
            "mindbend_flag": score > 0.75,
            "signals_version": "fixture",
        }
    ).to_parquet(full / "movie_signals.parquet", index=False)
    providers = [8, 73, 1234, None]  # Netflix (major), Tubi (free with ads), unknown, none
    rows = []
    for movie_id in ids:
        pid = providers[int(rng.integers(len(providers)))]
        offer = (
            [] if pid is None else [{"provider_id": pid, "provider_name": f"p{pid}", "display_priority": 1}]
        )
        has_trailer = bool(rng.random() < 0.8)
        rows.append(
            {
                "movieId": int(movie_id),
                "keywords": ["twist"] if rng.random() < 0.2 else ["friendship"],
                "trailer_key": f"k{movie_id}" if has_trailer else None,
                "trailer_embeddable": bool(rng.random() < 0.9) if has_trailer else None,
                "providers_flatrate": offer if pid in (8, 1234) else [],
                "providers_free": [],
                "providers_ads": offer if pid == 73 else [],
            }
        )
    pd.DataFrame(rows).to_parquet(full / "movie_details.parquet", index=False)
    configs = root / "Data-Pipeline" / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / "provider_tiers.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "providers": {
                    8: {"name": "Netflix", "tier": "major_subscription"},
                    73: {"name": "Tubi", "tier": "free_ad_supported"},
                },
            }
        ),
        encoding="utf-8",
    )
    dep = root / "Deployment" / "configs"
    dep.mkdir(parents=True, exist_ok=True)
    text = (
        REAL_MOOD_MAPPING.read_text(encoding="utf-8")
        if REAL_MOOD_MAPPING.is_file()
        else yaml.safe_dump(_tiny_mood_mapping(), sort_keys=False)
    )
    (dep / "mood_mapping_ui.yaml").write_text(text, encoding="utf-8")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def _dir_md5(path: Path) -> str:
    entries = [
        {"md5": _md5(p), "relpath": p.relative_to(path).as_posix()}
        for p in sorted(q for q in path.rglob("*") if q.is_file())
    ]
    return hashlib.md5(json.dumps(entries, sort_keys=True).encode()).hexdigest() + ".dir"  # noqa: S324


def make_tables(n_movies: int = 300, n_users: int = 160, seed: int = 0) -> dict[str, Any]:
    """Catalog, labels, embeddings, index and ratings."""
    rng = np.random.default_rng(seed)
    latent_dim = 6
    ids = np.arange(1, n_movies + 1) * 7
    movie_latent = rng.normal(size=(n_movies, latent_dim))
    dna = 1 / (1 + np.exp(-(movie_latent @ rng.normal(size=(latent_dim, len(DIMS))) * 0.7)))
    genre_w = rng.normal(size=(latent_dim, len(GENRES)))
    genres = []
    for row in movie_latent @ genre_w:
        top = np.argsort(-row)[: rng.integers(1, 4)]
        genres.append(sorted(GENRES[i] for i in top))
    plot = movie_latent @ rng.normal(size=(latent_dim, EMBEDDING_DIM)) + rng.normal(
        scale=0.3, size=(n_movies, EMBEDDING_DIM)
    )
    plot = (plot / np.linalg.norm(plot, axis=1, keepdims=True)).astype(np.float32)
    language = rng.choice(LANGUAGES, size=n_movies, p=[0.7, 0.1, 0.1, 0.05, 0.05])
    popularity = rng.lognormal(1.5, 1.0, size=n_movies)
    years = rng.integers(1960, 2020, size=n_movies).astype(float)
    years[:3] = np.nan
    catalog = pd.DataFrame(
        {
            "movieId": ids,
            "title": [f"Movie {i}" for i in ids],
            "year": pd.array(years, dtype="Int64"),
            "runtime": rng.normal(105, 20, size=n_movies).clip(60, 200),
            "language": language,
            "language_group": np.where(language == "en", "english", "other_international"),
            "genres": genres,
            "popularity": popularity,
            "vote_average": rng.uniform(4, 9, size=n_movies).round(2),
            "vote_count": (popularity * 100).round(),
        }
    )
    labels = pd.DataFrame(dna, columns=DIMS)
    labels.insert(0, "movieId", ids)
    labels["mapping_version"] = "v1"
    # one labelled movie without a catalog row, one catalog movie without an embedding
    labels = pd.concat(
        [labels, pd.DataFrame([{"movieId": 999_999, **dict.fromkeys(DIMS, 0.5), "mapping_version": "v1"}])],
        ignore_index=True,
    )
    keep_emb = np.arange(n_movies) != n_movies - 1
    index = pd.DataFrame(
        {
            "row": np.arange(keep_emb.sum()),
            "movieId": ids[keep_emb],
            "text_sha1": "x",
            "encoder": "fake-encoder",
        }
    )

    user_latent = rng.normal(size=(n_users, latent_dim))
    pop_bias = np.log(popularity)
    rows = []
    base_ts = 1_400_000_000
    for u in range(n_users):
        n_rated = int(rng.integers(40, 90))
        affinity = user_latent[u] @ movie_latent.T + 0.4 * pop_bias
        prob = np.exp(affinity - affinity.max())
        prob /= prob.sum()
        chosen = rng.permutation(rng.choice(n_movies, size=n_rated, replace=False, p=prob))
        score = user_latent[u] @ movie_latent[chosen].T
        z = (score - score.mean()) / (score.std() + 1e-9)
        rating = np.clip(np.round((3.4 + 1.1 * z + rng.normal(scale=0.4, size=n_rated)) * 2) / 2, 0.5, 5.0)
        ts = base_ts + np.sort(rng.integers(0, 50_000_000, size=n_rated))
        for m, r, t in zip(chosen, rating, ts, strict=True):
            rows.append((u + 1, int(ids[m]), float(r), int(t)))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    # a rating of a movie outside the catalog (dropped by the pipeline)
    ratings = pd.concat([ratings, pd.DataFrame([(1, 123_456_789, 5.0, base_ts)], columns=ratings.columns)])
    return {
        "catalog": catalog,
        "labels": labels,
        "embeddings": plot[keep_emb],
        "index": index,
        "ratings": ratings,
    }


def fixture_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Tiny settings on top of the real config."""
    raw["data"].update(
        {"sample_users": None, "min_likes": 5, "embedding_dim": EMBEDDING_DIM, "top_languages": 3}
    )
    raw["two_tower"].update(
        {
            "history_len": 20,
            "min_history": 2,
            "examples_per_user": 8,
            "embedding_dim": 16,
            "hidden_sizes": [32],
            "batch_size": 128,
            "max_epochs": 6,
            "patience": 3,
            "eval_users": 60,
            "learning_rate": 0.005,
            "device": "cpu",
            "time_cap_minutes": 5,
        }
    )
    raw["ranker"].update(
        {"candidates": 30, "ranker_val_user_share": 0.3, "early_stopping_rounds": 10, "shap_rows": 200}
    )
    raw["ranker"]["params"].update({"n_estimators": 60, "min_data_in_leaf": 5, "num_leaves": 7})
    raw["gates"].update({"retrieval_vs_popularity": 0.5, "retrieval_vs_dna": 0.0, "ranker_vs_two_tower": 0.5})
    raw["bias"].update({"min_group_users": 5, "fairness_min_ratio": 0.0})
    raw["tuning"] = {
        "two_tower": {"n_trials": 2, "timeout_minutes": 2, "max_epochs": 2},
        "ranker": {"n_trials": 2, "timeout_minutes": 2},
    }
    return raw


def build_fixture_tree(root: Path, seed: int = 0) -> dict[str, Path]:
    """Write the fixture tree; returns its key paths."""
    tables = make_tables(seed=seed)
    dp = root / "Data-Pipeline"
    processed = dp / "data" / "processed"
    raw_dir = dp / "data" / "raw" / "movielens"
    (raw_dir / "ml-25m").mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    tables["ratings"].to_csv(raw_dir / "ml-25m" / "ratings.csv", index=False, lineterminator="\n")
    tables["catalog"].to_parquet(processed / "movies_clean.parquet", index=False)
    tables["labels"].to_parquet(processed / "movie_dna_labels.parquet", index=False)
    np.save(processed / "plot_embeddings.npy", tables["embeddings"])
    tables["index"].to_parquet(processed / "plot_embeddings_index.parquet", index=False)
    outs = [
        {"path": f"data/processed/{n}", "md5": _md5(processed / n)}
        for n in (
            "movies_clean.parquet",
            "movie_dna_labels.parquet",
            "plot_embeddings.npy",
            "plot_embeddings_index.parquet",
        )
    ]
    outs.append({"path": "data/raw/movielens", "md5": _dir_md5(raw_dir)})
    lock = {"schema": "2.0", "stages": {"fixture": {"cmd": "fixture", "outs": outs}}}
    (dp / "dvc.lock").write_text(yaml.safe_dump(lock), encoding="utf-8")

    write_signal_inputs(root, tables, seed)

    rp = root / "Recsys-Pipeline"
    (rp / "configs").mkdir(parents=True, exist_ok=True)
    raw = fixture_config(yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8")))
    config_path = rp / "configs" / "recsys_config.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return {"root": root, "data_pipeline": dp, "recsys": rp, "config": config_path, "processed": processed}


if __name__ == "__main__":  # pragma: no cover
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "recsys-fixture")
    print(build_fixture_tree(target))
