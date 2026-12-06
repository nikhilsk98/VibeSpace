"""Step 5.1: versioned interaction data from MovieLens 25M ratings.

* catalog: ``genome`` (``movies_clean`` ∩ plot embeddings) or ``full`` (C1 ``catalog_full``);
* DNA: Tag Genome labels (``labels``) or the C2 catalog DNA (``catalog``);
* like = rating >= 4.0, dislike = rating <= 2.5 (label 1 / -1, else 0);
* users with >= 20 likes on catalog movies, 30,000 sampled (seed 42);
* temporal split per user: last 10% (min 2) -> test, previous 10% (min 2) -> validation, rest -> train.

Outputs (``Recsys-Pipeline/data/``, DVC-tracked, schemas in ``docs/data.md``):
``interactions_{train,val,test}``,
``users``, ``movies_features`` (Parquet) and ``data_summary.json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from vibespace_model.data_loader import git_commit, output_md5, read_lock_hashes

from vibespace_recsys.config import RecsysConfig
from vibespace_recsys.errors import DataError, LeakageError

LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")
INTERACTION_COLUMNS = ["userId", "movieId", "rating", "timestamp", "label"]
MOVIE_FEATURE_COLUMNS = [
    "movieId",
    "plot_row",
    "genres",
    "language",
    "year",
    "runtime",
    "popularity",
    "log_popularity",
    "vote_average",
    "vote_count",
    "has_dna_labels",
]


@dataclass
class CatalogData:
    """Catalog movies with DNA and an aligned plot-embedding matrix."""

    movies: pd.DataFrame
    plot: np.ndarray
    report: dict[str, Any]
    inputs: dict[str, str]


# ---------------------------------------------------------------------------- catalog


def _read_labels(cfg: RecsysConfig) -> pd.DataFrame:
    path = cfg.paths.processed_dir / "movie_dna_labels.parquet"
    if not path.is_file():
        raise DataError(f"missing {path}; run `dvc pull` in Data-Pipeline")
    labels = pd.read_parquet(path, columns=["movieId", *cfg.dimensions])
    return labels.rename(columns=dict(zip(cfg.dimensions, cfg.dna_columns, strict=True)))


def _read_catalog_dna(cfg: RecsysConfig) -> pd.DataFrame:
    path = cfg.paths.catalog_dna_file
    if path is None or not path.is_file():
        raise DataError(f"catalog DNA file (C2) not found: {path}")
    frame = pd.read_parquet(path)
    missing = [c for c in ["movieId", *cfg.dna_columns, "dna_source"] if c not in frame.columns]
    if missing:
        raise DataError(f"catalog DNA file is missing columns {missing}")
    frame = frame[["movieId", *cfg.dna_columns, "dna_source"]].copy()
    frame["has_dna_labels"] = frame.pop("dna_source").eq("label")
    return frame


def _catalog_files(cfg: RecsysConfig) -> dict[str, Path]:
    if cfg.data["catalog"] == "full":
        base = cfg.paths.catalog_full_dir
        return {
            "catalog": base / "movies_catalog.parquet",
            "embeddings": base / "plot_embeddings.npy",
            "index": base / "plot_embeddings_index.parquet",
        }
    base = cfg.paths.processed_dir
    return {
        "catalog": base / "movies_clean.parquet",
        "embeddings": base / "plot_embeddings.npy",
        "index": base / "plot_embeddings_index.parquet",
    }


def load_catalog(cfg: RecsysConfig) -> CatalogData:
    """Catalog movies that have a plot embedding, with 12 DNA columns and ``has_dna_labels``."""
    files = _catalog_files(cfg)
    for name, path in files.items():
        if not path.is_file():
            raise DataError(f"missing {name} file {path}; run `dvc pull` (catalog={cfg.data['catalog']})")
    catalog = pd.read_parquet(files["catalog"])
    index = pd.read_parquet(files["index"])
    plot = np.load(files["embeddings"], mmap_mode="r")
    dim = int(cfg.data["embedding_dim"])
    if plot.ndim != 2 or plot.shape[1] != dim or len(plot) != len(index):
        raise DataError(f"plot embeddings must be n x {dim} and match the index, got {plot.shape}")
    if catalog["movieId"].duplicated().any() or index["movieId"].duplicated().any():
        raise DataError("duplicate movieId in the catalog or the embedding index")

    rows = index.set_index("movieId")["row"]
    with_emb = catalog[catalog["movieId"].isin(rows.index)].sort_values("movieId").reset_index(drop=True)
    report: dict[str, Any] = {
        "catalog": cfg.data["catalog"],
        "dna_source": cfg.data["dna_source"],
        "catalog_rows": len(catalog),
        "dropped_no_embedding": len(catalog) - len(with_emb),
    }

    if cfg.data["dna_source"] == "catalog":
        dna = _read_catalog_dna(cfg)
    else:
        dna = _read_labels(cfg)
        dna["has_dna_labels"] = True
    movies = with_emb.merge(dna, on="movieId", how="left", suffixes=("_catalog", ""))
    if "has_dna_labels_catalog" in movies.columns:
        movies = movies.drop(columns=["has_dna_labels_catalog"])
    no_dna = movies[cfg.dna_columns].isna().any(axis=1)
    report["movies_without_dna"] = int(no_dna.sum())
    # movies without any DNA (full catalog before C2 exists) get neutral 0.5 scores and has_dna_labels False
    movies.loc[no_dna, cfg.dna_columns] = 0.5
    movies["has_dna_labels"] = movies["has_dna_labels"].fillna(False).astype(bool) & ~no_dna

    movies["plot_row"] = rows.loc[movies["movieId"]].to_numpy().astype(np.int64)
    movies["language"] = movies.get("language", pd.Series("unknown", index=movies.index)).fillna("unknown")
    movies["year"] = pd.to_numeric(movies.get("year"), errors="coerce").astype("float64")
    movies["runtime"] = pd.to_numeric(movies.get("runtime"), errors="coerce").astype("float64")
    movies["popularity"] = pd.to_numeric(movies.get("popularity"), errors="coerce").astype("float64")
    movies["log_popularity"] = np.log1p(movies["popularity"].clip(lower=0).fillna(0.0))
    movies["vote_average"] = pd.to_numeric(movies.get("vote_average"), errors="coerce").astype("float64")
    movies["vote_count"] = pd.to_numeric(movies.get("vote_count"), errors="coerce").astype("float64")
    movies["genres"] = [
        list(g) if g is not None and not isinstance(g, float) else [] for g in movies["genres"]
    ]
    out = movies[["movieId", *cfg.dna_columns, *MOVIE_FEATURE_COLUMNS[1:]]].copy()
    out["movieId"] = out["movieId"].astype(np.int64)
    report["catalog_movies"] = len(out)
    LOGGER.info(
        "Catalog %s: %d rows, %d with embeddings, %d without DNA",
        cfg.data["catalog"],
        len(catalog),
        len(out),
        report["movies_without_dna"],
    )
    plot_matrix = np.asarray(plot[out["plot_row"].to_numpy()], dtype=np.float32)
    return CatalogData(out, plot_matrix, report, {k: str(v) for k, v in files.items()})


# ---------------------------------------------------------------------------- ratings and split


APP_USER_OFFSET = 1_000_000_000  # app feedback user ids start here (MovieLens ids stay far below)


def load_ratings(path: Path) -> pd.DataFrame:
    """MovieLens ``ratings.csv`` with compact dtypes."""
    if not path.is_file():
        raise DataError(f"ratings file not found: {path}; run `dvc pull Data-Pipeline/data/raw/movielens`")
    import pyarrow as pa
    import pyarrow.csv as pacsv

    table = pacsv.read_csv(
        path,
        convert_options=pacsv.ConvertOptions(
            column_types={
                "userId": pa.int32(),
                "movieId": pa.int64(),
                "rating": pa.float32(),
                "timestamp": pa.int64(),
            },
            include_columns=["userId", "movieId", "rating", "timestamp"],
        ),
    )
    frame = table.to_pandas()
    missing = [c for c in ("userId", "movieId", "rating", "timestamp") if c not in frame.columns]
    if missing:
        raise DataError(f"ratings file is missing columns {missing}")
    return frame


def label_ratings(ratings: pd.Series, like: float, dislike: float) -> np.ndarray:
    """1 = like (>= like), -1 = dislike (<= dislike), 0 = neutral."""
    values = ratings.to_numpy()
    return np.where(values >= like, 1, np.where(values <= dislike, -1, 0)).astype(np.int8)


def select_users(
    interactions: pd.DataFrame, min_likes: int, sample_users: int | None, seed: int
) -> np.ndarray:
    """Users with at least ``min_likes`` likes; a seeded sample of them (sorted ids).

    Eligible app users (ids from ``APP_USER_OFFSET``; Deployment/scripts/export_swipes.py) are always kept,
    so the app feedback is never sampled away; the MovieLens sample is unchanged by them.
    """
    likes = interactions.loc[interactions["label"] == 1].groupby("userId").size()
    eligible = np.sort(likes[likes >= min_likes].index.to_numpy())
    if sample_users is None or sample_users >= len(eligible):
        return eligible
    app = eligible[eligible >= APP_USER_OFFSET]
    movielens = eligible[eligible < APP_USER_OFFSET]
    rng = np.random.default_rng(seed)
    sample = rng.choice(movielens, size=min(int(sample_users), len(movielens)), replace=False)
    return np.sort(np.concatenate([sample, app]))


def temporal_split(
    interactions: pd.DataFrame, test_fraction: float, val_fraction: float, min_holdout: int
) -> pd.Series:
    """Per user, by time: last ``test_fraction`` -> test, previous ``val_fraction`` -> val, rest -> train.

    Rows are ordered by (timestamp, movieId) so ties at one-second resolution are broken deterministically.
    Users need at least ``2 * min_holdout + 1`` interactions (guaranteed by the like threshold).
    """
    ordered = interactions.sort_values(["userId", "timestamp", "movieId"], kind="stable")
    sizes = ordered.groupby("userId", sort=False)["movieId"].transform("size").to_numpy()
    position = ordered.groupby("userId", sort=False).cumcount().to_numpy()
    n_test = np.maximum(min_holdout, np.rint(sizes * test_fraction)).astype(np.int64)
    n_val = np.maximum(min_holdout, np.rint(sizes * val_fraction)).astype(np.int64)
    if np.any(sizes - n_test - n_val < 1):
        raise DataError("a user has too few interactions for the split")
    split = np.where(
        position >= sizes - n_test, "test", np.where(position >= sizes - n_test - n_val, "val", "train")
    )
    return pd.Series(split, index=ordered.index).reindex(interactions.index)


def check_split(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """No (user, movie) pair in two splits; per user, val/test never start before train ends."""
    pairs = {
        name: set(zip(frame["userId"].to_numpy(), frame["movieId"].to_numpy(), strict=True))
        for name, frame in (("train", train), ("val", val), ("test", test))
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = pairs[a] & pairs[b]
        if overlap:
            raise LeakageError(f"{len(overlap)} interactions appear in both {a} and {b}")
    t_max = train.groupby("userId")["timestamp"].max()
    v_min, v_max = val.groupby("userId")["timestamp"].min(), val.groupby("userId")["timestamp"].max()
    s_min = test.groupby("userId")["timestamp"].min()
    users = t_max.index
    if not (users.equals(v_min.index) and users.equals(s_min.index)):
        raise LeakageError("every user must have train, validation and test interactions")
    if (v_min < t_max).any():
        raise LeakageError(
            f"{int((v_min < t_max).sum())} users have validation interactions before train ends"
        )
    if (s_min < v_max).any() or (s_min < t_max).any():
        raise LeakageError(
            f"{int((s_min < v_max).sum())} users have test interactions before validation ends"
        )
    ties = int((s_min == t_max).sum() + (v_min == t_max).sum())
    return {"users_checked": len(users), "boundary_timestamp_ties": ties}


def split_hash(frames: dict[str, pd.DataFrame]) -> str:
    """SHA-256 over the sorted (split, userId, movieId) assignment."""
    digest = hashlib.sha256()
    for name in SPLITS:
        frame = frames[name].sort_values(["userId", "movieId"])
        digest.update(name.encode())
        digest.update(frame["userId"].to_numpy(dtype=np.int64).tobytes())
        digest.update(frame["movieId"].to_numpy(dtype=np.int64).tobytes())
    return digest.hexdigest()


def build_users(
    frames: dict[str, pd.DataFrame],
    movies: pd.DataFrame,
    ranker_val_share: float,
    seed: int,
    non_english_threshold: float = 0.2,
) -> pd.DataFrame:
    """Per-user statistics, history group (light / medium / heavy by train size, terciles), language group
    (``international`` when at least ``non_english_threshold`` of the train likes are non-English films,
    else ``english``) and the ranker split (users whose validation queries train / validate the ranker)."""
    all_rows = pd.concat([frames[s].assign(split=s) for s in SPLITS], ignore_index=True)
    grouped = all_rows.groupby("userId")
    users = pd.DataFrame(
        {
            "n_interactions": grouped.size(),
            "n_likes": grouped["label"].apply(lambda s: int((s == 1).sum())),
            "n_dislikes": grouped["label"].apply(lambda s: int((s == -1).sum())),
            "first_timestamp": grouped["timestamp"].min(),
            "last_timestamp": grouped["timestamp"].max(),
        }
    )
    for name in SPLITS:
        users[f"n_{name}"] = frames[name].groupby("userId").size().reindex(users.index).fillna(0).astype(int)
    history = users["n_train"]
    q1, q2 = history.quantile([1 / 3, 2 / 3]).to_numpy()
    users["history_group"] = np.where(history <= q1, "light", np.where(history <= q2, "medium", "heavy"))
    lang = movies.set_index("movieId")["language"]
    train_likes = frames["train"][frames["train"]["label"] == 1]
    liked_lang = train_likes.assign(language=lang.reindex(train_likes["movieId"]).to_numpy())
    preferred = liked_lang.groupby("userId")["language"].agg(lambda s: s.value_counts().index[0])
    users["preferred_language"] = preferred.reindex(users.index).fillna("unknown")
    non_en = liked_lang.assign(non_en=liked_lang["language"] != "en").groupby("userId")["non_en"].mean()
    users["non_english_like_share"] = non_en.reindex(users.index).fillna(0.0)
    users["language_group"] = np.where(
        users["non_english_like_share"] >= non_english_threshold, "international", "english"
    )
    rng = np.random.default_rng(seed)
    users["ranker_split"] = np.where(rng.random(len(users)) < ranker_val_share, "ranker_val", "ranker_train")
    users = users.reset_index()
    users["userId"] = users["userId"].astype(np.int64)
    return users


# ---------------------------------------------------------------------------- versioning


def input_versions(cfg: RecsysConfig, catalog: CatalogData) -> dict[str, Any]:
    """dvc.lock hashes of the inputs (and a check that the genome-stage files still match them)."""
    info: dict[str, Any] = {"catalog": cfg.data["catalog"], "dna_source": cfg.data["dna_source"]}
    lock = cfg.paths.dvc_lock
    if not lock.is_file():
        info["dvc_lock"] = "missing"
        return info
    hashes = read_lock_hashes(lock)
    info["ratings_dvc_md5"] = hashes.get("data/raw/movielens")
    checked: dict[str, str] = {}
    mismatched: list[str] = []
    for name in cfg.data.get("hash_checked_files", []):
        key = f"data/processed/{name}"
        local = cfg.paths.processed_dir / name
        if key in hashes and local.is_file():
            actual = output_md5(local)
            checked[key] = actual
            if actual != hashes[key]:
                mismatched.append(key)
    info["genome_inputs_md5"] = checked
    info["genome_inputs_match_dvc_lock"] = not mismatched
    if mismatched:
        LOGGER.warning("inputs differ from Data-Pipeline/dvc.lock: %s", mismatched)
    info["data_version_id"] = hashlib.sha256(
        json.dumps(
            {k: info.get(k) for k in ("ratings_dvc_md5", "genome_inputs_md5")}, sort_keys=True
        ).encode()
    ).hexdigest()[:16]
    return info


# ---------------------------------------------------------------------------- main entry


def prepare_data(cfg: RecsysConfig, ratings: pd.DataFrame | None = None) -> dict[str, Any]:
    """Build and write the recsys datasets; returns the summary (also written to ``data_summary.json``)."""
    catalog = load_catalog(cfg)
    ratings = load_ratings(cfg.paths.ratings_file) if ratings is None else ratings
    n_ratings = len(ratings)
    in_catalog = ratings[ratings["movieId"].isin(catalog.movies["movieId"])].copy()
    in_catalog["label"] = label_ratings(
        in_catalog["rating"], float(cfg.data["like_threshold"]), float(cfg.data["dislike_threshold"])
    )
    users = select_users(
        in_catalog, int(cfg.data["min_likes"]), cfg.data.get("sample_users"), cfg.random_seed
    )
    if len(users) == 0:
        raise DataError("no user has enough likes on catalog movies")
    chosen = in_catalog[in_catalog["userId"].isin(users)].reset_index(drop=True)
    if chosen.duplicated(["userId", "movieId"]).any():
        raise DataError("a user rated the same movie twice")
    chosen["split"] = temporal_split(
        chosen,
        float(cfg.data["test_fraction"]),
        float(cfg.data["val_fraction"]),
        int(cfg.data["min_holdout"]),
    )
    frames = {
        s: chosen.loc[chosen["split"] == s, INTERACTION_COLUMNS]
        .sort_values(["userId", "timestamp", "movieId"])
        .reset_index(drop=True)
        for s in SPLITS
    }
    for frame in frames.values():
        frame["userId"] = frame["userId"].astype(np.int64)
    checks = check_split(frames["train"], frames["val"], frames["test"])
    user_table = build_users(
        frames,
        catalog.movies,
        float(cfg.ranker["ranker_val_user_share"]),
        cfg.random_seed,
        float(cfg.bias.get("non_english_share_threshold", 0.2)),
    )

    out = cfg.paths.data_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_parquet(out / f"interactions_{name}.parquet", index=False)
    user_table.to_parquet(out / "users.parquet", index=False)
    catalog.movies.to_parquet(out / "movies_features.parquet", index=False)

    eligible_likes = in_catalog.loc[in_catalog["label"] == 1].groupby("userId").size()
    summary = {
        "ratings_total": n_ratings,
        "ratings_on_catalog_movies": len(in_catalog),
        "eligible_users": int((eligible_likes >= int(cfg.data["min_likes"])).sum()),
        "sampled_users": len(users),
        "interactions": {s: len(f) for s, f in frames.items()},
        "likes": {s: int((f["label"] == 1).sum()) for s, f in frames.items()},
        "dislikes": {s: int((f["label"] == -1).sum()) for s, f in frames.items()},
        "movies_with_interactions": int(chosen["movieId"].nunique()),
        "catalog": catalog.report,
        "split_checks": checks,
        "split_hash": split_hash(frames),
        "history_groups": user_table["history_group"].value_counts().sort_index().to_dict(),
        "language_groups": user_table["language_group"].value_counts().sort_index().to_dict(),
        "ranker_split": user_table["ranker_split"].value_counts().sort_index().to_dict(),
        "settings": {
            k: cfg.data[k]
            for k in (
                "catalog",
                "dna_source",
                "like_threshold",
                "dislike_threshold",
                "min_likes",
                "sample_users",
                "test_fraction",
                "val_fraction",
                "min_holdout",
            )
        },
        "seed": cfg.random_seed,
        "inputs": input_versions(cfg, catalog),
    }
    (out / "data_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    LOGGER.info(
        "Prepared %d users: %s interactions, split hash %s",
        len(users),
        summary["interactions"],
        summary["split_hash"][:12],
    )
    return summary


# ---------------------------------------------------------------------------- extra training users (v2.1)


def extra_training_interactions(
    cfg: RecsysConfig,
    movie_ids: np.ndarray,
    exclude_users: np.ndarray,
    n_users: int,
    ratings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Training-period interactions of ``n_users`` more eligible MovieLens users (two-tower training only).

    The users are drawn (seeded) from the eligible users **not** in the prepared sample, so the prepared
    split, the evaluation users and the DVC-tracked datasets stay exactly the same. Each extra user is split
    by time like everyone else and only the training part is returned: their later interactions are never
    used, and they are never evaluated.
    """
    if n_users <= 0:
        return pd.DataFrame(columns=INTERACTION_COLUMNS)
    ratings = load_ratings(cfg.paths.ratings_file) if ratings is None else ratings
    pool = ratings[ratings["movieId"].isin(movie_ids) & ~ratings["userId"].isin(exclude_users)].copy()
    pool = pool[pool["userId"] < APP_USER_OFFSET]  # app users are already always in the prepared sample
    pool["label"] = label_ratings(
        pool["rating"], float(cfg.data["like_threshold"]), float(cfg.data["dislike_threshold"])
    )
    chosen = select_users(pool, int(cfg.data["min_likes"]), n_users, cfg.random_seed + 1)
    extra = pool[pool["userId"].isin(chosen)].drop_duplicates(["userId", "movieId"]).reset_index(drop=True)
    extra["split"] = temporal_split(
        extra, float(cfg.data["test_fraction"]), float(cfg.data["val_fraction"]), int(cfg.data["min_holdout"])
    )
    out = extra.loc[extra["split"] == "train", INTERACTION_COLUMNS].reset_index(drop=True)
    out["userId"] = out["userId"].astype(np.int64)
    if set(out["userId"].unique()) & set(np.asarray(exclude_users).tolist()):
        raise DataError("extra training users overlap the prepared (evaluated) users")
    LOGGER.info("Extra training users: %d users, %d training interactions", out["userId"].nunique(), len(out))
    return out


# ---------------------------------------------------------------------------- loading prepared data


@dataclass
class Prepared:
    """The prepared datasets loaded back from ``data/`` (plus the aligned plot matrix)."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    users: pd.DataFrame
    movies: pd.DataFrame
    plot: np.ndarray
    summary: dict[str, Any]

    @property
    def split_hash(self) -> str:
        """Hash of the split assignment."""
        return str(self.summary.get("split_hash", ""))


def load_prepared(cfg: RecsysConfig) -> Prepared:
    """Read the prepared datasets; the plot matrix is gathered from the catalog's embedding file."""
    data = cfg.paths.data_dir
    names = [f"interactions_{s}.parquet" for s in SPLITS] + ["users.parquet", "movies_features.parquet"]
    for name in names:
        if not (data / name).is_file():
            raise DataError(f"{data / name} not found; run `vibespace-recsys prepare-data` or `dvc pull`")
    movies = pd.read_parquet(data / "movies_features.parquet")
    files = _catalog_files(cfg)
    plot_all = np.load(files["embeddings"], mmap_mode="r")
    plot = np.asarray(plot_all[movies["plot_row"].to_numpy()], dtype=np.float32)
    summary_path = data / "data_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    return Prepared(
        train=pd.read_parquet(data / "interactions_train.parquet"),
        val=pd.read_parquet(data / "interactions_val.parquet"),
        test=pd.read_parquet(data / "interactions_test.parquet"),
        users=pd.read_parquet(data / "users.parquet"),
        movies=movies,
        plot=plot,
        summary=summary,
    )


def data_version(cfg: RecsysConfig, prepared: Prepared) -> dict[str, Any]:
    """Data version record for runs and bundles."""
    inputs = prepared.summary.get("inputs", {})
    return {
        "data_version_id": inputs.get("data_version_id"),
        "ratings_dvc_md5": inputs.get("ratings_dvc_md5"),
        "genome_inputs_md5": inputs.get("genome_inputs_md5"),
        "split_hash": prepared.split_hash,
        "catalog": inputs.get("catalog"),
        "dna_source": inputs.get("dna_source"),
        **git_commit(cfg.paths.root),
    }
