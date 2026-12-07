"""5.1: interaction data, temporal split, leakage checks and outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from vibespace_recsys.config import load_config
from vibespace_recsys.data import (
    SPLITS,
    build_users,
    check_split,
    label_ratings,
    load_catalog,
    load_prepared,
    load_ratings,
    prepare_data,
    select_users,
    split_hash,
    temporal_split,
)
from vibespace_recsys.errors import DataError, LeakageError


def _frame(rows: list[tuple[int, int, float, int]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    df["label"] = label_ratings(df["rating"], 4.0, 2.5)
    return df


def test_label_ratings_thresholds() -> None:
    labels = label_ratings(pd.Series([5.0, 4.0, 3.5, 3.0, 2.5, 0.5]), 4.0, 2.5)
    assert labels.tolist() == [1, 1, 0, 0, -1, -1]


def test_select_users_min_likes_and_seeded_sample() -> None:
    rows = [(u, m, 4.5, m) for u in range(1, 7) for m in range(u * 5)]
    df = _frame(rows)
    eligible = select_users(df, 20, None, 42)
    assert eligible.tolist() == [4, 5, 6]
    a = select_users(df, 5, 3, 42)
    assert len(a) == 3 and np.array_equal(a, select_users(df, 5, 3, 42)) and np.all(np.diff(a) > 0)


def test_select_users_always_keeps_app_users() -> None:
    from vibespace_recsys.data import APP_USER_OFFSET

    app = APP_USER_OFFSET + 7
    rows = [(u, m, 4.5, m) for u in [*range(1, 11), app] for m in range(6)]
    df = _frame(rows)
    picked = select_users(df, 5, 3, 42)
    assert app in picked and len(picked) == 4
    assert np.array_equal(picked[:3], select_users(df[df.userId < APP_USER_OFFSET], 5, 3, 42))
    assert app not in select_users(_frame([*rows[:60], (app, 1, 4.5, 1)]), 5, 3, 42)


def test_temporal_split_fractions_and_order() -> None:
    rows = [(1, m, 4.0, 1000 + m) for m in range(30)] + [(2, m, 3.0, 5000 - m) for m in range(10)]
    df = _frame(rows).sample(frac=1.0, random_state=0)
    split = temporal_split(df, 0.1, 0.1, 2)
    df = df.assign(split=split)
    u1 = df[df.userId == 1].sort_values("timestamp")
    assert u1["split"].tolist() == ["train"] * 24 + ["val"] * 3 + ["test"] * 3
    u2 = df[df.userId == 2]
    assert (u2["split"] == "test").sum() == 2 and (u2["split"] == "val").sum() == 2  # min 2 each
    assert u2.loc[u2.split == "test", "timestamp"].min() > u2.loc[u2.split == "train", "timestamp"].max()


def test_temporal_split_too_small_user() -> None:
    with pytest.raises(DataError, match="too few"):
        temporal_split(_frame([(1, m, 4.0, m) for m in range(4)]), 0.1, 0.1, 2)


def test_check_split_detects_leaks() -> None:
    train = _frame([(1, 1, 4, 10), (1, 2, 4, 20)])
    val = _frame([(1, 3, 4, 30)])
    test = _frame([(1, 4, 4, 40)])
    assert check_split(train, val, test)["users_checked"] == 1
    with pytest.raises(LeakageError, match="both train and val"):
        check_split(train, _frame([(1, 2, 4, 30)]), test)
    with pytest.raises(LeakageError, match="validation interactions before train ends"):
        check_split(train, _frame([(1, 3, 4, 15)]), test)
    with pytest.raises(LeakageError, match="test interactions before validation ends"):
        check_split(train, val, _frame([(1, 4, 4, 25)]))
    with pytest.raises(LeakageError, match="every user"):
        check_split(train, val, _frame([(2, 4, 4, 40)]))


def test_split_hash_changes_with_assignment() -> None:
    a = {"train": _frame([(1, 1, 4, 1)]), "val": _frame([(1, 2, 4, 2)]), "test": _frame([(1, 3, 4, 3)])}
    b = {"train": _frame([(1, 2, 4, 1)]), "val": _frame([(1, 1, 4, 2)]), "test": _frame([(1, 3, 4, 3)])}
    assert split_hash(a) == split_hash(a) and split_hash(a) != split_hash(b)


def test_prepare_data_outputs_and_no_leakage(prepared_tree: dict[str, Any]) -> None:
    cfg = prepared_tree["cfg"]
    summary = prepared_tree["summary"]
    data = cfg.paths.data_dir
    for name in [*(f"interactions_{s}.parquet" for s in SPLITS), "users.parquet", "movies_features.parquet"]:
        assert (data / name).is_file()
    p = load_prepared(cfg)
    assert list(p.train.columns) == ["userId", "movieId", "rating", "timestamp", "label"]
    check_split(p.train, p.val, p.test)
    for user, g in p.test.groupby("userId"):
        assert g["timestamp"].min() >= p.train.loc[p.train.userId == user, "timestamp"].max()
    assert set(p.train.movieId) <= set(p.movies.movieId)  # 123456789 (not in catalog) dropped
    assert summary["catalog"]["dropped_no_embedding"] == 1
    assert summary["inputs"]["genome_inputs_match_dvc_lock"] is True
    assert summary["inputs"]["ratings_dvc_md5"].endswith(".dir")
    assert p.plot.shape == (len(p.movies), cfg.data["embedding_dim"])
    assert set(p.users.columns) >= {"history_group", "language_group", "ranker_split", "n_train"}
    assert json.loads((data / "data_summary.json").read_text())["split_hash"] == p.split_hash


def test_prepare_data_is_deterministic(tree: dict[str, Path]) -> None:
    cfg = load_config(tree["config"])
    first = prepare_data(cfg)["split_hash"]
    files = {p.name: p.read_bytes() for p in cfg.paths.data_dir.glob("*.parquet")}
    assert prepare_data(cfg)["split_hash"] == first
    assert {p.name: p.read_bytes() for p in cfg.paths.data_dir.glob("*.parquet")} == files


def test_sampling_users(tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIBESPACE_RECSYS_SAMPLE_USERS", "50")
    summary = prepare_data(load_config(tree["config"]))
    assert summary["sampled_users"] == 50


def test_missing_inputs(tree: dict[str, Path]) -> None:
    cfg = load_config(tree["config"])
    with pytest.raises(DataError, match="not found"):
        load_prepared(cfg)
    with pytest.raises(DataError, match="ratings file"):
        load_ratings(tree["root"] / "nope.csv")
    (tree["processed"] / "plot_embeddings.npy").unlink()
    with pytest.raises(DataError, match="missing embeddings"):
        load_catalog(cfg)


def test_bad_embeddings_and_duplicates(tree: dict[str, Path]) -> None:
    cfg = load_config(tree["config"])
    np.save(tree["processed"] / "plot_embeddings.npy", np.zeros((3, 5), dtype=np.float32))
    with pytest.raises(DataError, match="plot embeddings"):
        load_catalog(cfg)


def test_duplicate_catalog_ids(tree: dict[str, Path]) -> None:
    cat = pd.read_parquet(tree["processed"] / "movies_clean.parquet")
    pd.concat([cat, cat.head(1)]).to_parquet(tree["processed"] / "movies_clean.parquet", index=False)
    with pytest.raises(DataError, match="duplicate"):
        load_catalog(load_config(tree["config"]))


def test_no_eligible_users(tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIBESPACE_RECSYS_OVERRIDES", json.dumps({"data": {"min_likes": 10_000}}))
    with pytest.raises(DataError, match="enough likes"):
        prepare_data(load_config(tree["config"]))


def test_full_catalog_with_catalog_dna(tree: dict[str, Path]) -> None:
    """catalog: full + dna_source: catalog (the C1 / C2 switches)."""
    proc = tree["processed"]
    full = proc / "catalog_full"
    full.mkdir(exist_ok=True)
    cat = pd.read_parquet(proc / "movies_clean.parquet")
    extra = cat.head(5).copy()
    extra["movieId"] = extra["movieId"] + 100_000
    cat_full = pd.concat([cat, extra], ignore_index=True)
    cat_full["has_dna_labels"] = cat_full["movieId"] < 100_000
    cat_full.to_parquet(full / "movies_catalog.parquet", index=False)
    emb = np.load(proc / "plot_embeddings.npy")
    np.save(full / "plot_embeddings.npy", np.vstack([emb, emb[:5]]))
    idx = pd.read_parquet(proc / "plot_embeddings_index.parquet")
    extra_idx = pd.DataFrame(
        {"row": np.arange(len(idx), len(idx) + 5), "movieId": extra["movieId"].to_numpy()}
    )
    pd.concat([idx[["row", "movieId"]], extra_idx]).to_parquet(
        full / "plot_embeddings_index.parquet", index=False
    )
    labels = pd.read_parquet(proc / "movie_dna_labels.parquet")
    dims = [c for c in labels.columns if c not in ("movieId", "mapping_version")]
    dna = labels[["movieId", *dims]].rename(columns={d: f"dna_{d}" for d in dims})
    dna = pd.concat([dna, dna.head(2).assign(movieId=extra["movieId"].head(2).to_numpy())])
    dna["dna_source"] = np.where(dna["movieId"] < 100_000, "label", "predicted")
    dna_path = tree["root"] / "catalog_dna.parquet"
    dna.to_parquet(dna_path, index=False)
    raw = yaml.safe_load(tree["config"].read_text())
    raw["data"].update(catalog="full", dna_source="catalog")
    raw["paths"]["catalog_dna_file"] = str(dna_path)
    tree["config"].write_text(yaml.safe_dump(raw))
    cat_data = load_catalog(load_config(tree["config"]))
    movies = cat_data.movies.set_index("movieId")
    new = movies.loc[extra["movieId"]]
    assert not new["has_dna_labels"].any()
    assert cat_data.report["movies_without_dna"] == 3  # 2 have predicted DNA, 3 none
    assert (
        new.loc[extra["movieId"].iloc[4], [c for c in movies.columns if c.startswith("dna_")]] == 0.5
    ).all()
    assert len(cat_data.plot) == len(cat_data.movies)


def test_catalog_dna_file_checks(tree: dict[str, Path]) -> None:
    path = tree["root"] / "bad_dna.parquet"
    pd.DataFrame({"movieId": [1], "dna_energy": [0.1]}).to_parquet(path)
    raw = yaml.safe_load(tree["config"].read_text())
    raw["data"]["dna_source"] = "catalog"
    raw["paths"]["catalog_dna_file"] = str(path)
    tree["config"].write_text(yaml.safe_dump(raw))
    with pytest.raises(DataError, match="missing columns"):
        load_catalog(load_config(tree["config"]))
    path.unlink()
    with pytest.raises(DataError, match="not found"):
        load_catalog(load_config(tree["config"]))


def test_build_users_groups() -> None:
    frames = {
        "train": _frame([(1, 1, 4.5, 1), (1, 2, 4.5, 2), (2, 1, 4.5, 1)]),
        "val": _frame([(1, 3, 4, 3), (2, 2, 4, 3)]),
        "test": _frame([(1, 4, 4, 4), (2, 3, 4, 4)]),
    }
    movies = pd.DataFrame({"movieId": [1, 2, 3, 4], "language": ["en", "fr", "en", "en"]})
    users = build_users(frames, movies, 0.5, 42, non_english_threshold=0.4)
    by = users.set_index("userId")
    assert by.loc[1, "language_group"] == "international"  # 1 of 2 likes non-English
    assert by.loc[2, "language_group"] == "english"
    assert by.loc[1, "n_train"] == 2 and by.loc[2, "n_likes"] == 3
