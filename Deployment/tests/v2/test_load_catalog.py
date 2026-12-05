"""Catalog loader (C1 + C2 + C3 inputs, fallbacks, fixture, provenance) and the in-memory catalog snapshot."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.main import DNA_DIMENSIONS
from app.v2.catalog import Catalog, empty_catalog
from scripts import load_catalog as lc

DIMS = list(DNA_DIMENSIONS)


def write_processed(folder: Path, *, full: bool = False) -> Path:
    """A tiny Data-Pipeline processed folder: 4 movies, labels for 2 of them."""
    folder.mkdir(parents=True, exist_ok=True)
    movies = pd.DataFrame(
        {
            "movieId": [1, 2, 3, 4],
            "title": ["A", "B", None, "D"],
            "year": pd.array([2001, None, 1999, 2020], dtype="Int64"),
            "language": ["en", "hi", "en", None],
            "genres": [["Drama"], ["Comedy", "Romance"], None, ["Action"]],
            "runtime": [100.0, None, 95.0, 120.0],
            "popularity": [1.0, 2.0, 3.0, 4.0],
            "vote_average": [7.0, 6.0, 5.0, 8.0],
            "vote_count": [100.0, 200.0, 50.0, 1000.0],
            "poster_path": ["/a.jpg", None, "", "/d.jpg"],
            "trailer_youtube_key": ["ka", None, None, "kd"],
        }
    )
    if full:
        movies["has_dna_labels"] = [True, True, False, False]
        movies = movies.rename(columns={"trailer_youtube_key": "trailer_key"})
        (folder / "catalog_full").mkdir(exist_ok=True)
        movies.to_parquet(folder / "catalog_full" / "movies_catalog.parquet", index=False)
    else:
        movies.to_parquet(folder / "movies_clean.parquet", index=False)
    labels = pd.DataFrame({"movieId": [1, 2], **{d: [0.2, 1.3] for d in DIMS}})
    labels.to_parquet(folder / "movie_dna_labels.parquet", index=False)
    return folder


def write_predicted(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"movieId": [2, 3, 4], **{d: [0.9, 0.4, 0.6] for d in DIMS}}).to_parquet(path, index=False)
    return path


def test_labels_plus_predicted_fallback(tmp_path: Path) -> None:
    processed = write_processed(tmp_path / "processed")
    build = lc.build_catalog(processed, predicted_file=write_predicted(tmp_path / "pred.parquet"), use_registry=False)
    f = build.frame.set_index("movie_id")
    assert build.catalog_source == "c1:movies_clean.parquet" and build.dna_source == "labels+predicted"
    assert f.loc[1, "dna"] == [0.2] * 12 and f.loc[1, "dna_source"] == "label" and f.loc[1, "has_dna_labels"]
    assert f.loc[2, "dna"] == [1.0] * 12 and f.loc[2, "dna_source"] == "label"  # labels win, clipped to [0, 1]
    assert f.loc[3, "dna"] == [0.4] * 12 and f.loc[3, "dna_source"] == "predicted" and not f.loc[3, "has_dna_labels"]
    assert f.loc[3, "title"] == "Movie 3" and f.loc[2, "genres"] == ["Comedy", "Romance"] and f.loc[3, "genres"] == []
    assert f.loc[1, "trailer_key"] == "ka" and f.loc[3, "poster_path"] is None and f.loc[2, "year"] is None
    summary = build.summary()
    assert summary["n_movies"] == 4 and summary["n_with_dna"] == 4 and summary["n_with_tower"] == 0
    assert build.version == f"labels-predicted-{build.content_sha256[:12]}"


def test_labels_only_without_predicted(tmp_path: Path) -> None:
    processed = write_processed(tmp_path / "processed")
    build = lc.build_catalog(processed, predicted_file=tmp_path / "none.parquet", use_registry=False)
    assert build.dna_source == "labels" and build.frame["dna"].notna().sum() == 2
    assert build.frame.set_index("movie_id").loc[4, "dna_source"] is None


def test_full_catalog_c2_dna_and_c3_vectors(tmp_path: Path) -> None:
    processed = write_processed(tmp_path / "processed", full=True)
    c2 = tmp_path / "catalog_dna_v7.parquet"
    pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            **{f"dna_{d}": [0.1, 0.5, 0.7] for d in DIMS},
            **{f"pred_{d}": [0.0, 0.0, 0.0] for d in DIMS},
            "dna_source": ["label", "label", "predicted"],
            "model_version": "v7",
        }
    ).to_parquet(c2, index=False)
    tower = tmp_path / "tower"
    tower.mkdir()
    np.save(tower / "movie_vectors.npy", np.ones((2, 64), dtype=np.float32))
    pd.DataFrame({"movieId": [1, 4]}).to_parquet(tower / "movie_ids.parquet", index=False)
    (tower / "VERSION").write_text("tt-3\n")
    build = lc.build_catalog(processed, predicted_file=tmp_path / "none", dna_file=c2, tower_dir=tower)
    f = build.frame.set_index("movie_id")
    assert build.catalog_source == "c1:catalog_full/movies_catalog.parquet" and build.dna_source == "c2:v7"
    assert build.dna_model_version == "v7" and build.tower_version == "tt-3" and build.version.startswith("v7-")
    assert f.loc[3, "dna_source"] == "predicted" and f.loc[4, "dna"] is None and f.loc[4, "tower_vec"] == [1.0] * 64
    assert f.loc[2, "tower_vec"] is None and list(f["has_dna_labels"]) == [True, True, False, False]
    assert build.summary()["n_with_tower"] == 2


def test_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing columns"):
        lc.dna_from_c2(pd.DataFrame({"movieId": [1]}))
    tower = tmp_path / "t"
    tower.mkdir()
    assert lc.read_tower(tower) is None
    np.save(tower / "movie_vectors.npy", np.ones((2, 8)))
    pd.DataFrame({"movieId": [1, 2]}).to_parquet(tower / "movie_ids.parquet")
    with pytest.raises(ValueError, match="shape"):
        lc.read_tower(tower)
    with pytest.raises(FileNotFoundError, match="dvc pull"):
        lc.build_catalog(tmp_path / "empty", predicted_file=tmp_path / "x")
    assert lc.dna_from_fallback(None, None).empty


def test_fixture_and_auto_dev(tmp_path: Path) -> None:
    auto = lc.build_catalog(tmp_path / "empty", predicted_file=tmp_path / "x", auto_dev=True)
    forced = lc.build_catalog(tmp_path / "empty", predicted_file=tmp_path / "x", fixture=50)
    assert auto.catalog_source == "fixture" and len(auto.frame) == 400 and len(forced.frame) == 50
    assert forced.frame["dna"].notna().all() and forced.version.startswith("fixture-")
    assert (
        lc.build_catalog(tmp_path / "e", predicted_file=tmp_path / "x", fixture=50).content_sha256
        == forced.content_sha256
    )


def test_registry_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    table = pd.DataFrame({"movieId": [1, 2], **{f"dna_{d}": [0.3, 0.6] for d in DIMS}, "dna_source": "label"})
    buf = io.BytesIO()
    table.to_parquet(buf, index=False)
    data = buf.getvalue()
    vectors = io.BytesIO()
    np.save(vectors, np.zeros((1, 64)))
    ids = io.BytesIO()
    pd.DataFrame({"movieId": [2]}).to_parquet(ids, index=False)
    objects: dict[str, bytes] = {
        lc.C2_POINTER: json.dumps(
            {
                "path": "catalog/catalog_dna_v9.parquet",
                "model_version": "v9",
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        ).encode(),
        f"gs://{lc.REGISTRY_BUCKET}/catalog/catalog_dna_v9.parquet": data,
        lc.C3_POINTER: json.dumps({"version": "tt-1"}).encode(),
        f"gs://{lc.REGISTRY_BUCKET}/recsys/two_tower/tt-1/movie_vectors.npy": vectors.getvalue(),
        f"gs://{lc.REGISTRY_BUCKET}/recsys/two_tower/tt-1/movie_ids.parquet": ids.getvalue(),
    }

    def fake_read(uri: str) -> bytes:
        if uri not in objects:
            raise FileNotFoundError(uri)
        return objects[uri]

    monkeypatch.setattr(lc, "read_gcs", fake_read)
    processed = write_processed(tmp_path / "processed")
    build = lc.build_catalog(processed, predicted_file=tmp_path / "x")
    assert build.dna_source == "c2:v9" and build.tower_version == "tt-1"
    assert build.frame.set_index("movie_id").loc[2, "tower_vec"] == [0.0] * 64

    objects[lc.C2_POINTER] = json.dumps({"path": "catalog/catalog_dna_v9.parquet", "sha256": "0" * 64}).encode()
    with pytest.raises(ValueError, match="sha256 mismatch"):
        lc.build_catalog(processed, predicted_file=tmp_path / "x")
    del objects[lc.C2_POINTER], objects[lc.C3_POINTER]
    fallback = lc.build_catalog(processed, predicted_file=tmp_path / "x")
    assert fallback.dna_source == "labels" and fallback.tower_version is None


def test_cli_dry_run_and_missing_database(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: Any) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert lc.main(["--fixture", "20", "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "dry run" and out["n_movies"] == 20
    assert lc.main(["--fixture", "20"]) == 2


def test_genre_parsing() -> None:
    assert lc._genres("Comedy|Romance") == ["Comedy", "Romance"] and lc._genres(float("nan")) == []
    assert lc._genres(np.array(["A", "B"])) == ["A", "B"] and lc._genres(None) == []


def test_movie_rows_are_plain_python() -> None:
    row = lc._movie_row(
        {"movie_id": np.int64(3), "title": "T", "year": np.int64(2000), "runtime": float("nan"), "genres": None}, "v1"
    )
    assert row["movie_id"] == 3 and row["year"] == 2000 and row["runtime"] is None and row["genres"] == []
    assert row["catalog_version"] == "v1" and row["dna"] is None


# ---------------------------------------------------------------------------- in-memory catalog
def test_catalog_snapshot_filters_and_records() -> None:
    frame = pd.DataFrame(
        {
            "movie_id": [1, 2, 3],
            "title": ["a", "b", "c"],
            "language": ["en", None, "fr"],
            "genres": [["Drama"], None, "Horror"],
            "runtime": [90.0, None, 200.0],
            "vote_count": [100, 5, None],
            "vote_average": [8.0, None, 6.0],
            "year": [2000.0, None, 1990.0],
            **{d: [0.5, 0.2, np.nan] for d in DIMS},
        }
    )
    cat = Catalog("v", frame, DIMS)
    assert len(cat) == 3 and cat.n_with_dna == 2 and cat.dna_of(3) is None and cat.dna_of(9) is None
    assert cat.rows([3, 9, 1]).tolist() == [2, 0] and cat.row(9) is None
    rows = np.arange(3)
    assert cat.filter_rows(rows).tolist() == [0, 1]
    assert cat.filter_rows(rows, languages=["en"], min_votes=10).tolist() == [0]
    assert cat.filter_rows(rows, max_runtime=100).tolist() == [0]
    assert cat.filter_rows(rows, exclude_genres=["Drama"], seen=[2]).tolist() == []
    assert cat.filter_rows(np.array([], dtype=int)).size == 0
    rec = cat.record(0)
    assert rec["movie_id"] == 1 and rec["year"] == 2000 and rec["genres"] == ["Drama"] and rec["poster_path"] is None
    assert cat.record(1)["genres"] == [] and cat.record(2)["genres"] == ["Horror"]
    with pytest.raises(ValueError, match="missing columns"):
        Catalog("v", pd.DataFrame({"movie_id": [1]}), DIMS)
    empty = empty_catalog(DIMS)
    assert len(empty) == 0 and empty.n_with_dna == 0 and empty.version == "none"
