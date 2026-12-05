"""load_catalog.py: row building from C1 + C2 + C3 and the batched upsert (fake DB-API connection)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts import load_catalog
from scripts.load_catalog import COLUMNS, DNA_DIMENSIONS, CatalogError, build_rows, dna_columns


class FakeCursor:
    def __init__(self) -> None:
        self.executed: list[str] = []
        self.batches: list[list[Any]] = []

    def execute(self, query: str, params: Any = None) -> None:
        self.executed.append(query)

    def executemany(self, query: str, params_seq: Any) -> None:
        assert query.startswith("INSERT INTO catalog_movies") and "ON CONFLICT (movie_id)" in query
        self.batches.append(list(params_seq))


class FakeConnection:
    def __init__(self) -> None:
        self.cur = FakeCursor()
        self.commits = 0

    def cursor(self) -> FakeCursor:
        return self.cur

    def commit(self) -> None:
        self.commits += 1


def movies(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movieId": range(1, n + 1),
            "tmdbId": [100 + i for i in range(n)],
            "title": [f"Movie {i}" for i in range(n)],
            "year": [2000 + i for i in range(n)],
            "language": ["en"] * n,
            "genres": [np.array(["Drama", "Comedy"])] * n,
            "runtime": [100.0] * (n - 1) + [float("nan")],
            "overview": ["plot"] * n,
            "poster_path": ["/p.jpg"] * n,
            "trailer_youtube_key": ["yt"] * n,
            "popularity": [1.5] * n,
            "vote_average": [7.0] * n,
            "vote_count": [np.int64(10)] * n,
        }
    )


def c2_dna(ids: list[int]) -> pd.DataFrame:
    table = pd.DataFrame({"movieId": ids})
    for i, d in enumerate(DNA_DIMENSIONS):
        table[f"dna_{d}"] = 0.1 * (i % 10)
        table[f"pred_{d}"] = 0.5
    table["dna_source"] = ["label", "predicted"] * (len(ids) // 2) + ["label"] * (len(ids) % 2)
    table["model_version"] = "v9"
    return table


def build_time_dna(ids: list[int]) -> pd.DataFrame:
    table = pd.DataFrame({"movieId": ids, "title": [f"T{i}" for i in ids], "trailer_key": ["k"] * len(ids)})
    for d in DNA_DIMENSIONS:
        table[d] = 0.3
    return table


def test_rows_from_c2_with_vectors() -> None:
    vectors = {1: np.ones(64, dtype=np.float32), 3: np.zeros(64, dtype=np.float32)}
    rows = list(build_rows(movies(), c2_dna([1, 2, 3, 4]), vectors, "tt-1", "2026-12-04T00:00:00+00:00"))
    assert len(rows) == 4 and all(len(r) == len(COLUMNS) for r in rows)
    first = dict(zip(COLUMNS, rows[0], strict=True))
    assert first["movie_id"] == 1 and first["tmdb_id"] == 100 and first["genres"] == ["Drama", "Comedy"]
    assert first["dna"].startswith("[0,0.1,0.2") and first["dna_source"] == "label"
    assert first["dna_model_version"] == "v9" and first["tt_version"] == "tt-1" and first["tt_vector"].count(",") == 63
    assert dict(zip(COLUMNS, rows[1], strict=True))["tt_vector"] is None
    assert isinstance(first["vote_count"], int)


def test_rows_from_build_time_table_and_unknown_metadata() -> None:
    rows = list(build_rows(movies(2), build_time_dna([2, 99]), {}, None, "t"))
    known, unknown = (dict(zip(COLUMNS, r, strict=True)) for r in rows)
    assert known["dna_source"] == "predicted" and known["dna_model_version"] == "build-time"
    assert unknown["title"] == "T99" and unknown["genres"] == [] and unknown["trailer_key"] == "k"
    last = dict(zip(COLUMNS, next(iter(build_rows(movies(), build_time_dna([5]), {}, None, "t"))), strict=True))
    assert last["runtime"] is None


def test_bad_dna_inputs() -> None:
    with pytest.raises(CatalogError, match="neither"):
        dna_columns(pd.DataFrame({"movieId": [1], "energy": [0.1]}))
    bad = c2_dna([1, 2])
    bad.loc[0, "dna_humor"] = float("nan")
    with pytest.raises(CatalogError, match="NaN"):
        list(build_rows(movies(), bad, {}, None, "t"))


def test_load_batches_and_summary() -> None:
    rows = list(build_rows(movies(), c2_dna([1, 2, 3, 4, 5]), {1: np.ones(64)}, "tt-1", "t"))
    conn = FakeConnection()
    assert load_catalog.load(conn, rows, batch=2) == 5
    assert "CREATE TABLE IF NOT EXISTS catalog_movies" in conn.cur.executed[0]
    assert [len(b) for b in conn.cur.batches] == [2, 2, 1] and conn.commits == 1
    info = load_catalog.summary(rows)
    assert info == {
        "rows": 5,
        "dna_source": {"label": 3, "predicted": 2},
        "with_two_tower_vector": 1,
        "dna_model_versions": ["v9"],
    }


def write_inputs(tmp_path: Path, with_vectors: bool = True, bad_vectors: bool = False) -> tuple[Path, Path]:
    movies_file = tmp_path / "movies_clean.parquet"
    movies().to_parquet(movies_file)
    assets = tmp_path / "assets"
    (assets / "recsys" / "catalog").mkdir(parents=True)
    c2_dna([1, 2, 3]).to_parquet(assets / "recsys" / "catalog" / "catalog_dna_c2.parquet")
    if with_vectors:
        tt = assets / "recsys" / "two_tower"
        tt.mkdir(parents=True)
        np.save(tt / "movie_vectors.npy", np.ones((2, 32 if bad_vectors else 64), dtype=np.float32))
        pd.DataFrame({"movieId": [1, 2]}).to_parquet(tt / "movie_ids.parquet")
        manifest = {"components": {"two_tower": {"status": "ok", "version": "tt-7"}}}
        (assets / "recsys_manifest.json").write_text(json.dumps(manifest))
    return movies_file, assets


def test_cli_dry_run_and_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    movies_file, assets = write_inputs(tmp_path)
    base = ["--movies", str(movies_file), "--assets", str(assets)]
    assert load_catalog.main([*base, "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (
        out["rows"] == 3 and out["with_two_tower_vector"] == 2 and out["catalog_dna"].endswith("catalog_dna_c2.parquet")
    )

    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert load_catalog.main(base) == 1
    assert "DATABASE_URL is not set" in capsys.readouterr().err

    conn = FakeConnection()
    assert load_catalog.main(base, conn=conn) == 0
    assert json.loads(capsys.readouterr().out)["loaded"] is True
    row = dict(zip(COLUMNS, conn.cur.batches[0][0], strict=True))
    assert row["tt_version"] == "tt-7"


def test_cli_bad_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    movies_file, assets = write_inputs(tmp_path, bad_vectors=True)
    assert load_catalog.main(["--movies", str(movies_file), "--assets", str(assets), "--dry-run"]) == 1
    assert "do not match" in capsys.readouterr().err
    assert load_catalog.main(["--movies", str(tmp_path / "none.parquet"), "--assets", str(assets), "--dry-run"]) == 1


def test_cli_without_c2_uses_build_time_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    movies_file = tmp_path / "m.parquet"
    movies().to_parquet(movies_file)
    assets = tmp_path / "assets"
    (assets / "catalog").mkdir(parents=True)
    build_time_dna([1, 2]).to_parquet(assets / "catalog" / "catalog_dna.parquet")
    assert load_catalog.main(["--movies", str(movies_file), "--assets", str(assets), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rows"] == 2 and out["dna_model_versions"] == ["build-time"] and out["with_two_tower_vector"] == 0


def test_normalize_dsn() -> None:
    url = "postgresql+asyncpg://app:pw@/vibespace?host=/cloudsql/proj:us-east1:db"
    assert load_catalog.normalize_dsn(url) == "postgresql://app:pw@/vibespace?host=%2Fcloudsql%2Fproj%3Aus-east1%3Adb"
    local = load_catalog.normalize_dsn(url, "/tmp/sockets/")
    assert local.startswith("postgresql://app:pw@/vibespace?host=%2Ftmp%2Fsockets%2Fproj")
    assert load_catalog.normalize_dsn("postgres://u@h:5432/d", "/x") == "postgresql://u@h:5432/d"
