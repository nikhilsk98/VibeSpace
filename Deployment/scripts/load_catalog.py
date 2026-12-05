"""Load the full movie catalog (C1 + C2 + C3 vectors) into PostgreSQL / pgvector (Cloud SQL in production).

Inputs:

- **C1** ``Data-Pipeline/data/processed/movies_clean.parquet`` (DVC): metadata of every clean movie;
- **C2** catalog DNA: ``assets/recsys/catalog/catalog_dna_c2.parquet`` (``dna_*`` final scores, ``dna_source``,
  ``model_version``) pulled by ``pull_recsys.py``; falls back to the build-time ``assets/catalog/catalog_dna.parquet``
  (predicted scores, bare dimension names);
- **C3** ``assets/recsys/two_tower/movie_vectors.npy`` (float32 n x 64) + ``movie_ids.parquet`` (optional).

Table ``catalog_movies`` (created when missing; rows are upserted on ``movie_id``, so re-running is safe)::

    movie_id int PK, tmdb_id int, title text, year int, language text, genres text[], runtime real, overview text,
    poster_path text, trailer_key text, popularity real, vote_average real, vote_count int,
    dna vector(12), dna_source text, dna_model_version text, tt_vector vector(64) NULL,
    tt_version text NULL, loaded_at timestamptz

The connection string comes from ``DATABASE_URL`` (Secret Manager in production, an untracked ``.env``
locally) and is never printed. ``--dry-run`` builds and checks every row without a database and prints a
summary. Needs ``psycopg`` (v3) only for a real load.

Usage (from ``Deployment/``)::

    python scripts/load_catalog.py --dry-run
    DATABASE_URL=postgresql://... python scripts/load_catalog.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = DEPLOYMENT_DIR.parent
DNA_DIMENSIONS = (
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
)
TT_DIM = 64
BATCH = 500

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS catalog_movies (
    movie_id integer PRIMARY KEY,
    tmdb_id integer,
    title text NOT NULL,
    year integer,
    language text,
    genres text[] NOT NULL DEFAULT '{}',
    runtime real,
    overview text,
    poster_path text,
    trailer_key text,
    popularity real,
    vote_average real,
    vote_count integer,
    dna vector(12) NOT NULL,
    dna_source text NOT NULL,
    dna_model_version text,
    tt_vector vector(64),
    tt_version text,
    loaded_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS catalog_movies_dna_idx ON catalog_movies USING hnsw (dna vector_l2_ops);
"""
COLUMNS = (
    "movie_id",
    "tmdb_id",
    "title",
    "year",
    "language",
    "genres",
    "runtime",
    "overview",
    "poster_path",
    "trailer_key",
    "popularity",
    "vote_average",
    "vote_count",
    "dna",
    "dna_source",
    "dna_model_version",
    "tt_vector",
    "tt_version",
    "loaded_at",
)
# Built only from the constant COLUMNS above (no user input); values are always bound parameters.
_UPDATES = ", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS if c != "movie_id")
UPSERT = (
    f"INSERT INTO catalog_movies ({', '.join(COLUMNS)}) VALUES ({', '.join(['%s'] * len(COLUMNS))}) "  # noqa: S608
    f"ON CONFLICT (movie_id) DO UPDATE SET {_UPDATES}"
)


class CatalogError(RuntimeError):
    """The inputs do not line up (missing columns, NaN DNA, wrong vector shape)."""


class Cursor(Protocol):
    """The part of a DB-API cursor the loader uses."""

    def execute(self, query: str, params: Sequence[Any] | None = None) -> Any:
        """Run one statement."""
        ...

    def executemany(self, query: str, params_seq: Sequence[Sequence[Any]]) -> Any:
        """Run one statement per row."""
        ...


class Connection(Protocol):
    """The part of a DB-API connection the loader uses."""

    def cursor(self) -> Any:
        """A new cursor."""
        ...

    def commit(self) -> None:
        """Commit the transaction."""
        ...


def _vector(values: Sequence[float] | np.ndarray) -> str:
    """pgvector text literal."""
    return "[" + ",".join(f"{float(v):.6g}" for v in values) + "]"


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.generic):
        return _clean(value.item())
    return value


def dna_columns(table: pd.DataFrame) -> list[str]:
    """``dna_<dim>`` (C2) or bare ``<dim>`` (build-time table) columns, in the canonical order."""
    for names in ([f"dna_{d}" for d in DNA_DIMENSIONS], list(DNA_DIMENSIONS)):
        if all(n in table.columns for n in names):
            return names
    raise CatalogError("catalog DNA has neither dna_<dim> nor <dim> columns for all 12 dimensions")


def load_vectors(folder: Path) -> tuple[dict[int, np.ndarray], str | None]:
    """Two-tower movie vectors by movie id (empty when the bundle is absent)."""
    vectors_file, ids_file = folder / "movie_vectors.npy", folder / "movie_ids.parquet"
    if not vectors_file.is_file() or not ids_file.is_file():
        return {}, None
    vectors = np.load(vectors_file)
    ids = pd.read_parquet(ids_file)
    id_col = "movieId" if "movieId" in ids.columns else ids.columns[0]
    if vectors.ndim != 2 or vectors.shape[1] != TT_DIM or len(vectors) != len(ids):
        raise CatalogError(f"movie vectors {vectors.shape} do not match {len(ids)} ids x {TT_DIM}")
    version = None
    manifest = folder.parents[1] / "recsys_manifest.json"
    if manifest.is_file():
        version = (
            (json.loads(manifest.read_text(encoding="utf-8")).get("components") or {})
            .get("two_tower", {})
            .get("version")
        )
    return {int(i): vectors[n] for n, i in enumerate(ids[id_col])}, version


def build_rows(
    movies: pd.DataFrame,
    dna: pd.DataFrame,
    vectors: dict[int, np.ndarray],
    tt_version: str | None,
    loaded_at: str,
) -> Iterator[tuple[Any, ...]]:
    """One tuple per movie in ``COLUMNS`` order (only movies that have a DNA row)."""
    dims = dna_columns(dna)
    if dna[dims].isna().any().any():
        raise CatalogError("catalog DNA contains NaN scores")
    dna = dna.set_index("movieId")
    meta = movies.set_index("movieId")
    default_version = None if "model_version" in dna.columns else "build-time"
    for movie_id, row in dna.iterrows():
        info = meta.loc[movie_id] if movie_id in meta.index else row
        genres = info.get("genres")
        vector = vectors.get(int(movie_id))
        yield (
            int(movie_id),
            _clean(info.get("tmdbId")),
            str(info.get("title") or row.get("title") or ""),
            _clean(info.get("year")),
            _clean(info.get("language")),
            [str(g) for g in genres] if genres is not None and not isinstance(genres, float) else [],
            _clean(info.get("runtime")),
            _clean(info.get("overview")),
            _clean(info.get("poster_path")),
            _clean(info.get("trailer_youtube_key", row.get("trailer_key"))),
            _clean(info.get("popularity")),
            _clean(info.get("vote_average")),
            _clean(info.get("vote_count")),
            _vector([row[d] for d in dims]),
            str(row.get("dna_source") or "predicted"),
            _clean(row.get("model_version")) or default_version,
            _vector(vector) if vector is not None else None,
            tt_version if vector is not None else None,
            loaded_at,
        )


def load(conn: Connection, rows: Sequence[tuple[Any, ...]], batch: int = BATCH) -> int:
    """Create the table if needed and upsert ``rows`` in batches; returns the row count."""
    cur = conn.cursor()
    cur.execute(DDL)
    for start in range(0, len(rows), batch):
        cur.executemany(UPSERT, rows[start : start + batch])
    conn.commit()
    return len(rows)


def summary(rows: Sequence[tuple[Any, ...]]) -> dict[str, Any]:
    """Counts printed by the CLI."""
    idx = {c: i for i, c in enumerate(COLUMNS)}
    sources: dict[str, int] = {}
    for r in rows:
        sources[r[idx["dna_source"]]] = sources.get(r[idx["dna_source"]], 0) + 1
    return {
        "rows": len(rows),
        "dna_source": sources,
        "with_two_tower_vector": sum(1 for r in rows if r[idx["tt_vector"]] is not None),
        "dna_model_versions": sorted({str(r[idx["dna_model_version"]]) for r in rows}),
    }


def normalize_dsn(dsn: str, socket_dir: str | None = None) -> str:
    """libpq form of a SQLAlchemy URL (``postgresql+asyncpg://`` → ``postgresql://``).

    ``socket_dir`` replaces the Cloud SQL unix-socket folder (``/cloudsql``) with a local one, for runs through
    the Cloud SQL Auth Proxy (``cloud-sql-proxy --unix-socket DIR <instance>``).
    """
    import urllib.parse

    parts = urllib.parse.urlsplit(dsn)
    scheme = parts.scheme.split("+", 1)[0]
    if scheme == "postgres":
        scheme = "postgresql"
    query = urllib.parse.parse_qs(parts.query)
    if socket_dir and query.get("host", [""])[0].startswith("/cloudsql"):
        query["host"] = [query["host"][0].replace("/cloudsql", socket_dir.rstrip("/"), 1)]
    return urllib.parse.urlunsplit(
        (scheme, parts.netloc, parts.path, urllib.parse.urlencode(query, doseq=True), parts.fragment)
    )


def connect(dsn: str) -> Connection:  # pragma: no cover - needs a database
    """psycopg (v3) connection."""
    import psycopg  # type: ignore[import-not-found]

    return psycopg.connect(dsn)  # type: ignore[no-any-return]


def main(argv: list[str] | None = None, conn: Connection | None = None) -> int:
    """CLI: 0 on success, 1 on bad inputs or a missing DATABASE_URL."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--movies", type=Path, default=REPO_DIR / "Data-Pipeline" / "data" / "processed" / "movies_clean.parquet"
    )
    parser.add_argument("--assets", type=Path, default=DEPLOYMENT_DIR / "assets")
    parser.add_argument("--catalog-dna", type=Path, default=None, help="default: C2 table, else build-time table")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--socket-dir", default=None, help="local Cloud SQL Auth Proxy socket folder")
    args = parser.parse_args(argv)

    dna_file = args.catalog_dna
    if dna_file is None:
        c2 = args.assets / "recsys" / "catalog" / "catalog_dna_c2.parquet"
        dna_file = c2 if c2.is_file() else args.assets / "catalog" / "catalog_dna.parquet"
    try:
        movies = pd.read_parquet(args.movies)
        dna = pd.read_parquet(dna_file)
        vectors, tt_version = load_vectors(args.assets / "recsys" / "two_tower")
        rows = list(build_rows(movies, dna, vectors, tt_version, datetime.now(UTC).isoformat(timespec="seconds")))
    except (OSError, CatalogError, KeyError, ValueError) as exc:
        print(f"load_catalog: {exc}", file=sys.stderr)
        return 1
    info = {"catalog_dna": str(dna_file), **summary(rows)}
    if args.dry_run:
        print(json.dumps({"dry_run": True, **info}, indent=2))
        return 0
    if conn is None:
        dsn = os.environ.get("DATABASE_URL", "")
        if not dsn:
            print("load_catalog: DATABASE_URL is not set (use --dry-run to check the inputs)", file=sys.stderr)
            return 1
        conn = connect(normalize_dsn(dsn, args.socket_dir))
    load(conn, rows)
    print(json.dumps({"loaded": True, **info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
