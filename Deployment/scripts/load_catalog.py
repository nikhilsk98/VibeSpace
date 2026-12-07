"""Load the movie catalog into Postgres (``movies`` + ``catalog_versions``) for API v2: idempotent upsert.

Sources, best available first (every choice is recorded in ``catalog_versions``):

1. Movies (contract C1): ``Data-Pipeline/data/processed/catalog_full/movies_catalog.parquet`` (full catalog),
   else the genome catalog ``movies_clean.parquet``.
2. Movie DNA (contract C2): the catalog DNA that ``gs://vibespace-model-registry-nsk/catalog/current.json`` points
   to (sha256-checked), else the Tag Genome labels (``movie_dna_labels.parquet``, source ``label``) completed with
   the deployment's predicted catalog DNA (``assets/catalog/catalog_dna.parquet``, source ``predicted``).
3. Two-tower movie vectors (contract C3, optional): ``--tower-dir`` (``movie_vectors.npy`` + ``movie_ids.parquet``)
   or the champion in ``gs://vibespace-model-registry-nsk/recsys/two_tower/``.

Without any processed data (a fresh clone without ``dvc pull``), ``--auto-dev`` loads a small synthetic fixture so
the local stack works; ``--fixture N`` forces it. Re-running with the same inputs changes nothing ("already
current"). Existing movies are updated in place and never deleted (swipes reference them).

    DATABASE_URL=postgresql+asyncpg://... python scripts/load_catalog.py [--auto-dev] [--dry-run]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.recommend import LABELS  # noqa: E402
from app.signals import load_keyword_list  # noqa: E402

LOGGER = logging.getLogger("vibespace.load_catalog")
DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = DEPLOYMENT_DIR.parent
DIMENSIONS = list(LABELS)
TOWER_DIM = 64
REGISTRY_BUCKET = "vibespace-model-registry-nsk"
C2_POINTER = f"gs://{REGISTRY_BUCKET}/catalog/current.json"
C3_POINTER = f"gs://{REGISTRY_BUCKET}/recsys/two_tower/champion.json"
BATCH = 1000
FIXTURE_LANGUAGES = ("en", "en", "en", "hi", "fr", "ko", "ja", "es")
FIXTURE_GENRES = ("Action", "Comedy", "Drama", "Romance", "Thriller", "Horror", "Animation", "Documentary", "Sci-Fi")


@dataclass
class CatalogBuild:
    """One catalog ready to load, with its provenance."""

    frame: pd.DataFrame
    catalog_source: str
    dna_source: str
    dna_model_version: str | None = None
    tower_version: str | None = None
    signals_source: str | None = None  # contract D1: "d1:<signals_version>", "keywords:<list version>" or None

    @cached_property
    def content_sha256(self) -> str:
        """Hash of everything that is loaded (decides whether a load would change anything)."""
        f = self.frame
        digest = hashlib.sha256()
        for col in f.columns:
            values = f[col]
            if col in ("genres", "dna", "tower_vec"):
                text = [
                    "" if v is None else "|".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in v)
                    for v in values
                ]
                digest.update(("\n".join(text)).encode())
            else:
                digest.update(pd.util.hash_pandas_object(values.astype("string"), index=False).to_numpy().tobytes())
        return digest.hexdigest()

    @property
    def version(self) -> str:
        """``<dna model version or source>-<content hash prefix>``."""
        base = re.sub(r"[^A-Za-z0-9._-]+", "-", self.dna_model_version or self.dna_source.split(":")[0])[:40]
        return f"{base}-{self.content_sha256[:12]}"

    def summary(self) -> dict[str, Any]:
        """Counts for logs and ``catalog_versions``."""
        f = self.frame
        return {
            "version": self.version,
            "n_movies": len(f),
            "n_with_dna": int(f["dna"].notna().sum()),
            "n_with_tower": int(f["tower_vec"].notna().sum()),
            "catalog_source": self.catalog_source,
            "dna_source": self.dna_source,
            "dna_model_version": self.dna_model_version,
            "tower_version": self.tower_version,
            "content_sha256": self.content_sha256,
        }


# ---------------------------------------------------------------------------- reading
def read_signals(processed_dir: Path) -> tuple[pd.DataFrame, str] | None:
    """Contract D1 complexity keyword signal per movie: ``movie_signals.parquet``, else computed from the TMDB keywords
    in ``movie_details.parquet`` with ``configs/complexity_keywords.yaml`` (or the built-in list); None without either.
    """
    signals = processed_dir / "catalog_full" / "movie_signals.parquet"
    if signals.is_file():
        raw = pd.read_parquet(signals)
        version = str(raw["signals_version"].iloc[0]) if "signals_version" in raw.columns and len(raw) else "d1"
        out = pd.DataFrame(
            {
                "movie_id": raw["movieId"].astype("int64"),
                "complexity_kw_score": pd.to_numeric(raw["complexity_kw_score"], errors="coerce").clip(0.0, 1.0),
                "mindbend_flag": raw["mindbend_flag"].astype(bool),
            }
        )
        return out, f"d1:{version}"
    details = processed_dir / "catalog_full" / "movie_details.parquet"
    if not details.is_file():
        return None
    words = load_keyword_list(processed_dir.parents[1] / "configs" / "complexity_keywords.yaml")
    raw = pd.read_parquet(details, columns=["movieId", "keywords"])
    sig = [words.signal(k if k is not None else ()) for k in raw["keywords"]]
    out = pd.DataFrame(
        {
            "movie_id": raw["movieId"].astype("int64"),
            "complexity_kw_score": [s.score for s in sig],
            "mindbend_flag": [s.mindbend for s in sig],
        }
    )
    return out, f"keywords:{words.version}"


def _genres(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        return [g for g in value.split("|") if g]
    return [str(g) for g in value]


def _num(series: pd.Series | None, n: int) -> pd.Series:
    if series is None:
        return pd.Series([None] * n, dtype="object")
    values = pd.to_numeric(series, errors="coerce")
    return values.astype("object").where(values.notna(), None)


def _text(series: pd.Series | None, n: int, max_len: int | None = None) -> pd.Series:
    """Trimmed strings with None for missing / empty values (object dtype, so None stays None)."""
    if series is None:
        return pd.Series([None] * n, dtype="object")
    out: list[str | None] = []
    for v in series:
        if v is None or (isinstance(v, float) and np.isnan(v)) or (not isinstance(v, str) and pd.isna(v)):
            out.append(None)
        else:
            s = str(v).strip()
            out.append((s[:max_len] if max_len else s) or None)
    return pd.Series(out, dtype="object")


def read_movies(processed_dir: Path) -> tuple[pd.DataFrame, str] | None:
    """C1 movies: the full catalog when Part 1 published it, else the genome catalog."""
    full = processed_dir / "catalog_full" / "movies_catalog.parquet"
    clean = processed_dir / "movies_clean.parquet"
    path = full if full.is_file() else clean if clean.is_file() else None
    if path is None:
        return None
    raw = pd.read_parquet(path)
    n = len(raw)
    frame = pd.DataFrame(
        {
            "movie_id": raw["movieId"].astype(np.int64),
            "title": _text(raw.get("title"), n, 500),
            "year": _num(raw.get("year"), n),
            "language": _text(raw.get("language"), n, 16),
            "genres": [_genres(g) for g in raw.get("genres", pd.Series([[]] * n))],
            "runtime": _num(raw.get("runtime"), n),
            "popularity": _num(raw.get("popularity"), n),
            "vote_average": _num(raw.get("vote_average"), n),
            "vote_count": _num(raw.get("vote_count"), n),
            "poster_path": _text(raw.get("poster_path"), n, 200),
            "trailer_key": _text(raw.get("trailer_key", raw.get("trailer_youtube_key")), n, 64),
        }
    )
    frame["year"] = pd.Series([int(y) if y is not None else None for y in frame["year"]], dtype="object")
    frame["title"] = [t or f"Movie {m}" for t, m in zip(frame["title"], frame["movie_id"], strict=True)]
    if "has_dna_labels" in raw.columns:
        frame["has_dna_labels"] = raw["has_dna_labels"].fillna(False).astype(bool).to_numpy()
    source = f"c1:{path.parent.name}/{path.name}" if path == full else f"c1:{path.name}"
    return frame.drop_duplicates("movie_id").reset_index(drop=True), source


def _dna_matrix(frame: pd.DataFrame, prefix: str = "") -> np.ndarray:
    return frame[[f"{prefix}{d}" for d in DIMENSIONS]].to_numpy(dtype=np.float64)


def dna_from_c2(table: pd.DataFrame) -> pd.DataFrame:
    """C2 catalog DNA (``movieId``, ``dna_<dim>`` final scores, ``dna_source``) -> movie_id, dna, dna_source."""
    missing = [f"dna_{d}" for d in DIMENSIONS if f"dna_{d}" not in table.columns]
    if missing:
        raise ValueError(f"C2 catalog DNA is missing columns {missing}")
    dna = np.clip(_dna_matrix(table, "dna_"), 0.0, 1.0)
    source = table["dna_source"].astype(str) if "dna_source" in table.columns else pd.Series(["predicted"] * len(table))
    return pd.DataFrame({"movie_id": table["movieId"].astype(np.int64), "dna": list(dna), "dna_source": source})


def dna_from_fallback(labels: pd.DataFrame | None, predicted: pd.DataFrame | None) -> pd.DataFrame:
    """Genome labels where they exist, the deployment's predicted catalog DNA elsewhere."""
    parts = []
    if labels is not None:
        parts.append(
            pd.DataFrame(
                {
                    "movie_id": labels["movieId"].astype(np.int64),
                    "dna": list(np.clip(_dna_matrix(labels), 0.0, 1.0)),
                    "dna_source": "label",
                }
            )
        )
    if predicted is not None:
        parts.append(
            pd.DataFrame(
                {
                    "movie_id": predicted["movieId"].astype(np.int64),
                    "dna": list(np.clip(_dna_matrix(predicted), 0.0, 1.0)),
                    "dna_source": "predicted",
                }
            )
        )
    if not parts:
        return pd.DataFrame(columns=["movie_id", "dna", "dna_source"])
    return pd.concat(parts, ignore_index=True).drop_duplicates("movie_id", keep="first")


def read_gcs(uri: str) -> bytes:
    """Bytes of a ``gs://`` object (Application Default Credentials)."""
    from google.cloud import storage

    bucket, _, name = uri.removeprefix("gs://").partition("/")
    return storage.Client().bucket(bucket).blob(name).download_as_bytes()


def fetch_c2(pointer_uri: str = C2_POINTER) -> tuple[pd.DataFrame, str] | None:
    """C2 catalog DNA from the registry pointer, sha256-verified; None when not published (yet)."""
    try:
        pointer = json.loads(read_gcs(pointer_uri))
    except Exception as exc:  # noqa: BLE001 - not published yet, or no access: use the fallback
        LOGGER.info("C2 catalog DNA not available (%s): using labels + predicted DNA", type(exc).__name__)
        return None
    path = str(pointer["path"])
    uri = path if path.startswith("gs://") else f"gs://{REGISTRY_BUCKET}/{path.lstrip('/')}"
    data = read_gcs(uri)
    digest = hashlib.sha256(data).hexdigest()
    if pointer.get("sha256") and digest != pointer["sha256"]:
        raise ValueError(f"C2 catalog DNA sha256 mismatch: pointer {pointer['sha256']}, file {digest}")
    return pd.read_parquet(io.BytesIO(data)), str(pointer.get("model_version") or "unknown")


def read_tower(tower_dir: Path) -> tuple[pd.DataFrame, str] | None:
    """C3 movie vectors from a local bundle folder."""
    vectors_file, ids_file = tower_dir / "movie_vectors.npy", tower_dir / "movie_ids.parquet"
    if not (vectors_file.is_file() and ids_file.is_file()):
        return None
    vectors = np.load(vectors_file).astype(np.float64)
    ids = pd.read_parquet(ids_file)
    id_col = "movieId" if "movieId" in ids.columns else ids.columns[0]
    if vectors.shape != (len(ids), TOWER_DIM):
        raise ValueError(f"movie_vectors.npy has shape {vectors.shape}, expected ({len(ids)}, {TOWER_DIM})")
    version = (tower_dir / "VERSION").read_text().strip() if (tower_dir / "VERSION").is_file() else tower_dir.name
    return pd.DataFrame({"movie_id": ids[id_col].astype(np.int64), "tower_vec": list(vectors)}), version


def fetch_tower(pointer_uri: str = C3_POINTER) -> tuple[pd.DataFrame, str] | None:
    """C3 movie vectors of the two-tower champion in the registry bucket; None when not published."""
    try:
        pointer = json.loads(read_gcs(pointer_uri))
        version = str(pointer["version"])
        base = f"gs://{REGISTRY_BUCKET}/recsys/two_tower/{version}"
        vectors = np.load(io.BytesIO(read_gcs(f"{base}/movie_vectors.npy"))).astype(np.float64)
        ids = pd.read_parquet(io.BytesIO(read_gcs(f"{base}/movie_ids.parquet")))
    except Exception as exc:  # noqa: BLE001 - Part 3 not published yet: tower_vec stays empty
        LOGGER.info("C3 movie vectors not available (%s)", type(exc).__name__)
        return None
    id_col = "movieId" if "movieId" in ids.columns else ids.columns[0]
    return pd.DataFrame({"movie_id": ids[id_col].astype(np.int64), "tower_vec": list(vectors)}), version


def fixture_catalog(n: int = 400, seed: int = 7) -> pd.DataFrame:
    """Synthetic movies with DNA for local development (deterministic)."""
    rng = np.random.default_rng(seed)
    dna = rng.beta(1.3, 1.3, size=(n, len(DIMENSIONS)))
    return pd.DataFrame(
        {
            "movie_id": np.arange(1, n + 1, dtype=np.int64),
            "title": [f"Fixture Movie {i:03d}" for i in range(1, n + 1)],
            "year": [int(y) for y in rng.integers(1960, 2026, size=n)],
            "language": [FIXTURE_LANGUAGES[i % len(FIXTURE_LANGUAGES)] for i in range(n)],
            "genres": [sorted({FIXTURE_GENRES[i % 9], FIXTURE_GENRES[(i * 7 + 3) % 9]}) for i in range(n)],
            "runtime": [float(r) for r in rng.integers(75, 190, size=n)],
            "popularity": [round(float(p), 2) for p in rng.gamma(2.0, 10.0, size=n)],
            "vote_average": [round(float(v), 1) for v in rng.uniform(4.0, 9.0, size=n)],
            "vote_count": [float(v) for v in rng.integers(60, 30000, size=n)],
            "poster_path": [None] * n,
            "trailer_key": [None] * n,
            "has_dna_labels": [bool(i % 3 == 0) for i in range(n)],
            "dna": list(dna),
            "dna_source": ["label" if i % 3 == 0 else "predicted" for i in range(n)],
        }
    )


def assemble(
    movies: pd.DataFrame,
    dna: pd.DataFrame,
    tower: pd.DataFrame | None,
    labelled_ids: set[int] | None = None,
) -> pd.DataFrame:
    """One row per movie with DNA (or None), DNA source, label flag and tower vector (or None)."""
    frame = movies.merge(dna, on="movie_id", how="left") if "dna" not in movies.columns else movies.copy()
    if "has_dna_labels" not in frame.columns:
        ids = labelled_ids if labelled_ids is not None else set()
        frame["has_dna_labels"] = [int(m) in ids for m in frame["movie_id"]]
    frame["dna"] = [None if not isinstance(v, np.ndarray) else [round(float(x), 6) for x in v] for v in frame["dna"]]
    sources = [
        s if isinstance(s, str) and d is not None else None
        for s, d in zip(frame["dna_source"], frame["dna"], strict=True)
    ]
    frame["dna_source"] = pd.Series(sources, index=frame.index, dtype="object")
    if tower is not None:
        frame = frame.merge(tower, on="movie_id", how="left")
        frame["tower_vec"] = [
            None if not isinstance(v, np.ndarray) else [round(float(x), 6) for x in v] for v in frame["tower_vec"]
        ]
    else:
        frame["tower_vec"] = None
    frame["has_dna_labels"] = frame["has_dna_labels"].astype(bool)
    return frame.sort_values("movie_id").reset_index(drop=True)


def build_catalog(
    processed_dir: Path,
    *,
    predicted_file: Path,
    use_registry: bool = True,
    dna_file: Path | None = None,
    tower_dir: Path | None = None,
    auto_dev: bool = False,
    fixture: int | None = None,
) -> CatalogBuild:
    """Pick the best available sources and assemble the catalog."""
    if fixture:
        frame = fixture_catalog(fixture)
        return CatalogBuild(assemble(frame, frame[["movie_id"]], None), "fixture", "fixture")
    movies = read_movies(processed_dir)
    if movies is None:
        if auto_dev:
            LOGGER.warning("no processed data in %s (run dvc pull): loading the synthetic fixture", processed_dir)
            frame = fixture_catalog()
            return CatalogBuild(assemble(frame, frame[["movie_id"]], None), "fixture", "fixture")
        raise FileNotFoundError(f"no catalog in {processed_dir}: run 'dvc pull' in Data-Pipeline (or use --auto-dev)")
    movie_frame, catalog_source = movies
    labels_file = processed_dir / "movie_dna_labels.parquet"
    labels = pd.read_parquet(labels_file) if labels_file.is_file() else None
    labelled = set(labels["movieId"].astype(int)) if labels is not None else None

    c2: tuple[pd.DataFrame, str] | None = None
    if dna_file is not None:
        c2 = (pd.read_parquet(dna_file), dna_file.stem.removeprefix("catalog_dna_"))
    elif use_registry:
        c2 = fetch_c2()
    if c2 is not None and {f"dna_{d}" for d in DIMENSIONS} <= set(c2[0].columns):
        dna = dna_from_c2(c2[0])
        dna_source, model_version = f"c2:{c2[1]}", c2[1]
    else:
        predicted = pd.read_parquet(predicted_file) if predicted_file.is_file() else None
        dna = dna_from_fallback(labels, predicted)
        dna_source = "labels+predicted" if predicted is not None else "labels"
        model_version = None
    tower = read_tower(tower_dir) if tower_dir is not None else (fetch_tower() if use_registry else None)
    frame = assemble(movie_frame, dna, tower[0] if tower else None, labelled)
    signals = read_signals(processed_dir)
    if signals is not None:
        frame = frame.merge(signals[0].drop_duplicates("movie_id"), on="movie_id", how="left")
    return CatalogBuild(
        frame, catalog_source, dna_source, model_version, tower[1] if tower else None, signals[1] if signals else None
    )


# ---------------------------------------------------------------------------- writing
async def load(database_url: str, build: CatalogBuild, *, force: bool = False) -> dict[str, Any]:
    """Upsert the movies and record the version (skipped when the same content is already current)."""
    from sqlalchemy import func, select, update
    from sqlalchemy.dialects.postgresql import insert

    from app.v2.db.engine import make_engine, make_sessionmaker
    from app.v2.db.models import CatalogVersion, Movie
    from app.v2.db.repository import SqlRepository

    summary = build.summary()
    engine = make_engine(database_url, pool_size=1, max_overflow=0, statement_timeout_ms=600_000)
    sm = make_sessionmaker(engine)
    try:
        async with sm() as s:
            current = await s.scalar(select(CatalogVersion).where(CatalogVersion.is_current.is_(True)))
            n_rows = await s.scalar(select(func.count()).select_from(Movie))
        if current is not None and current.content_sha256 == build.content_sha256 and n_rows and not force:
            return {**summary, "status": "already current"}
        version = build.version
        records = [_movie_row(r, version) for r in build.frame.to_dict("records")]
        async with sm() as s:
            has_signals = await SqlRepository._has_signal_columns(s)
        if not has_signals:  # database not migrated to 0003 yet: load everything else
            for r in records:
                r.pop("complexity_kw_score", None)
                r.pop("mindbend_flag", None)
        async with sm() as s, s.begin():
            for start in range(0, len(records), BATCH):
                chunk = records[start : start + BATCH]
                stmt = insert(Movie).values(chunk)
                cols = {c: stmt.excluded[c] for c in chunk[0] if c != "movie_id"}
                cols["updated_at"] = func.now()
                await s.execute(stmt.on_conflict_do_update(index_elements=[Movie.movie_id], set_=cols))
            await s.execute(update(CatalogVersion).values(is_current=False))
            fields = {k: summary[k] for k in summary if k != "version"}
            await s.execute(
                insert(CatalogVersion)
                .values(version=build.version, is_current=True, **fields)
                .on_conflict_do_update(index_elements=[CatalogVersion.version], set_={"is_current": True, **fields})
            )
        return {**summary, "signals_source": build.signals_source if has_signals else None, "status": "loaded"}
    finally:
        await engine.dispose()


def _movie_row(r: dict[str, Any], version: str) -> dict[str, Any]:
    def clean(v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, float) and np.isnan(v):
            return None
        if isinstance(v, np.generic):
            return v.item()
        return v

    return {
        "movie_id": int(r["movie_id"]),
        "title": str(r["title"]),
        "year": clean(r.get("year")),
        "language": clean(r.get("language")),
        "genres": list(r.get("genres") or []),
        "runtime": clean(r.get("runtime")),
        "popularity": clean(r.get("popularity")),
        "vote_average": clean(r.get("vote_average")),
        "vote_count": clean(r.get("vote_count")),
        "poster_path": clean(r.get("poster_path")),
        "trailer_key": clean(r.get("trailer_key")),
        "has_dna_labels": bool(r.get("has_dna_labels")),
        "dna": r.get("dna"),
        "dna_source": clean(r.get("dna_source")),
        "tower_vec": r.get("tower_vec"),
        **(
            {
                "complexity_kw_score": clean(r.get("complexity_kw_score")),
                "mindbend_flag": None if clean(r.get("mindbend_flag")) is None else bool(r.get("mindbend_flag")),
            }
            if "complexity_kw_score" in r
            else {}
        ),
        "catalog_version": version,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--processed-dir",
        default=os.environ.get("VIBESPACE_PROCESSED_DIR") or str(REPO_DIR / "Data-Pipeline" / "data" / "processed"),
        help="Data-Pipeline processed data (DVC)",
    )
    parser.add_argument(
        "--predicted-dna",
        default=str(DEPLOYMENT_DIR / "assets" / "catalog" / "catalog_dna.parquet"),
        help="fallback predicted catalog DNA (built into the v1 image)",
    )
    parser.add_argument("--dna-file", default=None, help="a local C2 catalog_dna_<version>.parquet")
    parser.add_argument("--tower-dir", default=None, help="a local C3 two-tower bundle with movie vectors")
    parser.add_argument("--no-registry", action="store_true", help="do not read C2 / C3 from the registry bucket")
    parser.add_argument("--auto-dev", action="store_true", help="synthetic fixture when no processed data exists")
    parser.add_argument("--fixture", type=int, default=None, help="always load N synthetic movies")
    parser.add_argument("--force", action="store_true", help="upsert even when this content is already current")
    parser.add_argument("--dry-run", action="store_true", help="build and summarise, write nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    build = build_catalog(
        Path(args.processed_dir),
        predicted_file=Path(args.predicted_dna),
        use_registry=not args.no_registry and not args.auto_dev,
        dna_file=Path(args.dna_file) if args.dna_file else None,
        tower_dir=Path(args.tower_dir) if args.tower_dir else None,
        auto_dev=args.auto_dev,
        fixture=args.fixture,
    )
    if args.dry_run:
        print(json.dumps({**build.summary(), "signals_source": build.signals_source, "status": "dry run"}, indent=2))
        return 0
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("load_catalog: DATABASE_URL is not set", file=sys.stderr)
        return 2
    result = asyncio.run(load(database_url, build, force=args.force))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
