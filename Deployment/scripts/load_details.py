"""Load movie details and US streaming providers into Postgres (``movie_details`` + ``movie_providers``).

Source: ``Data-Pipeline/data/processed/catalog_full/movie_details.parquet`` (the ``enrich_catalog_details`` DVC
stage: TMDB details with videos, credits, US release dates and watch providers, plus the YouTube embeddability of the
chosen trailer). Only movies already in the ``movies`` table are loaded (run ``scripts/load_catalog.py`` first);
their titles and years make the URL slugs (``rocky-1976``; a repeated slug gets the movie id appended).

Idempotent: every row carries ``details_version`` (a hash of the file); loading the same file again changes
nothing. A trailer the API already checked at runtime keeps that answer when the file has none for the same key.

    DATABASE_URL=postgresql+asyncpg://... python scripts/load_details.py [--file PATH] [--force] [--dry-run]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.details import slugify  # noqa: E402

LOGGER = logging.getLogger("vibespace.load_details")
DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
STARTS_FILE = DEPLOYMENT_DIR / "configs" / "trailer_starts.yaml"
DEFAULT_FILE = DEPLOYMENT_DIR.parent / "Data-Pipeline" / "data" / "processed" / "catalog_full" / "movie_details.parquet"
PROVIDER_KINDS = ("flatrate", "free", "ads", "rent", "buy")
BATCH = 500
MAX_CAST = 15


def trailer_starts(path: Path = STARTS_FILE) -> dict[int, tuple[int, str | None]]:
    """``configs/trailer_starts.yaml``: movie id -> (start seconds, trailer key it was checked for)."""
    import yaml

    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[int, tuple[int, str | None]] = {}
    for movie_id, spec in (raw.get("starts") or {}).items():
        seconds = int(spec["seconds"] if isinstance(spec, dict) else spec)
        if not 0 <= seconds <= 600:
            raise ValueError(f"trailer start of movie {movie_id} must be 0-600 seconds")
        out[int(movie_id)] = (seconds, spec.get("key") if isinstance(spec, dict) else None)
    return out


def file_version(path: Path, *extra: Path) -> str:
    """``details-<sha256 prefix>`` of the file (and of ``extra`` files that change what is loaded)."""
    digest = hashlib.sha256(path.read_bytes())
    for other in extra:
        if other.is_file():
            digest.update(other.read_bytes())
    return f"details-{digest.hexdigest()[:16]}"


def _plain(value: Any) -> Any:
    """Parquet values -> JSON-able Python (numpy arrays to lists, NaN to None)."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _text(value: Any, max_len: int | None = None) -> str | None:
    value = _plain(value)
    if value is None:
        return None
    text = str(value).strip()
    return (text[:max_len] if max_len else text) or None


def _strings(value: Any) -> list[str]:
    return [str(v) for v in (_plain(value) or []) if v is not None and str(v).strip()]


def detail_records(
    frame: pd.DataFrame,
    titles: dict[int, tuple[str, int | None]],
    version: str,
    starts: dict[int, tuple[int, str | None]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``movie_details`` and ``movie_providers`` rows for the movies in ``titles`` (unique slugs)."""
    details: list[dict[str, Any]] = []
    providers: list[dict[str, Any]] = []
    slugs: set[str] = set()
    for r in frame.to_dict("records"):
        movie_id = int(r["movieId"])
        if movie_id not in titles:
            continue
        title, year = titles[movie_id]
        slug = slugify(title, year)
        if slug in slugs:
            slug = f"{slug[:180]}-{movie_id}"
        slugs.add(slug)
        candidates = _strings(r.get("trailer_candidates"))
        embeddable = _plain(r.get("trailer_embeddable"))
        tmdb_id = _plain(r.get("tmdbId"))
        details.append(
            {
                "movie_id": movie_id,
                "tmdb_id": int(tmdb_id) if tmdb_id is not None else None,
                "imdb_id": _text(r.get("imdb_id"), 16),
                "slug": slug,
                "overview": _text(r.get("overview")) or "",
                "intro": _text(r.get("intro")) or "",
                "director": _text(r.get("director")),
                "writers": _strings(r.get("writers"))[:6],
                "cast_members": [
                    {
                        "name": str(c.get("name")),
                        "character": c.get("character") or None,
                        "profile_path": c.get("profile_path") or None,
                    }
                    for c in (_plain(r.get("cast")) or [])[:MAX_CAST]
                    if isinstance(c, dict) and c.get("name")
                ],
                "certification": _text(r.get("certification"), 16),
                "us_release_date": _text(r.get("us_release_date"), 10),
                "language": _text(r.get("language"), 64),
                "keywords": _strings(r.get("keywords"))[:20],
                "poster_path": _text(r.get("poster_path")),
                "backdrop_path": _text(r.get("backdrop_path")),
                "tmdb_rating": _plain(r.get("tmdb_rating")),
                "tmdb_votes": _plain(r.get("tmdb_votes")),
                "adult": bool(_plain(r.get("adult")) or False),
                "trailer_candidates": candidates[:5],
                "trailer_key": _text(r.get("trailer_key"), 32),
                "trailer_embeddable": None if embeddable is None else bool(embeddable),
                "trailer_start_seconds": _start(starts or {}, movie_id, _text(r.get("trailer_key"), 32)),
                "details_version": version,
            }
        )
        lists = {kind: list(_plain(r.get(f"providers_{kind}")) or []) for kind in PROVIDER_KINDS}
        providers.append({"movie_id": movie_id, "region": "US", "providers": {k: v for k, v in lists.items() if v}})
    return details, providers


def _start(starts: dict[int, tuple[int, str | None]], movie_id: int, key: str | None) -> int:
    seconds, for_key = starts.get(movie_id, (0, None))
    return seconds if for_key in (None, key) else 0


def summarise(details: list[dict[str, Any]], providers: list[dict[str, Any]], version: str) -> dict[str, Any]:
    """Counts for logs."""
    return {
        "version": version,
        "n_details": len(details),
        "with_overview": sum(1 for d in details if d["overview"]),
        "with_poster": sum(1 for d in details if d["poster_path"]),
        "with_trailer": sum(1 for d in details if d["trailer_key"]),
        "trailers_embeddable": sum(1 for d in details if d["trailer_key"] and d["trailer_embeddable"] is True),
        "trailers_unchecked": sum(1 for d in details if d["trailer_key"] and d["trailer_embeddable"] is None),
        "with_streaming": sum(1 for p in providers if any(p["providers"].get(k) for k in ("flatrate", "free", "ads"))),
        "with_any_provider": sum(1 for p in providers if p["providers"]),
    }


async def load(database_url: str, path: Path, *, force: bool = False, dry_run: bool = False) -> dict[str, Any]:
    """Upsert details and providers (skipped when this file is already loaded)."""
    from sqlalchemy import case, func, select
    from sqlalchemy.dialects.postgresql import insert

    from app.v2.db.engine import make_engine, make_sessionmaker
    from app.v2.db.models import Movie, MovieDetails, MovieProviders

    version = file_version(path, STARTS_FILE)
    frame = pd.read_parquet(path)
    engine = make_engine(database_url, pool_size=1, max_overflow=0, statement_timeout_ms=600_000)
    sm = make_sessionmaker(engine)
    try:
        async with sm() as s:
            rows = (await s.execute(select(Movie.movie_id, Movie.title, Movie.year))).all()
            loaded = await s.scalar(
                select(func.count()).select_from(MovieDetails).where(MovieDetails.details_version == version)
            )
        titles = {int(m): (str(t), int(y) if y is not None else None) for m, t, y in rows}
        details, providers = detail_records(frame, titles, version, trailer_starts())
        summary = summarise(details, providers, version)
        if not titles:
            return {**summary, "status": "no movies (run scripts/load_catalog.py first)"}
        if dry_run:
            return {**summary, "status": "dry run"}
        if loaded and loaded >= len(details) and not force:
            return {**summary, "status": "already current"}
        async with sm() as s, s.begin():
            for start in range(0, len(details), BATCH):
                chunk = details[start : start + BATCH]
                stmt = insert(MovieDetails).values(chunk)
                cols: dict[str, Any] = {c: stmt.excluded[c] for c in chunk[0] if c != "movie_id"}
                # keep a runtime trailer answer when the file has none for the same key
                cols["trailer_embeddable"] = case(
                    (
                        (stmt.excluded.trailer_embeddable.is_(None))
                        & (MovieDetails.trailer_key == stmt.excluded.trailer_key),
                        MovieDetails.trailer_embeddable,
                    ),
                    else_=stmt.excluded.trailer_embeddable,
                )
                cols["updated_at"] = func.now()
                await s.execute(stmt.on_conflict_do_update(index_elements=[MovieDetails.movie_id], set_=cols))
            for start in range(0, len(providers), BATCH):
                pchunk = providers[start : start + BATCH]
                pstmt = insert(MovieProviders).values(pchunk)
                await s.execute(
                    pstmt.on_conflict_do_update(
                        index_elements=[MovieProviders.movie_id, MovieProviders.region],
                        set_={"providers": pstmt.excluded.providers, "refreshed_at": func.now()},
                    )
                )
        return {**summary, "status": "loaded"}
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", default=str(DEFAULT_FILE), help="movie_details.parquet")
    parser.add_argument("--force", action="store_true", help="upsert even when this file is already loaded")
    parser.add_argument("--dry-run", action="store_true", help="read and summarise, write nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    path = Path(args.file)
    if not path.is_file():
        print(json.dumps({"status": "missing", "file": str(path)}))
        return 1
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("DATABASE_URL is not set", file=sys.stderr)
        return 2
    print(json.dumps(asyncio.run(load(url, path, force=args.force, dry_run=args.dry_run)), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
