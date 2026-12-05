"""Daily refresh of US streaming providers (``movie_providers``) from TMDB ``/movie/{id}/watch/providers``.

Streaming availability changes every day, so the app's "where to watch" must not wait for the next catalog
enrichment. This job asks TMDB (data by JustWatch) for the US providers of every movie the deck can show (it has a
details row, a poster and an overview, and is not adult), most popular first, at most ``--rate`` requests per second
(default 35, TMDB allows about 40), and upserts only rows that changed. A failed request leaves the stored row as it
is; the run fails only when most requests fail. The API notices the change at its next details-version check.

    DATABASE_URL=... TMDB_API_KEY=... python scripts/refresh_providers.py [--limit N] [--rate R] [--dry-run]

Run daily by ``.github/workflows/refresh-providers.yml`` through ``deploy/with_db.sh`` (Cloud SQL Auth Proxy).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LOGGER = logging.getLogger("vibespace.refresh_providers")
TMDB_URL = "https://api.themoviedb.org/3"
KINDS = ("flatrate", "free", "ads", "rent", "buy")
BATCH = 500


def provider_lists(payload: dict[str, Any], region: str = "US") -> dict[str, list[dict[str, Any]]]:
    """TMDB watch/providers answer -> ``{kind: [{provider_id, provider_name, logo_path, display_priority}]}``."""
    us = (payload.get("results") or {}).get(region) or {}
    out: dict[str, list[dict[str, Any]]] = {}
    for kind in KINDS:
        rows = [
            {
                "provider_id": int(p["provider_id"]),
                "provider_name": str(p.get("provider_name") or ""),
                "logo_path": p.get("logo_path"),
                "display_priority": int(p.get("display_priority") or 999),
            }
            for p in us.get(kind) or []
            if p.get("provider_id") is not None
        ]
        if rows:
            out[kind] = rows
    return out


class RateLimiter:
    """At most ``rate`` starts per second (shared by all workers)."""

    def __init__(self, rate: float) -> None:
        self.interval = 1.0 / max(rate, 0.1)
        self._next = time.monotonic()
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


@dataclass
class TmdbProviders:
    """TMDB watch/providers by TMDB id (v3 key as ``api_key``, v4 token as a bearer header)."""

    api_key: str
    http: httpx.AsyncClient
    limiter: RateLimiter
    retries: int = 3
    calls: int = 0

    def _auth(self) -> tuple[dict[str, str], dict[str, str]]:
        if self.api_key.startswith("eyJ") and self.api_key.count(".") == 2:
            return {"Authorization": f"Bearer {self.api_key}"}, {}
        return {}, {"api_key": self.api_key}

    async def get(self, tmdb_id: int) -> dict[str, list[dict[str, Any]]] | None:
        """Provider lists, ``{}`` when TMDB has none, None when the request failed."""
        headers, params = self._auth()
        for attempt in range(self.retries):
            await self.limiter.wait()
            self.calls += 1
            try:
                resp = await self.http.get(
                    f"{TMDB_URL}/movie/{int(tmdb_id)}/watch/providers", headers=headers, params=params, timeout=10.0
                )
            except httpx.HTTPError:
                await asyncio.sleep(0.5 * (attempt + 1))
                continue
            if resp.status_code == 404:
                return {}
            if resp.status_code == 429 or resp.status_code >= 500:
                await asyncio.sleep(float(resp.headers.get("Retry-After") or 1.0 * (attempt + 1)))
                continue
            if resp.status_code != 200:
                return None
            try:
                return provider_lists(resp.json())
            except ValueError:
                return None
        return None


@dataclass
class Result:
    """What a run did."""

    checked: int = 0
    changed: int = 0
    failed: int = 0
    unchanged: int = 0
    changes: dict[int, dict[str, Any]] = field(default_factory=dict, repr=False)

    def summary(self) -> dict[str, Any]:
        return {"checked": self.checked, "changed": self.changed, "unchanged": self.unchanged, "failed": self.failed}


async def refresh(movies: Sequence[tuple[int, int, dict[str, Any]]], client: Any, workers: int = 12) -> Result:
    """Fetch each ``(movie_id, tmdb_id, stored providers)`` and collect the rows that changed."""
    result = Result()
    queue: asyncio.Queue[tuple[int, int, dict[str, Any]]] = asyncio.Queue()
    for item in movies:
        queue.put_nowait(item)

    async def worker() -> None:
        while True:
            try:
                movie_id, tmdb_id, stored = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            fresh = await client.get(tmdb_id)
            result.checked += 1
            if fresh is None:
                result.failed += 1
            elif fresh != (stored or {}):
                result.changed += 1
                result.changes[movie_id] = fresh
            else:
                result.unchanged += 1
            if result.checked % 2000 == 0:
                LOGGER.info("providers: %d/%d checked, %d changed", result.checked, len(movies), result.changed)

    await asyncio.gather(*(worker() for _ in range(max(1, workers))))
    return result


async def run(
    database_url: str,
    api_key: str,
    *,
    limit: int | None,
    rate: float,
    dry_run: bool,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Read the deck movies, refresh, write the changes."""
    from sqlalchemy import func, select
    from sqlalchemy.dialects.postgresql import insert

    from app.v2.db.engine import make_engine, make_sessionmaker
    from app.v2.db.models import Movie, MovieDetails, MovieProviders

    engine = make_engine(database_url, pool_size=1, max_overflow=0, statement_timeout_ms=600_000)
    sm = make_sessionmaker(engine)
    try:
        stmt = (
            select(MovieDetails.movie_id, MovieDetails.tmdb_id, MovieProviders.providers)
            .join(Movie, Movie.movie_id == MovieDetails.movie_id)
            .outerjoin(
                MovieProviders, (MovieProviders.movie_id == MovieDetails.movie_id) & (MovieProviders.region == "US")
            )
            .where(
                MovieDetails.tmdb_id.is_not(None),
                MovieDetails.poster_path.is_not(None),
                MovieDetails.overview != "",
                MovieDetails.adult.is_(False),
            )
            .order_by(func.coalesce(Movie.popularity, 0).desc())
        )
        if limit:
            stmt = stmt.limit(limit)
        async with sm() as s:
            movies = [(int(m), int(t), dict(p or {})) for m, t, p in (await s.execute(stmt)).all()]
        started = time.monotonic()
        async with httpx.AsyncClient(headers={"User-Agent": "VibeSpace/2.0"}, transport=transport) as http:
            client = TmdbProviders(api_key, http, RateLimiter(rate))
            result = await refresh(movies, client)
        if result.changes and not dry_run:
            rows = [{"movie_id": m, "region": "US", "providers": p} for m, p in result.changes.items()]
            async with sm() as s, s.begin():
                for start in range(0, len(rows), BATCH):
                    chunk = rows[start : start + BATCH]
                    ins = insert(MovieProviders).values(chunk)
                    await s.execute(
                        ins.on_conflict_do_update(
                            index_elements=[MovieProviders.movie_id, MovieProviders.region],
                            set_={"providers": ins.excluded.providers, "refreshed_at": func.now()},
                        )
                    )
        status = "dry run" if dry_run else "ok"
        if result.checked and result.failed > result.checked / 2:
            status = "failed: most TMDB requests failed"
        return {
            **result.summary(),
            "movies": len(movies),
            "seconds": round(time.monotonic() - started, 1),
            "status": status,
        }
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="only the N most popular deck movies")
    parser.add_argument("--rate", type=float, default=float(os.environ.get("TMDB_RATE_LIMIT", "35")))
    parser.add_argument("--dry-run", action="store_true", help="fetch and count, write nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    url, key = os.environ.get("DATABASE_URL"), os.environ.get("TMDB_API_KEY")
    if not url or not key:
        print("DATABASE_URL and TMDB_API_KEY must be set", file=sys.stderr)
        return 2
    out = asyncio.run(run(url, key, limit=args.limit, rate=min(args.rate, 40.0), dry_run=args.dry_run))
    print(json.dumps(out, indent=2))
    return 0 if out["status"] in ("ok", "dry run") else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
