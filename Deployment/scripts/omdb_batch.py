"""Daily OMDb batch: IMDb ratings for the most popular movies that have none yet (``omdb_ratings``).

The OMDb free tier allows about 1,000 requests a day. Two daily runs share it (``refresh-providers.yml`` at 06:15
UTC and ``omdb-fill.yml`` at 18:40 UTC, ``--limit 450`` each); the other ~100 are left for the API's lazy lookups.
Each run asks for at most ``--limit`` (default 950) IMDb ids: deck movies without a cached answer, most popular
first, then answers older than ``--max-age-days`` (default 30). Everything else is filled lazily by the API on the
first details request (and cached). The run stops early, without failing, when OMDb says the daily limit is
reached; network errors are not cached.

    DATABASE_URL=... OMDB_API_KEY=... python scripts/omdb_batch.py [--limit N] [--dry-run]

The output also reports ``coverage``: eligible movies (deck movies with an IMDb id), how many have an answer, a
fresh answer and a rating, ``days_to_full`` (until every movie has an answer) and ``refresh_cycle_days`` (one
full re-ask pass) at ``--daily-budget`` requests a day (default 900, both runs together).

Run daily through ``deploy/with_db.sh`` (Cloud SQL Auth Proxy).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.external import OMDB_URL, OmdbAnswer, parse_omdb  # noqa: E402

LOGGER = logging.getLogger("vibespace.omdb_batch")


class LimitReachedError(Exception):
    """OMDb answered that today's request limit is used up."""


async def ask(http: httpx.AsyncClient, api_key: str, imdb_id: str) -> OmdbAnswer:
    """One OMDb lookup (raises :class:`LimitReachedError` on the daily-limit answer)."""
    try:
        resp = await http.get(OMDB_URL, params={"i": imdb_id, "apikey": api_key}, timeout=10.0)
    except httpx.HTTPError:
        return OmdbAnswer(None, None, "error")
    if resp.status_code == 401 and "limit" in resp.text.lower():
        raise LimitReachedError
    if resp.status_code != 200:
        return OmdbAnswer(None, None, "error")
    try:
        payload = resp.json()
    except ValueError:
        return OmdbAnswer(None, None, "error")
    if "limit" in str(payload.get("Error", "")).lower():
        raise LimitReachedError
    return parse_omdb(payload)


async def fetch_all(
    http: httpx.AsyncClient, api_key: str, imdb_ids: Sequence[str], rate: float = 4.0
) -> tuple[dict[str, OmdbAnswer], bool]:
    """Answers by IMDb id (sequential, ``rate`` per second); True when the daily limit stopped the run."""
    answers: dict[str, OmdbAnswer] = {}
    for imdb_id in imdb_ids:
        try:
            answers[imdb_id] = await ask(http, api_key, imdb_id)
        except LimitReachedError:
            return answers, True
        await asyncio.sleep(1.0 / rate)
    return answers, False


def coverage_summary(
    eligible: int, answered: int, with_rating: int, daily_budget: int, fresh: int | None = None
) -> dict[str, Any]:
    """Coverage of the eligible movies and the days left to answer the rest at ``daily_budget`` requests a day.

    ``answered`` counts movies OMDb has answered at least once (rating or "not found"); ``fresh`` those answered
    within ``--max-age-days``. Missing movies are asked first, so ``days_to_full`` is the time until every movie
    has an answer; after that the runs re-ask the oldest answers, one full pass every ``refresh_cycle_days``.
    """
    missing = max(eligible - answered, 0)
    per_day = daily_budget if daily_budget > 0 else None
    return {
        "eligible": eligible,
        "answered": answered,
        "fresh": answered if fresh is None else fresh,
        "with_rating": with_rating,
        "missing": missing,
        "answered_pct": round(100 * answered / eligible, 1) if eligible else 100.0,
        "rating_pct": round(100 * with_rating / eligible, 1) if eligible else 0.0,
        "daily_budget": daily_budget,
        "days_to_full": math.ceil(missing / per_day) if per_day else None,
        "refresh_cycle_days": math.ceil(eligible / per_day) if per_day else None,
    }


async def run(
    database_url: str,
    api_key: str,
    *,
    limit: int,
    max_age_days: int,
    dry_run: bool,
    transport: httpx.AsyncBaseTransport | None = None,
    rate: float = 4.0,
    daily_budget: int = 900,
) -> dict[str, Any]:
    """Pick the ids, ask OMDb, store the answers that are not errors, then measure the coverage."""
    from sqlalchemy import func, or_, select
    from sqlalchemy.dialects.postgresql import insert

    from app.v2.db.engine import make_engine, make_sessionmaker
    from app.v2.db.models import Movie, MovieDetails, OmdbRating

    engine = make_engine(database_url, pool_size=1, max_overflow=0)
    sm = make_sessionmaker(engine)
    stale = datetime.now(UTC) - timedelta(days=max_age_days)
    eligible = (
        MovieDetails.imdb_id.is_not(None),
        MovieDetails.poster_path.is_not(None),
        MovieDetails.adult.is_(False),
    )
    try:
        stmt = (
            select(MovieDetails.imdb_id)
            .join(Movie, Movie.movie_id == MovieDetails.movie_id)
            .outerjoin(OmdbRating, OmdbRating.imdb_id == MovieDetails.imdb_id)
            .where(*eligible, or_(OmdbRating.imdb_id.is_(None), OmdbRating.fetched_at < stale))
            .order_by(OmdbRating.imdb_id.is_not(None), func.coalesce(Movie.popularity, 0).desc())
            .limit(limit)
        )
        async with sm() as s:
            ids = [str(i) for i in (await s.scalars(stmt)).all()]
        async with httpx.AsyncClient(headers={"User-Agent": "VibeSpace/2.0"}, transport=transport) as http:
            answers, limited = await fetch_all(http, api_key, ids, rate)
        keep = [
            {"imdb_id": i, "imdb_rating": a.rating, "imdb_votes": a.votes, "status": a.status}
            for i, a in answers.items()
            if a.status in ("ok", "not_found")
        ]
        if keep and not dry_run:
            async with sm() as s, s.begin():
                ins = insert(OmdbRating).values(keep)
                await s.execute(
                    ins.on_conflict_do_update(
                        index_elements=[OmdbRating.imdb_id],
                        set_={
                            "imdb_rating": ins.excluded.imdb_rating,
                            "imdb_votes": ins.excluded.imdb_votes,
                            "status": ins.excluded.status,
                            "fetched_at": func.now(),
                        },
                    )
                )
        answered = func.count(func.distinct(OmdbRating.imdb_id))
        cov_stmt = (
            select(
                func.count(func.distinct(MovieDetails.imdb_id)),
                answered,
                answered.filter(OmdbRating.imdb_rating.is_not(None)),
                answered.filter(OmdbRating.fetched_at >= stale),
            )
            .select_from(MovieDetails)
            .join(Movie, Movie.movie_id == MovieDetails.movie_id)
            .outerjoin(OmdbRating, OmdbRating.imdb_id == MovieDetails.imdb_id)
            .where(*eligible)
        )
        async with sm() as s:
            n_eligible, n_answered, n_rated, n_fresh = (await s.execute(cov_stmt)).one()
        return {
            "picked": len(ids),
            "asked": len(answers),
            "stored": 0 if dry_run else len(keep),
            "with_rating": sum(1 for a in answers.values() if a.rating is not None),
            "errors": sum(1 for a in answers.values() if a.status == "error"),
            "daily_limit_reached": limited,
            "status": "dry run" if dry_run else "ok",
            "coverage": coverage_summary(int(n_eligible), int(n_answered), int(n_rated), daily_budget, int(n_fresh)),
        }
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=950, help="OMDb requests this run (free tier: 1,000 a day)")
    parser.add_argument("--max-age-days", type=int, default=30, help="re-ask answers older than this")
    parser.add_argument("--dry-run", action="store_true", help="ask OMDb, store nothing")
    parser.add_argument(
        "--daily-budget", type=int, default=900, help="requests a day across all runs, for the days_to_full estimate"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    url, key = os.environ.get("DATABASE_URL"), os.environ.get("OMDB_API_KEY")
    if not url or not key:
        print("DATABASE_URL and OMDB_API_KEY must be set", file=sys.stderr)
        return 2
    out = asyncio.run(
        run(
            url,
            key,
            limit=args.limit,
            max_age_days=args.max_age_days,
            dry_run=args.dry_run,
            daily_budget=args.daily_budget,
        )
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
