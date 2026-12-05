"""One-off cleanup: drop the unused Cloud SQL table ``catalog_movies`` (not run automatically).

``catalog_movies`` (13,666 rows, its pgvector HNSW index) was an early Part 5 load. API v2 and the app read ``movies``
(``scripts/load_catalog.py``); nothing reads ``catalog_movies``, no foreign key points to it and no migration owns it.
This script is never called by a deployment. Run it by hand once the team agrees:

    # through the Cloud SQL Auth Proxy, with the database URL from Secret Manager (never printed)
    DATABASE_URL=postgresql+asyncpg://... python scripts/drop_catalog_movies.py            # report only
    DATABASE_URL=postgresql+asyncpg://... python scripts/drop_catalog_movies.py --confirm  # drop it

Without ``--confirm`` it only reports the row count, indexes and anything that depends on the table. It refuses to
drop when a view or foreign key still depends on it, or when the table is one the migrations manage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

TABLE = "catalog_movies"
MANAGED = {
    "movies",
    "catalog_versions",
    "users",
    "profiles",
    "sessions",
    "swipes",
    "rooms",
    "room_members",
    "room_swipes",
    "movie_details",
    "movie_providers",
    "omdb_ratings",
    "user_settings",
    "saved_movies",
    "matches",
    "seen_ratings",
    "shares",
    "alembic_version",
}


async def inspect(conn: Any) -> dict[str, Any]:
    """What exists and what depends on the table."""
    exists = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", f"public.{TABLE}")
    if not exists:
        return {"table": TABLE, "exists": False}
    rows = await conn.fetchval(f'SELECT count(*) FROM public."{TABLE}"')  # noqa: S608 - TABLE is a constant
    indexes = [
        r["indexname"]
        for r in await conn.fetch(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 'public' AND tablename = $1", TABLE
        )
    ]
    views = [
        r["v"]
        for r in await conn.fetch(
            """SELECT DISTINCT c.relname AS v FROM pg_depend d
           JOIN pg_rewrite w ON w.oid = d.objid JOIN pg_class c ON c.oid = w.ev_class
           WHERE d.refobjid = $1::regclass AND c.relname <> $2""",
            f"public.{TABLE}",
            TABLE,
        )
    ]
    fks = [
        r["conname"]
        for r in await conn.fetch(
            "SELECT conname FROM pg_constraint WHERE contype = 'f' AND confrelid = $1::regclass", f"public.{TABLE}"
        )
    ]
    return {
        "table": TABLE,
        "exists": True,
        "rows": int(rows),
        "indexes": indexes,
        "dependent_views": views,
        "referencing_foreign_keys": fks,
    }


def blockers(report: dict[str, Any]) -> list[str]:
    """Reasons not to drop."""
    out = []
    if TABLE in MANAGED:  # pragma: no cover - a guard against editing TABLE by mistake
        out.append(f"{TABLE} is managed by the migrations")
    if report.get("dependent_views"):
        out.append(f"views depend on it: {report['dependent_views']}")
    if report.get("referencing_foreign_keys"):
        out.append(f"foreign keys reference it: {report['referencing_foreign_keys']}")
    return out


async def run(database_url: str, confirm: bool) -> dict[str, Any]:
    """Report, and drop with ``confirm``."""
    import asyncpg

    url = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    conn = await asyncpg.connect(url)
    try:
        report = await inspect(conn)
        if not report["exists"]:
            return {**report, "status": "nothing to do"}
        problems = blockers(report)
        if problems:
            return {**report, "status": "refused", "reasons": problems}
        if not confirm:
            return {**report, "status": "report only (pass --confirm to drop)"}
        async with conn.transaction():
            await conn.execute(f'DROP TABLE public."{TABLE}"')
        return {**report, "status": "dropped"}
    finally:
        await conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--confirm", action="store_true", help="really drop the table")
    args = parser.parse_args(argv)
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("DATABASE_URL is not set", file=sys.stderr)
        return 2
    result = asyncio.run(run(url, args.confirm))
    print(json.dumps(result, indent=2))
    return 1 if result["status"] == "refused" else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
