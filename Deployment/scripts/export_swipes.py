"""Daily export of app feedback (swipes and seen answers) as a versioned, anonymised ratings dataset.

The recsys training (``Recsys-Pipeline``, ``recsys-train.yml``) learns from MovieLens-style ratings. This job turns
every stored app swipe into one rating row in that format, so the same data prep, training and promotion gates use
it once there is enough of it:

=====================  ======  =================================================================
app signal             rating  recsys label (like >= 4.0, dislike <= 2.5)
=====================  ======  =================================================================
super like (love)      5.0     like
like                   4.5     like
seen: "Loved it"       4.5     like
pass (skip)            1.0     dislike
seen: "Not for me"     1.0     dislike
=====================  ======  =================================================================

User ids are anonymised: ``APP_USER_OFFSET + sha256(salt:uid) mod 10^9`` (a stable integer that can never collide
with a MovieLens id, which stay below 200,000). Test accounts (``smoke-`` / ``loadtest-`` uids) are left out.

**Guest swipes** (``--guest-days N``) come from the API's swipe log lines (``event="swipe"``, ``guest: true``),
which carry no user id and no IP, only the browser's random session id. Each guest session becomes one anonymous
user, ``GUEST_USER_OFFSET + sha256(salt:guest:session) mod 10^8`` (its own id range, still within int32), and
simulation traffic is left out. ``app_ratings.csv`` keeps its four columns (the recsys training appends it to the
MovieLens ratings); ``app_ratings_flags.csv`` adds the ``guest`` flag per row and the manifest counts guests.
Output: ``app_ratings.csv`` (userId, movieId, rating, timestamp) and ``manifest.json`` (counts, sha256) written to
``--out`` and, with ``--upload``, to ``gs://vibespace-model-registry-nsk/feedback/app_swipes/`` (an object-versioned
bucket: every daily export is kept) plus a dated copy under ``daily/``.

    DATABASE_URL=... python scripts/export_swipes.py --out build/feedback [--upload]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

APP_USER_OFFSET = 1_000_000_000
GUEST_USER_OFFSET = 2_000_000_000
TEST_PREFIXES = ("smoke-", "loadtest-")
RATINGS = {"love": 5.0, "like": 4.5, "skip": 1.0}
SEEN_RATINGS = {"loved": 4.5, "not_for_me": 1.0}
DESTINATION = "gs://vibespace-model-registry-nsk/feedback/app_swipes"
COLUMNS = ["userId", "movieId", "rating", "timestamp"]


def app_user_id(uid: str, salt: str | None = None) -> int:
    """Stable anonymous integer id of a Firebase uid (fits recsys' int32 user ids)."""
    salt = os.environ.get("VIBESPACE_LOG_SALT", "vibespace") if salt is None else salt
    digest = hashlib.sha256(f"{salt}:{uid}".encode()).hexdigest()
    return APP_USER_OFFSET + int(digest[:15], 16) % 1_000_000_000


def guest_user_id(session_id: str, salt: str | None = None) -> int:
    """Stable anonymous integer id of one guest session (its own range above signed-in users)."""
    salt = os.environ.get("VIBESPACE_LOG_SALT", "vibespace") if salt is None else salt
    digest = hashlib.sha256(f"{salt}:guest:{session_id}".encode()).hexdigest()
    return GUEST_USER_OFFSET + int(digest[:15], 16) % 100_000_000


def guest_swipes(events: Sequence[dict[str, Any]]) -> list[tuple[str, int, str, datetime]]:
    """``(guest:<session>, movie_id, action, at)`` from swipe log lines of guests (simulation traffic left out)."""
    out: list[tuple[str, int, str, datetime]] = []
    for e in events:
        if e.get("event") != "swipe" or e.get("guest") is not True or e.get("simulation") or e.get("replayed"):
            continue
        if e.get("action") not in RATINGS or not e.get("session_id") or e.get("movie_id") is None or not e.get("time"):
            continue
        at = pd.Timestamp(e["time"])
        at = at.tz_localize("UTC") if at.tzinfo is None else at.tz_convert("UTC")
        out.append((f"guest:{e['session_id']}", int(e["movie_id"]), str(e["action"]), at.to_pydatetime()))
    return out


def to_ratings(
    swipes: Sequence[tuple[str, int, str, datetime]], seen: Sequence[tuple[str, int, str | None, datetime]]
) -> pd.DataFrame:
    """Rating rows from ``(uid, movie_id, action, at)`` swipes and ``(uid, movie_id, rating, at)`` seen answers.

    A movie swiped more than once by a user (several sessions) keeps its latest signal; seen answers win over swipes.
    """
    rows: dict[tuple[int, int], tuple[float, int]] = {}
    for uid, movie_id, action, at in sorted(swipes, key=lambda r: r[3]):
        if uid.startswith(TEST_PREFIXES) or action not in RATINGS:
            continue
        uid_int = guest_user_id(uid.removeprefix("guest:")) if uid.startswith("guest:") else app_user_id(uid)
        rows[(uid_int, int(movie_id))] = (RATINGS[action], int(at.timestamp()))
    for uid, movie_id, rating, at in seen:
        if uid.startswith(TEST_PREFIXES) or rating not in SEEN_RATINGS:
            continue
        rows[(app_user_id(uid), int(movie_id))] = (SEEN_RATINGS[str(rating)], int(at.timestamp()))
    frame = pd.DataFrame([(u, m, r, t) for (u, m), (r, t) in rows.items()], columns=COLUMNS).sort_values(
        ["userId", "timestamp", "movieId"], kind="stable", ignore_index=True
    )
    return frame.astype({"userId": "int64", "movieId": "int64", "rating": "float32", "timestamp": "int64"})


def count_swipes(swipes: Sequence[tuple[str, int, str, datetime]]) -> int:
    """Swipes by real users (what the training gate counts)."""
    return sum(1 for uid, _, action, _ in swipes if not uid.startswith(TEST_PREFIXES) and action in RATINGS)


def write(frame: pd.DataFrame, out: Path, exported_at: datetime, n_swipes: int = 0) -> dict[str, Any]:
    """``app_ratings.csv`` + ``manifest.json`` in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "app_ratings.csv"
    frame.to_csv(csv, index=False)
    guest = frame["userId"] >= GUEST_USER_OFFSET
    frame.assign(guest=guest).to_csv(out / "app_ratings_flags.csv", index=False)
    manifest = {
        "exported_at": exported_at.isoformat(timespec="seconds"),
        "n_swipes": n_swipes,
        "n_ratings": len(frame),
        "n_users": int(frame["userId"].nunique()) if len(frame) else 0,
        "n_likes": int((frame["rating"] >= 4.0).sum()),
        "n_dislikes": int((frame["rating"] <= 2.5).sum()),
        "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        "columns": COLUMNS,
        "rating_map": {
            **{f"swipe:{k}": v for k, v in RATINGS.items()},
            **{f"seen:{k}": v for k, v in SEEN_RATINGS.items()},
        },
        "user_id_offset": APP_USER_OFFSET,
        "guest_user_id_offset": GUEST_USER_OFFSET,
        "n_guest_ratings": int(guest.sum()),
        "n_guest_sessions": int(frame.loc[guest, "userId"].nunique()) if len(frame) else 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def upload(out: Path, exported_at: datetime, destination: str = DESTINATION) -> None:
    """Latest copy (object-versioned) and a dated copy."""
    day = exported_at.strftime("%Y-%m-%d")
    for name in ("app_ratings.csv", "app_ratings_flags.csv", "manifest.json"):
        for target in (f"{destination}/{name}", f"{destination}/daily/{day}/{name}"):
            cmd = [shutil.which("gcloud") or "gcloud", "storage", "cp", "--quiet", str(out / name), target]
            subprocess.run(cmd, check=True)  # noqa: S603 - fixed command, no shell


async def read(
    database_url: str,
) -> tuple[list[tuple[str, int, str, datetime]], list[tuple[str, int, str | None, datetime]]]:
    """Every swipe and seen answer with the user's Firebase uid."""
    from sqlalchemy import select, text

    from app.v2.db.engine import make_engine, make_sessionmaker
    from app.v2.db.models import SeenRating, Swipe, User

    engine = make_engine(database_url, pool_size=1, max_overflow=0, statement_timeout_ms=600_000)
    sm = make_sessionmaker(engine)
    try:
        async with sm() as s:
            swipes = (
                await s.execute(
                    select(User.firebase_uid, Swipe.movie_id, Swipe.action, Swipe.created_at).join(
                        User, User.id == Swipe.user_id
                    )
                )
            ).all()
            has_seen = (await s.execute(text("SELECT to_regclass('seen_ratings') IS NOT NULL"))).scalar_one()
            seen = (  # the app tables arrive with migration 0002; before it there are no seen answers
                (
                    await s.execute(
                        select(User.firebase_uid, SeenRating.movie_id, SeenRating.rating, SeenRating.created_at).join(
                            User, User.id == SeenRating.user_id
                        )
                    )
                ).all()
                if has_seen
                else []
            )
        return (
            [(str(u), int(m), str(getattr(a, "value", a)), t) for u, m, a, t in swipes],
            [(str(u), int(m), None if r is None else str(getattr(r, "value", r)), t) for u, m, r, t in seen],
        )
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("build/feedback"))
    parser.add_argument("--upload", action="store_true", help=f"copy to {DESTINATION}")
    parser.add_argument("--guest-days", type=int, default=0, help="add guest swipes from the last N days of logs")
    parser.add_argument("--guest-service", default="vibespace-api", help="Cloud Run service whose logs to read")
    parser.add_argument("--guest-events", type=Path, default=None, help="guest swipe lines from a JSONL file instead")
    parser.add_argument("--guest-limit", type=int, default=50_000)
    args = parser.parse_args(argv)
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("DATABASE_URL is not set", file=sys.stderr)
        return 2
    swipes, seen = asyncio.run(read(url))
    exported_at = datetime.now(UTC)
    if args.guest_events is not None or args.guest_days > 0:
        from monitoring.recsys_quality import fetch_events, read_jsonl

        events = (
            read_jsonl(args.guest_events)
            if args.guest_events is not None
            else fetch_events(args.guest_service, exported_at - timedelta(days=args.guest_days), args.guest_limit)
        )
        swipes = [*swipes, *guest_swipes(events)]
    manifest = write(to_ratings(swipes, seen), args.out, exported_at, count_swipes(swipes))
    if args.upload:
        upload(args.out, exported_at)
    keys = ("exported_at", "n_swipes", "n_ratings", "n_users", "n_guest_ratings")
    print(json.dumps({k: manifest[k] for k in keys}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
