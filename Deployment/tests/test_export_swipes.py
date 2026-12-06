"""App feedback export: rating map, anonymisation, manifest, upload targets (offline)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from scripts import export_swipes as ex

T0 = datetime(2026, 12, 1, 20, 0, tzinfo=UTC)


def at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def test_app_user_id_is_stable_anonymous_and_out_of_movielens_range() -> None:
    a = ex.app_user_id("uid-a", salt="s")
    assert a == ex.app_user_id("uid-a", salt="s") != ex.app_user_id("uid-b", salt="s")
    assert a != ex.app_user_id("uid-a", salt="other")
    assert ex.APP_USER_OFFSET <= a < ex.APP_USER_OFFSET + 1_000_000_000 < 2**31
    assert "uid-a" not in str(a)


def test_to_ratings_maps_actions_and_keeps_the_latest_signal() -> None:
    swipes = [
        ("u1", 10, "like", at(1)),
        ("u1", 11, "love", at(2)),
        ("u1", 12, "skip", at(3)),
        ("u1", 10, "skip", at(5)),  # a later session: the latest swipe wins
        ("u1", 13, "like", at(4)),
        ("smoke-1", 10, "like", at(1)),
        ("loadtest-7", 11, "love", at(1)),
        ("u2", 10, "bogus", at(1)),
    ]
    seen = [("u1", 13, "not_for_me", at(0)), ("u2", 14, "loved", at(9)), ("u2", 15, None, at(9))]
    frame = ex.to_ratings(swipes, seen)
    assert list(frame.columns) == ex.COLUMNS
    u1, u2 = ex.app_user_id("u1"), ex.app_user_id("u2")
    got = {(int(r.userId), int(r.movieId)): float(r.rating) for r in frame.itertuples()}
    assert got == {(u1, 10): 1.0, (u1, 11): 5.0, (u1, 12): 1.0, (u1, 13): 1.0, (u2, 14): 4.5}
    assert ex.count_swipes(swipes) == 5
    assert frame["timestamp"].iloc[0] > 0


def test_write_and_manifest(tmp_path: Path) -> None:
    frame = ex.to_ratings([("u1", 1, "like", at(1)), ("u2", 2, "skip", at(2))], [])
    manifest = ex.write(frame, tmp_path, T0, n_swipes=2)
    assert manifest["n_ratings"] == 2 and manifest["n_users"] == 2 and manifest["n_swipes"] == 2
    assert manifest["n_likes"] == 1 and manifest["n_dislikes"] == 1
    assert json.loads((tmp_path / "manifest.json").read_text())["sha256"] == manifest["sha256"]
    assert (tmp_path / "app_ratings.csv").read_text().splitlines()[0] == "userId,movieId,rating,timestamp"
    empty = ex.write(ex.to_ratings([], []), tmp_path / "e", T0)
    assert empty["n_ratings"] == 0 and empty["n_users"] == 0


def test_upload_writes_latest_and_dated_copies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(ex.subprocess, "run", lambda cmd, **_: calls.append(cmd))
    ex.upload(tmp_path, T0, "gs://bucket/feedback")
    targets = [c[-1] for c in calls]
    assert targets == [
        "gs://bucket/feedback/app_ratings.csv",
        "gs://bucket/feedback/daily/2026-12-01/app_ratings.csv",
        "gs://bucket/feedback/app_ratings_flags.csv",
        "gs://bucket/feedback/daily/2026-12-01/app_ratings_flags.csv",
        "gs://bucket/feedback/manifest.json",
        "gs://bucket/feedback/daily/2026-12-01/manifest.json",
    ]


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert ex.main([]) == 2
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://x/y")

    async def fake_read(url: str) -> tuple[list[Any], list[Any]]:
        return [("u1", 1, "love", T0)], []

    uploaded: list[Path] = []
    monkeypatch.setattr(ex, "read", fake_read)
    monkeypatch.setattr(ex, "upload", lambda out, when: uploaded.append(out))
    assert ex.main(["--out", str(tmp_path), "--upload"]) == 0
    assert uploaded == [tmp_path] and json.loads(capsys.readouterr().out)["n_swipes"] == 1


GUEST_LINES = [
    {
        "event": "swipe",
        "guest": True,
        "session_id": "s1",
        "movie_id": 5,
        "action": "love",
        "time": "2026-12-01T10:00:00Z",
    },
    {
        "event": "swipe",
        "guest": True,
        "session_id": "s1",
        "movie_id": 6,
        "action": "skip",
        "time": "2026-12-01T10:01:00",
    },
    {
        "event": "swipe",
        "guest": True,
        "session_id": "s2",
        "movie_id": 5,
        "action": "seen",
        "time": "2026-12-01T10:02:00Z",
    },
    {
        "event": "swipe",
        "guest": True,
        "session_id": "s3",
        "movie_id": 7,
        "action": "like",
        "time": "2026-12-01T10:03:00Z",
        "simulation": "smoke",
    },
    {
        "event": "swipe",
        "guest": False,
        "user": "h",
        "session_id": "s4",
        "movie_id": 8,
        "action": "like",
        "time": "2026-12-01T10:04:00Z",
    },
    {"event": "request", "guest": True},
]


def test_guest_swipes_are_anonymous_sessions_with_their_own_id_range(tmp_path: Path) -> None:
    rows = ex.guest_swipes(GUEST_LINES)
    assert [(u, m, a) for u, m, a, _ in rows] == [("guest:s1", 5, "love"), ("guest:s1", 6, "skip")]
    assert ex.guest_user_id("s1") == ex.guest_user_id("s1") != ex.guest_user_id("s2")
    assert ex.GUEST_USER_OFFSET <= ex.guest_user_id("s1") < 2**31
    frame = ex.to_ratings([("u1", 1, "like", at(1)), *rows], [])
    manifest = ex.write(frame, tmp_path, T0, n_swipes=3)
    assert manifest["n_guest_ratings"] == 2 and manifest["n_guest_sessions"] == 1 and manifest["n_users"] == 2
    assert (tmp_path / "app_ratings.csv").read_text().splitlines()[0] == "userId,movieId,rating,timestamp"
    flags = (tmp_path / "app_ratings_flags.csv").read_text().splitlines()
    assert flags[0] == "userId,movieId,rating,timestamp,guest" and sum(x.endswith(",True") for x in flags) == 2


def test_main_adds_guest_swipes_from_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://x/y")

    async def fake_read(url: str) -> tuple[list[Any], list[Any]]:
        return [("u1", 1, "love", T0)], []

    monkeypatch.setattr(ex, "read", fake_read)
    events = tmp_path / "guest.jsonl"
    events.write_text("\n".join(json.dumps(e) for e in GUEST_LINES))
    assert ex.main(["--out", str(tmp_path / "o"), "--guest-events", str(events)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_swipes"] == 3 and out["n_guest_ratings"] == 2
    import monitoring.recsys_quality as rq

    seen: list[str] = []
    monkeypatch.setattr(rq, "fetch_events", lambda service, since, limit: seen.append(service) or GUEST_LINES)
    assert ex.main(["--out", str(tmp_path / "p"), "--guest-days", "30", "--guest-service", "svc"]) == 0
    assert seen == ["svc"]
