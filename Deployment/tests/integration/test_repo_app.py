"""The /api Postgres repository and the details loader against a real database (migration 0002)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.api.repo import SqlAppRepository
from app.main import DNA_DIMENSIONS
from app.v2.db.engine import make_engine, make_sessionmaker
from app.v2.db.repository import SqlRepository
from scripts.load_details import load
from tests.api.fakes import details_row
from tests.v2.conftest import movie_frame

DIMS = list(DNA_DIMENSIONS)


def details_parquet(path: Path, n: int = 40) -> Path:
    """A movie_details.parquet in the enrichment stage's columns for fixture movies 1..n (plus an unknown id)."""
    rows = []
    for m in [*range(1, n + 1), 999_999]:
        d = details_row(m, f"Fixture Movie {m:03d}", 2000)
        rows.append(
            {
                "movieId": m,
                "tmdbId": 1000 + m,
                "imdb_id": d["imdb_id"],
                "status": "ok",
                "adult": d["adult"],
                "overview": d["overview"],
                "intro": d["intro"],
                "tagline": None,
                "director": d["director"],
                "writers": d["writers"],
                "cast": d["cast_members"],
                "certification": d["certification"],
                "us_release_date": d["us_release_date"],
                "language": "English",
                "keywords": d["keywords"],
                "poster_path": d["poster_path"],
                "backdrop_path": d["backdrop_path"],
                "tmdb_rating": 7.0,
                "tmdb_votes": 100.0,
                "popularity": 1.0,
                "trailer_candidates": [d["trailer_key"]] if d["trailer_key"] else [],
                "trailer_key": d["trailer_key"],
                "trailer_embeddable": d["trailer_embeddable"],
                **{f"providers_{k}": d["providers"].get(k, []) for k in ("flatrate", "free", "ads", "rent", "buy")},
            }
        )
    out = path / "movie_details.parquet"
    pd.DataFrame(rows).to_parquet(out)
    return out


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


pytestmark = pytest.mark.anyio


async def set_timeout_then_sleep(url: str) -> None:
    """``SET LOCAL statement_timeout`` cancels a slower statement, and the next transaction has the engine's limit."""
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    from app.api.repo import _statement_timeout

    engine = make_engine(url, pool_size=1, max_overflow=0)  # one connection: the next session reuses it
    sm = make_sessionmaker(engine)
    try:
        async with sm() as s:
            await _statement_timeout(s, 50)
            with pytest.raises(DBAPIError, match="statement timeout"):
                await s.execute(text("SELECT pg_sleep(0.5)"))
        async with sm() as s:
            await _statement_timeout(s, None)
            assert (await s.scalar(text("SHOW statement_timeout"))) == "5s"
    finally:
        await engine.dispose()


@pytest.fixture
async def repos(migrated: str) -> AsyncIterator[tuple[SqlAppRepository, SqlRepository]]:
    engine = make_engine(migrated, pool_size=2, max_overflow=0)
    sm = make_sessionmaker(engine)
    yield SqlAppRepository(sm), SqlRepository(sm, knn_ef_search=200)
    await engine.dispose()


async def test_load_details_then_read_them(
    migrated: str, tmp_path: Path, repos: tuple[SqlAppRepository, SqlRepository]
) -> None:
    app, _ = repos
    path = details_parquet(tmp_path)
    first = await load(migrated, path)
    assert first["status"] == "loaded" and first["n_details"] == 40 and first["with_trailer"] > 20
    assert (await load(migrated, path))["status"] == "already current"
    assert (await load(migrated, path, dry_run=True))["status"] == "dry run"

    index = {r["movie_id"]: r for r in await app.details_index()}
    assert len(index) == 40 and 999_999 not in index
    assert index[1]["slug"] == "fixture-movie-001-2001" and len(index[1]["cast_members"]) == 4
    assert index[4]["providers"]["flatrate"][0]["provider_id"] == 8 and index[1]["has_overview"] is True
    full = await app.movie_full(2)
    assert full is not None and full["director"] == "Director 2" and len(full["cast_members"]) == 6
    assert await app.movie_full(999_999) is None
    assert await app.movie_by_slug(index[2]["slug"]) == 2 and await app.movie_by_slug("nope") is None

    version = await app.details_version()
    # B39: the startup load may take longer than the per-request limit; the override lasts one transaction
    assert len(await app.details_index(statement_timeout_ms=60_000)) == 40
    assert await app.details_version(statement_timeout_ms=60_000) == version
    await set_timeout_then_sleep(migrated)
    await app.set_trailer(3, "newkey", True)
    assert await app.details_version() == version  # runtime checks never force every instance to reload
    assert {r["movie_id"]: r for r in await app.details_index()}[3]["trailer_key"] == "newkey"
    # a reload keeps the runtime answer when the file has none for the same key
    await app.set_trailer(13, "yt00013", True)
    assert (await load(migrated, path, force=True))["status"] == "loaded"
    index = {r["movie_id"]: r for r in await app.details_index()}
    assert index[13]["trailer_embeddable"] is True and index[3]["trailer_key"] is None  # the file wins otherwise


async def test_omdb_cache_and_shares(repos: tuple[SqlAppRepository, SqlRepository]) -> None:
    app, _ = repos
    assert await app.omdb_get("tt9") is None
    await app.omdb_put("tt9", 7.5, 1000, "ok")
    await app.omdb_put("tt9", 7.6, 1100, "ok")
    cached = await app.omdb_get("tt9")
    assert cached is not None and cached["imdb_rating"] == 7.6 and cached["imdb_votes"] == 1100
    token = uuid.uuid4().hex[:12]
    await app.create_share(token, 2, ["cozy", "laughing"], 91)
    assert await app.get_share(token) == {"movie_id": 2, "moods": ["cozy", "laughing"], "match_percent": 91}
    assert await app.get_share("missing") is None


async def test_account_tables(repos: tuple[SqlAppRepository, SqlRepository]) -> None:
    app, v2 = repos
    user = await v2.upsert_user(f"it-{uuid.uuid4().hex[:8]}", "Tester")
    assert await app.get_settings(user.id) is None
    s = await app.put_settings(user.id, {"services": [8, 9], "theme": "light", "bogus": 1})
    assert s["services"] == [8, 9] and s["theme"] == "light" and s["trailer_autoplay"] is True
    assert (await app.put_settings(user.id, {}))["theme"] == "light"

    assert (await app.add_saved(user.id, 5, "superlike")).source == "superlike"
    assert (await app.add_saved(user.id, 5, "superlike")).source == "superlike"
    assert (await app.add_saved(user.id, 5, "manual")).source == "manual"
    assert (await app.add_saved(user.id, 5, "superlike")).source == "manual"  # never downgraded
    await app.add_saved(user.id, 6, "manual")
    assert [r.movie_id for r in await app.list_saved(user.id)] == [6, 5]
    assert await app.remove_saved(user.id, 6) and not await app.remove_saved(user.id, 6)

    m = await app.add_match(user.id, 7, ["cozy"], "drained", 88)
    assert [x.id for x in await app.list_matches(user.id)] == [m.id] and m.feeling == "drained"
    again = await app.add_match(user.id, 7, ["cozy", "hyped"], None, 100)  # the same night: updated, not added
    assert again.id == m.id and again.match_percent == 100 and again.moods == ["cozy", "hyped"]
    other = await app.add_match(user.id, 9, ["cozy"], None, 70)
    assert [(x.movie_id, x.match_percent) for x in await app.list_matches(user.id)] == [(9, 70), (7, 100)]
    assert other.id != m.id

    await app.put_seen(user.id, 8, None)
    await app.put_seen(user.id, 8, "loved")
    assert await app.seen_ratings(user.id) == [(8, "loved")]


async def test_tonight_clear_and_reset(repos: tuple[SqlAppRepository, SqlRepository]) -> None:
    app, v2 = repos
    frame = movie_frame()
    dna = {int(m): np.asarray(d) for m, d in zip(frame["movie_id"], frame["dna"], strict=True) if d is not None}
    user = await v2.upsert_user(f"it-{uuid.uuid4().hex[:8]}", None)
    assert await app.tonight_session(user.id) is None
    old = await v2.create_session(user.id, "cozy", None, {"source": "app"})
    await v2.record_swipe(user.id, old.id, 20, "like", "cozy", dna[20])
    later = datetime.now(UTC) + timedelta(hours=13)  # the first session is no longer "tonight" then
    assert await app.tonight_session(user.id, now=later) is None
    v2_only = await v2.create_session(user.id, "cozy", None, {})
    assert await app.tonight_session(user.id) == old.id and v2_only.id != old.id
    await v2.record_swipe(user.id, old.id, 21, "love", "cozy", dna[21])
    await v2.record_swipe(user.id, v2_only.id, 22, "like", "cozy", dna[22])
    await app.put_seen(user.id, 23, "not_for_me")
    assert await app.excluded_movies(user.id) == {20, 21, 22, 23}

    removed = await app.clear_tonight(user.id, dna.get)
    assert removed == 2 and await app.excluded_movies(user.id) == {22, 23}
    profile = await v2.get_profile(user.id)
    assert profile.n_likes == 1 and profile.dna is not None and np.allclose(profile.dna, dna[22], atol=1e-5)

    await app.reset_taste(user.id)
    assert (await v2.get_profile(user.id)).dna is None and await app.seen_ratings(user.id) == [(23, None)]
    assert 23 in await app.excluded_movies(user.id)  # a reset taste never brings a seen movie back
    await app.add_match(user.id, 24, ["cozy"], None, 81)
    assert 24 in await app.excluded_movies(user.id)  # past matches are never suggested again
    await v2.delete_user(user.id)  # cascades to the app tables
    assert await app.get_settings(user.id) is None


async def test_matches_stay_newest_first_when_the_app_clock_is_ahead(
    repos: tuple[SqlAppRepository, SqlRepository], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: an updated match was stamped with the app's clock, a new one with the database's. With the app an
    hour ahead, re-revealing tonight's match made it look newer than a match revealed after it."""
    import app.api.repo as repo_module

    class Ahead(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return datetime.now(tz) + timedelta(hours=1)

    monkeypatch.setattr(repo_module, "datetime", Ahead)
    app, v2 = repos
    user = await v2.upsert_user(f"it-{uuid.uuid4().hex[:8]}", None)
    first = await app.add_match(user.id, 7, ["cozy"], None, 88)
    again = await app.add_match(user.id, 7, ["cozy"], None, 95)
    assert again.id == first.id
    await app.add_match(user.id, 9, ["cozy"], None, 70)
    assert [(x.movie_id, x.match_percent) for x in await app.list_matches(user.id)] == [(9, 70), (7, 95)]


async def test_drop_catalog_movies_script(migrated: str) -> None:
    import asyncpg

    from scripts.drop_catalog_movies import run

    raw = migrated.replace("postgresql+asyncpg://", "postgresql://", 1)
    assert (await run(migrated, confirm=True))["status"] == "nothing to do"
    conn = await asyncpg.connect(raw)
    try:
        await conn.execute("CREATE TABLE catalog_movies (movie_id int PRIMARY KEY, title text)")
        await conn.execute("INSERT INTO catalog_movies VALUES (1, 'a'), (2, 'b')")
        await conn.execute("CREATE VIEW catalog_movies_view AS SELECT * FROM catalog_movies")
        refused = await run(migrated, confirm=True)
        assert refused["status"] == "refused" and refused["dependent_views"] == ["catalog_movies_view"]
        await conn.execute("DROP VIEW catalog_movies_view")
        report = await run(migrated, confirm=False)
        assert report["status"].startswith("report only") and report["rows"] == 2 and report["indexes"]
        assert (await run(migrated, confirm=True))["status"] == "dropped"
        assert await conn.fetchval("SELECT to_regclass('public.catalog_movies')") is None
        assert await conn.fetchval("SELECT count(*) FROM movies") == 240  # nothing else touched
    finally:
        await conn.close()


def test_trailer_start_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import load_details as ld

    starts = tmp_path / "starts.yaml"
    starts.write_text("starts:\n  2: {seconds: 12, key: yt00002}\n  4: {seconds: 30, key: other}\n  5: 7\n")
    parsed = ld.trailer_starts(starts)
    assert parsed == {2: (12, "yt00002"), 4: (30, "other"), 5: (7, None)}
    frame = pd.read_parquet(details_parquet(tmp_path, 6))
    titles = {m: (f"T{m}", 2000) for m in range(1, 7)}
    rows = {r["movie_id"]: r for r in ld.detail_records(frame, titles, "v", parsed)[0]}
    assert rows[2]["trailer_start_seconds"] == 12 and rows[4]["trailer_start_seconds"] == 0  # key changed
    assert rows[5]["trailer_start_seconds"] == 7 and rows[1]["trailer_start_seconds"] == 0
    assert ld.trailer_starts(tmp_path / "missing.yaml") == {}
    starts.write_text("starts:\n  2: 9999\n")
    with pytest.raises(ValueError, match="0-600"):
        ld.trailer_starts(starts)
    v1 = ld.file_version(tmp_path / "movie_details.parquet", starts)
    starts.write_text("starts: {}\n")
    assert ld.file_version(tmp_path / "movie_details.parquet", starts) != v1


async def test_refresh_providers_job(migrated: str, tmp_path: Path) -> None:
    import httpx

    from scripts import refresh_providers as rp

    await load(migrated, details_parquet(tmp_path), force=True)
    calls: list[str] = []

    def tmdb(request: httpx.Request) -> httpx.Response:
        tmdb_id = int(request.url.path.split("/")[-3])
        calls.append(request.url.params.get("api_key", ""))
        if tmdb_id == 1003:
            return httpx.Response(500)
        if tmdb_id == 1005:
            return httpx.Response(404)
        us = (
            {
                "flatrate": [
                    {"provider_id": 337, "provider_name": "Disney Plus", "logo_path": "/d.png", "display_priority": 3}
                ]
            }
            if tmdb_id % 2
            else {}
        )
        return httpx.Response(200, json={"results": {"US": us, "GB": {"flatrate": [{"provider_id": 1}]}}})

    out = await rp.run(migrated, "v3key", limit=None, rate=1000, dry_run=False, transport=httpx.MockTransport(tmdb))
    assert out["status"] == "ok" and out["checked"] == out["movies"] > 30 and out["failed"] == 1
    assert out["changed"] > 0 and set(calls) == {"v3key"}
    engine = make_engine(migrated, pool_size=1, max_overflow=0)
    app = SqlAppRepository(make_sessionmaker(engine))
    index = {r["movie_id"]: r for r in await app.details_index()}
    assert index[1]["providers"] == {
        "flatrate": [{"provider_id": 337, "provider_name": "Disney Plus", "logo_path": "/d.png", "display_priority": 3}]
    }
    assert index[2]["providers"] == {} and index[5]["providers"] == {}
    assert index[3]["providers"]  # the failed request left the stored row alone
    again = await rp.run(migrated, "v3key", limit=5, rate=1000, dry_run=True, transport=httpx.MockTransport(tmdb))
    assert again["checked"] == 5 and again["status"] == "dry run"
    await engine.dispose()


def test_refresh_providers_helpers() -> None:
    from scripts import refresh_providers as rp

    assert rp.provider_lists({"results": {}}) == {}
    payload = {"results": {"US": {"rent": [{"provider_id": 2, "provider_name": "Apple TV"}, {"x": 1}]}}}
    assert rp.provider_lists(payload) == {
        "rent": [{"provider_id": 2, "provider_name": "Apple TV", "logo_path": None, "display_priority": 999}]
    }
    client = rp.TmdbProviders("eyJa.b.c", None, rp.RateLimiter(10))  # type: ignore[arg-type]
    assert client._auth() == ({"Authorization": "Bearer eyJa.b.c"}, {})
    assert rp.main([]) == 2


async def test_omdb_batch_job(migrated: str, tmp_path: Path) -> None:
    import httpx

    from scripts import omdb_batch as ob

    await load(migrated, details_parquet(tmp_path), force=True)
    seen: list[str] = []

    def omdb(request: httpx.Request) -> httpx.Response:
        imdb = request.url.params["i"]
        seen.append(imdb)
        if len(seen) > 12:
            return httpx.Response(401, json={"Response": "False", "Error": "Request limit reached!"})
        if imdb.endswith("3"):
            return httpx.Response(503)
        if imdb.endswith("4"):
            return httpx.Response(200, json={"Response": "False", "Error": "Incorrect IMDb ID."})
        return httpx.Response(200, json={"Response": "True", "imdbRating": "7.7", "imdbVotes": "1,000"})

    out = await ob.run(
        migrated, "k", limit=20, max_age_days=30, dry_run=False, transport=httpx.MockTransport(omdb), rate=1000
    )
    assert out["picked"] == 20 and out["asked"] == 12 and out["daily_limit_reached"] is True
    assert out["errors"] >= 1 and out["stored"] == out["asked"] - out["errors"]
    cov = out["coverage"]
    assert cov["answered"] == cov["fresh"] == out["stored"] and cov["with_rating"] <= cov["answered"] < cov["eligible"]
    assert cov["missing"] == cov["eligible"] - cov["answered"] and cov["days_to_full"] >= 1
    engine = make_engine(migrated, pool_size=1, max_overflow=0)
    app = SqlAppRepository(make_sessionmaker(engine))
    stored = [i for i in seen[:12] if not i.endswith("3")]
    assert all([await app.omdb_get(i) is not None for i in stored])
    seen.clear()
    nxt = await ob.run(
        migrated, "k", limit=5, max_age_days=30, dry_run=True, transport=httpx.MockTransport(omdb), rate=1000
    )
    assert not set(seen) & set(stored) and nxt["stored"] == 0  # cached answers are not asked again
    assert nxt["coverage"]["answered"] == cov["answered"]  # a dry run stores nothing
    old = await ob.run(  # every answer is older than max_age_days now: still covered, no longer fresh
        migrated, "k", limit=0, max_age_days=-1, dry_run=True, transport=httpx.MockTransport(omdb), rate=1000
    )
    assert old["coverage"]["answered"] == cov["answered"] and old["coverage"]["fresh"] == 0
    await engine.dispose()
    assert ob.main([]) == 2


async def test_export_swipes_reads_app_feedback(migrated: str) -> None:
    import uuid as _uuid

    from sqlalchemy import insert as sa_insert

    from app.v2.db.models import SeenRating, Swipe, User
    from app.v2.db.models import Session as SwipeSession
    from scripts import export_swipes as ex

    engine = make_engine(migrated, pool_size=1, max_overflow=0)
    sm = make_sessionmaker(engine)
    uid = f"export-{_uuid.uuid4().hex[:8]}"
    async with sm() as s, s.begin():
        user_id = (await s.execute(sa_insert(User).values(firebase_uid=uid).returning(User.id))).scalar_one()
        sid = (
            await s.execute(sa_insert(SwipeSession).values(user_id=user_id, mood="cozy").returning(SwipeSession.id))
        ).scalar_one()
        await s.execute(
            sa_insert(Swipe).values(
                [
                    {"user_id": user_id, "session_id": sid, "movie_id": 1, "action": "love"},
                    {"user_id": user_id, "session_id": sid, "movie_id": 2, "action": "skip"},
                ]
            )
        )
        await s.execute(sa_insert(SeenRating).values(user_id=user_id, movie_id=3, rating="loved"))
    await engine.dispose()
    swipes, seen = await ex.read(migrated)
    mine = sorted((m, a) for u, m, a, _ in swipes if u == uid)
    assert mine == [(1, "love"), (2, "skip")]
    assert [(m, r) for u, m, r, _ in seen if u == uid] == [(3, "loved")]
    frame = ex.to_ratings([r for r in swipes if r[0] == uid], [r for r in seen if r[0] == uid])
    assert sorted(frame["rating"].tolist()) == [1.0, 4.5, 5.0]


async def test_catalog_load_writes_d1_signals(database_url: str) -> None:
    """A catalog with signal columns lands in movies.complexity_kw_score / mindbend_flag and back in the snapshot."""
    from sqlalchemy import text

    from app.main import DNA_DIMENSIONS
    from app.v2.db.engine import make_engine, make_sessionmaker
    from app.v2.db.repository import SqlRepository
    from scripts.load_catalog import CatalogBuild, assemble, load
    from tests.v2.conftest import movie_frame

    frame = movie_frame()
    plain = CatalogBuild(assemble(frame, frame[["movie_id"]], None), "fixture", "fixture")
    signals = assemble(frame, frame[["movie_id"]], None)
    signals["complexity_kw_score"] = [0.9 if m == 3 else 0.0 for m in signals["movie_id"]]
    signals["mindbend_flag"] = [m == 3 for m in signals["movie_id"]]
    try:
        result = await load(database_url, CatalogBuild(signals, "fixture", "fixture", signals_source="keywords:t"))
        assert result["status"] == "loaded" and result["signals_source"] == "keywords:t"
        engine = make_engine(database_url)
        try:
            _, snap = await SqlRepository(make_sessionmaker(engine)).catalog_snapshot(list(DNA_DIMENSIONS))
        finally:
            await engine.dispose()
        row = snap.set_index("movie_id").loc[3]
        assert row["complexity_kw_score"] == 0.9 and bool(row["mindbend_flag"])
    finally:  # the shared fixture catalog again, without signals (other tests expect them empty)
        await load(database_url, plain, force=True)
        engine = make_engine(database_url)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("UPDATE movies SET complexity_kw_score = NULL, mindbend_flag = NULL"))
        finally:
            await engine.dispose()
