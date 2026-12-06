"""Unit tests of the /api helpers: moods, scoring, providers, details, external calls, config, frontend serving."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import scoring
from app.api.config import DEFAULT_TIERS, load_api_settings
from app.api.details import DetailsStore, facts_from_row, slugify
from app.api.external import OmdbAnswer, OmdbClient, TrailerChecker, parse_omdb
from app.api.frontend import CSP, add_security_headers, has_frontend, is_api_path, mount_frontend
from app.api.moods import AppMoods
from app.api.providers import ProviderCatalog, availability_summary, availability_text
from app.api.startup import RETRY_DELAYS, keep_starting
from app.main import DNA_DIMENSIONS
from tests.api.conftest import api_test_settings

DIMS = list(DNA_DIMENSIONS)


@pytest.fixture(scope="module")
def moods() -> AppMoods:
    settings = api_test_settings()
    return AppMoods.load(settings.mood_mapping_file, DIMS)


@pytest.fixture(scope="module")
def providers() -> ProviderCatalog:
    return ProviderCatalog.load(api_test_settings().providers_file)


# ---------------------------------------------------------------------------- moods
def test_moods_blend_feelings_and_seed(moods: AppMoods) -> None:
    one = moods.resolve(["cozy"])
    two = moods.resolve(["cozy", "hyped"])
    assert one.target.shape == (12,) and abs(one.weights.sum() - 1.0) < 1e-9 and one.limits == {}
    hyped = moods.resolve(["hyped"]).target
    assert np.allclose(two.target, (one.target + hyped) / 2)
    drained = moods.resolve(["hyped"], "drained")
    i = DIMS.index("darkness")
    assert drained.limits and drained.target[i] <= 0.5 + 1e-9
    assert moods.resolve(["hyped"], "fine_actually").limits == {}
    seed = np.ones(12)
    seeded = moods.resolve(["cozy"], seed=seed).target
    assert np.allclose(seeded, np.clip(0.5 * one.target + 0.5, 0, 1))
    with pytest.raises(ValueError):
        moods.resolve([])
    assert moods.label("mind_blown") and moods.version == "v1.1"


def test_mapping_must_have_every_app_mood(moods: AppMoods) -> None:
    from dataclasses import replace

    broken = replace(moods.mapping, moods={k: v for k, v in moods.mapping.moods.items() if k != "scared"})
    with pytest.raises(ValueError, match="scared"):
        AppMoods(broken, DIMS)


# ---------------------------------------------------------------------------- scoring
def test_match_percent_is_monotonic_and_bounded() -> None:
    cal = scoring.MatchCalibration()
    values = [cal.percent(s) for s in np.linspace(0, 1, 101)]
    assert values == sorted(values) and values[0] == 0 and values[-1] == 100
    assert cal.percent(0.70) == 0 and cal.percent(0.97) == 100 and 0 < cal.percent(0.85) < 100


def test_replay_order_and_super_like_weight() -> None:
    s = scoring.Session(
        moods=["cozy"], liked=[1], superliked=[2], passed=[3], seen=[(4, "loved"), (5, "not_for_me"), (6, None)]
    )
    assert scoring.replay_steps(s) == [(3, "skip"), (1, "like"), (2, "love"), (4, "like"), (5, "skip")]
    assert s.excluded() == {1, 2, 3, 4, 5, 6} and s.swiped
    assert s.positive() == [(2, "superliked"), (1, "liked"), (4, "liked")]
    assert s.match_candidates() == [(2, "superliked"), (1, "liked")]  # seen films shape taste, never the match
    start = np.full(12, 0.5)
    dna = {1: np.ones(12), 2: np.ones(12)}
    like = scoring.session_vector(start, [(1, "like")], dna.get)
    love = scoring.session_vector(start, [(2, "love")], dna.get)
    assert love.mean() > like.mean() > 0.5
    assert np.allclose(scoring.session_vector(start, [(99, "like")], dna.get), start)  # no DNA: skipped


def test_vibe_tags_and_shared_vibes() -> None:
    w = np.full(12, 1 / 12)
    dna = np.full(12, 0.5)
    dna[DIMS.index("humor")] = 0.9
    tags = scoring.vibe_tags(dna, w, DIMS)
    assert 2 <= len(tags) <= 3 and scoring.VIBE_WORDS["humor"][0] in tags
    flat = scoring.vibe_tags(np.full(12, 0.5), w, DIMS)
    assert len(flat) == 2
    target = np.full(12, 0.5)
    target[DIMS.index("humor")] = 0.8
    assert scoring.shared_vibes(dna, target, w, DIMS) == [scoring.VIBE_PHRASES["humor"][0]]
    assert scoring.join_words([]) == "" and scoring.join_words(["a", "b", "c"]) == "a, b and c"


def test_related_titles_keyword_and_why_templates() -> None:
    dna = {1: np.full(12, 0.5), 2: np.full(12, 0.52), 3: np.full(12, 0.9)}
    titles = {1: "One", 2: "Two", 3: "Three"}
    rel = scoring.related_titles(
        dna[1], 1, [(2, "liked"), (3, "superliked"), (1, "liked"), (9, "liked")], dna.get, titles.get
    )
    assert rel == [(2, "Two", "liked")]
    assert scoring.shared_keyword(["Heist", "friendship"], [["heist"], ["Heist", "x"]]) == "heist"
    assert scoring.shared_keyword(["friendship"], [["friendship"]]) is None
    # sources, credits and relationships never make "the ... stories" (regression: "the based on novel stories")
    for kw in ("based on novel", "based on true story", "inspired by true events", "brother sister relationship"):
        assert not scoring.speakable(kw) and scoring.shared_keyword([kw], [[kw]]) is None
    assert scoring.speakable("heist") and scoring.speakable("time travel")
    assert scoring.shared_keyword(["heist"], [["other"]]) is None
    assert scoring.why_text(["warm"], ["Cozy"], [], None, False) == "Warm: right for a cozy night."
    assert scoring.why_text(["warm"], ["Inspired"], [], None, False) == "Warm: right for an inspired night."
    assert scoring.why_text(["warm"], ["any"], [], None, False) == "Warm: right for any night."
    assert scoring.why_text(["warm"], [], [], None, False) == "Warm: right for any night."
    assert scoring.why_text([], ["Cozy"], [], None, True).startswith("A strong fit, in step with")
    assert "a lot like Two, which you liked" in scoring.why_text(["warm"], ["Cozy"], rel, None, True)
    assert "the heist stories you super-liked" in scoring.why_text(
        ["warm"], ["Cozy"], [(3, "T", "superliked")], "heist", True
    )


def test_counter_meter() -> None:
    assert scoring.counter_meter(0, 0)["percent"] == 0 and scoring.counter_meter(0, 0)["ready"] is False
    assert scoring.counter_meter(30, 0)["percent"] == 100
    assert scoring.counter_meter(1, 0, [0.9, 0.8, 0.7])["lead"] == pytest.approx(0.15)
    assert scoring.counter_meter(5, 2)["components"] == {"fit": 36, "consistency": 0, "lead": 0}


# ---------------------------------------------------------------------------- providers
def test_provider_canonicalisation(providers: ProviderCatalog) -> None:
    assert providers.canonical(1796, "Netflix basic with Ads", None, "ads").name == "Netflix"
    assert providers.canonical(99999, "Netflix Standard with Ads", None, "flatrate").name == "Netflix"
    channel = providers.canonical(88888, "Max Amazon Channel", None, "flatrate")
    assert channel.name == "Max"
    rent_channel = providers.canonical(88888, "Max Amazon Channel", "/x.png", "rent")
    assert rent_channel.id == 88888 and not rent_channel.subscription
    tail = providers.canonical(77777, "Tiny Indie Stream Premium", None, "flatrate")
    assert tail.name == "Tiny Indie Stream" and tail.subscription
    assert [s.name for s in providers.subscription_services()][:2] == ["Netflix", "Prime Video"]


def test_providers_payload_and_availability(providers: ProviderCatalog) -> None:
    raw = {
        "flatrate": [
            {"provider_id": 1899, "provider_name": "Max", "display_priority": 2},
            {"provider_id": 8, "provider_name": "Netflix", "display_priority": 1},
            {"provider_id": 1796, "provider_name": "Netflix basic with Ads"},
            {"provider_name": "no id"},
        ],
        "rent": [{"provider_id": 2, "provider_name": "Apple TV"}],
    }
    out = providers.providers(raw, {1899})
    assert [p["name"] for p in out["stream"]] == ["Max", "Netflix"] and out["stream"][0]["is_user_service"]
    assert providers.stream_ids(raw) == {8, 1899}
    assert availability_summary(out) == "Max ✓ and Netflix" and availability_text(out) == "On Max ✓ and Netflix"
    rent_only = providers.providers({"rent": raw["rent"]}, set())
    assert availability_summary(rent_only) == "rent only" and availability_text(rent_only) == "Rent it on Apple TV"
    none = providers.providers({}, set())
    assert availability_summary(none) == "not streaming" and availability_text(none) == "Not streaming right now"


def test_provider_config_errors(tmp_path: Path) -> None:
    base = "version: 1\nregion: US\nlogo_base_url: x\nservices:\n"
    dup = tmp_path / "dup.yaml"
    dup.write_text(base + "  - {id: 1, name: A, tmdb_ids: [1]}\n  - {id: 1, name: B}\n")
    with pytest.raises(ValueError, match="duplicate service id"):
        ProviderCatalog.load(dup)
    twice = tmp_path / "twice.yaml"
    twice.write_text(base + "  - {id: 1, name: A, tmdb_ids: [5]}\n  - {id: 2, name: B, tmdb_ids: [5]}\n")
    with pytest.raises(ValueError, match="listed twice"):
        ProviderCatalog.load(twice)


# ---------------------------------------------------------------------------- details
def test_slugify() -> None:
    assert slugify("Amélie: The Movie!", 2001) == "amelie-the-movie-2001"
    assert slugify("???", None) == "movie" and len(slugify("x" * 500, 1999)) <= 200


async def test_details_store_resolve_and_trailer(providers: ProviderCatalog) -> None:
    from tests.api.fakes import MemoryAppRepository, details_row
    from tests.v2.conftest import movie_frame
    from tests.v2.fakes import MemoryRepository

    repo = MemoryAppRepository(MemoryRepository(movie_frame(4), DIMS), {1: details_row(1, "Rocky", 1976)})
    store = DetailsStore(repo, providers, refresh_seconds=3600)  # type: ignore[arg-type]
    await store.load()
    assert len(store) == 1 and store.resolve("1") == 1 and store.resolve("rocky-1976") == 1
    assert store.resolve("1-rocky-1976") == 1 and store.resolve("42") == 42 and store.resolve("nope") is None
    store.set_trailer(1, None, False)
    assert not store.get(1).playable  # type: ignore[union-attr]
    store.set_trailer(999, "x", True)  # unknown: ignored
    await store.fresh()  # not due yet
    facts = facts_from_row({"movie_id": 3, "slug": "s", "providers": None, "cast_members": None}, providers)
    assert not facts.eligible and facts.stream_ids == frozenset()


async def test_details_startup_load_gets_the_longer_statement_timeout(providers: ProviderCatalog) -> None:
    """B39: the first load reads every row with its own limit; the reloads during requests keep the engine's."""
    from tests.api.fakes import MemoryAppRepository, details_row
    from tests.v2.conftest import movie_frame
    from tests.v2.fakes import MemoryRepository

    repo = MemoryAppRepository(MemoryRepository(movie_frame(4), DIMS), {1: details_row(1, "Rocky", 1976)})
    store = DetailsStore(repo, providers, refresh_seconds=0, startup_timeout_ms=60_000)  # type: ignore[arg-type]
    await store.start()
    assert repo.timeouts == [60_000] and len(store) == 1
    repo.version = "details-2"
    await store.fresh()  # due at once (refresh 0 s): version check and reload under the per-request limit
    assert repo.timeouts == [60_000, None, None]
    assert load_api_settings().details_startup_timeout_ms == 60_000


class _Log:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict[str, Any]]] = []

    def emit(self, level: str, message: str, **fields: Any) -> None:
        self.events.append((level, message, fields))


async def test_api_start_is_retried_in_the_background_until_it_works(providers: ProviderCatalog) -> None:
    """B39: a cold Cloud SQL cancelled the startup load once and /api stayed 503 for the instance's whole life."""
    from tests.api.fakes import MemoryAppRepository, details_row
    from tests.v2.conftest import movie_frame
    from tests.v2.fakes import MemoryRepository

    repo = MemoryAppRepository(MemoryRepository(movie_frame(4), DIMS), {1: details_row(1, "Rocky", 1976)})
    repo.fail_index = 3  # the startup load and the first two retries time out

    class Api:
        def __init__(self) -> None:
            self.details = DetailsStore(repo, providers, startup_timeout_ms=60_000)  # type: ignore[arg-type]

        async def start(self) -> None:
            await self.details.start()

    api, log, ready = Api(), _Log(), []
    with pytest.raises(TimeoutError):
        await api.start()  # what the lifespan tries first
    attempts = await keep_starting(api, ready.append, log, delays=(0.0,))
    assert attempts == 3 and ready == [api] and len(api.details) == 1
    assert [f["attempt"] for _, _, f in log.events] == [1, 2]
    assert all(level == "WARNING" and f["event"] == "startup_api_retry" for level, _, f in log.events)
    assert RETRY_DELAYS[0] > 0 and RETRY_DELAYS[-1] <= 60


# ---------------------------------------------------------------------------- external
def test_parse_omdb() -> None:
    assert parse_omdb({"Response": "True", "imdbRating": "7.9", "imdbVotes": "1,234"}) == OmdbAnswer(7.9, 1234, "ok")
    assert parse_omdb({"Response": "True", "imdbRating": "N/A", "imdbVotes": "N/A"}) == OmdbAnswer(None, None, "ok")
    assert parse_omdb({"Response": "False", "Error": "Incorrect IMDb ID."}).status == "not_found"
    assert parse_omdb({"Response": "False", "Error": "Request limit reached!"}).status == "error"


def _client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_omdb_client_answers_and_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        imdb = request.url.params["i"]
        assert request.url.params["apikey"] == "k"
        if imdb == "tt1":
            return httpx.Response(200, json={"Response": "True", "imdbRating": "8.0", "imdbVotes": "10"})
        if imdb == "tt2":
            return httpx.Response(401, json={})
        if imdb == "tt3":
            return httpx.Response(200, text="not json")
        raise httpx.ConnectError("down")

    async with _client(handler) as http:
        client = OmdbClient("k", http)
        assert client.enabled and (await client.rating("tt1")).rating == 8.0
        assert (await client.rating("tt2")).status == "error"
        assert (await client.rating("tt3")).status == "error"
        assert (await client.rating("tt4")).status == "error"
        assert not OmdbClient(None, http).enabled and (await OmdbClient(None, http).rating("tt1")).status == "error"


async def test_trailer_checker() -> None:
    answers = {"ok": 200, "private": 401, "gone": 404, "busy": 429, "broken": 503}

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.url.params["url"].rsplit("=", 1)[-1]
        if key == "net":
            raise httpx.ReadTimeout("slow")
        return httpx.Response(answers[key], json={})

    async with _client(handler) as http:
        checker = TrailerChecker(http)
        assert await checker.embeddable("ok") is True
        assert await checker.embeddable("private") is False and await checker.embeddable("gone") is False
        assert await checker.embeddable("busy") is None and await checker.embeddable("broken") is None
        assert await checker.embeddable("net") is None


# ---------------------------------------------------------------------------- config
def test_config_defaults_and_env(tmp_path: Path) -> None:
    secret = "omdb-test-secret"  # noqa: S105 - a test value
    s = load_api_settings({"OMDB_API_KEY": secret, "PUBLIC_BASE_URL": "https://x.example/", "FRONTEND_DIST": "/d"})
    assert s.omdb_api_key == secret and secret not in repr(s) and s.public_base_url == "https://x.example"
    assert s.frontend_dist == Path("/d") and s.tiers[0].playable_only and 0 < s.calibration.lo < s.calibration.hi < 1
    assert s.image("w342", "/p.jpg") == "https://image.tmdb.org/t/p/w342/p.jpg" and s.image("w342", None) is None
    minimal = tmp_path / "api.yaml"
    minimal.write_text("{}\n")
    m = load_api_settings({}, minimal)
    assert m.tiers == list(DEFAULT_TIERS) and m.mood_mapping_file == tmp_path / "mood_mapping_ui.yaml"
    assert m.frontend_dist.name == "dist" and m.omdb_api_key is None
    fallback = load_api_settings({"VIBESPACE_CONFIG_DIR": str(tmp_path / "missing")})
    assert fallback.mood_mapping_file.name == "mood_mapping_ui.yaml"


# ---------------------------------------------------------------------------- frontend serving
@pytest.fixture
def dist(tmp_path: Path) -> Path:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>app</title>")
    (tmp_path / "assets" / "app-1a2b.js").write_text("console.log(1)")
    (tmp_path / "favicon.svg").write_text("<svg/>")
    return tmp_path


def test_spa_fallback_assets_and_headers(dist: Path) -> None:
    app = FastAPI()

    @app.get("/api/ping")
    def ping() -> dict[str, str]:
        return {"ok": "yes"}

    add_security_headers(app)
    mount_frontend(app, dist)
    assert has_frontend(dist) and not has_frontend(dist / "assets")
    with TestClient(app) as c:
        page = c.get("/movie/12-rocky-1976")
        assert page.status_code == 200 and "<title>app</title>" in page.text
        assert page.headers["Content-Security-Policy"] == CSP and page.headers["Cache-Control"] == "no-cache"
        assert page.headers["X-Content-Type-Options"] == "nosniff"
        asset = c.get("/assets/app-1a2b.js")
        assert asset.status_code == 200 and "immutable" in asset.headers["Cache-Control"]
        assert "Content-Security-Policy" not in asset.headers
        assert c.get("/favicon.svg").headers["Cache-Control"] == "public, max-age=3600"
        assert c.get("/api/ping").json() == {"ok": "yes"}
        assert c.get("/api/missing").status_code == 404
        assert c.get("/v2/missing").status_code == 404
        assert "<title>app</title>" in c.get("/../../etc/passwd").text  # never leaves dist
        assert c.get("/assets/missing.js").status_code == 404
        head = c.head("/")
        assert head.status_code == 200 and head.content == b"" and head.headers["Content-Type"].startswith("text/html")
        assert c.head("/movie/12-rocky-1976").status_code == 200
        assert c.head("/api/missing").status_code == 404
        assert c.post("/movie/12").status_code == 405


def test_csp_allows_youtube_tmdb_and_firebase_only() -> None:
    for needed in (
        "https://www.youtube-nocookie.com",
        "https://i.ytimg.com",
        "https://image.tmdb.org",
        "https://identitytoolkit.googleapis.com",
        "frame-ancestors 'none'",
        "default-src 'self'",
    ):
        assert needed in CSP
    assert "'unsafe-eval'" not in CSP and "*" not in CSP.replace("https://*.", "")
    assert "https://www.youtube.com" not in CSP and "s.ytimg.com" not in CSP  # no YouTube script or player cookies
    connect = next(d for d in CSP.split("; ") if d.startswith("connect-src"))
    assert "https://www.google.com" in connect  # Google sign-in's connectivity check (was a console error)
    assert is_api_path("/api") and is_api_path("/api/x") and is_api_path("/s/abc") and is_api_path("/health")
    assert not is_api_path("/apix") and not is_api_path("/swipe") and not is_api_path("/movie/1-x")


def test_main_serves_the_app_at_root_and_the_v1_page_at_v1(dist: Path) -> None:
    from app.main import create_app
    from app.v2.config import load_v2_settings

    app = create_app(api_settings=api_test_settings(dist), v2_settings=load_v2_settings({"VIBESPACE_V1": "off"}))
    with TestClient(app) as c:
        assert "<title>app</title>" in c.get("/").text and "<title>app</title>" in c.get("/profile").text
        assert "/recommend" in c.get("/v1").text
        assert c.get("/api/health").status_code == 503 and c.get("/api/nope").json()["error"]["code"] == "not_found"


def test_calibrate_match_solve_and_write(tmp_path: Path) -> None:
    from scripts import calibrate_match as cm

    lo, hi = cm.solve(0.80, 0.90, 0.6)
    assert cm.percent(0.80, lo, hi, 0.6) == 75 and cm.percent(0.90, lo, hi, 0.6) == 95
    with pytest.raises(ValueError):
        cm.solve(0.9, 0.8, 0.6)
    with pytest.raises(ValueError):
        cm.solve(0.8, 0.9, 0.6, low=96)
    summary = cm.summarise([0.8, 0.85, 0.9, 1.2], lo, hi, 0.6)
    assert summary["n"] == 4 and summary["share_100"] == 0.25 and summary["percent_p10"] >= 75
    cfg = tmp_path / "api.yaml"
    cfg.write_text("deck:\n  lo: 9\nmatch:\n  # curve\n  lo: 0.70\n  hi: 0.97\n  gamma: 0.6\ndetails:\n  hi: 3\n")
    cm.write_config(lo, hi, cfg)
    text = cfg.read_text()
    assert f"  lo: {lo}\n  hi: {hi}\n  gamma: 0.6" in text and "deck:\n  lo: 9" in text and "details:\n  hi: 3" in text
    with pytest.raises(ValueError):
        cm.write_config(lo, hi, _blank(tmp_path))
    assert len(cm.scenarios()) == 8 + 28 + 48


def _blank(tmp_path: Path) -> Path:
    p = tmp_path / "blank.yaml"
    p.write_text("deck:\n  lo: 1\n")
    return p


async def test_calibrate_match_collects_cold_and_warm_decks(svc: Any) -> None:
    from scripts import calibrate_match as cm

    await svc.start()
    scores = await cm.collect(svc, 3)
    assert len(scores) == len(cm.scenarios()) * 2 * 3 and all(isinstance(s, float) for s in scores)


def test_csp_adds_the_local_auth_emulator_only_when_asked() -> None:
    from app.api.frontend import build_csp

    assert "127.0.0.1:9099" not in CSP
    assert "connect-src 'self'" in build_csp(["http://127.0.0.1:9099"])
    assert "http://127.0.0.1:9099" in build_csp(["http://127.0.0.1:9099"]).split("connect-src")[1].split(";")[0]
    assert "http://127.0.0.1:9099" in build_csp(["http://127.0.0.1:9099"]).split("frame-src")[1].split(";")[0]
    assert "9099" not in build_csp()


async def test_first_details_check_runs_right_after_boot(svc: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The details snapshot loads on first use even when time.monotonic() is still small (a fresh machine)."""
    import app.api.details as details_module

    monkeypatch.setattr(details_module.time, "monotonic", lambda: 5.0)
    await svc.details.fresh()
    assert svc.details.version is not None and svc.details.get(2) is not None
