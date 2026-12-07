"""/api end to end on fakes: guest deck, match, details, share, events, signed-in account routes, errors."""

from __future__ import annotations

import io
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.external import OmdbAnswer
from tests.api.conftest import api_test_settings, logs, session
from tests.api.fakes import (
    ADULT_ID,
    NETFLIX,
    NO_POSTER_ID,
    UNCHECKED_ID,
    FakeOmdb,
    FakeTrailers,
    MemoryAppRepository,
)
from tests.v2.fakes import token

ALICE = token("alice", "Alice")


def deck(client: TestClient, **over: Any) -> dict[str, Any]:
    res = client.post("/api/recommendations", json=session(**over))
    assert res.status_code == 200, res.text
    return res.json()


# ---------------------------------------------------------------------------- public data
def test_moods_and_feelings(client: TestClient) -> None:
    res = client.get("/api/moods")
    assert res.headers["Cache-Control"] == "public, max-age=3600"
    body = res.json()
    assert [m["id"] for m in body["moods"]] == [
        "hyped",
        "cozy",
        "inspired",
        "scared",
        "laughing",
        "mind_blown",
        "in_love",
        "thoughtful",
    ]
    assert [f["id"] for f in body["feelings"]] == [
        "drained",
        "stressed",
        "bored",
        "restless",
        "heartbroken",
        "fine_actually",
    ]


def test_providers_list_is_popular_first(client: TestClient) -> None:
    body = client.get("/api/providers").json()
    assert body["providers"][0]["name"] == "Netflix" and body["attribution"] == "JustWatch"
    assert all(p["logo_url"].startswith("https://image.tmdb.org/") for p in body["providers"])


def test_landing_posters_are_eligible_and_cached(client: TestClient) -> None:
    res = client.get("/api/landing/posters")
    posters = res.json()["posters"]
    assert 0 < len(posters) <= 45 and res.headers["Cache-Control"].startswith("public")
    assert not any(p.endswith(f"/poster{ADULT_ID}.jpg") for p in posters)
    assert client.get("/api/landing/posters").json()["posters"] == posters


def test_attribution_and_health(client: TestClient) -> None:
    assert "TMDB" in client.get("/api/attribution").json()["tmdb"]
    health = client.get("/api/health")
    body = health.json()
    assert health.status_code == 200 and body["status"] == "ok"
    assert body["catalog_size"] == 240 and body["deck_movies"] == 238 and body["playable_trailers"] > 100
    assert body["mood_mapping"] == "v1.1" and body["imdb_ratings"] is True
    assert body["model_versions"] == {
        "movie_dna": "dna-v3",  # no v1 bundle: the model behind the catalog DNA
        "two_tower": None,
        "ranker": "ranker-v2",
        "catalog_dna": "dna-v3",
        "signals": "keywords:builtin-v1",
    }


# ---------------------------------------------------------------------------- deck
def test_deck_cards_have_the_card_fields(client: TestClient) -> None:
    body = deck(client, count=8)
    cards = body["cards"]
    assert len(cards) == 8 and body["meter"]["percent"] == 0 and body["meter"]["ready"] is False
    assert body["meter"]["components"] == {"fit": 0.0, "consistency": 0.0, "lead": 0.0} and body["meter"]["reason"]
    for card in cards:
        assert card["trailer"] is not None and card["trailer"]["playable"] is True  # tier 1: playable only
        assert card["poster_url"].startswith("https://image.tmdb.org/t/p/w342/")
        assert 0 <= card["match_percent"] <= 100 and 2 <= len(card["vibe_tags"]) <= 3
        assert len(card["cast"]) == 4 and card["slug"].startswith("fixture-movie-")
        assert card["providers"]["attribution"] == "JustWatch"
    ids = [c["id"] for c in cards]
    assert len(set(ids)) == len(ids) and ADULT_ID not in ids and NO_POSTER_ID not in ids


def test_deck_never_repeats_swiped_queued_or_seen(client: TestClient) -> None:
    first = [c["id"] for c in deck(client, count=10)["cards"]]
    liked, passed, seen, queued = first[:2], first[2:4], first[4:5], first[5:8]
    nxt = deck(client, count=10, liked=liked, passed=passed, seen=[{"id": seen[0], "rating": None}], queued=queued)
    again = {c["id"] for c in nxt["cards"]}
    assert not again & set(first[:8])


def test_deck_is_never_ending_by_widening_tiers(client: TestClient) -> None:
    seen: set[int] = set()
    for _ in range(12):
        cards = deck(client, count=30, passed=sorted(seen)[:1000])["cards"]
        if not cards:
            break
        seen |= {c["id"] for c in cards}
    assert len(seen) >= 200  # beyond the playable tier (about 2/3 of the catalog)
    assert ADULT_ID not in seen and NO_POSTER_ID not in seen


def test_services_boost_puts_the_users_service_first(client: TestClient) -> None:
    plain = deck(client, count=10)["cards"]
    boosted = deck(client, count=10, services=[NETFLIX])["cards"]
    on_netflix = [c for c in boosted if any(p["id"] == NETFLIX for p in c["providers"]["stream"])]
    assert len(on_netflix) > len([c for c in plain if any(p["id"] == NETFLIX for p in c["providers"]["stream"])])
    assert all(p["is_user_service"] for c in on_netflix for p in c["providers"]["stream"] if p["id"] == NETFLIX)
    assert on_netflix[0]["availability_summary"].startswith("Netflix ✓")


def test_counter_meter_counts_likes_and_super_likes(client: TestClient) -> None:
    client.app.state.api.settings.meter = replace(client.app.state.api.settings.meter, formula="counter")  # type: ignore[attr-defined]
    ids = [c["id"] for c in deck(client, count=12)["cards"]]
    meter = deck(client, liked=ids[:5], superliked=ids[5:7])["meter"]
    assert meter["percent"] == 5 * 4 + 2 * 8 and meter["ready"] is False
    meter = deck(client, liked=ids[:3], superliked=ids[3:12])["meter"]
    assert meter["percent"] == 84 and meter["ready"] is True


def test_feeling_and_seed_change_the_deck(client: TestClient) -> None:
    base = [c["id"] for c in deck(client, moods=["hyped"])["cards"]]
    drained = [c["id"] for c in deck(client, moods=["hyped"], feeling="drained")["cards"]]
    seeded = [c["id"] for c in deck(client, moods=["hyped"], seed_movie_id=base[0])["cards"]]
    assert base != drained and base != seeded


def test_three_moods_and_validation_errors(client: TestClient) -> None:
    assert len(deck(client, moods=["cozy", "laughing", "in_love"])["cards"]) == 10
    for bad in (
        session(moods=[]),
        session(moods=["cozy", "cozy"]),
        session(moods=["a", "b", "c", "d"]),
        session(moods=["sleepy"]),
        {**session(), "extra": 1},
        session(count=31),
        session(liked=[0]),
        session(liked=["5"]),  # JSON types are not coerced
        session(count=True),
    ):
        res = client.post("/api/recommendations", json=bad)
        assert res.status_code == 422 and res.json()["error"]["code"] == "validation_error"


async def test_unchecked_trailer_is_checked_in_the_background(
    v2: Any, app_repo: MemoryAppRepository, trailers: FakeTrailers
) -> None:
    import asyncio

    from tests.api.conftest import build_service

    svc = build_service(v2, app_repo, api_test_settings(), trailers=trailers)
    await v2.start()
    await svc.start()
    facts = svc.details.get(UNCHECKED_ID)
    assert facts is not None and not facts.playable
    svc._check_trailer_later(facts)
    svc._check_trailer_later(facts)  # already pending: one check only
    await asyncio.gather(*svc._tasks)
    assert trailers.calls == [f"yt{UNCHECKED_ID:05d}"] and facts.playable
    assert app_repo.trailer_updates == [(UNCHECKED_ID, f"yt{UNCHECKED_ID:05d}", True)]
    # a key YouTube refuses is dropped; a failing check changes nothing
    other = svc.details.get(16)
    assert other is not None
    other.trailer_embeddable = None
    trailers.answers[str(other.trailer_key)] = False
    svc._check_trailer_later(other)
    await asyncio.gather(*svc._tasks)
    assert other.trailer_key is None and other.trailer_embeddable is False
    third = svc.details.get(17)
    assert third is not None
    third.trailer_embeddable = None
    trailers.error = RuntimeError("boom")
    svc._check_trailer_later(third)
    await asyncio.gather(*svc._tasks)
    assert third.trailer_embeddable is None and not svc._pending_checks
    no_key = svc.details.get(15)  # no trailer at all: nothing to check
    assert no_key is not None and no_key.trailer_key is None
    svc._check_trailer_later(no_key)
    assert not svc._tasks and len(trailers.calls) == 3


# ---------------------------------------------------------------------------- match
def test_match_picks_a_liked_movie_and_super_likes_win(client: TestClient) -> None:
    ids = [c["id"] for c in deck(client, count=10)["cards"]]
    body = client.post("/api/match", json=session(liked=ids[:4], superliked=[ids[4]])).json()
    assert body["movie"]["id"] in ids[:5] and len(body["runners_up"]) == 3
    assert (
        body["match_percent"] == body["movie"]["match_percent"]
        and body["meter_percent"] == body["meter"]["percent"] > 0
    )
    assert body["why"]["basis"] == "Based on your mood and swipes" and body["why"]["text"].endswith(".")
    assert body["availability_text"].startswith(("On ", "Rent it on", "Not streaming"))


def _scores_at(svc: Any, monkeypatch: pytest.MonkeyPatch, fractions: dict[int, float]) -> None:
    """Fix the live match score of some movies at a fraction of the calibration span (percent = 100 * x ** gamma)."""
    cal = svc.settings.calibration
    real = svc.match_score

    def score(ctx: Any, movie_id: int) -> float:
        if movie_id in fractions:
            return cal.lo + fractions[movie_id] * (cal.hi - cal.lo)
        return real(ctx, movie_id)

    monkeypatch.setattr(svc, "match_score", score)


def test_match_is_never_below_60_percent_live_when_a_candidate_reaches_it(
    client: TestClient, svc: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A super like under 60% used to beat a 62% like on the super like bonus; the floor keeps the 62% one."""
    ids = [c["id"] for c in deck(client, count=10)["cards"]]
    loved, liked, low = ids[0], ids[1], ids[2]
    _scores_at(svc, monkeypatch, {loved: 0.35, liked: 0.45, low: 0.10})  # 53%, 62%, 25%
    cal = svc.settings.calibration
    span = cal.hi - cal.lo
    assert cal.percent(cal.lo + 0.35 * span) < 60 <= cal.percent(cal.lo + 0.45 * span)
    assert 0.35 * span + svc.settings.superlike_bonus > 0.45 * span  # without the floor the super like wins
    body = client.post("/api/match", json=session(liked=[liked, low], superliked=[loved])).json()
    assert body["movie"]["id"] == liked
    assert body["match_percent"] == body["movie"]["match_percent"] == cal.percent(cal.lo + 0.45 * span) >= 60
    # the runners-up carry their live % too
    runners = {c["id"]: c["match_percent"] for c in body["runners_up"]}
    assert runners[loved] == cal.percent(cal.lo + 0.35 * span) and runners[low] == cal.percent(cal.lo + 0.10 * span)


def test_match_below_the_floor_still_lets_super_likes_win_close_calls(
    client: TestClient, svc: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No candidate reaches 60%: the floor changes nothing and the super like bonus still decides."""
    ids = [c["id"] for c in deck(client, count=10)["cards"]]
    loved, liked = ids[0], ids[1]
    _scores_at(svc, monkeypatch, {loved: 0.20, liked: 0.30})  # 38%, 49%
    body = client.post("/api/match", json=session(liked=[liked], superliked=[loved])).json()
    assert body["movie"]["id"] == loved and body["match_percent"] < 60


def test_match_percent_is_the_live_one_the_details_page_shows(client: TestClient) -> None:
    """The match's % is recomputed from the session at reveal: the same number the movie's details give now."""
    ids = [c["id"] for c in deck(client, count=12)["cards"]]
    body = session(liked=ids[:8])
    match = client.post("/api/match", json=body).json()
    details = client.post(f"/api/movies/{match['movie']['id']}", json=body).json()
    assert match["match_percent"] == details["ratings"]["match_percent"] == details["match_percent"]
    for runner in match["runners_up"]:
        again = client.post(f"/api/movies/{runner['id']}", json=body).json()
        assert runner["match_percent"] == again["match_percent"]


def test_why_theme_word_comes_from_the_titles_it_names(
    client: TestClient, svc: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The theme word in "like the X stories you liked" is one the named titles share, never one from another like."""
    import dataclasses

    from app.api import scoring

    # movie 2 is "like" liked movie 4 (named next to the sentence); liked movie 6 is not, but shares a keyword
    monkeypatch.setattr(scoring, "related_titles", lambda *a, **k: [(4, "Near Movie", "liked")])
    keywords = {2: ("heist",), 4: ("robot",), 6: ("heist",)}
    real_get = svc.details.get

    def get(movie_id: int) -> Any:
        facts = real_get(movie_id)
        return dataclasses.replace(facts, keywords=keywords[movie_id]) if facts and movie_id in keywords else facts

    monkeypatch.setattr(svc.details, "get", get)
    why = client.post("/api/movies/2", json=session(liked=[4, 6])).json()["why"]
    assert "heist" not in why["text"] and "a lot like Near Movie, which you liked tonight" in why["text"]
    assert [t["title"] for t in why["related_titles"]] == ["Near Movie"]
    keywords[4] = ("heist",)  # now the named title shares it: the sentence may use it
    why = client.post("/api/movies/2", json=session(liked=[4, 6])).json()["why"]
    assert "like the heist stories you liked tonight" in why["text"]


def test_earlier_rounds_are_never_dealt_or_matched_again(client: TestClient) -> None:
    """A new round tonight sends the first round's movies as ``earlier``: excluded everywhere, no effect on taste."""
    first = [c["id"] for c in deck(client, count=6)["cards"]]
    again = [c["id"] for c in deck(client, count=6, earlier=first)["cards"]]
    assert again and not set(again) & set(first)
    body = client.post("/api/match", json=session(earlier=first)).json()
    assert body["movie"]["id"] not in first and not {c["id"] for c in body["runners_up"]} & set(first)
    assert body["why"]["basis"] == "Based on your mood"  # earlier rounds are not this round's swipes


def test_earlier_is_a_deprecated_alias_merged_into_exclude(client: TestClient) -> None:
    """Old clients send ``earlier``, new ones ``exclude``: the server treats both as one "never suggest again" list."""
    from app.api.schemas import OptionalSessionState, SessionState

    st = SessionState.model_validate({"moods": ["cozy"], "exclude": [3, 5], "earlier": [5, 7, 7]})
    assert st.exclude == [3, 5, 7]
    assert SessionState.model_validate({"moods": ["cozy"], "earlier": [9]}).exclude == [9]
    assert SessionState.model_validate({"moods": ["cozy"], "exclude": [2]}).exclude == [2]
    assert OptionalSessionState.model_validate({"earlier": [4]}).exclude == [4]
    first = [c["id"] for c in deck(client, count=6)["cards"]]
    via_alias = deck(client, count=6, earlier=first[:3])["cards"]
    via_exclude = deck(client, count=6, exclude=first[:3])["cards"]
    assert [c["id"] for c in via_alias] == [c["id"] for c in via_exclude]
    assert not {c["id"] for c in via_alias} & set(first[:3])
    split = deck(client, count=6, earlier=first[:2], exclude=first[2:4])["cards"]
    assert not {c["id"] for c in split} & set(first[:4])


def test_match_never_reveals_a_movie_already_seen(client: TestClient) -> None:
    ids = [c["id"] for c in deck(client, count=10)["cards"]]
    seen = [{"id": i, "rating": "loved"} for i in ids[:5]]
    body = client.post("/api/match", json=session(seen=seen)).json()
    revealed = {body["movie"]["id"], *(r["id"] for r in body["runners_up"])}
    assert not revealed & set(ids[:5])
    body = client.post("/api/match", json=session(liked=ids[5:7], seen=seen)).json()
    assert body["movie"]["id"] in ids[5:7]


def test_match_without_likes_fills_from_the_deck(client: TestClient) -> None:
    body = client.post("/api/match", json=session()).json()
    assert body["movie"]["id"] and len(body["runners_up"]) == 3 and body["why"]["basis"] == "Based on your mood"


# ---------------------------------------------------------------------------- details
def test_details_by_id_and_slug_with_imdb_rating(
    client: TestClient, omdb: FakeOmdb, app_repo: MemoryAppRepository
) -> None:
    omdb.answers["tt0000002"] = OmdbAnswer(8.1, 120000, "ok")
    res = client.post("/api/movies/2", json=session(liked=[4]))
    body = res.json()
    assert res.status_code == 200 and body["id"] == 2 and body["ratings"]["imdb"] == 8.1
    assert body["poster_url"].startswith("https://image.tmdb.org/t/p/w500/")
    assert (
        body["director"] == "Director 2" and len(body["cast_full"]) == 6 and body["cast_full"][1]["photo_url"] is None
    )
    assert body["facts"]["runtime_text"] and len(body["more_like_this"]) == 4 and body["ratings"]["tmdb"] == 7.2
    assert app_repo.omdb["tt0000002"]["imdb_rating"] == 8.1
    slug = body["slug"]
    assert client.post(f"/api/movies/{slug}", json={}).json()["id"] == 2
    assert client.post(f"/api/movies/2-{slug}").json()["id"] == 2
    client.post("/api/movies/2", json={})
    assert omdb.calls == ["tt0000002"]  # cached after the first call


def test_mood_free_details_and_unknown_movie(client: TestClient) -> None:
    body = client.post("/api/movies/3", json={}).json()
    assert body["why"]["basis"] == "Based on your mood" and body["trailer"] is None
    res = client.post("/api/movies/999999", json={})
    assert res.status_code == 404 and res.json()["error"]["code"] == "not_found"
    assert client.post("/api/movies/no-such-slug-1999", json={}).status_code == 404
    assert client.post("/api/movies/bad%20slug", json={}).status_code == 422


def test_omdb_errors_are_not_cached(client: TestClient, omdb: FakeOmdb, app_repo: MemoryAppRepository) -> None:
    omdb.answers["tt0000004"] = OmdbAnswer(None, None, "error")
    assert client.post("/api/movies/4", json={}).json()["ratings"]["imdb"] is None
    assert "tt0000004" not in app_repo.omdb
    omdb.enabled = False
    assert client.post("/api/movies/8", json={}).json()["ratings"]["imdb"] is None


def test_similar(client: TestClient) -> None:
    body = client.post("/api/movies/2/similar", json=session(passed=[3])).json()
    ids = [c["id"] for c in body["cards"]]
    assert len(ids) == 8 and 2 not in ids and 3 not in ids


# ---------------------------------------------------------------------------- share
def test_share_link_and_page(client: TestClient) -> None:
    res = client.post("/api/share", json={"movie_id": 2, "moods": ["cozy", "laughing"], "match_percent": 92})
    assert res.status_code == 201
    url = res.json()["url"]
    path = url[url.index("/s/") :]
    page = client.get(path)
    assert page.status_code == 200 and "It&#x27;s a 92% movie match: Fixture Movie 002" in page.text
    assert 'property="og:image"' in page.text and "Cozy + Laughing" in page.text
    assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
    assert client.get("/s/unknowntoken").status_code == 404
    assert (
        client.post("/api/share", json={"movie_id": 999999, "moods": ["cozy"], "match_percent": 5}).status_code == 404
    )


def test_share_uses_public_base_url(v2: Any, app_repo: MemoryAppRepository) -> None:
    from tests.api.conftest import build_service

    svc = build_service(v2, app_repo, api_test_settings(PUBLIC_BASE_URL="https://vibespace.example/"))
    import anyio

    async def run() -> dict[str, str]:
        await v2.start()
        await svc.start()
        return await svc.share(2, ["cozy"], 80, "http://testserver/")

    assert anyio.run(run)["url"].startswith("https://vibespace.example/s/")


# ---------------------------------------------------------------------------- events
def test_events_are_logged_in_the_monitoring_contract(client: TestClient, log_stream: io.StringIO) -> None:
    sid = uuid.uuid4().hex
    for action, v2_action in (("like", "like"), ("superlike", "love"), ("pass", "skip"), ("seen", "seen")):
        res = client.post(
            "/api/events",
            json={
                "session_id": sid,
                "moods": ["cozy"],
                "feeling": "drained",
                "movie_id": 2,
                "action": action,
                "position": 3,
                "match_percent": 81,
            },
        )
        assert res.status_code == 204
        line = [x for x in logs(log_stream) if x.get("event") == "swipe"][-1]
        assert line["action"] == v2_action and line["ui_action"] == action and line["session_id"] == sid
        assert line["feeling"] == "drained" and line["model_version"] == "dna-v3" and line["signed_in"] is False
        # guests are anonymous: no user field, no IP; session, moods, movie, match % and model versions are there
        assert line["guest"] is True and "user" not in line and not {"ip", "client_ip", "remote_addr"} & set(line)
        assert line["moods"] == ["cozy"] and line["movie_id"] == 2 and line["match_percent"] == 81
        assert line["model_versions"]["ranker"] == "ranker-v2" and line["model_versions"]["signals"]
    client.post(
        "/api/events",
        headers=ALICE,
        json={"session_id": sid, "moods": ["cozy"], "movie_id": 2, "action": "like", "position": 0},
    )
    line = [x for x in logs(log_stream) if x.get("event") == "swipe"][-1]
    assert (
        line["signed_in"] is True
        and line["guest"] is False
        and line["user"]
        and "alice" not in str(line).lower()
        and "simulation" not in line
    )
    client.post(
        "/api/events",
        headers={"X-VibeSpace-Simulation": "locust"},
        json={"session_id": sid, "moods": ["cozy"], "movie_id": 2, "action": "pass", "position": 1},
    )
    assert [x for x in logs(log_stream) if x.get("event") == "swipe"][-1]["simulation"] == "locust"
    assert (
        client.post(
            "/api/events", json={"session_id": "x", "moods": ["cozy"], "movie_id": 2, "action": "like", "position": 0}
        ).status_code
        == 422
    )


# ---------------------------------------------------------------------------- signed in
def test_account_requires_a_token(client: TestClient) -> None:
    for method, path in (
        ("get", "/api/me"),
        ("get", "/api/saved"),
        ("get", "/api/history"),
        ("delete", "/api/swipes/tonight"),
        ("delete", "/api/me/taste"),
    ):
        res = getattr(client, method)(path)
        assert res.status_code == 401 and res.json()["error"]["code"] == "unauthenticated"
    assert client.get("/api/me", headers={"Authorization": "Bearer expired"}).status_code == 401


def test_me_and_settings(client: TestClient) -> None:
    me = client.get("/api/me", headers=ALICE).json()
    assert me == {
        "display_name": "Alice",
        "email": None,
        "photo_url": None,
        "services": [],
        "theme": "dark",
        "trailer_autoplay": True,
        "trailer_sound": False,
    }
    me = client.put(
        "/api/me",
        headers=ALICE,
        json={"services": [NETFLIX, 9], "theme": "light", "trailer_sound": True, "display_name": "Al"},
    ).json()
    assert me["services"] == [NETFLIX, 9] and me["theme"] == "light" and me["trailer_sound"] is True
    assert me["display_name"] == "Al"
    assert client.put("/api/me", headers=ALICE, json={"theme": "pink"}).status_code == 422
    # strict JSON types: 0 is not a boolean and false is not a percent
    assert client.put("/api/me", headers=ALICE, json={"trailer_sound": 0}).status_code == 422
    assert client.post("/api/share", json={"movie_id": 1, "moods": ["cozy"], "match_percent": False}).status_code == 422


def test_signed_in_swipes_saved_history_and_exclusion(client: TestClient, app_repo: MemoryAppRepository) -> None:
    ids = [c["id"] for c in deck(client, count=10)["cards"]]
    body = {
        "moods": ["cozy"],
        "feeling": "bored",
        "swipes": [
            {"movie_id": ids[0], "action": "like"},
            {"movie_id": ids[1], "action": "superlike"},
            {"movie_id": ids[2], "action": "pass"},
        ],
        "seen": [{"id": ids[3], "rating": "loved"}],
        "match": {"movie_id": ids[1], "moods": ["cozy"], "match_percent": 90},
    }
    res = client.post("/api/swipes", headers=ALICE, json=body)
    assert res.json() == {"stored": 3, "synced": False}
    again = client.post(
        "/api/swipes",
        headers=ALICE,
        json={
            "moods": ["cozy"],
            "swipes": [{"movie_id": ids[0], "action": "like"}, {"movie_id": ids[4], "action": "like"}],
        },
    )
    assert again.json()["stored"] == 1  # repeats are ignored, same session tonight
    saved = client.get("/api/saved", headers=ALICE).json()["items"]
    assert [(s["movie"]["id"], s["source"]) for s in saved] == [(ids[1], "superlike")]
    history = client.get("/api/history", headers=ALICE).json()["items"]
    assert history[0]["movie"]["id"] == ids[1] and history[0]["feeling"] == "bored"
    assert history[0]["movie"]["match_percent"] == history[0]["match_percent"] == 90  # the % of that night
    signed = {
        c["id"] for c in client.post("/api/recommendations", headers=ALICE, json=session(count=30)).json()["cards"]
    }
    assert not signed & set(ids[:5])  # history is excluded across sessions


def test_guest_sync_happens_once(client: TestClient) -> None:
    body = {"moods": ["cozy"], "guest_sync": True, "swipes": [{"movie_id": 2, "action": "like"}]}
    assert client.post("/api/swipes", headers=ALICE, json=body).json() == {"stored": 1, "synced": True}
    assert client.post("/api/swipes", headers=ALICE, json=body).json() == {"stored": 0, "synced": False}
    dup = {"moods": ["cozy"], "swipes": [{"movie_id": 3, "action": "like"}, {"movie_id": 3, "action": "pass"}]}
    # a movie swiped twice in one batch keeps its last swipe (the schema cannot say "unique by movie")
    assert client.post("/api/swipes", headers=ALICE, json=dup).json() == {"stored": 1, "synced": False}


def test_saved_add_remove_and_matches(client: TestClient) -> None:
    res = client.post("/api/saved", headers=ALICE, json={"movie_id": 5})
    assert res.status_code == 201 and res.json()["source"] == "manual"
    assert client.post("/api/saved", headers=ALICE, json={"movie_id": 999999}).status_code == 404
    assert client.delete("/api/saved/5", headers=ALICE).status_code == 204
    assert client.delete("/api/saved/5", headers=ALICE).status_code == 404
    match = client.post("/api/matches", headers=ALICE, json={"movie_id": 6, "moods": ["hyped"], "match_percent": 77})
    assert match.status_code == 201 and match.json()["movie"]["id"] == 6
    # the guest's match carried over at sign-in, then revealed again the same night: one past match, updated
    again = client.post("/api/matches", headers=ALICE, json={"movie_id": 6, "moods": ["cozy"], "match_percent": 91})
    assert again.status_code == 201 and again.json()["id"] == match.json()["id"]
    client.post("/api/matches", headers=ALICE, json={"movie_id": 7, "moods": ["cozy"], "match_percent": 80})
    past = client.get("/api/history", headers=ALICE).json()["items"]
    assert [(m["movie"]["id"], m["match_percent"], m["moods"]) for m in past] == [(7, 80, ["cozy"]), (6, 91, ["cozy"])]
    assert (
        client.post(
            "/api/matches", headers=ALICE, json={"movie_id": 999999, "moods": ["hyped"], "match_percent": 1}
        ).status_code
        == 404
    )


def test_seen_clear_tonight_reset_and_delete(client: TestClient, app_repo: MemoryAppRepository) -> None:
    assert client.post("/api/seen", headers=ALICE, json={"movie_id": 9, "rating": "not_for_me"}).status_code == 204
    assert client.post("/api/seen", headers=ALICE, json={"movie_id": 999999}).status_code == 404
    client.post("/api/swipes", headers=ALICE, json={"moods": ["cozy"], "swipes": [{"movie_id": 2, "action": "like"}]})
    user = app_repo.v2.by_uid("alice")
    assert user is not None and app_repo.v2.profiles.get(user.id) is not None
    assert client.delete("/api/swipes/tonight", headers=ALICE).status_code == 204
    assert not [s for s in app_repo.v2.swipes if s["user_id"] == user.id] and user.id not in app_repo.v2.profiles
    assert client.delete("/api/me/taste", headers=ALICE).status_code == 204
    assert set(app_repo.seen[user.id].values()) == {None}  # ratings forgotten, "seen it" marks kept
    assert client.delete("/api/me", headers=ALICE).status_code == 204
    assert app_repo.v2.by_uid("alice") is None


# ---------------------------------------------------------------------------- availability
def test_api_is_503_until_started(v2: Any) -> None:
    from app.logging_utils import JsonLogger
    from app.main import create_app

    app = create_app(
        log=JsonLogger(stream=io.StringIO()), v2_services=v2, v2_settings=v2.settings, api_settings=api_test_settings()
    )
    app.state.v1_enabled = False
    with TestClient(app) as c:
        assert c.get("/api/health").status_code == 503
        res = c.get("/api/moods")
        assert res.status_code == 503 and res.json()["error"]["code"] == "unavailable"


def test_details_reload_when_the_version_changes(client: TestClient, app_repo: MemoryAppRepository) -> None:
    svc = client.app.state.api  # type: ignore[attr-defined]
    svc.details.refresh_seconds = 0
    app_repo.details[2]["intro"] = "Changed intro."
    app_repo.version = "details-2"
    assert deck(client, count=1) and svc.details.get(2).intro == "Changed intro."
    app_repo.fail_version = True
    assert deck(client, count=1)["cards"]  # keeps serving the snapshot


@pytest.mark.parametrize("path", ["/api/nope", "/v2/nope"])
def test_unknown_api_paths_are_404_in_the_error_shape(client: TestClient, path: str) -> None:
    res = client.get(path)
    assert res.status_code == 404 and res.json()["error"]["code"] == "not_found"


def test_client_config_is_null_without_firebase_web_settings(client: TestClient) -> None:
    res = client.get("/api/config")
    assert res.status_code == 200 and res.json() == {"firebase": None, "auth_emulator_host": None}
    assert res.headers["cache-control"] == "public, max-age=300"


def test_firebase_web_config_from_env() -> None:
    from app.api.config import firebase_web_config

    assert firebase_web_config({"FIREBASE_WEB_API_KEY": "k"}) is None
    cfg = firebase_web_config({"FIREBASE_WEB_API_KEY": "k", "GOOGLE_CLOUD_PROJECT": "p", "FIREBASE_WEB_APP_ID": "1:a"})
    assert cfg == {"apiKey": "k", "authDomain": "p.firebaseapp.com", "projectId": "p", "appId": "1:a"}
    emu = api_test_settings(FIREBASE_AUTH_EMULATOR_HOST="localhost:9099")
    assert emu.auth_emulator_host == "localhost:9099"
    prod = api_test_settings(FIREBASE_AUTH_EMULATOR_HOST="localhost:9099", VIBESPACE_ENV="production")
    assert prod.auth_emulator_host is None


def test_wrong_method_is_405_with_allow_even_behind_the_spa(client: TestClient, tmp_path: Path) -> None:
    """A POST-only API route asked with GET answers 405 + Allow, with or without the SPA fallback (ST204)."""
    from app.api.frontend import mount_frontend

    wrong = client.get("/api/recommendations")
    assert wrong.status_code == 405 and "POST" in wrong.headers["allow"]
    (tmp_path / "index.html").write_text("<title>app</title>", encoding="utf-8")
    mount_frontend(client.app, tmp_path)  # type: ignore[arg-type]
    wrong = client.get("/api/recommendations")
    assert wrong.status_code == 405 and wrong.headers["allow"] == "POST"
    assert wrong.json()["error"]["code"] == "method_not_allowed" or wrong.json()["error"]
    assert client.get("/api/nothing-here").status_code == 404
    assert "<title>app</title>" in client.get("/profile").text
