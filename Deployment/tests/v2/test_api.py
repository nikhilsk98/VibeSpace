"""API v2 end to end on fakes: sessions, swipes, profile, likes, rooms, movies, health, errors, limits, CORS."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.logging_utils import JsonLogger
from app.main import DNA_DIMENSIONS, create_app
from app.v2.service import V2Services, decode_page_token, encode_page_token
from tests.v2.conftest import make_services, v2_test_settings
from tests.v2.fakes import MemoryRepository, token

ALICE = token("alice", "Alice")
BOB = token("bob", "Bob")


def start(api: TestClient, headers: dict[str, str] = ALICE, **body: Any) -> dict[str, Any]:
    res = api.post("/v2/sessions", json={"mood": "cozy", **body}, headers=headers)
    assert res.status_code == 201, res.text
    return res.json()


def logs(buffer: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]


# ---------------------------------------------------------------------------- sessions
def test_create_session_returns_cards_with_reasons(api: TestClient) -> None:
    body = start(api, filters={"languages": ["EN"], "max_runtime": 150}, k=5)
    assert body["mood"] == "cozy" and body["filters"]["languages"] == ["en"]
    assert len(body["cards"]) == 5 and body["request_id"]
    card = body["cards"][0]
    assert 0.0 <= card["match_score"] <= 1.0 and 0.0 <= card["rank_score"] <= 1.0
    assert card["language"] == "en" and card["runtime"] <= 150
    assert len(card["why"]) == 3 and {"dimension", "movie_score", "target", "text"} <= set(card["why"][0])
    assert body["meta"]["retrievers"] == ["dna_knn"] and body["meta"]["ranker"] == "score"
    assert list(body["target_dna"]) == DNA_DIMENSIONS
    assert {"retrieve", "filter", "rank", "mmr", "total"} <= set(body["meta"]["timings_ms"])


def test_unknown_mood_is_422_with_error_shape(api: TestClient) -> None:
    res = api.post("/v2/sessions", json={"mood": "grumpy"}, headers=ALICE)
    assert res.status_code == 422
    body = res.json()
    assert body["error"]["code"] == "unknown_mood" and "cozy" in body["error"]["message"] and body["request_id"]


def test_language_codes_follow_the_schema_pattern(api: TestClient) -> None:
    for bad in ("", "e", "--", " en", "éé"):
        res = api.post("/v2/sessions", json={"mood": "cozy", "filters": {"languages": [bad]}}, headers=ALICE)
        assert res.status_code == 422, bad
    ok = api.post("/v2/sessions", json={"mood": "cozy", "filters": {"languages": ["EN", "pt-BR"]}}, headers=ALICE)
    assert ok.status_code == 201 and ok.json()["filters"]["languages"] == ["en", "pt-br"]


def test_validation_error_shape(api: TestClient) -> None:
    res = api.post("/v2/sessions", json={"mood": "cozy", "k": 99, "extra": 1}, headers=ALICE)
    assert res.status_code == 422
    body = res.json()
    assert body["error"]["code"] == "validation_error" and isinstance(body["error"]["details"], list)


def test_swipe_updates_session_profile_and_excludes_seen(api: TestClient, repo: MemoryRepository) -> None:
    session = start(api, k=4)
    sid = session["session_id"]
    first = session["cards"][0]["movie_id"]
    res = api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": first, "action": "love", "k": 4}, headers=ALICE)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["swipe"] == {
        **body["swipe"],
        "movie_id": first,
        "action": "love",
        "replayed": False,
        "profile_likes": 1,
    }
    assert first not in [c["movie_id"] for c in body["cards"]]
    target = np.array(list(session["target_dna"].values()))
    movie = np.array(repo.movies.set_index("movie_id").loc[first, "dna"])
    expected = np.clip(target + 0.5 * (movie - target), 0, 1)
    assert np.allclose(list(body["swipe"]["session_dna"].values()), expected, atol=1e-3)

    # a retry of the same swipe is safe; a different action on the same movie is a conflict
    again = api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": first, "action": "love"}, headers=ALICE)
    assert again.status_code == 200 and again.json()["swipe"]["replayed"] is True
    conflict = api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": first, "action": "skip"}, headers=ALICE)
    assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "conflict"


def test_skip_moves_away_and_keeps_profile(api: TestClient) -> None:
    session = start(api, k=3)
    sid, movie = session["session_id"], session["cards"][0]["movie_id"]
    res = api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": movie, "action": "skip"}, headers=ALICE)
    assert res.status_code == 200 and res.json()["swipe"]["profile_likes"] == 0
    me = api.get("/v2/me", headers=ALICE).json()
    assert me["profile"]["dna"] is None and me["stats"]["skips"] == 1


def test_cards_endpoint_and_session_ownership(api: TestClient) -> None:
    sid = start(api)["session_id"]
    res = api.get(f"/v2/sessions/{sid}/cards", params={"k": 3}, headers=ALICE)
    assert res.status_code == 200 and len(res.json()["cards"]) == 3
    assert api.get(f"/v2/sessions/{sid}/cards", headers=BOB).status_code == 404
    assert api.get("/v2/sessions/not-a-uuid/cards", headers=ALICE).status_code == 404


def test_swipe_unknown_movie_is_404(api: TestClient) -> None:
    sid = start(api)["session_id"]
    res = api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": 999999, "action": "like"}, headers=ALICE)
    assert res.status_code == 404 and res.json()["error"]["message"] == "movie not found"


def test_swipe_on_movie_without_dna_keeps_vector(api: TestClient) -> None:
    session = start(api)
    sid = session["session_id"]
    res = api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": 5, "action": "like"}, headers=ALICE)
    assert res.status_code == 200
    assert res.json()["swipe"]["session_dna"] == session["target_dna"]


def test_session_rebuilt_from_postgres_when_redis_expired(api: TestClient, v2: V2Services) -> None:
    session = start(api, k=3)
    sid = session["session_id"]
    movie = session["cards"][0]["movie_id"]
    api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": movie, "action": "like"}, headers=ALICE)
    before = api.get(f"/v2/sessions/{sid}/cards", headers=ALICE).json()
    api.portal.call(v2.store.delete_sessions, [sid])  # type: ignore[union-attr]
    after = api.get(f"/v2/sessions/{sid}/cards", headers=ALICE).json()
    assert [c["movie_id"] for c in after["cards"]] == [c["movie_id"] for c in before["cards"]]


def test_history_weight_shapes_new_sessions(api: TestClient) -> None:
    session = start(api, k=6)
    sid = session["session_id"]
    for card in session["cards"][:5]:
        api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": card["movie_id"], "action": "like"}, headers=ALICE)
    me = api.get("/v2/me", headers=ALICE).json()
    assert me["profile"]["n_likes"] == 5 and me["profile"]["history_weight"] == pytest.approx(0.5)
    assert me["stats"] == {**me["stats"], "sessions": 1, "likes": 5, "swipes": 5}


# ---------------------------------------------------------------------------- me
def test_me_likes_pagination_and_delete(api: TestClient, repo: MemoryRepository, v2_log: io.StringIO) -> None:
    session = start(api, k=8)
    sid = session["session_id"]
    liked = [c["movie_id"] for c in session["cards"][:5]]
    for i, movie in enumerate(liked):
        action = "love" if i % 2 else "like"
        api.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": movie, "action": action}, headers=ALICE)
    page1 = api.get("/v2/me/likes", params={"page_size": 3}, headers=ALICE).json()
    assert [i["movie_id"] for i in page1["items"]] == liked[::-1][:3] and page1["next_page_token"]
    page2 = api.get("/v2/me/likes", params={"page_size": 3, "page_token": page1["next_page_token"]}, headers=ALICE)
    assert [i["movie_id"] for i in page2.json()["items"]] == liked[::-1][3:] and page2.json()["next_page_token"] is None
    bad = api.get("/v2/me/likes", params={"page_token": "!!!"}, headers=ALICE)
    assert bad.status_code == 422

    me = api.get("/v2/me", headers=ALICE).json()
    assert me["display_name"] == "Alice" and me["profile"]["n_likes"] == 5

    res = api.delete("/v2/me", headers=ALICE)
    assert res.status_code == 204 and res.content == b""
    assert repo.by_uid("alice") is None and not repo.swipes
    assert api.get(f"/v2/sessions/{sid}/cards", headers=ALICE).status_code == 404
    fresh = api.get("/v2/me", headers=ALICE).json()
    assert fresh["profile"]["n_likes"] == 0 and fresh["user_id"] != me["user_id"]
    assert any(line.get("event") == "user_deleted" for line in logs(v2_log))


def test_page_tokens_round_trip() -> None:
    assert decode_page_token(encode_page_token(42)) == 42
    assert encode_page_token(None) is None and decode_page_token(None) is None


@pytest.mark.parametrize("raw", ["s-5", "s 7", "s1_0", "s" + "9" * 20, "x12", "s\u0661"])
def test_page_tokens_reject_anything_but_a_bigint_cursor(raw: str) -> None:
    import base64

    from app.v2.errors import ApiError

    with pytest.raises(ApiError) as err:
        decode_page_token(base64.urlsafe_b64encode(raw.encode()).decode().rstrip("="))
    assert err.value.status == 422


# ---------------------------------------------------------------------------- auth
@pytest.mark.parametrize(
    ("headers", "message"),
    [
        ({}, "missing Authorization"),
        ({"Authorization": "Basic abc"}, "Bearer"),
        ({"Authorization": "Bearer expired"}, "expired"),
        ({"Authorization": "Bearer nonsense"}, "invalid token"),
    ],
)
def test_auth_failures_are_401(api: TestClient, headers: dict[str, str], message: str) -> None:
    res = api.get("/v2/me", headers=headers)
    assert res.status_code == 401 and message in res.json()["error"]["message"]
    assert res.json()["error"]["code"] == "unauthenticated"


def test_custom_token_limited_to_test_uids(api: TestClient) -> None:
    assert api.get("/v2/me", headers=token("smoke-ci", provider="custom")).status_code == 200
    res = api.get("/v2/me", headers=token("real-person", provider="custom"))
    assert res.status_code == 403 and res.json()["error"]["code"] == "forbidden"


# ---------------------------------------------------------------------------- rooms
def test_room_flow_with_fairness(api: TestClient) -> None:
    created = api.post("/v2/rooms", json={"mood": "laugh_out_loud", "k": 6}, headers=ALICE)
    assert created.status_code == 201, created.text
    room = created.json()
    code = room["code"]
    assert len(code) == 6 and room["members"] == [{"member": 1, "display_name": "Alice", "is_you": True, "swipes": 0}]

    joined = api.post(f"/v2/rooms/{code.lower()}/join", headers=BOB)
    assert joined.status_code == 200 and len(joined.json()["members"]) == 2
    assert api.post(f"/v2/rooms/{code}/join", json={"k": 2}, headers=BOB).json()["members"][1]["is_you"] is True

    shared = room["cards"][0]["movie_id"]
    for headers in (ALICE, BOB):
        res = api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": shared, "action": "like"}, headers=headers)
        assert res.status_code == 200 and res.json()["swipe"]["profile_likes"] == 0
    only_alice = room["cards"][1]["movie_id"]
    api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": only_alice, "action": "love"}, headers=ALICE)
    vetoed = room["cards"][2]["movie_id"]
    api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": vetoed, "action": "like"}, headers=ALICE)
    api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": vetoed, "action": "skip"}, headers=BOB)

    results = api.get(f"/v2/rooms/{code}/results", headers=BOB).json()
    assert results["match_found"] is True and results["results"][0]["movie_id"] == shared
    top = results["results"][0]
    matches = [m["match"] for m in top["members"]]
    expected = np.mean(matches) - 0.5 * max(0.0, 0.5 - min(matches))
    assert top["fairness_score"] == pytest.approx(expected, abs=1e-3) and top["everyone_liked"] is True
    assert [m["is_you"] for m in top["members"]] == [False, True]
    split = next(r for r in results["results"] if r["movie_id"] == only_alice)
    assert split["everyone_liked"] is False and [m["action"] for m in split["members"]] == ["love", None]
    # a skip by one member pulls a movie down (or out of the top results)
    ranked = [r["movie_id"] for r in results["results"]]
    assert vetoed not in ranked[:2]

    # profiles are untouched by room swipes
    assert api.get("/v2/me", headers=ALICE).json()["profile"]["n_likes"] == 0
    assert api.get("/v2/me", headers=ALICE).json()["stats"]["rooms"] == 1


def test_room_rules(api: TestClient, v2: V2Services) -> None:
    code = api.post("/v2/rooms", json={"mood": "cozy"}, headers=ALICE).json()["code"]
    carol = token("carol")
    assert (
        api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": 1, "action": "like"}, headers=carol).status_code == 403
    )
    assert api.get(f"/v2/rooms/{code}/results", headers=carol).status_code == 403
    assert api.post("/v2/rooms/ZZZZZZ/join", headers=carol).status_code == 404
    assert api.post("/v2/rooms/x/join", headers=carol).status_code == 404

    v2.settings.room_max_members = 2
    assert api.post(f"/v2/rooms/{code}/join", headers=BOB).status_code == 200
    full = api.post(f"/v2/rooms/{code}/join", headers=carol)
    assert full.status_code == 409 and full.json()["error"]["code"] == "room_full"

    first = api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": 1, "action": "like"}, headers=BOB)
    assert first.status_code == 200
    replay = api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": 1, "action": "like"}, headers=BOB)
    assert replay.json()["swipe"]["replayed"] is True
    clash = api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": 1, "action": "skip"}, headers=BOB)
    assert clash.status_code == 409


def test_closed_room_rejects_new_members(api: TestClient, v2: V2Services) -> None:
    code = api.post("/v2/rooms", json={"mood": "cozy"}, headers=ALICE).json()["code"]

    def close(state: Any) -> None:
        state.status = "closed"

    api.portal.call(v2.store.update_room, code, close)  # type: ignore[union-attr]
    res = api.post(f"/v2/rooms/{code}/join", headers=BOB)
    assert res.status_code == 409 and res.json()["error"]["code"] == "room_closed"


def test_room_rebuilt_from_postgres(api: TestClient, v2: V2Services) -> None:
    room = api.post("/v2/rooms", json={"mood": "cozy", "k": 3}, headers=ALICE).json()
    code = room["code"]
    api.post(f"/v2/rooms/{code}/join", headers=BOB)
    movie = room["cards"][0]["movie_id"]
    api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": movie, "action": "like"}, headers=BOB)
    api.post(f"/v2/rooms/{code}/swipes", json={"movie_id": 5, "action": "like"}, headers=BOB)  # no DNA
    before = api.get(f"/v2/rooms/{code}/results", headers=ALICE).json()

    async def drop() -> None:
        await v2.store.redis.delete(v2.store._room_key(code))

    api.portal.call(drop)  # type: ignore[union-attr]
    after = api.get(f"/v2/rooms/{code}/results", headers=ALICE).json()
    assert [m["swipes"] for m in after["members"]] == [0, 2]
    assert [r["movie_id"] for r in after["results"]] == [r["movie_id"] for r in before["results"]]


# ---------------------------------------------------------------------------- public routes
def test_movie_and_moods_are_public(api: TestClient) -> None:
    movie = api.get("/v2/movies/1").json()
    assert movie["poster_url"].endswith("/poster1.jpg") and movie["trailer_url"].endswith("abc123")
    assert len(movie["dna"]) == 12 and movie["catalog_version"] == "fixture-1"
    no_dna = api.get("/v2/movies/5").json()
    assert no_dna["dna"] is None
    assert api.get("/v2/movies/999999").status_code == 404
    assert api.get("/v2/movies/0").status_code == 422
    moods = api.get("/v2/moods").json()
    assert {m["id"] for m in moods["moods"]} >= {"cozy", "romantic"} and moods["current_moods"]
    assert api.get("/v2/moods", headers=ALICE).status_code == 200
    assert api.get("/v2/moods", headers={"Authorization": "Bearer nonsense"}).status_code == 401


def test_health(api: TestClient, repo: MemoryRepository) -> None:
    body = api.get("/v2/health").json()
    assert body["status"] == "ok" and body["database"]["status"] == "ok" and body["redis"]["status"] == "ok"
    assert body["catalog_size"] == 240 and body["recommendable"] == 238 and body["ranker"] == "score"
    assert api.get("/health").json() == {"status": "ok", "model_version": "v1-disabled", "catalog_size": 240}
    repo.fail_ping = True
    res = api.get("/v2/health")
    assert res.status_code == 503 and res.json()["database"] == {"status": "error", "error": "ConnectionError"}


def test_v1_routes_disabled_answer_503(api: TestClient) -> None:
    res = api.get("/model-info")
    assert res.status_code == 503 and "disabled" in res.json()["detail"]


def test_v2_not_configured(services, log_buffer) -> None:  # noqa: ANN001 - v1 fixtures
    app = create_app(
        services=services, log=JsonLogger(stream=log_buffer), v2_settings=v2_test_settings(DATABASE_URL="")
    )
    with TestClient(app) as client:
        res = client.get("/v2/me", headers=ALICE)
        assert res.status_code == 503 and "not enabled" in res.json()["error"]["message"]
        health = client.get("/v2/health")
        assert health.status_code == 503 and health.json()["status"] == "disabled"
        assert client.get("/health").status_code == 200  # v1 keeps working


def test_v2_starting(services, log_buffer) -> None:  # noqa: ANN001 - v1 fixtures
    app = create_app(services=services, log=JsonLogger(stream=log_buffer), v2_settings=v2_test_settings())
    client = TestClient(app)  # no lifespan: v2 is configured but not started yet
    res = client.get("/v2/moods")
    assert res.status_code == 503 and "starting" in res.json()["error"]["message"]
    assert client.get("/v2/health").json()["status"] == "degraded"
    assert client.get("/health").json()["status"] == "loading"


# ---------------------------------------------------------------------------- errors, logs, limits, CORS
def test_unknown_v2_route_and_method(api: TestClient) -> None:
    res = api.get("/v2/nope")
    assert res.status_code == 404 and res.json()["error"]["code"] == "not_found"
    res = api.put("/v2/me", headers=ALICE)
    assert res.status_code == 405 and res.json()["error"]["code"] == "method_not_allowed"


def test_unexpected_error_is_500_in_v2_shape(v2: V2Services, v2_log: io.StringIO) -> None:
    app = create_app(log=JsonLogger(stream=v2_log), v2_services=v2, v2_settings=v2.settings)
    app.state.v1_enabled = False

    async def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("kaput")

    v2.repo.user_stats = boom  # type: ignore[method-assign]
    with TestClient(app, raise_server_exceptions=False) as client:
        res = client.get("/v2/me", headers=ALICE)
    assert res.status_code == 500 and res.json()["error"]["code"] == "internal"
    line = logs(v2_log)[-1]
    assert line["endpoint"] == "/v2/me" and line["error"]["type"] == "RuntimeError"


def test_request_logs_use_route_templates_and_swipe_events_have_no_user(api: TestClient, v2_log: io.StringIO) -> None:
    session = start(api, k=2)
    sid = session["session_id"]
    api.post(
        f"/v2/sessions/{sid}/swipes",
        json={"movie_id": session["cards"][0]["movie_id"], "action": "like"},
        headers=ALICE,
    )
    lines = logs(v2_log)
    requests = [line for line in lines if line.get("event") == "request"]
    assert "/v2/sessions/{session_id}/swipes" in {r["endpoint"] for r in requests}
    swipe = next(line for line in lines if line.get("event") == "swipe")
    assert swipe["action"] == "like" and swipe["kind"] == "solo" and swipe["mood"] == "cozy"
    # monitoring contract (app/events.py): session id, mood, feeling, versions; the user only as a hash
    assert swipe["session_id"] == sid and swipe["liked"] is True  # feeling is omitted when null
    assert {"retriever", "retriever_version", "ranker", "ranker_version", "model_version"} <= set(swipe)
    text = json.dumps(swipe)
    assert "alice" not in text.lower() and len(swipe["user"]) == 16


def test_rate_limits(v2_log: io.StringIO) -> None:
    settings = v2_test_settings(RATE_LIMIT_AUTHENTICATED="3/minute", RATE_LIMIT_ANONYMOUS="2/minute")
    v2 = make_services(settings)
    app = create_app(log=JsonLogger(stream=v2_log), v2_services=v2, v2_settings=settings)
    app.state.v1_enabled = False
    with TestClient(app) as client:
        for _ in range(3):
            ok = client.get("/v2/me", headers=ALICE)
            assert ok.status_code == 200 and ok.headers["X-RateLimit-Limit"] == "3"
        limited = client.get("/v2/me", headers=ALICE)
        assert limited.status_code == 429 and limited.json()["error"]["code"] == "rate_limited"
        assert int(limited.headers["Retry-After"]) > 0
        assert client.get("/v2/me", headers=BOB).status_code == 200  # per user
        assert client.get("/v2/moods").status_code == 200
        assert client.get("/v2/moods").status_code == 200
        assert client.get("/v2/moods").status_code == 429  # anonymous, per IP
        other_ip = {"X-Forwarded-For": "8.8.8.8"}
        assert client.get("/v2/moods", headers=other_ip).status_code == 200
        assert client.get("/v2/health").status_code == 200  # never limited


def test_rate_limits_can_be_disabled(v2_log: io.StringIO) -> None:
    settings = v2_test_settings(RATE_LIMIT_ANONYMOUS="1/minute", RATE_LIMITS_ENABLED="0")
    app = create_app(log=JsonLogger(stream=v2_log), v2_services=make_services(settings), v2_settings=settings)
    app.state.v1_enabled = False
    with TestClient(app) as client:
        assert all(client.get("/v2/moods").status_code == 200 for _ in range(3))


def test_rate_limit_storage_runs_off_the_event_loop(v2_log: io.StringIO, monkeypatch: pytest.MonkeyPatch) -> None:
    # slowapi's storage is synchronous: against Redis each call is a network round trip, so none may run on the loop.
    settings = v2_test_settings(RATE_LIMIT_AUTHENTICATED="5/minute")
    app = create_app(log=JsonLogger(stream=v2_log), v2_services=make_services(settings), v2_settings=settings)
    app.state.v1_enabled = False
    storage = app.state.limiter._storage
    on_loop: list[bool] = []

    def spy(fn: Callable[..., Any]) -> Callable[..., Any]:
        def inner(*args: Any, **kwargs: Any) -> Any:
            try:
                asyncio.get_running_loop()
                on_loop.append(True)
            except RuntimeError:
                on_loop.append(False)
            return fn(*args, **kwargs)

        return inner

    for name in ("incr", "get", "get_expiry"):
        monkeypatch.setattr(storage, name, spy(getattr(storage, name)))
    with TestClient(app) as client:
        ok = client.get("/v2/me", headers=ALICE)
        assert ok.status_code == 200 and ok.headers["X-RateLimit-Remaining"] == "4"
        for _ in range(4):
            client.get("/v2/me", headers=ALICE)
        limited = client.get("/v2/me", headers=ALICE)
        assert limited.status_code == 429 and limited.headers["X-RateLimit-Remaining"] == "0"
    assert len(on_loop) >= 3 and not any(on_loop)


def test_cors_allowlist(api: TestClient) -> None:
    allowed = api.options(
        "/v2/sessions",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    for origin in ("https://evil.example", "https://vibespace-web.web.app", "https://vibespace-app.web.app"):
        denied = api.options("/v2/sessions", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in denied.headers
    res = api.get("/v2/moods", headers={"Origin": "http://localhost:5173"})
    assert "X-Request-ID" in res.headers["access-control-expose-headers"]


def test_cors_allows_the_guest_session_header(api: TestClient) -> None:
    """The web app sends tonight's guest session id as ``X-Session-ID``; a cross-origin preflight must allow it."""
    res = api.options(
        "/api/recommendations",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-request-id,x-session-id",
        },
    )
    assert res.status_code == 200
    assert "x-session-id" in res.headers["access-control-allow-headers"].lower()


def test_catalog_reloads_when_a_new_version_is_current(api: TestClient, v2: V2Services, repo: MemoryRepository) -> None:
    v2.settings.catalog_refresh_seconds = 0
    repo.catalog_version = "fixture-2"
    repo.movies.loc[repo.movies["movie_id"] == 1, "title"] = "Renamed"
    start(api)
    assert v2.catalog.version == "fixture-2"
    assert api.get("/v2/health").json()["catalog_version"] == "fixture-2"


def test_catalog_check_failure_keeps_snapshot(api: TestClient, v2: V2Services, repo: MemoryRepository) -> None:
    v2.settings.catalog_refresh_seconds = 0

    async def broken() -> str:
        raise ConnectionError("db down")

    repo.current_catalog_version = broken  # type: ignore[method-assign]
    assert api.post("/v2/sessions", json={"mood": "cozy"}, headers=ALICE).status_code == 201
    assert v2.catalog.version == "fixture-1"


def test_openapi_documents_bearer_auth_and_errors(api: TestClient) -> None:
    spec = api.get("/openapi.json").json()
    assert spec["info"]["version"] == "2.0.0"
    swipe = spec["paths"]["/v2/sessions/{session_id}/swipes"]["post"]
    assert {"401", "404", "409", "422", "429"} <= set(swipe["responses"])
    assert swipe["security"] == [{"HTTPBearer": []}]
    assert "/predict" in spec["paths"] and "/v2/health" in spec["paths"]


def test_unknown_query_parameters_are_rejected(api: TestClient) -> None:
    res = api.get("/v2/me/likes?pagesize=5", headers=ALICE)
    assert res.status_code == 422 and res.json()["error"]["code"] == "validation_error"
    assert res.json()["error"]["details"] == [{"loc": ["query", "pagesize"], "msg": "unknown query parameter"}]
    assert api.get("/v2/me/likes?page_size=5", headers=ALICE).status_code == 200
    assert api.get("/v2/moods?x=1").status_code == 422


async def test_first_catalog_check_runs_right_after_boot(
    v2: V2Services, repo: MemoryRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """time.monotonic() starts near 0 on a freshly booted machine (CI runners): the first check must still run."""
    import app.v2.service as service_module

    monkeypatch.setattr(service_module.time, "monotonic", lambda: 5.0)
    assert len(v2.catalog) == 0  # not started
    catalog = await v2.fresh_catalog()
    assert catalog.version == repo.catalog_version and len(catalog) > 0
