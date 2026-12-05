"""API v2 end to end on the real stack: Postgres + pgvector, Redis and Firebase ID tokens from the Auth emulator."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from redis.asyncio import Redis

from app.logging_utils import JsonLogger
from app.main import create_app
from app.v2.auth import FirebaseVerifier
from app.v2.config import load_v2_settings
from app.v2.errors import ApiError
from app.v2.store import SessionStore
from tests.integration.conftest import EMULATOR, EMULATOR_PROJECT, REDIS_URL, emulator_token
from tests.v2.test_platform import session_state


@pytest.fixture
def stack(migrated: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    env = {
        "DATABASE_URL": migrated,
        "REDIS_URL": REDIS_URL,
        "FIREBASE_AUTH_EMULATOR_HOST": EMULATOR,
        "FIREBASE_PROJECT_ID": EMULATOR_PROJECT,
        "VIBESPACE_ENV": "test",
        "VIBESPACE_V1": "off",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    import io

    app = create_app(log=JsonLogger(stream=io.StringIO()), v2_settings=load_v2_settings())
    with TestClient(app) as client:
        yield client


def test_full_flow_with_emulator_tokens(stack: TestClient) -> None:
    ana = {"Authorization": f"Bearer {emulator_token('it-ana', 'Ana')}"}
    ben = {"Authorization": f"Bearer {emulator_token('it-ben')}"}
    health = stack.get("/v2/health").json()
    assert health["status"] == "ok" and health["catalog_size"] == 240 and health["retriever"] == ["dna_knn"]
    assert stack.get("/health").json()["model_version"] == "v1-disabled"

    session = stack.post("/v2/sessions", json={"mood": "cozy", "k": 5}, headers=ana)
    assert session.status_code == 201, session.text
    body = session.json()
    sid, first = body["session_id"], body["cards"][0]["movie_id"]
    assert len(body["cards"]) == 5 and body["meta"]["retrievers"] == ["dna_knn"]
    swipe = stack.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": first, "action": "love"}, headers=ana)
    assert swipe.status_code == 200 and swipe.json()["swipe"]["profile_likes"] == 1
    assert first not in [c["movie_id"] for c in swipe.json()["cards"]]
    me = stack.get("/v2/me", headers=ana).json()
    assert me["display_name"] == "Ana" and me["profile"]["n_likes"] == 1
    likes = stack.get("/v2/me/likes", headers=ana).json()
    assert [i["movie_id"] for i in likes["items"]] == [first]

    room = stack.post("/v2/rooms", json={"mood": "laugh_out_loud", "k": 4}, headers=ana).json()
    assert stack.post(f"/v2/rooms/{room['code']}/join", headers=ben).status_code == 200
    pick = room["cards"][0]["movie_id"]
    for who in (ana, ben):
        stack.post(f"/v2/rooms/{room['code']}/swipes", json={"movie_id": pick, "action": "like"}, headers=who)
    results = stack.get(f"/v2/rooms/{room['code']}/results", headers=ben).json()
    assert results["match_found"] and results["results"][0]["movie_id"] == pick

    assert stack.get("/v2/me", headers={"Authorization": "Bearer not-a-token"}).status_code == 401
    assert stack.delete("/v2/me", headers=ana).status_code == 204
    assert stack.get("/v2/me", headers=ana).json()["profile"]["n_likes"] == 0
    stack.delete("/v2/me", headers=ben)


def test_emulator_token_verification() -> None:
    verifier = FirebaseVerifier(EMULATOR_PROJECT, EMULATOR, app_name="vibespace-it")
    user = asyncio.run(verifier.verify(emulator_token("it-verify", "Vera")))
    assert user.uid and user.name == "Vera" and user.sign_in_provider == "password"
    with pytest.raises(ApiError) as err:
        asyncio.run(verifier.verify("eyJhbGciOiJub25lIn0.e30."))
    assert err.value.status == 401


def test_store_on_real_redis() -> None:
    async def run() -> None:
        redis = Redis.from_url(REDIS_URL, decode_responses=True)
        store = SessionStore(redis, ttl_seconds=30, prefix="vs-it")
        await store.put_session(session_state("it-1"))

        async def swipe(i: int) -> None:
            await store.update_session("it-1", lambda s: s.apply(i, "like", s.vector))

        await asyncio.gather(*(swipe(i) for i in range(10)))
        state = await store.get_session("it-1")
        assert state is not None and sorted(state.liked) == list(range(10))
        assert 0 < await redis.ttl("vs-it:session:it-1") <= 30
        await store.delete_sessions(["it-1"])
        await redis.aclose()

    asyncio.run(run())
