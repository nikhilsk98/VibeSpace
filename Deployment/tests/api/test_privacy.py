"""One account never reads or changes another account's data: not through the routes, not through a live session id
and not through a cache (every signed-in response is ``private, no-store`` and varies by ``Authorization``)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import session
from tests.v2.fakes import token

ALICE = token("alice", "Alice")
BOB = token("bob", "Bob")


def ids(client: TestClient, n: int = 8) -> list[int]:
    res = client.post("/api/recommendations", json=session(count=n))
    assert res.status_code == 200, res.text
    return [c["id"] for c in res.json()["cards"]]


def alice_night(client: TestClient) -> list[int]:
    """Alice: a guest night synced at sign-in, live swipes, a seen answer, a saved movie, a match and settings."""
    m = ids(client)
    synced = {
        "moods": ["cozy"],
        "guest_sync": True,
        "swipes": [{"movie_id": m[0], "action": "superlike"}],
        "seen": [{"id": m[1], "rating": "loved"}],
        "match": {"movie_id": m[0], "moods": ["cozy"], "match_percent": 93},
    }
    assert client.post("/api/swipes", headers=ALICE, json=synced).json()["synced"] is True
    live = {"moods": ["cozy"], "swipes": [{"movie_id": m[2], "action": "like"}, {"movie_id": m[3], "action": "pass"}]}
    assert client.post("/api/swipes", headers=ALICE, json=live).status_code == 200
    assert client.post("/api/saved", headers=ALICE, json={"movie_id": m[4]}).status_code == 201
    assert client.post("/api/seen", headers=ALICE, json={"movie_id": m[5], "rating": "not_for_me"}).status_code == 204
    assert client.put("/api/me", headers=ALICE, json={"services": [8], "theme": "light"}).status_code == 200
    return m[:6]


def test_bob_reads_none_of_alices_data(client: TestClient) -> None:
    alice = alice_night(client)
    # Alice's own reads first, so anything cached by them would be in place for Bob's
    assert client.get("/api/saved", headers=ALICE).json()["items"]
    assert client.get("/api/history", headers=ALICE).json()["items"]

    me = client.get("/api/me", headers=BOB).json()
    assert me["display_name"] == "Bob" and me["services"] == [] and me["theme"] == "dark"
    assert client.get("/api/saved", headers=BOB).json()["items"] == []
    assert client.get("/api/history", headers=BOB).json()["items"] == []
    # Alice's swipes, seen answers and matches never shape or shrink Bob's deck
    bob_deck = client.post("/api/recommendations", headers=BOB, json=session(count=30)).json()["cards"]
    guest_deck = client.post("/api/recommendations", json=session(count=30)).json()["cards"]
    assert [c["id"] for c in bob_deck] == [c["id"] for c in guest_deck]
    # Bob cannot remove Alice's saved movie, and Bob's guest sync is his own (Alice's flag does not block it)
    assert client.delete(f"/api/saved/{alice[4]}", headers=BOB).status_code == 404
    assert any(s["movie"]["id"] == alice[4] for s in client.get("/api/saved", headers=ALICE).json()["items"])
    body = {"moods": ["cozy"], "guest_sync": True, "swipes": [{"movie_id": alice[0], "action": "like"}]}
    assert client.post("/api/swipes", headers=BOB, json=body).json() == {"stored": 1, "synced": True}
    # Bob clearing or resetting touches only Bob
    assert client.delete("/api/swipes/tonight", headers=BOB).status_code == 204
    assert client.delete("/api/me/taste", headers=BOB).status_code == 204
    history = client.get("/api/history", headers=ALICE).json()["items"]
    assert [h["movie"]["id"] for h in history] == [alice[0]]
    assert client.get("/api/me", headers=ALICE).json()["theme"] == "light"


def test_interleaved_requests_never_cross(client: TestClient) -> None:
    """Alternating callers on one client (one connection pool, one process): each sees only their own list."""
    m = ids(client)
    client.post("/api/saved", headers=ALICE, json={"movie_id": m[0]})
    client.post("/api/saved", headers=BOB, json={"movie_id": m[1]})
    for _ in range(3):
        for who, mine in ((ALICE, m[0]), (BOB, m[1])):
            got = [s["movie"]["id"] for s in client.get("/api/saved", headers=who).json()["items"]]
            assert got == [mine]


def test_a_live_session_id_is_useless_to_another_account(client: TestClient) -> None:
    res = client.post("/v2/sessions", json={"mood": "cozy"}, headers=ALICE)
    assert res.status_code == 201, res.text
    sid = res.json()["session_id"]
    assert client.get(f"/v2/sessions/{sid}/cards", headers=BOB).status_code == 404
    movie = res.json()["cards"][0]["movie_id"]
    swipe = client.post(f"/v2/sessions/{sid}/swipes", json={"movie_id": movie, "action": "love"}, headers=BOB)
    assert swipe.status_code == 404
    assert client.get(f"/v2/sessions/{sid}/cards", headers=ALICE).status_code == 200


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("get", "/api/me", None),
        ("get", "/api/saved", None),
        ("get", "/api/history", None),
        ("post", "/api/swipes", {"moods": ["cozy"], "swipes": [{"movie_id": 2, "action": "like"}]}),
        ("post", "/api/recommendations", session(count=3)),
        ("post", "/api/match", session(liked=[2, 3])),
        ("get", "/api/moods", None),
    ],
)
def test_signed_in_responses_are_never_cached(client: TestClient, method: str, path: str, body: Any) -> None:
    res = client.request(method.upper(), path, headers=ALICE, json=body)
    assert res.status_code < 400, res.text
    assert res.headers["Cache-Control"] == "private, no-store"
    assert "Authorization" in res.headers["Vary"]


def test_guest_reads_stay_cacheable_but_vary_by_authorization(client: TestClient) -> None:
    res = client.get("/api/moods")
    assert res.headers["Cache-Control"] == "public, max-age=3600"
    assert "Authorization" in res.headers["Vary"]
    assert "private" not in client.post("/api/recommendations", json=session(count=3)).headers.get("Cache-Control", "")
