"""/api/party end to end on fakes: create, join, cards with liked_by, instant group match, host reveal, errors."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.api.party import MAX_MEMBERS


def create(client: TestClient, name: str = "Nikhil", **over: Any) -> dict[str, Any]:
    res = client.post("/api/party", json={"moods": ["cozy"], "name": name, **over})
    assert res.status_code == 201, res.text
    return res.json()


def join(client: TestClient, code: str, name: str = "Nisha") -> dict[str, Any]:
    res = client.post(f"/api/party/{code}/join", json={"name": name})
    assert res.status_code == 200, res.text
    return res.json()


def h(token: str) -> dict[str, str]:
    return {"X-Party-Token": token}


def cards(client: TestClient, code: str, token: str, **body: Any) -> list[dict[str, Any]]:
    res = client.post(f"/api/party/{code}/cards", json=body, headers=h(token))
    assert res.status_code == 200, res.text
    return res.json()["cards"]


def swipe(client: TestClient, code: str, token: str, movie_id: int, action: str) -> dict[str, Any]:
    res = client.post(f"/api/party/{code}/swipes", json={"movie_id": movie_id, "action": action}, headers=h(token))
    assert res.status_code == 200, res.text
    return res.json()["party"]


def test_create_and_join_show_members(client: TestClient) -> None:
    host = create(client)
    assert len(host["code"]) == 6 and host["token"]
    party = host["party"]
    assert party["status"] == "open" and party["host_member_id"] == host["member_id"] == party["you"]
    assert [(m["name"], m["is_host"], m["is_you"]) for m in party["members"]] == [("Nikhil", True, True)]

    guest = join(client, host["code"].lower(), "  Nisha   K ")
    names = [(m["name"], m["is_host"], m["is_you"]) for m in guest["party"]["members"]]
    assert names == [("Nikhil", True, False), ("Nisha K", False, True)]

    res = client.get(f"/api/party/{host['code']}", headers=h(host["token"]))
    assert res.status_code == 200 and res.headers["Cache-Control"] == "no-store"
    assert [m["name"] for m in res.json()["members"]] == ["Nikhil", "Nisha K"]


def test_cards_are_solo_cards_and_skip_swiped_and_queued(client: TestClient) -> None:
    host = create(client)
    first = cards(client, host["code"], host["token"], count=6)
    assert first and {"id", "title", "match_percent", "providers", "liked_by"} <= set(first[0])
    assert all(c["liked_by"] == [] for c in first)
    swipe(client, host["code"], host["token"], first[0]["id"], "pass")
    nxt = cards(client, host["code"], host["token"], count=6, queued=[c["id"] for c in first[1:]])
    assert not {c["id"] for c in nxt} & {c["id"] for c in first}


def test_friends_likes_are_shown_with_names(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    liked = cards(client, host["code"], host["token"], count=3)[0]["id"]
    swipe(client, host["code"], host["token"], liked, "like")
    deck = cards(client, host["code"], guest["token"], count=6)
    shared = [c for c in deck if c["id"] == liked]
    assert shared and shared[0]["liked_by"] == ["Nikhil"]
    assert deck.index(shared[0]) == 2  # every third card


def test_everyone_liking_a_movie_is_an_instant_group_match(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    movie = cards(client, host["code"], host["token"], count=3)[0]["id"]
    assert swipe(client, host["code"], host["token"], movie, "like")["status"] == "open"
    party = swipe(client, host["code"], guest["token"], movie, "superlike")
    assert party["status"] == "matched"
    match = party["match"]
    assert match["movie"]["id"] == movie and match["everyone_liked"] is True
    assert 0 <= match["group_percent"] <= 100 and match["movie"]["match_percent"] == match["group_percent"]
    assert [(m["name"], m["action"]) for m in match["members"]] == [("Nikhil", "like"), ("Nisha", "superlike")]
    # every member sees the same pick
    seen_by_host = client.get(f"/api/party/{host['code']}", headers=h(host["token"])).json()
    assert seen_by_host["status"] == "matched" and seen_by_host["match"]["movie"]["id"] == movie


def test_host_reveal_prefers_the_movie_nobody_vetoed(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    a, b = (c["id"] for c in cards(client, host["code"], host["token"], count=2))
    swipe(client, host["code"], host["token"], a, "superlike")
    swipe(client, host["code"], host["token"], b, "like")
    swipe(client, host["code"], guest["token"], a, "pass")  # a veto: -30 for Nisha
    forbidden = client.post(f"/api/party/{host['code']}/reveal", headers=h(guest["token"]))
    assert forbidden.status_code == 403
    res = client.post(f"/api/party/{host['code']}/reveal", headers=h(host["token"]))
    assert res.status_code == 200, res.text
    party = res.json()["party"]
    assert party["status"] == "matched" and party["match"]["movie"]["id"] == b
    assert party["match"]["everyone_liked"] is False
    assert all(r["group_percent"] >= 60 for r in party["runners_up"])


def test_reveal_needs_a_like(client: TestClient) -> None:
    host = create(client)
    res = client.post(f"/api/party/{host['code']}/reveal", headers=h(host["token"]))
    assert res.status_code == 404 and res.json()["error"]["code"] == "no_candidates"


def test_seen_movies_never_win(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    movie = cards(client, host["code"], host["token"], count=1)[0]["id"]
    swipe(client, host["code"], host["token"], movie, "like")
    party = swipe(client, host["code"], guest["token"], movie, "seen")
    assert party["status"] == "open"
    res = client.post(f"/api/party/{host['code']}/reveal", headers=h(host["token"]))
    assert res.status_code == 404


def test_a_replayed_swipe_keeps_the_first_answer(client: TestClient) -> None:
    host = create(client)
    movie = cards(client, host["code"], host["token"], count=1)[0]["id"]
    swipe(client, host["code"], host["token"], movie, "like")
    party = swipe(client, host["code"], host["token"], movie, "pass")
    assert party["members"][0]["swipes"] == 1 and party["members"][0]["likes"] == 1


def test_errors(client: TestClient) -> None:
    host = create(client)
    code = host["code"]
    assert client.get(f"/api/party/{code}").status_code == 401
    assert client.get(f"/api/party/{code}", headers=h("nope")).status_code == 401
    assert client.get("/api/party/ZZZZZZ", headers=h(host["token"])).status_code == 404
    assert client.post("/api/party/ZZZZZZ/join", json={"name": "A"}).status_code == 404
    assert client.post("/api/party", json={"moods": [], "name": "A"}).status_code == 422
    assert client.post("/api/party", json={"moods": ["cozy"], "name": "   "}).status_code == 422
    assert client.post(f"/api/party/{code}/join", json={"name": "A", "extra": 1}).status_code == 422
    bad = client.post(f"/api/party/{code}/swipes", json={"movie_id": 1, "action": "meh"}, headers=h(host["token"]))
    assert bad.status_code == 422
    for i in range(MAX_MEMBERS - 1):
        join(client, code, f"Friend {i}")
    full = client.post(f"/api/party/{code}/join", json={"name": "Late"})
    assert full.status_code == 409 and full.json()["error"]["code"] == "party_full"
