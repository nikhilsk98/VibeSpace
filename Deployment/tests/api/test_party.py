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
    assert party["status"] == "matched" and party["match"]["movie"]["id"] != a  # Nisha passed on a: a veto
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


# ---------------------------------------------------------------------------- full version: different tastes
def test_bridge_cards_are_marked_once_anyone_swiped(client: TestClient, monkeypatch: Any) -> None:
    import app.api.party as party_mod

    monkeypatch.setattr(party_mod, "BRIDGE_CARD_FLOOR", 0)  # the fixture catalog's match % are low
    host = create(client)
    guest = join(client, host["code"])
    assert not any(c["bridge"] for c in cards(client, host["code"], host["token"], count=8))  # nobody swiped yet
    for c in cards(client, host["code"], host["token"], count=2):
        swipe(client, host["code"], host["token"], c["id"], "like")
    for c in cards(client, host["code"], guest["token"], count=2):
        swipe(client, host["code"], guest["token"], c["id"], "pass")
    deck = cards(client, host["code"], guest["token"], count=8)
    bridges = [i for i, c in enumerate(deck) if c["bridge"]]
    assert bridges and all(not deck[i]["liked_by"] for i in bridges)
    assert len({c["id"] for c in deck}) == len(deck)


def test_taste_gap_and_suggest_reveal(client: TestClient, monkeypatch: Any) -> None:
    import app.api.party as party_mod

    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    state = client.get(f"/api/party/{code}", headers=h(host["token"])).json()
    assert state["taste_gap"] is None and state["suggest_reveal"] is False
    monkeypatch.setattr(party_mod, "GAP_MIN_SWIPES", 1)
    monkeypatch.setattr(party_mod, "STUCK_SWIPES", 2)
    a, b, c, d = (x["id"] for x in cards(client, code, host["token"], count=4))
    swipe(client, code, host["token"], a, "like")
    swipe(client, code, host["token"], b, "like")
    swipe(client, code, guest["token"], c, "pass")
    state = swipe(client, code, guest["token"], d, "pass")
    assert state["taste_gap"] in ("close", "far") and state["suggest_reveal"] is True
    monkeypatch.setattr(party_mod, "GAP_FAR", -1.0)
    assert client.get(f"/api/party/{code}", headers=h(host["token"])).json()["taste_gap"] == "far"
    monkeypatch.setattr(party_mod, "GAP_FAR", 10.0)
    assert client.get(f"/api/party/{code}", headers=h(host["token"])).json()["taste_gap"] == "close"


def test_quick_vote_most_votes_win_and_ties_go_to_the_better_pick(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    for x in cards(client, code, host["token"], count=3):
        swipe(client, code, host["token"], x["id"], "like")
    swipe(client, code, guest["token"], cards(client, code, guest["token"], count=4)[-1]["id"], "pass")
    assert client.post(f"/api/party/{code}/vote/start", headers=h(guest["token"])).status_code == 403
    res = client.post(f"/api/party/{code}/vote/start", headers=h(host["token"]))
    assert res.status_code == 200, res.text
    party = res.json()["party"]
    assert party["status"] == "voting" and party["match"] is None
    options = [o["movie"]["id"] for o in party["vote"]["options"]]
    assert 1 <= len(options) <= 3 and party["vote"]["votes_cast"] == 0 and party["vote"]["members_total"] == 2
    bad = client.post(f"/api/party/{code}/vote", json={"movie_id": 999999}, headers=h(host["token"]))
    assert bad.status_code == 422
    first = client.post(f"/api/party/{code}/vote", json={"movie_id": options[-1]}, headers=h(host["token"]))
    assert first.json()["party"]["vote"]["your_vote"] == options[-1]
    assert first.json()["party"]["vote"]["votes_cast"] == 1
    # host changes their mind; then a 1-1 tie goes to the better group pick (the first option)
    client.post(f"/api/party/{code}/vote", json={"movie_id": options[0]}, headers=h(host["token"]))
    other = options[1] if len(options) > 1 else options[0]
    done = client.post(f"/api/party/{code}/vote", json={"movie_id": other}, headers=h(guest["token"])).json()["party"]
    assert done["status"] == "matched" and done["match"]["vote_winner"] is True
    assert done["match"]["movie"]["id"] == options[0]
    late = client.post(f"/api/party/{code}/vote", json={"movie_id": options[0]}, headers=h(guest["token"]))
    assert late.status_code == 409


def test_a_vetoed_pick_is_a_compromise(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    movie = cards(client, code, host["token"], count=1)[0]["id"]
    swipe(client, code, host["token"], movie, "like")
    swipe(client, code, guest["token"], movie, "pass")
    party = client.post(f"/api/party/{code}/reveal", headers=h(host["token"])).json()["party"]
    if party["match"]["movie"]["id"] == movie:
        assert party["match"]["perfect"] is False
    assert isinstance(party["match"]["perfect"], bool) and party["match"]["vote_winner"] is False


def test_host_ends_the_party_for_everyone(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    assert client.post(f"/api/party/{code}/close", headers=h(guest["token"])).status_code == 403
    res = client.post(f"/api/party/{code}/close", headers=h(host["token"]))
    assert res.status_code == 200 and res.json()["party"]["status"] == "closed"
    assert client.get(f"/api/party/{code}", headers=h(guest["token"])).json()["status"] == "closed"
    for path, body in (
        (f"/api/party/{code}/cards", {}),
        (f"/api/party/{code}/swipes", {"movie_id": 1, "action": "like"}),
    ):
        r = client.post(path, json=body, headers=h(guest["token"]))
        assert r.status_code == 409 and r.json()["error"]["code"] == "party_closed"
    assert client.post(f"/api/party/{code}/join", json={"name": "Late"}).json()["error"]["code"] == "party_closed"


def test_party_swipes_stay_out_of_the_solo_swipe_logs(client: TestClient, log_stream: Any) -> None:
    from tests.api.conftest import logs

    host = create(client)
    movie = cards(client, host["code"], host["token"], count=1)[0]["id"]
    swipe(client, host["code"], host["token"], movie, "like")
    lines = logs(log_stream)
    party_lines = [x for x in lines if x.get("event") == "party_swipe"]
    assert party_lines and party_lines[0]["kind"] == "party" and party_lines[0]["movie_id"] == movie
    assert host["code"] not in str(party_lines[0])
    assert not [x for x in lines if x.get("event") == "swipe"]


# ---------------------------------------------------------------------------- review fixes (regressions)
def two_with_votes(client: TestClient) -> tuple[dict[str, Any], dict[str, Any], str]:
    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    for x in cards(client, code, host["token"], count=3):
        swipe(client, code, host["token"], x["id"], "like")
    swipe(client, code, guest["token"], cards(client, code, guest["token"], count=4)[-1]["id"], "pass")
    return host, guest, code


def test_swipes_outweigh_the_model_in_the_percents(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    movie = cards(client, host["code"], host["token"], count=1)[0]["id"]
    swipe(client, host["code"], host["token"], movie, "like")
    party = swipe(client, host["code"], guest["token"], movie, "superlike")
    rows = {m["name"]: m["percent"] for m in party["match"]["members"]}
    assert rows["Nikhil"] >= 70 and rows["Nisha"] >= 80 and party["match"]["group_percent"] >= 70
    assert party["match"]["perfect"] is True


def test_a_pass_always_counts_as_a_low_match(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    movie = cards(client, host["code"], host["token"], count=1)[0]["id"]
    swipe(client, host["code"], host["token"], movie, "like")
    swipe(client, host["code"], guest["token"], movie, "pass")
    party = client.post(f"/api/party/{host['code']}/reveal", headers=h(host["token"])).json()["party"]
    pick = party["match"]
    if pick["movie"]["id"] == movie:
        assert {m["name"]: m["percent"] for m in pick["members"]}["Nisha"] <= 35 and pick["perfect"] is False


def test_a_movie_somebody_liked_beats_an_unswiped_bridge(client: TestClient, monkeypatch: Any) -> None:
    import app.api.party as party_mod

    monkeypatch.setattr(party_mod, "BRIDGE_PICK_FLOOR", 0)  # let every bridge compete
    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    liked = cards(client, code, host["token"], count=1)[0]["id"]
    swipe(client, code, host["token"], liked, "like")
    swipe(client, code, guest["token"], cards(client, code, guest["token"], count=4)[-1]["id"], "pass")
    party = client.post(f"/api/party/{code}/reveal", headers=h(host["token"])).json()["party"]
    assert party["match"]["movie"]["id"] == liked


def test_a_later_unanimous_like_replaces_a_compromise(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    first = cards(client, code, host["token"], count=1)[0]["id"]
    swipe(client, code, host["token"], first, "like")
    swipe(client, code, guest["token"], cards(client, code, guest["token"], count=4)[-1]["id"], "pass")
    revealed = client.post(f"/api/party/{code}/reveal", headers=h(host["token"])).json()["party"]
    assert revealed["status"] == "matched" and revealed["match"]["everyone_liked"] is False
    both = [c["id"] for c in cards(client, code, host["token"], count=4) if c["id"] != first][0]
    swipe(client, code, host["token"], both, "like")
    party = swipe(client, code, guest["token"], both, "like")
    assert party["match"]["movie"]["id"] == both and party["match"]["everyone_liked"] is True


def test_status_guards_reveal_and_vote_never_overwrite_each_other(client: TestClient) -> None:
    host, _, code = two_with_votes(client)
    assert client.post(f"/api/party/{code}/vote/start", headers=h(host["token"])).status_code == 200
    assert client.post(f"/api/party/{code}/vote/start", headers=h(host["token"])).status_code == 409
    assert client.post(f"/api/party/{code}/reveal", headers=h(host["token"])).status_code == 409
    state = client.get(f"/api/party/{code}", headers=h(host["token"])).json()
    assert state["status"] == "voting"


def test_someone_who_never_swiped_does_not_block_the_vote_and_late_joiners_dont_either(client: TestClient) -> None:
    host, guest, code = two_with_votes(client)
    idle = join(client, code, "Idle")  # joined, never swiped
    party = client.post(f"/api/party/{code}/vote/start", headers=h(host["token"])).json()["party"]
    assert party["vote"]["members_total"] == 2
    late = join(client, code, "Late")
    option = party["vote"]["options"][0]["movie"]["id"]
    client.post(f"/api/party/{code}/vote", json={"movie_id": option}, headers=h(host["token"]))
    done = client.post(f"/api/party/{code}/vote", json={"movie_id": option}, headers=h(guest["token"])).json()
    assert done["party"]["status"] == "matched" and done["party"]["match"]["vote_winner"] is True
    assert idle["token"] and late["token"]


def test_host_can_finish_a_vote_early(client: TestClient) -> None:
    host, guest, code = two_with_votes(client)
    party = client.post(f"/api/party/{code}/vote/start", headers=h(host["token"])).json()["party"]
    assert client.post(f"/api/party/{code}/vote/finish", headers=h(host["token"])).status_code == 409  # no votes
    option = party["vote"]["options"][-1]["movie"]["id"]
    client.post(f"/api/party/{code}/vote", json={"movie_id": option}, headers=h(guest["token"]))
    assert client.post(f"/api/party/{code}/vote/finish", headers=h(guest["token"])).status_code == 403
    res = client.post(f"/api/party/{code}/vote/finish", headers=h(host["token"]))
    assert res.status_code == 200 and res.json()["party"]["match"]["movie"]["id"] == option


def test_leaving_removes_the_member(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    assert client.post(f"/api/party/{code}/leave", headers=h(host["token"])).status_code == 409
    res = client.post(f"/api/party/{code}/leave", headers=h(guest["token"]))
    assert res.status_code == 200 and res.json() == {"left": True, "members": 1}
    assert client.get(f"/api/party/{code}", headers=h(guest["token"])).status_code == 401
    names = [m["name"] for m in client.get(f"/api/party/{code}", headers=h(host["token"])).json()["members"]]
    assert names == ["Nikhil"]


def test_unknown_movies_and_closed_votes(client: TestClient) -> None:
    host, guest, code = two_with_votes(client)
    bad = client.post(
        f"/api/party/{code}/swipes", json={"movie_id": 999999, "action": "like"}, headers=h(host["token"])
    )
    assert bad.status_code == 404
    client.post(f"/api/party/{code}/vote/start", headers=h(host["token"]))
    client.post(f"/api/party/{code}/close", headers=h(host["token"]))
    late = client.post(f"/api/party/{code}/vote", json={"movie_id": 1}, headers=h(guest["token"]))
    assert late.status_code == 409 and late.json()["error"]["code"] == "party_closed"


def test_a_late_voter_counts_in_the_progress_and_the_result(client: TestClient) -> None:
    host, guest, code = two_with_votes(client)
    party = client.post(f"/api/party/{code}/vote/start", headers=h(host["token"])).json()["party"]
    options = [o["movie"]["id"] for o in party["vote"]["options"]]
    late = join(client, code, "Late")
    first = client.post(f"/api/party/{code}/vote", json={"movie_id": options[-1]}, headers=h(late["token"]))
    vote = first.json()["party"]["vote"]
    assert (vote["votes_cast"], vote["members_total"]) == (1, 3)
    client.post(f"/api/party/{code}/vote", json={"movie_id": options[-1]}, headers=h(host["token"]))
    done = client.post(f"/api/party/{code}/vote", json={"movie_id": options[0]}, headers=h(guest["token"])).json()
    assert done["party"]["status"] == "matched" and done["party"]["match"]["movie"]["id"] == options[-1]


def test_a_vote_result_is_not_replaced_by_a_later_common_like(client: TestClient) -> None:
    host, guest, code = two_with_votes(client)
    party = client.post(f"/api/party/{code}/vote/start", headers=h(host["token"])).json()["party"]
    option = party["vote"]["options"][0]["movie"]["id"]
    client.post(f"/api/party/{code}/vote", json={"movie_id": option}, headers=h(host["token"]))
    client.post(f"/api/party/{code}/vote", json={"movie_id": option}, headers=h(guest["token"]))
    both = [c["id"] for c in cards(client, code, host["token"], count=6) if c["id"] != option][0]
    swipe(client, code, host["token"], both, "like")
    after = swipe(client, code, guest["token"], both, "like")
    assert after["match"]["movie"]["id"] == option and after["match"]["vote_winner"] is True


def test_undo_takes_back_the_last_swipe(client: TestClient) -> None:
    host = create(client)
    guest = join(client, host["code"])
    code = host["code"]
    assert client.post(f"/api/party/{code}/undo", headers=h(host["token"])).status_code == 409  # nothing yet
    a, b = (c["id"] for c in cards(client, code, host["token"], count=2))
    swipe(client, code, host["token"], a, "like")
    swipe(client, code, host["token"], b, "pass")
    res = client.post(f"/api/party/{code}/undo", headers=h(host["token"]))
    assert res.status_code == 200 and res.json()["movie_id"] == b
    me = res.json()["party"]["members"][0]
    assert (me["swipes"], me["likes"]) == (1, 1)
    assert b in [c["id"] for c in cards(client, code, host["token"], count=10)]  # the card can come back
    # the group pick can't be undone
    swipe(client, code, guest["token"], a, "like")
    blocked = client.post(f"/api/party/{code}/undo", headers=h(guest["token"]))
    assert blocked.status_code == 409 and "group pick" in blocked.json()["error"]["message"]
