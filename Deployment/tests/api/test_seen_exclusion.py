"""Seen-it never comes back: one shared exclusion rule (app/exclusion.py) across every endpoint that suggests movies."""

from __future__ import annotations

import random
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.exclusion import excluded_ids, match_pool, suggestable
from tests.api.conftest import session
from tests.v2.fakes import token

ALICE = token("alice", "Alice")


def post(client: TestClient, path: str, **over: Any) -> dict[str, Any]:
    res = client.post(path, json=session(**over))
    assert res.status_code == 200, res.text
    return res.json()


def suggested(client: TestClient, **over: Any) -> set[int]:
    """Every id any suggesting endpoint returns for this session."""
    ids = {c["id"] for c in post(client, "/api/recommendations", count=20, **over)["cards"]}
    body = post(client, "/api/match", **over)
    liked_tonight = {*over.get("liked", []), *over.get("superliked", [])}
    seen_ids = {s["id"] for s in over.get("seen", [])}
    winner = body["movie"]["id"]
    runners = {r["id"] for r in body["runners_up"]}
    # the match may be one of tonight's likes (match policy); nothing else it returns may be excluded
    ids |= {m for m in {winner, *runners} if m not in liked_tonight}
    assert winner not in seen_ids and not runners & seen_ids
    anchor = next(iter(ids)) if ids else 2
    details = post(client, f"/api/movies/{anchor}", **over)
    ids |= {c["id"] for c in details["more_like_this"]}
    ids |= {c["id"] for c in post(client, f"/api/movies/{anchor}/similar", **over)["cards"]}
    return ids


# ---------------------------------------------------------------------------- the shared rule
def test_excluded_ids_covers_every_source() -> None:
    got = excluded_ids(liked=[1], superliked=[2], passed=[3], seen=[4], earlier=[5], stored=[6], seed=7)
    assert got == {1, 2, 3, 4, 5, 6, 7}
    assert excluded_ids() == set()


def test_suggestable_drops_excluded_and_repeats_in_order() -> None:
    assert suggestable([5, 1, 2, 5, 3], {1}) == [5, 2, 3]
    assert suggestable([(5, 0.1), (1, 0.2)], {5}, key=lambda t: t[0]) == [(1, 0.2)]


def test_match_pool_never_offers_seen_or_earlier_and_fresh_mode_is_empty() -> None:
    positives = [(1, "superliked"), (2, "liked"), (3, "liked")]
    assert match_pool(positives, seen=[2], earlier=[3]) == [(1, "superliked")]
    assert match_pool(positives, seen=[], pool="fresh") == []


# ---------------------------------------------------------------------------- endpoints
def test_seen_it_never_returns_anywhere(client: TestClient) -> None:
    first = [c["id"] for c in post(client, "/api/recommendations", count=12)["cards"]]
    seen = [{"id": m, "rating": r} for m, r in zip(first[:3], [None, "loved", "not_for_me"], strict=True)]
    over = {"liked": first[3:5], "superliked": first[5:6], "passed": first[6:8], "seen": seen}
    assert not suggested(client, **over) & {*first[:3], *first[6:8]}


def test_earlier_evenings_are_excluded_for_guests(client: TestClient) -> None:
    first = [c["id"] for c in post(client, "/api/recommendations", count=10)["cards"]]
    nxt = suggested(client, moods=["hyped"], exclude=first)
    assert not nxt & set(first)


def test_seed_movie_is_never_suggested_back(client: TestClient) -> None:
    base = [c["id"] for c in post(client, "/api/recommendations", count=5)["cards"]]
    seeded = post(client, "/api/recommendations", count=20, seed_movie_id=base[0])
    assert base[0] not in {c["id"] for c in seeded["cards"]}


def test_match_fill_in_and_runners_up_are_fresh(client: TestClient) -> None:
    first = [c["id"] for c in post(client, "/api/recommendations", count=10)["cards"]]
    body = post(client, "/api/match", liked=first[:1], passed=first[1:4], seen=[{"id": first[4], "rating": "loved"}])
    returned = {body["movie"]["id"], *(r["id"] for r in body["runners_up"])}
    assert body["movie"]["id"] == first[0] and not returned & set(first[1:5]) and len(returned) == 4


def test_match_pool_fresh_picks_an_unswiped_movie(client: TestClient) -> None:
    svc = client.app.state.api  # type: ignore[attr-defined]
    svc.settings.match_pool = "fresh"
    try:
        first = [c["id"] for c in post(client, "/api/recommendations", count=10)["cards"]]
        body = post(client, "/api/match", liked=first[:4])
        assert not {body["movie"]["id"], *(r["id"] for r in body["runners_up"])} & set(first[:4])
    finally:
        svc.settings.match_pool = "liked"


def test_signed_in_history_seen_answers_and_past_matches_are_excluded(client: TestClient) -> None:
    ids = [c["id"] for c in post(client, "/api/recommendations", count=10)["cards"]]
    body = {
        "moods": ["cozy"],
        "swipes": [{"movie_id": ids[0], "action": "pass"}],
        "seen": [{"id": ids[1], "rating": None}],
        "match": {"movie_id": ids[2], "moods": ["cozy"], "match_percent": 88},
    }
    assert client.post("/api/swipes", headers=ALICE, json=body).status_code == 200
    assert client.post("/api/seen", headers=ALICE, json={"movie_id": ids[3], "rating": "loved"}).status_code == 204
    # a new evening: the browser sends nothing, the stored history still excludes them
    res = client.post("/api/recommendations", headers=ALICE, json=session(moods=["hyped"], count=30))
    assert not {c["id"] for c in res.json()["cards"]} & set(ids[:4])
    # starting over or resetting taste never brings a seen answer back as a suggestion
    client.delete("/api/me/taste", headers=ALICE)
    res = client.post("/api/recommendations", headers=ALICE, json=session(moods=["hyped"], count=30))
    assert ids[1] not in {c["id"] for c in res.json()["cards"]}


def test_v2_session_cards_skip_movies_from_earlier_app_sessions(client: TestClient) -> None:
    ids = [c["id"] for c in post(client, "/api/recommendations", count=10)["cards"]]
    client.post(
        "/api/swipes",
        headers=ALICE,
        json={"moods": ["cozy"], "swipes": [{"movie_id": m, "action": "pass"} for m in ids]},
    )
    res = client.post("/v2/sessions", headers=ALICE, json={"mood": "cozy", "k": 20})
    assert res.status_code in (200, 201), res.text
    assert not {c["movie_id"] for c in res.json()["cards"]} & set(ids)


# ---------------------------------------------------------------------------- property
@pytest.mark.parametrize("seed", range(12))
def test_property_no_suggestion_ever_contains_an_excluded_id(client: TestClient, seed: int) -> None:
    """Random sessions (moods, likes, passes, seen answers, earlier ids): nothing excluded is ever suggested."""
    rng = random.Random(seed)
    pool = [c["id"] for c in post(client, "/api/recommendations", count=30)["cards"]]
    rng.shuffle(pool)
    cut = sorted(rng.sample(range(1, len(pool)), 4))
    liked, superliked, passed, seen_ids, earlier = (
        pool[: cut[0]],
        pool[cut[0] : cut[1]],
        pool[cut[1] : cut[2]],
        pool[cut[2] : cut[3]],
        pool[cut[3] :],
    )
    seen = [{"id": m, "rating": rng.choice([None, "loved", "not_for_me"])} for m in seen_ids]
    moods = rng.sample(["hyped", "cozy", "inspired", "scared", "laughing", "mind_blown", "in_love", "thoughtful"], 2)
    over = {
        "moods": moods,
        "liked": liked,
        "superliked": superliked,
        "passed": passed,
        "seen": seen,
        "exclude": earlier,
    }
    excluded = {*passed, *seen_ids, *earlier}
    got = suggested(client, **over)
    assert not got & excluded
    deck_ids = {c["id"] for c in post(client, "/api/recommendations", count=20, **over)["cards"]}
    assert not deck_ids & {*liked, *superliked, *excluded}
