"""Smarter match meter (contract D2): fixed sessions for fit, consistency, lead, ready and reasons."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from app.api.config import load_api_settings
from app.api.scoring import MeterSettings, liked_spread, meter_reason, smart_meter
from tests.api.conftest import session

S = MeterSettings()
TIGHT = np.full((8, 12), 0.5) + np.linspace(0, 0.05, 8)[:, None]  # spread ~0.016
LOOSE = np.random.default_rng(0).uniform(0, 1, size=(10, 12))  # spread ~0.25


def scores(top: float, gap: float, n: int = 6) -> list[float]:
    return [top] + [top - gap] * (n - 1)


def test_empty_session() -> None:
    m = smart_meter([], np.zeros((0, 12)), [], S)
    assert m["percent"] == 0 and not m["ready"] and m["components"] == {"fit": 0.0, "consistency": 0.0, "lead": 0.0}
    assert m["reason"] == "Like a few movies and the meter starts to fill."


def test_fit_is_four_times_match_over_80_and_super_likes_double() -> None:
    m = smart_meter([(80, "liked"), (100, "liked"), (80, "superliked")], np.zeros((0, 12)), [], S)
    assert m["components"]["fit"] == 4 + 5 + 8


def test_consistent_session_is_ready_in_about_eight_likes() -> None:
    likes = [(100, "liked")] * 8  # likes that fit tonight perfectly, close together, with a clear winner
    m = smart_meter(likes, TIGHT, scores(0.95, 0.01), S, "Arrival")
    assert m["components"] == {"fit": 40.0, "consistency": 15.0, "lead": 20.0} and m["percent"] == 75 and m["ready"]
    assert m["reason"] == "Ready: your likes agree and Arrival stands out."
    assert not smart_meter(likes[:7], TIGHT[:7], scores(0.95, 0.01), S)["ready"]
    # at a 92% fit it takes nine likes, or eight with one super like
    assert not smart_meter([(92, "liked")] * 8, TIGHT, scores(0.95, 0.01), S)["ready"]
    assert smart_meter([(92, "liked")] * 9, TIGHT, scores(0.95, 0.01), S)["ready"]
    assert smart_meter([(92, "liked")] * 7 + [(92, "superliked")], TIGHT, scores(0.95, 0.01), S)["ready"]


def test_random_likes_never_get_ready() -> None:
    for n in (8, 10, 15):
        likes = [(45, "liked")] * n
        dna = np.random.default_rng(n).uniform(0, 1, size=(n, 12))
        m = smart_meter(likes, dna, scores(0.9, 0.08), S)
        assert not m["ready"] and m["components"]["consistency"] == 0.0 and m["percent"] < 60


def test_consistency_ramps_and_lead_needs_rivals() -> None:
    two = smart_meter([(80, "liked")] * 2, TIGHT[:2], [], S)
    assert two["components"]["consistency"] == 5.0  # (2 - 1) / (4 - 1) of 15
    assert smart_meter([(80, "liked")], TIGHT[:1], [], S)["components"]["consistency"] == 0.0
    lone = smart_meter([(80, "liked")] * 2, TIGHT[:2], scores(0.9, 0.02, n=2), S)
    assert lone["components"]["lead"] == round(20 / 3, 1)  # one rival only: a third of the lead
    tie = smart_meter([(80, "liked")] * 5, TIGHT[:5], scores(0.9, 0.0), S)
    assert tie["components"]["lead"] == 0.0
    assert liked_spread(LOOSE) > S.spread_zero and liked_spread(TIGHT) < S.spread_full


def test_reasons() -> None:
    assert meter_reason(True, 9, 15, 20, None) == "Ready to reveal your match."
    assert meter_reason(False, 4, 2.0, 10, None).startswith("Your likes point in different directions")
    assert meter_reason(False, 5, 12, 1, None).startswith("Close call")
    assert meter_reason(False, 1, 0, 0, None) == "Getting there: 1 like fits tonight's mood."
    assert meter_reason(False, 2, 6, 6, None) == "Getting there: 2 likes fit tonight's mood."


def test_meter_settings_from_config_and_env() -> None:
    s = load_api_settings({"FRONTEND_DIST": "/x"})
    assert s.meter.formula == "smart" and s.meter.ready_at == 75 and s.meter.lead_span == 0.006
    assert load_api_settings({"FRONTEND_DIST": "/x", "METER_FORMULA": "counter"}).meter.formula == "counter"


def test_api_returns_the_meter_on_deck_and_match(client: TestClient) -> None:
    def post(path: str, **over: Any) -> dict[str, Any]:
        return client.post(path, json=session(**over)).json()

    ids = [c["id"] for c in post("/api/recommendations", count=10)["cards"]]
    deck = post("/api/recommendations", count=3, liked=ids[:4], superliked=ids[4:5])["meter"]
    match = post("/api/match", liked=ids[:4], superliked=ids[4:5])
    assert set(deck) == {"percent", "ready", "lead", "reason", "components"} and deck["percent"] > 0
    assert match["meter"]["percent"] == match["meter_percent"] == deck["percent"]
    c = deck["components"]
    assert (
        abs(c["fit"] + c["consistency"] + c["lead"] - deck["percent"]) <= 1
        and 0 <= c["consistency"] <= 15
        and 0 <= c["lead"] <= 20
    )


def test_keyword_mood_likes_count_their_keyword_signal_in_fit(client: TestClient, svc: Any) -> None:
    """Mind-blown likes are picked partly for their keywords: their fit counts the deck's keyword boost."""
    import numpy as np

    ids = [
        c["id"]
        for c in client.post("/api/recommendations", json=session(moods=["mind_blown"], count=6)).json()["cards"]
    ]
    body = session(moods=["mind_blown"], liked=ids[:5], count=1)
    catalog = svc.v2.catalog
    catalog.kw_score = np.zeros(len(catalog))
    svc._kw_cache.clear()
    plain = client.post("/api/recommendations", json=body).json()["meter"]["components"]["fit"]
    catalog.kw_score = np.ones(len(catalog))
    svc._kw_cache.clear()
    boosted = client.post("/api/recommendations", json=body).json()["meter"]["components"]["fit"]
    assert boosted > plain and boosted <= 5 * 4 * 100 / 80
    cozy = session(moods=["cozy"], liked=ids[:5], count=1)
    a = client.post("/api/recommendations", json=cozy).json()["meter"]["components"]["fit"]
    catalog.kw_score = np.zeros(len(catalog))
    svc._kw_cache.clear()
    assert client.post("/api/recommendations", json=cozy).json()["meter"]["components"]["fit"] == a  # no keyword mood
