"""Vibe tags and "why": no energy/pace duplicates, "Mind-bending" only with support, keyword idea in the why."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from app.api import scoring
from app.recommend import LABELS
from tests.api.conftest import session

DIMS = list(LABELS)
W = np.full(len(DIMS), 1 / len(DIMS))


def dna(**values: float) -> np.ndarray:
    v = np.full(len(DIMS), 0.5)
    for k, x in values.items():
        v[DIMS.index(k)] = x
    return v


def test_never_high_energy_and_fast_paced_together() -> None:
    tags = scoring.vibe_tags(dna(energy=0.95, pace=0.9, humor=0.8), W, DIMS)
    assert ("High-energy" in tags) != ("Fast-paced" in tags) and "Funny" in tags and len(tags) == 2
    calm = scoring.vibe_tags(dna(energy=0.05, pace=0.1, romance=0.9), W, DIMS)
    assert ("Calm" in calm) != ("Slow-burn" in calm)
    phrases = scoring.shared_vibes(dna(energy=0.95, pace=0.9), dna(energy=0.9, pace=0.9), W, DIMS)
    assert phrases == ["high-energy"]


def test_mind_bending_needs_the_keyword_signal_or_a_genre() -> None:
    movie = dna(complexity=0.95, darkness=0.8)
    assert "Mind-bending" in scoring.vibe_tags(movie, W, DIMS, mind_bending=True)
    plain = scoring.vibe_tags(movie, W, DIMS, mind_bending=False)
    assert "Mind-bending" not in plain and plain[0] == "Dark"
    assert "mind-bending" not in scoring.shared_vibes(movie, dna(complexity=0.9), W, DIMS, mind_bending=False)
    assert scoring.mind_bending_ok(True, 0.0, []) and scoring.mind_bending_ok(False, 0.4, [])
    assert scoring.mind_bending_ok(False, 0.0, ["science_fiction"]) and not scoring.mind_bending_ok(
        False, 0.1, ["drama"]
    )


def test_average_movies_still_get_two_tags_without_duplicates() -> None:
    tags = scoring.vibe_tags(dna(energy=0.6, pace=0.6), W, DIMS, mind_bending=False)
    assert len(tags) == 2 and not {"High-energy", "Fast-paced"} <= set(tags) and "Mind-bending" not in tags


def test_why_uses_the_keyword_idea_for_keyword_moods() -> None:
    assert scoring.keyword_idea(["mind_blown"], ("time loop", "dream")) == "time loop"
    assert scoring.keyword_idea(["cozy"], ("time loop",)) is None
    assert scoring.keyword_idea(["thoughtful"], ()) is None
    text = scoring.why_text(["mind-bending"], ["Mind-blown"], [], None, False, "time loop")
    assert text == "Mind-bending, built around time loop: right for a mind-blown night."


def test_card_details_match_and_why_agree(client: TestClient, svc: Any) -> None:
    ids = [
        c["id"] for c in client.post("/api/recommendations", json=session(moods=["hyped"], count=10)).json()["cards"]
    ]
    body = session(moods=["hyped"], liked=ids[:3])
    card = {c["id"]: c for c in client.post("/api/recommendations", json={**body, "count": 10}).json()["cards"]}
    match = client.post("/api/match", json=body).json()
    details = client.post(f"/api/movies/{match['movie']['id']}", json=body).json()
    assert match["movie"]["vibe_tags"] == details["vibe_tags"] == match["why"]["tags"] == details["why"]["tags"]
    for c in [*card.values(), match["movie"], *match["runners_up"]]:
        assert not {"High-energy", "Fast-paced"} <= set(c["vibe_tags"])
        if "Mind-bending" in c["vibe_tags"]:
            assert svc.mind_bending(svc.v2.catalog, c["id"])


def test_fallback_tags_respect_the_duplicate_group_already_shown() -> None:
    # one weak tag (Fast-paced) and nothing else strong: the filler must not add High-energy next to it
    movie = dna(pace=0.63, energy=0.61)
    tags = scoring.vibe_tags(movie, W, DIMS, mind_bending=False)
    assert len(tags) == 2 and not {"High-energy", "Fast-paced"} <= set(tags)
