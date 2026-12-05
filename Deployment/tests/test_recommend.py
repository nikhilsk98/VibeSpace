"""Mood mapping loading, scoring, current-mood limits, filters, MMR diversity and explanations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from vibespace_model.config import DNA_DIMENSIONS

from app.recommend import (
    Recommender,
    UnknownMoodError,
    apply_limits,
    explain,
    limit_excess,
    load_mood_mapping,
    match_scores,
    mmr_select,
    mood_from_examples,
)
from app.settings import DEPLOYMENT_DIR

DIMS = list(DNA_DIMENSIONS)


def test_mood_from_examples_mean_and_agreement_weights() -> None:
    dna = np.full((4, 12), 0.5)
    dna[:, 0] = [0.9, 0.9, 0.9, 0.9]  # perfect agreement on energy
    dna[:, 1] = [0.1, 0.9, 0.1, 0.9]  # disagreement on intensity
    target, weights = mood_from_examples(dna, DIMS)
    assert target["energy"] == 0.9 and target["intensity"] == 0.5
    assert weights["energy"] > weights["intensity"]
    assert abs(sum(weights.values()) - 1.0) < 1e-3


def test_mood_from_examples_needs_two_examples() -> None:
    with pytest.raises(ValueError, match="at least two"):
        mood_from_examples(np.zeros((1, 12)), DIMS)


def test_real_mood_mapping_is_complete() -> None:
    mapping = load_mood_mapping(DEPLOYMENT_DIR / "configs" / "mood_mapping_v1.yaml", DIMS)
    assert len(mapping.moods) == 10
    for mood in mapping.moods.values():
        assert 5 <= len(mood.examples) <= 10
        assert abs(sum(mood.weights.values()) - 1.0) < 1e-6
        assert all(0 <= v <= 1 for v in mood.target.values())
        assert mood.note
    assert "anxious" in mapping.current_moods
    assert mapping.current_moods["anxious"].limits["darkness"]["max"] <= 0.5


def test_mapping_lookup_is_forgiving(config_dir: Path) -> None:
    mapping = load_mood_mapping(config_dir / "mood_mapping_v1.yaml", DIMS)
    assert mapping.mood("Beast-Mode").id == "beast_mode"
    assert mapping.current(None) is None
    with pytest.raises(UnknownMoodError):
        mapping.mood("sleepy")
    with pytest.raises(UnknownMoodError):
        mapping.current("grumpy")


def test_mapping_rejects_incomplete_targets(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump({"moods": {"x": {"target": {"energy": 1}, "weights": {"energy": 1}}}}))
    with pytest.raises(ValueError, match="missing"):
        load_mood_mapping(path, DIMS)
    full = dict.fromkeys(DIMS, 0.5)
    path.write_text(yaml.safe_dump({"moods": {"x": {"target": full, "weights": dict.fromkeys(DIMS, 0)}}}))
    with pytest.raises(ValueError, match="positive"):
        load_mood_mapping(path, DIMS)
    path.write_text(
        yaml.safe_dump(
            {
                "moods": {"x": {"target": full, "weights": full}},
                "current_moods": {"y": {"limits": {"fun": {"max": 1}}}},
            }
        )
    )
    with pytest.raises(ValueError, match="unknown dimensions"):
        load_mood_mapping(path, DIMS)
    path.write_text(yaml.safe_dump({"moods": {}}))
    with pytest.raises(ValueError, match="no moods"):
        load_mood_mapping(path, DIMS)


def test_match_scores_range_and_order() -> None:
    target = np.full(12, 0.8)
    weights = np.full(12, 1 / 12)
    dna = np.vstack([np.full(12, 0.8), np.full(12, 0.5), np.zeros(12)])
    scores = match_scores(dna, target, weights)
    assert scores[0] == pytest.approx(1.0)
    assert scores[0] > scores[1] > scores[2] >= 0


def test_limits_clip_target_and_penalise() -> None:
    limits = {"darkness": {"max": 0.3}, "pace": {"min": 0.6}}
    target = np.full(12, 0.5)
    adjusted = apply_limits(target, limits, DIMS)
    assert adjusted[DIMS.index("darkness")] == 0.3 and adjusted[DIMS.index("pace")] == 0.6
    dna = np.full((2, 12), 0.5)
    dna[1, DIMS.index("darkness")] = 0.2
    dna[1, DIMS.index("pace")] = 0.7
    excess = limit_excess(dna, limits, DIMS)
    assert excess[0] == pytest.approx(0.2 + 0.1) and excess[1] == 0


def test_mmr_prefers_diverse_second_pick() -> None:
    relevance = np.array([1.0, 0.99, 0.9])
    dna = np.array([[0.9] * 12, [0.9] * 12, [0.1] * 12])
    assert mmr_select(relevance, dna, 2, lam=0.5) == [0, 2]
    assert mmr_select(relevance, dna, 2, lam=1.0) == [0, 1]
    assert mmr_select(np.array([]), np.zeros((0, 12)), 3, 0.7) == []
    assert len(mmr_select(relevance, dna, 10, 0.7)) == 3


def test_explain_picks_top_contributions() -> None:
    target = np.array([0.9, 0.1] + [0.5] * 10)
    weights = np.array([0.5, 0.3] + [0.02] * 10)
    reasons = explain(np.array([0.85, 0.15] + [0.5] * 10), target, weights, DIMS, 3)
    assert [r["dimension"] for r in reasons[:2]] == ["energy", "intensity"]
    assert reasons[0]["text"].startswith("high-energy")
    assert reasons[1]["text"].startswith("gentle")
    assert reasons[2]["text"].startswith("balanced")


def _recommender(catalog_dna: pd.DataFrame, config_dir: Path, **cfg: float) -> Recommender:
    mapping = load_mood_mapping(config_dir / "mood_mapping_v1.yaml", DIMS)
    return Recommender(catalog_dna, mapping, DIMS, {"min_vote_count": 0, **cfg})


def test_recommend_returns_k_ranked_cards(catalog_dna: pd.DataFrame, config_dir: Path) -> None:
    rec = _recommender(catalog_dna, config_dir)
    out = rec.recommend("beast_mode", k=5)
    assert out["mood"] == "beast_mode" and len(out["results"]) == 5
    card = out["results"][0]
    assert card["poster_url"].startswith("https://image.tmdb.org/t/p/w342/poster")
    assert card["trailer_url"].startswith("https://www.youtube.com/watch?v=key")
    assert 0 <= card["match_score"] <= 1 and len(card["why"]) == 3
    assert len({r["movie_id"] for r in out["results"]}) == 5


def test_recommend_hard_filters(catalog_dna: pd.DataFrame, config_dir: Path) -> None:
    rec = _recommender(catalog_dna, config_dir)
    out = rec.recommend("cozy", languages=["hi"], max_runtime=120, exclude_genres=["horror"], k=30)
    assert out["results"]
    by_id = catalog_dna.set_index("movieId")
    for r in out["results"]:
        row = by_id.loc[r["movie_id"]]
        assert row["language"] == "hi" and row["runtime"] <= 120 and "horror" not in row["genres"]
    assert out["candidates_after_filters"] == len(out["results"]) or len(out["results"]) == 30


def test_recommend_min_votes_and_empty(catalog_dna: pd.DataFrame, config_dir: Path) -> None:
    rec = _recommender(catalog_dna, config_dir, min_vote_count=10**9)
    out = rec.recommend("cozy", k=5)
    assert out["results"] == [] and out["candidates_after_filters"] == 0


def test_current_mood_lowers_breaking_movies(catalog_dna: pd.DataFrame, config_dir: Path) -> None:
    rec = _recommender(catalog_dna, config_dir)
    plain = {r["movie_id"]: r["match_score"] for r in rec.recommend("beast_mode", k=30)["results"]}
    calm = {
        r["movie_id"]: r["match_score"] for r in rec.recommend("beast_mode", current_mood="anxious", k=30)["results"]
    }
    common = set(plain) & set(calm)
    assert common and all(calm[m] <= plain[m] + 1e-9 for m in common)
    assert rec.recommend("beast_mode", current_mood="happy", k=3)["current_mood"] == "happy"


def test_missing_poster_and_trailer(catalog_dna: pd.DataFrame, config_dir: Path) -> None:
    table = catalog_dna.copy()
    table["poster_path"] = None
    table["trailer_key"] = ""
    table["year"] = pd.array([None] * len(table), dtype="Int64")
    card = _recommender(table, config_dir).recommend("cozy", k=1)["results"][0]
    assert card["poster_url"] is None and card["trailer_url"] is None and card["year"] is None
