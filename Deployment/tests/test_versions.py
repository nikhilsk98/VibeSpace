"""One model_versions shape for /model-info, /api/health and the swipe log."""

from __future__ import annotations

from app.versions import MODEL_KEYS, model_versions


def test_model_versions_fill_every_key_and_fall_back_for_movie_dna() -> None:
    got = model_versions({"catalog_dna": "c7", "ranker": "r2", "extra": "x"}, signals="keywords:k1")
    assert got == {"movie_dna": "c7", "two_tower": None, "ranker": "r2", "catalog_dna": "c7", "signals": "keywords:k1"}
    assert tuple(got) == MODEL_KEYS
    assert model_versions({"catalog_dna": "c7"}, movie_dna="m3")["movie_dna"] == "m3"
    assert model_versions({}) == dict.fromkeys(MODEL_KEYS)
