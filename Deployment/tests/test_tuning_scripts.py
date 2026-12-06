"""The offline tuning scripts (keyword boost before/after, meter simulation) on a small synthetic catalog."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.recommend import LABELS
from scripts import load_catalog as lc
from scripts import simulate_meter as sm
from scripts import tune_keyword_boost as tk


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """movies_catalog + movie_details (keywords) + a C2 catalog DNA file for 300 synthetic movies."""
    frame = lc.fixture_catalog(300, seed=3)
    full = tmp_path / "catalog_full"
    full.mkdir()
    movies = frame.drop(columns=["dna", "dna_source", "has_dna_labels"]).rename(columns={"movie_id": "movieId"})
    movies["genres"] = [[g.lower() for g in gs] for gs in movies["genres"]]
    movies.to_parquet(full / "movies_catalog.parquet", index=False)
    words = [["time loop", "paradox"], ["friendship"], ["dream", "identity"], []]
    pd.DataFrame(
        {"movieId": movies["movieId"], "keywords": [np.array(words[i % 4], dtype=object) for i in range(len(movies))]}
    ).to_parquet(full / "movie_details.parquet", index=False)
    dna = pd.DataFrame(np.vstack(frame["dna"]), columns=[f"dna_{d}" for d in LABELS])
    dna.insert(0, "movieId", movies["movieId"])
    dna["dna_source"] = "label"
    dna.to_parquet(tmp_path / "catalog_dna.parquet", index=False)
    monkeypatch.setattr(tk, "PROCESSED", full)
    monkeypatch.setattr(sm, "CATALOG", full / "movies_catalog.parquet")
    return tmp_path


def test_tune_keyword_boost_lists_before_and_after(data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = data / "tune.json"
    assert tk.main(["--dna", str(data / "catalog_dna.parquet"), "--top", "10", "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert set(result) == {"mind_blown", "thoughtful"}
    mb = result["mind_blown"]
    assert len(mb["before"]["titles"]) == len(mb["after"]["titles"]) == 10
    assert mb["after"]["mean_kw_score"] >= mb["before"]["mean_kw_score"]
    assert "mind_blown  after" in capsys.readouterr().out


def test_simulate_meter_consistent_vs_random(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sm, "MOOD_IDS", ("cozy",))
    out = data / "meter.json"
    assert sm.main(["--dna", str(data / "catalog_dna.parquet"), "--sessions", "1", "--out", str(out)]) == 0
    cozy = json.loads(out.read_text())["moods"]["cozy"]
    curve = cozy["consistent_curve_first"]  # the synthetic catalog is noisier than the real one: just rising
    assert len(cozy["consistent_likes_to_ready"]) == 1 and curve[-1] > curve[0]
    assert set(cozy["random_percent"]) == {"8", "10", "15"} and cozy["random_ready_share_at_10"] == 0.0
