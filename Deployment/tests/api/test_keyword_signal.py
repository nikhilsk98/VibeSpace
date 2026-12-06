"""Complexity keyword signal (contract D1): scoring, keyword lists, loader fallback, catalog columns, deck boost."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.config import load_api_settings
from app.signals import BUILTIN_KEYWORDS, KeywordList, keyword_adjustment, load_keyword_list
from app.v2.catalog import Catalog
from scripts import load_catalog as lc
from tests.api.conftest import api_test_settings, session
from tests.v2.test_load_catalog import DIMS, write_processed


def test_signal_scores_saturate_and_flag_needs_a_core_idea() -> None:
    kw = KeywordList(dict(BUILTIN_KEYWORDS))
    assert kw.signal(None).score == 0.0 and kw.signal(np.array([], dtype=object)).mindbend is False
    one = kw.signal(np.array(["Time Loop", "friendship"], dtype=object))  # numpy arrays as stored in parquet
    two = kw.signal(["time loop", "nonlinear timeline", "dream"])
    weak = kw.signal(["dystopia", "neo-noir", "dreams", "identity", "reflective"])
    assert 0.55 < one.score < 0.6 and one.mindbend and one.keywords == ("time loop",)
    assert two.score > one.score and two.keywords[:2] == ("nonlinear timeline", "time loop")
    assert weak.score > 0.5 and not weak.mindbend  # many broad themes, no core mind-bending idea


def test_keyword_list_shapes(tmp_path: Path) -> None:
    assert load_keyword_list(None).version == "builtin-v1"
    assert load_keyword_list(tmp_path / "missing.yaml").weights == BUILTIN_KEYWORDS
    as_map = tmp_path / "a.yaml"
    as_map.write_text("version: kw-2\nscale: 2.0\nkeywords:\n  Time Loop: 1.0\n  maze: 0.5\n")
    got = load_keyword_list(as_map)
    assert got.version == "kw-2" and got.scale == 2.0 and got.weights == {"time loop": 1.0, "maze": 0.5}
    as_list = tmp_path / "b.yaml"
    as_list.write_text("keywords:\n  - time loop\n  - {keyword: Maze, weight: 0.4}\n")
    assert load_keyword_list(as_list).weights == {"time loop": 1.0, "maze": 0.4}
    empty = tmp_path / "c.yaml"
    empty.write_text("keywords: {}\n")
    assert load_keyword_list(empty).weights == BUILTIN_KEYWORDS


def test_keyword_adjustment_averages_moods_and_adds_the_feeling() -> None:
    boost, feel = {"mind_blown": 1.0, "thoughtful": 0.4}, {"drained": -0.6}
    assert keyword_adjustment(["mind_blown"], None, [0.5, 0.0], boost, feel) == [0.5, 0.0]
    assert keyword_adjustment(["mind_blown", "cozy"], None, [1.0], boost, feel) == [0.5]
    assert keyword_adjustment(["cozy"], "drained", [0.5], boost, feel) == [-0.3]
    assert keyword_adjustment([], None, [1.0], boost, feel) == [0.0]


def test_config_reads_keyword_boost(tmp_path: Path) -> None:
    kb = api_test_settings().keyword_boost
    assert kb.moods["mind_blown"] > kb.moods["thoughtful"] > 0 > kb.feelings["drained"]
    assert kb.weight_scale["mind_blown"]["complexity"] < 1 and kb.keywords_file is None
    env = {"FRONTEND_DIST": "/x", "COMPLEXITY_KEYWORDS_FILE": str(tmp_path / "k.yaml")}
    assert load_api_settings(env).keyword_boost.keywords_file == tmp_path / "k.yaml"


def test_mood_weight_scale_lowers_complexity(svc: Any) -> None:
    plain = svc.moods.resolve(["mind_blown"])
    scaled = svc.moods.resolve(["mind_blown"], weight_scale={"mind_blown": {"complexity": 0.3}})
    c = svc.dimensions.index("complexity")
    assert scaled.weights[c] < plain.weights[c] and np.isclose(scaled.weights.sum(), 1.0)
    assert np.allclose(scaled.target, plain.target)


# ---------------------------------------------------------------------------- loader + catalog
def test_loader_reads_d1_signals_when_present(tmp_path: Path) -> None:
    processed = write_processed(tmp_path / "p", full=True)
    pd.DataFrame(
        {
            "movieId": [1, 4],
            "complexity_kw_score": [0.9, 1.4],
            "complexity_keywords": [["time loop"], []],
            "mindbend_flag": [True, False],
            "signals_version": ["s1", "s1"],
        }
    ).to_parquet(processed / "catalog_full" / "movie_signals.parquet")
    build = lc.build_catalog(processed, predicted_file=tmp_path / "none", use_registry=False)
    f = build.frame.set_index("movie_id")
    assert build.signals_source == "d1:s1" and bool(f.loc[1, "mindbend_flag"])
    assert f.loc[4, "complexity_kw_score"] == 1.0 and pd.isna(f.loc[2, "complexity_kw_score"])
    row = lc._movie_row(build.frame[build.frame.movie_id == 2].to_dict("records")[0], "v")
    assert row["complexity_kw_score"] is None and row["mindbend_flag"] is None


def test_loader_falls_back_to_tmdb_keywords(tmp_path: Path) -> None:
    processed = write_processed(tmp_path / "data" / "processed", full=True)
    pd.DataFrame({"movieId": [1, 2], "keywords": [np.array(["time loop", "paradox"]), None]}).to_parquet(
        processed / "catalog_full" / "movie_details.parquet"
    )
    build = lc.build_catalog(processed, predicted_file=tmp_path / "none", use_registry=False)
    f = build.frame.set_index("movie_id")
    assert build.signals_source == "keywords:builtin-v1"
    assert (
        f.loc[1, "complexity_kw_score"] > 0.7
        and bool(f.loc[1, "mindbend_flag"])
        and f.loc[2, "complexity_kw_score"] == 0
    )
    # D1's keyword YAML (Data-Pipeline/configs) wins over the built-in list
    (tmp_path / "configs").mkdir()  # Data-Pipeline/configs next to Data-Pipeline/data/processed
    (tmp_path / "configs" / "complexity_keywords.yaml").write_text("version: y1\nkeywords: {paradox: 1.0}\n")
    assert lc.read_signals(processed)[1] == "keywords:y1"  # type: ignore[index]
    assert lc.read_signals(tmp_path / "nowhere") is None


def test_catalog_exposes_signal_columns_with_safe_defaults() -> None:
    frame = pd.DataFrame(
        {"movie_id": [1, 2], "title": ["a", "b"], **{d: [0.5, 0.5] for d in DIMS}, "complexity_kw_score": [0.8, None]}
    )
    frame["mindbend_flag"] = pd.Series([True, None], dtype="object")
    cat = Catalog("v", frame, DIMS)
    assert cat.kw_score[0] == 0.8 and np.isnan(cat.kw_score[1]) and cat.mindbend.tolist() == [True, False]
    bare = Catalog("v", frame.drop(columns=["complexity_kw_score", "mindbend_flag"]), DIMS)
    assert np.isnan(bare.kw_score).all() and not bare.mindbend.any()


# ---------------------------------------------------------------------------- serving
def test_signal_prefers_catalog_columns_else_details_keywords(svc: Any, client: TestClient) -> None:
    catalog = svc.v2.catalog
    m = int(catalog.ids[0])
    facts = svc.details.get(m)
    assert svc.signal(catalog, m).score == svc.keywords.signal(facts.keywords).score
    catalog.kw_score, catalog.mindbend = catalog.kw_score.copy(), catalog.mindbend.copy()
    catalog.kw_score[catalog.row(m)] = 0.77
    catalog.mindbend[catalog.row(m)] = True
    svc._kw_cache.clear()
    got = svc.signal(catalog, m)
    assert got.score == pytest.approx(0.77) and got.mindbend


def test_mind_blown_deck_lifts_high_keyword_movies(svc: Any, client: TestClient) -> None:
    def deck(**over: Any) -> list[int]:
        res = client.post("/api/recommendations", json=session(count=10, **over))
        return [c["id"] for c in res.json()["cards"]]

    catalog = svc.v2.catalog
    catalog.kw_score = np.zeros(len(catalog))
    plain = deck(moods=["mind_blown"])
    # give the movies just below the plain deck a perfect keyword score: the boost must pull some of them in
    lifted = {int(m) for m in catalog.ids if int(m) not in plain}
    for m in lifted:
        catalog.kw_score[catalog.row(m)] = 1.0
    for m in plain:
        catalog.kw_score[catalog.row(m)] = 0.0
    svc._kw_cache.clear()
    boosted = deck(moods=["mind_blown"])
    assert len(set(boosted) & lifted) >= 5
    drained = deck(moods=["cozy"], feeling="drained")
    assert len(set(drained) & lifted) <= len(set(deck(moods=["cozy"])) & lifted)
