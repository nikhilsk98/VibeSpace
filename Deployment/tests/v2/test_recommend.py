"""Session math, fairness, the recommendation orchestrator with fake plugins, and the C3 plugin loaders."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.main import DNA_DIMENSIONS
from app.recommend import UnknownMoodError, load_mood_mapping
from app.v2.catalog import Catalog
from app.v2.config import SessionRates
from app.v2.recommend.fairness import adjust_for_feedback, fairness_score, member_matches
from app.v2.recommend.interfaces import PluginUnavailableError, Query, UserState
from app.v2.recommend.pipeline import RecommendationPipeline, explain_card, mood_target
from app.v2.recommend.rankers import LightGBMRanker, ScoreRanker, normalise
from app.v2.recommend.retrievers import InMemoryDnaRetriever, PgVectorDnaRetriever, TwoTowerRetriever
from app.v2.recommend.session_math import (
    as_vector,
    history_weight,
    query_vector,
    replay,
    update_profile,
    update_session,
)
from app.v2.service import build_plugins
from tests.v2.conftest import MAPPING_FILE, movie_frame, v2_test_settings
from tests.v2.fakes import FakeRanker, FakeRetriever, MemoryRepository

DIMS = list(DNA_DIMENSIONS)


def vec(value: float) -> np.ndarray:
    return np.full(12, value)


# ---------------------------------------------------------------------------- session math
@pytest.mark.parametrize(
    ("action", "expected"),
    [("like", 0.2 + 0.3 * 0.6), ("love", 0.2 + 0.5 * 0.6), ("skip", 0.2 - 0.15 * 0.6)],
)
def test_update_session_exact_rule(action: str, expected: float) -> None:
    out = update_session(vec(0.2), vec(0.8), action)
    assert np.allclose(out, expected)


def test_update_session_clips_and_rejects_bad_input() -> None:
    assert np.allclose(update_session(vec(0.05), vec(0.9), "skip"), 0.0)  # 0.05 - 0.15 * 0.85 < 0
    assert np.allclose(update_session(vec(0.95), vec(0.0), "skip"), 1.0)  # 0.95 + 0.15 * 0.95 > 1
    with pytest.raises(ValueError, match="unknown action"):
        update_session(vec(0.5), vec(0.5), "meh")
    with pytest.raises(ValueError, match="12 finite"):
        as_vector([0.1, np.nan, *[0.0] * 10])
    custom = update_session(vec(0.0), vec(1.0), "like", SessionRates(like=0.5))
    assert np.allclose(custom, 0.5)


def test_profile_is_running_mean() -> None:
    p, n = update_profile(None, 0, vec(0.9))
    assert n == 1 and np.allclose(p, 0.9)
    p, n = update_profile(p, n, vec(0.3))
    p, n = update_profile(p, n, vec(0.6))
    assert n == 3 and np.allclose(p, (0.9 + 0.3 + 0.6) / 3)


def test_history_weight_and_query_blend() -> None:
    assert history_weight(0) == 0.0 and history_weight(5) == 0.5 and history_weight(95) == pytest.approx(0.95)
    s, p = vec(0.2), vec(0.8)
    assert np.allclose(query_vector(s, None, 0, None, DIMS), 0.2)
    assert np.allclose(query_vector(s, p, 5, None, DIMS), 0.5)  # h = 0.5
    assert np.allclose(query_vector(s, p, 0, None, DIMS), 0.2)  # no likes: session only
    capped = query_vector(vec(0.9), None, 0, {"darkness": {"max": 0.4}, "pace": {"min": 0.95}}, DIMS)
    assert capped[DIMS.index("darkness")] == pytest.approx(0.4) and capped[DIMS.index("pace")] == pytest.approx(0.95)


def test_replay_matches_step_by_step() -> None:
    swipes = [(vec(0.9), "like"), (vec(0.1), "skip"), (vec(0.6), "love")]
    s = vec(0.5)
    for movie, action in swipes:
        s = update_session(s, movie, action)
    assert np.allclose(replay(vec(0.5), swipes), s)


# ---------------------------------------------------------------------------- fairness
def test_fairness_formula() -> None:
    assert fairness_score([0.8, 0.6]) == pytest.approx(0.7)
    assert fairness_score([0.9, 0.2]) == pytest.approx(0.55 - 0.5 * 0.3)
    assert fairness_score([0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert fairness_score([]) == 0.0
    # least misery: the same mean scores lower when one member is unhappy
    assert fairness_score([0.9, 0.1]) < fairness_score([0.5, 0.5])


def test_member_matches_and_feedback() -> None:
    weights = np.full(12, 1 / 12)
    queries = np.vstack([vec(0.5), vec(0.9)])
    m = member_matches(vec(0.5), queries, weights)
    assert np.allclose(m, [1.0, 0.6])
    feedback = {"love": 0.15, "like": 0.1, "skip": -0.3}
    assert adjust_for_feedback(0.95, "love", feedback) == 1.0
    assert adjust_for_feedback(0.2, "skip", feedback) == 0.0
    assert adjust_for_feedback(0.5, None, feedback) == 0.5


# ---------------------------------------------------------------------------- orchestrator
def catalog_frame(rows: list[dict[str, Any]]) -> Catalog:
    base = {"title": "t", "language": "en", "genres": ["Drama"], "runtime": 100.0, "vote_count": 1000.0}
    frame = pd.DataFrame([{**base, **r} for r in rows])
    for j, d in enumerate(DIMS):
        frame[d] = [r.get("dna", vec(0.5))[j] if r.get("dna") is not None else np.nan for r in rows]
    frame = frame.drop(columns=["dna"], errors="ignore")
    return Catalog("v-test", frame, DIMS)


def query(vector: np.ndarray | None = None, k: int = 3, seen: set[int] | None = None, **state: Any) -> Query:
    v = vec(0.5) if vector is None else vector
    us = UserState([], [], [], v, v, v, np.full(12, 1 / 12), **state)
    return Query(us, v, np.full(12, 1 / 12), {}, seen or set(), k)


def pipeline(catalog: Catalog, retrievers: list[tuple[Any, int]], ranker: Any, **kw: Any) -> RecommendationPipeline:
    return RecommendationPipeline(
        lambda: catalog,
        retrievers,
        ranker,
        fallback_retriever=InMemoryDnaRetriever(lambda: catalog, min_votes=0),
        fallback_ranker=ScoreRanker(),
        min_votes=0,
        **kw,
    )


async def test_union_filters_rank_and_sources() -> None:
    catalog = catalog_frame(
        [
            {"movie_id": 1, "dna": vec(0.5)},
            {"movie_id": 2, "dna": vec(0.55), "language": "hi"},
            {"movie_id": 3, "dna": vec(0.6), "runtime": 200.0},
            {"movie_id": 4, "dna": vec(0.45), "genres": ["Horror"]},
            {"movie_id": 5, "dna": vec(0.52)},
            {"movie_id": 6, "dna": None},
            {"movie_id": 7, "dna": vec(0.5)},
        ]
    )
    tower = FakeRetriever([5, 1, 2, 6, 999], name="two_tower")
    knn = FakeRetriever([1, 3, 4, 7], name="dna_knn")
    ranker = FakeRanker({1: 0.9, 5: 0.5, 7: 0.1})
    rec = await pipeline(catalog, [(tower, 200), (knn, 100)], ranker).recommend(
        query(k=5, seen={7}, languages=["en"], max_runtime=150, exclude_genres=["Horror"])
    )
    assert [c["movie_id"] for c in rec.cards] == [1, 5]
    assert rec.cards[0]["sources"] == ["two_tower", "dna_knn"] and rec.cards[1]["sources"] == ["two_tower"]
    assert rec.cards[0]["rank_score"] == 1.0 and rec.cards[1]["rank_score"] == 0.0
    assert rec.n_candidates == 8 and rec.n_after_filters == 2 and rec.ranker == "fake_ranker" and not rec.fallbacks
    assert rec.retrievers == ["two_tower", "dna_knn"] and rec.catalog_version == "v-test"
    assert len(rec.cards[0]["why"]) == 3


async def test_failing_plugins_fall_back() -> None:
    catalog = catalog_frame([{"movie_id": i, "dna": vec(0.1 * i)} for i in range(1, 8)])
    broken = FakeRetriever([], name="two_tower", error=RuntimeError("onnx"))
    ranker = FakeRanker(error=RuntimeError("lgbm"))
    rec = await pipeline(catalog, [(broken, 10)], ranker).recommend(query(vec(0.3), k=2))
    assert rec.fallbacks == ["retriever:two_tower", "retriever:dna_knn_memory", "ranker:fake_ranker"]
    assert rec.ranker == "score" and [c["movie_id"] for c in rec.cards] == [3, 2]


async def test_request_time_plugin_failures_are_counted() -> None:
    """A plugin that loads but raises on every request (v2.0's LightGBM ranker, bug D07) shows up in
    runtime_fallbacks, which /model-info reports, instead of only in the logs."""
    from app.v2.recommend.pipeline import reset_runtime_fallbacks, runtime_fallbacks

    reset_runtime_fallbacks()
    catalog = catalog_frame([{"movie_id": i, "dna": vec(0.1 * i)} for i in range(1, 8)])
    ranker = FakeRanker(error=RuntimeError("plot_embeddings are required"))
    for _ in range(2):
        await pipeline(catalog, [(FakeRetriever([1, 2, 3]), 10)], ranker).recommend(query(vec(0.3), k=2))
    failures = runtime_fallbacks()
    assert failures == {"ranker:fake_ranker": {"count": 2, "last_error": "RuntimeError: plot_embeddings are required"}}
    reset_runtime_fallbacks()
    assert runtime_fallbacks() == {}


async def test_no_candidates_returns_no_cards() -> None:
    catalog = catalog_frame([{"movie_id": 1, "dna": vec(0.5), "language": "fr"}])
    rec = await pipeline(catalog, [(FakeRetriever([1]), 10)], ScoreRanker()).recommend(query(languages=["en"]))
    assert rec.cards == [] and rec.n_after_filters == 0


async def test_mmr_trades_relevance_for_diversity() -> None:
    near = [{"movie_id": i, "dna": vec(0.5) + 0.001 * i} for i in range(1, 4)]
    far = {"movie_id": 9, "dna": np.r_[np.full(6, 0.9), np.full(6, 0.1)]}
    weak = {"movie_id": 10, "dna": vec(0.5)}
    catalog = catalog_frame([*near, far, weak])
    ranker = FakeRanker({1: 1.0, 2: 0.99, 3: 0.98, 9: 0.6, 10: 0.0})
    ids = [1, 2, 3, 9, 10]
    pure = await pipeline(catalog, [(FakeRetriever(ids), 10)], ranker, mmr_lambda=1.0).recommend(query(k=2))
    diverse = await pipeline(catalog, [(FakeRetriever(ids), 10)], ranker, mmr_lambda=0.3).recommend(query(k=2))
    assert [c["movie_id"] for c in pure.cards] == [1, 2]
    assert [c["movie_id"] for c in diverse.cards] == [1, 9]


def test_pipeline_needs_a_retriever() -> None:
    catalog = catalog_frame([{"movie_id": 1}])
    with pytest.raises(ValueError, match="at least one retriever"):
        pipeline(catalog, [], ScoreRanker())


def test_explain_card_names_top_dimensions() -> None:
    weights = np.zeros(12)
    weights[DIMS.index("humor")] = 0.6
    weights[DIMS.index("romance")] = 0.3
    weights[DIMS.index("darkness")] = 0.1
    q = vec(0.5)
    q[DIMS.index("humor")], q[DIMS.index("darkness")] = 0.9, 0.1
    reasons = explain_card(vec(0.8), q, weights, DIMS, n=3)
    assert [r["dimension"] for r in reasons] == ["humor", "romance", "darkness"]
    assert reasons[0]["text"].startswith("funny") and reasons[2]["text"].startswith("light-hearted")
    assert reasons[1]["text"].startswith("balanced romance")


def test_mood_target_applies_current_mood_caps() -> None:
    mapping = load_mood_mapping(MAPPING_FILE, DIMS)
    plain = mood_target(mapping, "dark_and_gritty", None, DIMS)
    anxious = mood_target(mapping, "Dark & Gritty", "anxious", DIMS)
    d = DIMS.index("darkness")
    assert anxious.mood == "dark_and_gritty" and anxious.current_mood == "anxious"
    assert anxious.target[d] <= 0.45 < plain.target[d] and abs(anxious.weights.sum() - 1.0) < 1e-9
    with pytest.raises(UnknownMoodError):
        mood_target(mapping, "cozy", "grumpy", DIMS)


def test_normalise() -> None:
    assert normalise(np.array([])).size == 0
    assert np.allclose(normalise(np.array([2.0, 2.0])), 1.0)
    assert np.allclose(normalise(np.array([1.0, 3.0, 2.0])), [0.0, 1.0, 0.5])


async def test_dna_retrievers_agree() -> None:
    frame = movie_frame(120)
    repo = MemoryRepository(frame, DIMS)
    _, snapshot = await repo.catalog_snapshot(DIMS)
    catalog = Catalog("x", snapshot, DIMS)
    q = query(vec(0.4), k=10, seen={1, 2}, languages=["en"], max_runtime=160.0, exclude_genres=["Horror"])
    knn = await PgVectorDnaRetriever(lambda: repo, min_votes=100).retrieve(q, 15)
    memory = await InMemoryDnaRetriever(lambda: catalog, min_votes=100).retrieve(q, 15)
    assert knn == memory and len(knn) == 15 and not {1, 2} & set(knn)


# ---------------------------------------------------------------------------- C3 plugins (fake vibespace_recsys)
@pytest.fixture
def fake_recsys(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A stand-in for the Part 3 package with the C3 serving API."""
    module = types.ModuleType("vibespace_recsys.serving")

    class UserState:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class TwoTowerEncoder:
        @classmethod
        def load(cls, bundle_dir: Path) -> TwoTowerEncoder:
            return cls()

        def encode_user(self, state: UserState) -> np.ndarray:
            return np.asarray(state.session_dna)

        def top_k(self, user: np.ndarray, k: int, exclude: set[int]) -> tuple[list[int], list[float]]:
            ids = [i for i in (3, 1, 2, 4) if i not in exclude][:k]
            return ids, [1.0] * len(ids)

    class Ranker:
        @classmethod
        def load(cls, bundle_dir: Path) -> Ranker:
            return cls()

        def score(self, features: pd.DataFrame) -> np.ndarray:
            return features["movieId"].to_numpy(dtype=float)

    def build_ranker_features(state: UserState, ids: list[int], catalog: pd.DataFrame) -> pd.DataFrame:
        assert "movieId" in catalog.columns
        return pd.DataFrame({"movieId": ids})

    module.UserState = UserState  # type: ignore[attr-defined]
    module.TwoTowerEncoder = TwoTowerEncoder  # type: ignore[attr-defined]
    module.Ranker = Ranker  # type: ignore[attr-defined]
    module.build_ranker_features = build_ranker_features  # type: ignore[attr-defined]
    package = types.ModuleType("vibespace_recsys")
    package.serving = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vibespace_recsys", package)
    monkeypatch.setitem(sys.modules, "vibespace_recsys.serving", module)
    return module


async def test_c3_plugins_load_and_score(fake_recsys: types.ModuleType, tmp_path: Path) -> None:
    catalog = catalog_frame([{"movie_id": i, "dna": vec(0.5)} for i in range(1, 5)])
    tower = TwoTowerRetriever.load(tmp_path)
    ranker = LightGBMRanker.load(tmp_path)
    assert await tower.retrieve(query(seen={1}), 2) == [3, 2]
    assert ranker.score(query(), np.array([0, 2]), catalog).tolist() == [1.0, 3.0]
    rec = await pipeline(catalog, [(tower, 3)], ranker).recommend(query(k=3))
    assert [c["movie_id"] for c in rec.cards] == [3, 2, 1] and rec.ranker == "lightgbm"


def test_c3_plugins_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(PluginUnavailableError, match="not found"):
        TwoTowerRetriever.load(None)
    with pytest.raises(PluginUnavailableError, match="not found"):
        LightGBMRanker.load(tmp_path / "missing")
    monkeypatch.setitem(sys.modules, "vibespace_recsys", None)
    with pytest.raises(PluginUnavailableError, match="not installed"):
        TwoTowerRetriever.load(tmp_path)
    with pytest.raises(PluginUnavailableError, match="not installed"):
        LightGBMRanker.load(tmp_path)


def test_build_plugins_flags(fake_recsys: types.ModuleType, tmp_path: Path) -> None:
    repo = MemoryRepository(movie_frame(10), DIMS)
    on = v2_test_settings(
        RETRIEVER="two_tower", RANKER="lightgbm", TWO_TOWER_BUNDLE_DIR=str(tmp_path), RANKER_BUNDLE_DIR=str(tmp_path)
    )
    retrievers, ranker, plugins = build_plugins(on, repo)
    assert [r.name for r, _ in retrievers] == ["two_tower", "dna_knn"] and [k for _, k in retrievers] == [200, 100]
    assert ranker.name == "lightgbm" and plugins == {"dna_knn": "on", "two_tower": "on", "ranker": "lightgbm"}

    missing = v2_test_settings(RETRIEVER="two_tower", RANKER="lightgbm")
    retrievers, ranker, plugins = build_plugins(missing, repo)
    assert [r.name for r, _ in retrievers] == ["dna_knn"] and ranker.name == "score"
    assert plugins["two_tower"].startswith("fallback") and plugins["ranker"].startswith("score (fallback")

    default = build_plugins(v2_test_settings(), repo)
    assert default[2] == {"dna_knn": "on", "ranker": "score"}
