"""v2.1 ranker: app-like sessions, movie signals (D1 + fallback), mood-session evaluator, skew, adoption."""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from vibespace_recsys import app_sessions as aps
from vibespace_recsys import mood_eval, ranker_v21, signals
from vibespace_recsys.serving import (
    DNA_COLUMNS,
    DNA_DIMENSIONS,
    FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
    RankerCatalog,
    UserState,
)

DEPLOYMENT = Path(__file__).resolve().parents[2] / "Deployment"


def _mapping(tmp_path: Path) -> aps.MoodMapping:
    raw = {
        "version": "t",
        "moods": {
            "a": {
                "name": "A",
                "target": dict.fromkeys(DNA_DIMENSIONS, 0.2),
                "weights": {d: (3.0 if d == "energy" else 1.0) for d in DNA_DIMENSIONS},
            },
            "b": {
                "name": "B",
                "target": dict.fromkeys(DNA_DIMENSIONS, 0.8),
                "weights": dict.fromkeys(DNA_DIMENSIONS, 1.0),
            },
            "c": {
                "name": "C",
                "target": dict.fromkeys(DNA_DIMENSIONS, 0.5),
                "weights": dict.fromkeys(DNA_DIMENSIONS, 1.0),
            },
        },
        "current_moods": {
            "calm": {"name": "Calm", "limits": {"energy": {"max": 0.3}, "pace": {"min": 0.6}}},
            "fine": {"name": "Fine", "limits": {}},
        },
    }
    path = tmp_path / "moods.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return aps.load_mood_mapping(path)


# ---------------------------------------------------------------------------- app sessions


def test_resolve_matches_the_app_rules(tmp_path: Path) -> None:
    m = _mapping(tmp_path)
    target, weights = aps.resolve(m, ["a", "b"], None)
    assert np.allclose(target, 0.5)
    wa = np.array([3.0] + [1.0] * 11) / 14
    assert np.allclose(weights, (wa + np.full(12, 1 / 12)) / 2)
    clipped, _ = aps.resolve(m, ["b"], "calm")
    assert clipped[0] == pytest.approx(0.3) and clipped[2] == pytest.approx(0.8)  # max clips, min keeps 0.8
    low, _ = aps.resolve(m, ["a"], "calm")
    assert low[2] == pytest.approx(0.6)  # pace floor
    with pytest.raises(ValueError, match="at least one mood"):
        aps.resolve(m, [])


def test_session_replay_uses_app_rates() -> None:
    s = aps.session_vector(np.full(12, 0.5), [(np.ones(12), "like"), (np.zeros(12), "skip")])
    expected = 0.5 + 0.3 * 0.5  # like: 0.65; skip moves away from 0: 0.65 + 0.15 * 0.65
    assert np.allclose(s, expected + 0.15 * expected)
    assert np.allclose(aps.update_session(np.full(12, 0.5), np.ones(12), "love"), 0.8)
    with pytest.raises(ValueError, match="unknown action"):
        aps.update_session(np.zeros(12), np.zeros(12), "wow")


def test_sampler_is_seeded_per_user_and_mood_choice_follows_likes(tmp_path: Path) -> None:
    m = _mapping(tmp_path)
    sampler = aps.AppSessionSampler(m, {"mood_count_probs": [1, 0, 0], "feeling_prob": 0.0}, seed=1)
    likes = np.full((5, 12), 0.8)
    a = sampler.sample(7, likes, np.zeros((0, 12)))
    sampler.sample(3, likes, np.zeros((0, 12)))
    assert sampler.sample(7, likes, np.zeros((0, 12))).moods == a.moods  # independent of order
    p = sampler.mood_probabilities(likes)
    assert p.argmax() == m.mood_ids.index("b") and p.sum() == pytest.approx(1)
    assert np.allclose(sampler.mood_probabilities(np.zeros((0, 12))), 1 / 3)
    picks = [sampler.sample(u, likes, np.zeros((0, 12))).moods[0] for u in range(200)]
    assert picks.count("b") > 150 and a.feeling is None
    lo, hi = sampler.lengths(11)
    assert 5 <= lo <= 20 and 0 <= hi <= 5
    with pytest.raises(ValueError, match="mood_count_probs"):
        aps.AppSessionSampler(m, {"mood_count_probs": [1, 2]})


def test_sampler_state_profile_and_feelings(tmp_path: Path) -> None:
    m = _mapping(tmp_path)
    sampler = aps.AppSessionSampler(m, {"feeling_prob": 1.0, "profile_share": 1.0}, seed=0)
    dna = {1: np.full(12, 0.9), 2: np.full(12, 0.1)}

    def dna_of(ids: Any) -> np.ndarray:
        return np.array([dna[int(i)] for i in ids]).reshape(-1, 12)

    state, spec = sampler.state(5, [1], [2], dna_of, profile_dna=np.full(12, 0.4))
    assert spec.feeling in ("calm", "fine") and spec.signed_in
    assert np.allclose(state.profile_dna, 0.4) and np.allclose(state.target_dna, spec.target)
    replay = aps.session_vector(spec.target, [(dna[2], "skip"), (dna[1], "like")])
    assert np.allclose(state.session_dna, replay)
    anon = aps.AppSessionSampler(m, {"profile_share": 0.0}, seed=0)
    state2, spec2 = anon.state(5, [1], [], dna_of, profile_dna=np.full(12, 0.4))
    assert not spec2.signed_in and np.allclose(state2.profile_dna, spec2.target)


def test_truncate_history_keeps_the_latest_swipes(tmp_path: Path) -> None:
    sampler = aps.AppSessionSampler(_mapping(tmp_path), {"session_likes": [2, 2], "session_skips": [1, 1]})
    hist = pd.DataFrame(
        {
            "userId": [1] * 6 + [2] * 2,
            "movieId": [10, 11, 12, 13, 14, 15, 20, 21],
            "timestamp": [1, 2, 3, 4, 5, 6, 1, 2],
            "label": [1, 1, -1, 1, -1, 1, 1, -1],
            "rating": [5.0] * 8,
        }
    )
    out = aps.truncate_history(hist, sampler)
    assert out[out.userId == 1].movieId.tolist() == [13, 14, 15]
    assert out[out.userId == 2].movieId.tolist() == [20, 21]
    assert aps.truncate_history(hist.iloc[0:0], sampler).empty


def test_real_app_mood_file_loads() -> None:
    path = DEPLOYMENT / "configs" / "mood_mapping_ui.yaml"
    if not path.is_file():
        pytest.skip("Deployment folder not in this checkout")
    m = aps.load_mood_mapping(path)
    assert {"mind_blown", "thoughtful", "cozy"} <= set(m.mood_ids) and "drained" in m.feelings
    target, weights = aps.resolve(m, ["mind_blown", "thoughtful"], "drained")
    assert target[DNA_DIMENSIONS.index("complexity")] <= 0.5 and weights.sum() == pytest.approx(1)


# ---------------------------------------------------------------------------- signals


def _signal_inputs(tmp_path: Path) -> tuple[dict[str, Path | None], pd.DataFrame]:
    movies = pd.DataFrame({"movieId": [1, 2, 3], "genres": [["mystery"], ["comedy"], ["drama"]]})
    kw = {
        "version": "9",
        "scoring": {
            "genre_prior": {"mystery": 0.06},
            "prior_cap": 0.12,
            "tau": 0.9,
            "flag_threshold": 0.6,
            "flag_min_keywords": 2,
        },
        "positive": {"time loop": 0.9, "Twist  Ending": 0.8},
        "negative": {"slapstick": 0.5},
    }
    (tmp_path / "kw.yaml").write_text(yaml.safe_dump(kw), encoding="utf-8")
    pd.DataFrame(
        {"movieId": [1, 2, 3], "keywords": [["time loop", "twist ending"], ["slapstick", "time loop"], None]}
    ).to_parquet(tmp_path / "catalog.parquet")
    offer = [{"provider_id": 8, "provider_name": "Netflix"}]
    pd.DataFrame(
        {
            "movieId": [1, 2, 3, 3],
            "keywords": [["time loop"], [], [], []],
            "trailer_key": ["k1", "k2", None, None],
            "trailer_embeddable": [True, False, None, None],
            "providers_flatrate": [offer, [], [], []],
            "providers_free": [[], [], [], []],
            "providers_ads": [[], [{"provider_id": 999, "provider_name": "x"}], [], []],
        }
    ).to_parquet(tmp_path / "details.parquet")
    (tmp_path / "tiers.yaml").write_text(
        yaml.safe_dump({"providers": {8: {"name": "Netflix", "tier": "major_subscription"}}}),
        encoding="utf-8",
    )
    paths: dict[str, Path | None] = {
        "movie_signals_file": tmp_path / "missing.parquet",
        "movie_details_file": tmp_path / "details.parquet",
        "movies_catalog_file": tmp_path / "catalog.parquet",
        "complexity_keywords_file": tmp_path / "kw.yaml",
        "provider_tiers_file": tmp_path / "tiers.yaml",
        "providers_file": None,
        "providers_module": None,
    }
    return paths, movies


def test_keyword_fallback_matches_the_d1_formula(tmp_path: Path) -> None:
    paths, movies = _signal_inputs(tmp_path)
    out, info = signals.load_signals(paths, movies)
    e = 0.9 + 0.8
    expected = 0.06 + 0.94 * (1 - np.exp(-e / 0.9))
    assert out.loc[0, "complexity_kw_score"] == pytest.approx(round(expected, 6))
    assert out.loc[1, "complexity_kw_score"] == pytest.approx(round(1 - np.exp(-0.4 / 0.9), 6))
    assert out.loc[2, "complexity_kw_score"] == 0.0
    assert out["mindbend_flag"].tolist() == [True, False, False]
    assert info["complexity"].startswith("fallback: movies_catalog.parquet")
    assert out["has_playable_trailer"].tolist() == [1.0, 0.0, 0.0]
    assert out["provider_tier"].tolist() == [3.0, 2.0, 0.0]  # Netflix; unknown free-with-ads; no offer
    # catalog keywords missing -> movie_details keywords (top 20)
    paths["movies_catalog_file"] = None
    out2, info2 = signals.load_signals(paths, movies)
    assert (
        info2["complexity"].startswith("fallback: movie_details.parquet")
        and out2.loc[1, "complexity_kw_score"] == 0
    )


def test_d1_file_wins_and_missing_inputs_default(tmp_path: Path) -> None:
    paths, movies = _signal_inputs(tmp_path)
    pd.DataFrame(
        {"movieId": [1, 2], "complexity_kw_score": [0.3, 0.7], "mindbend_flag": [False, True]}
    ).to_parquet(tmp_path / "sig.parquet")
    paths["movie_signals_file"] = tmp_path / "sig.parquet"
    out, info = signals.load_signals(paths, movies)
    assert out["complexity_kw_score"].tolist()[:2] == [0.3, 0.7] and np.isnan(
        out.loc[2, "complexity_kw_score"]
    )
    assert out["mindbend_flag"].tolist() == [False, True, False] and info["complexity"].startswith("D1")
    empty, info3 = signals.load_signals(dict.fromkeys(paths), movies)
    assert empty[["complexity_kw_score", "has_playable_trailer", "provider_tier"]].isna().all().all()
    assert not empty["mindbend_flag"].any() and info3["coverage"]["provider_tier"] == 0.0


def test_provider_tiers_with_the_app_canonicaliser(tmp_path: Path) -> None:
    module = DEPLOYMENT / "app" / "api" / "providers.py"
    services = DEPLOYMENT / "configs" / "providers_us.yaml"
    if not module.is_file() or not services.is_file():
        pytest.skip("Deployment folder not in this checkout")
    catalog = signals.load_provider_catalog(module, services, None)
    assert catalog is not None and signals.load_provider_catalog(None, services, None) is None
    details = pd.DataFrame(
        {
            "movieId": [1, 2],
            "providers_flatrate": [[{"provider_id": 1796, "provider_name": "Netflix Standard with Ads"}], []],
            "providers_ads": [[], [{"provider_id": 424242, "provider_name": "Some FAST channel"}]],
        }
    )
    tiers = signals.provider_tiers(details, catalog, {8: "major_subscription"})
    assert tiers.tolist() == [3.0, 2.0]  # ad tier of Netflix -> Netflix; unknown free-with-ads service


# ---------------------------------------------------------------------------- mood evaluator + skew


def _catalog(n: int = 40, seed: int = 0) -> RankerCatalog:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "movieId": np.arange(1, n + 1),
            "genres": [["comedy"] if i % 2 else ["horror"] for i in range(n)],
            "language": ["en"] * n,
            "year": [2000.0] * n,
            "runtime": [100.0] * n,
            "log_popularity": rng.random(n),
            "vote_average": [7.0] * n,
            "has_dna_labels": [True] * n,
            "complexity_kw_score": np.linspace(0, 1, n),
            "mindbend_flag": [False] * n,
            "has_playable_trailer": [1.0, 0.0] * (n // 2),
            "provider_tier": [3.0, 2.0, 0.0, 3.0] * (n // 4),
        }
    )
    dna = rng.random((n, 12))
    for j, c in enumerate(DNA_COLUMNS):
        frame[c] = dna[:, j]
    return RankerCatalog.from_frame(frame, rng.normal(size=(n, 8)))


def test_list_metrics_hand_computed() -> None:
    cat = _catalog()
    m = mood_eval.list_metrics([1, 2, 3, 4], cat, ["horror"], np.full(12, 0.5), np.full(12, 1 / 12))
    assert m["genre_fit"] == 0.5 and m["playable_trailers"] == 0.5 and m["major_services"] == 0.5
    assert m["complexity_kw"] == pytest.approx(np.linspace(0, 1, 40)[:4].mean())
    assert 0 <= m["diversity"] <= 2 and m["dna_distance"] > 0
    assert np.isnan(
        mood_eval.list_metrics([999], cat, ["horror"], np.zeros(12), np.full(12, 1 / 12))["genre_fit"]
    )


def test_simulated_sessions_and_reports(tmp_path: Path) -> None:
    cat = _catalog()
    mapping = _mapping(tmp_path)
    rows: list[pd.DataFrame] = []
    start, after = mood_eval.simulate_session(
        mood_eval.dna_order, mapping, "a", "calm", cat, None, ["horror"], feature_rows=rows
    )
    assert set(start) == set(mood_eval.METRICS) and len(rows) == 1  # serving rows after the swipes only
    assert list(rows[0].columns) == list(FEATURE_COLUMNS) and rows[0]["user_history_len"].iloc[0] == 10
    results, kept = mood_eval.evaluate_models(
        {"dna": mood_eval.dna_order, "pop": lambda f: f["log_popularity"].to_numpy()},
        mapping,
        cat,
        None,
        {"a": ["horror"], "b": ["comedy"], "c": []},
        keep_features="dna",
    )
    assert len(results) == 2 * 3 * 3 * 2 and kept is not None and len(kept) > 0
    paths = mood_eval.write_reports(results, tmp_path / "out")
    assert "Mind-blown" in paths["md"].read_text() and json.loads(paths["json"].read_text())
    assert np.all(np.isneginf(mood_eval.two_tower_order(rows[0])))  # no encoder: no two-tower scores
    assert mood_eval.feature_group("two_tower_rank") == "candidates"
    assert mood_eval.feature_group("dna_absdiff_romance") == "user state"
    assert mood_eval.feature_group("provider_tier") == "movie"


def test_candidates_union_with_two_tower_and_exclude_seen() -> None:
    cat = _catalog()

    class Encoder:
        def encode_user(self, state: UserState) -> np.ndarray:
            return np.zeros(2)

        def top_k(self, u: np.ndarray, k: int, exclude: Any = None) -> tuple[np.ndarray, np.ndarray]:
            ids = [m for m in (40, 39, 1, 999) if m not in (exclude or set())][:k]
            return np.array(ids), np.linspace(1, 0, len(ids)).astype(np.float32)

        def score(self, u: np.ndarray, ids: list[int]) -> np.ndarray:
            return np.full(len(ids), -1.0)

    state = UserState(liked_ids=[1], session_dna=np.full(12, 0.5), target_dna=np.full(12, 0.5))
    ids, tt = mood_eval.candidates(state, cat, Encoder(), n_dna=5, n_two_tower=4)  # type: ignore[arg-type]
    assert 1 not in ids and 999 not in ids and {40, 39} <= set(ids.tolist())
    assert tt[ids.tolist().index(40)] == pytest.approx(1.0) and (tt == -1.0).sum() >= 3


def test_psi_and_feature_skew() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert mood_eval.psi(a, rng.normal(size=5000)) < 0.02
    assert mood_eval.psi(a, rng.normal(loc=1.5, size=5000)) > 0.5
    with_nan = np.where(rng.random(5000) < 0.5, np.nan, a)
    assert mood_eval.psi(a, with_nan) > 0.5  # missing values are their own bin
    assert np.isfinite(mood_eval.psi(np.full(10, np.nan), a))
    skew = mood_eval.feature_skew(pd.DataFrame({"x": a}), {"same": pd.DataFrame({"x": a})}, ["x"])
    assert skew.loc["x", "same"] == pytest.approx(0.0, abs=1e-9) and skew.loc["x", "group"] == "movie"


def test_psi_separates_discrete_values() -> None:
    """Regression: bins came from the reference alone, so a two-valued feature fell into one bin (PSI 0)."""
    serving = np.array([0.0] * 50 + [10.0] * 50)
    training = np.arange(5, 26, dtype=float).repeat(5)
    assert mood_eval.psi(serving, training) > 1.0
    flags = np.array([0.0] * 90 + [1.0] * 10)
    assert mood_eval.psi(flags, np.array([0.0] * 10 + [1.0] * 90)) > 1.0
    assert mood_eval.psi(flags, flags.copy()) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------- ranker v2.1 on the fixture


@pytest.fixture(scope="module")
def app_sets(trained: dict[str, Any]) -> dict[str, Any]:
    from vibespace_recsys.pipeline import ranking_sets

    return ranking_sets(trained["ctx"], trained["out"] / "two_tower" / "model", "app")


def test_app_queries_use_mood_targets_and_short_sessions(
    trained: dict[str, Any], app_sets: dict[str, Any]
) -> None:
    ctx = trained["ctx"]
    train = app_sets["train"]
    assert (
        app_sets["queries"] == "app"
        and train.sessions is not None
        and len(train.sessions) == len(train.groups)
    )
    hist = train.features["user_history_len"].to_numpy()
    assert hist.max() <= 25  # at most 20 likes + 5 dislikes per session
    mapping = ctx.session_sampler().mapping
    spec = train.sessions[0]
    target, _ = aps.resolve(mapping, spec.moods, spec.feeling)
    assert np.allclose(spec.target, target)
    assert set(FEATURE_COLUMNS) == set(train.features.columns)
    assert train.features["complexity_kw_score"].notna().all()  # fixture D1 signals reach the features
    sub = train.subset_queries(np.arange(len(train.groups)) % 2 == 0)
    assert sub.sessions is not None and len(sub.sessions) == len(sub.groups)
    from vibespace_recsys.pipeline import ranking_sets

    with pytest.raises(ValueError, match="training_queries"):
        ranking_sets(ctx, trained["out"] / "two_tower" / "model", "nope")


def test_full_feature_ranker_and_experiment_pieces(
    trained: dict[str, Any], app_sets: dict[str, Any], tmp_path: Path
) -> None:
    from vibespace_recsys.ranker import explain, feature_set, predict, save_ranker_dir, train_ranker
    from vibespace_recsys.serving import Ranker

    ctx = trained["ctx"]
    cfg = ctx.cfg
    params = cfg.ranker_params(True)
    booster = train_ranker(app_sets["train"], app_sets["val"], params, 1, 10, feature_columns=FEATURE_COLUMNS)
    assert list(booster.feature_name()) == list(FEATURE_COLUMNS)
    assert len(predict(booster, app_sets["val"])) == len(app_sets["val"].labels)
    with pytest.raises(ValueError, match="feature_columns"):
        train_ranker(app_sets["train"], app_sets["val"], params, 1, 10, feature_columns=FEATURE_COLUMNS[:3])
    with pytest.raises(ValueError, match="feature_set"):
        feature_set("bogus")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)  # regression: SHAP plot used NumPy's global RNG
        out = explain(booster, app_sets["val"], tmp_path / "explain", 100, 3)
    assert out["shap_rows"] == 100
    save_ranker_dir(booster, tmp_path / "model", ctx.ranker_catalog_frame(), ctx.prepared.plot, {})
    served = Ranker.load(tmp_path / "model")
    assert json.loads((tmp_path / "model" / "ranker.json").read_text())["feature_columns"] == list(
        FEATURE_COLUMNS
    )
    bundle_cat = RankerCatalog.load(tmp_path / "model")
    assert np.allclose(
        np.nan_to_num(bundle_cat.signals["complexity_kw_score"]),
        np.nan_to_num(app_sets["catalog"].signals["complexity_kw_score"]),
    )

    weights = ranker_v21.history_group_weights(ctx, app_sets["train"], 1.0)
    assert weights.shape == (len(app_sets["train"].groups),) and weights.mean() == pytest.approx(1.0)
    groups = ctx.user_groups(app_sets["train"].user_ids)["history_group"]
    rare = pd.Series(groups).value_counts().idxmin()
    assert weights[groups == rare].min() >= weights.max() - 1e-9  # the rarest group gets the largest weight
    weighted = train_ranker(app_sets["train"], app_sets["val"], params, 1, 10, query_weights=weights)
    assert not np.allclose(predict(weighted, app_sets["val"]), predict(booster, app_sets["val"]))
    with pytest.raises(ValueError, match="query_weights"):
        train_ranker(app_sets["train"], app_sets["val"], params, 1, 10, query_weights=np.zeros(len(weights)))
    legacy = train_ranker(
        app_sets["train"], app_sets["val"], params, 1, 10, feature_columns=LEGACY_FEATURE_COLUMNS
    )
    models = {"champion": ranker_v21._scorer(legacy), "cand": served.score}
    sets = {"app": app_sets}
    results = {n: ranker_v21.evaluate_model(ctx, n, s, sets) for n, s in models.items()}
    for r in results.values():
        r.update({k.replace("app_", "history_"): v for k, v in r.items() if k.startswith("app_")})
    decision = ranker_v21.adoption(cfg, results["champion"], results["cand"])
    assert set(decision["checks"]) == {
        "ratio_improves",
        "ratio_gate",
        "bias_gate",
        "long_tail_exposure",
        "non_english_exposure",
    }
    assert decision["adopt"] == all(decision["checks"].values())
    rows = [ranker_v21._row(results[n]) for n in models]
    skew = pd.DataFrame({"before": [0.5, 0.1], "after": [0.05, 0.02]}, index=["a", "b"])
    info = {"split_hash": "x" * 20, "two_tower": "tt", "champion": "c", "signals": ctx.signals()[1]}
    ranker_v21.write_markdown(tmp_path / "r.md", rows, decision, skew, info)
    text = (tmp_path / "r.md").read_text()
    assert "## Decision" in text and "| **mean** | **0.300** | **0.035** |" in text


def test_pipeline_trains_the_full_ranker_on_app_queries(
    trained: dict[str, Any], app_sets: dict[str, Any], tmp_path: Path
) -> None:
    from vibespace_recsys.pipeline import train_ranker_step

    ctx = copy.copy(trained["ctx"])
    ctx.cfg = copy.deepcopy(ctx.cfg)
    ctx.cfg.ranker.update({"feature_set": "full", "training_queries": "app"})
    res = train_ranker_step(
        ctx,
        trained["out"] / "two_tower" / "model",
        tmp_path / "ranker",
        tmp_path / "reports",
        sets=app_sets,
        explain_rows=50,
    )
    card = res["card"]
    assert card["feature_set"] == "full" and card["training_queries"] == "app"
    assert card["feature_columns"] == list(FEATURE_COLUMNS) and "complexity" in card["signals"]
    features = json.loads((tmp_path / "ranker" / "features.json").read_text())
    assert features["signal_columns"] == [
        "complexity_kw_score",
        "mindbend_flag",
        "has_playable_trailer",
        "provider_tier",
    ]


def test_missing_mood_file_is_a_data_error(trained: dict[str, Any]) -> None:
    from vibespace_recsys.errors import DataError

    ctx = copy.copy(trained["ctx"])
    ctx.cfg = copy.deepcopy(ctx.cfg)
    ctx.cache = {}
    ctx.cfg.paths.optional["mood_mapping_file"] = None
    with pytest.raises(DataError, match="mood mapping"):
        ctx.session_sampler()


def test_mood_report_skips_without_the_mood_file(tmp_path: Path) -> None:
    res = mood_eval.run_report(tmp_path / "missing.yaml", tmp_path, tmp_path, tmp_path / "out")
    assert res["status"] == "skipped" and "mood mapping" in res["reason"]
    assert mood_eval.run_report(None, tmp_path, tmp_path, tmp_path / "out")["status"] == "skipped"
