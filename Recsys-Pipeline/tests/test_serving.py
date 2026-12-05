"""C3 serving API: feature columns, feature values on toy data, filters, encoder and ranker loading."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from vibespace_recsys.serving import (
    CATALOG_COLUMNS,
    DNA_COLUMNS,
    DNA_DIMENSIONS,
    FEATURE_COLUMNS,
    Ranker,
    RankerCatalog,
    ServingError,
    TwoTowerEncoder,
    UserState,
    apply_hard_filters,
    build_ranker_features,
)


def toy_catalog() -> RankerCatalog:
    frame = pd.DataFrame(
        {
            "movieId": [1, 2, 3, 4],
            "genres": [["drama"], ["comedy", "drama"], ["horror"], "comedy|romance"],
            "language": ["en", "fr", "en", None],
            "year": [2000, 2010, np.nan, 1990],
            "runtime": [100, 150, 90, np.nan],
            "log_popularity": [1.0, 2.0, 3.0, 4.0],
            "vote_average": [7.0, 6.0, 5.0, 8.0],
            "has_dna_labels": [True, True, False, True],
        }
    )
    for c in DNA_COLUMNS:
        frame[c] = [0.0, 0.5, 1.0, 0.25]
    plot = np.array([[1, 0], [0, 1], [1, 1], [-1, 0]], dtype=np.float32)
    return RankerCatalog.from_frame(frame[list(CATALOG_COLUMNS)], plot)


def test_feature_columns_contract() -> None:
    assert len(FEATURE_COLUMNS) == 25
    assert FEATURE_COLUMNS[:4] == ("two_tower_score", "two_tower_rank", "dna_dist_profile", "dna_dist_target")
    assert FEATURE_COLUMNS[4:16] == tuple(f"dna_absdiff_{d}" for d in DNA_DIMENSIONS)
    assert FEATURE_COLUMNS[16:] == (
        "plot_sim_profile",
        "genre_overlap",
        "language_match",
        "year_gap",
        "log_popularity",
        "vote_average",
        "movie_age",
        "user_history_len",
        "has_dna_labels",
    )


def test_feature_values_hand_computed() -> None:
    cat = toy_catalog()
    state = UserState(liked_ids=[1, 2], skipped_ids=[3])
    f = build_ranker_features(state, [4, 3, 99], cat, two_tower_scores=[0.2, 0.9, 0.5], now_year=2020)
    assert list(f.columns) == list(FEATURE_COLUMNS)
    assert f["two_tower_rank"].tolist() == [3.0, 1.0, 2.0]
    # profile = mean DNA of likes = 0.25 everywhere; target = mean of last 5 likes = 0.25
    assert f.loc[0, "dna_dist_profile"] == pytest.approx(0.0)
    assert f.loc[1, "dna_dist_target"] == pytest.approx(0.75)  # sqrt(sum 1/12 * 0.75^2)
    assert f.loc[1, "dna_absdiff_energy"] == pytest.approx(0.75)
    # mean liked plot = (0.5, 0.5) -> normalised (0.707, 0.707); movie 4 plot (-1, 0)
    assert f.loc[0, "plot_sim_profile"] == pytest.approx(-np.sqrt(0.5))
    # weighted Jaccard: liked profile comedy 0.5, drama 1.0; movie 4 = comedy + romance
    # sum(min) = 0.5, sum(max) = comedy 1 + drama 1 + romance 1 = 3
    assert f.loc[0, "genre_overlap"] == pytest.approx(0.5 / 3)
    assert f.loc[0, "language_match"] == 0.0  # mode of liked languages = en (tie -> first)
    assert f.loc[1, "language_match"] == 1.0
    assert f.loc[0, "year_gap"] == pytest.approx(15.0)  # |1990 - 2005|
    assert np.isnan(f.loc[1, "year_gap"]) and np.isnan(f.loc[1, "movie_age"])
    assert f.loc[0, "movie_age"] == 30.0
    assert f["user_history_len"].tolist() == [3.0, 3.0, 3.0]
    assert f.loc[1, "has_dna_labels"] == 0.0
    assert f.loc[2, ["dna_dist_profile", "vote_average"]].isna().all()  # unknown movie
    assert f.loc[2, "two_tower_score"] == 0.5


def test_explicit_state_vectors_and_languages() -> None:
    cat = toy_catalog()
    w = np.zeros(12)
    w[0] = 2.0
    state = UserState(
        liked_ids=[1],
        profile_dna=[1.0] * 12,
        target_dna=[0.5] * 12,
        target_weights=w,
        languages=["fr"],
    )
    f = build_ranker_features(state, [2, 3], cat)
    assert f.loc[0, "dna_dist_target"] == pytest.approx(0.0)
    assert f.loc[1, "dna_dist_profile"] == pytest.approx(0.0)
    assert f["language_match"].tolist() == [1.0, 0.0]
    assert f["two_tower_score"].isna().all() and f["two_tower_rank"].isna().all()


def test_cold_start_state_has_safe_defaults() -> None:
    f = build_ranker_features(UserState(), [1, 2], toy_catalog())
    assert f["plot_sim_profile"].tolist() == [0.0, 0.0] and f["language_match"].tolist() == [0.0, 0.0]
    assert f.loc[1, "dna_dist_profile"] == pytest.approx(0.0)  # neutral 0.5 profile


def test_state_validation() -> None:
    with pytest.raises(ServingError, match="12 values"):
        build_ranker_features(UserState(profile_dna=[0.1]), [1], toy_catalog())
    with pytest.raises(ServingError, match="non-finite"):
        build_ranker_features(UserState(target_dna=[np.nan] * 12), [1], toy_catalog())
    with pytest.raises(ServingError, match="non-negative"):
        UserState(target_weights=[-1.0] * 12).weights()
    with pytest.raises(ServingError, match="align"):
        build_ranker_features(UserState(), [1, 2], toy_catalog(), two_tower_scores=[1.0])


def test_dataframe_catalog_and_missing_columns() -> None:
    cat = toy_catalog()
    frame = pd.DataFrame({"movieId": cat.movie_ids})
    with pytest.raises(ServingError, match="missing columns"):
        RankerCatalog.from_frame(frame, np.zeros((4, 2)))
    with pytest.raises(ServingError, match="plot_embeddings are required"):
        build_ranker_features(UserState(), [1], frame)


def test_positives_and_seen() -> None:
    s = UserState(liked_ids=[3, 1], loved_ids=[1, 7], skipped_ids=[9])
    assert s.positives() == [3, 1, 7]
    assert s.seen_ids() == {1, 3, 7, 9}
    assert np.allclose(UserState().weights(), 1 / 12)


def test_hard_filters() -> None:
    cat = toy_catalog()
    state = UserState(liked_ids=[1], languages=["en", "fr"], max_runtime=120, exclude_genres=["horror", "x"])
    assert apply_hard_filters(state, [1, 2, 3, 4, 99], cat).tolist() == []
    assert apply_hard_filters(UserState(max_runtime=120), [2, 4], cat).tolist() == [4]  # NaN runtime kept
    assert apply_hard_filters(UserState(exclude_genres=["comedy"]), [1, 2, 3], cat).tolist() == [1, 3]


def test_bundle_dir_errors(tmp_path: Path) -> None:
    with pytest.raises(ServingError, match="not a recsys bundle"):
        TwoTowerEncoder.load(tmp_path)
    with pytest.raises(ServingError, match="not a recsys bundle"):
        Ranker.load(tmp_path)


def test_serving_import_is_light() -> None:
    code = (
        "import sys, vibespace_recsys.serving as s; "
        "assert not {'torch', 'mlflow', 'vibespace_model'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_trained_bundles_serve(trained: dict[str, Any]) -> None:
    """The C3 flow on the fixture-trained bundles: encode -> top_k -> features -> score."""
    tt_dir, rk_dir = trained["out"] / "two_tower", trained["out"] / "ranker"
    enc = TwoTowerEncoder.load(tt_dir)
    cat = RankerCatalog.load(rk_dir)
    ranker = Ranker.load(rk_dir / "model")
    liked = enc.movie_ids[:5].tolist()
    state = UserState(liked_ids=liked, skipped_ids=[int(enc.movie_ids[6])])
    u = enc.encode_user(state)
    assert u.shape == (enc.dim,) and np.linalg.norm(u) == pytest.approx(1.0, abs=1e-5)
    ids, scores = enc.top_k(u, k=20, exclude=state.seen_ids())
    assert len(ids) == 20 and not set(ids.tolist()) & state.seen_ids()
    assert np.all(np.diff(scores) <= 1e-7)
    assert np.allclose(enc.score(u, ids.tolist()), scores, atol=1e-6)
    assert np.isnan(enc.score(u, [123456789])[0])
    feats = build_ranker_features(state, ids, cat, encoder=enc, now_year=2020)
    assert np.allclose(feats["two_tower_score"], scores, atol=1e-6)
    s = ranker.score(feats)
    assert s.shape == (20,) and np.isfinite(s).all()
    assert ranker.score(feats.iloc[:0]).size == 0
    with pytest.raises(ServingError, match="exactly FEATURE_COLUMNS"):
        ranker.score(feats[list(reversed(feats.columns))])
    all_ids, _ = enc.top_k(u, k=10_000, exclude=None)
    assert len(all_ids) == len(enc.movie_ids)
    none, _ = enc.top_k(u, k=5, exclude=enc.movie_ids.tolist())
    assert none.size == 0
