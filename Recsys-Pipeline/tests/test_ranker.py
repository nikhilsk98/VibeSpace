"""Ranker: graded labels, metrics vs hand-computed values, candidate sets from the past only, gate."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from vibespace_recsys.ranker import (
    RankingData,
    candidate_lists,
    feature_set,
    grade,
    order_scores,
    ranking_metrics,
)
from vibespace_recsys.serving import FEATURE_COLUMNS


def test_grade() -> None:
    assert grade(np.array([5.0, 4.5, 4.0, 3.5, 1.0])).tolist() == [2, 2, 1, 0, 0]


def _data() -> RankingData:
    feats = pd.DataFrame(np.zeros((6, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS))
    feats["two_tower_score"] = [0.9, 0.5, 0.1, 0.3, 0.2, 0.1]
    return RankingData(
        features=feats,
        labels=np.array([0, 2, 1, 0, 0, 0], dtype=np.int8),
        groups=np.array([3, 3]),
        user_ids=np.array([1, 2]),
        movie_rows=np.array([0, 1, 2, 0, 1, 2]),
        n_relevant_total=np.array([2, 0]),
    )


def test_ranking_metrics_hand_computed() -> None:
    d = _data()
    m = ranking_metrics(d, d.features["two_tower_score"].to_numpy(), k=3)
    # query 1 order: gains [0, 2, 1]; ideal [2, 1, 0]
    dcg = 3 / np.log2(3) + 1 / np.log2(4)
    ideal = 3 + 1 / np.log2(3)
    assert m["ndcg_at_3"] == pytest.approx(dcg / ideal)
    assert m["map_at_3"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert m["recall_at_3"] == 1.0 and m["n_queries"] == 1  # query 2 has no relevant candidate
    perfect = ranking_metrics(d, np.array([0, 3, 2, 0, 0, 0.0]), k=3)
    assert perfect["ndcg_at_3"] == pytest.approx(1.0)


def test_orders_and_subset() -> None:
    d = _data()
    assert order_scores(d, "two_tower").tolist() == d.features["two_tower_score"].tolist()
    assert order_scores(d, "popularity", np.array([5.0, 1.0, 3.0])).tolist() == [5, 1, 3, 5, 1, 3]
    with pytest.raises(ValueError, match="popularity"):
        order_scores(d, "popularity")
    with pytest.raises(ValueError, match="unknown"):
        order_scores(d, "random")
    sub = d.subset_queries(np.array([False, True]))
    assert sub.groups.tolist() == [3] and sub.user_ids.tolist() == [2] and len(sub.features) == 3
    empty = d.subset_queries(np.array([False, False]))
    assert len(empty.features) == 0


def test_candidate_lists_exclude_history() -> None:
    from vibespace_recsys.features import QuerySet

    q = QuerySet(
        np.array([1]), np.zeros((1, 1), np.int32), np.zeros((1, 1), np.int32), np.zeros((1, 12), np.float32)
    )
    q.seen = [np.array([0])]
    rows, scores = candidate_lists(
        np.array([[1.0, 0.0]]), np.array([[1, 0], [0.5, 0], [0.9, 0], [0, 1.0]]), q, 2
    )
    assert rows.tolist() == [[2, 1]] and scores[0, 0] == pytest.approx(0.9)


def test_trained_ranker(trained: dict[str, Any]) -> None:
    card = trained["ranker"]["card"]
    assert card["feature_columns"] == list(feature_set(card["feature_set"]))  # legacy (v2) unless adopted
    assert card["gates"]["passed"]
    assert card["query_sets"]["train"]["queries"] > 0 and card["query_sets"]["test"]["rows"] > 0
    assert set(card["comparison"]["val"]) == {"ranker", "two_tower", "popularity"}
    reports = trained["out"] / "reports" / "ranker"
    for name in ("ranker_report.md", "explain/ranker_shap_summary.png", "explain/ranker_gain_importance.png"):
        assert (reports / name).is_file()
    assert card["explainability"]["shap_rows"] == 200


def test_candidates_come_from_history_before_split(trained: dict[str, Any]) -> None:
    """Validation-period candidates never include movies the user rated in the train period, and the
    features' history length equals the train-period likes + dislikes (nothing from the future)."""
    sets = trained["ranker"]["sets"]
    ctx = trained["ctx"]
    val = sets["val"]
    p = ctx.prepared
    movie_ids = ctx.movies["movieId"].to_numpy()
    for q, sl in enumerate(val.query_slices()[:10]):
        user = val.user_ids[q]
        hist = p.train[p.train.userId == user]
        cands = set(movie_ids[val.movie_rows[sl]].tolist())
        assert not cands & set(hist.movieId)
        expected_len = int((hist.label != 0).sum())
        assert val.features.loc[sl.start, "user_history_len"] == expected_len
        held = p.val[p.val.userId == user].set_index("movieId")["rating"]
        labels = val.labels[sl]
        for m, lab in zip(movie_ids[val.movie_rows[sl]], labels, strict=True):
            assert lab == (grade(np.array([held[m]]))[0] if m in held.index else 0)
