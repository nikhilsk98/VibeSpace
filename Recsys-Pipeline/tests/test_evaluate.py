"""Metric implementations against hand-computed examples, retrieval helpers and baselines."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vibespace_recsys.evaluate import (
    average_precision_at_k,
    baseline_score_fns,
    dcg,
    evaluate_baselines,
    nanmean,
    ndcg_at_k,
    per_query_retrieval,
    popularity_percentile,
    recall_at_k,
    retrieval_metrics,
    topk_from_scores,
)
from vibespace_recsys.features import QuerySet


def test_recall_hand_computed() -> None:
    assert recall_at_k([5, 3, 9, 1], {3, 1, 7}, 2) == pytest.approx(1 / 3)
    assert recall_at_k([5, 3, 9, 1], {3, 1, 7}, 4) == pytest.approx(2 / 3)
    assert math.isnan(recall_at_k([1], set(), 1))


def test_dcg_and_ndcg_hand_computed() -> None:
    # gains [2, 0, 1]: (2^2-1)/log2(2) + 0 + (2^1-1)/log2(4) = 3 + 0.5
    assert dcg(np.array([2, 0, 1])) == pytest.approx(3.5)
    ideal = 3 + 1 / math.log2(3)
    assert ndcg_at_k([2, 0, 1], [2, 1, 0], 3) == pytest.approx(3.5 / ideal)
    assert ndcg_at_k([0, 1], [0, 1], 1) == pytest.approx(0.0)
    assert math.isnan(ndcg_at_k([0, 0], [0, 0], 2))
    assert dcg(np.array([])) == 0.0


def test_average_precision_hand_computed() -> None:
    # hits at ranks 1 and 3: (1/1 + 2/3) / min(3, 4)
    assert average_precision_at_k([1, 0, 2, 0], 3, 4) == pytest.approx((1 + 2 / 3) / 3)
    assert average_precision_at_k([0, 0], 2, 2) == 0.0
    assert math.isnan(average_precision_at_k([1], 0, 1))


def test_nanmean_and_percentile() -> None:
    assert nanmean([1.0, float("nan"), 3.0]) == 2.0
    assert math.isnan(nanmean([float("nan")]))
    assert popularity_percentile(np.array([10.0, 0.0, 5.0])).tolist() == [1.0, 0.0, 0.5]


def _queries() -> QuerySet:
    pos = np.array([[-1, 0], [-1, 1]], dtype=np.int32)
    neg = np.full((2, 2), -1, dtype=np.int32)
    profile = np.array([[0.9] * 12, [0.1] * 12], dtype=np.float32)
    return QuerySet(
        np.array([1, 2]),
        pos,
        neg,
        profile,
        None,
        [np.array([0]), np.array([1])],
        [np.array([2]), np.array([3])],
    )


def test_topk_excludes_seen_and_sorts() -> None:
    q = _queries()
    scores = np.array([[9, 1, 5, 7], [3, 9, 8, 7]], dtype=np.float32)
    top = topk_from_scores(lambda sl: scores[sl], q, 2, batch=1)
    assert top.tolist() == [[3, 2], [2, 3]]


def test_retrieval_metrics_and_per_query() -> None:
    q = _queries()
    top = np.array([[2, 3], [2, 0]])
    m = retrieval_metrics(top, q, 4, np.array([1.0, 2.0, 3.0, 4.0]), ks=(1, 2))
    assert m["recall_at_1"] == pytest.approx(0.5) and m["recall_at_2"] == pytest.approx(0.5)
    assert m["coverage_at_100"] == pytest.approx(3 / 4)
    per = per_query_retrieval(top, q, k_recall=2)
    assert per["recall_at_100"].tolist() == [1.0, 0.0]
    assert per["ndcg_at_10"][0] == pytest.approx(1.0)


def test_baselines_rank_as_designed() -> None:
    q = _queries()
    pop = np.array([1.0, 2.0, 30.0, 4.0])
    dna = np.vstack([np.full(12, v) for v in (0.0, 0.2, 0.85, 0.1)])
    plot = np.eye(4, dtype=np.float32)
    fns = baseline_score_fns(q, pop, dna, plot)
    assert int(np.argmax(fns["popularity"](slice(0, 1))[0])) == 2
    assert int(np.argmax(fns["dna_similarity"](slice(0, 1))[0])) == 2  # closest to profile 0.9
    assert int(np.argmax(fns["dna_similarity"](slice(1, 2))[0])) == 3  # closest to profile 0.1
    assert int(np.argmax(fns["plot_similarity"](slice(1, 2))[0])) == 1  # its own liked movie
    res = evaluate_baselines(q, pop, dna, plot, k=2)
    assert set(res) == {"popularity", "dna_similarity", "plot_similarity"}
    assert res["dna_similarity"]["recall_at_10"] == pytest.approx(1.0)
