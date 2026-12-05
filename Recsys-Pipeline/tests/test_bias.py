"""Bias and exposure metrics, fairness gate, mitigation adoption rule."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vibespace_recsys.bias import (
    exposure,
    fairness_report,
    group_fairness,
    long_tail_mask,
    popularity_penalty,
    summarize,
    try_mitigations,
)


def test_long_tail_and_exposure() -> None:
    pop = np.arange(10, dtype=float)  # movie 9 most popular
    tail = long_tail_mask(pop, 0.8)
    assert tail.sum() == 8 and not tail[8] and not tail[9]
    langs = np.array(["en"] * 5 + ["fr"] * 5)
    top = np.array([[9, 8, 0, 1, 2, 3, 4, 5, 6, 7], [9, 8, 9, 8, 9, 8, 9, 8, 9, 8]])
    e = exposure(top, pop, langs)
    assert e["long_tail_catalog_share"] == pytest.approx(0.8)
    assert e["long_tail_top10_share"] == pytest.approx(8 / 20)
    assert e["long_tail_exposure_ratio"] == pytest.approx(0.5)
    assert e["non_english_catalog_share"] == 0.5
    assert e["non_english_top10_share"] == pytest.approx((2 + 3 + 10) / 20)
    assert e["distinct_movies_top10"] == 10


def test_group_fairness_ratio_and_gating() -> None:
    per_q = np.array([0.2, 0.2, 0.1, 0.1, 0.3, np.nan])
    groups = np.array(["light", "light", "heavy", "heavy", "medium", "heavy"])
    res = group_fairness(per_q, groups, "history_group", ("light", "heavy"), min_users=2, min_ratio=0.8)
    assert res.ratio == pytest.approx(0.5) and res.gated and not res.passed
    assert res.table["heavy"]["n"] == 2  # NaN query ignored
    small = group_fairness(per_q, groups, "history_group", ("light", "heavy"), min_users=3, min_ratio=0.8)
    assert not small.gated and small.passed
    ok = group_fairness(per_q, groups, "history_group", ("light", "heavy"), min_users=2, min_ratio=0.5)
    assert ok.passed and ok.as_dict()["ratio"] == pytest.approx(0.5)


def test_fairness_report_and_summary() -> None:
    per_q = np.array([0.2, 0.19, 0.2, 0.21])
    rep = fairness_report(
        per_q,
        {
            "history_group": np.array(["light", "heavy"] * 2),
            "language_group": np.array(["english"] * 3 + ["international"]),
        },
        min_users=1,
        min_ratio=0.8,
    )
    assert rep["passed"] and set(rep["groups"]) == {"history_group", "language_group"}
    s = summarize("x", rep, {"long_tail_top10_share": 0.1})
    assert s["fairness_passed"] and s["fairness"]["history_group"]["passed"]


def test_popularity_penalty() -> None:
    pop = np.array([1.0, 2.0, 3.0])
    out = popularity_penalty(np.array([1.0, 1.0]), np.array([0, 2]), pop, 0.5)
    assert out.tolist() == [1.0, 0.5]


def test_mitigation_adopted_only_within_accuracy_budget() -> None:
    def evaluate(w: float) -> dict[str, Any]:
        acc = {0.0: 1.0, 0.1: 0.97, 0.2: 0.99}[w]
        passed = w > 0
        return {"acc": acc, "fairness": {"passed": passed}, "exposure": {}}

    res = try_mitigations(evaluate, [0.1, 0.2], "acc", 0.02)
    assert res["adopted_weight"] == 0.2  # 0.1 costs 3% > 2%
    assert res["trials"][1]["accuracy_loss"] == pytest.approx(0.03)
    none = try_mitigations(evaluate, [0.1], "acc", 0.02)
    assert none["adopted_weight"] is None


def test_trained_models_report_bias(trained: dict[str, Any]) -> None:
    for model in ("two_tower", "ranker"):
        card = trained[model]["card"]
        assert "history_group" in card["bias_gate"]["fairness"]["groups"]
        assert 0 <= card["bias_summary"]["exposure"]["long_tail_top10_share"] <= 1
        assert len(card["bias_summary"]["mitigation"]["trials"]) == 4
