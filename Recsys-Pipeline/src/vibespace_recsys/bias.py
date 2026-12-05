"""Step 5.4: bias and exposure checks for both models.

* **Popularity exposure:** share of long-tail movies (bottom 80% by train-period popularity) in the top-10
  lists vs their catalog share.
* **Language exposure:** share of non-English movies in the top-10 lists vs their catalog share.
* **User-group fairness (gated):** NDCG@10 of light vs heavy users (train-history terciles) and of
  ``english`` vs ``international`` users (>= 20% non-English likes); the smaller / larger group mean must be
  >= 0.8. Groups with fewer than ``min_group_users`` queries are reported but not gated.
* **Mitigation:** when a gate fails, a popularity penalty (``score - λ · popularity percentile``) is tried
  for each λ; it is adopted only if the gate then passes and accuracy drops by <= 2%.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from vibespace_recsys.evaluate import nanmean, popularity_percentile

FAIRNESS_GROUPS: dict[str, tuple[str, str]] = {
    "history_group": ("light", "heavy"),
    "language_group": ("english", "international"),
}


def long_tail_mask(popularity: np.ndarray, share: float = 0.8) -> np.ndarray:
    """True for the bottom ``share`` of movies by popularity (percentile rank)."""
    return popularity_percentile(popularity) < share


def exposure(
    top_rows: np.ndarray, popularity: np.ndarray, languages: np.ndarray, long_tail_share: float = 0.8
) -> dict[str, float]:
    """Long-tail and non-English shares in the recommended top-10 vs the catalog."""
    top = np.asarray(top_rows)[:, :10]
    tail = long_tail_mask(popularity, long_tail_share)
    non_en = np.asarray(languages) != "en"
    out = {
        "long_tail_catalog_share": float(tail.mean()),
        "long_tail_top10_share": float(tail[top].mean()) if top.size else float("nan"),
        "non_english_catalog_share": float(non_en.mean()),
        "non_english_top10_share": float(non_en[top].mean()) if top.size else float("nan"),
        "distinct_movies_top10": int(len(np.unique(top))),
    }
    out["long_tail_exposure_ratio"] = out["long_tail_top10_share"] / max(
        out["long_tail_catalog_share"], 1e-12
    )
    out["non_english_exposure_ratio"] = out["non_english_top10_share"] / max(
        out["non_english_catalog_share"], 1e-12
    )
    return out


@dataclass
class FairnessResult:
    """Per-group metric means and the gate decision of one grouping."""

    column: str
    table: dict[str, dict[str, float]]
    compared: tuple[str, str]
    ratio: float | None
    gated: bool
    passed: bool

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return {
            "column": self.column,
            "groups": self.table,
            "compared": list(self.compared),
            "ratio": self.ratio,
            "gated": self.gated,
            "passed": self.passed,
        }


def group_fairness(
    per_query: np.ndarray,
    groups: np.ndarray,
    column: str,
    compared: tuple[str, str],
    min_users: int,
    min_ratio: float,
) -> FairnessResult:
    """Mean metric per group; ratio = smaller / larger mean of the two compared groups."""
    per_query = np.asarray(per_query, dtype=np.float64)
    groups = np.asarray(groups)
    table: dict[str, dict[str, float]] = {}
    for g in sorted({str(x) for x in groups}):
        values = per_query[(groups == g) & np.isfinite(per_query)]
        table[g] = {"n": float(len(values)), "mean": nanmean(values)}
    a, b = compared
    gated = all(g in table and table[g]["n"] >= min_users for g in compared)
    ratio = None
    if a in table and b in table and table[a]["mean"] > 0 and table[b]["mean"] > 0:
        lo, hi = sorted([table[a]["mean"], table[b]["mean"]])
        ratio = lo / hi
    passed = (not gated) or (ratio is not None and ratio >= min_ratio)
    return FairnessResult(column, table, compared, ratio, gated, passed)


def fairness_report(
    per_query: np.ndarray, user_groups: dict[str, np.ndarray], min_users: int, min_ratio: float
) -> dict[str, Any]:
    """All fairness groupings + overall gate."""
    results = [
        group_fairness(per_query, user_groups[col], col, pair, min_users, min_ratio)
        for col, pair in FAIRNESS_GROUPS.items()
        if col in user_groups
    ]
    return {
        "groups": {r.column: r.as_dict() for r in results},
        "passed": all(r.passed for r in results),
        "min_ratio": min_ratio,
    }


def popularity_penalty(
    scores: np.ndarray, rows: np.ndarray, popularity: np.ndarray, weight: float
) -> np.ndarray:
    """``scores - weight * popularity percentile`` of the scored movies."""
    return np.asarray(scores, dtype=np.float64) - weight * popularity_percentile(popularity)[rows]


def try_mitigations(
    evaluate: Callable[[float], dict[str, Any]],
    weights: list[float],
    accuracy_key: str,
    max_loss: float,
) -> dict[str, Any]:
    """Evaluate ``evaluate(λ)`` for λ = 0 and each weight; adopt the smallest λ whose fairness gate passes
    with an accuracy loss <= ``max_loss`` (relative). ``evaluate`` returns ``{accuracy_key, "fairness",
    "exposure"}``."""
    base = evaluate(0.0)
    trials = [{"weight": 0.0, **base}]
    adopted: float | None = None
    for w in weights:
        result = evaluate(w)
        loss = 1.0 - result[accuracy_key] / base[accuracy_key] if base[accuracy_key] > 0 else 0.0
        result["accuracy_loss"] = loss
        trials.append({"weight": w, **result})
        if adopted is None and result["fairness"]["passed"] and loss <= max_loss:
            adopted = w
    return {"trials": trials, "adopted_weight": adopted}


def summarize(name: str, fairness: dict[str, Any], expo: dict[str, float]) -> dict[str, Any]:
    """Compact record for reports and model cards."""
    return {
        "model": name,
        "fairness_passed": fairness["passed"],
        "fairness": {
            col: {"ratio": g["ratio"], "gated": g["gated"], "passed": g["passed"]}
            for col, g in fairness["groups"].items()
        },
        "exposure": expo,
    }
