"""Drift statistics: PSI on key features, predicted-DNA mean shift, and the Evidently data-drift report.

PSI (population stability index) of a feature: ``sum_i (c_i - r_i) * ln(c_i / r_i)`` over bins ``i``, where
``r_i`` / ``c_i`` are the reference / current shares (empty bins floored at ``epsilon``). Numeric features use
the reference deciles as bin edges (saved in ``reference_meta.json``) plus a "missing" bin; categories use
their values; ``genre_mix`` uses the share of each genre among all genre mentions (multi-label).

Evidently runs only when installed (the monitor environment, ``requirements-monitor.txt``); it tests every
input feature (K-S for numbers, chi-square / Z for categories, p < 0.05) and reports the share of drifted
features, plus a separate report on the 12 predicted DNA columns.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from monitoring.features import (
    CATEGORICAL_FEATURES,
    INPUT_FEATURES,
    NUMERIC_FEATURES,
    PREDICTION_COLUMNS,
)


def psi_from_shares(reference: np.ndarray, current: np.ndarray, epsilon: float = 1e-4) -> float:
    """PSI of two share vectors over the same bins."""
    ref = np.clip(np.asarray(reference, dtype=float), epsilon, None)
    cur = np.clip(np.asarray(current, dtype=float), epsilon, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _shares(counts: np.ndarray) -> np.ndarray:
    total = counts.sum()
    return counts / total if total > 0 else np.zeros_like(counts, dtype=float)


def psi_numeric(reference: pd.Series, current: pd.Series, edges: list[float], epsilon: float = 1e-4) -> float:
    """PSI of a numeric feature with fixed inner bin edges and a separate bin for missing values."""

    def counts(values: pd.Series) -> np.ndarray:
        arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        finite = arr[np.isfinite(arr)]
        bins = np.bincount(np.searchsorted(edges, finite, side="right"), minlength=len(edges) + 1)
        return np.append(bins, np.sum(~np.isfinite(arr))).astype(float)

    return psi_from_shares(_shares(counts(reference)), _shares(counts(current)), epsilon)


def psi_categorical(reference: Iterable[Any], current: Iterable[Any], epsilon: float = 1e-4) -> float:
    """PSI of a categorical feature over the union of observed categories."""
    ref, cur = Counter(map(str, reference)), Counter(map(str, current))
    cats = sorted(set(ref) | set(cur))
    r = _shares(np.array([ref[c] for c in cats], dtype=float))
    c = _shares(np.array([cur[c] for c in cats], dtype=float))
    return psi_from_shares(r, c, epsilon)


def genre_mix(frame: pd.DataFrame) -> list[str]:
    """All genre mentions (``"none"`` for movies without a genre)."""
    mentions: list[str] = []
    for genres in frame["genres"]:
        mentions.extend(list(genres) or ["none"])
    return mentions


def psi_table(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    edges: dict[str, list[float]],
    features: list[str],
    epsilon: float = 1e-4,
) -> dict[str, float]:
    """PSI per configured key feature."""
    out: dict[str, float] = {}
    for feature in features:
        if feature == "genre_mix":
            out[feature] = psi_categorical(genre_mix(reference), genre_mix(current), epsilon)
        elif feature in NUMERIC_FEATURES:
            out[feature] = psi_numeric(reference[feature], current[feature], edges.get(feature, []), epsilon)
        else:
            out[feature] = psi_categorical(reference[feature], current[feature], epsilon)
    return {k: round(v, 4) for k, v in out.items()}


def dna_mean_shift(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, float]:
    """|mean(current) - mean(reference)| per predicted DNA dimension."""
    return {
        col.removeprefix("dna_"): round(float(abs(current[col].mean() - reference[col].mean())), 4)
        for col in PREDICTION_COLUMNS
        if col in current and current[col].notna().any()
    }


EvidentlyRunner = Callable[[pd.DataFrame, pd.DataFrame, list[str], list[str], Path | None], dict[str, Any]]


def run_evidently(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    html_path: Path | None = None,
) -> dict[str, Any]:  # pragma: no cover - exercised in the monitor environment (Evidently installed)
    """Evidently ``DataDriftPreset`` on the given columns: drift share, drifted columns, per-column p-values."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    columns = [*numeric, *categorical]
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
    ref = Dataset.from_pandas(reference[columns].reset_index(drop=True), data_definition=definition)
    cur = Dataset.from_pandas(current[columns].reset_index(drop=True), data_definition=definition)
    snapshot = Report([DataDriftPreset()]).run(cur, ref)
    if html_path is not None:
        snapshot.save_html(str(html_path))
    return parse_evidently(snapshot.dict())


def parse_evidently(result: dict[str, Any]) -> dict[str, Any]:
    """Drift share and per-column results from an Evidently snapshot dict."""
    share, count, columns = None, None, {}
    for metric in result.get("metrics", []):
        name = str(metric.get("metric_name", ""))
        value = metric.get("value")
        config = metric.get("config") or {}
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            share, count = float(value.get("share", 0.0)), int(value.get("count", 0))
        elif name.startswith("ValueDrift") and config.get("column"):
            threshold = float(config.get("threshold", 0.05))
            method = str(config.get("method", ""))
            score = float(value) if value is not None else float("nan")
            # p-value methods drift when below the threshold; distance methods when above it
            drifted = score < threshold if "p_value" in method else score > threshold
            columns[str(config["column"])] = {"method": method, "score": round(score, 6), "drifted": bool(drifted)}
    return {"drift_share": share, "drifted_count": count, "columns": columns}


def evidently_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    out_dir: Path | None,
    runner: EvidentlyRunner | None = None,
) -> dict[str, Any]:
    """Input-feature and prediction drift with Evidently; ``available: False`` when it is not installed."""
    runner = runner or run_evidently
    try:
        inputs = runner(
            reference,
            current,
            list(NUMERIC_FEATURES),
            list(CATEGORICAL_FEATURES),
            out_dir / "evidently_input_drift.html" if out_dir else None,
        )
        predictions = runner(
            reference,
            current,
            list(PREDICTION_COLUMNS),
            [],
            out_dir / "evidently_prediction_drift.html" if out_dir else None,
        )
    except ImportError as exc:
        return {"available": False, "note": f"Evidently not installed ({exc}); PSI and mean shift only"}
    return {
        "available": True,
        "input_features": list(INPUT_FEATURES),
        "drift_share": inputs["drift_share"],
        "drifted_count": inputs["drifted_count"],
        "columns": inputs["columns"],
        "prediction_drift_share": predictions["drift_share"],
        "prediction_columns": predictions["columns"],
    }
