"""Monitoring features: one definition for the training reference and for live request logs.

Both sides are reduced to the same columns, so drift is measured on like-for-like data:

- inputs: ``language_group`` (category), ``n_genres``, ``runtime``, ``release_year``, ``overview_length``
  (numbers) and four genre indicators (``genre_drama``, ``genre_comedy``, ``genre_action``,
  ``genre_thriller``: the most common genres);
- predictions: ``dna_<dimension>`` for the 12 Movie DNA scores;
- ``genres``: the genre list itself, used for the genre-mix PSI.

The reference comes from the catalog rows of the champion's training + validation split
(``scripts/build_reference.py``); the current data from ``/predict`` request logs (``monitoring/monitor.py``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

DNA_DIMENSIONS: tuple[str, ...] = (
    "energy",
    "intensity",
    "pace",
    "humor",
    "darkness",
    "hopefulness",
    "emotional_intensity",
    "romance",
    "suspense",
    "complexity",
    "realism",
    "inspiration",
)
TRACKED_GENRES: tuple[str, ...] = ("drama", "comedy", "action", "thriller")
CATEGORICAL_FEATURES: tuple[str, ...] = ("language_group", *(f"genre_{g}" for g in TRACKED_GENRES))
NUMERIC_FEATURES: tuple[str, ...] = ("n_genres", "runtime", "release_year", "overview_length")
INPUT_FEATURES: tuple[str, ...] = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)
PREDICTION_COLUMNS: tuple[str, ...] = tuple(f"dna_{d}" for d in DNA_DIMENSIONS)
LANGUAGE_GROUPS: tuple[str, ...] = ("english", "hindi", "indian_regional", "other_international", "unknown")


def _genre_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v for v in value.split("|") if v]
    if isinstance(value, float) and np.isnan(value):
        return []
    return [str(v) for v in value]


def _with_genre_flags(frame: pd.DataFrame) -> pd.DataFrame:
    for genre in TRACKED_GENRES:
        frame[f"genre_{genre}"] = [("yes" if genre in g else "no") for g in frame["genres"]]
    frame["n_genres"] = [float(len(g)) for g in frame["genres"]]
    return frame


def reference_frame(catalog: pd.DataFrame, dna: np.ndarray | None = None) -> pd.DataFrame:
    """Monitoring columns for catalog rows (``dna``: predicted scores, :data:`DNA_DIMENSIONS` order)."""
    runtime = pd.to_numeric(catalog["runtime"], errors="coerce").astype("float64")
    runtime = runtime.where(runtime > 0)
    overview = catalog["overview"].fillna("").astype(str).str.strip()
    frame = pd.DataFrame(
        {
            "language_group": catalog["language_group"].fillna("unknown").astype(str).to_numpy(),
            "genres": [_genre_list(g) for g in catalog["genres"]],
            "runtime": runtime.to_numpy(),
            "release_year": pd.to_numeric(catalog["year"], errors="coerce").astype("float64").to_numpy(),
            "overview_length": overview.str.len().astype("float64").to_numpy(),
        }
    )
    frame = _with_genre_flags(frame)
    if dna is not None:
        for i, d in enumerate(DNA_DIMENSIONS):
            frame[f"dna_{d}"] = np.asarray(dna, dtype=np.float64)[:, i]
    return frame


def log_frame(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Monitoring columns for ``/predict`` request log payloads (``input`` + ``prediction`` fields)."""
    rows = []
    for rec in records:
        inp = rec.get("input") or {}
        pred = rec.get("prediction") or {}
        row = {
            "language_group": str(inp.get("language_group") or "unknown"),
            "genres": [str(g) for g in (inp.get("genres") or [])],
            "runtime": _num(inp.get("runtime")),
            "release_year": _num(inp.get("release_year")),
            "overview_length": _num(inp.get("overview_length")),
            "timestamp": rec.get("time"),
            "simulation": rec.get("simulation"),
            "model_version": rec.get("model_version"),
        }
        for d in DNA_DIMENSIONS:
            row[f"dna_{d}"] = _num(pred.get(d))
        rows.append(row)
    columns = [
        "language_group",
        "genres",
        "runtime",
        "release_year",
        "overview_length",
        "timestamp",
        "simulation",
        "model_version",
        *PREDICTION_COLUMNS,
    ]
    frame = pd.DataFrame(rows, columns=columns)
    return (
        _with_genre_flags(frame)
        if len(frame)
        else frame.assign(
            **{f"genre_{g}": pd.Series(dtype=object) for g in TRACKED_GENRES}, n_genres=pd.Series(dtype=float)
        )
    )


def _num(value: Any) -> float:
    try:
        return float(value) if value is not None else float("nan")
    except (TypeError, ValueError):
        return float("nan")
