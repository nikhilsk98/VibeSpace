"""Candidate rankers: the score ranker (default and fallback) and the Part 3 LightGBM LambdaRank ranker.

- :class:`ScoreRanker`: ``1 - weighted L1 distance`` to the query DNA, minus the current-mood penalty, plus a small
  rating tie-breaker (the v1 ``/recommend`` score, applied to the personalised query vector).
- :class:`LightGBMRanker`: the C3 contract, ``build_ranker_features(state, ids, catalog)`` +
  ``Ranker.score(features)``. Only imported when ``RANKER=lightgbm``.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.recommend import limit_excess
from app.v2.catalog import Catalog
from app.v2.recommend.interfaces import PluginUnavailableError, Query


def match_scores(dna: np.ndarray, query: Query, dimensions: list[str], penalty: float = 1.0) -> np.ndarray:
    """``1 - sum_d w_d |dna_d - q_d|`` minus ``penalty`` x current-mood excess, clipped to [0, 1]."""
    dna = np.atleast_2d(dna)
    score = 1.0 - np.abs(dna - query.vector[None, :]) @ query.weights
    if query.limits:
        score = score - penalty * limit_excess(dna, query.limits, dimensions)
    return np.clip(score, 0.0, 1.0)


class ScoreRanker:
    """Match score + quality tie-breaker (no learned model)."""

    name = "score"

    def __init__(self, penalty: float = 1.0, quality_weight: float = 0.05) -> None:
        self.penalty = penalty
        self.quality_weight = quality_weight

    def score(self, query: Query, rows: np.ndarray, catalog: Catalog) -> np.ndarray:
        """Relevance of each row."""
        rows = np.asarray(rows, dtype=np.int64)
        base = match_scores(catalog.dna[rows], query, catalog.dimensions, self.penalty)
        return base + self.quality_weight * catalog.quality[rows]


class LightGBMRanker:
    """Part 3 LightGBM LambdaRank ranker (contract C3)."""

    name = "lightgbm"

    def __init__(self, model: Any, build_features: Any, user_state_cls: Any) -> None:
        self.model = model
        self._build = build_features
        self._user_state_cls = user_state_cls

    @classmethod
    def load(cls, bundle_dir: Path | None) -> LightGBMRanker:
        """Load the bundle; raises :class:`PluginUnavailableError` when the package or bundle is missing."""
        if bundle_dir is None or not Path(bundle_dir).is_dir():
            raise PluginUnavailableError(f"ranker bundle folder not found: {bundle_dir}")
        try:
            from vibespace_recsys.serving import (
                Ranker,
                UserState,
                build_ranker_features,
            )
        except ImportError as exc:  # Part 3 not installed in this image yet
            raise PluginUnavailableError(f"vibespace_recsys is not installed: {exc}") from exc
        return cls(Ranker.load(Path(bundle_dir)), build_ranker_features, UserState)

    def score(self, query: Query, rows: np.ndarray, catalog: Catalog) -> np.ndarray:
        """LambdaRank scores of the candidate rows."""
        ids = [int(catalog.ids[r]) for r in rows]
        frame = catalog.frame.rename(columns={"movie_id": "movieId"})
        features = self._build(self._user_state_cls(**asdict(query.state)), ids, frame)
        scores = self.model.score(features)
        return np.asarray(pd.Series(scores).to_numpy(dtype=np.float64))


def normalise(values: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1] (all equal -> all 1), so any ranker's scores mix with MMR similarity."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        return np.ones_like(values)
    return (values - lo) / (hi - lo)
