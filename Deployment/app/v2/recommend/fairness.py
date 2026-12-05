"""Group (room) results: fairness-aware score over every member's match.

For one movie with member matches ``x_1 .. x_n`` (each in [0, 1]):

    fairness = mean(x) - 0.5 * max(0, 0.5 - min(x))

A movie everyone likes scores its mean; a movie one member strongly rejects (match below 0.5) loses half of
the gap, so a pure average can no longer pick something one person hates ("least misery" built in).
A member's match is ``1 - weighted DNA distance`` between the movie and that member's query vector, adjusted by
their explicit swipe on it in the room (love +0.15, like +0.10, skip -0.30, then clipped to [0, 1]).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def fairness_score(matches: Sequence[float], penalty: float = 0.5, floor: float = 0.5) -> float:
    """``mean - penalty * max(0, floor - min)``; 0.0 for an empty group."""
    if len(matches) == 0:
        return 0.0
    arr = np.asarray(matches, dtype=np.float64)
    return float(arr.mean() - penalty * max(0.0, floor - float(arr.min())))


def member_matches(movie_dna: np.ndarray, queries: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``1 - sum_d w_d |m_d - q_d|`` for each member query (rows of ``queries``), clipped to [0, 1]."""
    q = np.atleast_2d(np.asarray(queries, dtype=np.float64))
    distance = np.abs(q - np.asarray(movie_dna, dtype=np.float64)[None, :]) @ np.asarray(weights, dtype=np.float64)
    return np.clip(1.0 - distance, 0.0, 1.0)


def adjust_for_feedback(match: float, action: str | None, feedback: Mapping[str, float]) -> float:
    """Member match after their explicit room swipe on the movie (no swipe: unchanged)."""
    if not action:
        return match
    return float(np.clip(match + float(feedback.get(action, 0.0)), 0.0, 1.0))
