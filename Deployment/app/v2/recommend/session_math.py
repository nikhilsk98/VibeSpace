"""Real-time session learning and long-term profiles (no model runs on a swipe).

All vectors are 12 Movie DNA scores in [0, 1].

- **Session vector** ``s`` starts at the mood target ``t`` (after the current-mood caps) and moves on every swipe
  on movie DNA ``m``:  like ``s <- s + 0.3 (m - s)``,  love ``s <- s + 0.5 (m - s)``,
  skip ``s <- s - 0.15 (m - s)``; the result is clipped to [0, 1].
- **Long-term profile** ``p`` = running mean of the DNA of every movie the user liked or loved;
  ``n_likes`` counts them.
- **Query vector** (what candidates are matched against) ``q = caps((1 - h) s + h p)`` with history weight
  ``h = n / (n + 5)``: a new user is matched on the session alone, a long-time user mostly on their taste.
  The session vector itself never absorbs the profile, so session taste stays separate from long-term taste.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from app.recommend import apply_limits
from app.v2.config import SessionRates

Action = Literal["like", "love", "skip"]
ACTIONS: tuple[str, ...] = ("like", "love", "skip")
POSITIVE_ACTIONS: frozenset[str] = frozenset({"like", "love"})


def as_vector(values: Sequence[float] | np.ndarray, dims: int = 12) -> np.ndarray:
    """Float64 copy of a DNA vector, checked for shape and finiteness."""
    vec = np.asarray(values, dtype=np.float64).reshape(-1)
    if vec.shape != (dims,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"expected {dims} finite DNA scores, got shape {vec.shape}")
    return vec.copy()


def update_session(
    session: np.ndarray, movie: np.ndarray, action: str, rates: SessionRates | None = None
) -> np.ndarray:
    """Session vector after one swipe (exact rule above), clipped to [0, 1]."""
    rates = rates or SessionRates()
    s, m = as_vector(session), as_vector(movie)
    if action == "like":
        out = s + rates.like * (m - s)
    elif action == "love":
        out = s + rates.love * (m - s)
    elif action == "skip":
        out = s - rates.skip * (m - s)
    else:
        raise ValueError(f"unknown action '{action}'; use one of {list(ACTIONS)}")
    return np.clip(out, 0.0, 1.0)


def update_profile(profile: np.ndarray | None, n_likes: int, movie: np.ndarray) -> tuple[np.ndarray, int]:
    """Running mean of liked DNA: ``p' = p + (m - p) / (n + 1)``; returns the new profile and count."""
    m = as_vector(movie)
    if profile is None or n_likes <= 0:
        return m, 1
    p = as_vector(profile)
    n = int(n_likes)
    return p + (m - p) / (n + 1), n + 1


def history_weight(n_likes: int, prior: float = 5.0) -> float:
    """``h = n / (n + prior)``: 0 for a new user, approaching 1 with many likes."""
    n = max(int(n_likes), 0)
    return n / (n + prior) if n + prior > 0 else 0.0


def query_vector(
    session: np.ndarray,
    profile: np.ndarray | None,
    n_likes: int,
    limits: dict[str, dict[str, float]] | None,
    dimensions: list[str],
    prior: float = 5.0,
) -> np.ndarray:
    """``caps((1 - h) s + h p)``: session blended with the long-term profile, then the current-mood caps."""
    s = as_vector(session, len(dimensions))
    h = history_weight(n_likes, prior) if profile is not None else 0.0
    q = s if profile is None or h == 0.0 else (1.0 - h) * s + h * as_vector(profile, len(dimensions))
    if limits:
        q = apply_limits(q, limits, dimensions)
    return np.clip(q, 0.0, 1.0)


def replay(
    start: np.ndarray, swipes: Sequence[tuple[np.ndarray, str]], rates: SessionRates | None = None
) -> np.ndarray:
    """Session vector after replaying ``(movie DNA, action)`` swipes in order (rebuilds an expired session)."""
    s = as_vector(start)
    for movie, action in swipes:
        s = update_session(s, movie, action, rates)
    return s
