"""App-like sessions for the v2.1 ranker (fixes the train/serve skew of the v2 ranker).

The v2 ranker was trained on queries whose target DNA is the mean DNA of the user's last 5 likes with uniform
weights, a long MovieLens history and no session vector. The app instead sends (``app/api/service.py``):

* ``target_dna`` / ``target_weights`` = the resolved UI mood target: 1-3 moods of
  ``Deployment/configs/mood_mapping_ui.yaml`` averaged, an optional feeling clipping the target to its limits;
* ``session_dna`` = that target replayed through the session's swipes (passes, then likes) with the app rates
  (like 0.3, love 0.6, skip 0.15);
* ``liked_ids`` / ``skipped_ids`` = the session's swipes; ``profile_dna`` = the stored profile of a signed-in
  user,
  else the mood target.

:class:`AppSessionSampler` builds the same inputs for a MovieLens user: the session = the last 5-20 likes and
0-5 dislikes of the history (two-tower candidates come from that same session, as in the app); the moods are
drawn with a probability that favours moods close to those recent likes (people pick moods they then like);
a feeling with probability 0.5; the profile is the user's long-run mean liked DNA for half of the users
(signed in) and the mood target for the others. Every draw is seeded per user, so all compared models see
identical sessions. The mood resolution mirrors ``AppMoods.resolve`` without the seed movie and keyword weight
scaling (checked against hand-computed values in the tests).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from vibespace_recsys.serving import DNA_DIMENSIONS, UserState

APP_RATES: dict[str, float] = {"like": 0.3, "love": 0.6, "skip": 0.15}  # app/api/scoring.py APP_RATES

DEFAULTS: dict[str, Any] = {
    "mood_count_probs": [0.5, 0.3, 0.2],  # P(1 mood), P(2), P(3)
    "mood_temperature": 0.05,  # softmax over -weighted distance(mood target, mean DNA of the recent likes)
    "feeling_prob": 0.5,
    "session_likes": [5, 20],
    "session_skips": [0, 5],
    "profile_share": 0.5,  # share of sessions with a stored profile (signed-in users)
}


@dataclass
class MoodMapping:
    """UI moods (target + weights) and feelings (limits), dimensions in :data:`DNA_DIMENSIONS` order."""

    version: str
    moods: dict[str, tuple[np.ndarray, np.ndarray]]
    feelings: dict[str, dict[str, dict[str, float]]]
    names: dict[str, str] = field(default_factory=dict)

    @property
    def mood_ids(self) -> list[str]:
        """Mood ids in file order."""
        return list(self.moods)


def load_mood_mapping(path: Path) -> MoodMapping:
    """Read ``mood_mapping_ui.yaml`` (the app's file)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    moods: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    names: dict[str, str] = {}
    for mood_id, spec in (raw.get("moods") or {}).items():
        target = np.array([float(spec["target"][d]) for d in DNA_DIMENSIONS])
        weights = np.array([float(spec["weights"][d]) for d in DNA_DIMENSIONS])
        moods[str(mood_id)] = (target, weights / weights.sum())
        names[str(mood_id)] = str(spec.get("name", mood_id))
    feelings = {
        str(k): {
            str(d): {str(b): float(x) for b, x in lim.items()} for d, lim in (v.get("limits") or {}).items()
        }
        for k, v in (raw.get("current_moods") or {}).items()
    }
    if not moods:
        raise ValueError(f"no moods in {path}")
    return MoodMapping(str(raw.get("version", "unknown")), moods, feelings, names)


def apply_limits(target: np.ndarray, limits: dict[str, dict[str, float]]) -> np.ndarray:
    """Target clipped to a feeling's limits (``app/recommend.py`` apply_limits)."""
    out = np.asarray(target, dtype=np.float64).copy()
    for dim, lim in limits.items():
        i = DNA_DIMENSIONS.index(dim)
        out[i] = min(max(out[i], lim.get("min", 0.0)), lim.get("max", 1.0))
    return out


def resolve(
    mapping: MoodMapping, moods: Sequence[str], feeling: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``(target, weights)`` of 1-3 moods and an optional feeling, as the app resolves them."""
    if not moods:
        raise ValueError("pick at least one mood")
    targets = np.array([mapping.moods[m][0] for m in moods])
    weights = np.array([mapping.moods[m][1] for m in moods])
    weights = weights / weights.sum(axis=1, keepdims=True)
    target = targets.mean(axis=0)
    w = weights.mean(axis=0)
    w = w / w.sum()
    if feeling:
        limits = mapping.feelings.get(feeling, {})
        if limits:
            target = apply_limits(target, limits)
    return np.clip(target, 0.0, 1.0), w


def update_session(
    session: np.ndarray, movie: np.ndarray, action: str, rates: dict[str, float] = APP_RATES
) -> np.ndarray:
    """Session vector after one swipe (``session_math.update_session``), clipped to [0, 1]."""
    s, m = np.asarray(session, dtype=np.float64), np.asarray(movie, dtype=np.float64)
    if action == "like":
        out = s + rates["like"] * (m - s)
    elif action == "love":
        out = s + rates["love"] * (m - s)
    elif action == "skip":
        out = s - rates["skip"] * (m - s)
    else:
        raise ValueError(f"unknown action {action!r}")
    return np.clip(out, 0.0, 1.0)


def session_vector(start: np.ndarray, steps: Iterable[tuple[np.ndarray, str]]) -> np.ndarray:
    """Replay ``(movie DNA, action)`` steps from ``start``."""
    s = np.asarray(start, dtype=np.float64).copy()
    for dna, action in steps:
        s = update_session(s, dna, action)
    return s


@dataclass
class SessionSpec:
    """One sampled app session (what the app would send to the ranker)."""

    moods: list[str]
    feeling: str | None
    target: np.ndarray
    weights: np.ndarray
    session: np.ndarray
    signed_in: bool


class AppSessionSampler:
    """Seeded per-user app-session draws (see the module docstring)."""

    def __init__(self, mapping: MoodMapping, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.mapping = mapping
        self.params = {**DEFAULTS, **(params or {})}
        probs = np.asarray(self.params["mood_count_probs"], dtype=np.float64)
        if probs.shape != (3,) or np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError("mood_count_probs needs 3 non-negative values")
        self._count_probs = probs / probs.sum()
        self.seed = int(seed)
        self._targets = np.array([mapping.moods[m][0] for m in mapping.mood_ids])
        self._weights = np.array([mapping.moods[m][1] for m in mapping.mood_ids])

    def rng(self, user: int) -> np.random.Generator:
        """Generator of one user (independent of the order users are processed in)."""
        return np.random.default_rng([self.seed, int(user) & 0x7FFFFFFF])

    def lengths(self, user: int) -> tuple[int, int]:
        """Number of recent likes and dislikes that form the user's session."""
        rng = self.rng(user)
        lo, hi = (int(x) for x in self.params["session_likes"])
        slo, shi = (int(x) for x in self.params["session_skips"])
        return int(rng.integers(lo, hi + 1)), int(rng.integers(slo, shi + 1))

    def mood_probabilities(self, recent_likes: np.ndarray) -> np.ndarray:
        """P(mood) ∝ exp(-weighted distance(mood target, mean recent liked DNA) / temperature)."""
        if len(recent_likes) == 0:
            return np.full(len(self._targets), 1.0 / len(self._targets))
        mean = np.asarray(recent_likes, dtype=np.float64).mean(axis=0)
        dist = np.sqrt((((self._targets - mean[None, :]) ** 2) * self._weights).sum(axis=1))
        logits = -(dist - dist.min()) / float(self.params["mood_temperature"])
        p = np.exp(logits)
        return p / p.sum()

    def sample(
        self,
        user: int,
        liked_dna: np.ndarray,
        skipped_dna: np.ndarray,
        profile_dna: np.ndarray | None = None,
    ) -> SessionSpec:
        """Moods, feeling, target, weights and session vector of one user's session.

        ``liked_dna`` / ``skipped_dna`` = DNA of the session's likes / dislikes, oldest first."""
        rng = self.rng(user)
        rng.integers(0, 2, size=2)  # the draws of :meth:`lengths` (same stream, kept independent)
        n_moods = int(rng.choice(3, p=self._count_probs)) + 1
        n_moods = min(n_moods, len(self._targets))
        moods = list(
            np.asarray(self.mapping.mood_ids)[
                rng.choice(
                    len(self._targets), size=n_moods, replace=False, p=self.mood_probabilities(liked_dna)
                )
            ]
        )
        feelings = sorted(self.mapping.feelings)
        feeling = (
            str(feelings[int(rng.integers(len(feelings)))])
            if feelings and rng.random() < float(self.params["feeling_prob"])
            else None
        )
        target, weights = resolve(self.mapping, moods, feeling)
        steps = [(d, "skip") for d in skipped_dna] + [(d, "like") for d in liked_dna]  # app replay order
        signed_in = bool(rng.random() < float(self.params["profile_share"])) and profile_dna is not None
        return SessionSpec(moods, feeling, target, weights, session_vector(target, steps), signed_in)

    def state(
        self,
        user: int,
        liked_ids: Sequence[int],
        skipped_ids: Sequence[int],
        dna_of: Callable[[Sequence[int]], np.ndarray],
        profile_dna: np.ndarray | None = None,
    ) -> tuple[UserState, SessionSpec]:
        """The :class:`UserState` the app would build for this session."""
        spec = self.sample(user, dna_of(liked_ids), dna_of(skipped_ids), profile_dna)
        state = UserState(
            liked_ids=[int(m) for m in liked_ids],
            skipped_ids=[int(m) for m in skipped_ids],
            session_dna=spec.session,
            profile_dna=profile_dna if spec.signed_in else spec.target,
            target_dna=spec.target,
            target_weights=spec.weights,
        )
        return state, spec


def truncate_history(history: pd.DataFrame, sampler: AppSessionSampler) -> pd.DataFrame:
    """Each user's session: the last ``n_likes`` likes and ``n_skips`` dislikes of the history (by time)."""
    ordered = history.sort_values(["userId", "timestamp", "movieId"], kind="stable")
    keep: list[pd.DataFrame] = []
    for user, h in ordered.groupby("userId", sort=False):
        n_likes, n_skips = sampler.lengths(int(user))
        likes = h[h["label"] == 1].tail(n_likes)
        skips = h[h["label"] == -1].tail(n_skips) if n_skips else h.iloc[0:0]
        keep.append(pd.concat([likes, skips]).sort_values(["timestamp", "movieId"], kind="stable"))
    if not keep:
        return history.iloc[0:0]
    return pd.concat(keep, ignore_index=True)
