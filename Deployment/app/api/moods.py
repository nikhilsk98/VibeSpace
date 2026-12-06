"""App moods (8) and feelings (6) -> one DNA target, weights and limits (mood mapping v1.1).

- Up to 3 moods: targets and weights are averaged (weights renormalised to sum to 1).
- Seed mode ("Swipe more like [title]"): the seed movie's DNA is blended into the target with weight 0.5.
- A feeling is a v1 current mood: its limits clip the target and penalise movies beyond them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.recommend import MoodMapping, apply_limits, load_mood_mapping

MOOD_IDS = ("hyped", "cozy", "inspired", "scared", "laughing", "mind_blown", "in_love", "thoughtful")
FEELING_IDS = ("drained", "stressed", "bored", "restless", "heartbroken", "fine_actually")
SEED_WEIGHT = 0.5


@dataclass
class AppTarget:
    """Resolved target of one app session."""

    moods: list[str]
    feeling: str | None
    target: np.ndarray
    weights: np.ndarray
    limits: dict[str, dict[str, float]]


class AppMoods:
    """The app's mood mapping."""

    def __init__(self, mapping: MoodMapping, dimensions: Sequence[str]) -> None:
        missing = [m for m in MOOD_IDS if m not in mapping.moods]
        missing += [f for f in FEELING_IDS if f not in mapping.current_moods]
        if missing:
            raise ValueError(f"mood mapping {mapping.version} is missing {missing}")
        self.mapping = mapping
        self.dimensions = list(dimensions)

    @classmethod
    def load(cls, path: Path, dimensions: Sequence[str]) -> AppMoods:
        """Read ``configs/mood_mapping_ui.yaml``."""
        return cls(load_mood_mapping(path, list(dimensions)), dimensions)

    @property
    def version(self) -> str:
        """Mapping version (``v1.1``)."""
        return self.mapping.version

    def resolve(
        self,
        moods: Sequence[str],
        feeling: str | None = None,
        seed: np.ndarray | None = None,
        weight_scale: dict[str, dict[str, float]] | None = None,
    ) -> AppTarget:
        """Target of 1-3 moods (unique), an optional feeling and an optional seed movie DNA.

        ``weight_scale`` (mood -> dimension -> factor, from ``keyword_boost.weight_scale``) re-weights a mood's DNA
        dimensions before the moods are averaged, e.g. less complexity for Mind-blown, whose keywords carry it.
        """
        if not moods:
            raise ValueError("pick at least one mood")
        dims = self.dimensions
        targets = np.array([[self.mapping.moods[m].target[d] for d in dims] for m in moods], dtype=np.float64)
        scale = weight_scale or {}
        weights = np.array(
            [[self.mapping.moods[m].weights[d] * scale.get(m, {}).get(d, 1.0) for d in dims] for m in moods],
            dtype=np.float64,
        )
        weights = weights / weights.sum(axis=1, keepdims=True)
        target = targets.mean(axis=0)
        w = weights.mean(axis=0)
        w = w / w.sum()
        if seed is not None:
            target = (1.0 - SEED_WEIGHT) * target + SEED_WEIGHT * np.asarray(seed, dtype=np.float64)
        limits: dict[str, dict[str, float]] = {}
        if feeling:
            limits = dict(self.mapping.current_moods[feeling].limits)
            if limits:
                target = apply_limits(target, limits, dims)
        return AppTarget(list(moods), feeling, np.clip(target, 0.0, 1.0), w, limits)

    def labels(self) -> dict[str, Any]:
        """``{moods: [{id, label}], feelings: [{id, label}]}`` in the app's order."""
        return {
            "moods": [{"id": m, "label": self.mapping.moods[m].name} for m in MOOD_IDS],
            "feelings": [{"id": f, "label": self.mapping.current_moods[f].name} for f in FEELING_IDS],
        }

    def label(self, mood: str) -> str:
        """Display name of one mood."""
        return self.mapping.moods[mood].name
