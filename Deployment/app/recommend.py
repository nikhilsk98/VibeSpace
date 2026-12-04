"""Mood-based recommendations over the catalog's predicted Movie DNA.

For a target mood with DNA target ``t`` and weights ``w`` (``sum(w) = 1``):

1. **match score** = ``1 - sum_d w_d * |dna_d - t_d|`` (a weighted L1 distance, so the score is in [0, 1]);
2. an optional **current mood** adds limits (e.g. *anxious* caps darkness at 0.45): the target is clipped to
   the limits and every movie loses ``current_mood_penalty * excess`` for each limit it breaks;
3. **hard filters**: languages, maximum runtime, excluded genres, minimum vote count;
4. **diversity**: maximal marginal relevance (MMR) over the best ``candidate_pool`` movies, with DNA
   similarity ``1 - mean |dna_i - dna_j|``; a small rating bonus (``quality_weight``) breaks ties;
5. **why**: the three dimensions that contribute most to the match (high weight, close to the target).

Mood targets come from ``configs/mood_mapping_v1.yaml``: the mean predicted DNA of 8-9 well-known example
movies per mood, with weights that are higher where the examples agree (low spread), see
:func:`mood_from_examples` and ``scripts/build_mood_mapping.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

WEIGHT_EPSILON = 0.05  # keeps weights finite when all examples agree exactly
LABELS = {
    "energy": ("high-energy", "calm"),
    "intensity": ("intense", "gentle"),
    "pace": ("fast-paced", "slow-burning"),
    "humor": ("funny", "serious"),
    "darkness": ("dark", "light-hearted"),
    "hopefulness": ("hopeful", "bleak"),
    "emotional_intensity": ("emotional", "low-key"),
    "romance": ("romantic", "not romance-driven"),
    "suspense": ("suspenseful", "relaxed"),
    "complexity": ("complex", "easy to follow"),
    "realism": ("realistic", "fantastical"),
    "inspiration": ("inspiring", "cynical"),
}


class UnknownMoodError(ValueError):
    """The requested mood or current mood is not in the mapping."""


@dataclass
class Mood:
    """A target mood: DNA target, weights and the examples they come from."""

    id: str
    name: str
    target: dict[str, float]
    weights: dict[str, float]
    emoji: str = ""
    description: str = ""
    note: str = ""
    examples: list[dict[str, Any]] = field(default_factory=list)

    def top_dimensions(self, n: int = 3) -> list[str]:
        """Dimensions with the largest weights."""
        return [d for d, _ in sorted(self.weights.items(), key=lambda kv: -kv[1])[:n]]


@dataclass
class CurrentMood:
    """How the viewer feels now: per-dimension ``min`` / ``max`` limits."""

    id: str
    name: str
    limits: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class MoodMapping:
    """All moods of one mapping version."""

    version: str
    moods: dict[str, Mood]
    current_moods: dict[str, CurrentMood]

    def mood(self, mood_id: str) -> Mood:
        """Look up a target mood (ids are case-insensitive, ``-`` and spaces count as ``_``)."""
        key = _key(mood_id)
        if key not in self.moods:
            raise UnknownMoodError(f"unknown mood '{mood_id}'; choose from {sorted(self.moods)}")
        return self.moods[key]

    def current(self, mood_id: str | None) -> CurrentMood | None:
        """Look up a current mood (None when not given)."""
        if not mood_id:
            return None
        key = _key(mood_id)
        if key not in self.current_moods:
            raise UnknownMoodError(f"unknown current_mood '{mood_id}'; choose from {sorted(self.current_moods)}")
        return self.current_moods[key]


def _key(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_").replace("&", "and")


def load_mood_mapping(path: Path, dimensions: list[str]) -> MoodMapping:
    """Read the mood mapping YAML and check every mood has a complete, normalised target and weights."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    moods: dict[str, Mood] = {}
    for mood_id, spec in (raw.get("moods") or {}).items():
        target, weights = spec.get("target") or {}, spec.get("weights") or {}
        missing = [d for d in dimensions if d not in target or d not in weights]
        if missing:
            raise ValueError(f"mood {mood_id}: target / weights missing {missing} (run build_mood_mapping.py)")
        total = sum(float(weights[d]) for d in dimensions)
        if total <= 0:
            raise ValueError(f"mood {mood_id}: weights must be positive")
        moods[mood_id] = Mood(
            id=mood_id,
            name=str(spec.get("name", mood_id)),
            target={d: float(target[d]) for d in dimensions},
            weights={d: float(weights[d]) / total for d in dimensions},
            emoji=str(spec.get("emoji", "")),
            description=str(spec.get("description", "")),
            note=str(spec.get("note", "")),
            examples=list(spec.get("examples") or []),
        )
    current: dict[str, CurrentMood] = {}
    for mood_id, spec in (raw.get("current_moods") or {}).items():
        limits = {d: {k: float(v) for k, v in lim.items()} for d, lim in (spec.get("limits") or {}).items()}
        unknown = sorted(set(limits) - set(dimensions))
        if unknown:
            raise ValueError(f"current mood {mood_id}: unknown dimensions {unknown}")
        current[mood_id] = CurrentMood(id=mood_id, name=str(spec.get("name", mood_id)), limits=limits)
    if not moods:
        raise ValueError(f"{path} defines no moods")
    return MoodMapping(version=str(raw.get("version", "v1")), moods=moods, current_moods=current)


def mood_from_examples(dna: np.ndarray, dimensions: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Target = mean DNA of the examples; weight ∝ 1 / (spread + ε), normalised to sum to 1."""
    dna = np.asarray(dna, dtype=np.float64)
    if dna.ndim != 2 or dna.shape[0] < 2 or dna.shape[1] != len(dimensions):
        raise ValueError("need at least two example movies with one score per dimension")
    target = dna.mean(axis=0)
    raw = 1.0 / (dna.std(axis=0) + WEIGHT_EPSILON)
    weights = raw / raw.sum()
    return (
        {d: round(float(v), 4) for d, v in zip(dimensions, target, strict=True)},
        {d: round(float(v), 4) for d, v in zip(dimensions, weights, strict=True)},
    )


# ---------------------------------------------------------------------------- scoring


def apply_limits(target: np.ndarray, limits: dict[str, dict[str, float]], dimensions: list[str]) -> np.ndarray:
    """Target clipped to the current mood's limits."""
    adjusted = target.copy()
    for d, lim in limits.items():
        i = dimensions.index(d)
        adjusted[i] = min(max(adjusted[i], lim.get("min", 0.0)), lim.get("max", 1.0))
    return adjusted


def limit_excess(dna: np.ndarray, limits: dict[str, dict[str, float]], dimensions: list[str]) -> np.ndarray:
    """Per movie: total amount by which the DNA breaks the current mood's limits."""
    excess = np.zeros(len(dna))
    for d, lim in limits.items():
        col = dna[:, dimensions.index(d)]
        if "max" in lim:
            excess += np.clip(col - lim["max"], 0.0, None)
        if "min" in lim:
            excess += np.clip(lim["min"] - col, 0.0, None)
    return excess


def match_scores(dna: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``1 - weighted L1 distance`` for every row of ``dna``, in [0, 1]."""
    return 1.0 - np.abs(dna - target[None, :]) @ weights


def mmr_select(relevance: np.ndarray, dna: np.ndarray, k: int, lam: float) -> list[int]:
    """Greedy maximal marginal relevance: ``lam * relevance - (1 - lam) * max similarity to picked``."""
    n = len(relevance)
    if n == 0 or k <= 0:
        return []
    chosen: list[int] = [int(np.argmax(relevance))]
    max_sim = 1.0 - np.abs(dna - dna[chosen[0]]).mean(axis=1)
    while len(chosen) < min(k, n):
        value = lam * relevance - (1.0 - lam) * max_sim
        value[chosen] = -np.inf
        nxt = int(np.argmax(value))
        chosen.append(nxt)
        max_sim = np.maximum(max_sim, 1.0 - np.abs(dna - dna[nxt]).mean(axis=1))
    return chosen


def explain(
    dna_row: np.ndarray, target: np.ndarray, weights: np.ndarray, dimensions: list[str], n: int = 3
) -> list[dict[str, Any]]:
    """The ``n`` dimensions contributing most to the match: ``w_d * (1 - |dna_d - t_d|)``."""
    contribution = weights * (1.0 - np.abs(dna_row - target))
    reasons = []
    for i in np.argsort(-contribution)[:n]:
        d = dimensions[int(i)]
        high, low = LABELS.get(d, (d, f"low {d}"))
        if target[i] >= 0.6:
            word = high
        elif target[i] <= 0.4:
            word = low
        else:
            word = f"balanced {d.replace('_', ' ')}"
        reasons.append(
            {
                "dimension": d,
                "movie_score": round(float(dna_row[i]), 3),
                "target": round(float(target[i]), 3),
                "text": f"{word} ({d.replace('_', ' ')} {dna_row[i]:.2f}, mood wants {target[i]:.2f})",
            }
        )
    return reasons


class Recommender:
    """Catalog DNA table + mood mapping -> ranked, filtered, diversified recommendations."""

    def __init__(
        self,
        catalog: pd.DataFrame,
        mapping: MoodMapping,
        dimensions: list[str],
        settings: dict[str, Any] | None = None,
        poster_base_url: str = "https://image.tmdb.org/t/p/w342",
        trailer_base_url: str = "https://www.youtube.com/watch?v=",
    ) -> None:
        self.catalog = catalog.reset_index(drop=True)
        self.mapping = mapping
        self.dimensions = list(dimensions)
        self.cfg = {
            "candidate_pool": 200,
            "mmr_lambda": 0.75,
            "min_vote_count": 50,
            "quality_weight": 0.05,
            "current_mood_penalty": 1.0,
            "explain_top": 3,
            **(settings or {}),
        }
        self.poster_base_url = poster_base_url
        self.trailer_base_url = trailer_base_url
        self.dna = self.catalog[self.dimensions].to_numpy(dtype=np.float64)
        votes = pd.to_numeric(self.catalog.get("vote_count"), errors="coerce").fillna(0).to_numpy()
        rating = pd.to_numeric(self.catalog.get("vote_average"), errors="coerce").fillna(0).to_numpy()
        # rating shrunk towards 5/10 for movies with few votes (Bayesian average with 500 pseudo-votes)
        self.quality = ((rating * votes + 5.0 * 500) / (votes + 500)) / 10.0
        self.votes = votes
        self.languages = self.catalog.get("language", pd.Series([""] * len(self.catalog))).fillna("").to_numpy()
        self.runtime = pd.to_numeric(self.catalog.get("runtime"), errors="coerce").to_numpy(dtype=np.float64)
        self.genre_sets = [set(g) for g in self.catalog["genres"]]

    def filter_mask(self, languages: list[str], max_runtime: float | None, exclude_genres: list[str]) -> np.ndarray:
        """Movies that pass the hard filters."""
        mask = self.votes >= float(self.cfg["min_vote_count"])
        if languages:
            mask &= np.isin(self.languages, languages)
        if max_runtime is not None:
            mask &= np.nan_to_num(self.runtime, nan=np.inf) <= max_runtime
        if exclude_genres:
            banned = set(exclude_genres)
            mask &= np.array([not (g & banned) for g in self.genre_sets], dtype=bool)
        return mask

    def recommend(
        self,
        mood: str,
        current_mood: str | None = None,
        languages: list[str] | None = None,
        max_runtime: float | None = None,
        exclude_genres: list[str] | None = None,
        k: int = 10,
    ) -> dict[str, Any]:
        """Top ``k`` movies for ``mood`` with match scores and explanations."""
        target_mood = self.mapping.mood(mood)
        now = self.mapping.current(current_mood)
        target = np.array([target_mood.target[d] for d in self.dimensions])
        weights = np.array([target_mood.weights[d] for d in self.dimensions])
        if now and now.limits:
            target = apply_limits(target, now.limits, self.dimensions)

        score = match_scores(self.dna, target, weights)
        if now and now.limits:
            score = score - float(self.cfg["current_mood_penalty"]) * limit_excess(
                self.dna, now.limits, self.dimensions
            )
        score = np.clip(score, 0.0, 1.0)
        mask = self.filter_mask(languages or [], max_runtime, exclude_genres or [])
        candidates = np.flatnonzero(mask)
        ranking = score[candidates] + float(self.cfg["quality_weight"]) * self.quality[candidates]
        pool = candidates[np.argsort(-ranking)[: int(self.cfg["candidate_pool"])]]
        picked = mmr_select(
            score[pool] + float(self.cfg["quality_weight"]) * self.quality[pool],
            self.dna[pool],
            k,
            float(self.cfg["mmr_lambda"]),
        )
        results = [self._card(int(pool[i]), float(score[pool[i]]), target, weights) for i in picked]
        return {
            "mood": target_mood.id,
            "current_mood": now.id if now else None,
            "results": results,
            "candidates_after_filters": int(len(candidates)),
        }

    def _card(self, row: int, score: float, target: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
        movie = self.catalog.iloc[row]
        poster = movie.get("poster_path")
        trailer = movie.get("trailer_key")
        year = movie.get("year")
        runtime = movie.get("runtime")
        return {
            "movie_id": int(movie["movieId"]),
            "title": str(movie["title"]),
            "year": int(year) if pd.notna(year) else None,
            "language": str(movie.get("language")) if pd.notna(movie.get("language")) else None,
            "genres": list(movie["genres"]),
            "runtime": float(runtime) if pd.notna(runtime) else None,
            "poster_url": f"{self.poster_base_url}{poster}" if isinstance(poster, str) and poster else None,
            "trailer_url": f"{self.trailer_base_url}{trailer}" if isinstance(trailer, str) and trailer else None,
            "match_score": round(score, 4),
            "why": explain(self.dna[row], target, weights, self.dimensions, int(self.cfg["explain_top"])),
        }
