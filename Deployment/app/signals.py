"""Complexity keyword signal (contract D1) and its fallback.

The Movie DNA complexity dimension separates mind-bending films poorly (AUC about 0.59), so Mind-blown and
Thoughtful also lean on TMDB keywords. Contract D1 ships ``movie_signals.parquet`` (``movieId``,
``complexity_kw_score`` 0-1, ``complexity_keywords``, ``mindbend_flag``, ``signals_version``) and the keyword list in
``Data-Pipeline/configs/complexity_keywords.yaml``. Until that is merged the same signal is computed here from the
TMDB keywords already in ``movie_details`` with the YAML when present, else the built-in list below.

score = 1 - exp(-sum(weights of matched keywords) / SCALE): one strong keyword gives about 0.57, two about 0.81.
``mindbend_flag`` = score >= FLAG_THRESHOLD and at least one keyword of weight >= 0.8 ("core" mind-bending idea).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SIGNALS_FALLBACK_VERSION = "builtin-v1"
SCALE = 1.2
FLAG_THRESHOLD = 0.55
CORE_WEIGHT = 0.8

# TMDB keyword -> weight. Chosen from the keywords of well-known mind-bending films (Inception, Memento, Primer,
# The Prestige, Shutter Island, Donnie Darko, Eternal Sunshine, Arrival, Coherence, The Matrix, ...) and their
# frequency in the 61k catalog (rare, specific ideas weigh more than broad themes such as "dystopia").
BUILTIN_KEYWORDS: dict[str, float] = {
    # core ideas (weight >= 0.8)
    "time loop": 1.0,
    "nonlinear timeline": 1.0,
    "time paradox": 1.0,
    "alternate timeline": 1.0,
    "parallel world": 1.0,
    "parallel universe": 1.0,
    "alternative reality": 1.0,
    "multiverse": 1.0,
    "unreliable narrator": 1.0,
    "lucid dreaming": 1.0,
    "dream world": 1.0,
    "false memory": 1.0,
    "mind game": 0.9,
    "mind games": 0.9,
    "split personality": 0.9,
    "dissociative identity disorder": 0.9,
    "paradox": 0.9,
    "determinism": 0.9,
    "free will": 0.8,
    "subconscious": 0.8,
    "perception": 0.8,
    "consciousness": 0.8,
    "metaphysics": 0.8,
    "quantum mechanics": 0.8,
    "twist ending": 0.8,
    "plot twist": 0.8,
    "puzzle": 0.8,
    "existentialism": 0.8,
    # supporting ideas
    "time travel": 0.7,
    "doppelgänger": 0.7,
    "philosophy": 0.7,
    "philosophical": 0.7,
    "surrealism": 0.7,
    "surreal": 0.7,
    "virtual reality": 0.6,
    "alter ego": 0.6,
    "amnesia": 0.6,
    "memory loss": 0.6,
    "hallucination": 0.6,
    "psychological thriller": 0.6,
    "illusion": 0.5,
    "labyrinth": 0.5,
    "memory": 0.5,
    "artificial intelligence (a.i.)": 0.5,
    "complex": 0.5,
    "intellectual": 0.5,
    "allegory": 0.5,
    "dreams": 0.4,
    "dream": 0.4,
    "identity": 0.4,
    "psychological": 0.4,
    "psychological drama": 0.4,
    "paranoia": 0.4,
    "introspective": 0.4,
    "reflective": 0.3,
    "neo-noir": 0.3,
    "dystopia": 0.3,
}


@dataclass(frozen=True)
class KeywordSignal:
    """The complexity keyword signal of one movie."""

    score: float = 0.0
    keywords: tuple[str, ...] = ()
    mindbend: bool = False


@dataclass(frozen=True)
class KeywordList:
    """Keyword weights plus the scoring constants (from D1's YAML or the built-in list)."""

    weights: Mapping[str, float]
    version: str = SIGNALS_FALLBACK_VERSION
    scale: float = SCALE
    flag_threshold: float = FLAG_THRESHOLD
    core_weight: float = CORE_WEIGHT

    def signal(self, keywords: Iterable[str] | None) -> KeywordSignal:
        """Score one movie's TMDB keywords (strongest matches first in ``keywords``)."""
        found = sorted(
            {k for k in (str(x).strip().lower() for x in (() if keywords is None else keywords)) if k in self.weights},
            key=lambda k: (-self.weights[k], k),
        )
        if not found:
            return KeywordSignal()
        total = sum(self.weights[k] for k in found)
        score = round(1.0 - math.exp(-total / self.scale), 4)
        core = any(self.weights[k] >= self.core_weight for k in found)
        return KeywordSignal(score, tuple(found), bool(core and score >= self.flag_threshold))


def keyword_adjustment(
    moods: Iterable[str],
    feeling: str | None,
    scores: Iterable[float],
    mood_boost: Mapping[str, float],
    feeling_boost: Mapping[str, float],
) -> list[float]:
    """Rank-score change per candidate: mean mood boost (0 for moods without one) plus the feeling's, x score."""
    picked = list(moods)
    per_unit = (sum(mood_boost.get(m, 0.0) for m in picked) / len(picked)) if picked else 0.0
    per_unit += feeling_boost.get(feeling or "", 0.0)
    return [per_unit * float(s) for s in scores]


def load_keyword_list(path: Path | None) -> KeywordList:
    """D1's ``complexity_keywords.yaml`` when it exists, else the built-in list.

    Accepted shapes: ``keywords: {keyword: weight}``, ``keywords: [{keyword, weight}]`` or ``keywords: [keyword]``
    (weight 1), with optional ``version``, ``scale``, ``flag_threshold`` and ``core_weight``.
    """
    if path is None or not path.is_file():
        return KeywordList(dict(BUILTIN_KEYWORDS))
    raw: Any = yaml.safe_load(path.read_text()) or {}
    entries = raw.get("keywords", raw) if isinstance(raw, dict) else raw
    weights: dict[str, float] = {}
    if isinstance(entries, dict):
        weights = {str(k).lower(): float(v) for k, v in entries.items() if isinstance(v, int | float)}
    elif isinstance(entries, list):
        for e in entries:
            if isinstance(e, str):
                weights[e.lower()] = 1.0
            elif isinstance(e, dict) and e.get("keyword"):
                weights[str(e["keyword"]).lower()] = float(e.get("weight", 1.0))
    if not weights:
        return KeywordList(dict(BUILTIN_KEYWORDS))
    meta = raw if isinstance(raw, dict) else {}
    return KeywordList(
        weights,
        version=str(meta.get("version", f"yaml:{path.name}")),
        scale=float(meta.get("scale", SCALE)),
        flag_threshold=float(meta.get("flag_threshold", FLAG_THRESHOLD)),
        core_weight=float(meta.get("core_weight", CORE_WEIGHT)),
    )
