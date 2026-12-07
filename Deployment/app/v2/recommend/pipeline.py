"""The API v2 recommendation flow (orchestrator).

    mood target + current-mood caps
      -> query vector q = caps((1 - h) s + h p)           (session_math.query_vector, h = n / (n + 5))
      -> candidates: two-tower top-200 (C3, RETRIEVER=two_tower) U pgvector DNA-KNN top-100
      -> hard filters: has DNA, language, runtime, excluded genres, already seen, minimum votes
      -> ranker: LightGBM LambdaRank (C3, RANKER=lightgbm) or score = 1 - weighted distance (fallback)
      -> MMR, lambda = 0.7 (relevance vs DNA similarity to the cards already picked)
      -> cards with "why": the 3 dimensions that contribute most to the match

Every stage is timed (``timings_ms``) and traced (OpenTelemetry span ``recommend.<stage>``). A failing plugin never
fails the request: a failing retriever is skipped (the in-memory DNA search stands in when nothing is left) and a
failing ranker falls back to the score ranker; the fallback is reported in ``fallbacks``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from opentelemetry import trace

from app.recommend import LABELS, MoodMapping, apply_limits, mmr_select
from app.v2.catalog import Catalog
from app.v2.recommend.interfaces import Query, Ranker, Retriever
from app.v2.recommend.rankers import ScoreRanker, match_scores, normalise

LOGGER = logging.getLogger("vibespace.v2.recommend")

# plugin failures at request time, per process (a retriever or the ranker raised and the fallback served instead);
# /model-info reports them because the startup wiring only knows which plugins loaded, not whether they work
_FAILURES: Counter[str] = Counter()
_LAST_ERROR: dict[str, str] = {}
_FAILURES_LOCK = threading.Lock()


def _record_failure(plugin: str, exc: Exception) -> None:
    with _FAILURES_LOCK:
        _FAILURES[plugin] += 1
        _LAST_ERROR[plugin] = f"{type(exc).__name__}: {exc}"[:300]


def runtime_fallbacks() -> dict[str, dict[str, Any]]:
    """``{"ranker:lightgbm": {"count": n, "last_error": "..."}}`` since this process started (empty when none)."""
    with _FAILURES_LOCK:
        return {k: {"count": n, "last_error": _LAST_ERROR.get(k, "")} for k, n in sorted(_FAILURES.items())}


def reset_runtime_fallbacks() -> None:
    """Forget the recorded failures (tests)."""
    with _FAILURES_LOCK:
        _FAILURES.clear()
        _LAST_ERROR.clear()


TRACER = trace.get_tracer("vibespace.v2.recommend")


@dataclass
class MoodTarget:
    """A mood resolved to vectors: target (after caps), weights and the current mood's limits."""

    mood: str
    current_mood: str | None
    target: np.ndarray
    weights: np.ndarray
    limits: dict[str, dict[str, float]]


def mood_target(mapping: MoodMapping, mood: str, current_mood: str | None, dimensions: list[str]) -> MoodTarget:
    """Target DNA and weights of ``mood``, clipped to the ``current_mood`` caps (raises ``UnknownMoodError``)."""
    target_mood = mapping.mood(mood)
    now = mapping.current(current_mood)
    target = np.array([target_mood.target[d] for d in dimensions], dtype=np.float64)
    weights = np.array([target_mood.weights[d] for d in dimensions], dtype=np.float64)
    limits = dict(now.limits) if now else {}
    if limits:
        target = apply_limits(target, limits, dimensions)
    return MoodTarget(target_mood.id, now.id if now else None, target, weights, limits)


def explain_card(
    dna_row: np.ndarray, query: np.ndarray, weights: np.ndarray, dimensions: list[str], n: int = 3
) -> list[dict[str, Any]]:
    """The ``n`` dimensions contributing most to the match: ``w_d (1 - |dna_d - q_d|)``."""
    contribution = weights * (1.0 - np.abs(dna_row - query))
    reasons = []
    for i in np.argsort(-contribution, kind="stable")[:n]:
        d = dimensions[int(i)]
        high, low = LABELS.get(d, (d, f"low {d}"))
        word = high if query[i] >= 0.6 else low if query[i] <= 0.4 else f"balanced {d.replace('_', ' ')}"
        reasons.append(
            {
                "dimension": d,
                "movie_score": round(float(dna_row[i]), 3),
                "target": round(float(query[i]), 3),
                "text": f"{word} ({d.replace('_', ' ')} {dna_row[i]:.2f}, your vibe {query[i]:.2f})",
            }
        )
    return reasons


@dataclass
class Recommendation:
    """Cards plus the facts needed to log and debug the request."""

    cards: list[dict[str, Any]]
    timings_ms: dict[str, float]
    retrievers: list[str]
    ranker: str
    n_candidates: int
    n_after_filters: int
    catalog_version: str
    fallbacks: list[str] = field(default_factory=list)


class RecommendationPipeline:
    """Runs the flow above for one :class:`Query`."""

    def __init__(
        self,
        catalog: Callable[[], Catalog],
        retrievers: Sequence[tuple[Retriever, int]],
        ranker: Ranker,
        *,
        fallback_retriever: Retriever,
        fallback_ranker: ScoreRanker,
        mmr_lambda: float = 0.7,
        explain_top: int = 3,
        min_votes: int = 50,
        current_mood_penalty: float = 1.0,
        poster_base_url: str = "https://image.tmdb.org/t/p/w342",
        trailer_base_url: str = "https://www.youtube.com/watch?v=",
    ) -> None:
        if not retrievers:
            raise ValueError("at least one retriever is required")
        self._catalog = catalog
        self.retrievers = list(retrievers)
        self.ranker = ranker
        self.fallback_retriever = fallback_retriever
        self.fallback_ranker = fallback_ranker
        self.mmr_lambda = mmr_lambda
        self.explain_top = explain_top
        self.min_votes = min_votes
        self.penalty = current_mood_penalty
        self.poster_base_url = poster_base_url
        self.trailer_base_url = trailer_base_url

    @property
    def retriever_names(self) -> list[str]:
        """Names of the configured retrievers."""
        return [r.name for r, _ in self.retrievers]

    async def _retrieve(self, retriever: Retriever, k: int, query: Query, fallbacks: list[str]) -> list[int]:
        try:
            with TRACER.start_as_current_span(f"recommend.retrieve.{retriever.name}"):
                return await retriever.retrieve(query, k)
        except Exception as exc:  # noqa: BLE001 - one failing plugin must not fail the request
            LOGGER.warning("retriever %s failed: %s: %s", retriever.name, type(exc).__name__, exc)
            _record_failure(f"retriever:{retriever.name}", exc)
            fallbacks.append(f"retriever:{retriever.name}")
            return []

    async def recommend(self, query: Query) -> Recommendation:
        """Cards for ``query`` (at most ``query.k``, fewer when the filters leave fewer)."""
        catalog = self._catalog()
        timings: dict[str, float] = {}
        fallbacks: list[str] = []
        started = time.perf_counter()

        # 1. candidates (retrievers run concurrently)
        t = time.perf_counter()
        results = await asyncio.gather(*(self._retrieve(r, k, query, fallbacks) for r, k in self.retrievers))
        sources: dict[int, list[str]] = {}
        for (retriever, _), ids in zip(self.retrievers, results, strict=True):
            for movie_id in ids:
                sources.setdefault(int(movie_id), []).append(retriever.name)
        if not sources:
            fallback_k = max(k for _, k in self.retrievers)
            for movie_id in await self._retrieve(self.fallback_retriever, fallback_k, query, fallbacks):
                sources.setdefault(int(movie_id), []).append(self.fallback_retriever.name)
            if sources:
                fallbacks.append(f"retriever:{self.fallback_retriever.name}")
        timings["retrieve"] = (time.perf_counter() - t) * 1000.0

        # 2. hard filters (again, in memory: two-tower candidates were not filtered)
        t = time.perf_counter()
        rows = catalog.filter_rows(
            catalog.rows(sources),
            languages=query.state.languages,
            max_runtime=query.state.max_runtime,
            exclude_genres=query.state.exclude_genres,
            seen=query.seen,
            min_votes=self.min_votes,
        )
        timings["filter"] = (time.perf_counter() - t) * 1000.0

        # 3. ranking
        t = time.perf_counter()
        ranker_name = self.ranker.name
        with TRACER.start_as_current_span("recommend.rank"):
            try:
                raw = self.ranker.score(query, rows, catalog) if rows.size else np.zeros(0)
            except Exception as exc:  # noqa: BLE001 - fall back to the score ranker
                LOGGER.warning("ranker %s failed: %s: %s", self.ranker.name, type(exc).__name__, exc)
                _record_failure(f"ranker:{self.ranker.name}", exc)
                fallbacks.append(f"ranker:{self.ranker.name}")
                ranker_name = self.fallback_ranker.name
                raw = self.fallback_ranker.score(query, rows, catalog)
        relevance = normalise(raw)
        match = match_scores(catalog.dna[rows], query, catalog.dimensions, self.penalty) if rows.size else raw
        timings["rank"] = (time.perf_counter() - t) * 1000.0

        # 4. diversity (MMR) and cards
        t = time.perf_counter()
        with TRACER.start_as_current_span("recommend.mmr"):
            picked = mmr_select(relevance, catalog.dna[rows], query.k, self.mmr_lambda) if rows.size else []
        cards = [
            self._card(catalog, int(rows[i]), float(match[i]), float(relevance[i]), sources, query) for i in picked
        ]
        timings["mmr"] = (time.perf_counter() - t) * 1000.0
        timings["total"] = (time.perf_counter() - started) * 1000.0
        return Recommendation(
            cards=cards,
            timings_ms={k: round(v, 2) for k, v in timings.items()},
            retrievers=self.retriever_names,
            ranker=ranker_name,
            n_candidates=len(sources),
            n_after_filters=int(rows.size),
            catalog_version=catalog.version,
            fallbacks=fallbacks,
        )

    def _card(
        self,
        catalog: Catalog,
        row: int,
        match: float,
        relevance: float,
        sources: dict[int, list[str]],
        query: Query,
    ) -> dict[str, Any]:
        movie = catalog.record(row)
        poster, trailer = movie.get("poster_path"), movie.get("trailer_key")
        return {
            "movie_id": movie["movie_id"],
            "title": str(movie["title"]),
            "year": movie.get("year"),
            "language": movie.get("language"),
            "genres": movie.get("genres") or [],
            "runtime": movie.get("runtime"),
            "poster_url": f"{self.poster_base_url}{poster}" if isinstance(poster, str) and poster else None,
            "trailer_url": f"{self.trailer_base_url}{trailer}" if isinstance(trailer, str) and trailer else None,
            "match_score": round(match, 4),
            "rank_score": round(relevance, 4),
            "dna_source": movie.get("dna_source"),
            "sources": sources.get(movie["movie_id"], []),
            "why": explain_card(catalog.dna[row], query.vector, query.weights, catalog.dimensions, self.explain_top),
        }
