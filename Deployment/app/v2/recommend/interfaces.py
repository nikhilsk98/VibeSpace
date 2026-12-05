"""Plugin interfaces of the recommendation flow: retrievers produce candidates, rankers order them.

Production plugins (``retrievers.py`` / ``rankers.py``): pgvector DNA-KNN, the Part 3 two-tower encoder, the Part 3
LightGBM ranker and the score ranker (1 - weighted DNA distance). Tests use the fakes in ``tests/v2``.
The flags ``RETRIEVER`` (``two_tower`` | ``dna``) and ``RANKER`` (``lightgbm`` | ``score``) choose them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from app.v2.catalog import Catalog


@dataclass
class UserState:
    """Everything known about the viewer right now (same fields as the C3 ``vibespace_recsys`` UserState)."""

    liked_ids: list[int]
    loved_ids: list[int]
    skipped_ids: list[int]
    session_dna: np.ndarray
    profile_dna: np.ndarray
    target_dna: np.ndarray
    target_weights: np.ndarray
    languages: list[str] = field(default_factory=list)
    max_runtime: float | None = None
    exclude_genres: list[str] = field(default_factory=list)


@dataclass
class Query:
    """One recommendation request after the session math: what to match and what to leave out."""

    state: UserState
    vector: np.ndarray  # q = caps((1 - h) s + h p), the DNA the cards are matched against
    weights: np.ndarray  # mood weights (sum 1)
    limits: dict[str, dict[str, float]]  # current-mood caps
    seen: set[int]
    k: int


@runtime_checkable
class Retriever(Protocol):
    """Candidate generator."""

    name: str

    async def retrieve(self, query: Query, k: int) -> list[int]:
        """Up to ``k`` candidate movie ids, best first (already-seen movies may be left out)."""
        ...


@runtime_checkable
class Ranker(Protocol):
    """Candidate scorer."""

    name: str

    def score(self, query: Query, rows: np.ndarray, catalog: Catalog) -> np.ndarray:
        """Relevance of each catalog row (higher is better; any scale)."""
        ...


class PluginUnavailableError(RuntimeError):
    """A requested plugin's bundle or package is missing (the flow falls back to the DNA plugins)."""
