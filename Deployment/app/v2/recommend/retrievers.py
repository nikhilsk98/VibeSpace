"""Candidate retrievers: pgvector DNA-KNN (default), in-memory DNA-KNN (fallback) and the Part 3 two-tower model.

- :class:`PgVectorDnaRetriever`: nearest neighbours of the query DNA in Postgres (HNSW index on ``movies.dna``,
  L2 distance), with the hard filters inside the SQL so the 100 neighbours are all eligible.
- :class:`InMemoryDnaRetriever`: the same search, exact, over the in-memory catalog snapshot; used when the
  database query fails so a card request still succeeds.
- :class:`TwoTowerRetriever`: the C3 contract, ``vibespace_recsys.serving.TwoTowerEncoder`` (ONNX user tower +
  movie vectors), ``top_k(u, k=200, exclude=seen)``. Only imported when ``RETRIEVER=two_tower``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.v2.catalog import Catalog
from app.v2.recommend.interfaces import PluginUnavailableError, Query


class KnnSource(Protocol):
    """What :class:`PgVectorDnaRetriever` needs from the repository."""

    async def knn_dna(
        self,
        vector: Sequence[float],
        k: int,
        *,
        languages: Sequence[str],
        max_runtime: float | None,
        exclude_genres: Sequence[str],
        exclude_ids: Sequence[int],
        min_votes: int,
    ) -> list[int]:
        """Movie ids nearest to ``vector`` that pass the filters."""
        ...


class PgVectorDnaRetriever:
    """DNA nearest neighbours from Postgres + pgvector."""

    name = "dna_knn"

    def __init__(self, source: Callable[[], KnnSource], min_votes: int = 50) -> None:
        self._source = source
        self.min_votes = min_votes

    async def retrieve(self, query: Query, k: int) -> list[int]:
        """Top ``k`` eligible movies by L2 distance to the query DNA."""
        state = query.state
        return await self._source().knn_dna(
            query.vector.tolist(),
            k,
            languages=state.languages,
            max_runtime=state.max_runtime,
            exclude_genres=state.exclude_genres,
            exclude_ids=sorted(query.seen),
            min_votes=self.min_votes,
        )


class InMemoryDnaRetriever:
    """Exact DNA nearest neighbours over the in-memory catalog (fallback and tests)."""

    name = "dna_knn_memory"

    def __init__(self, catalog: Callable[[], Catalog], min_votes: int = 50) -> None:
        self._catalog = catalog
        self.min_votes = min_votes

    async def retrieve(self, query: Query, k: int) -> list[int]:
        """Top ``k`` eligible movies by L2 distance to the query DNA."""
        catalog = self._catalog()
        state = query.state
        rows = catalog.filter_rows(
            np.arange(len(catalog)),
            languages=state.languages,
            max_runtime=state.max_runtime,
            exclude_genres=state.exclude_genres,
            seen=query.seen,
            min_votes=self.min_votes,
        )
        if rows.size == 0:
            return []
        dist = np.linalg.norm(catalog.dna[rows] - query.vector[None, :], axis=1)
        top = rows[np.argsort(dist, kind="stable")[:k]]
        return [int(catalog.ids[r]) for r in top]


class TwoTowerRetriever:
    """Part 3 two-tower model (contract C3): user tower on the session state, dot product over movie vectors."""

    name = "two_tower"

    def __init__(self, encoder: Any, user_state_cls: Any) -> None:
        self.encoder = encoder
        self._user_state_cls = user_state_cls

    @classmethod
    def load(cls, bundle_dir: Path | None) -> TwoTowerRetriever:
        """Load the bundle; raises :class:`PluginUnavailableError` when the package or bundle is missing."""
        if bundle_dir is None or not Path(bundle_dir).is_dir():
            raise PluginUnavailableError(f"two-tower bundle folder not found: {bundle_dir}")
        try:
            from vibespace_recsys.serving import TwoTowerEncoder, UserState
        except ImportError as exc:  # Part 3 not installed in this image yet
            raise PluginUnavailableError(f"vibespace_recsys is not installed: {exc}") from exc
        return cls(TwoTowerEncoder.load(Path(bundle_dir)), UserState)

    async def retrieve(self, query: Query, k: int) -> list[int]:
        """``top_k(encode_user(state), k, exclude=seen)``."""
        user = self.encoder.encode_user(self._user_state_cls(**asdict(query.state)))
        ids, _scores = self.encoder.top_k(user, k=k, exclude=set(query.seen))
        return [int(i) for i in ids]
