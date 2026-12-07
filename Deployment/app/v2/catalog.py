"""In-memory catalog snapshot used by the recommendation flow (filters, ranking features, cards).

The ``movies`` table in Postgres is the source of truth (loaded by ``scripts/load_catalog.py``); the API keeps
one read-only snapshot of it in memory (about 62k rows x 12 floats for the full catalog, a few MB) and reloads
it when ``catalog_versions`` names a newer version. Candidate *retrieval* still runs in Postgres (pgvector HNSW)
or in the two-tower bundle; this snapshot only answers "what is movie X" quickly.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

CARD_COLUMNS = (
    "movie_id",
    "title",
    "year",
    "language",
    "genres",
    "runtime",
    "popularity",
    "vote_average",
    "vote_count",
    "poster_path",
    "trailer_key",
    "has_dna_labels",
    "dna_source",
)


def _genre_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        return [value]
    return [str(g) for g in value]


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    """A column, or an all-missing one of the right length (optional columns)."""
    if name in frame.columns:
        return frame[name]
    return pd.Series([None] * len(frame), index=frame.index, dtype="object")


def _numbers(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(_column(frame, name), errors="coerce").astype("float64")


@dataclass
class Catalog:
    """Read-only snapshot of the movie catalog with Movie DNA as a matrix."""

    version: str
    frame: pd.DataFrame
    dimensions: list[str]
    ids: np.ndarray = field(init=False)
    dna: np.ndarray = field(init=False)
    has_dna: np.ndarray = field(init=False)
    languages: np.ndarray = field(init=False)
    runtime: np.ndarray = field(init=False)
    votes: np.ndarray = field(init=False)
    quality: np.ndarray = field(init=False)
    genre_sets: list[frozenset[str]] = field(init=False)
    kw_score: np.ndarray = field(init=False)  # D1 complexity keyword score, NaN when the catalog has none
    mindbend: np.ndarray = field(init=False)
    _row: dict[int, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        frame = self.frame.reset_index(drop=True)
        missing = [c for c in ("movie_id", "title", *self.dimensions) if c not in frame.columns]
        if missing:
            raise ValueError(f"catalog snapshot is missing columns {missing}")
        self.frame = frame
        self.ids = frame["movie_id"].to_numpy(dtype=np.int64)
        self.dna = frame[list(self.dimensions)].to_numpy(dtype=np.float64)
        self.has_dna = np.all(np.isfinite(self.dna), axis=1)
        self.dna = np.nan_to_num(self.dna, nan=0.0)
        self.languages = _column(frame, "language").fillna("").astype(str).to_numpy()
        self.runtime = _numbers(frame, "runtime").to_numpy(dtype=np.float64)
        self.votes = _numbers(frame, "vote_count").fillna(0).to_numpy(dtype=np.float64)
        rating = _numbers(frame, "vote_average").fillna(0).to_numpy(dtype=np.float64)
        # rating shrunk towards 5/10 for movies with few votes (same Bayesian average as v1 /recommend)
        self.quality = ((rating * self.votes + 5.0 * 500) / (self.votes + 500)) / 10.0
        genres = frame["genres"] if "genres" in frame.columns else pd.Series([[]] * len(frame))
        self.genre_sets = [frozenset(_genre_list(g)) for g in genres]
        self.kw_score = _numbers(frame, "complexity_kw_score").to_numpy(dtype=np.float64)
        self.mindbend = np.array([v is True or v == 1 for v in _column(frame, "mindbend_flag")], dtype=bool)
        self._row = {int(m): i for i, m in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def n_with_dna(self) -> int:
        """Movies that can be recommended (have all 12 DNA scores)."""
        return int(self.has_dna.sum())

    def rows(self, movie_ids: Iterable[int]) -> np.ndarray:
        """Row positions of the given movie ids, unknown ids dropped, order kept."""
        return np.array([self._row[int(m)] for m in movie_ids if int(m) in self._row], dtype=np.int64)

    def row(self, movie_id: int) -> int | None:
        """Row position of one movie id (None when unknown)."""
        return self._row.get(int(movie_id))

    def dna_of(self, movie_id: int) -> np.ndarray | None:
        """DNA vector of one movie (None when unknown or without DNA)."""
        r = self.row(movie_id)
        if r is None or not self.has_dna[r]:
            return None
        return self.dna[r].copy()

    def filter_rows(
        self,
        rows: np.ndarray,
        *,
        languages: Sequence[str] = (),
        max_runtime: float | None = None,
        exclude_genres: Sequence[str] = (),
        seen: Iterable[int] = (),
        min_votes: float = 0.0,
    ) -> np.ndarray:
        """Rows that pass the hard filters (have DNA, language, runtime, excluded genres, not seen, votes)."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return rows
        mask = self.has_dna[rows] & (self.votes[rows] >= float(min_votes))
        if languages:
            mask &= np.isin(self.languages[rows], list(languages))
        if max_runtime is not None:
            mask &= np.nan_to_num(self.runtime[rows], nan=np.inf) <= float(max_runtime)
        if exclude_genres:
            banned = frozenset(exclude_genres)
            mask &= np.array([not (self.genre_sets[r] & banned) for r in rows], dtype=bool)
        seen_set = {int(s) for s in seen}
        if seen_set:
            mask &= np.array([int(self.ids[r]) not in seen_set for r in rows], dtype=bool)
        return rows[mask]

    def record(self, row: int) -> dict[str, Any]:
        """Card fields of one row as plain Python values."""
        movie = self.frame.iloc[int(row)]
        out: dict[str, Any] = {}
        for col in CARD_COLUMNS:
            value = movie.get(col)
            if col == "genres":
                out[col] = _genre_list(value)
            elif value is None or (not isinstance(value, (list, np.ndarray)) and pd.isna(value)):
                out[col] = None
            elif isinstance(value, np.generic):
                out[col] = value.item()
            else:
                out[col] = value
        out["movie_id"] = int(out["movie_id"])
        if out.get("year") is not None:
            out["year"] = int(out["year"])
        return out


def empty_catalog(dimensions: list[str]) -> Catalog:
    """A catalog with no movies (before the first load)."""
    return Catalog(
        version="none", frame=pd.DataFrame(columns=["movie_id", "title", *dimensions]), dimensions=dimensions
    )
