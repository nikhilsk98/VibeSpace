"""Movie-tower inputs and user histories (training side).

Movie-tower input of one movie (``movie_inputs.npy`` row, layout in ``encoder.json``)::

    [12 DNA scores | 384 plot embedding | genres multi-hot | language one-hot (top N + other) |
     scaled year | scaled log popularity]

User-tower input (identical to :meth:`vibespace_recsys.serving.TwoTowerEncoder.user_input`)::

    [mean movie input of the last 50 likes | mean movie input of the last 50 dislikes | profile DNA]

with zeros for an empty history and profile DNA = mean DNA of all earlier likes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from vibespace_recsys.serving import DNA_COLUMNS, N_DIMS, recency_weights

PAD = -1


@dataclass
class MovieInputSpec:
    """Vocabularies and scalers of the movie-tower input (fit on the catalog, no interaction data)."""

    genres: list[str]
    languages: list[str]
    year_fill: float
    year_mean: float
    year_std: float
    pop_mean: float
    pop_std: float
    embedding_dim: int

    @property
    def width(self) -> int:
        """Number of input columns."""
        return N_DIMS + self.embedding_dim + len(self.genres) + len(self.languages) + 1 + 2

    def layout(self) -> dict[str, list[int]]:
        """``{block: [start, stop]}`` column ranges."""
        blocks = [
            ("dna", N_DIMS),
            ("plot", self.embedding_dim),
            ("genres", len(self.genres)),
            ("language", len(self.languages) + 1),
            ("year", 1),
            ("log_popularity", 1),
        ]
        out: dict[str, list[int]] = {}
        start = 0
        for name, size in blocks:
            out[name] = [start, start + size]
            start += size
        return out

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MovieInputSpec:
        """Inverse of :meth:`to_dict`."""
        return cls(**{k: payload[k] for k in cls.__dataclass_fields__})


def fit_movie_inputs(movies: pd.DataFrame, embedding_dim: int, top_languages: int = 12) -> MovieInputSpec:
    """Vocabularies (sorted genres, most frequent languages) and scalers from the catalog."""
    genres = sorted({g for gs in movies["genres"] for g in gs})
    counts = movies["language"].value_counts()
    languages = sorted(counts.index[:top_languages].tolist())
    year = movies["year"].astype(float)
    fill = float(year.median()) if year.notna().any() else 2000.0
    filled = year.fillna(fill)
    pop = movies["log_popularity"].astype(float).fillna(0.0)
    return MovieInputSpec(
        genres=genres,
        languages=languages,
        year_fill=fill,
        year_mean=float(filled.mean()),
        year_std=float(filled.std(ddof=0)) or 1.0,
        pop_mean=float(pop.mean()),
        pop_std=float(pop.std(ddof=0)) or 1.0,
        embedding_dim=embedding_dim,
    )


def movie_input_matrix(movies: pd.DataFrame, plot: np.ndarray, spec: MovieInputSpec) -> np.ndarray:
    """Movie-tower input matrix (n x width, float32), rows aligned with ``movies``."""
    n = len(movies)
    if plot.shape != (n, spec.embedding_dim):
        raise ValueError(f"plot must be {n} x {spec.embedding_dim}, got {plot.shape}")
    genre_col = {g: i for i, g in enumerate(spec.genres)}
    genres = np.zeros((n, len(spec.genres)), dtype=np.float32)
    for r, gs in enumerate(movies["genres"]):
        for g in gs:
            if g in genre_col:
                genres[r, genre_col[g]] = 1.0
    lang_col = {lang: i for i, lang in enumerate(spec.languages)}
    language = np.zeros((n, len(spec.languages) + 1), dtype=np.float32)
    for r, lang in enumerate(movies["language"].astype(str)):
        language[r, lang_col.get(lang, len(spec.languages))] = 1.0
    year = (movies["year"].astype(float).fillna(spec.year_fill).to_numpy() - spec.year_mean) / spec.year_std
    pop = (movies["log_popularity"].astype(float).fillna(0.0).to_numpy() - spec.pop_mean) / spec.pop_std
    matrix = np.hstack(
        [
            movies[list(DNA_COLUMNS)].to_numpy(dtype=np.float32),
            np.asarray(plot, dtype=np.float32),
            genres,
            language,
            year[:, None].astype(np.float32),
            pop[:, None].astype(np.float32),
        ]
    )
    if matrix.shape[1] != spec.width:  # pragma: no cover - layout bug guard
        raise ValueError("movie input width does not match the spec")
    return np.ascontiguousarray(matrix, dtype=np.float32)


# ---------------------------------------------------------------------------- user histories


@dataclass
class QuerySet:
    """A batch of user "queries": padded history indices, profile DNA and (optionally) targets.

    ``pos`` / ``neg``: ``q x history_len`` catalog rows of the last likes / dislikes, ``-1`` padded at the
    front (most recent last). ``target``: catalog row of the positive (training examples only).
    """

    user_ids: np.ndarray
    pos: np.ndarray
    neg: np.ndarray
    profile: np.ndarray
    target: np.ndarray | None = None
    seen: list[np.ndarray] = field(default_factory=list)
    relevant: list[np.ndarray] = field(default_factory=list)
    n_history: np.ndarray | None = None
    as_of: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.user_ids)

    def subset(self, index: np.ndarray) -> QuerySet:
        """Rows selected by an integer index."""
        pick = [int(i) for i in index]
        return QuerySet(
            user_ids=self.user_ids[index],
            pos=self.pos[index],
            neg=self.neg[index],
            profile=self.profile[index],
            target=None if self.target is None else self.target[index],
            seen=[self.seen[i] for i in pick] if self.seen else [],
            relevant=[self.relevant[i] for i in pick] if self.relevant else [],
            n_history=None if self.n_history is None else self.n_history[index],
            as_of=None if self.as_of is None else self.as_of[index],
        )


def _pad_last(values: np.ndarray, length: int) -> np.ndarray:
    out = np.full(length, PAD, dtype=np.int32)
    tail = values[-length:]
    if len(tail):
        out[length - len(tail) :] = tail
    return out


def row_index(movies: pd.DataFrame) -> pd.Series:
    """movieId -> catalog row."""
    return pd.Series(np.arange(len(movies), dtype=np.int64), index=movies["movieId"].to_numpy())


def _profile(dna: np.ndarray, liked_rows: np.ndarray) -> np.ndarray:
    return dna[liked_rows].mean(axis=0) if len(liked_rows) else np.zeros(N_DIMS)


def history_queries(
    history: pd.DataFrame,
    holdout: pd.DataFrame | None,
    users: Iterable[int],
    rows: pd.Series,
    dna: np.ndarray,
    history_len: int,
) -> QuerySet:
    """One query per user: history = all of ``history``; relevant = likes in ``holdout``.

    ``seen`` holds every history movie (excluded from retrieval).
    """
    users = np.asarray(list(users), dtype=np.int64)
    hist = history.sort_values(["userId", "timestamp", "movieId"], kind="stable")
    hist_groups = dict(tuple(hist.groupby("userId", sort=False)))
    hold_groups = (
        dict(tuple(holdout[holdout["label"] == 1].groupby("userId", sort=False)))
        if holdout is not None
        else {}
    )
    q = len(users)
    pos = np.full((q, history_len), PAD, dtype=np.int32)
    neg = np.full((q, history_len), PAD, dtype=np.int32)
    profile = np.zeros((q, N_DIMS), dtype=np.float32)
    n_hist = np.zeros(q, dtype=np.int64)
    as_of = np.zeros(q, dtype=np.int64)
    seen: list[np.ndarray] = []
    relevant: list[np.ndarray] = []
    empty = np.array([], dtype=np.int64)
    for i, user in enumerate(users):
        frame = hist_groups.get(int(user))
        if frame is None:
            seen.append(empty)
        else:
            items = rows.reindex(frame["movieId"].to_numpy()).to_numpy()
            labels = frame["label"].to_numpy()
            liked = items[labels == 1].astype(np.int64)
            pos[i] = _pad_last(liked, history_len)
            neg[i] = _pad_last(items[labels == -1].astype(np.int64), history_len)
            profile[i] = _profile(dna, liked)
            n_hist[i] = int((labels == 1).sum() + (labels == -1).sum())
            as_of[i] = int(frame["timestamp"].max())
            seen.append(items.astype(np.int64))
        held = hold_groups.get(int(user))
        relevant.append(
            rows.reindex(held["movieId"].to_numpy()).to_numpy().astype(np.int64)
            if held is not None
            else empty
        )
    return QuerySet(users, pos, neg, profile, None, seen, relevant, n_hist, as_of)


def training_examples(
    train: pd.DataFrame,
    rows: pd.Series,
    dna: np.ndarray,
    history_len: int,
    min_history: int,
    per_user: int,
    rng: np.random.Generator,
) -> QuerySet:
    """Sampled (history before t, liked movie at t) examples from the train period only."""
    ordered = train.sort_values(["userId", "timestamp", "movieId"], kind="stable")
    user_list: list[int] = []
    pos_list: list[np.ndarray] = []
    neg_list: list[np.ndarray] = []
    prof_list: list[np.ndarray] = []
    targets: list[int] = []
    for user, frame in ordered.groupby("userId", sort=False):
        items = rows.reindex(frame["movieId"].to_numpy()).to_numpy().astype(np.int64)
        labels = frame["label"].to_numpy()
        like_pos = np.flatnonzero(labels == 1)
        eligible = like_pos[min_history:]
        if len(eligible) == 0:
            continue
        chosen = np.sort(rng.choice(eligible, size=min(per_user, len(eligible)), replace=False))
        like_cum = np.cumsum(labels == 1)
        for p in chosen:
            before_labels = labels[:p]
            before_items = items[:p]
            liked = before_items[before_labels == 1]
            user_list.append(int(user))
            pos_list.append(_pad_last(liked, history_len))
            neg_list.append(_pad_last(before_items[before_labels == -1], history_len))
            prof_list.append(_profile(dna, liked))
            targets.append(int(items[p]))
            assert like_cum[p - 1] == len(liked)  # noqa: S101  (internal consistency)
    if not targets:
        raise ValueError("no training examples: users need more than min_history likes in train")
    return QuerySet(
        user_ids=np.asarray(user_list, dtype=np.int64),
        pos=np.vstack(pos_list),
        neg=np.vstack(neg_list),
        profile=np.vstack(prof_list).astype(np.float32),
        target=np.asarray(targets, dtype=np.int64),
    )


def _masked_mean(inputs: np.ndarray, index: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    mask = (index >= 0).astype(np.float32)
    if weights is not None:
        mask = mask * weights[None, :]
    gathered = inputs[np.where(index >= 0, index, 0)] * mask[..., None]
    count = mask.sum(axis=1, keepdims=True)
    return np.divide(
        gathered.sum(axis=1), count, out=np.zeros((len(index), inputs.shape[1]), np.float32), where=count > 0
    )


def user_inputs(
    movie_inputs: np.ndarray, queries: QuerySet, batch: int = 4096, recency_half_life: float | None = None
) -> np.ndarray:
    """User-tower inputs for every query (numpy; same formula as serving and the torch model)."""
    weights = recency_weights(queries.pos.shape[1], recency_half_life) if recency_half_life else None
    out = []
    for start in range(0, len(queries), batch):
        sl = slice(start, start + batch)
        out.append(
            np.hstack(
                [
                    _masked_mean(movie_inputs, queries.pos[sl], weights),
                    _masked_mean(movie_inputs, queries.neg[sl], weights),
                    queries.profile[sl].astype(np.float32),
                ]
            ).astype(np.float32)
        )
    return np.vstack(out) if out else np.zeros((0, 2 * movie_inputs.shape[1] + N_DIMS), np.float32)


def dna_matrix(movies: pd.DataFrame) -> np.ndarray:
    """12 DNA columns as float64."""
    return movies[list(DNA_COLUMNS)].to_numpy(dtype=np.float64)
