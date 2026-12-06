"""Serving API of the recsys models (contract C3). Light dependencies only: numpy, pandas, lightgbm and
onnxruntime (no PyTorch, no MLflow, no training code).

Usage (see README "Serving example")::

    from vibespace_recsys.serving import (
        UserState, TwoTowerEncoder, Ranker, RankerCatalog, build_ranker_features, FEATURE_COLUMNS,
    )
    enc = TwoTowerEncoder.load(two_tower_bundle_dir)    # ONNX user tower, movie_vectors.npy, movie_ids
    u = enc.encode_user(state)                          # np.ndarray[64], L2-normalised
    ids, scores = enc.top_k(u, k=200, exclude=seen)     # dot-product retrieval over the movie vectors
    catalog = RankerCatalog.load(ranker_bundle_dir)     # or RankerCatalog.from_frame(df, plot_embeddings)
    feats = build_ranker_features(state, ids, catalog, two_tower_scores=scores)  # exactly FEATURE_COLUMNS
    ranker = Ranker.load(ranker_bundle_dir)
    order = np.argsort(-ranker.score(feats))

The same :func:`build_ranker_features` builds the training rows, so training and serving features match
by construction.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DNA_DIMENSIONS: tuple[str, ...] = (
    "energy",
    "intensity",
    "pace",
    "humor",
    "darkness",
    "hopefulness",
    "emotional_intensity",
    "romance",
    "suspense",
    "complexity",
    "realism",
    "inspiration",
)
DNA_COLUMNS: tuple[str, ...] = tuple(f"dna_{d}" for d in DNA_DIMENSIONS)
N_DIMS = len(DNA_DIMENSIONS)
TARGET_LAST_LIKES = 5  # target DNA stand-in: mean DNA of the last 5 likes

#: Ranker feature columns, in this exact order (part of contract C3).
FEATURE_COLUMNS: tuple[str, ...] = (
    "two_tower_score",
    "two_tower_rank",
    "dna_dist_profile",
    "dna_dist_target",
    *(f"dna_absdiff_{d}" for d in DNA_DIMENSIONS),
    "plot_sim_profile",
    "genre_overlap",
    "language_match",
    "year_gap",
    "log_popularity",
    "vote_average",
    "movie_age",
    "user_history_len",
    "has_dna_labels",
)

#: Columns a catalog frame needs for :meth:`RankerCatalog.from_frame`.
CATALOG_COLUMNS: tuple[str, ...] = (
    "movieId",
    *DNA_COLUMNS,
    "genres",
    "language",
    "year",
    "runtime",
    "log_popularity",
    "vote_average",
    "has_dna_labels",
)


def recency_weights(history_len: int, half_life: float | None) -> np.ndarray:
    """Weight of each history column (front-padded, most recent last): ``0.5 ** (age / half_life)``.

    ``None`` (or 0) = uniform weights, i.e. the plain mean used before v2.1.
    """
    if not half_life:
        return np.ones(history_len, dtype=np.float32)
    if half_life < 0:
        raise ValueError(f"recency_half_life must be positive, got {half_life}")
    age = np.arange(history_len - 1, -1, -1, dtype=np.float64)
    return (0.5 ** (age / float(half_life))).astype(np.float32)


class ServingError(ValueError):
    """A bundle is incomplete or an input does not match the contract."""


def _vector(value: Sequence[float] | np.ndarray | None, name: str) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (N_DIMS,):
        raise ServingError(f"{name} must have {N_DIMS} values, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ServingError(f"{name} contains non-finite values")
    return arr


@dataclass
class UserState:
    """What the app knows about a user or session (contract C3).

    ``liked_ids`` / ``loved_ids`` / ``skipped_ids`` are MovieLens ``movieId`` values, oldest first. The DNA
    vectors have the 12 dimensions in :data:`DNA_DIMENSIONS` order; any of them may be ``None`` and is then
    derived from the likes (profile = mean liked DNA, target = mean DNA of the last 5 likes, weights uniform).
    ``languages``, ``max_runtime`` and ``exclude_genres`` are hard filters (see :func:`apply_hard_filters`);
    ``languages`` also drives the ``language_match`` feature.
    """

    liked_ids: list[int] = field(default_factory=list)
    loved_ids: list[int] = field(default_factory=list)
    skipped_ids: list[int] = field(default_factory=list)
    session_dna: Sequence[float] | np.ndarray | None = None
    profile_dna: Sequence[float] | np.ndarray | None = None
    target_dna: Sequence[float] | np.ndarray | None = None
    target_weights: Sequence[float] | np.ndarray | None = None
    languages: list[str] = field(default_factory=list)
    max_runtime: float | None = None
    exclude_genres: list[str] = field(default_factory=list)

    def positives(self) -> list[int]:
        """Liked then loved ids, without repeats, most recent last."""
        seen: set[int] = set()
        out: list[int] = []
        for movie_id in [*self.liked_ids, *self.loved_ids]:
            key = int(movie_id)
            if key not in seen:
                seen.add(key)
                out.append(key)
        return out

    def seen_ids(self) -> set[int]:
        """Every movie the user already reacted to."""
        return {int(m) for m in [*self.liked_ids, *self.loved_ids, *self.skipped_ids]}

    def weights(self) -> np.ndarray:
        """Normalised target weights (uniform when not given)."""
        w = _vector(self.target_weights, "target_weights")
        if w is None:
            return np.full(N_DIMS, 1.0 / N_DIMS)
        if np.any(w < 0) or w.sum() <= 0:
            raise ServingError("target_weights must be non-negative with a positive sum")
        return w / w.sum()


def _resolve_model_dir(bundle_dir: str | Path, marker: str) -> Path:
    """Accept a bundle root (``<root>/model/<marker>``) or the model folder itself."""
    root = Path(bundle_dir)
    for candidate in (root / "model", root):
        if (candidate / marker).is_file():
            return candidate
    raise ServingError(f"{root} is not a recsys bundle: {marker} not found")


def _index_of(movie_ids: np.ndarray) -> dict[int, int]:
    return {int(m): i for i, m in enumerate(movie_ids)}


# ---------------------------------------------------------------------------- two-tower retrieval


class TwoTowerEncoder:
    """ONNX user tower + precomputed movie vectors and movie-tower inputs."""

    def __init__(
        self,
        session: Any,
        movie_ids: np.ndarray,
        movie_vectors: np.ndarray,
        movie_inputs: np.ndarray,
        meta: dict[str, Any],
    ) -> None:
        self.session = session
        self.movie_ids = np.asarray(movie_ids, dtype=np.int64)
        self.movie_vectors = np.ascontiguousarray(movie_vectors, dtype=np.float32)
        self.movie_inputs = np.ascontiguousarray(movie_inputs, dtype=np.float32)
        self.meta = meta
        self.history_len = int(meta.get("history_len", 50))
        self.dna_slice = slice(*meta.get("dna_slice", [0, N_DIMS]))
        self._index = _index_of(self.movie_ids)
        self._input_name = session.get_inputs()[0].name
        if len(self.movie_ids) != len(self.movie_vectors) or len(self.movie_ids) != len(self.movie_inputs):
            raise ServingError("movie_ids, movie_vectors and movie_inputs have different lengths")

    @classmethod
    def load(cls, bundle_dir: str | Path) -> TwoTowerEncoder:
        """Load ``user_tower.onnx``, ``movie_vectors.npy``, ``movie_ids.parquet``, ``movie_inputs.npy``."""
        import onnxruntime as ort

        model_dir = _resolve_model_dir(bundle_dir, "user_tower.onnx")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(model_dir / "user_tower.onnx"), options, providers=["CPUExecutionProvider"]
        )
        meta = json.loads((model_dir / "encoder.json").read_text(encoding="utf-8"))
        ids = pd.read_parquet(model_dir / "movie_ids.parquet")["movieId"].to_numpy()
        vectors = np.load(model_dir / "movie_vectors.npy")
        inputs = np.load(model_dir / "movie_inputs.npy")
        return cls(session, ids, vectors, inputs, meta)

    @property
    def dim(self) -> int:
        """Embedding size."""
        return int(self.movie_vectors.shape[1])

    def indices(self, movie_ids: Iterable[int]) -> np.ndarray:
        """Catalog rows of the known ids (unknown ids are dropped)."""
        return np.array([self._index[int(m)] for m in movie_ids if int(m) in self._index], dtype=np.int64)

    def _history_mean(self, rows: np.ndarray) -> np.ndarray:
        """Mean (recency-weighted when the model was trained so) of the movie inputs of ``rows``."""
        if not len(rows):
            return np.zeros(self.movie_inputs.shape[1], dtype=np.float32)
        half_life = self.meta.get("recency_half_life")
        if not half_life:
            return self.movie_inputs[rows].mean(axis=0)
        w = recency_weights(self.history_len, half_life)[-len(rows) :]
        return (self.movie_inputs[rows] * w[:, None]).sum(axis=0) / w.sum()

    def user_input(self, state: UserState) -> np.ndarray:
        """User tower input: [mean inputs of the last N likes | of the last N skips | profile DNA].

        Models trained with ``recency_half_life`` (``encoder.json``) weight the means towards recent swipes.
        """
        pos = self.indices(state.positives())[-self.history_len :]
        neg = self.indices(state.skipped_ids)[-self.history_len :]
        liked = self._history_mean(pos)
        skipped = self._history_mean(neg)
        profile = _vector(state.profile_dna, "profile_dna")
        if profile is None:
            all_pos = self.indices(state.positives())
            profile = (
                self.movie_inputs[all_pos, self.dna_slice].mean(axis=0) if len(all_pos) else np.zeros(N_DIMS)
            )
        return np.concatenate([liked, skipped, profile]).astype(np.float32)

    def encode_inputs(self, inputs: np.ndarray) -> np.ndarray:
        """Run the ONNX user tower on a batch of user inputs; rows are L2-normalised."""
        batch = np.atleast_2d(np.asarray(inputs, dtype=np.float32))
        (out,) = self.session.run(None, {self._input_name: batch})
        return np.asarray(out, dtype=np.float32)

    def encode_user(self, state: UserState) -> np.ndarray:
        """64-d L2-normalised user vector."""
        return self.encode_inputs(self.user_input(state)[None, :])[0]

    def score(self, user_vector: np.ndarray, movie_ids: Sequence[int]) -> np.ndarray:
        """Dot-product scores of given movies (NaN for ids not in the catalog)."""
        out = np.full(len(movie_ids), np.nan, dtype=np.float32)
        for i, movie_id in enumerate(movie_ids):
            row = self._index.get(int(movie_id))
            if row is not None:
                out[i] = float(self.movie_vectors[row] @ user_vector)
        return out

    def top_k(
        self, user_vector: np.ndarray, k: int = 200, exclude: Iterable[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Best ``k`` movies by dot product, without ``exclude``; returns (movie ids, scores), best first."""
        scores = self.movie_vectors @ np.asarray(user_vector, dtype=np.float32)
        if exclude is not None:
            rows = self.indices(exclude)
            if len(rows):
                scores = scores.copy()
                scores[rows] = -np.inf
        k = int(min(k, int(np.isfinite(scores).sum())))
        if k <= 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        part = np.argpartition(-scores, k - 1)[:k]
        best = part[np.argsort(-scores[part], kind="stable")]
        return self.movie_ids[best], scores[best].astype(np.float32)


# ---------------------------------------------------------------------------- ranker features


def _genre_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [g.strip() for g in value.replace("|", ",").split(",") if g.strip()]
    if isinstance(value, float) and np.isnan(value):
        return []
    return [str(g) for g in value]


@dataclass
class RankerCatalog:
    """Per-movie data the ranker features need, aligned by row."""

    movie_ids: np.ndarray
    dna: np.ndarray
    plot: np.ndarray
    genre_names: list[str]
    genres: np.ndarray
    language: np.ndarray
    year: np.ndarray
    runtime: np.ndarray
    log_popularity: np.ndarray
    vote_average: np.ndarray
    has_dna_labels: np.ndarray
    _index: dict[int, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._index = _index_of(self.movie_ids)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, plot_embeddings: np.ndarray) -> RankerCatalog:
        """Build from a frame with :data:`CATALOG_COLUMNS` and plot embeddings aligned with its rows."""
        missing = [c for c in CATALOG_COLUMNS if c not in frame.columns]
        if missing:
            raise ServingError(f"catalog frame is missing columns {missing}")
        if len(plot_embeddings) != len(frame):
            raise ServingError("plot_embeddings must have one row per catalog row")
        genre_lists = [_genre_list(v) for v in frame["genres"]]
        names = sorted({g for gs in genre_lists for g in gs})
        col = {g: i for i, g in enumerate(names)}
        multi = np.zeros((len(frame), len(names)), dtype=np.float32)
        for r, gs in enumerate(genre_lists):
            for g in gs:
                multi[r, col[g]] = 1.0
        plot = np.asarray(plot_embeddings, dtype=np.float32)
        norms = np.linalg.norm(plot, axis=1, keepdims=True)
        plot = np.divide(plot, norms, out=np.zeros_like(plot), where=norms > 0)
        return cls(
            movie_ids=frame["movieId"].to_numpy(dtype=np.int64),
            dna=frame[list(DNA_COLUMNS)].to_numpy(dtype=np.float64),
            plot=plot,
            genre_names=names,
            genres=multi,
            language=frame["language"].fillna("unknown").astype(str).to_numpy(),
            year=pd.to_numeric(frame["year"], errors="coerce").to_numpy(dtype=np.float64),
            runtime=pd.to_numeric(frame["runtime"], errors="coerce").to_numpy(dtype=np.float64),
            log_popularity=pd.to_numeric(frame["log_popularity"], errors="coerce").to_numpy(dtype=np.float64),
            vote_average=pd.to_numeric(frame["vote_average"], errors="coerce").to_numpy(dtype=np.float64),
            has_dna_labels=frame["has_dna_labels"].fillna(False).astype(bool).to_numpy(),
        )

    @classmethod
    def load(cls, bundle_dir: str | Path) -> RankerCatalog:
        """Load ``catalog.parquet`` + ``catalog_plot.npy`` from a ranker bundle."""
        model_dir = _resolve_model_dir(bundle_dir, "catalog.parquet")
        frame = pd.read_parquet(model_dir / "catalog.parquet")
        return cls.from_frame(frame, np.load(model_dir / "catalog_plot.npy").astype(np.float32))

    def __len__(self) -> int:
        return len(self.movie_ids)

    def rows(self, movie_ids: Iterable[int]) -> np.ndarray:
        """Rows of the given ids; -1 for unknown ids."""
        return np.array([self._index.get(int(m), -1) for m in movie_ids], dtype=np.int64)

    def known_rows(self, movie_ids: Iterable[int]) -> np.ndarray:
        """Rows of the known ids only (order kept)."""
        rows = self.rows(movie_ids)
        return rows[rows >= 0]


def _weighted_l2(dna: np.ndarray, ref: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sqrt(((dna - ref[None, :]) ** 2) @ weights)


def _rank_desc(scores: np.ndarray) -> np.ndarray:
    """1 = highest score; NaN scores get NaN ranks."""
    ranks = np.full(len(scores), np.nan)
    finite = np.flatnonzero(np.isfinite(scores))
    order = finite[np.argsort(-scores[finite], kind="stable")]
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def build_ranker_features(
    state: UserState,
    ids: Sequence[int] | np.ndarray,
    catalog: RankerCatalog | pd.DataFrame,
    two_tower_scores: Sequence[float] | np.ndarray | None = None,
    encoder: TwoTowerEncoder | None = None,
    now_year: float | None = None,
    plot_embeddings: np.ndarray | None = None,
) -> pd.DataFrame:
    """One row per candidate with exactly :data:`FEATURE_COLUMNS` (in order).

    ``two_tower_scores`` (aligned with ``ids``) come from :meth:`TwoTowerEncoder.top_k`; when omitted they
    are computed with ``encoder`` if given, else left NaN (LightGBM treats NaN as missing). Candidates not
    in the catalog get NaN movie features. ``now_year`` defaults to the current UTC year.
    """
    if isinstance(catalog, pd.DataFrame):
        if plot_embeddings is None:
            raise ServingError("plot_embeddings are required when the catalog is a DataFrame")
        catalog = RankerCatalog.from_frame(catalog, plot_embeddings)
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    rows = catalog.rows(ids)
    known = rows >= 0
    safe = np.where(known, rows, 0)

    positives = state.positives()
    pos = catalog.known_rows(positives)
    n_skipped = len(state.skipped_ids)
    weights = state.weights()
    profile = _vector(state.profile_dna, "profile_dna")
    if profile is None:
        profile = catalog.dna[pos].mean(axis=0) if len(pos) else np.full(N_DIMS, 0.5)
    target = _vector(state.target_dna, "target_dna")
    if target is None:
        target = catalog.dna[pos[-TARGET_LAST_LIKES:]].mean(axis=0) if len(pos) else profile

    dna = catalog.dna[safe]
    feats: dict[str, np.ndarray] = {}
    if two_tower_scores is None and encoder is not None:
        two_tower_scores = encoder.score(encoder.encode_user(state), ids.tolist())
    tt = (
        np.full(n, np.nan)
        if two_tower_scores is None
        else np.asarray(two_tower_scores, dtype=np.float64).reshape(-1)
    )
    if len(tt) != n:
        raise ServingError("two_tower_scores must align with ids")
    feats["two_tower_score"] = tt
    feats["two_tower_rank"] = _rank_desc(tt)
    feats["dna_dist_profile"] = _weighted_l2(dna, profile, weights)
    feats["dna_dist_target"] = _weighted_l2(dna, target, weights)
    absdiff = np.abs(dna - target[None, :])
    for j, dim in enumerate(DNA_DIMENSIONS):
        feats[f"dna_absdiff_{dim}"] = absdiff[:, j]

    if len(pos):
        mean_plot = catalog.plot[pos].mean(axis=0)
        norm = float(np.linalg.norm(mean_plot))
        feats["plot_sim_profile"] = catalog.plot[safe] @ (mean_plot / norm) if norm > 0 else np.zeros(n)
        liked_genres = catalog.genres[pos].mean(axis=0)
        movie_genres = catalog.genres[safe]
        inter = np.minimum(movie_genres, liked_genres[None, :]).sum(axis=1)
        union = np.maximum(movie_genres, liked_genres[None, :]).sum(axis=1)
        feats["genre_overlap"] = np.divide(inter, union, out=np.zeros(n), where=union > 0)
        liked_years = catalog.year[pos]
        mean_year = float(np.nanmean(liked_years)) if np.isfinite(liked_years).any() else np.nan
    else:
        feats["plot_sim_profile"] = np.zeros(n)
        feats["genre_overlap"] = np.zeros(n)
        mean_year = np.nan

    if state.languages:
        wanted = {str(x) for x in state.languages}
    elif len(pos):
        wanted = {Counter(catalog.language[pos].tolist()).most_common(1)[0][0]}
    else:
        wanted = set()
    feats["language_match"] = np.array([1.0 if lang in wanted else 0.0 for lang in catalog.language[safe]])
    year = catalog.year[safe]
    feats["year_gap"] = np.abs(year - mean_year)
    feats["log_popularity"] = catalog.log_popularity[safe].astype(np.float64)
    feats["vote_average"] = catalog.vote_average[safe].astype(np.float64)
    current = float(now_year) if now_year is not None else float(datetime.now(UTC).year)
    feats["movie_age"] = current - year
    feats["user_history_len"] = np.full(n, float(len(positives) + n_skipped))
    feats["has_dna_labels"] = catalog.has_dna_labels[safe].astype(np.float64)

    frame = pd.DataFrame({c: np.asarray(feats[c], dtype=np.float64) for c in FEATURE_COLUMNS})
    movie_cols = [
        c for c in FEATURE_COLUMNS if c not in ("two_tower_score", "two_tower_rank", "user_history_len")
    ]
    frame.loc[~known, movie_cols] = np.nan
    return frame


def apply_hard_filters(state: UserState, ids: Sequence[int], catalog: RankerCatalog) -> np.ndarray:
    """Candidates that pass the hard constraints (languages, max runtime, excluded genres, not seen)."""
    arr = np.asarray(ids, dtype=np.int64)
    rows = catalog.rows(arr)
    keep = rows >= 0
    safe = np.where(keep, rows, 0)
    seen = state.seen_ids()
    keep &= np.array([int(m) not in seen for m in arr], dtype=bool)
    if state.languages:
        wanted = {str(x) for x in state.languages}
        keep &= np.array([lang in wanted for lang in catalog.language[safe]], dtype=bool)
    if state.max_runtime is not None:
        runtime = catalog.runtime[safe]
        keep &= ~(np.isfinite(runtime) & (runtime > float(state.max_runtime)))
    if state.exclude_genres:
        cols = [catalog.genre_names.index(g) for g in state.exclude_genres if g in catalog.genre_names]
        if cols:
            keep &= catalog.genres[safe][:, cols].sum(axis=1) == 0
    return arr[keep]


# ---------------------------------------------------------------------------- ranker


class Ranker:
    """LightGBM LambdaRank model saved as text (``ranker.txt``)."""

    def __init__(self, booster: Any, meta: dict[str, Any]) -> None:
        self.booster = booster
        self.meta = meta
        names = list(booster.feature_name())
        if names != list(FEATURE_COLUMNS):
            raise ServingError(f"ranker was trained on {names}, expected FEATURE_COLUMNS")

    @classmethod
    def load(cls, bundle_dir: str | Path) -> Ranker:
        """Load ``ranker.txt`` (+ ``ranker.json`` metadata) from a ranker bundle."""
        import lightgbm as lgb

        model_dir = _resolve_model_dir(bundle_dir, "ranker.txt")
        booster = lgb.Booster(model_file=str(model_dir / "ranker.txt"))
        meta_path = model_dir / "ranker.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        return cls(booster, meta)

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Ranking scores (higher = better); only the order within one request matters."""
        if list(features.columns) != list(FEATURE_COLUMNS):
            raise ServingError("features must have exactly FEATURE_COLUMNS in order")
        if len(features) == 0:
            return np.array([], dtype=np.float64)
        return np.asarray(
            self.booster.predict(features.to_numpy(dtype=np.float64), num_threads=1), dtype=np.float64
        )
