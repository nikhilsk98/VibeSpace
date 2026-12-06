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
    # v2.1 (app sessions + contract D1 signals); rankers trained before v2.1 use LEGACY_FEATURE_COLUMNS
    "dna_dist_session",
    "complexity_kw_score",
    "mindbend_flag",
    "has_playable_trailer",
    "provider_tier",
)

#: Feature columns of rankers trained before v2.1 (a prefix of :data:`FEATURE_COLUMNS`); still served.
LEGACY_FEATURE_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS[: FEATURE_COLUMNS.index("dna_dist_session")]

#: Optional catalog columns (contract D1 / movie details). Missing columns or values get safe defaults:
#: NaN (unknown, LightGBM's missing value) for the score, trailer and tier, False for ``mindbend_flag``.
SIGNAL_COLUMNS: tuple[str, ...] = (
    "complexity_kw_score",
    "mindbend_flag",
    "has_playable_trailer",
    "provider_tier",
)

#: ``provider_tier`` value of each D1 tier (best tier among the movie's free / subscription offers).
PROVIDER_TIER_SCORES: dict[str, float] = {
    "major_subscription": 3.0,
    "free_ad_supported": 2.0,
    "library": 1.0,
    "other": 0.0,
    "none": 0.0,
}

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


def _numeric(frame: pd.DataFrame, name: str, default: float = np.nan) -> np.ndarray:
    if name not in frame.columns:
        return np.full(len(frame), default, dtype=np.float64)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)


def _flag(value: Any) -> float:
    """1 / 0 for truthy / falsy values, NaN for missing ones."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return np.nan
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in ("1", "true", "yes") else 0.0
    return 1.0 if bool(value) else 0.0


def _tier(value: Any) -> float:
    """``provider_tier`` from a D1 tier name or an already numeric tier (NaN when unknown)."""
    if value is None or value is pd.NA:
        return np.nan
    if isinstance(value, str):
        return PROVIDER_TIER_SCORES.get(value.strip().lower(), np.nan)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def signal_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """The :data:`SIGNAL_COLUMNS` of a catalog frame, with safe defaults (contract D3).

    ``has_playable_trailer`` falls back to ``trailer_key`` (+ ``trailer_embeddable`` when present), the
    columns the backend keeps; ``provider_tier`` accepts a D1 tier name or its number.
    """
    n = len(frame)
    out = {"complexity_kw_score": np.clip(_numeric(frame, "complexity_kw_score"), 0.0, 1.0)}
    if "mindbend_flag" in frame.columns:
        flags = np.array([_flag(v) for v in frame["mindbend_flag"]], dtype=np.float64)
        out["mindbend_flag"] = np.nan_to_num(flags, nan=0.0)
    else:
        out["mindbend_flag"] = np.zeros(n)
    if "has_playable_trailer" in frame.columns:
        out["has_playable_trailer"] = np.array(
            [_flag(v) for v in frame["has_playable_trailer"]], dtype=np.float64
        )
    elif "trailer_key" in frame.columns:
        has_key = (
            frame["trailer_key"].map(lambda v: isinstance(v, str) and bool(v.strip())).to_numpy(dtype=bool)
        )
        playable = has_key.astype(np.float64)
        if "trailer_embeddable" in frame.columns:
            embeddable = np.array([_flag(v) for v in frame["trailer_embeddable"]], dtype=np.float64)
            playable = np.where(has_key & (embeddable == 0.0), 0.0, playable)
        out["has_playable_trailer"] = playable
    else:
        out["has_playable_trailer"] = np.full(n, np.nan)
    if "provider_tier" in frame.columns:
        out["provider_tier"] = np.array([_tier(v) for v in frame["provider_tier"]], dtype=np.float64)
    else:
        out["provider_tier"] = np.full(n, np.nan)
    return out


def normalise_catalog_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept the backend's catalog snapshot as well as the training catalog.

    ``movie_id`` -> ``movieId``; bare DNA dimension names -> ``dna_*``; ``log_popularity`` from
    ``popularity``; ``has_dna_labels`` from ``dna_source`` (or True); missing descriptive columns -> NaN.
    """
    out = frame.copy()
    if "movieId" not in out.columns and "movie_id" in out.columns:
        out = out.rename(columns={"movie_id": "movieId"})
    if "movieId" not in out.columns:
        raise ServingError("catalog frame needs a movieId (or movie_id) column")
    for dim, col in zip(DNA_DIMENSIONS, DNA_COLUMNS, strict=True):
        if col not in out.columns:
            if dim not in out.columns:
                raise ServingError(f"catalog frame is missing DNA column {col} (or {dim})")
            out[col] = out[dim]
    if "log_popularity" not in out.columns:
        out["log_popularity"] = np.log1p(np.clip(_numeric(out, "popularity"), 0.0, None))
    if "has_dna_labels" not in out.columns:
        source = out["dna_source"].astype(str) if "dna_source" in out.columns else None
        out["has_dna_labels"] = source.isin(["label", "labels"]) if source is not None else True
    for col in ("year", "runtime", "vote_average"):
        if col not in out.columns:
            out[col] = np.nan
    if "language" not in out.columns:
        out["language"] = "unknown"
    if "genres" not in out.columns:
        out["genres"] = [[] for _ in range(len(out))]
    return out


@dataclass
class RankerCatalog:
    """Per-movie data the ranker features need, aligned by row.

    ``has_plot`` marks rows with a plot embedding (rows without one get a zero vector and a NaN
    ``plot_sim_profile``). ``signals`` holds :data:`SIGNAL_COLUMNS` (see :func:`signal_arrays`).
    """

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
    has_plot: np.ndarray | None = None
    signals: dict[str, np.ndarray] = field(default_factory=dict)
    _index: dict[int, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._index = _index_of(self.movie_ids)
        n = len(self.movie_ids)
        if self.has_plot is None:
            self.has_plot = np.ones(n, dtype=bool)
        for col in SIGNAL_COLUMNS:
            if col not in self.signals:
                self.signals[col] = np.zeros(n) if col == "mindbend_flag" else np.full(n, np.nan)

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        plot_embeddings: np.ndarray | None = None,
        plot_source: RankerCatalog | None = None,
    ) -> RankerCatalog:
        """Build from a catalog frame (training columns or the backend snapshot, see
        :func:`normalise_catalog_frame`). Plot embeddings come from ``plot_embeddings`` (aligned with the
        rows), else from ``plot_source`` by movie id (e.g. the ranker bundle's catalog), else none."""
        frame = normalise_catalog_frame(frame)
        missing = [c for c in CATALOG_COLUMNS if c not in frame.columns]
        if missing:
            raise ServingError(f"catalog frame is missing columns {missing}")
        movie_ids = frame["movieId"].to_numpy(dtype=np.int64)
        if plot_embeddings is not None:
            if len(plot_embeddings) != len(frame):
                raise ServingError("plot_embeddings must have one row per catalog row")
            plot = np.asarray(plot_embeddings, dtype=np.float32)
            has_plot = np.ones(len(frame), dtype=bool)
        elif plot_source is not None:
            src_rows = plot_source.rows(movie_ids)
            has_plot = (src_rows >= 0) & np.asarray(plot_source.has_plot)[
                np.where(src_rows >= 0, src_rows, 0)
            ]
            plot = np.zeros((len(frame), plot_source.plot.shape[1]), dtype=np.float32)
            plot[has_plot] = plot_source.plot[src_rows[has_plot]]
        else:
            plot = np.zeros((len(frame), 1), dtype=np.float32)
            has_plot = np.zeros(len(frame), dtype=bool)
        genre_lists = [_genre_list(v) for v in frame["genres"]]
        names = sorted({g for gs in genre_lists for g in gs})
        col = {g: i for i, g in enumerate(names)}
        multi = np.zeros((len(frame), len(names)), dtype=np.float32)
        for r, gs in enumerate(genre_lists):
            for g in gs:
                multi[r, col[g]] = 1.0
        norms = np.linalg.norm(plot, axis=1, keepdims=True)
        plot = np.divide(plot, norms, out=np.zeros_like(plot), where=norms > 0)
        return cls(
            movie_ids=movie_ids,
            dna=frame[list(DNA_COLUMNS)].to_numpy(dtype=np.float64),
            plot=plot,
            genre_names=names,
            genres=multi,
            language=frame["language"].fillna("unknown").astype(str).to_numpy(),
            year=_numeric(frame, "year"),
            runtime=_numeric(frame, "runtime"),
            log_popularity=_numeric(frame, "log_popularity"),
            vote_average=_numeric(frame, "vote_average"),
            has_dna_labels=frame["has_dna_labels"].fillna(False).astype(bool).to_numpy(),
            has_plot=has_plot,
            signals=signal_arrays(frame),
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
    plot_source: RankerCatalog | None = None,
) -> pd.DataFrame:
    """One row per candidate with exactly :data:`FEATURE_COLUMNS` (in order).

    ``two_tower_scores`` (aligned with ``ids``) come from :meth:`TwoTowerEncoder.top_k`; when omitted they
    are computed with ``encoder`` if given, else left NaN (LightGBM treats NaN as missing). Candidates not
    in the catalog get NaN movie features. ``now_year`` defaults to the current UTC year.

    A DataFrame catalog may be the backend snapshot (see :func:`normalise_catalog_frame`); its plot
    embeddings come from ``plot_embeddings`` or ``plot_source`` (without either, ``plot_sim_profile`` is NaN).
    ``dna_dist_session`` uses ``state.session_dna`` (the app's session vector), else the target.
    The :data:`SIGNAL_COLUMNS` features are read from the catalog with safe defaults (contract D3).
    """
    if isinstance(catalog, pd.DataFrame):
        catalog = RankerCatalog.from_frame(catalog, plot_embeddings, plot_source)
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
    session = _vector(state.session_dna, "session_dna")
    if session is None:
        session = target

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

    has_plot = np.asarray(catalog.has_plot, dtype=bool)
    if len(pos):
        pos_plot = pos[has_plot[pos]]
        mean_plot = catalog.plot[pos_plot].mean(axis=0) if len(pos_plot) else np.zeros(catalog.plot.shape[1])
        norm = float(np.linalg.norm(mean_plot))
        if not len(pos_plot):  # likes known but no plot embeddings (backend catalog without plots)
            feats["plot_sim_profile"] = np.full(n, np.nan)
        elif norm > 0:
            sim = catalog.plot[safe] @ (mean_plot / norm)
            feats["plot_sim_profile"] = np.where(has_plot[safe], sim, np.nan)
        else:
            feats["plot_sim_profile"] = np.zeros(n)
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
    feats["dna_dist_session"] = _weighted_l2(dna, session, weights)
    for col in SIGNAL_COLUMNS:
        feats[col] = np.asarray(catalog.signals[col], dtype=np.float64)[safe]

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
        if names not in (list(FEATURE_COLUMNS), list(LEGACY_FEATURE_COLUMNS)):
            raise ServingError(
                f"ranker was trained on {names}, expected FEATURE_COLUMNS (or the pre-v2.1 set)"
            )
        self.feature_columns: tuple[str, ...] = tuple(names)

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
        """Ranking scores (higher = better); only the order within one request matters.

        ``features`` = the output of :func:`build_ranker_features` (exactly :data:`FEATURE_COLUMNS`); a
        pre-v2.1 ranker uses its :data:`LEGACY_FEATURE_COLUMNS` subset."""
        if list(features.columns) not in (list(FEATURE_COLUMNS), list(self.feature_columns)):
            raise ServingError("features must have exactly FEATURE_COLUMNS in order")
        if len(features) == 0:
            return np.array([], dtype=np.float64)
        values = features[list(self.feature_columns)].to_numpy(dtype=np.float64)
        return np.asarray(self.booster.predict(values, num_threads=1), dtype=np.float64)
