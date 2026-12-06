"""Step 5.3: Model 3, LightGBM LambdaRank ranker over the two-tower candidates.

Queries (one per user and period, candidates never computed from future interactions):

* ``train``: users in the ``ranker_train`` split; history = train period, labels = validation period;
* ``val``: users in the ``ranker_val`` split; history = train period, labels = validation period;
* ``test``: every user; history = train + validation periods, labels = test period.

The two-tower model never trained on validation or test interactions, so its scores carry no label leakage.
Candidates = top-100 two-tower movies (history excluded). Graded labels from the held-out ratings:
>= 4.5 -> 2, >= 4.0 -> 1, otherwise 0; unrated candidates -> 0.
Features come from :func:`vibespace_recsys.serving.build_ranker_features` (the serving code path).

v2.1: with an :class:`~vibespace_recsys.app_sessions.AppSessionSampler`, every query is an app-like session
(UI mood target + weights, optional feeling, session vector, the last 5-20 likes / 0-5 dislikes; candidates
from that session), so the ranker trains on the inputs the app sends. A ranker uses either all
:data:`FEATURE_COLUMNS` or the pre-v2.1 :data:`LEGACY_FEATURE_COLUMNS` (``feature_columns`` argument).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vibespace_recsys.app_sessions import AppSessionSampler, SessionSpec, truncate_history
from vibespace_recsys.evaluate import average_precision_at_k, nanmean, ndcg_at_k
from vibespace_recsys.features import QuerySet, history_queries, user_inputs
from vibespace_recsys.serving import (
    FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
    RankerCatalog,
    UserState,
    build_ranker_features,
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {"full": FEATURE_COLUMNS, "legacy": LEGACY_FEATURE_COLUMNS}


def feature_set(name: str) -> tuple[str, ...]:
    """Columns of a named feature set (``full`` = v2.1, ``legacy`` = v2)."""
    if name not in FEATURE_SETS:
        raise ValueError(f"unknown ranker feature_set {name!r}; use one of {sorted(FEATURE_SETS)}")
    return FEATURE_SETS[name]


def booster_columns(booster: Any) -> list[str]:
    """Feature columns a trained booster expects."""
    return list(booster.feature_name())


LOGGER = logging.getLogger(__name__)


def grade(ratings: np.ndarray) -> np.ndarray:
    """Graded relevance: >= 4.5 -> 2, >= 4.0 -> 1, else 0."""
    r = np.asarray(ratings, dtype=np.float64)
    return np.where(r >= 4.5, 2, np.where(r >= 4.0, 1, 0)).astype(np.int8)


@dataclass
class RankingData:
    """Feature rows of one query set with group sizes, labels and bookkeeping columns."""

    features: pd.DataFrame
    labels: np.ndarray
    groups: np.ndarray
    user_ids: np.ndarray
    movie_rows: np.ndarray
    n_relevant_total: np.ndarray
    sessions: list[SessionSpec] | None = None

    def query_slices(self) -> list[slice]:
        """Row slice of every query."""
        ends = np.cumsum(self.groups)
        starts = ends - self.groups
        return [slice(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]

    def subset_queries(self, keep: np.ndarray) -> RankingData:
        """Keep queries where ``keep`` is True."""
        slices = self.query_slices()
        rows = np.concatenate(
            [np.arange(sl.start, sl.stop) for sl, k in zip(slices, keep, strict=True) if k]
            or [np.array([], dtype=np.int64)]
        )
        rows = rows.astype(np.int64)
        return RankingData(
            features=self.features.iloc[rows].reset_index(drop=True),
            labels=self.labels[rows],
            groups=self.groups[keep],
            user_ids=self.user_ids[keep],
            movie_rows=self.movie_rows[rows],
            n_relevant_total=self.n_relevant_total[keep],
            sessions=[s for s, k in zip(self.sessions, keep, strict=True) if k] if self.sessions else None,
        )


def candidate_lists(
    user_vecs: np.ndarray, movie_vecs: np.ndarray, queries: QuerySet, k: int, batch: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Top-``k`` catalog rows and scores per query (history excluded)."""
    rows = np.zeros((len(queries), k), dtype=np.int64)
    scores = np.zeros((len(queries), k), dtype=np.float32)
    for start in range(0, len(queries), batch):
        stop = min(start + batch, len(queries))
        s = user_vecs[start:stop] @ movie_vecs.T
        for j, i in enumerate(range(start, stop)):
            seen = queries.seen[i]
            if len(seen):
                s[j, seen] = -np.inf
        part = np.argpartition(-s, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(s, part, axis=1)
        order = np.argsort(-ps, axis=1, kind="stable")
        rows[start:stop] = np.take_along_axis(part, order, axis=1)
        scores[start:stop] = np.take_along_axis(ps, order, axis=1)
    return rows, scores


def _year_of(timestamp: int) -> float:
    return float(datetime.fromtimestamp(int(timestamp), tz=UTC).year)


def build_ranking_data(
    history: pd.DataFrame,
    holdout: pd.DataFrame,
    users: np.ndarray,
    movies: pd.DataFrame,
    catalog: RankerCatalog,
    movie_inputs: np.ndarray,
    movie_vecs: np.ndarray,
    user_tower: Any,
    rows: pd.Series,
    dna: np.ndarray,
    history_len: int,
    n_candidates: int,
    sessions: AppSessionSampler | None = None,
) -> RankingData:
    """Candidates + features + graded labels for each user in ``users``.

    ``user_tower(inputs) -> vectors`` is the trained user tower (PyTorch or ONNX). With ``sessions`` the
    queries are app-like sessions (see the module docstring); labels are the same held-out ratings."""
    t0 = time.monotonic()
    users = np.sort(np.asarray(users, dtype=np.int64))
    hist = history[history["userId"].isin(users)]
    hold = holdout[holdout["userId"].isin(users)]
    session_hist = truncate_history(hist, sessions) if sessions is not None else hist
    queries = history_queries(session_hist, None, users, rows, dna, history_len)
    vecs = user_tower(user_inputs(movie_inputs, queries))
    cand_rows, cand_scores = candidate_lists(vecs, movie_vecs, queries, n_candidates)
    movie_ids = movies["movieId"].to_numpy()
    hist_groups = dict(
        tuple(hist.sort_values(["userId", "timestamp", "movieId"]).groupby("userId", sort=False))
    )
    session_groups = (
        dict(
            tuple(session_hist.sort_values(["userId", "timestamp", "movieId"]).groupby("userId", sort=False))
        )
        if sessions is not None
        else hist_groups
    )
    hold_groups = dict(tuple(hold.groupby("userId", sort=False)))
    frames: list[pd.DataFrame] = []
    labels: list[np.ndarray] = []
    n_rel: list[int] = []
    specs: list[SessionSpec] = []

    def dna_of(ids: Any) -> np.ndarray:
        return catalog.dna[catalog.known_rows(ids)]

    for i, user in enumerate(users):
        h = hist_groups[int(user)]
        sh = session_groups[int(user)]
        lab = sh["label"].to_numpy()
        liked = sh["movieId"].to_numpy()[lab == 1].tolist()
        skipped = sh["movieId"].to_numpy()[lab == -1].tolist()
        if sessions is not None:
            all_likes = dna_of(h["movieId"].to_numpy()[h["label"].to_numpy() == 1])
            profile = all_likes.mean(axis=0) if len(all_likes) else None
            state, spec = sessions.state(int(user), liked, skipped, dna_of, profile)
            specs.append(spec)
        else:
            state = UserState(liked_ids=liked, skipped_ids=skipped)
        ids = movie_ids[cand_rows[i]]
        frames.append(
            build_ranker_features(
                state,
                ids,
                catalog,
                two_tower_scores=cand_scores[i],
                now_year=_year_of(int(h["timestamp"].max())),
            )
        )
        held = hold_groups.get(int(user))
        graded = (
            pd.Series(grade(held["rating"].to_numpy()), index=held["movieId"].to_numpy())
            if held is not None
            else pd.Series(dtype=np.int8)
        )
        labels.append(graded.reindex(ids).fillna(0).to_numpy(dtype=np.int8))
        n_rel.append(int((graded > 0).sum()))
    LOGGER.info("Built %d ranking queries in %.1fs", len(users), time.monotonic() - t0)
    return RankingData(
        features=pd.concat(frames, ignore_index=True)[list(FEATURE_COLUMNS)],
        labels=np.concatenate(labels),
        groups=np.full(len(users), n_candidates, dtype=np.int64),
        user_ids=users,
        movie_rows=cand_rows.reshape(-1),
        n_relevant_total=np.asarray(n_rel, dtype=np.int64),
        sessions=specs if sessions is not None else None,
    )


# ---------------------------------------------------------------------------- metrics


def ranking_metrics(data: RankingData, scores: np.ndarray, k: int = 10) -> dict[str, Any]:
    """NDCG@k (graded), MAP@k and Recall@k (relevant = label > 0 among the candidates), on queries with
    at least one relevant candidate; also returns the per-query NDCG array."""
    ndcgs, maps, recalls = [], [], []
    per_query = np.full(len(data.groups), np.nan)
    for q, sl in enumerate(data.query_slices()):
        gains = data.labels[sl].astype(np.float64)
        if gains.max(initial=0) <= 0:
            continue
        order = np.argsort(-scores[sl], kind="stable")
        ranked = gains[order]
        n = ndcg_at_k(ranked, gains, k)
        per_query[q] = n
        ndcgs.append(n)
        n_rel = int((gains > 0).sum())
        maps.append(average_precision_at_k(ranked, n_rel, k))
        recalls.append(float((ranked[:k] > 0).sum() / n_rel))
    return {
        f"ndcg_at_{k}": nanmean(ndcgs),
        f"map_at_{k}": nanmean(maps),
        f"recall_at_{k}": nanmean(recalls),
        "n_queries": len(ndcgs),
        "per_query_ndcg": per_query,
    }


def order_scores(data: RankingData, name: str, popularity: np.ndarray | None = None) -> np.ndarray:
    """Reference orders: ``two_tower`` (by two-tower score) and ``popularity`` (train-period like counts)."""
    if name == "two_tower":
        return data.features["two_tower_score"].to_numpy(dtype=np.float64)
    if name == "popularity":
        if popularity is None:
            raise ValueError("popularity order needs the popularity array")
        return popularity[data.movie_rows].astype(np.float64)
    raise ValueError(f"unknown order {name}")


def compare_orders(
    data: RankingData, ranker_scores: np.ndarray, popularity: np.ndarray
) -> dict[str, dict[str, float]]:
    """Ranker vs two-tower order vs popularity order on the same candidates."""
    out: dict[str, dict[str, float]] = {}
    for name, scores in (
        ("ranker", ranker_scores),
        ("two_tower", order_scores(data, "two_tower")),
        ("popularity", order_scores(data, "popularity", popularity)),
    ):
        metrics = ranking_metrics(data, scores)
        out[name] = {k: float(v) for k, v in metrics.items() if k != "per_query_ndcg"}
    return out


# ---------------------------------------------------------------------------- training


def lgb_params(params: dict[str, Any], seed: int) -> dict[str, Any]:
    """LightGBM training parameters (``n_estimators`` handled separately)."""
    out = {k: v for k, v in params.items() if k != "n_estimators"}
    out.update(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [10],
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": int(params.get("num_threads", 0)) or 0,
            "verbosity": -1,
        }
    )
    return out


def train_ranker(
    train: RankingData,
    val: RankingData,
    params: dict[str, Any],
    seed: int = 42,
    early_stopping_rounds: int = 50,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    query_weights: np.ndarray | None = None,
) -> Any:
    """Train ``lambdarank`` with early stopping on validation NDCG@10 on ``feature_columns`` (all
    :data:`FEATURE_COLUMNS` or the pre-v2.1 set); ``query_weights`` (one per training query) weight each
    query's rows; returns the booster."""
    import lightgbm as lgb

    cols = list(feature_columns)
    if cols not in (list(FEATURE_COLUMNS), list(LEGACY_FEATURE_COLUMNS)):
        raise ValueError("feature_columns must be FEATURE_COLUMNS or LEGACY_FEATURE_COLUMNS")

    keep_train = np.array(
        [lab.max(initial=0) > 0 for lab in np.split(train.labels, np.cumsum(train.groups)[:-1])]
    )
    row_weights = None
    if query_weights is not None:
        qw = np.asarray(query_weights, dtype=np.float64)
        if qw.shape != (len(train.groups),) or np.any(qw <= 0) or not np.all(np.isfinite(qw)):
            raise ValueError("query_weights needs one positive weight per training query")
        row_weights = np.repeat(qw[keep_train], train.groups[keep_train])
    train = train.subset_queries(keep_train)
    dtrain = lgb.Dataset(
        train.features[cols].to_numpy(dtype=np.float64),
        label=train.labels,
        group=train.groups,
        weight=row_weights,
        feature_name=cols,
        free_raw_data=False,
    )
    dval = lgb.Dataset(
        val.features[cols].to_numpy(dtype=np.float64),
        label=val.labels,
        group=val.groups,
        feature_name=cols,
        reference=dtrain,
        free_raw_data=False,
    )
    booster = lgb.train(
        lgb_params(params, seed),
        dtrain,
        num_boost_round=int(params.get("n_estimators", 600)),
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
    )
    LOGGER.info("Ranker: best iteration %d", booster.best_iteration)
    return booster


def predict(booster: Any, data: RankingData) -> np.ndarray:
    """Scores of every row (best iteration) on the booster's own feature columns."""
    values = data.features[booster_columns(booster)].to_numpy(dtype=np.float64)
    return np.asarray(booster.predict(values, num_iteration=booster.best_iteration), dtype=np.float64)


def save_ranker_dir(
    booster: Any, out_dir: Path, catalog_frame: pd.DataFrame, plot: np.ndarray, meta: dict[str, Any]
) -> dict[str, Path]:
    """Write ``ranker.txt`` (best iteration), ``ranker.json``, ``catalog.parquet``, ``catalog_plot.npy``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out_dir / "ranker.txt"), num_iteration=booster.best_iteration)
    (out_dir / "ranker.json").write_text(
        json.dumps({**meta, "feature_columns": booster_columns(booster)}, indent=2, default=str),
        encoding="utf-8",
    )
    catalog_frame.to_parquet(out_dir / "catalog.parquet", index=False)
    np.save(out_dir / "catalog_plot.npy", plot.astype(np.float16))
    return {n: out_dir / n for n in ("ranker.txt", "ranker.json", "catalog.parquet", "catalog_plot.npy")}


# ---------------------------------------------------------------------------- explainability


def explain(
    booster: Any, data: RankingData, out_dir: Path, n_rows: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """Gain importance + SHAP (TreeExplainer) on ``n_rows`` sampled rows; plots and CSVs in ``out_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = booster_columns(booster)
    gain = pd.Series(booster.feature_importance(importance_type="gain"), index=cols)
    gain = (gain / gain.sum()).sort_values(ascending=False)
    gain.rename("gain_share").to_csv(out_dir / "ranker_gain_importance.csv")
    fig, ax = plt.subplots(figsize=(7, 7))
    gain[::-1].plot.barh(ax=ax, color="#3b6ea5")
    ax.set_title("Ranker feature importance (gain share)")
    fig.tight_layout()
    fig.savefig(out_dir / "ranker_gain_importance.png", dpi=120)
    plt.close(fig)

    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(data.features), size=min(n_rows, len(data.features)), replace=False))
    sample = data.features.iloc[pick][cols]
    values = shap.TreeExplainer(booster).shap_values(sample)
    mean_abs = pd.Series(np.abs(values).mean(axis=0), index=cols).sort_values(ascending=False)
    mean_abs.rename("mean_abs_shap").to_csv(out_dir / "ranker_shap_mean_abs.csv")
    # explicit generator: summary_plot otherwise draws its jitter from NumPy's global RNG (FutureWarning)
    shap.summary_plot(values, sample, show=False, max_display=len(cols), rng=np.random.default_rng(seed))
    plt.title("Ranker SHAP values (2,000 rows)")
    plt.tight_layout()
    plt.savefig(out_dir / "ranker_shap_summary.png", dpi=120)
    plt.close("all")
    return {
        "top_gain": gain.head(8).round(4).to_dict(),
        "top_shap": mean_abs.head(8).round(4).to_dict(),
        "shap_rows": len(pick),
    }
