"""Ranking metrics, batched top-k retrieval and the retrieval baselines.

Conventions (hand-checked in ``tests/test_evaluate.py``):

* ``Recall@K`` = |top-K ∩ relevant| / |relevant| (queries without relevant items are skipped);
* ``NDCG@K`` with gains ``2^rel - 1`` and ``log2(rank + 1)`` discounts, ideal order from all relevant items;
* ``MAP@K`` = mean over queries of (sum of precision@i at each hit i <= K) / min(|relevant|, K);
* catalog coverage = distinct movies in all top-K lists / catalog size.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from vibespace_recsys.features import QuerySet


def recall_at_k(ranked: Sequence[int] | np.ndarray, relevant: set[int], k: int) -> float:
    """Share of relevant items in the first ``k``."""
    if not relevant:
        return float("nan")
    hits = sum(1 for item in list(ranked)[:k] if int(item) in relevant)
    return hits / len(relevant)


def dcg(gains: np.ndarray) -> float:
    """Discounted cumulative gain of graded relevances in rank order."""
    gains = np.asarray(gains, dtype=np.float64)
    if gains.size == 0:
        return 0.0
    return float(((2.0**gains - 1.0) / np.log2(np.arange(2, gains.size + 2))).sum())


def ndcg_at_k(
    ranked_gains: Sequence[float] | np.ndarray, all_gains: Sequence[float] | np.ndarray, k: int
) -> float:
    """NDCG@k of a ranked list of graded relevances; the ideal order uses ``all_gains``."""
    ideal = np.sort(np.asarray(all_gains, dtype=np.float64))[::-1][:k]
    best = dcg(ideal)
    if best <= 0:
        return float("nan")
    return dcg(np.asarray(ranked_gains, dtype=np.float64)[:k]) / best


def average_precision_at_k(ranked_gains: Sequence[float] | np.ndarray, n_relevant: int, k: int) -> float:
    """AP@k with binary relevance (gain > 0)."""
    if n_relevant <= 0:
        return float("nan")
    rel = (np.asarray(ranked_gains, dtype=np.float64)[:k] > 0).astype(np.float64)
    if rel.sum() == 0:
        return 0.0
    precision = np.cumsum(rel) / np.arange(1, rel.size + 1)
    return float((precision * rel).sum() / min(n_relevant, k))


def nanmean(values: Sequence[float] | np.ndarray) -> float:
    """Mean ignoring NaN (NaN when nothing is finite)."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


# ---------------------------------------------------------------------------- retrieval


ScoreFn = Callable[[slice], np.ndarray]


def topk_from_scores(score_fn: ScoreFn, queries: QuerySet, k: int, batch: int = 2048) -> np.ndarray:
    """Top-``k`` catalog rows per query, excluding each query's ``seen`` rows. ``score_fn(slice)`` returns
    the ``batch x n_movies`` score matrix of those queries."""
    out = np.zeros((len(queries), k), dtype=np.int64)
    for start in range(0, len(queries), batch):
        sl = slice(start, min(start + batch, len(queries)))
        scores = np.array(score_fn(sl), dtype=np.float32, copy=True)
        for j, i in enumerate(range(sl.start, sl.stop)):
            seen = queries.seen[i] if queries.seen else np.array([], dtype=np.int64)
            if len(seen):
                scores[j, seen[seen >= 0]] = -np.inf
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        part_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        out[sl] = np.take_along_axis(part, order, axis=1)
    return out


def retrieval_metrics(
    topk: np.ndarray,
    queries: QuerySet,
    n_movies: int,
    popularity: np.ndarray,
    ks: Sequence[int] = (10, 50, 100),
) -> dict[str, float]:
    """Recall@K, NDCG@10 (binary), coverage@100 and mean popularity percentile of the top-10."""
    recalls: dict[int, list[float]] = {k: [] for k in ks}
    ndcgs: list[float] = []
    for i in range(len(queries)):
        relevant = {int(r) for r in queries.relevant[i]} if queries.relevant else set()
        if not relevant:
            continue
        ranked = topk[i]
        for k in ks:
            recalls[k].append(recall_at_k(ranked, relevant, k))
        gains = np.array([1.0 if int(m) in relevant else 0.0 for m in ranked[:10]])
        ndcgs.append(ndcg_at_k(gains, np.ones(len(relevant)), 10))
    pct = popularity_percentile(popularity)
    metrics = {f"recall_at_{k}": nanmean(v) for k, v in recalls.items()}
    metrics["ndcg_at_10"] = nanmean(ndcgs)
    metrics["coverage_at_100"] = float(len(np.unique(topk[:, :100])) / n_movies)
    metrics["coverage_at_10"] = float(len(np.unique(topk[:, :10])) / n_movies)
    metrics["mean_popularity_pct_top10"] = float(pct[topk[:, :10]].mean())
    metrics["n_queries"] = float(len(ndcgs))
    return metrics


def popularity_percentile(popularity: np.ndarray) -> np.ndarray:
    """Percentile rank (0..1) of each movie's popularity."""
    order = np.argsort(np.argsort(popularity, kind="stable"), kind="stable")
    return order / max(len(popularity) - 1, 1)


# ---------------------------------------------------------------------------- baselines


def popularity_scores(popularity: np.ndarray, n_queries: int) -> np.ndarray:
    """Same popularity-ordered scores for every query."""
    return np.broadcast_to(popularity.astype(np.float32), (n_queries, len(popularity)))


def baseline_score_fns(
    queries: QuerySet,
    popularity: np.ndarray,
    dna: np.ndarray,
    plot: np.ndarray,
) -> dict[str, ScoreFn]:
    """Score functions of the three retrieval baselines.

    * popularity: train-period like counts;
    * dna_similarity: negative L2 distance between profile DNA and movie DNA;
    * plot_similarity: cosine between the mean liked plot embedding (last 50 likes) and each movie.
    """
    dna32 = dna.astype(np.float32)
    dna_sq = (dna32**2).sum(axis=1)
    plot32 = plot.astype(np.float32)
    norms = np.linalg.norm(plot32, axis=1, keepdims=True)
    plot_n = np.divide(plot32, norms, out=np.zeros_like(plot32), where=norms > 0)

    def pop_fn(sl: slice) -> np.ndarray:
        return popularity_scores(popularity, sl.stop - sl.start)

    def dna_fn(sl: slice) -> np.ndarray:
        prof = queries.profile[sl].astype(np.float32)
        # -(|p|^2 - 2 p.m + |m|^2): the |p|^2 term does not change the order
        return 2.0 * prof @ dna32.T - dna_sq[None, :]

    def plot_fn(sl: slice) -> np.ndarray:
        pos = queries.pos[sl]
        mask = pos >= 0
        mean = (plot_n[np.where(mask, pos, 0)] * mask[..., None]).sum(axis=1)
        mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
        return mean @ plot_n.T

    return {"popularity": pop_fn, "dna_similarity": dna_fn, "plot_similarity": plot_fn}


def evaluate_baselines(
    queries: QuerySet, popularity: np.ndarray, dna: np.ndarray, plot: np.ndarray, k: int = 100
) -> dict[str, dict[str, Any]]:
    """Retrieval metrics of every baseline."""
    out: dict[str, dict[str, Any]] = {}
    for name, fn in baseline_score_fns(queries, popularity, dna, plot).items():
        topk = topk_from_scores(fn, queries, k)
        out[name] = retrieval_metrics(topk, queries, len(popularity), popularity)
    return out


def per_query_retrieval(
    topk: np.ndarray, queries: QuerySet, k_ndcg: int = 10, k_recall: int = 100
) -> dict[str, np.ndarray]:
    """Per-query NDCG@10 (binary) and Recall@100 (NaN for queries without relevant items)."""
    ndcg = np.full(len(queries), np.nan)
    recall = np.full(len(queries), np.nan)
    for i in range(len(queries)):
        relevant = {int(r) for r in queries.relevant[i]} if queries.relevant else set()
        if not relevant:
            continue
        ranked = topk[i]
        gains = np.array([1.0 if int(m) in relevant else 0.0 for m in ranked[:k_ndcg]])
        ndcg[i] = ndcg_at_k(gains, np.ones(len(relevant)), k_ndcg)
        recall[i] = recall_at_k(ranked, relevant, k_recall)
    return {"ndcg_at_10": ndcg, "recall_at_100": recall}
