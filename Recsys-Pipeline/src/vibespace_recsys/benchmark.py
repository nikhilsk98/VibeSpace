"""Serving latency benchmark (laptop targets: encode_user < 5 ms, top_k over 62k movies < 20 ms,
features + score for 200 candidates < 30 ms, all p95). Uses only the light serving module."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from vibespace_recsys.serving import Ranker, RankerCatalog, TwoTowerEncoder, UserState, build_ranker_features

TARGETS_MS = {"encode_user": 5.0, "top_k_62k": 20.0, "features_and_score_200": 30.0}
FULL_CATALOG = 62_000


def _percentiles(fn: Callable[[], Any], repeats: int) -> dict[str, float]:
    for _ in range(5):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    arr = np.asarray(times)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95))}


def scale_to(encoder: TwoTowerEncoder, n_movies: int) -> TwoTowerEncoder:
    """A copy of the encoder with the movie table tiled to ``n_movies`` rows (synthetic ids)."""
    reps = int(np.ceil(n_movies / len(encoder.movie_ids)))
    vectors = np.tile(encoder.movie_vectors, (reps, 1))[:n_movies]
    inputs = np.tile(encoder.movie_inputs, (reps, 1))[:n_movies]
    ids = np.concatenate([encoder.movie_ids, 10_000_000 + np.arange(n_movies - len(encoder.movie_ids))])[
        :n_movies
    ]
    return TwoTowerEncoder(encoder.session, ids, vectors, inputs, encoder.meta)


def run_benchmark(
    two_tower_dir: str | Path | None, ranker_dir: str | Path | None, repeats: int = 300
) -> dict[str, Any]:
    """p50 / p95 latencies and pass/fail against the targets."""
    if not two_tower_dir or not ranker_dir:
        raise ValueError("benchmark needs --two-tower-dir and --ranker-dir (trained bundles)")
    encoder = TwoTowerEncoder.load(two_tower_dir)
    catalog = RankerCatalog.load(ranker_dir)
    ranker = Ranker.load(ranker_dir)
    rng = np.random.default_rng(42)
    liked = rng.choice(encoder.movie_ids, size=min(40, len(encoder.movie_ids)), replace=False).tolist()
    state = UserState(liked_ids=liked[:30], skipped_ids=liked[30:])
    big = scale_to(encoder, max(FULL_CATALOG, len(encoder.movie_ids)))
    u = encoder.encode_user(state)
    ids, scores = encoder.top_k(u, k=200, exclude=state.seen_ids())

    def features_and_score() -> None:
        ranker.score(build_ranker_features(state, ids, catalog, two_tower_scores=scores))

    results = {
        "encode_user": _percentiles(lambda: encoder.encode_user(state), repeats),
        "top_k_62k": _percentiles(lambda: big.top_k(u, k=200, exclude=state.seen_ids()), repeats),
        "features_and_score_200": _percentiles(features_and_score, max(repeats // 3, 20)),
    }
    for name, res in results.items():
        res["target_p95_ms"] = TARGETS_MS[name]
        res["passed"] = res["p95_ms"] < TARGETS_MS[name]
    return {
        "results": results,
        "n_movies_top_k": len(big.movie_ids),
        "candidates": len(ids),
        "repeats": repeats,
    }
