"""Serving latency benchmarks (marked: run with ``pytest -m benchmark``, never in CI)."""

from __future__ import annotations

from typing import Any

import pytest

from vibespace_recsys.benchmark import TARGETS_MS, run_benchmark, scale_to
from vibespace_recsys.serving import TwoTowerEncoder


def test_scale_to_tiles_movies(trained: dict[str, Any]) -> None:
    enc = TwoTowerEncoder.load(trained["out"] / "two_tower")
    big = scale_to(enc, 1000)
    assert len(big.movie_ids) == 1000 and len(set(big.movie_ids.tolist())) == 1000
    with pytest.raises(ValueError, match="needs"):
        run_benchmark(None, None)


@pytest.mark.benchmark
def test_serving_latency_targets(trained: dict[str, Any]) -> None:
    res = run_benchmark(trained["out"] / "two_tower", trained["out"] / "ranker", repeats=200)
    for name, target in TARGETS_MS.items():
        assert res["results"][name]["p95_ms"] < target, res
