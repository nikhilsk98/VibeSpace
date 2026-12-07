"""The LightGBM plug-in against the real ``vibespace_recsys`` serving API (contract D3).

Regression: the plug-in used to pass the bare catalog snapshot (``movie_id``, DNA under the dimension names, no plot
embeddings) to ``build_ranker_features``, which raised, so every request fell back to the score ranker. The serving
module is imported from ``Recsys-Pipeline/src`` of this repository (the image installs the same package).
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.v2.catalog import Catalog
from app.v2.recommend.interfaces import Query, UserState
from app.v2.recommend.rankers import LightGBMRanker

RECSYS_SRC = Path(__file__).resolve().parents[3] / "Recsys-Pipeline" / "src"
DIMS = [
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
]


@pytest.fixture
def serving(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The real serving module (removed from ``sys.modules`` afterwards, so other tests keep their fakes)."""
    pytest.importorskip("lightgbm")
    if not (RECSYS_SRC / "vibespace_recsys" / "serving.py").is_file():
        pytest.skip("Recsys-Pipeline is not in this checkout")
    before = set(sys.modules)
    monkeypatch.syspath_prepend(str(RECSYS_SRC))
    for name in [m for m in sys.modules if m == "vibespace_recsys" or m.startswith("vibespace_recsys.")]:
        monkeypatch.delitem(sys.modules, name)
    import vibespace_recsys.serving as module

    yield module
    for name in set(sys.modules) - before:
        if name == "vibespace_recsys" or name.startswith("vibespace_recsys."):
            del sys.modules[name]


def _bundle(serving: Any, path: Path, n: int = 30) -> None:
    """A tiny ranker bundle: ranker.txt on every FEATURE_COLUMNS column + the training-format catalog."""
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    cols = list(serving.FEATURE_COLUMNS)
    x = rng.random((90, len(cols)))
    y = (x[:, cols.index("complexity_kw_score")] > 0.5).astype(int)
    booster = lgb.train(
        {"objective": "lambdarank", "verbosity": -1, "min_data_in_leaf": 2, "min_data_in_bin": 1},
        lgb.Dataset(x, label=y, group=[30, 30, 30], feature_name=cols),
        5,
    )
    model = path / "model"
    model.mkdir(parents=True)
    booster.save_model(str(model / "ranker.txt"))
    frame = pd.DataFrame(
        {
            "movieId": np.arange(1, n + 1),
            "genres": [["drama"]] * n,
            "language": ["en"] * n,
            "year": [2000.0] * n,
            "runtime": [100.0] * n,
            "log_popularity": np.linspace(0, 3, n),
            "vote_average": [7.0] * n,
            "has_dna_labels": [True] * n,
        }
    )
    for d in DIMS:
        frame[f"dna_{d}"] = rng.random(n)
    frame.to_parquet(model / "catalog.parquet", index=False)
    np.save(model / "catalog_plot.npy", rng.normal(size=(n, 8)).astype(np.float16))


def _snapshot(n: int = 30) -> Catalog:
    """The backend snapshot: movie_id, bare DNA names, trailer_key and the D1 columns."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "movie_id": np.arange(1, n + 1),
            "title": [f"m{i}" for i in range(n)],
            "language": ["en"] * n,
            "genres": [["drama"]] * n,
            "year": [2001] * n,
            "runtime": [100.0] * n,
            "popularity": np.linspace(1, 50, n),
            "vote_average": [7.0] * n,
            "vote_count": [1000.0] * n,
            "trailer_key": ["k"] * (n - 1) + [None],
            "dna_source": ["label"] * n,
            "complexity_kw_score": np.linspace(0, 1, n),
            "mindbend_flag": [False] * n,
        }
    )
    for d in DIMS:
        frame[d] = rng.random(n)
    return Catalog("v-real", frame, DIMS)


def _query() -> Query:
    v = np.full(12, 0.5)
    state = UserState([1, 2], [], [3], v, v, v, np.full(12, 1 / 12))
    return Query(state, v, np.full(12, 1 / 12), {}, set(), 5)


def test_lightgbm_plugin_scores_the_backend_snapshot(serving: Any, tmp_path: Path) -> None:
    _bundle(serving, tmp_path)
    ranker = LightGBMRanker.load(tmp_path)
    catalog = _snapshot()
    rows = np.arange(4, 20)
    scores = ranker.score(_query(), rows, catalog)  # raised ServingError before the fix
    assert scores.shape == (16,) and np.all(np.isfinite(scores))
    rc = ranker.ranker_catalog(catalog)
    assert rc is ranker.ranker_catalog(catalog)  # built once per snapshot
    assert rc.has_plot.all() and np.allclose(rc.signals["complexity_kw_score"], np.linspace(0, 1, 30))
    feats = serving.build_ranker_features(
        serving.UserState(
            liked_ids=[1, 2],
            skipped_ids=[3],
            session_dna=np.full(12, 0.5),
            profile_dna=np.full(12, 0.5),
            target_dna=np.full(12, 0.5),
        ),
        [int(catalog.ids[r]) for r in rows],
        rc,
    )
    assert feats["plot_sim_profile"].notna().all() and feats["has_playable_trailer"].eq(1.0).all()
    assert np.allclose(scores, serving.Ranker.load(tmp_path).score(feats))
    newer = Catalog("v-newer", catalog.frame.copy(), DIMS)
    assert ranker.ranker_catalog(newer) is not rc  # a new snapshot version rebuilds it


def test_lightgbm_plugin_without_bundle_catalog(serving: Any, tmp_path: Path) -> None:
    _bundle(serving, tmp_path)
    (tmp_path / "model" / "catalog_plot.npy").unlink()
    ranker = LightGBMRanker.load(tmp_path)
    scores = ranker.score(_query(), np.arange(0, 10), _snapshot())
    assert np.all(np.isfinite(scores))  # plot similarity unknown (NaN), the other features still work
