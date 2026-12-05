"""Shared fixtures: a synthetic Data-Pipeline tree, its config, and one trained pipeline run."""

# pytest.ini loads vibespace_recsys.pytest_openmp first (macOS: PyTorch and LightGBM share one OpenMP).
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.build_fixtures import build_fixture_tree
from vibespace_recsys.config import RecsysConfig, load_config

for _name in list(os.environ):
    if _name.startswith("VIBESPACE_RECSYS_") or _name in ("RANDOM_SEED", "GIT_COMMIT", "MLFLOW_TRACKING_URI"):
        os.environ.pop(_name)


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Path]:
    """A fresh fixture tree per test."""
    return build_fixture_tree(tmp_path / "fixture")


@pytest.fixture
def cfg(tree: dict[str, Path]) -> RecsysConfig:
    """Config of the per-test fixture tree."""
    return load_config(tree["config"])


@pytest.fixture(scope="session")
def prepared_tree(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One fixture tree with prepared data (shared, read-only)."""
    from vibespace_recsys.data import prepare_data

    paths = build_fixture_tree(tmp_path_factory.mktemp("prepared") / "fixture")
    config = load_config(paths["config"])
    summary = prepare_data(config)
    return {"paths": paths, "cfg": config, "summary": summary}


@pytest.fixture(scope="session")
def trained(prepared_tree: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Both models trained once on the fixture data (shared, read-only)."""
    from vibespace_recsys.pipeline import build_context, train_ranker_step, train_two_tower_step

    cfg = prepared_tree["cfg"]
    out = tmp_path_factory.mktemp("trained")
    ctx = build_context(cfg)
    tt = train_two_tower_step(ctx, out / "two_tower", out / "reports" / "two_tower")
    rk = train_ranker_step(
        ctx, out / "two_tower" / "model", out / "ranker", out / "reports" / "ranker", explain_rows=200
    )
    return {"cfg": cfg, "ctx": ctx, "out": out, "two_tower": tt, "ranker": rk}
