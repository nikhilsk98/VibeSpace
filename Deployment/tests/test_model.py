"""Champion loading, request features, prediction shape / range and serving vs offline parity."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.model import (
    ModelLoadError,
    Predictor,
    embed_texts,
    features_frame,
    language_group,
    load_bundle,
    load_encoder,
    normalize_language,
)
from app.schemas import MovieFeatures
from scripts.check_parity import parity, request_items
from tests.fixtures.factory import VERSION, FakeEncoder


@pytest.mark.parametrize(
    ("code", "norm", "group"),
    [
        ("en", "en", "english"),
        ("HI", "hi", "hindi"),
        ("ta", "ta", "indian_regional"),
        ("pt-BR", "pt", "other_international"),
        ("iw", "he", "other_international"),
        ("xx", "unknown", "unknown"),
        (None, "unknown", "unknown"),
        ("english", "unknown", "unknown"),
    ],
)
def test_language_rules_match_data_pipeline(code: str | None, norm: str, group: str) -> None:
    assert normalize_language(code) == norm
    assert language_group(norm) == group


def test_load_bundle_reads_version_and_card(bundle_dir: Path) -> None:
    bundle = load_bundle(bundle_dir)
    assert bundle.version == VERSION
    assert len(bundle.targets) == 12
    summary = bundle.summary()
    assert summary["model_version"] == VERSION
    assert summary["metrics"]["val"]["mae"] == 0.15
    assert summary["data_version"]["data_version_id"] == "fixture-data"


def test_load_bundle_missing_files(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="not a model bundle"):
        load_bundle(tmp_path)


def test_load_bundle_corrupt_weights(tmp_path: Path, bundle_dir: Path) -> None:
    broken = tmp_path / "model"
    shutil.copytree(bundle_dir, broken)
    (broken / "model" / "params.json").write_text(json.dumps({"model_type": "mlp"}), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="cannot load"):
        load_bundle(broken)


def test_version_falls_back_to_manifest(tmp_path: Path, bundle_dir: Path) -> None:
    copy = tmp_path / "model"
    shutil.copytree(bundle_dir, copy)
    (copy / "champion.json").unlink()
    assert load_bundle(copy).version == VERSION


def test_features_frame_flags() -> None:
    items = [
        MovieFeatures(overview="Short.", genres=["drama"], language="123"),
        MovieFeatures(overview="x" * 80, runtime=500, release_year=1999, language="en"),
    ]
    frame = features_frame(items)
    assert frame.loc[0, "flag_short_overview"] and frame.loc[0, "flag_missing_runtime"]
    assert frame.loc[0, "flag_unknown_language"] and frame.loc[0, "language_group"] == "unknown"
    assert np.isnan(frame.loc[0, "year"]) and np.isnan(frame.loc[0, "popularity"])
    assert frame.loc[1, "flag_runtime_outlier"] and not frame.loc[1, "flag_short_overview"]
    assert frame.loc[1, "language_group"] == "english"
    assert not frame["flag_year_mismatch"].any()


def test_prediction_shape_and_range(predictor: Predictor, movie: dict) -> None:
    scores = predictor.predict([MovieFeatures(**movie), MovieFeatures(overview="Another plot entirely.")])
    assert scores.shape == (2, 12)
    assert np.all((scores >= 0) & (scores <= 1))
    named = predictor.as_dicts(scores)
    assert list(named[0]) == predictor.bundle.targets


def test_embed_texts_normalises_and_checks_shape() -> None:
    vectors = embed_texts(FakeEncoder(), ["a", " b "], 16)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[1], embed_texts(FakeEncoder(), ["b"], 16)[0])
    assert embed_texts(FakeEncoder(), [], 16).shape == (0, 16)
    with pytest.raises(ModelLoadError, match="shape"):
        embed_texts(FakeEncoder(), ["a"], 8)


def test_serving_matches_offline_on_catalog_movies(predictor: Predictor, tree: dict) -> None:
    result = parity(predictor, tree["catalog"], tree["embeddings"], n=10)
    assert result["movies"] == 10
    assert result["max_feature_diff"] == 0.0
    assert result["max_prediction_diff"] < 1e-6


def test_request_items_round_trip(tree: dict) -> None:
    rows = tree["catalog"].head(3).copy()
    rows.loc[rows.index[0], "runtime"] = np.nan
    items = request_items(rows)
    assert items[0].runtime is None and items[1].runtime == float(rows.iloc[1]["runtime"])
    assert items[2].genres == sorted(rows.iloc[2]["genres"])


def test_load_encoder_bad_path(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError):
        load_encoder(str(tmp_path / "missing-encoder"))


@pytest.mark.assets
def test_real_assets_parity() -> None:
    """Real champion + real encoder (runs only where assets/ was built, e.g. locally after the build)."""
    from app.settings import DEPLOYMENT_DIR
    from scripts.common import load_catalog, model_config

    assets = DEPLOYMENT_DIR / "assets"
    if not (assets / "model" / "champion.json").is_file() or not (assets / "encoder").is_dir():
        pytest.skip("real assets not built")
    try:
        catalog = load_catalog(model_config())
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"processed data not available: {exc}")
    real = Predictor(load_bundle(assets / "model"), load_encoder(str(assets / "encoder")))
    result = parity(real, catalog.frame, catalog.embeddings, n=10)
    assert result["max_feature_diff"] == 0.0
    assert result["max_prediction_diff"] < 1e-3
    assert isinstance(catalog.frame, pd.DataFrame)
