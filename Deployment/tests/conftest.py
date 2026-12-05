"""Shared fixtures: synthetic data tree, tiny champion bundle, fake encoder, ready API services."""

# macOS: pytest.ini loads vibespace_model.pytest_openmp first, so LightGBM and PyTorch share one OpenMP.
from __future__ import annotations

import io
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from app.logging_utils import JsonLogger
from app.main import Services, create_app
from app.model import Predictor, load_bundle
from app.recommend import Recommender, load_mood_mapping
from app.settings import DEPLOYMENT_DIR, load_settings
from tests.fixtures.factory import FakeEncoder, catalog_dna_table, make_bundle, mood_mapping, write_tree

for _name in list(os.environ):
    if _name.startswith(("VIBESPACE_", "IMAGE_")) or _name in ("GIT_COMMIT", "SLACK_WEBHOOK_URL", "OMDB_API_KEY"):
        os.environ.pop(_name)
# Tests never serve a locally built frontend (tests/api builds a tiny one where they need it).
os.environ["FRONTEND_DIST"] = str(Path(__file__).resolve().parent / "no-frontend-build")


@pytest.fixture(scope="session")
def tree(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Data-Pipeline + Model-Pipeline config tree with synthetic data (read-only for tests)."""
    return write_tree(tmp_path_factory.mktemp("tree"))


@pytest.fixture(scope="session")
def bundle_dir(tree: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A trained tiny champion bundle (read-only for tests)."""
    return make_bundle(tmp_path_factory.mktemp("bundle") / "model", tree["catalog"], tree["embeddings"], tree["labels"])


@pytest.fixture(scope="session")
def bundle(bundle_dir: Path):
    """Loaded champion bundle."""
    return load_bundle(bundle_dir)


@pytest.fixture
def predictor(bundle) -> Predictor:
    """Predictor with the fake encoder."""
    return Predictor(bundle, FakeEncoder())


@pytest.fixture(scope="session")
def catalog_dna(tree: dict[str, Any], bundle):
    """Catalog DNA table predicted by the fixture champion."""
    return catalog_dna_table(tree["catalog"], bundle.predict_catalog(tree["catalog"], tree["embeddings"]))


@pytest.fixture
def config_dir(tmp_path: Path, tree: dict[str, Any]) -> Path:
    """Copy of configs/serving.yaml plus a small mood mapping."""
    folder = tmp_path / "configs"
    folder.mkdir()
    shutil.copy(DEPLOYMENT_DIR / "configs" / "serving.yaml", folder / "serving.yaml")
    mood_mapping(folder / "mood_mapping_v1.yaml", [int(m) for m in tree["catalog"]["movieId"][:4]])
    return folder


@pytest.fixture
def assets_dir(tmp_path: Path, bundle_dir: Path, catalog_dna) -> Path:
    """Assets folder in the image layout (model, catalog, build_info)."""
    folder = tmp_path / "assets"
    shutil.copytree(bundle_dir, folder / "model")
    (folder / "catalog").mkdir(parents=True)
    catalog_dna.to_parquet(folder / "catalog" / "catalog_dna.parquet", index=False)
    (folder / "build_info.json").write_text(json.dumps({"parity": {"passed": True}}), encoding="utf-8")
    return folder


@pytest.fixture
def settings(config_dir: Path, assets_dir: Path):
    """Settings pointing at the temporary configs and assets."""
    return load_settings(
        {
            "VIBESPACE_CONFIG_DIR": str(config_dir),
            "VIBESPACE_ASSETS_DIR": str(assets_dir),
            "IMAGE_BUILD_TIME": "2026-01-01T00:00:00Z",
            "IMAGE_GIT_COMMIT": "abc1234",
        }
    )


@pytest.fixture
def services(settings, bundle, catalog_dna) -> Services:
    """Ready services with the fake encoder (no startup loading)."""
    mapping = load_mood_mapping(settings.mood_mapping_file, bundle.targets)
    recommender = Recommender(catalog_dna, mapping, bundle.targets, settings.recommend)
    return Services(
        settings=settings,
        predictor=Predictor(bundle, FakeEncoder()),
        recommender=recommender,
        build_info={"parity": {"passed": True}},
        startup_seconds=0.5,
        loaded_at="now",
    )


@pytest.fixture
def log_buffer() -> io.StringIO:
    """Captured structured request logs."""
    return io.StringIO()


@pytest.fixture
def client(services: Services, log_buffer: io.StringIO):
    """TestClient on an app with ready (fake) services."""
    from fastapi.testclient import TestClient

    app = create_app(services=services, log=JsonLogger(stream=log_buffer))
    with TestClient(app) as test_client:
        yield test_client


def log_lines(buffer: io.StringIO) -> list[dict[str, Any]]:
    """Parsed JSON log lines written so far."""
    return [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]


@pytest.fixture
def movie() -> dict[str, Any]:
    """A valid /predict body."""
    return {
        "title": "Test Movie",
        "overview": "A retired hitman is pulled back into the criminal underworld after a loss.",
        "genres": ["Action", "thriller"],
        "runtime": 101,
        "release_year": 2014,
        "language": "en",
        "popularity": 40.0,
        "vote_count": 12000,
        "vote_average": 7.3,
    }
