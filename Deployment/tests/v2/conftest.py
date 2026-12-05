"""API v2 fixtures: fixture catalog, in-memory repository, fakeredis store, fake token verifier, test client."""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from fastapi.testclient import TestClient

from app.logging_utils import JsonLogger
from app.main import DNA_DIMENSIONS, create_app
from app.recommend import load_mood_mapping
from app.settings import DEPLOYMENT_DIR
from app.v2.config import V2Settings, load_v2_settings
from app.v2.recommend.rankers import ScoreRanker
from app.v2.recommend.retrievers import PgVectorDnaRetriever
from app.v2.service import V2Services
from app.v2.store import SessionStore
from scripts.load_catalog import fixture_catalog
from tests.v2.fakes import FakeVerifier, MemoryRepository

MAPPING_FILE = DEPLOYMENT_DIR / "configs" / "mood_mapping_v1.yaml"
NO_DNA_IDS = (5, 10)  # fixture movies without DNA (never recommended)


def movie_frame(n: int = 240) -> pd.DataFrame:
    """Deterministic fixture movies; a few have no DNA."""
    frame = fixture_catalog(n, seed=11)
    frame["dna"] = [
        None if m in NO_DNA_IDS else np.asarray(d) for m, d in zip(frame["movie_id"], frame["dna"], strict=True)
    ]
    frame.loc[frame["movie_id"].isin(NO_DNA_IDS), "dna_source"] = None
    frame.loc[frame["movie_id"] == 1, "poster_path"] = "/poster1.jpg"
    frame.loc[frame["movie_id"] == 1, "trailer_key"] = "abc123"
    return frame


def v2_test_settings(**env: str) -> V2Settings:
    """Settings as the tests use them (database configured, rate limits on, memory limiter)."""
    return load_v2_settings({"DATABASE_URL": "postgresql+asyncpg://fake/fake", "VIBESPACE_ENV": "test", **env})


def make_services(settings: V2Settings, repo: MemoryRepository | None = None, **kwargs: Any) -> V2Services:
    """V2Services on fakes."""
    repo = repo or MemoryRepository(movie_frame(), list(DNA_DIMENSIONS))
    redis = FakeRedis(server=FakeServer(), decode_responses=True)
    defaults: dict[str, Any] = {
        "retrievers": [(PgVectorDnaRetriever(lambda: repo, settings.min_vote_count), settings.dna_knn_k)],
        "ranker": ScoreRanker(settings.current_mood_penalty, settings.quality_weight),
        "plugins": {"dna_knn": "on", "ranker": "score"},
    }
    defaults.update(kwargs)
    return V2Services(
        settings=settings,
        repo=repo,
        store=SessionStore(redis, settings.session_ttl_seconds),
        verifier=FakeVerifier(),
        mapping=load_mood_mapping(MAPPING_FILE, list(DNA_DIMENSIONS)),
        dimensions=list(DNA_DIMENSIONS),
        **defaults,
    )


@pytest.fixture
def settings_v2() -> V2Settings:
    """Default test settings."""
    return v2_test_settings()


@pytest.fixture
def repo() -> MemoryRepository:
    """In-memory repository with the fixture catalog."""
    return MemoryRepository(movie_frame(), list(DNA_DIMENSIONS))


@pytest.fixture
def v2(settings_v2: V2Settings, repo: MemoryRepository) -> V2Services:
    """Services on fakes (started by the app's lifespan)."""
    return make_services(settings_v2, repo)


@pytest.fixture
def v2_log() -> io.StringIO:
    """Captured structured logs."""
    return io.StringIO()


@pytest.fixture
def api(v2: V2Services, v2_log: io.StringIO) -> Iterator[TestClient]:
    """Client of an app with API v2 on fakes and v1 disabled."""
    app = create_app(log=JsonLogger(stream=v2_log), v2_services=v2, v2_settings=v2.settings)
    app.state.v1_enabled = False
    with TestClient(app) as client:
        yield client


@pytest.fixture
def anyio_backend() -> str:
    """Async tests run on asyncio (anyio's pytest plugin)."""
    return "asyncio"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Every ``async def`` test under tests/v2 runs with anyio."""
    import inspect

    for item in items:
        if isinstance(item, pytest.Function) and inspect.iscoroutinefunction(item.obj):
            item.add_marker(pytest.mark.anyio)
