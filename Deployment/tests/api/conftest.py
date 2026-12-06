"""/api fixtures: the v2 fakes plus the in-memory app repository, OMDb and oEmbed fakes, and a test client."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.config import ApiSettings, load_api_settings
from app.api.details import DetailsStore
from app.api.moods import AppMoods
from app.api.providers import ProviderCatalog
from app.api.service import AppService
from app.logging_utils import JsonLogger
from app.main import DNA_DIMENSIONS, create_app
from app.v2.service import V2Services
from tests.api.fakes import FakeOmdb, FakeTrailers, MemoryAppRepository
from tests.v2.conftest import make_services, movie_frame, v2_test_settings
from tests.v2.fakes import MemoryRepository

VERSIONS = {"catalog_dna": "dna-v3", "two_tower": None, "ranker": "ranker-v2"}


def api_test_settings(tmp: Path | None = None, **env: str) -> ApiSettings:
    """The real configs/api.yaml (and the real mood mapping and providers), frontend from ``tmp`` if given."""
    base = {"FRONTEND_DIST": str(tmp) if tmp else "/nonexistent-frontend", **env}
    return load_api_settings(base)


@pytest.fixture
def v2_repo() -> MemoryRepository:
    """The v2 fake repository; its clock starts now so 'tonight' works."""
    repo = MemoryRepository(movie_frame(), list(DNA_DIMENSIONS))
    repo._clock.now = datetime.now(UTC)
    return repo


@pytest.fixture
def app_repo(v2_repo: MemoryRepository) -> MemoryAppRepository:
    """Details for every fixture movie."""
    return MemoryAppRepository.for_catalog(v2_repo)


@pytest.fixture
def omdb() -> FakeOmdb:
    """OMDb fake."""
    return FakeOmdb()


@pytest.fixture
def trailers() -> FakeTrailers:
    """oEmbed fake."""
    return FakeTrailers()


@pytest.fixture
def log_stream() -> io.StringIO:
    """Captured structured logs."""
    return io.StringIO()


def build_service(
    v2: V2Services,
    repo: MemoryAppRepository,
    settings: ApiSettings,
    omdb: Any = None,
    trailers: Any = None,
    log: Any = None,
) -> AppService:
    """AppService on fakes."""
    providers = ProviderCatalog.load(settings.providers_file, settings.provider_tiers_file)
    return AppService(
        v2,
        repo,  # type: ignore[arg-type]
        DetailsStore(repo, providers, settings.details_refresh_seconds),  # type: ignore[arg-type]
        AppMoods.load(settings.mood_mapping_file, v2.dimensions),
        providers,
        settings,
        omdb=omdb,
        trailers=trailers,
        versions=VERSIONS,
        log=log,
    )


@pytest.fixture
def v2(v2_repo: MemoryRepository) -> V2Services:
    """v2 services on fakes."""
    services = make_services(v2_test_settings(RATE_LIMITS_ENABLED="0"), v2_repo)
    services.versions = dict(VERSIONS)
    return services


@pytest.fixture
def svc(
    v2: V2Services, app_repo: MemoryAppRepository, omdb: FakeOmdb, trailers: FakeTrailers, log_stream: io.StringIO
) -> AppService:
    """The app service (started by the client's lifespan)."""
    return build_service(v2, app_repo, api_test_settings(), omdb, trailers, JsonLogger(stream=log_stream))


@pytest.fixture
def client(v2: V2Services, svc: AppService, log_stream: io.StringIO) -> Iterator[TestClient]:
    """Client of an app with /v2 and /api on fakes (v1 disabled)."""
    app = create_app(
        log=JsonLogger(stream=log_stream),
        v2_services=v2,
        v2_settings=v2.settings,
        api_service=svc,
        api_settings=svc.settings,
    )
    app.state.v1_enabled = False
    with TestClient(app) as c:
        yield c


def logs(stream: io.StringIO) -> list[dict[str, Any]]:
    """Parsed log lines."""
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


def session(**over: Any) -> dict[str, Any]:
    """A session body."""
    body: dict[str, Any] = {"moods": ["cozy"], "services": [], "liked": [], "superliked": [], "passed": [], "seen": []}
    body.update(over)
    return body


@pytest.fixture
def anyio_backend() -> str:
    """asyncio only."""
    return "asyncio"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Every ``async def`` test under tests/api runs with anyio."""
    import inspect

    for item in items:
        if isinstance(item, pytest.Function) and inspect.iscoroutinefunction(item.obj):
            item.add_marker(pytest.mark.anyio)
