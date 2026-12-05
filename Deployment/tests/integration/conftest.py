"""Integration fixtures: the docker-compose dev services (Postgres + pgvector, Redis, Firebase Auth emulator).

Start them with ``make dev-services`` (or ``docker compose -f docker-compose.dev.yml up -d db redis firebase-auth``).
Every test module here is skipped when they are not reachable, unless ``VIBESPACE_INTEGRATION=1`` (CI), which turns
a missing service into a failure. Each session creates its own throwaway database and drops it afterwards.
"""

from __future__ import annotations

import asyncio
import os
import socket
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

PG_HOST = os.environ.get("IT_PG_HOST", "localhost")
PG_PORT = int(os.environ.get("IT_PG_PORT", "5432"))
PG_USER = os.environ.get("IT_PG_USER", "vibespace")
PG_PASSWORD = os.environ.get("IT_PG_PASSWORD", "vibespace")
REDIS_URL = os.environ.get("IT_REDIS_URL", "redis://localhost:6379/15")
EMULATOR = os.environ.get("IT_FIREBASE_EMULATOR", "localhost:9099")
EMULATOR_PROJECT = os.environ.get("IT_FIREBASE_PROJECT", "vibespace-local")


def _reachable(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _services_up() -> bool:
    redis_host, redis_port = REDIS_URL.split("//")[1].split("/")[0].split(":")
    emu_host, emu_port = EMULATOR.split(":")
    return (
        _reachable(PG_HOST, PG_PORT) and _reachable(redis_host, int(redis_port)) and _reachable(emu_host, int(emu_port))
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark everything here ``integration``; skip (or fail in CI) when the services are down."""
    up = _services_up()
    required = os.environ.get("VIBESPACE_INTEGRATION") == "1"
    for item in items:
        if "tests/integration" not in str(item.fspath):
            continue
        item.add_marker(pytest.mark.integration)
        if not up and not required:  # in CI (required) the tests run and fail loudly instead
            item.add_marker(pytest.mark.skip(reason="docker-compose dev services not running (make dev-services)"))


def admin_url(database: str = "postgres") -> str:
    return f"postgresql+asyncpg://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{database}"


async def _admin(sql: str) -> None:
    import asyncpg

    conn = await asyncpg.connect(user=PG_USER, password=PG_PASSWORD, host=PG_HOST, port=PG_PORT, database="postgres")
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """A fresh database for this test session (dropped at the end)."""
    name = f"vibespace_it_{uuid.uuid4().hex[:10]}"
    asyncio.run(_admin(f'CREATE DATABASE "{name}"'))
    try:
        yield admin_url(name)
    finally:
        asyncio.run(_admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def alembic_config(url: str) -> Any:
    from alembic.config import Config

    from app.settings import DEPLOYMENT_DIR

    cfg = Config(str(DEPLOYMENT_DIR / "alembic.ini"))
    cfg.attributes["database_url"] = url
    cfg.attributes["skip_logging_config"] = True
    return cfg


@pytest.fixture(scope="session")
def migrated(database_url: str) -> str:
    """The test database at the latest migration, with the 240-movie fixture catalog loaded."""
    from alembic import command

    from scripts.load_catalog import CatalogBuild, assemble, load
    from tests.v2.conftest import movie_frame

    command.upgrade(alembic_config(database_url), "head")
    frame = movie_frame()
    catalog = CatalogBuild(assemble(frame, frame[["movie_id"]], None), "fixture", "fixture")
    result = asyncio.run(load(database_url, catalog))
    assert result["status"] == "loaded" and result["n_movies"] == 240
    return database_url


def emulator_token(uid: str, name: str | None = None) -> str:
    """ID token of a new (or existing) emulator user signed in with email + password."""
    base = f"http://{EMULATOR}/identitytoolkit.googleapis.com/v1"
    email, password = f"{uid}@example.test", "integration-only"
    body = {"email": email, "password": password, "returnSecureToken": True}
    if name:
        body["displayName"] = name
    res = httpx.post(f"{base}/accounts:signUp?key=fake-api-key", json=body, timeout=10)
    if res.status_code != 200:  # already exists: sign in
        res = httpx.post(f"{base}/accounts:signInWithPassword?key=fake-api-key", json=body, timeout=10)
    res.raise_for_status()
    return str(res.json()["idToken"])
