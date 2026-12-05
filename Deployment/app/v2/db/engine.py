"""Async SQLAlchemy engine for Postgres + pgvector (asyncpg driver).

``DATABASE_URL`` forms:

- local / proxy: ``postgresql+asyncpg://vibespace:vibespace@localhost:5432/vibespace``
- Cloud Run (built-in Cloud SQL connector, unix socket):
  ``postgresql+asyncpg://USER:PASSWORD@/vibespace?host=/cloudsql/vibespace-mlops:us-east1:vibespace-db``

``vector`` values travel in pgvector's text form (``[0.1,0.2,...]``): the SQLAlchemy ``Vector`` type writes that
form and parses it back into numpy arrays, so no asyncpg codec is registered (a binary codec would receive the
text form and fail).
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine


def normalise_url(url: str) -> str:
    """Use the asyncpg driver for ``postgres://`` / ``postgresql://`` URLs."""
    for prefix in ("postgres://", "postgresql://", "postgresql+psycopg2://", "postgresql+psycopg://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix) :]
    return url


def make_engine(
    url: str,
    *,
    pool_size: int = 4,
    max_overflow: int = 2,
    pool_timeout: float = 10.0,
    statement_timeout_ms: int = 5000,
    application_name: str = "vibespace-api",
    pool_recycle_seconds: int = 300,
) -> AsyncEngine:
    """Engine with a small pool (Cloud SQL's smallest tier allows ~25 connections in total).

    No ``pool_pre_ping``: with asyncpg it costs three round trips (BEGIN, ping, ROLLBACK) on every checkout, close to
    half of a typical request's round trips, and the shared-core staging database ran out of CPU on them under load.
    Connections are replaced after ``pool_recycle_seconds`` instead; one that has died anyway is discarded by
    SQLAlchemy's disconnect handling (that request fails, the next one gets a fresh connection).
    """
    return create_async_engine(
        normalise_url(url),
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=pool_recycle_seconds,
        connect_args={
            "server_settings": {
                "application_name": application_name,
                "statement_timeout": str(statement_timeout_ms),
            }
        },
    )


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[Any]:
    """Session factory (objects stay usable after commit)."""
    return async_sessionmaker(engine, expire_on_commit=False)
