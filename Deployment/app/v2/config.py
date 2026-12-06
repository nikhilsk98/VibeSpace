"""API v2 settings: ``configs/v2.yaml`` plus environment overrides.

Environment variables (all optional; the YAML holds the defaults):

=============================  =====================================================================
``DATABASE_URL``               Postgres URL, ``postgresql+asyncpg://...``; without it ``/v2`` answers 503
``REDIS_URL``                  ``redis://`` or ``rediss://`` URL (sessions, rooms, rate limits)
``FIREBASE_PROJECT_ID``        project whose ID tokens are accepted (default ``GOOGLE_CLOUD_PROJECT``)
``FIREBASE_AUTH_EMULATOR_HOST`` ``host:port`` of the Firebase Auth emulator (local dev and tests only)
``RETRIEVER``                  ``two_tower`` or ``dna``
``RANKER``                     ``lightgbm`` or ``score``
``TWO_TOWER_BUNDLE_DIR``       folder with the Part 3 two-tower bundle (ONNX user tower + movie vectors)
``RANKER_BUNDLE_DIR``          folder with the Part 3 LightGBM ranker bundle
``CORS_ALLOW_ORIGINS``         comma-separated origins (replaces the YAML list)
``RATE_LIMIT_AUTHENTICATED``   e.g. ``60/minute``; ``RATE_LIMIT_ANONYMOUS``; ``RATE_LIMIT_V1``
``RATE_LIMITS_ENABLED``        ``0`` turns rate limiting off (load tests against a local stack)
``TRACING``                    ``off``, ``cloud_trace`` or ``console``; ``TRACE_SAMPLE_RATIO``
``VIBESPACE_ENV``              ``dev``, ``test``, ``staging`` or ``production`` (shown by ``/v2/health``)
``VIBESPACE_V1``               ``on`` (default: load the v1 model at startup), ``auto`` (only when the champion
                               bundle is present), ``lazy`` (like ``auto``, but loaded in the background after
                               ``/v2`` and ``/api`` are up: shorter cold starts; v1 routes answer 503 meanwhile)
                               or ``off`` (v2 only; v1 routes answer 503)
=============================  =====================================================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEPLOYMENT_DIR = Path(__file__).resolve().parents[2]
RETRIEVERS = ("two_tower", "dna")
RANKERS = ("lightgbm", "score")
TRACING_EXPORTERS = ("off", "cloud_trace", "console")
V1_MODES = ("on", "auto", "off", "lazy")


class ConfigError(ValueError):
    """A v2 setting has an invalid value."""


@dataclass(frozen=True)
class SessionRates:
    """Session-vector update rates and the long-term profile prior."""

    like: float = 0.3
    love: float = 0.5
    skip: float = 0.15
    history_prior: float = 5.0


@dataclass
class V2Settings:
    """Resolved API v2 settings."""

    database_url: str | None = None
    redis_url: str | None = None
    firebase_project_id: str | None = None
    auth_emulator_host: str | None = None
    environment: str = "dev"
    retriever: str = "dna"
    ranker: str = "score"
    two_tower_bundle_dir: Path | None = None
    ranker_bundle_dir: Path | None = None
    default_k: int = 10
    max_k: int = 30
    two_tower_k: int = 200
    dna_knn_k: int = 100
    min_vote_count: int = 50
    knn_ef_search: int = 200
    knn_iterative_scan: bool = True
    mmr_lambda: float = 0.7
    explain_top: int = 3
    current_mood_penalty: float = 1.0
    quality_weight: float = 0.05
    session_ttl_seconds: int = 24 * 3600
    rates: SessionRates = field(default_factory=SessionRates)
    room_max_members: int = 8
    room_code_length: int = 6
    room_results_k: int = 10
    room_feedback: dict[str, float] = field(default_factory=lambda: {"love": 0.15, "like": 0.10, "skip": -0.30})
    fairness_penalty: float = 0.5
    fairness_floor: float = 0.5
    rate_limit_authenticated: str = "60/minute"
    rate_limit_anonymous: str = "20/minute"
    rate_limit_v1: str = "300/minute"
    rate_limits_enabled: bool = True
    cors_allow_origins: list[str] = field(default_factory=list)
    catalog_refresh_seconds: int = 300
    db_pool_size: int = 4
    db_max_overflow: int = 2
    db_pool_timeout_seconds: float = 10.0
    db_statement_timeout_ms: int = 5000
    tracing: str = "off"
    trace_sample_ratio: float = 0.1
    v1_mode: str = "on"
    test_uid_prefixes: list[str] = field(default_factory=lambda: ["smoke-", "loadtest-"])

    @property
    def configured(self) -> bool:
        """True when the database (the only hard requirement of ``/v2``) is configured."""
        return bool(self.database_url)


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
    value = value.strip().lower()
    if value not in allowed:
        raise ConfigError(f"{name} must be one of {list(allowed)}, got '{value}'")
    return value


def load_v2_settings(env: dict[str, str] | None = None, config_file: Path | None = None) -> V2Settings:
    """Read ``configs/v2.yaml`` (or ``config_file``) and apply the environment overrides."""
    env = dict(os.environ if env is None else env)
    config_dir = Path(env.get("VIBESPACE_CONFIG_DIR") or DEPLOYMENT_DIR / "configs")
    path = config_file or config_dir / "v2.yaml"
    if not path.is_file():  # an older config folder (tests of v1) has no v2.yaml: use the packaged defaults
        path = DEPLOYMENT_DIR / "configs" / "v2.yaml"
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cards = raw.get("cards") or {}
    retrieval = raw.get("retrieval") or {}
    ranking = raw.get("ranking") or {}
    session = raw.get("session") or {}
    rooms = raw.get("rooms") or {}
    fairness = raw.get("fairness") or {}
    limits = raw.get("rate_limits") or {}
    cors = raw.get("cors") or {}
    database = raw.get("database") or {}
    tracing = raw.get("tracing") or {}
    auth = raw.get("auth") or {}

    origins = [o.strip() for o in env["CORS_ALLOW_ORIGINS"].split(",")] if env.get("CORS_ALLOW_ORIGINS") else None
    bundle = env.get("TWO_TOWER_BUNDLE_DIR")
    ranker_bundle = env.get("RANKER_BUNDLE_DIR")
    settings = V2Settings(
        database_url=env.get("DATABASE_URL") or None,
        redis_url=env.get("REDIS_URL") or None,
        firebase_project_id=env.get("FIREBASE_PROJECT_ID") or env.get("GOOGLE_CLOUD_PROJECT") or None,
        auth_emulator_host=env.get("FIREBASE_AUTH_EMULATOR_HOST") or None,
        environment=env.get("VIBESPACE_ENV", "dev"),
        retriever=_choice("RETRIEVER", env.get("RETRIEVER") or str(retrieval.get("retriever", "dna")), RETRIEVERS),
        ranker=_choice("RANKER", env.get("RANKER") or str(ranking.get("ranker", "score")), RANKERS),
        two_tower_bundle_dir=Path(bundle) if bundle else None,
        ranker_bundle_dir=Path(ranker_bundle) if ranker_bundle else None,
        default_k=int(cards.get("default_k", 10)),
        max_k=int(cards.get("max_k", 30)),
        two_tower_k=int(retrieval.get("two_tower_k", 200)),
        dna_knn_k=int(retrieval.get("dna_knn_k", 100)),
        min_vote_count=int(retrieval.get("min_vote_count", 50)),
        knn_ef_search=int(retrieval.get("knn_ef_search", 200)),
        knn_iterative_scan=_bool(retrieval.get("knn_iterative_scan", True)),
        mmr_lambda=float(ranking.get("mmr_lambda", 0.7)),
        explain_top=int(ranking.get("explain_top", 3)),
        current_mood_penalty=float(ranking.get("current_mood_penalty", 1.0)),
        quality_weight=float(ranking.get("quality_weight", 0.05)),
        session_ttl_seconds=int(float(session.get("ttl_hours", 24)) * 3600),
        rates=SessionRates(
            like=float(session.get("like_rate", 0.3)),
            love=float(session.get("love_rate", 0.5)),
            skip=float(session.get("skip_rate", 0.15)),
            history_prior=float(session.get("history_prior", 5)),
        ),
        room_max_members=int(rooms.get("max_members", 8)),
        room_code_length=int(rooms.get("code_length", 6)),
        room_results_k=int(rooms.get("results_k", 10)),
        room_feedback={k: float(v) for k, v in (rooms.get("feedback") or {}).items()}
        or {"love": 0.15, "like": 0.10, "skip": -0.30},
        fairness_penalty=float(fairness.get("penalty", 0.5)),
        fairness_floor=float(fairness.get("floor", 0.5)),
        rate_limit_authenticated=env.get("RATE_LIMIT_AUTHENTICATED") or str(limits.get("authenticated", "60/minute")),
        rate_limit_anonymous=env.get("RATE_LIMIT_ANONYMOUS") or str(limits.get("anonymous", "20/minute")),
        rate_limit_v1=env.get("RATE_LIMIT_V1") or str(limits.get("v1", "300/minute")),
        rate_limits_enabled=_bool(env.get("RATE_LIMITS_ENABLED", "1")),
        cors_allow_origins=origins if origins is not None else [str(o) for o in cors.get("allow_origins") or []],
        catalog_refresh_seconds=int(raw.get("catalog", {}).get("refresh_seconds", 300)),
        db_pool_size=int(database.get("pool_size", 4)),
        db_max_overflow=int(database.get("max_overflow", 2)),
        db_pool_timeout_seconds=float(database.get("pool_timeout_seconds", 10)),
        db_statement_timeout_ms=int(database.get("statement_timeout_ms", 5000)),
        tracing=_choice("TRACING", env.get("TRACING") or str(tracing.get("exporter", "off")), TRACING_EXPORTERS),
        trace_sample_ratio=float(env.get("TRACE_SAMPLE_RATIO") or tracing.get("sample_ratio", 0.1)),
        v1_mode=_choice("VIBESPACE_V1", env.get("VIBESPACE_V1") or "on", V1_MODES),
        test_uid_prefixes=[str(p) for p in auth.get("test_uid_prefixes") or ["smoke-", "loadtest-"] if str(p)],
    )
    if not 0.0 <= settings.mmr_lambda <= 1.0:
        raise ConfigError("ranking.mmr_lambda must be in [0, 1]")
    if not 0.0 <= settings.trace_sample_ratio <= 1.0:
        raise ConfigError("TRACE_SAMPLE_RATIO must be in [0, 1]")
    if settings.default_k > settings.max_k:
        raise ConfigError("cards.default_k must not exceed cards.max_k")
    return settings
