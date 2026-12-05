"""Settings, Redis store, Firebase verification, rate-limit keys, tracing and the error model."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI
from starlette.requests import Request

from app.v2 import auth as auth_module
from app.v2.auth import FirebaseVerifier, bearer_token, user_from_claims
from app.v2.config import ConfigError, load_v2_settings
from app.v2.db.engine import make_engine, normalise_url
from app.v2.errors import ApiError, is_v2, not_found
from app.v2.ratelimit import client_ip, make_limiter, rate_key, v2_limit
from app.v2.store import MemberState, RoomState, SessionState, SessionStore
from app.v2.tracing import setup_tracing


# ---------------------------------------------------------------------------- settings
def test_defaults_come_from_yaml() -> None:
    s = load_v2_settings({})
    assert not s.configured and s.retriever == "dna" and s.ranker == "score" and s.v1_mode == "on"
    assert s.rate_limit_authenticated == "60/minute" and s.rate_limit_anonymous == "20/minute"
    assert s.rates.like == 0.3 and s.rates.love == 0.5 and s.rates.skip == 0.15 and s.rates.history_prior == 5
    assert s.mmr_lambda == 0.7 and s.session_ttl_seconds == 24 * 3600 and s.fairness_penalty == 0.5
    assert s.cors_allow_origins == ["http://localhost:5173"] and s.test_uid_prefixes == ["smoke-", "loadtest-"]


def test_environment_overrides() -> None:
    s = load_v2_settings(
        {
            "DATABASE_URL": "postgresql://u:p@h/db",
            "REDIS_URL": "rediss://x",
            "GOOGLE_CLOUD_PROJECT": "proj",
            "RETRIEVER": "Two_Tower",
            "RANKER": "lightgbm",
            "TWO_TOWER_BUNDLE_DIR": "/b/tt",
            "CORS_ALLOW_ORIGINS": "https://a.example, https://b.example",
            "RATE_LIMITS_ENABLED": "false",
            "TRACING": "console",
            "TRACE_SAMPLE_RATIO": "1",
            "VIBESPACE_V1": "auto",
            "VIBESPACE_ENV": "staging",
        }
    )
    assert s.configured and s.firebase_project_id == "proj" and s.retriever == "two_tower" and s.ranker == "lightgbm"
    assert s.two_tower_bundle_dir == Path("/b/tt") and s.ranker_bundle_dir is None
    assert s.cors_allow_origins == ["https://a.example", "https://b.example"] and not s.rate_limits_enabled
    assert s.tracing == "console" and s.trace_sample_ratio == 1.0 and s.v1_mode == "auto" and s.environment == "staging"


@pytest.mark.parametrize(
    "env",
    [
        {"RETRIEVER": "bm25"},
        {"RANKER": "xgb"},
        {"TRACING": "jaeger"},
        {"TRACE_SAMPLE_RATIO": "2"},
        {"VIBESPACE_V1": "x"},
    ],
)
def test_invalid_settings(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        load_v2_settings(env)


def test_yaml_validation(tmp_path: Path) -> None:
    bad = tmp_path / "v2.yaml"
    bad.write_text("ranking:\n  mmr_lambda: 1.5\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mmr_lambda"):
        load_v2_settings({}, config_file=bad)
    bad.write_text("cards:\n  default_k: 40\n  max_k: 30\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="default_k"):
        load_v2_settings({}, config_file=bad)
    # a config folder without v2.yaml (older deployments) uses the packaged defaults
    assert load_v2_settings({"VIBESPACE_CONFIG_DIR": str(tmp_path / "none")}).max_k == 30


def test_database_url_normalisation() -> None:
    assert normalise_url("postgres://u:p@h/db") == "postgresql+asyncpg://u:p@h/db"
    assert normalise_url("postgresql://u:p@h/db") == "postgresql+asyncpg://u:p@h/db"
    assert normalise_url("postgresql+asyncpg://u:p@h/db") == "postgresql+asyncpg://u:p@h/db"


def test_engine_pool_has_no_pre_ping() -> None:
    # a pre-ping is three round trips per checkout with asyncpg; connections are recycled instead
    engine = make_engine("postgresql://u:p@h/db", pool_size=3, max_overflow=1)
    pool: Any = engine.pool
    assert engine.url.drivername == "postgresql+asyncpg"
    assert pool._pre_ping is False and pool._recycle == 300 and pool.size() == 3


# ---------------------------------------------------------------------------- Redis store
def store() -> SessionStore:
    return SessionStore(FakeRedis(server=FakeServer(), decode_responses=True), ttl_seconds=60)


def session_state(sid: str = "s1") -> SessionState:
    return SessionState(sid, "u1", "cozy", None, {}, [0.5] * 12, [1 / 12] * 12, [0.5] * 12)


async def test_session_round_trip_ttl_and_update() -> None:
    st = store()
    await st.ping()
    assert await st.get_session("s1") is None
    await st.put_session(session_state())
    assert 0 < await st.redis.ttl("vs:session:s1") <= 60

    def like(s: SessionState) -> None:
        s.apply(7, "like", [0.6] * 12)

    updated = await st.update_session("s1", like)
    assert updated is not None and updated.liked == [7] and updated.seen == [7]
    again = await st.get_session("s1")
    assert again is not None and again.vector == [0.6] * 12
    assert await st.update_session("missing", like) is None
    assert await st.delete_sessions(["s1", "s2"]) == 1 and await st.delete_sessions([]) == 0


async def test_concurrent_updates_never_lose_a_swipe() -> None:
    st = store()
    await st.put_session(session_state())

    async def swipe(movie_id: int) -> None:
        await st.update_session("s1", lambda s: s.apply(movie_id, "skip", s.vector))

    await asyncio.gather(*(swipe(i) for i in range(1, 21)))
    final = await st.get_session("s1")
    assert final is not None and sorted(final.skipped) == list(range(1, 21))


async def test_room_state_and_member_removal() -> None:
    st = store()
    room = RoomState("ABC123", "r1", "cozy", None, {}, [0.5] * 12, [1 / 12] * 12, "open")
    room.members = {"u1": MemberState("u1", "A", [0.5] * 12), "u2": MemberState("u2", None, [0.5] * 12)}
    room.members["u1"].apply(3, "love", [0.7] * 12)
    await st.put_room(room)
    loaded = await st.get_room("ABC123")
    assert (
        loaded is not None and loaded.members["u1"].action_on(3) == "love" and loaded.members["u2"].action_on(3) is None
    )
    await st.remove_member(["ABC123", "NOPE00"], "u1")
    after = await st.get_room("ABC123")
    assert after is not None and list(after.members) == ["u2"]


# ---------------------------------------------------------------------------- auth
def test_bearer_token_parsing() -> None:
    assert bearer_token("Bearer abc.def") == "abc.def" and bearer_token("bearer  x ") == "x"
    for bad in (None, "", "Token x", "Bearer", "Bearer " + "x" * 9000):
        with pytest.raises(ApiError) as err:
            bearer_token(bad)
        assert err.value.status == 401 and err.value.headers["WWW-Authenticate"].startswith("Bearer")


def test_user_from_claims() -> None:
    user = user_from_claims({"uid": "u1", "name": "N" * 300, "firebase": {"sign_in_provider": "google.com"}})
    assert user.uid == "u1" and user.name == "N" * 200 and user.sign_in_provider == "google.com"
    assert user_from_claims({"sub": "u2"}).name is None
    with pytest.raises(ApiError) as err:
        user_from_claims({})
    assert err.value.status == 401 and "WWW-Authenticate" in err.value.headers


class _FakeAuth:
    """Stands in for ``firebase_admin.auth`` (same exception classes)."""

    def __init__(self, outcome: Any) -> None:
        from firebase_admin import auth

        self.outcome = outcome
        self.CertificateFetchError = auth.CertificateFetchError
        self.ExpiredIdTokenError = auth.ExpiredIdTokenError
        self.RevokedIdTokenError = auth.RevokedIdTokenError
        self.InvalidIdTokenError = auth.InvalidIdTokenError

    def verify_id_token(self, token: str, **kwargs: Any) -> dict[str, Any]:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return dict(self.outcome)


async def test_firebase_verifier_maps_errors() -> None:
    from firebase_admin import auth

    verifier = FirebaseVerifier("vibespace-test", emulator_host="localhost:9099", app_name="vibespace-test-verifier")
    assert verifier.emulator and verifier.project_id == "vibespace-test"
    verifier._auth = _FakeAuth({"uid": "u1", "firebase": {"sign_in_provider": "google.com"}})  # type: ignore[assignment]
    assert (await verifier.verify("t")).uid == "u1"
    for exc, message in (
        (auth.ExpiredIdTokenError("expired", None), "expired"),
        (auth.InvalidIdTokenError("bad"), "invalid token"),
        (ValueError("malformed"), "invalid token"),
    ):
        verifier._auth = _FakeAuth(exc)  # type: ignore[assignment]
        with pytest.raises(ApiError) as err:
            await verifier.verify("t")
        assert err.value.status == 401 and message in err.value.message and "WWW-Authenticate" in err.value.headers
    again = FirebaseVerifier("vibespace-test", app_name="vibespace-test-verifier")  # reuses the initialised app
    assert again.app is verifier.app
    # the same name for another project gets its own app (an earlier verifier must not decide the project)
    other = FirebaseVerifier("vibespace-other", app_name="vibespace-test-verifier")
    assert other.app is not verifier.app and other.app.project_id == "vibespace-other"
    assert FirebaseVerifier("vibespace-other", app_name="vibespace-test-verifier").app is other.app
    with pytest.raises(ValueError, match="FIREBASE_PROJECT_ID"):
        FirebaseVerifier(None)
    assert auth_module.AuthUser("x") == auth_module.AuthUser("x", claims={"a": 1})


# ---------------------------------------------------------------------------- rate-limit keys
def request(headers: dict[str, str] | None = None, client: tuple[str, int] = ("10.0.0.1", 1234)) -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "headers": raw, "client": client, "path": "/v2/me", "state": {}})


def test_client_ip_uses_rightmost_public_address() -> None:
    assert client_ip(request()) == "10.0.0.1"
    assert client_ip(request({"X-Forwarded-For": "1.2.3.4, 203.0.113.9"})) == "1.2.3.4"  # 203.0.113/24 is not global
    assert client_ip(request({"X-Forwarded-For": "6.6.6.6, 8.8.4.4, 10.1.1.1"})) == "8.8.4.4"
    assert client_ip(request({"X-Forwarded-For": "garbage"})) == "10.0.0.1"
    assert client_ip(Request({"type": "http", "headers": [], "client": None, "path": "/"})) == "unknown"


def test_rate_key_and_limit_provider() -> None:
    req = request()
    assert rate_key(req) == "ip:10.0.0.1"
    req.state.rate_key = "user:abc"
    assert rate_key(req) == "user:abc"
    provider = v2_limit("60/minute", "20/minute")
    assert provider("user:abc") == "60/minute" and provider("ip:1.1.1.1") == "20/minute"
    assert make_limiter(None)._storage_uri == "memory://"
    assert make_limiter("redis://localhost:6379/0", enabled=False).enabled is False


# ---------------------------------------------------------------------------- tracing and errors
def test_tracing_off_and_console() -> None:
    assert setup_tracing(FastAPI(), "off", 0.1) is False
    assert setup_tracing(FastAPI(), "console", 0.0) is True


def test_error_helpers() -> None:
    err = not_found("room")
    assert err.status == 404 and err.code == "not_found" and err.message == "room not found" and err.headers == {}
    assert is_v2(request()) is True
    assert is_v2(Request({"type": "http", "headers": [], "path": "/predict"})) is False
