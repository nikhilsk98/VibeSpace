"""Rate limiting (slowapi, Redis-backed): audit fix F8.

- ``/v2`` with a verified Firebase token: 60 requests / minute per user (``RATE_LIMIT_AUTHENTICATED``)
- ``/v2`` public routes without a token: 20 / minute per client IP (``RATE_LIMIT_ANONYMOUS``)
- v1 ``POST /predict`` and ``POST /recommend``: 300 / minute per client IP (``RATE_LIMIT_V1``; the drift
  simulator sends at most 240 / minute, so the monitoring demo keeps working)

Counters live in Redis (``REDIS_URL``) so both Cloud Run instances share them; when Redis is unreachable the limiter
falls back to per-instance memory instead of failing requests. The client IP is the right-most public address in
``X-Forwarded-For`` (the one Google's front end appended), so a client cannot dodge the limit by sending its own
header.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Callable

from slowapi import Limiter
from starlette.requests import Request


def client_ip(request: Request) -> str:
    """Right-most public address in ``X-Forwarded-For``, else the socket peer."""
    forwarded = request.headers.get("x-forwarded-for", "")
    for part in reversed([p.strip() for p in forwarded.split(",") if p.strip()]):
        try:
            address = ipaddress.ip_address(part)
        except ValueError:
            continue
        if address.is_global:
            return str(address)
    return request.client.host if request.client else "unknown"


def rate_key(request: Request) -> str:
    """``user:<uid>`` after authentication (set by the auth dependency), else ``ip:<address>``."""
    key = getattr(request.state, "rate_key", None)
    return str(key) if key else f"ip:{client_ip(request)}"


def v2_limit(authenticated: str, anonymous: str) -> Callable[[str], str]:
    """Limit provider: the per-user limit for ``user:`` keys, the anonymous limit otherwise."""

    def provider(key: str) -> str:
        return authenticated if key.startswith("user:") else anonymous

    return provider


def make_limiter(storage_uri: str | None, enabled: bool = True) -> Limiter:
    """Limiter on Redis (``redis://`` / ``rediss://``) or memory; errors fall back to memory, never to a 500."""
    return Limiter(
        key_func=rate_key,
        storage_uri=storage_uri or "memory://",
        strategy="fixed-window",
        key_prefix="vs-rl",
        headers_enabled=True,
        swallow_errors=True,
        in_memory_fallback_enabled=True,
        enabled=enabled,
    )
