"""Firebase Authentication for ``/v2``: ``Authorization: Bearer <Firebase ID token>``.

The token is verified with firebase-admin (signature, audience = the Firebase project, expiry). With
``FIREBASE_AUTH_EMULATOR_HOST`` set (local development and tests only), firebase-admin accepts the emulator's
unsigned tokens instead. The first authenticated call creates the ``users`` row. v1 endpoints stay public.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Protocol

import anyio

from app.v2.errors import ApiError


@dataclass(frozen=True)
class AuthUser:
    """Verified identity of the caller."""

    uid: str
    name: str | None = None
    sign_in_provider: str | None = None
    claims: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


class TokenVerifier(Protocol):
    """Turns a bearer token into verified claims (raises :class:`ApiError` 401 / 503)."""

    async def verify(self, token: str) -> AuthUser:
        """Verified user of ``token``."""
        ...


def user_from_claims(claims: dict[str, Any]) -> AuthUser:
    """:class:`AuthUser` from decoded Firebase claims."""
    uid = str(claims.get("uid") or claims.get("sub") or "")
    if not uid:
        raise ApiError(401, "unauthenticated", "token has no subject", headers=_challenge())
    name = claims.get("name")
    provider = (claims.get("firebase") or {}).get("sign_in_provider")
    return AuthUser(uid=uid, name=str(name)[:200] if name else None, sign_in_provider=provider, claims=claims)


class FirebaseVerifier:
    """firebase-admin ID token verification (runs in a worker thread: it may fetch Google's public keys)."""

    def __init__(
        self, project_id: str | None, emulator_host: str | None = None, app_name: str = "vibespace-v2"
    ) -> None:
        import firebase_admin
        from firebase_admin import auth

        if not project_id:
            raise ValueError("FIREBASE_PROJECT_ID (or GOOGLE_CLOUD_PROJECT) is required to verify Firebase tokens")
        if emulator_host:
            os.environ["FIREBASE_AUTH_EMULATOR_HOST"] = emulator_host
        # one firebase-admin app per project: an app of the same name made for another project is not reused
        try:
            existing = firebase_admin.get_app(app_name)
            if existing.project_id != project_id:
                app_name = f"{app_name}-{project_id}"
                existing = firebase_admin.get_app(app_name)
            self.app = existing
        except ValueError:
            self.app = firebase_admin.initialize_app(options={"projectId": project_id}, name=app_name)
        self._auth = auth
        self.project_id = project_id
        self.emulator = bool(emulator_host)

    async def verify(self, token: str) -> AuthUser:
        """Verify the token; 401 when invalid or expired, 503 when Google's keys cannot be fetched."""
        auth = self._auth
        try:
            claims = await anyio.to_thread.run_sync(
                partial(auth.verify_id_token, token, app=self.app, check_revoked=False, clock_skew_seconds=10)
            )
        except auth.CertificateFetchError as exc:  # pragma: no cover - needs a network failure
            raise ApiError(503, "unavailable", "could not fetch the token signing keys; try again") from exc
        except (auth.ExpiredIdTokenError, auth.RevokedIdTokenError) as exc:
            raise ApiError(401, "unauthenticated", "token expired or revoked", headers=_challenge()) from exc
        except (auth.InvalidIdTokenError, ValueError) as exc:
            raise ApiError(401, "unauthenticated", "invalid token", headers=_challenge()) from exc
        return user_from_claims(dict(claims))


def _challenge() -> dict[str, str]:
    return {"WWW-Authenticate": 'Bearer realm="vibespace"'}


def bearer_token(authorization: str | None) -> str:
    """Token from an ``Authorization`` header (401 when missing or malformed)."""
    if not authorization:
        raise ApiError(
            401, "unauthenticated", "missing Authorization: Bearer <Firebase ID token>", headers=_challenge()
        )
    scheme, _, token = authorization.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token or len(token) > 8192:
        raise ApiError(
            401, "unauthenticated", "Authorization must be 'Bearer <Firebase ID token>'", headers=_challenge()
        )
    return token
