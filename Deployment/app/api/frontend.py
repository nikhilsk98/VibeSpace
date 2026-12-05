"""Serving the built frontend (``frontend/dist``) from the API service, and the browser security headers.

- ``/assets/*``: hashed files from the Vite build, cached for a year (``immutable``).
- Any other ``GET`` that is not an API path: the file when it exists in ``dist`` (icons, robots.txt), otherwise
  ``index.html`` so the client-side router handles ``/mood``, ``/swipe``, ``/movie/123-rocky-1976`` and so on.
- API paths (``/api``, ``/v2``, ``/health``, ``/docs`` ...) never fall back to the page: unknown ones stay 404.
- HTML responses carry a Content-Security-Policy that allows exactly what the page needs: YouTube trailer frames,
  TMDB and YouTube thumbnail images, Firebase Auth; everything else ``'self'``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import Match
from starlette.types import Scope

API_PREFIXES = (
    "/api",
    "/v2",
    "/s/",
    "/health",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/model-info",
    "/moods",
    "/predict",
    "/recommend",
    "/metrics",
)
FIREBASE_FRAMES = "https://*.firebaseapp.com https://*.web.app https://accounts.google.com"
# trailers: the privacy-enhanced embed only, driven over postMessage (no YouTube script, no YouTube cookies)
YOUTUBE_FRAMES = "https://www.youtube-nocookie.com"


def build_csp(extra_connect: Sequence[str] = ()) -> str:
    """The page's Content-Security-Policy. ``extra_connect`` adds origins to connect-src and frame-src: the local Auth
    emulator (its sign-in helper runs in an iframe), never set in production."""
    connect = " ".join(
        [
            "'self' https://identitytoolkit.googleapis.com https://securetoken.googleapis.com",
            # Google sign-in's helper checks connectivity with www.google.com/images/cleardot.gif
            "https://www.googleapis.com https://apis.google.com https://www.google.com",
            *extra_connect,
        ]
    )
    return "; ".join(
        [
            "default-src 'self'",
            "script-src 'self' https://apis.google.com https://www.gstatic.com",
            " ".join(["frame-src", YOUTUBE_FRAMES, FIREBASE_FRAMES, *extra_connect]),
            "img-src 'self' data: blob: https://image.tmdb.org https://i.ytimg.com https://lh3.googleusercontent.com",
            f"connect-src {connect}",
            "style-src 'self' 'unsafe-inline'",
            "font-src 'self' data:",
            "media-src 'self' blob:",
            "object-src 'none'",
            "base-uri 'self'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ]
    )


CSP = build_csp()
COMMON_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
NO_CSP_PATHS = ("/docs", "/redoc")  # Swagger UI loads its own scripts from a CDN


def is_api_path(path: str) -> bool:
    """True for paths the API owns (they never fall back to the page)."""
    for prefix in API_PREFIXES:
        if prefix.endswith("/"):
            if path.startswith(prefix):
                return True
        elif path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def add_security_headers(app: FastAPI, extra_connect: Sequence[str] = ()) -> None:
    """Common headers on every response; the CSP on HTML pages."""
    csp = build_csp(extra_connect) if extra_connect else CSP

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        for name, value in COMMON_HEADERS.items():
            response.headers.setdefault(name, value)
        content_type = response.headers.get("content-type", "")
        if content_type.startswith("text/html") and not request.url.path.startswith(NO_CSP_PATHS):
            response.headers.setdefault("Content-Security-Policy", csp)
        return response


def has_frontend(dist: Path) -> bool:
    """True when ``dist`` holds a built frontend."""
    return (dist / "index.html").is_file()


def methods_for(app: FastAPI, scope: Scope) -> list[str]:
    """The other methods an app route answers for this request's path (Starlette's own matching)."""
    found = []
    for method in ("DELETE", "PATCH", "POST", "PUT"):
        probe = {**scope, "method": method}
        if any(route.matches(probe)[0] == Match.FULL for route in app.router.routes):
            found.append(method)
    return found


def mount_frontend(app: FastAPI, dist: Path) -> None:
    """Serve ``dist`` with the SPA fallback (call after every API route is registered)."""
    dist = dist.resolve()
    index = dist / "index.html"
    if (dist / "assets").is_dir():
        app.mount("/assets", ImmutableStatic(directory=dist / "assets"), name="assets")

    # HEAD as well: uptime checks and link previews probe pages with HEAD
    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def spa(path: str, request: Request) -> FileResponse:
        full = f"/{path}"
        if is_api_path(full):
            # an API route asked with GET that only takes other methods: 405 with Allow, not 404
            allowed = methods_for(app, request.scope)
            if allowed:
                raise HTTPException(status_code=405, detail="Method Not Allowed", headers={"Allow": ", ".join(allowed)})
            raise HTTPException(status_code=404, detail="Not Found")
        if path:
            candidate = (dist / path).resolve()
            if candidate.is_relative_to(dist) and candidate.is_file() and candidate != index:
                return FileResponse(candidate, headers={"Cache-Control": "public, max-age=3600"})
        return FileResponse(index, media_type="text/html", headers={"Cache-Control": "no-cache"})


class ImmutableStatic(StaticFiles):
    """Static files with a one-year immutable cache (Vite puts a content hash in every name)."""

    async def get_response(self, path: str, scope):  # type: ignore[no-untyped-def]  # noqa: ANN001
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response
