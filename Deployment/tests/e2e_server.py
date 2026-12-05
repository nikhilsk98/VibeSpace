"""The real API (``/api``, ``/v2``) on in-memory fakes, serving the built frontend: the backend of the Playwright E2E
suite and of quick local UI runs without Docker.

Everything a browser sees comes from the production code paths (routes, schemas, scoring, deck, CSP, SPA serving);
only the storage is in memory (240 fixture movies with details, providers and trailers). Sign-in goes through the
Firebase Auth emulator (``FIREBASE_AUTH_EMULATOR_HOST``, project ``demo-vibespace``). Images are served locally as
SVG placeholders (``/__e2e/img/...``) so the run never calls TMDB.

    python -m tests.e2e_server [--port 8787] [--dist ../frontend/dist]
"""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.routing import APIRoute

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT = "demo-vibespace"


def placeholder_svg(path: str) -> str:
    """A poster-like SVG, its colours derived from ``path``."""
    digest = hashlib.sha256(path.encode()).hexdigest()
    hue = int(digest[:2], 16) * 360 // 256
    label = Path(path).stem[:14]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 300" preserveAspectRatio="xMidYMid slice">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="hsl({hue},55%,42%)"/>'
        f'<stop offset="1" stop-color="hsl({(hue + 40) % 360},45%,12%)"/></linearGradient></defs>'
        '<rect width="200" height="300" fill="url(#g)"/>'
        f'<text x="100" y="160" fill="rgba(255,255,255,.55)" font-family="sans-serif" font-size="16" '
        f'text-anchor="middle">{label}</text></svg>'
    )


def build_app(dist: Path, emulator: str | None) -> FastAPI:
    """The app with fakes (no network, no database)."""
    from app.api.config import load_api_settings
    from app.logging_utils import JsonLogger
    from app.main import create_app
    from app.v2.auth import FirebaseVerifier
    from tests.api.conftest import VERSIONS, build_service
    from tests.api.fakes import FakeOmdb, FakeTrailers, MemoryAppRepository
    from tests.v2.conftest import make_services, v2_test_settings

    env = {"FRONTEND_DIST": str(dist), "FIREBASE_WEB_API_KEY": "demo-api-key", "FIREBASE_PROJECT_ID": PROJECT}
    if emulator:
        env["FIREBASE_AUTH_EMULATOR_HOST"] = emulator
    settings = replace(load_api_settings(env), image_base_url="/__e2e/img")
    v2 = make_services(
        v2_test_settings(
            RATE_LIMITS_ENABLED="0",
            FIREBASE_PROJECT_ID=PROJECT,
            **({"FIREBASE_AUTH_EMULATOR_HOST": emulator} if emulator else {}),
        )
    )
    if emulator:
        v2.verifier = FirebaseVerifier(PROJECT, emulator)
    v2.versions = dict(VERSIONS)
    repo = MemoryAppRepository.for_catalog(v2.repo)  # type: ignore[arg-type]
    svc = build_service(v2, repo, settings, FakeOmdb(), FakeTrailers(), JsonLogger())
    app = create_app(v2_services=v2, v2_settings=v2.settings, api_service=svc, api_settings=settings)
    app.state.v1_enabled = False

    async def image(path: str) -> Response:
        return Response(placeholder_svg(path), media_type="image/svg+xml", headers={"Cache-Control": "max-age=3600"})

    async def reset() -> dict[str, str]:
        repo.reset()
        return {"status": "reset"}

    # before the SPA fallback (registered last by create_app)
    app.router.routes.insert(0, APIRoute("/__e2e/img/{path:path}", image, methods=["GET"], include_in_schema=False))
    app.router.routes.insert(0, APIRoute("/__e2e/reset", reset, methods=["POST"], include_in_schema=False))
    return app


def main() -> None:  # pragma: no cover - a dev server
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--dist", type=Path, default=DEPLOYMENT_DIR.parent / "frontend" / "dist")
    parser.add_argument("--emulator", default=os.environ.get("FIREBASE_AUTH_EMULATOR_HOST", "127.0.0.1:9099"))
    args = parser.parse_args()
    uvicorn.run(build_app(args.dist, args.emulator or None), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    main()
