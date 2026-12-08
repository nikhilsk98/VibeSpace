"""VibeSpace serving API (FastAPI): Movie DNA predictions, mood-based recommendations and API v2.

v1 endpoints (public): ``GET /`` (web page), ``POST /predict``, ``POST /recommend``, ``GET /health``,
``GET /model-info``, ``GET /moods``. The champion bundle, the encoder, the catalog DNA table and the mood mapping
are loaded once at startup (all baked into the image); ``VIBESPACE_V1=auto|off`` skips them.

API v2 (``/v2``, Firebase-authenticated sessions, swipes, profiles and group rooms; :mod:`app.v2.api`) starts
when ``DATABASE_URL`` is set. Every request writes one structured JSON log line; ``/v2`` errors share one shape
(:mod:`app.v2.errors`); POST ``/predict`` and ``/recommend`` are rate limited per client IP.

Run locally: ``python -m app`` (reads ``PORT``, default 8080).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio.to_thread
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from slowapi.errors import RateLimitExceeded
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import schemas
from app.api import AppService, build_app_service
from app.api.config import ApiSettings, load_api_settings
from app.api.frontend import add_security_headers, has_frontend, mount_frontend
from app.api.routes import build_api_router, build_share_router
from app.api.startup import keep_starting
from app.logging_utils import (
    SIMULATION_HEADER,
    TRACE_HEADER,
    JsonLogger,
    configure_logging,
    input_summary,
    recommend_summary,
)
from app.model import Predictor, load_bundle, load_encoder
from app.recommend import LABELS, Recommender, UnknownMoodError, load_mood_mapping
from app.recsys_wiring import RecsysWiring, read_manifest, resolve
from app.settings import Settings, load_settings
from app.v2.api import build_router
from app.v2.config import V2Settings, load_v2_settings
from app.v2.errors import CODES, ApiError, error_response, is_v2
from app.v2.ratelimit import make_limiter
from app.v2.recommend.pipeline import runtime_fallbacks
from app.v2.service import V2Services
from app.v2.tracing import instrument_engine, setup_tracing
from app.versions import model_versions

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOGGER = logging.getLogger("vibespace.api")
DNA_DIMENSIONS = list(LABELS)  # the 12 Movie DNA dimensions, in the model's target order
EXPOSED_HEADERS = ["X-Request-ID", "X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset", "Retry-After"]


@dataclass
class Services:
    """Everything loaded at startup."""

    settings: Settings
    predictor: Predictor | None = None
    recommender: Recommender | None = None
    build_info: dict[str, Any] = field(default_factory=dict)
    wiring: RecsysWiring | None = None
    startup_seconds: float | None = None
    loaded_at: str | None = None

    @property
    def ready(self) -> bool:
        """True once the model and the catalog are loaded."""
        return self.predictor is not None and self.recommender is not None

    @property
    def model_version(self) -> str:
        """Champion version (``unknown`` before startup finished)."""
        return self.predictor.version if self.predictor else "unknown"


def load_services(settings: Settings) -> Services:
    """Load champion, encoder, catalog DNA and mood mapping (startup)."""
    import torch

    started = time.perf_counter()
    torch.set_num_threads(settings.torch_threads)
    bundle = load_bundle(settings.model_dir)
    encoder = load_encoder(settings.encoder_path)
    limits = settings.limits
    predictor = Predictor(
        bundle,
        encoder,
        short_overview_chars=int(limits.get("short_overview_chars", 40)),
        runtime_outlier_minutes=int(limits.get("runtime_outlier_minutes", 400)),
    )
    predictor.embed(["warm-up"])  # first call initialises the tokenizer and the encoder threads
    catalog = pd.read_parquet(settings.catalog_file)
    mapping = load_mood_mapping(settings.mood_mapping_file, bundle.targets)
    recommender = Recommender(
        catalog,
        mapping,
        bundle.targets,
        settings.recommend,
        settings.poster_base_url,
        settings.trailer_base_url,
    )
    build_info = (
        json.loads(settings.build_info_file.read_text(encoding="utf-8")) if settings.build_info_file.is_file() else {}
    )
    return Services(
        settings=settings,
        predictor=predictor,
        recommender=recommender,
        build_info=build_info,
        wiring=resolve(settings.flags, read_manifest(settings.recsys_manifest_file), settings.assets_dir),
        startup_seconds=round(time.perf_counter() - started, 2),
        loaded_at=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    )


class FaultInjector:
    """Canary-drill fault injection, off unless ``VIBESPACE_FAULT_RATE`` is set on a TEST revision.

    After ``fault_after_requests`` non-health requests, a deterministic ``fault_rate`` share of the
    following requests answers 500, so the smoke test passes and the canary watch has to catch it.
    """

    def __init__(self) -> None:
        self.count = 0

    def should_fail(self, settings: Settings | None, path: str) -> bool:
        """True when this request should get an injected 500."""
        if settings is None or settings.fault_rate <= 0.0 or path in ("/health", "/v2/health"):
            return False
        self.count += 1
        n = self.count - settings.fault_after_requests
        if n <= 0:
            return False
        rate = settings.fault_rate
        return int(n * rate) > int((n - 1) * rate)


def v1_enabled(settings: Settings, mode: str) -> bool:
    """Whether to load the v1 model: ``on`` always, ``off`` never, ``auto`` / ``lazy`` when the bundle is present."""
    if mode in ("auto", "lazy"):
        return (settings.model_dir / "model_card.json").is_file() and (settings.catalog_file).is_file()
    return mode == "on"


async def start_v2(
    settings: Settings, v2_settings: V2Settings, log: JsonLogger, attempts: int = 5
) -> V2Services:  # pragma: no cover - real clients; covered by the integration tests and the staging smoke test
    """Build the v2 services and load the catalog snapshot (retries while Cloud SQL is still waking up)."""
    import asyncio

    from app.v2.service import build_v2_services

    services = build_v2_services(
        v2_settings,
        settings.mood_mapping_file,
        DNA_DIMENSIONS,
        log=log,
        poster_base_url=settings.poster_base_url,
        trailer_base_url=settings.trailer_base_url,
    )
    for attempt in range(1, attempts + 1):
        try:
            await services.start()
            return services
        except Exception as exc:  # noqa: BLE001 - retried, then raised
            if attempt == attempts:
                await services.close()
                raise
            LOGGER.warning("v2 startup attempt %d failed (%s); retrying", attempt, type(exc).__name__)
            await asyncio.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def private_response(request: Request, response: Response) -> None:
    """A response to a signed-in request is that user's alone: no browser, proxy or CDN (the Vercel rewrite) may keep
    it or hand it to another caller. Every /api and /v2 response also varies by Authorization, so a cached guest
    answer (moods, posters) is never served for a signed-in request or the other way round."""
    if not request.url.path.startswith(("/api/", "/v2/")):
        return
    vary = response.headers.get("Vary")
    if "authorization" not in (vary or "").lower():
        response.headers["Vary"] = f"{vary}, Authorization" if vary else "Authorization"
    if request.headers.get("authorization"):
        response.headers["Cache-Control"] = "private, no-store"


def create_app(
    settings: Settings | None = None,
    services: Services | None = None,
    log: JsonLogger | None = None,
    *,
    v2_settings: V2Settings | None = None,
    v2_services: V2Services | None = None,
    api_settings: ApiSettings | None = None,
    api_service: AppService | None = None,
) -> FastAPI:
    """Application factory; tests pass ready-made ``services`` / ``v2_services`` / ``api_service`` (fakes)."""
    log = log or JsonLogger()
    v2_settings = v2_settings or (v2_services.settings if v2_services else load_v2_settings())
    api_settings = api_settings or (api_service.settings if api_service else load_api_settings())
    limiter = make_limiter(
        v2_settings.redis_url if v2_settings.configured else None,
        v2_settings.rate_limits_enabled,
    )

    async def load_v1_later(settings_v1: Settings) -> None:
        """``VIBESPACE_V1=lazy``: load the v1 model in a worker thread while /v2 and /api already serve."""
        started = time.perf_counter()
        try:
            loaded = await asyncio.to_thread(load_services, settings_v1)
        except Exception as exc:  # noqa: BLE001 - v1 stays unavailable (503); /v2 and /api keep serving
            app.state.v1_enabled = False
            app.state.v1_lazy = False
            log.emit("ERROR", "v1 model failed to load", event="startup_v1_failed", error=f"{exc}"[:300])
            return
        app.state.services = loaded
        app.state.v1_lazy = False
        if app.state.v2 is not None:
            app.state.v2.versions["movie_dna"] = loaded.model_version
        log.emit(
            "INFO",
            "startup complete",
            event="startup",
            lazy=True,
            model_version=loaded.model_version,
            startup_seconds=loaded.startup_seconds,
            waited_seconds=round(time.perf_counter() - started, 2),
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        started_v2 = False
        api_retry: asyncio.Task[int] | None = None
        v1_task: asyncio.Task[None] | None = None
        load_v1 = app.state.services is None and app.state.v1_enabled
        lazy_v1 = load_v1 and v2_settings.v1_mode == "lazy"
        app.state.v1_lazy = False
        if load_v1 or (app.state.v2 is None and v2_settings.configured):
            configure_logging()
        current_settings: Settings | None = app.state.settings
        if load_v1:
            current_settings = current_settings or load_settings()
            app.state.settings = current_settings
            if lazy_v1 and v1_enabled(current_settings, v2_settings.v1_mode):
                app.state.v1_lazy = True  # loaded below, once /v2 and /api are up
            elif v1_enabled(current_settings, v2_settings.v1_mode):
                loaded = load_services(current_settings)
                app.state.services = loaded
                log.emit(
                    "INFO",
                    "startup complete",
                    event="startup",
                    model_version=loaded.model_version,
                    startup_seconds=loaded.startup_seconds,
                    catalog_size=len(loaded.recommender.catalog) if loaded.recommender else 0,
                    recsys=loaded.wiring.to_dict() if loaded.wiring else None,
                )
            else:
                app.state.v1_enabled = False
                log.emit("INFO", "v1 model not loaded", event="startup_v1_skipped", mode=v2_settings.v1_mode)
        if app.state.v2 is not None and not app.state.v2.started:  # services built by the caller (tests)
            await app.state.v2.start()
        if app.state.v2 is None and v2_settings.configured:  # pragma: no cover - real clients (integration tests)
            current_settings = current_settings or app.state.settings or load_settings()
            app.state.v2 = await start_v2(current_settings, v2_settings, log)
            started_v2 = True
            if app.state.tracing and app.state.v2.engine is not None:
                instrument_engine(app.state.v2.engine)
            log.emit(
                "INFO",
                "api v2 ready",
                event="startup_v2",
                environment=v2_settings.environment,
                catalog_version=app.state.v2.catalog.version,
                catalog_size=len(app.state.v2.catalog),
                plugins=app.state.v2.plugins,
            )
        if app.state.api is not None and not app.state.api.started:  # built by the caller (tests)
            await app.state.api.start()
        if app.state.api is None and started_v2:  # pragma: no cover - real clients (staging)
            current_settings = current_settings or app.state.settings or load_settings()
            cs = current_settings
            app.state.v2.versions = resolve(cs.flags, read_manifest(cs.recsys_manifest_file), cs.assets_dir).versions
            if app.state.services is not None and app.state.services.ready:
                app.state.v2.versions["movie_dna"] = app.state.services.model_version

            def api_ready(api: AppService) -> None:
                app.state.api = api
                log.emit(
                    "INFO",
                    "app api ready",
                    event="startup_api",
                    details_version=api.details.version,
                    deck_movies=sum(1 for f in api.details.facts.values() if f.eligible),
                )

            try:
                api = build_app_service(app.state.v2, api_settings, versions=app.state.v2.versions, log=log)
            except Exception as exc:  # noqa: BLE001 - wiring error: /v2 keeps serving; /api answers 503 until fixed
                log.emit(
                    "ERROR",
                    "app api failed to start",
                    event="startup_api_failed",
                    error=f"{type(exc).__name__}: {exc}"[:300],
                )
            else:
                try:
                    await api.start()
                    api_ready(api)
                except Exception as exc:  # noqa: BLE001 - /api answers 503 while the load is retried in the background
                    log.emit(
                        "ERROR",
                        "app api failed to start; retrying in the background",
                        event="startup_api_failed",
                        error=f"{type(exc).__name__}: {exc}"[:300],
                    )
                    api_retry = asyncio.create_task(keep_starting(api, api_ready, log))
        if app.state.v1_lazy and app.state.settings is not None:
            v1_task = asyncio.create_task(load_v1_later(app.state.settings))
        try:
            yield
        finally:
            if v1_task is not None and not v1_task.done():
                v1_task.cancel()
            if api_retry is not None:  # pragma: no cover - real clients
                api_retry.cancel()
            if started_v2 and app.state.v2 is not None:  # pragma: no cover - real clients
                await app.state.v2.close()

    app = FastAPI(
        title="VibeSpace API",
        version="2.0.0",
        description=(
            "Movie DNA predictions and mood-based movie recommendations (v1, public) and API v2: "
            "Firebase-authenticated swipe sessions, long-term profiles and group rooms under /v2."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.services = services
    app.state.v1_enabled = True
    app.state.v1_lazy = False
    app.state.v2_settings = v2_settings
    app.state.v2 = v2_services
    app.state.api = api_service
    app.state.api_settings = api_settings
    if v2_services is not None and v2_services.log is None:
        v2_services.log = log
    app.state.limiter = limiter
    app.state.tracing = setup_tracing(
        app,
        v2_settings.tracing,
        v2_settings.trace_sample_ratio,
        project_id=v2_settings.firebase_project_id,
    )
    if v2_settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=v2_settings.cors_allow_origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Session-ID", "X-Party-Token"],
            expose_headers=EXPOSED_HEADERS,
            allow_credentials=False,
            max_age=600,
        )

    def served_versions(movie_dna: str | None = None) -> dict[str, str | None]:
        """Model versions for /model-info (the /api layer adds the signal source when it is up)."""
        api: AppService | None = app.state.api
        if api is not None:
            return {**api.model_versions(), **({"movie_dna": movie_dna} if movie_dna else {})}
        current: Services | None = app.state.services
        base = dict(app.state.v2.versions) if app.state.v2 is not None else {}
        if current is not None and current.wiring is not None:
            base = {**current.wiring.versions, **base}
        return model_versions(base, movie_dna=movie_dna)

    def svc() -> Services:
        current: Services | None = app.state.services
        if not app.state.v1_enabled:
            raise HTTPException(status_code=503, detail="v1 endpoints are disabled in this deployment (VIBESPACE_V1)")
        if current is None or not current.ready:
            raise HTTPException(status_code=503, detail="model is still loading")
        return current

    v1_limit = limiter.limit(v2_settings.rate_limit_v1)
    fault = FaultInjector()

    def fault_settings() -> Settings | None:
        current: Services | None = app.state.services
        return current.settings if current is not None else app.state.settings

    @app.middleware("http")
    async def request_logging(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request_id = "".join(ch for ch in request_id if ch.isalnum() or ch in "-_")[:64] or uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.log_extra = {}
        started = time.perf_counter()
        response: Response
        try:
            if fault.should_fail(fault_settings(), request.url.path):
                request.state.log_extra["error"] = {"type": "injected_fault", "detail": "canary drill"}
                response = JSONResponse({"detail": "injected fault", "request_id": request_id}, status_code=500)
            else:
                response = await call_next(request)
            status = response.status_code
        except Exception as exc:  # noqa: BLE001 - every unexpected error becomes a logged 500
            status = 500
            request.state.log_extra["error"] = {"type": type(exc).__name__, "detail": str(exc)[:300]}
            if is_v2(request):
                response = error_response(request, 500, "internal", "internal error")
            else:
                response = JSONResponse({"detail": "internal error", "request_id": request_id}, status_code=500)
        current: Services | None = app.state.services
        route = request.scope.get("route")
        log.request(
            endpoint=getattr(route, "path", None) or request.url.path,  # the route template: no ids in the log
            method=request.method,
            status=status,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            request_id=request_id,
            model_version=current.model_version if current else None,
            trace_header=request.headers.get(TRACE_HEADER),
            simulation=request.headers.get(SIMULATION_HEADER),
            **request.state.log_extra,
        )
        response.headers["X-Request-ID"] = request_id
        private_response(request, response)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": [str(p) for p in e.get("loc", [])], "msg": str(e.get("msg", ""))} for e in exc.errors()]
        request.state.log_extra["error"] = {"type": "validation", "detail": errors[:5]}
        if is_v2(request):
            return error_response(request, 422, "validation_error", "invalid request", errors)
        return JSONResponse(
            {"detail": jsonable_encoder(errors), "request_id": request.state.request_id}, status_code=422
        )

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        request.state.log_extra["error"] = {"type": exc.code, "detail": exc.message[:300]}
        return error_response(request, exc.status, exc.code, exc.message, exc.details, exc.headers)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        headers = dict(exc.headers or {})
        if is_v2(request):
            code = CODES.get(exc.status_code, "error")
            return error_response(request, exc.status_code, code, str(exc.detail), headers=headers)
        if exc.status_code in (204, 304):
            return Response(status_code=exc.status_code, headers=headers)
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=headers)

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(request: Request, exc: RateLimitExceeded) -> Response:
        request.state.log_extra["error"] = {"type": "rate_limited", "detail": str(exc.detail)}
        message = f"rate limit exceeded: {exc.detail}"
        if is_v2(request):
            response: Response = error_response(request, 429, "rate_limited", message)
        else:
            response = JSONResponse({"detail": message, "request_id": request.state.request_id}, status_code=429)
        current_limit = getattr(request.state, "view_rate_limit", None)
        return await anyio.to_thread.run_sync(app.state.limiter._inject_headers, response, current_limit)  # Redis I/O

    frontend = has_frontend(api_settings.frontend_dist)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        if frontend:  # the app (frontend/dist); the v1 demo page stays at /v1
            return FileResponse(
                api_settings.frontend_dist / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"}
            )
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/v1", include_in_schema=False)
    def v1_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health", response_model=schemas.HealthResponse)
    def health() -> JSONResponse:
        """Cheap liveness: no database or Redis call (``/v2/health`` checks those)."""
        current: Services | None = app.state.services
        settings_now = current.settings if current else app.state.settings
        if settings_now is not None and settings_now.fail_health:
            return JSONResponse({"status": "failing (VIBESPACE_FAIL_HEALTH=1)"}, status_code=503)
        v2: V2Services | None = app.state.v2
        lazy = bool(getattr(app.state, "v1_lazy", False))  # v1 still loading in the background: serve the rest
        if app.state.v1_enabled and (current is None or not current.ready) and not lazy:
            return JSONResponse({"status": "loading"}, status_code=503)
        if v2 is None and v2_settings.configured:
            return JSONResponse({"status": "loading"}, status_code=503)
        if app.state.v1_enabled and current is not None and current.recommender is not None:
            return JSONResponse(
                {
                    "status": "ok",
                    "model_version": current.model_version,
                    "catalog_size": len(current.recommender.catalog),
                }
            )
        return JSONResponse(
            {
                "status": "ok",
                "model_version": "v1-loading" if lazy else "v1-disabled",
                "catalog_size": len(v2.catalog) if v2 else 0,
            }
        )

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        current = svc()
        settings_now = current.settings
        return {
            **current.predictor.bundle.summary(),
            "catalog_size": len(current.recommender.catalog),
            "mood_mapping_version": current.recommender.mapping.version,
            "encoder": "sentence-transformers/all-MiniLM-L6-v2",
            "image_build_time": settings_now.build_time,
            "image_git_commit": settings_now.git_commit,
            "build": current.build_info,
            "startup_seconds": current.startup_seconds,
            "loaded_at": current.loaded_at,
            "recsys": current.wiring.to_dict() if current.wiring else None,
            # plugins that loaded but failed on requests (their fallback served instead), since this instance started
            "runtime_fallbacks": runtime_fallbacks(),
            "model_versions": served_versions(current.model_version),
        }

    @app.get("/moods", response_model=schemas.MoodsResponse)
    def moods() -> dict[str, Any]:
        mapping = svc().recommender.mapping
        return {
            "version": mapping.version,
            "moods": [
                {
                    "id": m.id,
                    "name": m.name,
                    "emoji": m.emoji,
                    "description": m.description,
                    "examples": [str(e.get("title")) for e in m.examples],
                    "top_dimensions": m.top_dimensions(),
                }
                for m in mapping.moods.values()
            ],
            "current_moods": [{"id": c.id, "name": c.name, "limits": c.limits} for c in mapping.current_moods.values()],
        }

    @app.post("/predict", response_model=schemas.PredictResponse)
    @v1_limit
    def predict(item: schemas.MovieFeatures, request: Request, response: Response) -> dict[str, Any]:
        current = svc()
        limits = current.settings.limits
        request.state.log_extra["input"] = input_summary(
            item, int(limits.get("short_overview_chars", 40)), int(limits.get("runtime_outlier_minutes", 400))
        )
        scores = current.predictor.as_dicts(current.predictor.predict([item]))[0]
        request.state.log_extra["prediction"] = scores
        return {
            "title": item.title,
            "dna": scores,
            "model_version": current.model_version,
            "request_id": request.state.request_id,
        }

    @app.post("/recommend", response_model=schemas.RecommendResponse)
    @v1_limit
    def recommend(req: schemas.RecommendRequest, request: Request, response: Response) -> dict[str, Any]:
        current = svc()
        request.state.log_extra["recommend"] = recommend_summary(req)
        max_k = int(current.settings.recommend.get("max_k", 30))
        try:
            out = current.recommender.recommend(
                req.mood,
                current_mood=req.current_mood,
                languages=req.languages,
                max_runtime=req.max_runtime,
                exclude_genres=req.exclude_genres,
                k=min(req.k, max_k),
            )
        except UnknownMoodError as exc:
            request.state.log_extra["error"] = {"type": "unknown_mood", "detail": str(exc)}
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        request.state.log_extra["recommend"]["returned"] = len(out["results"])
        request.state.log_extra["recommend"]["candidates_after_filters"] = out["candidates_after_filters"]
        return {**out, "model_version": current.model_version, "request_id": request.state.request_id}

    app.include_router(build_router(limiter, v2_settings))
    app.include_router(build_api_router(limiter, api_settings))
    app.include_router(build_share_router(limiter, api_settings))
    emulator = api_settings.auth_emulator_host
    add_security_headers(app, [f"http://{emulator}"] if emulator else ())
    if frontend:
        mount_frontend(app, api_settings.frontend_dist)
    return app


app = create_app()
