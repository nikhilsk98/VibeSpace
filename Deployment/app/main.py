"""VibeSpace serving API (FastAPI): Movie DNA predictions and mood-based recommendations.

Endpoints: ``GET /`` (web page), ``POST /predict``, ``POST /recommend``, ``GET /health``, ``GET /model-info``,
``GET /moods``. The champion bundle, the encoder, the catalog DNA table and the mood mapping are loaded once
at startup (all baked into the image). Every request writes one structured JSON log line.

Run locally: ``python -m app`` (reads ``PORT``, default 8080).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from app import schemas
from app.logging_utils import (
    SIMULATION_HEADER,
    TRACE_HEADER,
    JsonLogger,
    configure_logging,
    input_summary,
    recommend_summary,
)
from app.model import Predictor, load_bundle, load_encoder
from app.recommend import Recommender, UnknownMoodError, load_mood_mapping
from app.recsys_wiring import RecsysWiring, read_manifest, resolve
from app.settings import Settings, load_settings

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOGGER = logging.getLogger("vibespace.api")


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

    def should_fail(self, services: Services | None, path: str) -> bool:
        """True when this request should get an injected 500."""
        if services is None or services.settings.fault_rate <= 0.0 or path == "/health":
            return False
        self.count += 1
        n = self.count - services.settings.fault_after_requests
        if n <= 0:
            return False
        rate = services.settings.fault_rate
        return int(n * rate) > int((n - 1) * rate)


def create_app(
    settings: Settings | None = None,
    services: Services | None = None,
    log: JsonLogger | None = None,
) -> FastAPI:
    """Application factory; tests pass ready-made ``services`` (fakes) and a ``log`` writing to a buffer."""
    log = log or JsonLogger()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.services is None:
            configure_logging()
            loaded = load_services(app.state.settings or load_settings())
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
        yield

    app = FastAPI(
        title="VibeSpace API",
        version="1.0.0",
        description="Movie DNA predictions and mood-based movie recommendations.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.services = services

    def svc() -> Services:
        current: Services | None = app.state.services
        if current is None or not current.ready:
            raise HTTPException(status_code=503, detail="model is still loading")
        return current

    fault = FaultInjector()

    @app.middleware("http")
    async def request_logging(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request_id = "".join(ch for ch in request_id if ch.isalnum() or ch in "-_")[:64] or uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.log_extra = {}
        started = time.perf_counter()
        response: Response
        try:
            if fault.should_fail(app.state.services, request.url.path):
                request.state.log_extra["error"] = {"type": "injected_fault", "detail": "canary drill"}
                response = JSONResponse({"detail": "injected fault", "request_id": request_id}, status_code=500)
            else:
                response = await call_next(request)
            status = response.status_code
        except Exception as exc:  # noqa: BLE001 - every unexpected error becomes a logged 500
            status = 500
            request.state.log_extra["error"] = {"type": type(exc).__name__, "detail": str(exc)[:300]}
            response = JSONResponse({"detail": "internal error", "request_id": request_id}, status_code=500)
        current: Services | None = app.state.services
        log.request(
            endpoint=request.url.path,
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
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": [str(p) for p in e.get("loc", [])], "msg": str(e.get("msg", ""))} for e in exc.errors()]
        request.state.log_extra["error"] = {"type": "validation", "detail": errors[:5]}
        return JSONResponse(
            {"detail": jsonable_encoder(errors), "request_id": request.state.request_id}, status_code=422
        )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health", response_model=schemas.HealthResponse)
    def health() -> JSONResponse:
        current: Services | None = app.state.services
        settings_now = current.settings if current else app.state.settings
        if settings_now is not None and settings_now.fail_health:
            return JSONResponse({"status": "failing (VIBESPACE_FAIL_HEALTH=1)"}, status_code=503)
        if current is None or not current.ready:
            return JSONResponse({"status": "loading"}, status_code=503)
        return JSONResponse(
            {
                "status": "ok",
                "model_version": current.model_version,
                "catalog_size": len(current.recommender.catalog),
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
    def predict(item: schemas.MovieFeatures, request: Request) -> dict[str, Any]:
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
    def recommend(req: schemas.RecommendRequest, request: Request) -> dict[str, Any]:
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

    return app


app = create_app()
