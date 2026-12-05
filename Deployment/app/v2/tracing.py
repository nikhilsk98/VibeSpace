"""OpenTelemetry tracing: FastAPI, SQLAlchemy and Redis spans to Cloud Trace (``TRACING=cloud_trace``).

Cloud Run's ``X-Cloud-Trace-Context`` header is honoured (GCP propagator), so API spans join the request trace that
Cloud Run starts, and the structured request log already carries the same trace id. ``TRACING=console`` prints
spans (local debugging); ``off`` (default, tests) installs nothing. The runtime service account needs
``roles/cloudtrace.agent`` (granted by Terraform).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI

LOGGER = logging.getLogger("vibespace.v2.tracing")


def setup_tracing(
    app: FastAPI,
    exporter: str,
    sample_ratio: float,
    *,
    project_id: str | None = None,
    service_name: str = "vibespace-api",
) -> bool:
    """Install the tracer provider and instrumentations; returns True when tracing is on."""
    if exporter == "off":
        return False
    from opentelemetry import trace
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.redis import RedisInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SpanExporter
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

    span_exporter: SpanExporter
    if exporter == "cloud_trace":  # pragma: no cover - needs Google credentials
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
        from opentelemetry.propagate import set_global_textmap
        from opentelemetry.propagators.cloud_trace_propagator import CloudTraceFormatPropagator

        span_exporter = CloudTraceSpanExporter(project_id=project_id)
        set_global_textmap(CloudTraceFormatPropagator())
    else:
        span_exporter = ConsoleSpanExporter()
    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name}),
        sampler=ParentBased(TraceIdRatioBased(sample_ratio)),
    )
    provider.add_span_processor(BatchSpanProcessor(span_exporter))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider, excluded_urls="health,v2/health")
    RedisInstrumentor().instrument(tracer_provider=provider)
    LOGGER.info("tracing on: exporter=%s sample_ratio=%s", exporter, sample_ratio)
    return True


def instrument_engine(engine: Any) -> None:
    """Database spans for an async SQLAlchemy engine (call after :func:`setup_tracing` returned True)."""
    from opentelemetry import trace
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

    SQLAlchemyInstrumentor().instrument(engine=engine.sync_engine, tracer_provider=trace.get_tracer_provider())
