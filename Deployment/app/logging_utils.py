"""Structured JSON logs on stdout, in the shape Cloud Logging understands.

Cloud Run forwards every stdout line; a line that is a JSON object becomes ``jsonPayload`` and its
``severity`` / ``message`` / ``logging.googleapis.com/trace`` fields are used by Cloud Logging directly.
Every request writes exactly one line with ``event = "request"``; the drift monitor
(``monitoring/monitor.py``) reads these lines back.

What is logged: endpoint, status, latency, model version, request id, an input summary (language, genres,
runtime, year, overview length, flags; never the overview text or any header value), the predicted DNA for
``/predict``, and mood + filters for ``/recommend``. Simulated traffic is marked with ``simulation``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, TextIO

from app.model import language_group, normalize_language

SIMULATION_HEADER = "x-vibespace-simulation"
TRACE_HEADER = "x-cloud-trace-context"
MAX_LABEL_CHARS = 40


def severity_for(status: int) -> str:
    """Cloud Logging severity for an HTTP status."""
    if status >= 500:
        return "ERROR"
    if status >= 400:
        return "WARNING"
    return "INFO"


def trace_field(header_value: str | None, project: str | None) -> dict[str, str]:
    """``logging.googleapis.com/trace`` from Cloud Run's ``X-Cloud-Trace-Context`` header."""
    if not header_value or not project:
        return {}
    trace_id = header_value.split("/", 1)[0].strip()
    if not trace_id or not trace_id.isalnum():
        return {}
    return {"logging.googleapis.com/trace": f"projects/{project}/traces/{trace_id}"}


def simulation_label(value: str | None) -> str | None:
    """Sanitised simulation label (letters, digits, ``-`` and ``_`` only)."""
    if not value:
        return None
    clean = "".join(ch for ch in value if ch.isalnum() or ch in "-_")[:MAX_LABEL_CHARS]
    return clean or None


def input_summary(item: Any, short_overview_chars: int = 40, runtime_outlier_minutes: int = 400) -> dict[str, Any]:
    """Monitoring view of a ``/predict`` input: no free text, only the features drift is checked on."""
    overview = (item.overview or "").strip()
    language = normalize_language(item.language)
    runtime = item.runtime
    return {
        "language": language,
        "language_group": language_group(language),
        "genres": list(item.genres),
        "n_genres": len(item.genres),
        "runtime": runtime,
        "release_year": item.release_year,
        "overview_length": len(overview),
        "has_popularity": item.popularity is not None,
        "has_votes": item.vote_count is not None,
        "flags": {
            "short_overview": 0 < len(overview) < short_overview_chars,
            "missing_runtime": runtime is None,
            "runtime_outlier": runtime is not None and runtime > runtime_outlier_minutes,
            "unknown_language": language == "unknown",
        },
    }


def recommend_summary(req: Any) -> dict[str, Any]:
    """Mood and filters of a ``/recommend`` request."""
    return {
        "mood": req.mood,
        "current_mood": req.current_mood,
        "filters": {
            "languages": list(req.languages),
            "max_runtime": req.max_runtime,
            "exclude_genres": list(req.exclude_genres),
            "k": req.k,
        },
    }


class JsonLogger:
    """Writes one JSON object per line (``stream`` defaults to stdout)."""

    def __init__(self, stream: TextIO | None = None, clock: Callable[[], datetime] | None = None) -> None:
        self.stream = stream
        self.clock = clock or (lambda: datetime.now(UTC))
        self.project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT")

    def emit(self, severity: str, message: str, **fields: Any) -> dict[str, Any]:
        """Write one log line and return it as a dict."""
        record = {
            "severity": severity,
            "message": message,
            "time": self.clock().isoformat(timespec="milliseconds"),
            **{k: v for k, v in fields.items() if v is not None},
        }
        stream = self.stream or sys.stdout
        stream.write(json.dumps(record, default=str, separators=(",", ":")) + "\n")
        stream.flush()
        return record

    def request(
        self,
        *,
        endpoint: str,
        method: str,
        status: int,
        latency_ms: float,
        request_id: str,
        model_version: str | None,
        trace_header: str | None = None,
        simulation: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """The one line per request that the drift monitor reads."""
        return self.emit(
            severity_for(status),
            f"{method} {endpoint} {status}",
            event="request",
            endpoint=endpoint,
            method=method,
            status=status,
            latency_ms=round(latency_ms, 2),
            request_id=request_id,
            model_version=model_version,
            simulation=simulation_label(simulation),
            **trace_field(trace_header, self.project),
            **extra,
        )


class JsonFormatter(logging.Formatter):
    """Formatter for the standard ``logging`` module (library warnings, startup messages)."""

    def format(self, record: logging.LogRecord) -> str:
        """One JSON line with severity, message and logger name."""
        payload = {
            "severity": record.levelname if record.levelname != "WARN" else "WARNING",
            "message": record.getMessage(),
            "logger": record.name,
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
        }
        if record.exc_info:
            payload["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    """Route the root logger through :class:`JsonFormatter` on stdout."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
