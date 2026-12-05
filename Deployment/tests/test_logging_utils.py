"""Structured request logs: fields, severity, trace, simulation label, no secrets / free text."""

from __future__ import annotations

import io
import json
import logging
from datetime import UTC, datetime

import pytest

from app.logging_utils import (
    JsonFormatter,
    JsonLogger,
    configure_logging,
    input_summary,
    recommend_summary,
    severity_for,
    simulation_label,
    trace_field,
)
from app.schemas import MovieFeatures, RecommendRequest


def test_severity_mapping() -> None:
    assert severity_for(200) == "INFO" and severity_for(422) == "WARNING" and severity_for(503) == "ERROR"


def test_trace_field() -> None:
    assert trace_field("abc123/1;o=1", "proj") == {"logging.googleapis.com/trace": "projects/proj/traces/abc123"}
    assert trace_field(None, "proj") == {} and trace_field("abc", None) == {} and trace_field("a b/1", "p") == {}


def test_simulation_label_is_sanitised() -> None:
    assert simulation_label("skewed-1") == "skewed-1"
    assert simulation_label("<x>") == "x"
    assert simulation_label("") is None and simulation_label("!!") is None
    assert len(simulation_label("a" * 100)) == 40


def test_request_line_has_monitoring_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    buf = io.StringIO()
    log = JsonLogger(stream=buf, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    log.request(
        endpoint="/predict",
        method="POST",
        status=200,
        latency_ms=12.3456,
        request_id="r1",
        model_version="v1",
        trace_header="t1/2",
        simulation="normal",
        input={"language": "en"},
    )
    line = json.loads(buf.getvalue())
    assert line["severity"] == "INFO" and line["event"] == "request" and line["latency_ms"] == 12.35
    assert line["model_version"] == "v1" and line["request_id"] == "r1" and line["simulation"] == "normal"
    assert line["logging.googleapis.com/trace"] == "projects/proj/traces/t1"
    assert line["time"].startswith("2026-01-01T00:00:00")


def test_none_fields_are_dropped() -> None:
    buf = io.StringIO()
    JsonLogger(stream=buf).emit("INFO", "hello", a=None, b=1)
    line = json.loads(buf.getvalue())
    assert line["b"] == 1 and "a" not in line


def test_input_summary_has_no_free_text() -> None:
    item = MovieFeatures(title="Secret title", overview="Tiny.", genres=["drama"], runtime=450, language="hi")
    summary = input_summary(item)
    assert summary["language_group"] == "hindi" and summary["overview_length"] == 5
    assert summary["flags"] == {
        "short_overview": True,
        "missing_runtime": False,
        "runtime_outlier": True,
        "unknown_language": False,
    }
    text = json.dumps(summary)
    assert "Tiny" not in text and "Secret" not in text


def test_recommend_summary() -> None:
    req = RecommendRequest(mood="cozy", languages=["en"], k=3)
    assert recommend_summary(req) == {
        "mood": "cozy",
        "current_mood": None,
        "filters": {"languages": ["en"], "max_runtime": None, "exclude_genres": [], "k": 3},
    }


def test_json_formatter_and_configure(capsys: pytest.CaptureFixture[str]) -> None:
    record = logging.LogRecord("lib", logging.WARNING, __file__, 1, "careful %s", ("now",), None)
    payload = json.loads(JsonFormatter().format(record))
    assert payload["severity"] == "WARNING" and payload["message"] == "careful now"
    try:
        raise ValueError("x")
    except ValueError:
        import sys

        record = logging.LogRecord("lib", logging.ERROR, __file__, 1, "failed", (), sys.exc_info())
    assert json.loads(JsonFormatter().format(record))["error_type"] == "ValueError"
    configure_logging()
    logging.getLogger("x").info("hello")
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["message"] == "hello"
