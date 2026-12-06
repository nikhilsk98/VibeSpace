"""API tests with FastAPI's TestClient: every endpoint, validation errors, request logs, health states."""

from __future__ import annotations

import io
import time

import pytest
from fastapi.testclient import TestClient

from app.logging_utils import JsonLogger
from app.main import Services, create_app, load_services
from tests.conftest import log_lines
from tests.fixtures.factory import VERSION


def test_index_page_is_self_contained(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/html")
    html = res.text
    assert "<script src" not in html and "<link" not in html  # no external scripts or stylesheets
    assert 'name="viewport"' in html and "/recommend" in html and "/moods" in html and "footer" in html


def test_health_ok(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "model_version": VERSION, "catalog_size": 150}


def test_model_info(client: TestClient) -> None:
    info = client.get("/model-info").json()
    assert info["model_version"] == VERSION
    assert info["metrics"]["val"]["mae"] == 0.15
    assert info["data_version"]["data_version_id"] == "fixture-data"
    assert info["image_build_time"] == "2026-01-01T00:00:00Z" and info["image_git_commit"] == "abc1234"
    assert info["catalog_size"] == 150 and info["mood_mapping_version"] == "v1"
    assert info["build"]["parity"]["passed"] is True
    versions = info["model_versions"]
    assert set(versions) == {"movie_dna", "two_tower", "ranker", "catalog_dna", "signals"}
    assert versions["movie_dna"] == VERSION


def test_moods(client: TestClient) -> None:
    data = client.get("/moods").json()
    assert {m["id"] for m in data["moods"]} == {"beast_mode", "cozy"}
    assert {c["id"] for c in data["current_moods"]} == {"anxious", "restless", "happy"}
    assert data["moods"][0]["top_dimensions"][0] == "energy"


def test_predict(client: TestClient, movie: dict, log_buffer: io.StringIO) -> None:
    res = client.post("/predict", json=movie, headers={"X-Request-ID": "req-1"})
    assert res.status_code == 200
    body = res.json()
    assert body["model_version"] == VERSION and body["request_id"] == "req-1" and body["title"] == "Test Movie"
    assert len(body["dna"]) == 12 and all(0 <= v <= 1 for v in body["dna"].values())
    assert res.headers["X-Request-ID"] == "req-1"
    line = log_lines(log_buffer)[-1]
    assert line["event"] == "request" and line["endpoint"] == "/predict" and line["status"] == 200
    assert line["input"]["genres"] == ["action", "thriller"] and line["input"]["overview_length"] > 40
    assert line["prediction"] == body["dna"] and "overview" not in line["input"]


def test_predict_validation_error_is_logged(client: TestClient, log_buffer: io.StringIO) -> None:
    res = client.post("/predict", json={"overview": "", "genres": ["nope"]})
    assert res.status_code == 422
    body = res.json()
    assert body["request_id"] and len(body["detail"]) == 2
    line = log_lines(log_buffer)[-1]
    assert line["severity"] == "WARNING" and line["error"]["type"] == "validation"


def test_recommend(client: TestClient, log_buffer: io.StringIO) -> None:
    res = client.post(
        "/recommend",
        json={"mood": "beast_mode", "current_mood": "anxious", "k": 4},
        headers={"X-VibeSpace-Simulation": "normal"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["mood"] == "beast_mode" and body["current_mood"] == "anxious" and len(body["results"]) == 4
    line = log_lines(log_buffer)[-1]
    assert line["recommend"]["mood"] == "beast_mode" and line["recommend"]["returned"] == 4
    assert line["simulation"] == "normal"


def test_recommend_unknown_mood(client: TestClient, log_buffer: io.StringIO) -> None:
    res = client.post("/recommend", json={"mood": "sleepy"})
    assert res.status_code == 422 and "unknown mood" in res.json()["detail"]
    assert log_lines(log_buffer)[-1]["error"]["type"] == "unknown_mood"


def test_unexpected_error_returns_logged_500(services: Services, log_buffer: io.StringIO, movie: dict) -> None:
    def boom(_items):  # noqa: ANN001, ANN202
        raise RuntimeError("encoder exploded")

    services.predictor.predict = boom
    app = create_app(services=services, log=JsonLogger(stream=log_buffer))
    with TestClient(app, raise_server_exceptions=False) as client:
        res = client.post("/predict", json=movie)
    assert res.status_code == 500 and res.json()["request_id"]
    line = log_lines(log_buffer)[-1]
    assert line["severity"] == "ERROR" and line["error"]["type"] == "RuntimeError"


def test_health_fails_on_purpose(services: Services, log_buffer: io.StringIO) -> None:
    services.settings.fail_health = True
    with TestClient(create_app(services=services, log=JsonLogger(stream=log_buffer))) as client:
        assert client.get("/health").status_code == 503


def test_not_ready_answers_503(settings, log_buffer: io.StringIO) -> None:  # noqa: ANN001
    services = Services(settings=settings)
    with TestClient(create_app(services=services, log=JsonLogger(stream=log_buffer))) as client:
        assert client.get("/health").json()["status"] == "loading"
        assert client.get("/model-info").status_code == 503
        assert client.post("/predict", json={"overview": "x"}).status_code == 503


def test_request_id_is_sanitised(client: TestClient) -> None:
    res = client.get("/health", headers={"X-Request-ID": "bad id<script>"})
    assert res.headers["X-Request-ID"] == "badidscript"


def test_startup_loads_everything(settings, monkeypatch: pytest.MonkeyPatch, log_buffer: io.StringIO) -> None:  # noqa: ANN001
    from tests.fixtures.factory import FakeEncoder

    monkeypatch.setattr("app.main.load_encoder", lambda _path: FakeEncoder())
    loaded = load_services(settings)
    assert loaded.ready and loaded.model_version == VERSION and loaded.build_info["parity"]["passed"]

    monkeypatch.setattr("app.main.load_settings", lambda: settings)
    monkeypatch.setattr("app.main.configure_logging", lambda: None)
    with TestClient(create_app(log=JsonLogger(stream=log_buffer))) as client:
        assert client.get("/health").status_code == 200
    assert any(line.get("event") == "startup" for line in log_lines(log_buffer))


def test_fault_injection_is_off_by_default(client: TestClient) -> None:
    assert all(client.get("/moods").status_code == 200 for _ in range(5))


def test_fault_injection_fails_after_warmup(services: Services, log_buffer: io.StringIO) -> None:
    services.settings.fault_rate = 0.5
    services.settings.fault_after_requests = 2
    with TestClient(create_app(services=services, log=JsonLogger(stream=log_buffer))) as client:
        codes = [client.get("/moods").status_code for _ in range(6)]
        assert client.get("/health").status_code == 200
    assert codes == [200, 200, 200, 500, 200, 500]
    errors = [line for line in log_lines(log_buffer) if line.get("error", {}).get("type") == "injected_fault"]
    assert len(errors) == 2


def test_lazy_v1_serves_first_and_loads_in_the_background(
    settings,
    monkeypatch: pytest.MonkeyPatch,
    log_buffer: io.StringIO,  # noqa: ANN001
) -> None:
    """VIBESPACE_V1=lazy: /health is ok at once (v1-loading), v1 routes answer 503 until the model is loaded."""
    import threading

    from app.v2.config import load_v2_settings
    from tests.fixtures.factory import FakeEncoder

    gate = threading.Event()
    real = load_services

    def slow_load(s):  # noqa: ANN001, ANN202
        gate.wait(10)
        return real(s)

    monkeypatch.setattr("app.main.load_encoder", lambda _path: FakeEncoder())
    monkeypatch.setattr("app.main.load_services", slow_load)
    monkeypatch.setattr("app.main.load_settings", lambda: settings)
    monkeypatch.setattr("app.main.configure_logging", lambda: None)
    v2_settings = load_v2_settings({"VIBESPACE_V1": "lazy"})
    with TestClient(create_app(log=JsonLogger(stream=log_buffer), v2_settings=v2_settings)) as client:
        assert client.get("/health").json() == {"status": "ok", "model_version": "v1-loading", "catalog_size": 0}
        assert client.get("/model-info").status_code == 503
        gate.set()
        for _ in range(100):
            if client.get("/health").json()["model_version"] == VERSION:
                break
            time.sleep(0.05)
        assert client.get("/model-info").json()["model_versions"]["movie_dna"] == VERSION
    startup = [line for line in log_lines(log_buffer) if line.get("event") == "startup"]
    assert startup and startup[-1]["lazy"] is True


def test_lazy_v1_failure_keeps_the_rest_serving(
    settings,
    monkeypatch: pytest.MonkeyPatch,
    log_buffer: io.StringIO,  # noqa: ANN001
) -> None:
    from app.v2.config import load_v2_settings

    def broken(_s):  # noqa: ANN001, ANN202
        raise RuntimeError("bundle unreadable")

    monkeypatch.setattr("app.main.load_services", broken)
    monkeypatch.setattr("app.main.load_settings", lambda: settings)
    monkeypatch.setattr("app.main.configure_logging", lambda: None)
    v2_settings = load_v2_settings({"VIBESPACE_V1": "lazy"})
    with TestClient(create_app(log=JsonLogger(stream=log_buffer), v2_settings=v2_settings)) as client:
        for _ in range(100):
            if client.get("/health").json()["model_version"] == "v1-disabled":
                break
            time.sleep(0.05)
        assert client.get("/health").status_code == 200 and client.get("/model-info").status_code == 503
    assert any(line.get("event") == "startup_v1_failed" for line in log_lines(log_buffer))
