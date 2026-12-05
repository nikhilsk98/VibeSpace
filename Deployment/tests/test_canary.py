"""Canary rollout: config, signals, traffic steps and automatic rollback (offline, with fakes)."""

from __future__ import annotations

import io
import json
import subprocess
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from deploy import canary
from deploy.canary import (
    Canary,
    CanaryConfig,
    CloudMonitoringMetrics,
    GcloudTraffic,
    MonitoringUnavailableError,
    NoMetrics,
    Thresholds,
    WindowStats,
    evaluate,
    load_config,
    make_http,
    p95,
)


class FakeTraffic:
    """Records every split."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.splits: list[int] = []
        self.fail_at = fail_at

    def split(self, candidate_percent: int) -> None:
        self.splits.append(candidate_percent)
        if self.fail_at is not None and candidate_percent == self.fail_at:
            raise subprocess.CalledProcessError(1, ["gcloud"])


class FakeMetrics:
    """Per-revision stats from a dict."""

    def __init__(self, stats: dict[str, WindowStats | None]) -> None:
        self.stats = stats

    def revision_stats(self, revision: str, seconds: float) -> WindowStats | None:
        return self.stats.get(revision)


class FakeClock:
    """Clock advanced by sleep()."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def prober(codes: list[int], latency: float = 50.0) -> Any:
    """Prober answering the given codes in a cycle."""
    calls: list[tuple[str, str, dict[str, str]]] = []

    def probe(method: str, url: str, body: dict[str, Any] | None, headers: dict[str, str]) -> tuple[int, float]:
        calls.append((method, url, headers))
        return codes[(len(calls) - 1) % len(codes)], latency

    probe.calls = calls  # type: ignore[attr-defined]
    return probe


def config(**overrides: Any) -> CanaryConfig:
    base: dict[str, Any] = {
        "steps": [10, 50, 100],
        "watch_seconds": 20,
        "probe_interval_seconds": 5,
        "probes": [{"method": "GET", "path": "/health"}, {"method": "POST", "path": "/recommend", "body": {"k": 1}}],
        "thresholds": Thresholds(min_requests=4),
    }
    base.update(overrides)
    return CanaryConfig(**base)


def make(cfg: CanaryConfig, codes: list[int], metrics: Any = None, latency: float = 50.0) -> tuple[Canary, FakeTraffic]:
    clock = FakeClock()
    traffic = FakeTraffic()
    return (
        Canary(
            cfg,
            "cand",
            "stable",
            "https://candidate---svc.run.app/",
            traffic,
            metrics or NoMetrics(),
            prober(codes, latency),
            clock=clock,
            sleep=clock.sleep,
        ),
        traffic,
    )


def test_repo_config_loads_and_env_overrides() -> None:
    cfg = load_config()
    assert cfg.steps == [10, 50, 100] and cfg.watch_seconds == 600 and cfg.monitoring_enabled
    assert any(p["path"] == "/recommend" for p in cfg.probes)
    env = {"CANARY_STEPS": "25,100", "CANARY_WATCH_SECONDS": "30", "CANARY_PROBE_INTERVAL_SECONDS": "1"}
    fast = load_config(env=env)
    assert fast.steps == [25, 100] and fast.watch_seconds == 30 and fast.probe_interval_seconds == 1


@pytest.mark.parametrize("steps", [[10, 50], [], [50, 10, 100], [0, 100]])
def test_bad_steps_are_rejected(steps: list[int]) -> None:
    with pytest.raises(ValueError):
        CanaryConfig(steps=steps)


def test_p95_and_error_rate() -> None:
    assert p95([]) is None and p95([5.0]) == 5.0
    assert p95([float(i) for i in range(1, 101)]) == 95.0
    assert WindowStats().error_rate == 0.0 and WindowStats(10, 1).error_rate == 0.1


def test_evaluate_absolute_and_relative_breaches() -> None:
    thr = Thresholds(min_requests=10)
    assert evaluate(WindowStats(100, 1, 200.0), WindowStats(100, 0, 180.0), thr, "m") == []
    assert "5xx rate" in evaluate(WindowStats(100, 10), None, thr, "m")[0]
    assert "stable" in evaluate(WindowStats(100, 4), WindowStats(100, 1), thr, "m")[0]
    assert evaluate(WindowStats(5, 5), None, thr, "m") == []  # too few requests to judge rates
    assert "3000 ms" in evaluate(WindowStats(100, 0, 3500.0), None, thr, "m")[0]
    assert "x stable" in evaluate(WindowStats(100, 0, 1000.0), WindowStats(100, 0, 500.0), thr, "m")[0]
    # an idle stable revision (a few fast health checks) is no latency baseline
    assert evaluate(WindowStats(300, 0, 150.0), WindowStats(5, 0, 9.5), thr, "m") == []


def test_healthy_candidate_is_promoted_step_by_step() -> None:
    run, traffic = make(config(), [200])
    result = run.run()
    assert result.status == "promoted" and traffic.splits == [10, 50, 100]
    assert [s.percent for s in result.steps] == [10, 50, 100]
    assert result.monitoring == "unavailable" and result.finished_at
    calls = run.prober.calls  # type: ignore[attr-defined]
    assert calls[0][1] == "https://candidate---svc.run.app/health"
    assert all(h["X-VibeSpace-Simulation"] == "canary" for _, _, h in calls)


def test_failing_candidate_is_rolled_back_at_first_step() -> None:
    run, traffic = make(config(), [200, 500])
    result = run.run()
    assert result.status == "rolled_back" and traffic.splits == [10, 0]
    assert result.reason.startswith("10% step: probes: 5xx rate")
    assert len(result.steps) == 1 and result.steps[0].breaches


def test_timeouts_count_as_errors() -> None:
    run, _ = make(config(), [0])
    assert run.run().status == "rolled_back"


def test_slow_candidate_is_rolled_back() -> None:
    run, _ = make(config(), [200], latency=5000.0)
    result = run.run()
    assert result.status == "rolled_back" and "p95" in result.reason


def test_monitoring_signal_rolls_back_when_probes_are_fine() -> None:
    metrics = FakeMetrics({"cand": WindowStats(200, 0, 2000.0), "stable": WindowStats(500, 0, 400.0)})
    run, traffic = make(config(), [200], metrics=metrics)
    result = run.run()
    assert result.status == "rolled_back" and "monitoring: p95" in result.reason
    assert result.monitoring == "enabled"
    assert result.steps[0].stable_metrics == {"requests": 500, "errors": 0, "p95_ms": 400.0}
    assert traffic.splits == [10, 0]


def test_cloud_monitoring_parses_time_series() -> None:
    urls: list[str] = []

    def http(url: str) -> dict[str, Any]:
        urls.append(url)
        if "request_count" in url:
            return {
                "timeSeries": [
                    {"metric": {"labels": {"response_code_class": "2xx"}}, "points": [{"value": {"int64Value": "90"}}]},
                    {"metric": {"labels": {"response_code_class": "5xx"}}, "points": [{"value": {"int64Value": "10"}}]},
                ]
            }
        return {"timeSeries": [{"points": [{"value": {"doubleValue": 812.5}}, {"value": {"doubleValue": 300.0}}]}]}

    stats = CloudMonitoringMetrics("proj", "svc", http).revision_stats("rev-1", 600)
    assert stats == WindowStats(100, 10, 812.5)
    assert "revision_name%3D%22rev-1%22" in urls[0] and "ALIGN_PERCENTILE_95" in urls[1]


def test_cloud_monitoring_degrades_when_forbidden() -> None:
    def http(url: str) -> dict[str, Any]:
        raise MonitoringUnavailableError("HTTP 403")

    source = CloudMonitoringMetrics("proj", "svc", http)
    assert source.revision_stats("rev", 60) is None and source.available is False
    assert source.revision_stats("rev", 60) is None
    assert CloudMonitoringMetrics("p", "s", lambda u: {}).revision_stats("r", 60) == WindowStats(0, 0, None)


def test_make_http_maps_errors() -> None:
    class Response(io.BytesIO):
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    seen: list[Any] = []

    def ok(request: Any, timeout: int) -> Response:
        seen.append(request)
        return Response(b'{"timeSeries": []}')

    assert make_http("tok", ok)("https://x") == {"timeSeries": []}
    assert seen[0].get_header("Authorization") == "Bearer tok"

    def forbidden(request: Any, timeout: int) -> Response:
        raise urllib.error.HTTPError("https://x", 403, "no", {}, None)  # type: ignore[arg-type]

    def offline(request: Any, timeout: int) -> Response:
        raise urllib.error.URLError("down")

    for opener in (forbidden, offline):
        with pytest.raises(MonitoringUnavailableError):
            make_http("tok", opener)("https://x")


def test_gcloud_traffic_commands() -> None:
    seen: list[list[str]] = []
    traffic = GcloudTraffic("svc", "us-east1", "proj", "cand", "stable", runner=seen.append)
    for pct in (10, 100, 0):
        traffic.split(pct)
    revisions = [argv[argv.index("--to-revisions") + 1] for argv in seen]
    assert revisions == ["cand=10,stable=90", "cand=100", "stable=100"]
    assert seen[0][:5] == ["gcloud", "run", "services", "update-traffic", "svc"]


def test_build_metrics_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(canary.build_metrics(config(monitoring_enabled=False), "p", "s", {}), NoMetrics)
    with_token = canary.build_metrics(config(), "p", "s", {"CANARY_MONITORING_TOKEN": "t"})
    assert isinstance(with_token, CloudMonitoringMetrics)

    def no_gcloud(*args: Any, **kwargs: Any) -> Any:
        raise OSError("gcloud missing")

    monkeypatch.setattr(canary.subprocess, "run", no_gcloud)
    assert isinstance(canary.build_metrics(config(), "p", "s", {}), NoMetrics)


ARGS = [
    "--service", "svc", "--region", "us-east1", "--project", "proj",
    "--candidate-revision", "cand", "--stable-revision", "stable",
    "--candidate-url", "https://candidate---svc.run.app",
]  # fmt: skip


def write_config(tmp_path: Path, enabled: bool = True) -> Path:
    path = tmp_path / "canary.yaml"
    path.write_text(
        "steps: [50, 100]\nwatch_seconds: 10\nprobe_interval_seconds: 5\n"
        "probes: [{method: GET, path: /moods}]\nthresholds: {min_requests: 2}\n"
        f"monitoring: {{enabled: {str(enabled).lower()}}}\n",
        encoding="utf-8",
    )
    return path


def fast_main(argv: list[str], traffic: FakeTraffic, codes: list[int]) -> int:
    clock = FakeClock()
    return canary.main(argv, traffic, NoMetrics(), prober(codes), clock.sleep, clock)


def test_main_promoted_and_rolled_back(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out" / "canary.json"
    cfg = write_config(tmp_path, enabled=False)
    code = fast_main([*ARGS, "--config", str(cfg), "--out", str(out)], FakeTraffic(), [200])
    assert code == canary.EXIT_PROMOTED
    saved = json.loads(out.read_text())
    assert saved["status"] == "promoted" and saved["monitoring"] == "disabled"
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "promoted"

    traffic = FakeTraffic()
    code = fast_main([*ARGS, "--config", str(write_config(tmp_path))], traffic, [500])
    assert code == canary.EXIT_ROLLED_BACK and traffic.splits == [50, 0]


def test_main_bad_config_and_gcloud_failure(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("steps: [10, 50]\n", encoding="utf-8")
    assert canary.main([*ARGS, "--config", str(bad)], FakeTraffic(), NoMetrics(), prober([200])) == canary.EXIT_FAILED
    traffic = FakeTraffic(fail_at=50)
    code = fast_main([*ARGS, "--config", str(write_config(tmp_path))], traffic, [200])
    assert code == canary.EXIT_FAILED and traffic.splits == [50, 0]


def test_http_probe_against_local_server() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200 if self.path == "/ok" else 503)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            self.send_response(200 if body == {"k": 1} and self.headers["Content-Type"] == "application/json" else 400)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert canary.http_probe("GET", base + "/ok", None, {})[0] == 200
        assert canary.http_probe("GET", base + "/bad", None, {})[0] == 503
        assert canary.http_probe("POST", base + "/ok", {"k": 1}, {})[0] == 200
    finally:
        server.shutdown()
    assert canary.http_probe("GET", "http://127.0.0.1:1/none", None, {})[0] == 0


def test_watch_stops_early_on_a_clear_breach() -> None:
    run, _ = make(config(watch_seconds=600), [500])
    result = run.run()
    assert result.status == "rolled_back"
    assert result.steps[0].probes["requests"] == 4  # min_requests reached in two rounds, not 120 rounds
