"""Deploy helpers: champion-changed check, Cloud Run JSON parsing, smoke-test judging, status recording."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deploy import helpers

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"
SERVICE = {
    "status": {
        "url": "https://vibespace-api-abc.a.run.app",
        "latestReadyRevisionName": "vibespace-api-00003-new",
        "traffic": [
            {"revisionName": "vibespace-api-00002-old", "percent": 100},
            {
                "revisionName": "vibespace-api-00003-new",
                "percent": 0,
                "tag": "candidate",
                "url": "https://candidate---vibespace-api-abc.a.run.app",
            },
        ],
    }
}


@pytest.mark.parametrize(
    ("champion", "deployed", "expected"),
    [
        ("v2", "v1", True),
        ("v1", "v1", False),
        ("v1", "", True),
        ("v1", None, True),
        ("v1", "unknown", True),
        (" v1 ", "v1", False),
    ],
)
def test_champion_changed(champion: str, deployed: str | None, expected: bool) -> None:
    assert helpers.champion_changed(champion, deployed) is expected


def test_model_version_parsing() -> None:
    assert helpers.model_version('{"model_version": "v7"}') == "v7"
    assert helpers.model_version("<html>error</html>") == ""
    assert helpers.model_version("[]") == ""


def test_tag_and_serving_revision() -> None:
    assert helpers.tag_info(SERVICE, "candidate") == (
        "vibespace-api-00003-new",
        "https://candidate---vibespace-api-abc.a.run.app",
    )
    assert helpers.tag_info(SERVICE, "missing") == ("", "")
    assert helpers.serving_revision(SERVICE) == "vibespace-api-00002-old"
    latest = {"status": {"latestReadyRevisionName": "r9", "traffic": [{"latestRevision": True, "percent": 100}]}}
    assert helpers.serving_revision(latest) == "r9"
    assert helpers.serving_revision({}) == ""


def _write_responses(folder: Path, version: str = "v1", health: int = 200, dna_value: float = 0.5) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    bodies = {
        "health": (health, {"status": "ok" if health == 200 else "failing"}),
        "model-info": (200, {"model_version": version}),
        "predict": (200, {"dna": dict.fromkeys(helpers.DNA_DIMENSIONS, dna_value)}),
        "recommend": (200, {"results": [{"title": "A"}, {"title": "B"}]}),
        "moods": (200, {"moods": [{"id": "cozy"}]}),
    }
    for name, (code, body) in bodies.items():
        (folder / f"{name}.code").write_text(str(code))
        (folder / f"{name}.body").write_text(json.dumps(body))
    (folder / "index.code").write_text("200")
    (folder / "index.body").write_text("<html><title>VibeSpace</title></html>")
    (folder / "latency.json").write_text('{"health": 40, "predict": 90}')
    return folder


def test_smoke_check_passes(tmp_path: Path) -> None:
    result = helpers.smoke_check(_write_responses(tmp_path / "ok"), "v1")
    assert result["passed"] and len(result["checks"]) == 6 and result["latency_ms"]["predict"] == 90


@pytest.mark.parametrize(
    ("kwargs", "failing"),
    [({"version": "v0"}, "model-info"), ({"health": 503}, "health"), ({"dna_value": 1.5}, "predict")],
)
def test_smoke_check_failures(tmp_path: Path, kwargs: dict, failing: str) -> None:
    result = helpers.smoke_check(_write_responses(tmp_path / "bad", **kwargs), "v1")
    assert not result["passed"]
    assert [c["check"] for c in result["checks"] if not c["passed"]] == [failing]


def test_smoke_check_judges_the_app_api_when_called(tmp_path: Path) -> None:
    folder = _write_responses(tmp_path / "app")
    (folder / "api-health.code").write_text("200")
    (folder / "api-health.body").write_text(json.dumps({"status": "ok", "deck_movies": 40000}))
    (folder / "api-deck.code").write_text("200")
    (folder / "api-deck.body").write_text(json.dumps({"cards": [{"match_percent": 90}] * 5}))
    result = helpers.smoke_check(folder, "v1")
    assert result["passed"] and len(result["checks"]) == 8
    (folder / "api-health.body").write_text(json.dumps({"status": "degraded", "deck_movies": 0}))
    (folder / "api-deck.code").write_text("503")
    failed = [c["check"] for c in helpers.smoke_check(folder, "v1")["checks"] if not c["passed"]]
    assert failed == ["app health", "app deck"]


def test_smoke_check_missing_files(tmp_path: Path) -> None:
    result = helpers.smoke_check(tmp_path, "v1")
    assert not result["passed"] and all(not c["passed"] for c in result["checks"])


def test_record_and_summary(tmp_path: Path) -> None:
    smoke = tmp_path / "smoke.json"
    smoke.write_text(json.dumps(helpers.smoke_check(_write_responses(tmp_path / "r"), "v1")))
    status_file = tmp_path / "status" / "last_deploy.json"
    code = helpers.main(
        [
            "record",
            "--file",
            str(status_file),
            "--status",
            "deployed",
            "--version",
            "v1",
            "--revision",
            "r2",
            "--url",
            "https://x",
            "--smoke",
            str(smoke),
        ]
    )
    assert code == 0
    status = json.loads(status_file.read_text())
    assert status["status"] == "deployed" and status["model_version"] == "v1" and status["recorded_at"]
    assert status["smoke"]["passed"] is True
    text = helpers.summary_markdown(status)
    assert "deployed" in text and "| health | pass |" in text and "Latency" in text
    assert "stopped before" in helpers.summary_markdown({})
    helpers.main(["record", "--file", str(status_file), "--status", "rolled_back", "--smoke", "inline text"])
    assert json.loads(status_file.read_text())["smoke"] == "inline text"


def test_canary_record_and_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    canary = tmp_path / "canary.json"
    canary.write_text(
        json.dumps(
            {
                "status": "rolled_back",
                "monitoring": "enabled",
                "steps": [
                    {"percent": 10, "probes": {"requests": 40, "errors": 0, "p95_ms": 120.4}, "breaches": []},
                    {"percent": 50, "probes": {"requests": 40, "errors": 9, "p95_ms": None}, "breaches": ["5xx"]},
                ],
            }
        )
    )
    status_file = tmp_path / "last_deploy.json"
    args = ["record", "--file", str(status_file), "--status", "canary_rolled_back", "--canary", str(canary)]
    assert helpers.main(args) == 0
    assert "canary" not in json.loads(capsys.readouterr().out)
    text = helpers.summary_markdown(json.loads(status_file.read_text()))
    assert "↩️ canary_rolled_back" in text and "### Canary (rolled_back, Cloud Monitoring enabled)" in text
    assert "| 10% | 40 | 0 | 120 | none |" in text and "| 50% | 40 | 9 |  | 5xx |" in text


def test_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    assert helpers.main(["champion-changed", "--champion", "v2", "--deployed", "v1"]) == 0
    assert capsys.readouterr().out.strip() == "true"
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(SERVICE)))
    helpers.main(["tag-info", "--tag", "candidate"])
    assert capsys.readouterr().out.split()[0] == "vibespace-api-00003-new"
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    helpers.main(["serving-revision"])
    assert capsys.readouterr().out.strip() == ""
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"model_version": "v3"}'))
    helpers.main(["model-version"])
    assert capsys.readouterr().out.strip() == "v3"
    folder = _write_responses(tmp_path / "cli", version="v9")
    assert helpers.main(["smoke-check", "--dir", str(folder), "--expect-version", "v1"]) == 1
    helpers.main(["summary", "--file", str(tmp_path / "none.json")])
    assert "stopped before" in capsys.readouterr().out


def test_smoke_test_script_against_fake_files() -> None:
    """smoke_test.sh needs a URL and a version (argument checks run without network)."""
    result = subprocess.run(["bash", str(DEPLOY_DIR / "smoke_test.sh")], capture_output=True, text=True)
    assert result.returncode != 0 and "usage" in result.stderr


def test_deploy_script_rejects_unknown_option() -> None:
    result = subprocess.run(["bash", str(DEPLOY_DIR / "deploy.sh"), "--nope"], capture_output=True, text=True)
    assert result.returncode == 2 and "unknown option" in result.stderr


def test_production_concurrency_matches_staging() -> None:
    """One page load of the app sends a burst of parallel requests: production takes as many per instance as staging.

    At concurrency 10, two visitors could already start a second instance and wait for its cold start (Part 5b).
    """
    script = (DEPLOY_DIR / "deploy.sh").read_text()
    staging = (DEPLOY_DIR.parents[1] / "infra" / "terraform" / "run_staging.tf").read_text()
    production = int(re.search(r"--concurrency (\d+)", script).group(1))  # type: ignore[union-attr]
    staged = int(re.search(r"max_instance_request_concurrency = (\d+)", staging).group(1))  # type: ignore[union-attr]
    assert production == staged >= 40
    assert "--min-instances 0 --max-instances 2" in script  # scales to zero: no cost when idle


def test_demo_mode_dry_run_and_bad_arguments() -> None:
    script = str(DEPLOY_DIR / "demo_mode.sh")
    on = subprocess.run(["bash", script, "on", "--dry-run"], capture_output=True, text=True)
    assert on.returncode == 0 and "--min-instances 1" in on.stdout and "vibespace-api " in on.stdout
    off = subprocess.run(
        ["bash", script, "off", "--service", "vibespace-api-staging", "--dry-run"], capture_output=True, text=True
    )
    assert off.returncode == 0 and "vibespace-api-staging" in off.stdout and "--min-instances 0" in off.stdout
    assert subprocess.run(["bash", script], capture_output=True, text=True).returncode == 2
    assert subprocess.run(["bash", script, "on", "--nope"], capture_output=True, text=True).returncode == 2


def test_smoke_waits_while_a_lazy_v1_model_loads(tmp_path: Path) -> None:
    """Regression: with VIBESPACE_V1=lazy, /health is 200 "v1-loading" first; the smoke test must wait for v1."""
    import http.server
    import threading

    calls = {"health": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, body: str) -> None:
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                calls["health"] += 1
                version = "v1-loading" if calls["health"] < 3 else "v7"
                self._send(f'{{"status": "ok", "model_version": "{version}", "catalog_size": 1}}')
            else:
                self._send("{}")

        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._send("{}")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        env = {**os.environ, "SMOKE_HEALTH_INTERVAL": "0.1", "SMOKE_HEALTH_TIMEOUT": "20", "PYTHON": sys.executable}
        subprocess.run(
            [
                "bash",
                str(DEPLOY_DIR / "smoke_test.sh"),
                f"http://127.0.0.1:{server.server_port}",
                "v7",
                str(tmp_path / "r.json"),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
    finally:
        server.shutdown()
    assert calls["health"] == 3  # two "v1-loading" answers, then the loaded model
