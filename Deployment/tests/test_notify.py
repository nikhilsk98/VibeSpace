"""Notification titles, bodies and Slack payloads for every event (fake Slack opener, no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from monitoring import notify

STATUS = {
    "status": "deployed",
    "model_version": "v2",
    "revision": "vibespace-api-00003",
    "previous_revision": "vibespace-api-00002",
    "url": "https://vibespace-api.run.app",
    "image": "img:v2",
    "recorded_at": "2026-12-02T10:00:00+00:00",
    "smoke": {
        "checks": [
            {"check": "health", "passed": True, "detail": "HTTP 200"},
            {"check": "predict", "passed": False, "detail": "HTTP 500"},
        ]
    },
}
DECISION = {
    "decision": "drift",
    "reasons": ["PSI language_group 0.85 > 0.2", "drifted feature share 0.56 >= 0.3"],
    "model_version": "v1",
    "requests": 300,
    "window_start": "2026-12-01",
    "window_end": "2026-12-02",
    "drift": {"psi": {"language_group": 0.85, "runtime": 0.01}, "drift_share": 0.56},
    "decay": {"evaluated": True, "mae": 0.2, "new_movies": 80, "champion_val_mae": 0.154, "limit": 0.169},
}


def test_deployed_issue() -> None:
    title, body = notify.build_issue("deployed", {"status": STATUS, "run_url": "https://run/1"})
    assert title == "New model deployed: v2"
    assert "100% of the traffic" in body and "`vibespace-api-00003`" in body and "https://run/1" in body
    assert "✅ health" in body and "❌ predict" in body


def test_rolled_back_and_failed_issues() -> None:
    status = {**STATUS, "status": "rolled_back", "reason": "smoke test failed on r3; traffic stays on r2"}
    title, body = notify.build_issue("rolled_back", {"status": status})
    assert title.startswith("Deployment rolled back: smoke test failed") and "no traffic" in body
    title, _ = notify.build_issue("deploy_failed", {"status": {"model_version": "v3"}})
    assert title == "Deployment failed: see the workflow run"


def test_canary_rolled_back_issue() -> None:
    canary = {
        "status": "rolled_back",
        "monitoring": "unavailable",
        "steps": [{"percent": 10, "probes": {"requests": 40, "errors": 12}, "breaches": ["probes: 5xx rate 30.0%"]}],
    }
    status = {**STATUS, "status": "canary_rolled_back", "reason": "10% step: probes: 5xx rate 30.0%", "canary": canary}
    title, body = notify.build_issue("canary_rolled_back", {"status": status})
    assert title == "Canary rolled back: 10% step: probes: 5xx rate 30.0%"
    assert "`vibespace-api-00002` (100%)" in body and "- 10%: 12/40 probe 5xx, probes: 5xx rate 30.0%" in body
    assert notify.build_issue("canary_rolled_back", {"status": {}})[0] == "Canary rolled back: canary breach"


def test_recsys_issues() -> None:
    decision = {
        "decision": "quality_drop",
        "reasons": ["like-rate 0.200 < 0.70 x baseline 0.450"],
        "window_start": "2026-12-03",
        "baseline_start": "2026-11-26",
        "current": {
            "swipes": 400,
            "like_rate": 0.2,
            "ndcg": 0.5,
            "per_model": {"dna:none+score:none": {"swipes": 400, "like_rate": 0.2}},
        },
        "baseline": {"swipes": 2800, "like_rate": 0.45, "ndcg": 0.6},
    }
    title, body = notify.build_issue("recsys_retraining_triggered", {"decision": decision, "train_run": "run 5"})
    assert title == "Recsys retraining triggered: like-rate 0.200 < 0.70 x baseline 0.450"
    assert "| like-rate | 0.2 | 0.45 |" in body and "`dna:none+score:none`" in body and "recsys-train.yml" in body
    assert "Training run: run 5" in body
    title, body = notify.build_issue("recsys_quality_drop", {"decision": {**decision, "current": {}}})
    assert title.startswith("Recsys quality drop:") and "recsys-train.yml` was dispatched" not in body


def test_drift_and_retraining_issues() -> None:
    title, body = notify.build_issue("drift_detected", {"decision": DECISION})
    assert title.startswith("Drift/decay detected: PSI language_group")
    assert "| language_group | 0.850 |" in body and "0.56" in body and "80 newly labelled" in body
    title, body = notify.build_issue("retraining_triggered", {"decision": DECISION, "train_run": "model-train #5"})
    assert title.startswith("Retraining triggered:") and "model-train.yml" in body and "model-train #5" in body
    assert len(notify.build_issue("drift_detected", {"decision": {**DECISION, "reasons": ["x" * 300]}})[0]) <= 120


def test_unknown_event() -> None:
    with pytest.raises(ValueError, match="unknown event"):
        notify.build_issue("party", {})


def test_slack_is_noop_without_webhook() -> None:
    calls: list[Any] = []
    assert notify.send_slack({"text": "x"}, None, opener=calls.append) is False
    assert calls == []


def test_slack_posts_with_fake_opener() -> None:
    calls: list[Any] = []
    payload = notify.slack_payload("deployed", {"status": STATUS})
    assert payload["text"].startswith("*New model deployed: v2*")
    assert notify.send_slack(payload, "https://hooks.slack.test/x", opener=lambda req, timeout: calls.append(req))
    assert json.loads(calls[0].data)["text"] == payload["text"] and calls[0].get_method() == "POST"
    with pytest.raises(ValueError, match="https"):
        notify.send_slack(payload, "http://insecure", opener=calls.append)


@pytest.mark.parametrize(
    ("status", "event"),
    [
        ("deployed", "deployed"),
        ("rolled_back", "rolled_back"),
        ("canary_rolled_back", "canary_rolled_back"),
        ("failed", "deploy_failed"),
        ("skipped", None),
        ("dry_run", None),
    ],
)
def test_event_for_status(status: str, event: str | None) -> None:
    assert notify.event_for_status({"status": status}) == event


def test_cli_auto_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status_file = tmp_path / "s.json"
    status_file.write_text(json.dumps(STATUS))
    out = tmp_path / "out"
    calls: list[Any] = []
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.test/y")
    code = notify.main(
        ["--event", "auto", "--deploy-status", str(status_file), "--out", str(out), "--slack"],
        opener=lambda req, timeout: calls.append(req),
    )
    assert code == 0 and (out / "title.txt").read_text().strip() == "New model deployed: v2" and len(calls) == 1
    assert (out / "event.txt").read_text().strip() == "deployed"


def test_cli_skipped_and_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    skipped = tmp_path / "s.json"
    skipped.write_text(json.dumps({"status": "skipped"}))
    notify.main(["--event", "auto", "--deploy-status", str(skipped), "--out", str(tmp_path / "a")])
    assert (tmp_path / "a" / "event.txt").read_text().strip() == "none"
    decision = tmp_path / "d.json"
    decision.write_text(json.dumps(DECISION))
    notify.main(
        [
            "--event",
            "retraining_triggered",
            "--decision",
            str(decision),
            "--out",
            str(tmp_path / "b"),
            "--slack",
        ]
    )
    assert (tmp_path / "b" / "title.txt").read_text().startswith("Retraining triggered")
    notify.main(["--event", "auto", "--deploy-status", str(tmp_path / "missing.json"), "--out", str(tmp_path / "c")])
    assert (tmp_path / "c" / "event.txt").read_text().strip() == "none"
