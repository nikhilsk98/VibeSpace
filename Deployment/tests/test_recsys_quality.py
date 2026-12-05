"""Recommender quality monitor: like-rate, online NDCG, feature drift and the decision (offline)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from monitoring import recsys_quality as rq

NOW = datetime(2026, 12, 4, tzinfo=UTC)


def cfg(**overrides: Any) -> dict[str, Any]:
    base = rq.load_config()
    base.update(overrides)
    return base


def test_ndcg_and_like_rate() -> None:
    assert rq.ndcg_at_k([0, 0, 0], 10) is None
    assert rq.ndcg_at_k([2, 1, 0], 10) == pytest.approx(1.0)
    assert rq.ndcg_at_k([0, 1, 2], 10) < 0.7
    assert rq.like_rate(pd.DataFrame()) is None


def test_healthy_traffic_is_ok(tmp_path: Path) -> None:
    frame = rq.to_frame(rq.synthetic_events(NOW), [])
    result = rq.evaluate(frame, NOW, cfg())
    assert result["decision"] == "ok" and not result["reasons"]
    assert result["current"]["swipes"] == 400 and result["baseline"]["swipes"] == 2800
    assert set(result["current"]["per_mood"]) == {"cozy", "feel_good", "mind_bending"}
    assert list(result["current"]["per_model"]) == ["dna:none+score:none"]
    assert result["drift"]["evaluated"] and set(result["drift"]["psi"]) == {"retrieval_score", "dna_distance"}


def test_like_rate_drop_is_a_quality_drop() -> None:
    frame = rq.to_frame(rq.synthetic_events(NOW, current_like_rate=0.2), [])
    result = rq.evaluate(frame, NOW, cfg())
    assert result["decision"] == "quality_drop" and result["reasons"][0].startswith("like-rate")


def test_feature_shift_is_drift() -> None:
    events = rq.synthetic_events(NOW)
    for e in events:
        if datetime.fromisoformat(e["time"]) >= NOW - timedelta(days=1):
            e["features"]["retrieval_score"] += 0.5
    result = rq.evaluate(rq.to_frame(events, []), NOW, cfg(), evidently=lambda *a: {"drift_share": 0.5})
    assert result["decision"] == "drift"
    assert any("PSI retrieval_score" in r for r in result["reasons"])
    assert any("drifted ranker-feature share" in r for r in result["reasons"])


def test_evidently_missing_and_few_features() -> None:
    def no_evidently(*args: Any) -> dict[str, Any]:
        raise ImportError("evidently")

    frame = rq.to_frame(rq.synthetic_events(NOW), [])
    assert rq.evaluate(frame, NOW, cfg(), evidently=no_evidently)["drift"]["drift_share"] is None
    small = rq.to_frame(rq.synthetic_events(NOW, per_day=20), [])
    result = rq.evaluate(small, NOW, cfg())
    assert result["decision"] == "insufficient_data" and result["drift"]["evaluated"] is False


def test_ndcg_drop_and_empty_input() -> None:
    events = rq.synthetic_events(NOW)
    for e in events:  # current window: likes only at the bottom of the deck
        if datetime.fromisoformat(e["time"]) >= NOW - timedelta(days=1):
            e["action"] = "like" if e["position"] >= 5 else "skip"
    result = rq.evaluate(rq.to_frame(events, []), NOW, cfg(quality={"like_rate_drop": 0.9, "ndcg_drop": 0.15}))
    assert result["decision"] == "quality_drop" and "NDCG" in result["reasons"][0]
    empty = rq.evaluate(rq.to_frame([], []), NOW, cfg())
    assert empty["decision"] == "insufficient_data" and empty["current"]["like_rate"] is None


def test_to_frame_filters() -> None:
    events = [
        {"event": "swipe", "time": "2026-12-03T10:00:00", "action": "like", "session_id": "s"},
        {"event": "swipe", "time": "2026-12-03T10:00:00Z", "action": "nope"},
        {"event": "request", "time": "2026-12-03T10:00:00Z", "action": "like"},
        {"event": "swipe", "time": "2026-12-03T10:00:00Z", "action": "skip", "simulation": "canary"},
        {"event": "swipe", "action": "skip"},
    ]
    frame = rq.to_frame(events, ["canary"])
    assert len(frame) == 1 and str(frame["time"].iloc[0].tz) == "UTC" and frame["mood"].iloc[0] == "unknown"


def test_part4_swipe_events() -> None:
    """API v2 swipe lines (app/v2/service.py): no session id or model versions, replays counted once."""
    line = {"severity": "INFO", "message": "swipe", "event": "swipe", "kind": "solo", "movie_id": 7, "mood": "cozy"}
    events = [
        {**line, "time": "2026-12-03T10:00:00Z", "action": "love", "position": 1, "replayed": False},
        {**line, "time": "2026-12-03T10:00:01Z", "action": "love", "position": 1, "replayed": True},
        {**line, "time": "2026-12-03T10:00:02Z", "action": "skip", "kind": "room"},
    ]
    frame = rq.to_frame(events, [])
    assert len(frame) == 2 and rq.like_rate(frame) == 0.5
    assert rq.online_ndcg(frame, 10) is None  # no session ids: NDCG is not computed, like-rate still is
    assert set(rq.breakdown(frame, "model")) == {"?:none+?:none"}


def test_cli_with_events_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "swipes.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in rq.synthetic_events(NOW, current_like_rate=0.2)) + "\n\n")
    assert rq.main(["--events", str(path), "--now", "2026-12-04T00:00:00Z", "--out", str(tmp_path / "out")]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "quality_drop"
    saved = json.loads((tmp_path / "out" / "recsys_decision.json").read_text())
    assert saved["decision"] == "quality_drop" and saved["current"]["per_mood"]


def test_cli_reads_cloud_logging(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[list[str]] = []

    class Result:
        returncode, stderr = 0, ""
        stdout = json.dumps([{"jsonPayload": e, "timestamp": e["time"]} for e in rq.synthetic_events(NOW, per_day=10)])

    def runner(command: list[str], **kwargs: Any) -> Result:
        calls.append(command)
        return Result()

    assert rq.main(["--now", "2026-12-04T00:00:00Z", "--out", str(tmp_path), "--project", "p"], runner=runner) == 0
    assert 'jsonPayload.event="swipe"' in calls[0][3] and calls[0][-1] == "--project=p"
    assert json.loads(capsys.readouterr().out)["decision"] == "insufficient_data"

    class Failed:
        returncode, stderr, stdout = 1, "permission denied", ""

    with pytest.raises(RuntimeError, match="permission denied"):
        rq.fetch_events("svc", NOW, 10, runner=lambda *a, **k: Failed())
