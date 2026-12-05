"""Tests for scripts.run_log and the run log written by the task layer."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from scripts import run_log, tasks
from scripts.exceptions import PipelineError


def test_safe_run_id():
    assert run_log.safe_run_id("manual__2024-01-01T00:00:00+00:00") == "manual__2024-01-01T00_00_00_00_00"
    assert run_log.safe_run_id(None) == "manual"


def test_record_step_merges_steps(tmp_path):
    t = datetime(2026, 1, 1, tzinfo=UTC)
    run_log.record_step(tmp_path, "r/1", "a", started_at=t, duration_seconds=1.23456, status="success",
                        details={"n": 1})
    path = run_log.record_step(tmp_path, "r/1", "b", started_at=t, duration_seconds=2, status="failed")
    assert path == tmp_path / "runs" / "r_1.json"
    log = run_log.read_run_log(tmp_path, "r/1")
    assert log["run_id"] == "r/1" and set(log["steps"]) == {"a", "b"}
    assert log["steps"]["a"] == {"started_at": "2026-01-01T00:00:00+00:00", "duration_seconds": 1.235,
                                 "status": "success", "details": {"n": 1}}
    assert run_log.read_run_log(tmp_path, "missing") is None


def test_record_step_replaces_corrupt_log(tmp_path):
    path = run_log.run_log_path(tmp_path, "x")
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    run_log.record_step(tmp_path, "x", "s", started_at=datetime.now(UTC), duration_seconds=0, status="success")
    assert set(json.loads(path.read_text())["steps"]) == {"s"}


def test_task_layer_records_success_and_failure(monkeypatch, tmp_path):
    import scripts.clean as clean_mod

    monkeypatch.setattr(clean_mod, "run_clean", lambda cfg: {"clean_rows": 3})
    tasks.clean(run_id="run1")
    step = run_log.read_run_log(tmp_path / "logs", "run1")["steps"]["clean"]
    assert step["status"] == "success" and step["details"]["result"] == {"clean_rows": 3}

    def boom(cfg):
        raise PipelineError("bad")

    monkeypatch.setattr(clean_mod, "run_clean", boom)
    with pytest.raises(PipelineError):
        tasks.clean(run_id="run1")
    assert run_log.read_run_log(tmp_path / "logs", "run1")["steps"]["clean"]["status"] == "failed"


def test_run_log_failure_never_fails_the_step(monkeypatch, caplog):
    import scripts.clean as clean_mod

    monkeypatch.setattr(clean_mod, "run_clean", lambda cfg: {"ok": True})

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tasks, "record_step", broken)
    assert tasks.clean(run_id="r") == {"ok": True}
    assert "Could not write the run log" in caplog.text
