"""Drift statistics, the monitor decision and CLI (synthetic reference + log entries, Evidently faked)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from monitoring import demo_inputs, drift, monitor
from monitoring.demo_inputs import entries as _entries
from monitoring.demo_inputs import reference as _reference
from monitoring.features import DNA_DIMENSIONS, PREDICTION_COLUMNS, log_frame

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "monitoring.yaml"
THRESHOLDS = yaml.safe_load(CONFIG.read_text())


def _fake_evidently(share: float) -> drift.EvidentlyRunner:
    def runner(reference, current, numeric, categorical, html_path):  # noqa: ANN001, ANN202
        if html_path is not None:
            html_path.write_text("<html>evidently</html>")
        return {"drift_share": share, "drifted_count": int(share * 10), "columns": {}}

    return runner


def _no_evidently(*args: Any) -> dict[str, Any]:
    raise ImportError("evidently missing")


# ---------------------------------------------------------------------------- statistics


def test_psi_is_zero_for_same_distribution_and_large_for_shift() -> None:
    assert drift.psi_from_shares(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == pytest.approx(0.0)
    assert drift.psi_from_shares(np.array([0.9, 0.1]), np.array([0.1, 0.9])) > 1.0
    ref = pd.Series(np.arange(100, dtype=float))
    assert drift.psi_numeric(ref, ref, [25, 50, 75]) == pytest.approx(0.0)
    assert drift.psi_numeric(ref, ref + 60, [25, 50, 75]) > 0.5
    with_missing = pd.Series([1.0, np.nan, np.nan, 2.0])
    assert drift.psi_numeric(pd.Series([1.0, 2.0, 3.0, 4.0]), with_missing, [2.5]) > 0.2
    assert drift.psi_categorical(["a", "a", "b"], ["a", "a", "b"]) == pytest.approx(0.0)
    assert drift.psi_categorical(["a"] * 9 + ["b"], ["b"] * 9 + ["a"]) > 1.0


def test_genre_mix_and_mean_shift() -> None:
    frame = pd.DataFrame({"genres": [["drama"], [], ["action", "comedy"]]})
    assert drift.genre_mix(frame) == ["drama", "none", "action", "comedy"]
    ref = pd.DataFrame({c: [0.5, 0.5] for c in PREDICTION_COLUMNS})
    cur = pd.DataFrame({c: [0.7, 0.7] for c in PREDICTION_COLUMNS})
    shift = drift.dna_mean_shift(ref, cur)
    assert set(shift) == set(DNA_DIMENSIONS) and shift["energy"] == pytest.approx(0.2)


def test_parse_evidently_snapshot() -> None:
    snapshot = {
        "metrics": [
            {"metric_name": "DriftedColumnsCount(drift_share=0.5)", "value": {"count": 3, "share": 0.375}},
            {
                "metric_name": "ValueDrift(column=runtime)",
                "value": 0.01,
                "config": {"column": "runtime", "method": "K-S p_value", "threshold": 0.05},
            },
            {
                "metric_name": "ValueDrift(column=language_group)",
                "value": 0.02,
                "config": {"column": "language_group", "method": "Jensen-Shannon distance", "threshold": 0.1},
            },
            {"metric_name": "Other", "value": 1},
        ]
    }
    parsed = drift.parse_evidently(snapshot)
    assert parsed["drift_share"] == 0.375 and parsed["drifted_count"] == 3
    assert parsed["columns"]["runtime"]["drifted"] is True
    assert parsed["columns"]["language_group"]["drifted"] is False


def test_evidently_drift_without_evidently() -> None:
    ref, _ = _reference(50)
    result = drift.evidently_drift(ref, ref, None, _no_evidently)
    assert result["available"] is False and "not installed" in result["note"]


def test_log_frame_empty_and_bad_numbers() -> None:
    empty = log_frame([])
    assert len(empty) == 0 and "genre_drama" in empty and "n_genres" in empty
    frame = log_frame([{"input": {"runtime": "abc", "genres": ["drama"]}, "prediction": {"energy": None}}])
    assert np.isnan(frame["runtime"].iloc[0]) and frame["genre_drama"].iloc[0] == "yes"
    assert frame["language_group"].iloc[0] == "unknown"


# ---------------------------------------------------------------------------- decision


def test_payload_filtering() -> None:
    entries = _entries(3, 1, label="normal") + _entries(2, 2, label="smoke") + _entries(2, 3, label=None)
    entries += _entries(4, 4, label="load-test") + _entries(2, 5, label="skewed") + _entries(1, 6, label="")
    entries.append({"jsonPayload": {"event": "request", "endpoint": "/recommend", "status": 200}})
    entries.append({"jsonPayload": {"event": "request", "endpoint": "/predict", "status": 422, "input": {}}})
    # the scheduled run: only real traffic (no label, or an empty one), never load tests or simulator runs
    real = monitor.payloads(entries, ["smoke"])
    assert len(real) == 3 and all(not p.get("simulation") for p in real)
    assert len(monitor.payloads(entries, ["smoke"], "normal")) == 3
    assert len(monitor.payloads(entries, ["smoke"], "load-test")) == 4
    assert monitor.payloads(entries, ["smoke"], "smoke") == []  # excluded even when asked for
    assert real[0]["time"].startswith("2026-12-02")


def test_load_test_and_simulator_traffic_never_trigger_retraining(tmp_path: Path) -> None:
    """The 12-07 window: 7,595 identical load-test calls and 420 simulator calls next to 30 real ones."""
    ref, meta = _reference(400)
    entries = (
        _entries(300, 21, label="load-test", english=0.0, runtime=101.0)
        + _entries(250, 22, shift=0.25, label="skewed", english=0.1, runtime=170.0)
        + _entries(30, 23, label=None)
    )
    result = monitor.run_monitor(ref, meta, entries, THRESHOLDS, tmp_path, evidently_runner=_no_evidently)
    assert result["decision"] == "insufficient_data" and result["requests"] == 30


def test_decide_rules() -> None:
    assert monitor.decide(10, THRESHOLDS, {}, None, {}, None)[0] == "insufficient_data"
    assert monitor.decide(300, THRESHOLDS, {"runtime": 0.05}, 0.1, {"energy": 0.02}, None) == (
        "ok",
        ["no threshold exceeded"],
    )
    decision, reasons = monitor.decide(300, THRESHOLDS, {"runtime": 0.5}, 0.5, {"energy": 0.2}, None)
    assert decision == "drift" and len(reasons) == 3
    decayed = {"evaluated": True, "decayed": True, "reason": "MAE 0.2 > limit"}
    assert monitor.decide(300, THRESHOLDS, {"runtime": 0.5}, None, {}, decayed)[0] == "decay"
    assert monitor.decide(5, THRESHOLDS, {}, None, {}, decayed) == ("decay", ["model decay: MAE 0.2 > limit"])


def test_run_monitor_normal_is_ok(tmp_path: Path) -> None:
    ref, meta = _reference()
    result = monitor.run_monitor(
        ref, meta, _entries(300, 7), THRESHOLDS, tmp_path, None, "normal", ("a", "b"), _fake_evidently(0.1)
    )
    assert result["decision"] == "ok", result["reasons"]
    assert result["requests"] == 300 and result["served_versions"] == ["v-demo"]
    assert max(result["drift"]["psi"].values()) < 0.2
    for name in ("decision.json", "report.html", "current_requests.csv", "evidently_input_drift.html"):
        assert (tmp_path / name).exists()
    assert "Decision: ok" in (tmp_path / "report.html").read_text()


def test_run_monitor_skewed_is_drift(tmp_path: Path) -> None:
    ref, meta = _reference()
    skewed = demo_inputs.skewed_entries(300)
    result = monitor.run_monitor(ref, meta, skewed, THRESHOLDS, None, None, "skewed", ("", ""), _no_evidently)
    assert result["decision"] == "drift"
    assert result["drift"]["psi"]["language_group"] > 0.2 and result["drift"]["psi"]["runtime"] > 0.2
    assert any("prediction drift" in r for r in result["reasons"])
    assert result["drift"]["drift_share"] is None


def test_run_monitor_too_few_requests(tmp_path: Path) -> None:
    ref, meta = _reference()
    result = monitor.run_monitor(ref, meta, _entries(20, 9), THRESHOLDS, tmp_path, None)
    assert result["decision"] == "insufficient_data" and result["drift"]["psi"] == {}
    assert "Evidently report not produced" in (tmp_path / "report.html").read_text()


# ---------------------------------------------------------------------------- CLI + gcloud


def _assets(tmp_path: Path) -> Path:
    assert demo_inputs.main(["--out", str(tmp_path), "--mode", "normal", "--n", "5"]) == 0
    assert len(json.loads((tmp_path / "logs.json").read_text())) == 5
    return tmp_path / "assets"


def test_cli_with_logs_file_and_decay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assets = _assets(tmp_path)
    logs = tmp_path / "logs.json"
    logs.write_text(json.dumps(_entries(250, 11, shift=0.25, label="skewed", english=0.1, runtime=170.0)))
    out = tmp_path / "out"
    args = ["--assets", str(assets), "--config", str(CONFIG), "--out", str(out), "--logs-file", str(logs)]
    # labelled simulator traffic is not real traffic: the scheduled run (no filter) does not judge it
    assert monitor.main(args, evidently_runner=_no_evidently) == 4
    args += ["--simulation", "skewed"]
    assert monitor.main(args, evidently_runner=_no_evidently) == 2
    assert json.loads((out / "decision.json").read_text())["decision"] == "drift"
    assert '"decision": "drift"' in capsys.readouterr().out
    decay = tmp_path / "decay.json"
    decay.write_text(json.dumps({"evaluated": True, "decayed": True, "reason": "MAE up"}))
    assert monitor.main([*args, "--decay", str(decay)], evidently_runner=_no_evidently) == 3
    assert monitor.main([*args, "--simulation", "normal"], evidently_runner=_no_evidently) == 4


def test_cli_reads_cloud_logging(tmp_path: Path) -> None:
    assets = _assets(tmp_path)
    calls: list[list[str]] = []

    def runner(command: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps(_entries(220, 12, label=None)), stderr="")

    args = [
        "--assets",
        str(assets),
        "--config",
        str(CONFIG),
        "--out",
        str(tmp_path / "o"),
        "--since",
        "2026-12-01T00:00:00Z",
        "--project",
        "p1",
    ]
    assert monitor.main(args, runner=runner, evidently_runner=_fake_evidently(0.0)) == 0
    command = calls[0]
    assert command[:3] == ["gcloud", "logging", "read"] and "--project=p1" in command
    assert 'resource.labels.service_name="vibespace-api"' in command[3]
    assert 'timestamp>="2026-12-01T00:00:00Z"' in command[3]


def test_cli_errors(tmp_path: Path) -> None:
    assets = _assets(tmp_path)

    def failing(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 1, "", "PERMISSION_DENIED")

    args = ["--assets", str(assets), "--config", str(CONFIG), "--out", str(tmp_path / "o")]
    assert monitor.main(args, runner=failing) == 1
    assert monitor.main(["--assets", str(tmp_path / "none"), "--config", str(CONFIG)]) == 1
    assert monitor.parse_time("2026-12-01T00:00:00").tzinfo is not None
