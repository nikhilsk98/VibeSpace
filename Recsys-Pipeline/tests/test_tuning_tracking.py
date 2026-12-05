"""Optuna tuning (tiny budgets) and MLflow tracking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import optuna
import pytest
import yaml

from vibespace_recsys import cli, tracking
from vibespace_recsys.tuning import (
    HIDDEN_CHOICES,
    _importance,
    suggest_ranker,
    suggest_two_tower,
    write_tuned_params,
)


def test_search_spaces() -> None:
    study = optuna.create_study()
    trial = study.ask()
    tt = suggest_two_tower(trial)
    assert tt["embedding_dim"] in (32, 64, 128) and tt["hidden_sizes"] in HIDDEN_CHOICES.values()
    rk = suggest_ranker(study.ask())
    assert 15 <= rk["num_leaves"] <= 127 and 10 <= rk["lambdarank_truncation_level"] <= 60
    assert _importance(study) == {}


def test_write_tuned_params_keeps_other_model(tmp_path: Path) -> None:
    path = tmp_path / "tuned.yaml"
    write_tuned_params(path, {"dropout": 0.1}, None)
    write_tuned_params(path, None, {"num_leaves": 9})
    content = yaml.safe_load(path.read_text())
    assert content == {"two_tower": {"dropout": 0.1}, "ranker": {"num_leaves": 9}}


@pytest.mark.integration
def test_tune_command(trained: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    cfg = trained["cfg"]
    tt_dir = trained["out"] / "two_tower" / "model"
    code = cli.main(["--config", str(cfg.path), "tune", "--model", "both", "--two-tower-dir", str(tt_dir)])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["two_tower"]["best_params"]["embedding_dim"] == 64
    tuned = yaml.safe_load(cfg.tuned_params_file.read_text())
    assert set(tuned) == {"two_tower", "ranker"}
    assert (cfg.paths.reports_dir / "tuning" / "ranker_tuning.json").is_file()
    cfg.tuned_params_file.unlink()


def test_tracking_local_store(tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from vibespace_recsys.config import load_config

    cfg = load_config(tree["config"])
    exp = tracking.setup_tracking(cfg)
    assert exp == tracking.setup_tracking(cfg)  # idempotent
    with tracking.run("unit", tags=tracking.run_tags(cfg, {"split_hash": "s"}, "unit")) as active:
        tracking.log_params({"a": 1})
        tracking.log_metrics({"m": 0.5, "bad": float("nan")})
    run = mlflow.get_run(active.info.run_id)
    assert run.data.tags["split_hash"] == "s" and run.data.metrics == {"m": 0.5}
    monkeypatch.chdir(tree["root"])  # a server-side store puts default artifacts under ./mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tree['root'] / 'remote.db'}")
    assert tracking.setup_tracking(cfg)
    mlflow.set_tracking_uri(None)
