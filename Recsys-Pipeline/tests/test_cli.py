"""CLI commands and the end-to-end CI sequence on fixtures (prepare -> two-tower -> ranker -> bundles ->
registry -> serving)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from vibespace_recsys import cli
from vibespace_recsys.serving import Ranker, RankerCatalog, TwoTowerEncoder, UserState, build_ranker_features


def _run(config: Path, *args: str) -> int:
    return cli.main(["--config", str(config), *args])


@pytest.mark.integration
def test_ci_run_end_to_end(tree: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "ci-out"
    reg = tmp_path / "registry"
    code = _run(tree["config"], "ci-run", "--dry-run", "--out", str(out), "--explain-rows", "100")
    assert code == 0, capsys.readouterr()
    state = json.loads((out / "state.json").read_text())
    assert list(state["steps"]) == ["prepare", "two_tower", "ranker", "bias", "mood_eval", "promote"]
    assert "PROMOTED" in state["headline"]
    # non-blocking mood report: written before promotion; no champion yet on the first run
    assert state["steps"]["mood_eval"]["status"] == "done"
    assert state["steps"]["mood_eval"]["models"] == ["two_tower_order", "new"]
    assert "champion unavailable" in state["steps"]["mood_eval"]["note"]
    assert (out / "reports" / "mood_eval" / "mood_eval.md").is_file()
    assert (out / "job_summary.md").read_text().startswith("## VibeSpace recsys training run")
    assert (out / "bias_report.md").is_file()
    # registry commands on the dry-run folder (default location under artifacts/)
    cfg_reg = ["--dry-run"]
    capsys.readouterr()
    assert _run(tree["config"], "champion", "--model", "two_tower", *cfg_reg) == 0
    champion = json.loads(capsys.readouterr().out)
    assert champion["version"].startswith("v")
    assert _run(tree["config"], "verify", "--model", "ranker", *cfg_reg) == 0
    capsys.readouterr()
    assert _run(tree["config"], "list-versions", "--model", "ranker", *cfg_reg) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
    pulled = tmp_path / "pulled"
    for model in ("two_tower", "ranker"):
        assert _run(tree["config"], "pull", "--model", model, "--dest", str(pulled / model), *cfg_reg) == 0
    capsys.readouterr()
    enc = TwoTowerEncoder.load(next((pulled / "two_tower" / "bundle").iterdir()))
    rk_root = next((pulled / "ranker" / "bundle").iterdir())
    ranker, catalog = Ranker.load(rk_root), RankerCatalog.load(rk_root)
    state_user = UserState(liked_ids=enc.movie_ids[:4].tolist())
    ids, scores = enc.top_k(enc.encode_user(state_user), k=15, exclude=state_user.seen_ids())
    assert np.isfinite(ranker.score(build_ranker_features(state_user, ids, catalog, scores))).all()
    # a second identical run is promoted within tolerance; push of the same bundle dir is NOT a duplicate name
    assert (
        _run(tree["config"], "push", "--model", "two_tower", "--bundle-dir", str(out / "two_tower"), *cfg_reg)
        == 0
    )
    capsys.readouterr()
    assert _run(tree["config"], "rollback", "--model", "two_tower", *cfg_reg) == 0
    assert json.loads(capsys.readouterr().out)["event"] == "rollback"
    version = champion["version"]
    assert (
        _run(
            tree["config"],
            "pull",
            "--model",
            "two_tower",
            "--version",
            version,
            "--dest",
            str(tmp_path / "v"),
            *cfg_reg,
        )
        == 0
    )
    del reg


def test_ci_run_gate_failure(tree: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIBESPACE_RECSYS_OVERRIDES", json.dumps({"gates": {"retrieval_vs_popularity": 50.0}}))
    out = tmp_path / "ci-out"
    assert _run(tree["config"], "ci-run", "--dry-run", "--out", str(out)) == cli.EXIT_GATE
    state = json.loads((out / "state.json").read_text())
    assert state["headline"].startswith("FAILED") and state["steps"]["two_tower"]["status"] == "failed"
    assert "FAILED" in (out / "job_summary.md").read_text()


def test_ci_run_ranker_and_bias_gate_failures(
    prepared_tree: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = prepared_tree["cfg"].path
    monkeypatch.setenv("VIBESPACE_RECSYS_OVERRIDES", json.dumps({"gates": {"ranker_vs_two_tower": 50.0}}))
    assert (
        _run(config, "ci-run", "--dry-run", "--skip-prepare", "--out", str(tmp_path / "a")) == cli.EXIT_GATE
    )
    assert json.loads((tmp_path / "a" / "state.json").read_text())["steps"]["ranker"]["status"] == "failed"
    monkeypatch.setenv(
        "VIBESPACE_RECSYS_OVERRIDES",
        json.dumps({"bias": {"fairness_min_ratio": 1.01, "popularity_penalties": [0.01]}}),
    )
    assert (
        _run(config, "ci-run", "--dry-run", "--skip-prepare", "--out", str(tmp_path / "b")) == cli.EXIT_GATE
    )
    assert json.loads((tmp_path / "b" / "state.json").read_text())["steps"]["bias"]["status"] == "failed"


def test_ci_run_data_error(tree: dict[str, Path], tmp_path: Path) -> None:
    (tree["data_pipeline"] / "data/raw/movielens/ml-25m/ratings.csv").unlink()
    assert _run(tree["config"], "ci-run", "--dry-run", "--out", str(tmp_path / "o")) == cli.EXIT_DATA


def test_train_commands_and_run_all(
    prepared_tree: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = prepared_tree["cfg"].path
    out = tmp_path / "o"
    assert _run(config, "train-two-tower", "--out", str(out), "--no-tuned") == 0
    assert _run(config, "train-ranker", "--out", str(out)) == 0
    summary = json.loads(capsys.readouterr().out.split("\n}\n")[-2] + "\n}")
    assert summary["model_type"] == "lightgbm_lambdarank"
    assert _run(config, "run-all", "--out", str(tmp_path / "all")) == 0
    assert (tmp_path / "all" / "reports" / "bias" / "bias_report.md").is_file()
    assert (prepared_tree["cfg"].paths.mlflow_dir / "mlflow.db").is_file()


def test_prepare_data_and_errors(
    tree: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(tree["config"], "--json-logs", "prepare-data") == 0
    assert json.loads(capsys.readouterr().out)["sampled_users"] == 160
    bad = tmp_path / "configs" / "bad.yaml"
    bad.parent.mkdir()
    bad.write_text(yaml.safe_dump({"paths": {}}))
    assert _run(bad, "prepare-data") == 2
    (tree["processed"] / "movies_clean.parquet").unlink()
    assert _run(tree["config"], "prepare-data") == cli.EXIT_DATA
    with pytest.raises(SystemExit):
        cli.main(["--config", str(tree["config"])])


def test_json_formatter() -> None:
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    payload = json.loads(cli.JsonFormatter().format(record))
    assert payload["message"] == "hello world" and payload["level"] == "INFO"
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record.exc_info = sys.exc_info()
    assert "boom" in json.loads(cli.JsonFormatter().format(record))["exception"]


def test_job_summary_format() -> None:
    text = cli.job_summary(
        {"headline": "PROMOTED v1", "dry_run": True, "steps": {"prepare": {"status": "passed", "users": 3}}}
    )
    assert "PROMOTED v1" in text and "Dry run" in text and "| prepare | passed |" in text


def test_mood_eval_command_and_failures(
    trained: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``mood-eval`` with an explicit champion; missing inputs are reported, never raised (non-blocking)."""
    cfg_path = trained["cfg"].path
    tt = trained["out"] / "two_tower" / "model"
    rk = trained["out"] / "ranker" / "model"
    code = _run(
        cfg_path,
        "mood-eval",
        "--two-tower-dir",
        str(tt),
        "--ranker-dir",
        str(rk),
        "--champion-dir",
        str(rk),
        "--out",
        str(tmp_path / "me"),
    )
    res = json.loads(capsys.readouterr().out)
    assert code == 0 and res["status"] == "done" and res["models"] == ["two_tower_order", "champion", "new"]
    assert res["after_swipes"]["champion"] == res["after_swipes"]["new"]  # same model, same sessions
    code = _run(
        cfg_path,
        "mood-eval",
        "--two-tower-dir",
        str(tt),
        "--ranker-dir",
        str(tmp_path / "nope"),
        "--no-champion",
        "--out",
        str(tmp_path / "me2"),
    )
    res = json.loads(capsys.readouterr().out)
    assert code == 0 and res["status"] == "failed" and "note" not in res
