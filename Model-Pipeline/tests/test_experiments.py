"""v1.1 experiment runners on the fixture data, the CLI command, and CI training with a calibrator."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from vibespace_model import experiments as ex
from vibespace_model.ci_run import encoder_card, prepare_ci
from vibespace_model.cli import EXIT_ERROR, EXIT_OK, main
from vibespace_model.config import load_config
from vibespace_model.errors import ConfigError
from vibespace_model.select import load_bundle


@pytest.fixture
def prep(cfg):
    cfg.bias["max_mae_ratio"] = 10.0  # the tiny fixture's slices are noisy
    return prepare_ci(cfg, skip_hash_check=True)


def test_lightgbm_range_check() -> None:
    assert ex.lightgbm_range_check(0.02, 0.002, 0.2)["inside_range"] is True
    edge = ex.lightgbm_range_check(0.0021, 0.002, 0.2)
    assert edge["inside_range"] is False and edge["relative_log_position"] < 0.05
    assert ex.lightgbm_range_check(0.19, 0.002, 0.2)["inside_range"] is False


def test_lightgbm_wide(cfg, prep) -> None:
    cfg.tuning["wide_lightgbm"] = {"n_trials": 2, "study_label": "test"}
    result = ex.run_lightgbm_wide(cfg, prep, minutes=1)
    assert result["study"]["n_trials"] == 2 and result["study"]["study_name"].endswith("-test")
    assert isinstance(result["lightgbm_beats_mlp"], bool)
    assert {"val", "test"} <= set(result["lightgbm"]) and len(result["best_iterations"]) == 12
    summary = json.loads((cfg.reports_subdir("v1_1") / "lightgbm-wide" / "summary.json").read_text())
    assert summary["learning_rate_check"]["low"] == 0.05


def test_calibration_experiment(cfg, prep) -> None:
    result = ex.run_calibration(cfg, prep)
    decision = result["decision"]
    assert set(decision) >= {"adopt", "calibration_error_before", "calibration_error_after", "mae_delta"}
    assert result["calibrated"]["test"]["calibration"]["mean"]["calibration_error"] == pytest.approx(
        decision["calibration_error_after"]
    )
    assert (cfg.reports_subdir("v1_1") / "calibration" / "reliability_test.png").is_file()


def test_genre_dropout_experiment(cfg, prep) -> None:
    result = ex.run_genre_dropout(cfg, prep, p=0.3)
    assert result["p"] == 0.3 and result["genre_columns"] == len(prep.builder.groups["genres"])
    assert isinstance(result["decision"]["adopt"], bool) and len(result["decision"]["reasons"]) == 2
    assert np.isfinite(result["genre_dropout"]["val"]["genre_auc"]["mean_abs_gap"])


def test_encoder_comparison(cfg, prep) -> None:
    rng = np.random.default_rng(0)
    emb = prep.dataset.embeddings + rng.normal(0, 0.01, prep.dataset.embeddings.shape).astype(np.float32)
    result = ex.run_encoder_comparison(cfg, prep, emb, {"name": "fixture-ft"})
    assert result["encoder"]["name"] == "fixture-ft"
    assert result["decision"]["val_mae_gain"] == pytest.approx(
        result["frozen_encoder"]["val"]["overall"]["mae"]
        - result["fine_tuned_encoder"]["val"]["overall"]["mae"]
    )
    with pytest.raises(ValueError, match="rows"):
        ex.run_encoder_comparison(cfg, prep, emb[:5], {})


def test_reproducibility_and_recipe(cfg, prep) -> None:
    assert ex.reproducibility_check(cfg, prep, cfg.ci["params"])["identical"] is True
    cfg.ci["params"]["feature_dropout"] = {"group": "genres", "p": 0.3}
    assert "feature_dropout" not in ex.tuned_mlp_params(cfg)  # experiments compare with the v1.0 recipe
    cfg.ci["family"] = "lightgbm"
    with pytest.raises(ConfigError):
        ex.tuned_mlp_params(cfg)


def test_cli_experiment(tree, tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setenv("VIBESPACE_MODEL_OVERRIDES", json.dumps({"bias": {"max_mae_ratio": 10.0}}))
    base = ["experiment", "--config", str(tree["config"]), "--skip-hash-check", "--log-level", "WARNING"]
    assert main([*base, "--experiment", "genre-dropout"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["experiment"] == "genre-dropout"
    assert main(base) == EXIT_ERROR
    assert main([*base, "--experiment", "encoder"]) == EXIT_ERROR

    cfg = load_config(tree["config"])
    processed = cfg.paths.processed_dir
    index = pd.read_parquet(processed / cfg.data["embedding_index_file"])
    info = tmp_path / "info.json"
    info.write_text(json.dumps({"name": "ft"}))
    code = main(
        [
            *base,
            "--experiment",
            "encoder",
            "--embeddings",
            str(processed / cfg.data["embeddings_file"]),
            "--index",
            str(processed / cfg.data["embedding_index_file"]),
            "--encoder-info",
            str(info),
        ]
    )
    assert code == EXIT_OK and len(index) > 0
    assert json.loads(capsys.readouterr().out)["experiment"] == "encoder"


def test_ci_run_with_calibration_enabled(tree, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VIBESPACE_MODEL_OVERRIDES", json.dumps({"calibration": {"enabled": True}}))
    out = tmp_path / "ci"
    args = ["ci-run", "--config", str(tree["config"]), "--skip-hash-check", "--dry-run", "--out", str(out)]
    assert main([*args, "--ci-step", "train", "--log-level", "WARNING"]) == EXIT_OK
    model, _, card = load_bundle(out / "bundle")
    assert model.calibrator is not None and card["calibration"]["enabled"] is True
    assert card["encoder"]["finetuned"] is False and (out / "bundle" / "model" / "calibrator.pkl").is_file()


def test_encoder_card_defaults(cfg) -> None:
    assert encoder_card(cfg)["name"] == "sentence-transformers/all-MiniLM-L6-v2"
    cfg.encoder.update({"name": "ft", "finetuned": True, "version": "v1", "artifact": "plot-encoder/v1"})
    assert encoder_card(cfg) == {
        "name": "ft",
        "version": "v1",
        "finetuned": True,
        "artifact": "plot-encoder/v1",
    }


def test_results_report(cfg, prep) -> None:
    with pytest.raises(ConfigError, match="no experiment summaries"):
        ex.write_results(cfg)
    ex.run_calibration(cfg, prep)
    ex.run_genre_dropout(cfg, prep)
    out = ex.write_results(cfg)
    assert out["rows"] == 3
    text = (cfg.reports_subdir("v1_1") / "results.md").read_text()
    assert "champion recipe" in text and "| reference |" in text and "Test MAE per dimension" in text
    table = pd.read_csv(cfg.reports_subdir("v1_1") / "results.csv")
    assert {"test_mae_energy", "test_rc_inspiration", "adopted"} <= set(table.columns)


def test_cli_report(tree, capsys) -> None:
    code = main(
        ["experiment", "--config", str(tree["config"]), "--experiment", "report", "--log-level", "ERROR"]
    )
    assert code == EXIT_ERROR  # nothing to report yet
