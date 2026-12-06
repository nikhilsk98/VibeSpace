"""v2.1 Model 1 accuracy: encoder-v2 comparison, range-compression calibration, results table, CLI."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from vibespace_model import accuracy_v21 as acc
from vibespace_model.calibration import DimensionCalibrator, precision_at_k
from vibespace_model.ci_run import prepare_ci
from vibespace_model.cli import EXIT_ERROR, EXIT_OK, main
from vibespace_model.config import load_config
from vibespace_model.errors import ConfigError, LeakageError


@pytest.fixture
def prep(cfg):
    cfg.bias["max_mae_ratio"] = 10.0  # the tiny fixture's slices are noisy
    return prepare_ci(cfg, skip_hash_check=True)


def _noisy(prep, scale: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(0)
    return prep.dataset.embeddings + rng.normal(0, scale, prep.dataset.embeddings.shape).astype(np.float32)


# ---------------------------------------------------------------------------- encoder v2


def test_encoder_decision_rule() -> None:
    assert acc.encoder_decision(0.155, 0.152, True, True, 0.002)["adopt"] is True
    assert acc.encoder_decision(0.155, 0.1535, True, True, 0.002)["adopt"] is False  # gain 0.0015
    assert acc.encoder_decision(0.155, 0.150, False, True, 0.002)["adopt"] is False
    assert acc.encoder_decision(0.155, 0.150, True, False, 0.002)["adopt"] is False
    assert acc.encoder_decision(0.155, 0.153, True, True, 0.002)["val_mae_gain"] == pytest.approx(0.002)


def test_encoder_v2_uses_champion_recipe_and_reports(cfg, prep) -> None:
    cfg.ci["params"]["feature_dropout"] = {"group": "genres", "p": 0.3}
    assert acc.champion_recipe_params(cfg)["feature_dropout"]["p"] == 0.3  # unlike the v1.1 reference
    info = {
        "name": "fixture-ft-v2",
        "finetuned": True,
        "split_hash": prep.split.split_hash,
        "search": {"x": 1},
    }
    result = acc.run_encoder_v2(cfg, prep, _noisy(prep), info, {"version": "v-test"})
    assert result["encoder"]["name"] == "fixture-ft-v2" and "search" not in result["encoder"]
    assert result["registry_champion"]["version"] == "v-test"
    frozen, fine = result["frozen_encoder"], result["fine_tuned_encoder"]
    assert result["decision"]["val_mae_gain"] == pytest.approx(
        frozen["val"]["overall"]["mae"] - fine["val"]["overall"]["mae"]
    )
    for ev in (frozen, fine):  # every comparison metric the prompt asks for is present
        assert set(ev["val"]["per_dimension"]) == set(cfg.targets)
        assert "spearman" in ev["val"]["overall"]
        assert "mean_pred_auc" in ev["val"]["genre_auc"]
        assert "range_compression" in ev["val"]["calibration"]["mean"]
    assert (cfg.reports_subdir("v21") / "encoder-v2" / "summary.json").is_file()
    with pytest.raises(ValueError, match="rows"):
        acc.run_encoder_v2(cfg, prep, _noisy(prep)[:5], info)


def test_leakage_guards(cfg, prep) -> None:
    acc.assert_disjoint_splits(prep)
    acc.assert_encoder_matches_split({"finetuned": False}, prep)  # frozen encoder: nothing to check
    with pytest.raises(LeakageError, match="split"):
        acc.assert_encoder_matches_split({"finetuned": True, "split_hash": "other"}, prep)
    too_many = {"finetuned": True, "split_hash": prep.split.split_hash, "train_movies": 10**6}
    with pytest.raises(LeakageError, match="training movies"):
        acc.assert_encoder_matches_split(too_many, prep)
    with pytest.raises(LeakageError, match="split"):
        acc.run_encoder_v2(cfg, prep, _noisy(prep), {"finetuned": True, "split_hash": "x"})
    leaked = dict(prep.ids)
    leaked["val"] = np.r_[prep.ids["val"], prep.ids["test"][:1]]
    with pytest.raises(LeakageError, match="val and test"):
        acc.assert_disjoint_splits(type(prep)(**{**prep.__dict__, "ids": leaked}))


# ---------------------------------------------------------------------------- calibration v2


def _compressed(n: int = 400, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.beta(2, 2, size=(n, 3))
    preds = np.clip(0.5 + 0.55 * (labels - 0.5) + rng.normal(0, 0.05, labels.shape), 0, 1)
    return preds, labels


@pytest.mark.parametrize("method", ["spline", "quantile"])
def test_new_maps_are_monotone_widen_the_range_and_keep_rankings(method, tmp_path) -> None:
    preds, labels = _compressed()
    targets = ["a", "b", "c"]
    cal = DimensionCalibrator.fit(preds, labels, targets, {"method": method})
    out = cal.transform(preds)
    for j in range(3):
        x, y = cal.thresholds[j]
        assert x[0] == 0.0 and x[-1] == 1.0 and np.all(np.diff(x) > 0) and np.all(np.diff(y) >= 0)
        assert np.std(out[:, j]) > np.std(preds[:, j])  # range compression reduced
        assert precision_at_k(labels[:, j], out[:, j]) == precision_at_k(labels[:, j], preds[:, j])
    # same file format as isotonic: loads with NumPy only and gives identical output
    sha = cal.save(tmp_path / "calibrator.pkl")
    assert np.allclose(DimensionCalibrator.load(tmp_path / "calibrator.pkl", sha).transform(preds), out)


def test_partial_and_scoped_maps() -> None:
    preds, labels = _compressed()
    targets = ["a", "b", "c"]
    full = DimensionCalibrator.fit(preds, labels, targets, {"method": "quantile"}).transform(preds)
    half = DimensionCalibrator.fit(preds, labels, targets, {"method": "quantile", "strength": 0.5})
    assert np.allclose(half.transform(preds), np.clip(0.5 * full + 0.5 * preds, 0, 1), atol=1e-6)
    scoped = DimensionCalibrator.fit(preds, labels, targets, {"method": "spline", "dimensions": ["b"]})
    out = scoped.transform(preds)
    assert np.allclose(out[:, [0, 2]], preds[:, [0, 2]]) and not np.allclose(out[:, 1], preds[:, 1])
    assert "dims=1" in scoped.method
    with pytest.raises(ValueError, match="not in the targets"):
        DimensionCalibrator.fit(preds, labels, targets, {"method": "spline", "dimensions": ["zzz"]})
    with pytest.raises(ValueError, match="strength"):
        DimensionCalibrator.fit(preds, labels, targets, {"method": "spline", "strength": 0})
    with pytest.raises(ValueError, match="unsupported"):
        DimensionCalibrator.fit(preds, labels, targets, {"method": "cubic"})


def test_compressed_dimensions_candidates_and_selection() -> None:
    preds, labels = _compressed()
    targets = ["a", "b", "c"]
    wide = preds.copy()
    wide[:, 2] = labels[:, 2]
    assert acc.compressed_dimensions(labels, wide, targets, 0.8) == ["a", "b"]
    cands = acc.calibration_candidates(
        {"methods": ["spline"], "scopes": ["compressed", "all"], "strengths": [1]}, ["a"]
    )
    assert [c["dimensions"] for c in cands] == [["a"], None]
    oof = acc.cross_fit(preds, labels, targets, {"method": "spline"}, {}, folds=4, seed=0)
    assert oof.shape == preds.shape and not np.allclose(oof, preds)

    base = {"mae": 0.10, "calibration_error": 0.05, "precision_at_k": 0.9, "range_compression": 0.8}

    def cv(mae: float, ce: float, rc: float, p: float = 0.9) -> dict[str, float]:
        return {"mae": mae, "calibration_error": ce, "range_compression": rc, "precision_at_k": p}

    rows = [
        {"spec": "too-much-mae", "cv": cv(0.103, 0.01, 0.9)},
        {"spec": "narrower", "cv": cv(0.100, 0.005, 0.7)},  # best calibration error, but compresses more
        {"spec": "ok", "cv": cv(0.101, 0.03, 0.85)},
        {"spec": "best", "cv": cv(0.1015, 0.02, 0.82, p=0.8)},  # CV precision is not a criterion
        {"spec": "worse-ce", "cv": cv(0.100, 0.06, 0.95)},
    ]
    assert acc.select_calibration(rows, base, 0.002)["spec"] == "best"
    assert acc.select_calibration(rows, base, 0.002, require_range_improvement=False)["spec"] == "narrower"
    assert acc.select_calibration([rows[0], rows[1], rows[4]], base, 0.002) is None


def test_calibration_v2_decision_rule() -> None:
    before = {"mae": 0.150, "calibration_error": 0.03, "precision_at_k": 0.90, "range_compression": 0.80}
    good = {"mae": 0.151, "calibration_error": 0.02, "precision_at_k": 0.90, "range_compression": 0.85}
    assert acc.calibration_v2_decision(before, good, {})["adopt"] is True
    assert acc.calibration_v2_decision(before, good, {"precision_rule": "strict"})["adopt"] is False
    assert acc.calibration_v2_decision(before, {**good, "mae": 0.1525}, {})["adopt"] is False
    assert acc.calibration_v2_decision(before, {**good, "calibration_error": 0.04}, {})["adopt"] is False
    assert acc.calibration_v2_decision(before, {**good, "precision_at_k": 0.85}, {})["adopt"] is False
    narrower = {**good, "range_compression": 0.75}
    assert acc.calibration_v2_decision(before, narrower, {})["adopt"] is False
    relaxed = acc.calibration_v2_decision(before, narrower, {"require_range_improvement": False})
    assert relaxed["adopt"] is True and "not required" in relaxed["reasons"][-1]


def test_run_calibration_v2(cfg, prep) -> None:
    cfg.calibration["v2"] = {
        "trigger_ratio": 2.0,
        "methods": ["spline", "quantile"],
        "strengths": [0.5, 1.0],
        "folds": 3,
    }
    result = acc.run_calibration_v2(cfg, prep)
    assert result["compressed_dimensions"] == list(cfg.targets)  # every dimension is below a 2.0 trigger
    assert len(result["candidates"]) == 8
    assert "adopt" in result["decision"] and "best_without_range_rule" in result
    if result.get("selected"):
        assert result["test_after"]["precision_at_k"] >= result["test_before"]["precision_at_k"] - 1e-12
    assert (cfg.reports_subdir("v21") / "calibration-v2" / "summary.json").is_file()

    cfg.calibration["v2"] = {"trigger_ratio": 0.0}
    skipped = acc.run_calibration_v2(cfg, prep)
    assert skipped["compressed_dimensions"] == [] and skipped["decision"]["adopt"] is False


# ---------------------------------------------------------------------------- results + CLI


def _m() -> dict[str, float]:
    return {"mae": 0.1, "calibration_error": 0.02, "precision_at_k": 0.9, "range_compression": 0.8}


def test_results_table(cfg, prep) -> None:
    with pytest.raises(ConfigError):
        acc.write_results_v21(cfg)
    info = {"name": "ft", "finetuned": True, "split_hash": prep.split.split_hash}
    acc.run_encoder_v2(cfg, prep, _noisy(prep), info)
    cfg.calibration["v2"] = {"trigger_ratio": 2.0, "strengths": [0.5], "scopes": ["all"], "folds": 3}
    cal = acc.run_calibration_v2(cfg, prep)
    base = cfg.reports_subdir("v21")
    (base / "encoder-v2-run1").mkdir(exist_ok=True)
    (base / "encoder-v2-run1" / "summary.json").write_text((base / "encoder-v2" / "summary.json").read_text())
    lines = acc._calibration_lines(
        {
            **cal,
            "informational_best_without_range_rule": {
                "method": "spline",
                "test_before": _m(),
                "test_after": _m(),
            },
        }
    )
    assert any("informational" in line for line in lines)
    out = acc.write_results_v21(cfg)
    table = pd.read_csv(cfg.reports_subdir("v21") / "results.csv")
    assert out["rows"] == len(table) >= 2
    assert table.loc[0, "adopted"] == "reference"
    assert any("run 1" in m for m in table["model"])
    text = (cfg.reports_subdir("v21") / "results.md").read_text()
    assert "## Decisions" in text and "encoder-v2" in text


def test_cli_v21(tree, tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setenv("VIBESPACE_MODEL_OVERRIDES", json.dumps({"bias": {"max_mae_ratio": 10.0}}))
    monkeypatch.setattr("vibespace_model.cli._registry_champion", lambda cfg: None)
    base = ["experiment", "--config", str(tree["config"]), "--skip-hash-check", "--log-level", "WARNING"]
    assert main([*base, "--experiment", "encoder-v2"]) == EXIT_ERROR  # needs embeddings

    cfg = load_config(tree["config"])
    processed = cfg.paths.processed_dir
    prep = prepare_ci(cfg, skip_hash_check=True)
    info = tmp_path / "info.json"
    info.write_text(json.dumps({"name": "ft", "finetuned": True, "split_hash": prep.split.split_hash}))
    emb = [
        "--embeddings",
        str(processed / cfg.data["embeddings_file"]),
        "--index",
        str(processed / cfg.data["embedding_index_file"]),
        "--encoder-info",
        str(info),
    ]
    assert main([*base, "--experiment", "encoder-v2", *emb]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["experiment"] == "encoder-v2"
    assert main([*base, "--experiment", "calibration-v2", *emb]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["experiment"] == "calibration-v2"
    assert main([*base, "--experiment", "report-v21"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["rows"] >= 2

    info.write_text(json.dumps({"name": "ft", "finetuned": True, "split_hash": "another-split"}))
    assert main([*base, "--experiment", "calibration-v2", *emb]) != EXIT_OK  # leakage guard


def test_downstream_scorer_scores_validation_only(cfg, prep) -> None:
    from tests.test_encoder_finetune import TinyBackend
    from vibespace_model import encoder_finetune as ef

    catalog = pd.read_parquet(cfg.paths.processed_dir / cfg.data["catalog_file"])
    backend = TinyBackend()
    model = ef.PlotRegressor(backend.module, 8, len(cfg.targets))
    score = ef.downstream_scorer(cfg, prep, catalog, {"max_seq_length": 16}, "cpu")
    value = score(model, backend)  # the MLP trains inside, so no outer no_grad
    assert 0.0 < value < 1.0
    assert score(model, backend) == pytest.approx(value)  # deterministic for the same encoder
