"""Model 1 v1.1 experiments, each compared with the current champion setup on the same fixed split.

``python -m vibespace_model.cli experiment --experiment <name>`` with ``<name>`` one of:

- ``lightgbm-wide``: a time-capped Optuna study over the widened LightGBM space (``tuning.yaml``:
  ``learning_rate`` down to 0.002, up to 5,000 trees with early stopping); reports whether the best learning
  rate is now inside the range and whether LightGBM beats the tuned MLP on validation MAE.
- ``calibration``: per-dimension isotonic calibration fitted on the validation predictions of the tuned
  MLP (see :mod:`vibespace_model.calibration`), evaluated on test with the adoption rule.
- ``genre-dropout``: the tuned MLP trained with the genre features zeroed for a random 30% of the rows of
  every batch (training only); compares MAE and the predicted-vs-label genre-AUC gap.
- ``encoder``: the tuned MLP retrained on plot embeddings from the fine-tuned encoder (produced by
  :mod:`vibespace_model.encoder_finetune`), compared with the frozen-encoder champion setup.

Every experiment writes ``reports/v1_1/<name>/summary.json`` (+ plots / CSVs) and logs one MLflow run.
Selection and adoption use validation metrics (calibration: the rule in the prompt, evaluated on test, since
the calibrator itself is fitted on validation); test metrics are reported for the results table.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from vibespace_model import tracking
from vibespace_model.calibration import (
    DimensionCalibrator,
    adoption_decision,
    calibration_report,
)
from vibespace_model.config import ModelConfig
from vibespace_model.errors import ConfigError
from vibespace_model.evaluate import compute_metrics, write_json
from vibespace_model.face_validity import genre_auc_table
from vibespace_model.models import DnaModel, create_model
from vibespace_model.train import Prepared, fit_model
from vibespace_model.tuning import TuningData, best_params, run_study, study_summary

LOGGER = logging.getLogger(__name__)
EXPERIMENTS: tuple[str, ...] = ("lightgbm-wide", "calibration", "genre-dropout", "encoder")


# ---------------------------------------------------------------------------- shared helpers


def report_dir(cfg: ModelConfig, name: str) -> Path:
    """``reports/v1_1/<name>`` (under ``reports/sample`` for sample runs)."""
    path = cfg.reports_subdir("v1_1") / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def tuned_mlp_params(cfg: ModelConfig) -> dict[str, Any]:
    """The v1.0 champion recipe: tuned MLP parameters (``ci.params``) without the v1.1 genre dropout.

    Every experiment is compared with this recipe, so the results table has one fixed reference.
    """
    if cfg.ci.get("family") != "mlp" or "params" not in cfg.ci:
        raise ConfigError("ci.family must be 'mlp' with ci.params set (the tuned champion parameters)")
    return {k: v for k, v in cfg.ci["params"].items() if k != "feature_dropout"}


def evaluate_predictions(cfg: ModelConfig, prep: Prepared, preds: dict[str, np.ndarray]) -> dict[str, Any]:
    """Metrics + calibration report + genre AUC for the given per-split predictions."""
    out: dict[str, Any] = {}
    for split, pred in preds.items():
        metrics = compute_metrics(prep.Y[split], pred, cfg.targets)
        out[split] = {
            **metrics,
            "calibration": calibration_report(prep.Y[split], pred, cfg.targets, cfg.calibration),
            "genre_auc": genre_auc_table(
                prep.catalog[split], prep.Y[split], pred, cfg.targets, cfg.face_validity
            ),
        }
    return out


def model_predictions(model: DnaModel, prep: Prepared, splits: tuple[str, ...] = ("val", "test")) -> dict:
    """Predictions of ``model`` on the prepared feature matrices."""
    return {split: model.predict(prep.X[split]) for split in splits}


def champion_setup(cfg: ModelConfig, prep: Prepared) -> tuple[DnaModel, dict[str, Any]]:
    """The champion recipe retrained on the shared split: tuned MLP, frozen encoder, no calibration."""
    model, seconds = fit_model("mlp", tuned_mlp_params(cfg), prep, cfg.random_seed)
    evaluation = evaluate_predictions(cfg, prep, model_predictions(model, prep))
    evaluation["train_seconds"] = seconds
    return model, evaluation


def _headline(evaluation: dict[str, Any]) -> dict[str, float]:
    keys = ("mae", "rmse", "r2", "spearman")
    flat = {f"val_{k}": evaluation["val"]["overall"][k] for k in keys}
    flat.update({f"test_{k}": evaluation["test"]["overall"][k] for k in keys})
    for split in ("val", "test"):
        flat[f"{split}_range_compression"] = evaluation[split]["calibration"]["mean"]["range_compression"]
        flat[f"{split}_calibration_error"] = evaluation[split]["calibration"]["mean"]["calibration_error"]
        flat[f"{split}_precision_at_50"] = evaluation[split]["calibration"]["mean"]["precision_at_k"]
        flat[f"{split}_genre_auc_gap"] = evaluation[split]["genre_auc"]["mean_abs_gap"]
    return flat


def _log(
    name: str, cfg: ModelConfig, prep: Prepared, params: dict[str, Any], metrics: dict[str, float]
) -> str:
    """One MLflow run per experiment (local store unless MLFLOW_TRACKING_URI points elsewhere)."""
    tracking.setup_tracking(cfg)
    tags = tracking.session_tags(cfg, prep.dataset.data_version, prep.split.split_hash, f"v1.1-{name}")
    with tracking.run(f"v1.1-{name}", tags=tags) as active:
        tracking.log_params(params)
        tracking.log_metrics(metrics)
        return str(active.info.run_id)


# ---------------------------------------------------------------------------- 5.1 wider LightGBM search


def lightgbm_range_check(best_lr: float, low: float, high: float, margin: float = 0.05) -> dict[str, Any]:
    """Is the best learning rate inside the search range (not within ``margin`` of an edge, log scale)?"""
    span = np.log(high) - np.log(low)
    position = (np.log(best_lr) - np.log(low)) / span if span > 0 else 0.0
    inside = margin < position < 1 - margin
    return {
        "best_learning_rate": best_lr,
        "low": low,
        "high": high,
        "relative_log_position": float(position),
        "inside_range": bool(inside),
    }


def run_lightgbm_wide(cfg: ModelConfig, prep: Prepared, minutes: float | None = None) -> dict[str, Any]:
    """Time-capped Optuna study over the widened LightGBM space, then the comparison with the tuned MLP."""
    wide = dict(cfg.tuning.get("wide_lightgbm") or {})
    cap = float(minutes if minutes is not None else wide.get("time_cap_minutes", 20))
    data = TuningData.from_prepared(prep)  # asserts that no test movie is used
    tracking.setup_tracking(cfg)
    tags = tracking.session_tags(cfg, prep.dataset.data_version, prep.split.split_hash, "v1.1-lightgbm-wide")
    started = time.perf_counter()
    with tracking.run("v1.1-lightgbm-wide", tags=tags) as parent:
        study = run_study(
            cfg,
            "lightgbm",
            data,
            int(wide.get("n_trials", 200)),
            cap * 60,
            log_to_mlflow=True,
            label=str(wide.get("study_label", "wide-v1.1")),
        )
        summary = study_summary(study)
        params = best_params(study, "lightgbm")
        space = cfg.tuning["models"]["lightgbm"]["search_space"]["learning_rate"]
        lr_check = lightgbm_range_check(
            float(params["learning_rate"]), float(space["low"]), float(space["high"])
        )
        lgbm, lgbm_seconds = fit_model("lightgbm", params, prep, cfg.random_seed)
        lgbm_eval = evaluate_predictions(cfg, prep, model_predictions(lgbm, prep))
        _, mlp_eval = champion_setup(cfg, prep)
        lgbm_val, mlp_val = lgbm_eval["val"]["overall"]["mae"], mlp_eval["val"]["overall"]["mae"]
        result = {
            "experiment": "lightgbm-wide",
            "time_cap_minutes": cap,
            "study_seconds": round(time.perf_counter() - started, 1),
            "study": summary,
            "best_params": params,
            "learning_rate_check": lr_check,
            "best_iterations": lgbm.fit_info.get("best_iterations"),
            "lightgbm": {**lgbm_eval, "train_seconds": lgbm_seconds},
            "tuned_mlp": mlp_eval,
            "lightgbm_beats_mlp": bool(lgbm_val < mlp_val),
            "val_mae_difference_lightgbm_minus_mlp": lgbm_val - mlp_val,
            "split_hash": prep.split.split_hash,
            "mlflow_run_id": parent.info.run_id,
        }
        tracking.log_metrics(
            {
                "best_val_mae": float(summary["best_value"] or np.nan),
                "best_learning_rate": float(params["learning_rate"]),
                "lightgbm_val_mae": lgbm_val,
                "mlp_val_mae": mlp_val,
                "n_trials": float(summary["n_trials"]),
            }
        )
    out = report_dir(cfg, "lightgbm-wide")
    _study_plots(study, out)
    write_json(out / "summary.json", result)
    LOGGER.info(
        "Wider LightGBM search: %d trials, best val MAE %.5f, lr %.5f (inside range: %s); MLP %.5f",
        summary["n_trials"],
        lgbm_val,
        params["learning_rate"],
        lr_check["inside_range"],
        mlp_val,
    )
    return result


def _study_plots(study: optuna.Study, out: Path) -> list[Path]:  # pragma: no cover - plotting only
    from vibespace_model.workflows import _optuna_plots

    return _optuna_plots(study, out, "lightgbm_wide")


# ---------------------------------------------------------------------------- 5.2 calibration


def run_calibration(cfg: ModelConfig, prep: Prepared) -> dict[str, Any]:
    """Fit isotonic calibrators on the tuned MLP's validation predictions; evaluate on test; decide."""
    model, base_eval = champion_setup(cfg, prep)
    raw = model_predictions(model, prep)
    calibrator = DimensionCalibrator.fit(raw["val"], prep.Y["val"], cfg.targets, cfg.calibration)
    calibrated = {split: calibrator.transform(pred) for split, pred in raw.items()}
    cal_eval = evaluate_predictions(cfg, prep, calibrated)
    decision = adoption_decision(base_eval["test"], cal_eval["test"], cfg.calibration)
    result = {
        "experiment": "calibration",
        "method": calibrator.method,
        "fitted_on": "validation predictions of the tuned MLP (test never used for fitting)",
        "uncalibrated": base_eval,
        "calibrated": cal_eval,
        "decision": decision,
        "split_hash": prep.split.split_hash,
    }
    result["mlflow_run_id"] = _log(
        "calibration",
        cfg,
        prep,
        {"method": calibrator.method, "adopted": decision["adopt"]},
        {
            **{f"uncal_{k}": v for k, v in _headline(base_eval).items()},
            **{f"cal_{k}": v for k, v in _headline(cal_eval).items()},
        },
    )
    out = report_dir(cfg, "calibration")
    write_json(out / "summary.json", result)
    _calibration_plot(cfg, prep, raw["test"], calibrated["test"], out)
    LOGGER.info(
        "Calibration: %s (%s)", "ADOPTED" if decision["adopt"] else "not adopted", decision["reasons"]
    )
    return result


def _calibration_plot(  # pragma: no cover - plotting only
    cfg: ModelConfig, prep: Prepared, raw: np.ndarray, calibrated: np.ndarray, out: Path
) -> Path:
    import matplotlib.pyplot as plt

    from vibespace_model.calibration import binned_curve

    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True, sharey=True)
    for k, (dim, ax) in enumerate(zip(cfg.targets, axes.ravel(), strict=True)):
        for label, pred in (("uncalibrated", raw), ("isotonic", calibrated)):
            centers, means = binned_curve(
                prep.Y["test"][:, k], pred[:, k], int(cfg.calibration.get("bins", 10))
            )
            ax.plot(centers, means, marker="o", ms=3, label=label)
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
        ax.set_title(dim, fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Test reliability: mean label per predicted-score bin (10 bins)")
    fig.tight_layout()
    path = out / "reliability_test.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------- 5.4 genre dropout


def run_genre_dropout(cfg: ModelConfig, prep: Prepared, p: float | None = None) -> dict[str, Any]:
    """Tuned MLP with genre features zeroed for a random share ``p`` of the rows (training only)."""
    rate = float(p if p is not None else cfg.face_validity.get("genre_dropout_p", 0.3))
    _, base_eval = champion_setup(cfg, prep)
    if "genres" not in prep.builder.groups:
        raise ConfigError("the feature builder has no 'genres' group")
    params = {**tuned_mlp_params(cfg), "feature_dropout": {"group": "genres", "p": rate}}
    model, seconds = fit_model("mlp", params, prep, cfg.random_seed)
    drop_eval = evaluate_predictions(cfg, prep, model_predictions(model, prep))
    tol = float(cfg.face_validity.get("max_mae_increase", 0.002))
    mae_delta = drop_eval["val"]["overall"]["mae"] - base_eval["val"]["overall"]["mae"]
    gap_before = base_eval["val"]["genre_auc"]["mean_abs_gap"]
    gap_after = drop_eval["val"]["genre_auc"]["mean_abs_gap"]
    reasons = [
        f"validation MAE change {mae_delta:+.5f} (allowed <= +{tol})",
        f"mean genre-AUC gap {gap_before:.4f} -> {gap_after:.4f}",
    ]
    adopt = mae_delta <= tol and gap_after < gap_before
    result = {
        "experiment": "genre-dropout",
        "p": rate,
        "genre_columns": len(prep.builder.groups["genres"]),
        "baseline": base_eval,
        "genre_dropout": {**drop_eval, "train_seconds": seconds},
        "decision": {"adopt": bool(adopt), "reasons": reasons},
        "split_hash": prep.split.split_hash,
    }
    result["mlflow_run_id"] = _log(
        "genre-dropout",
        cfg,
        prep,
        {"p": rate, "adopted": adopt},
        {
            **{f"base_{k}": v for k, v in _headline(base_eval).items()},
            **{f"drop_{k}": v for k, v in _headline(drop_eval).items()},
        },
    )
    write_json(report_dir(cfg, "genre-dropout") / "summary.json", result)
    LOGGER.info("Genre dropout: %s (%s)", "ADOPTED" if adopt else "not adopted", "; ".join(reasons))
    return result


# ---------------------------------------------------------------------------- 5.3 fine-tuned encoder


def run_encoder_comparison(
    cfg: ModelConfig, prep: Prepared, embeddings: np.ndarray, encoder_info: dict[str, Any]
) -> dict[str, Any]:
    """Retrain the tuned MLP on fine-tuned-encoder embeddings (same rows, same split) and compare.

    ``embeddings`` must be aligned with ``prep.dataset`` rows (the labelled catalog order).
    """
    from vibespace_model.features import FeatureBuilder
    from vibespace_model.promote import baseline_val_overall
    from vibespace_model.select import validation_gate

    if embeddings.shape[0] != len(prep.dataset):
        raise ValueError(f"embeddings have {embeddings.shape[0]} rows, the dataset {len(prep.dataset)}")
    masks = prep.split.masks(prep.dataset.movie_ids)
    builder = FeatureBuilder(cfg.features, embeddings.shape[1])
    builder.fit(prep.catalog["train"], embeddings[masks["train"]])
    X = {s: builder.transform(prep.catalog[s], embeddings[masks[s]]) for s in ("train", "val", "test")}
    fine_prep = Prepared(
        dataset=prep.dataset,
        split=prep.split,
        builder=builder,
        X=X,
        Y=prep.Y,
        ids=prep.ids,
        catalog=prep.catalog,
        slice_table=prep.slice_table,
    )
    _, base_eval = champion_setup(cfg, prep)
    model, seconds = fit_model("mlp", tuned_mlp_params(cfg), fine_prep, cfg.random_seed)
    fine_preds = model_predictions(model, fine_prep)
    fine_eval = evaluate_predictions(cfg, fine_prep, fine_preds)

    from vibespace_model import bias as bias_mod

    table, overall = bias_mod.evaluate_slices(
        prep.Y["val"],
        fine_preds["val"],
        prep.catalog["val"],
        list(cfg.bias.get("slice_columns", cfg.slices)),
        cfg.bias,
        cfg.random_seed,
    )
    bias_gate = bias_mod.bias_gate(table, overall, cfg.bias)
    val_gate = validation_gate(fine_eval["val"]["overall"], baseline_val_overall(cfg, prep), cfg.gate)
    min_gain = float(cfg.encoder.get("min_val_mae_gain", 0.002))
    gain = base_eval["val"]["overall"]["mae"] - fine_eval["val"]["overall"]["mae"]
    adopt = bool(val_gate.passed and bias_gate.passed and gain >= min_gain)
    reasons = [
        f"validation gate {'passed' if val_gate.passed else 'FAILED'}",
        f"bias gate {'passed' if bias_gate.passed else 'FAILED'}",
        f"validation MAE gain {gain:+.5f} (required >= {min_gain})",
    ]
    result = {
        "experiment": "encoder",
        "encoder": encoder_info,
        "frozen_encoder": base_eval,
        "fine_tuned_encoder": {**fine_eval, "train_seconds": seconds},
        "validation_gate": val_gate.to_dict(),
        "bias_gate": bias_gate.to_dict(),
        "decision": {"adopt": adopt, "reasons": reasons, "val_mae_gain": gain},
        "split_hash": prep.split.split_hash,
    }
    result["mlflow_run_id"] = _log(
        "encoder",
        cfg,
        prep,
        {"encoder": encoder_info.get("name"), "adopted": adopt},
        {
            **{f"frozen_{k}": v for k, v in _headline(base_eval).items()},
            **{f"finetuned_{k}": v for k, v in _headline(fine_eval).items()},
        },
    )
    write_json(report_dir(cfg, "encoder") / "summary.json", result)
    LOGGER.info("Fine-tuned encoder: %s (%s)", "ADOPTED" if adopt else "not adopted", "; ".join(reasons))
    return result


def reproducibility_check(
    cfg: ModelConfig, prep: Prepared, params: dict[str, Any], family: str = "mlp"
) -> dict:
    """Train the same recipe twice with the same seed; metrics must be identical."""
    runs = []
    for _ in range(2):
        model = create_model(family, params, cfg.random_seed).fit(
            prep.X["train"], prep.Y["train"], prep.X["val"], prep.Y["val"]
        )
        runs.append(compute_metrics(prep.Y["val"], model.predict(prep.X["val"]), cfg.targets)["overall"])
    return {"runs": runs, "identical": runs[0] == runs[1]}


# ---------------------------------------------------------------------------- results table (5.7)

_ROWS: tuple[tuple[str, str, str], ...] = (
    ("champion recipe (tuned MLP, frozen encoder)", "calibration", "uncalibrated"),
    ("wider LightGBM search (best trial, retrained)", "lightgbm-wide", "lightgbm"),
    ("isotonic calibration", "calibration", "calibrated"),
    ("fine-tuned plot encoder + tuned MLP", "encoder", "fine_tuned_encoder"),
    ("genre dropout p=0.3 (tuned MLP)", "genre-dropout", "genre_dropout"),
)
_ADOPTION = {
    "lightgbm-wide": lambda s: "no (MLP stays)" if not s["lightgbm_beats_mlp"] else "beats MLP: review",
    "calibration": lambda s: "yes" if s["decision"]["adopt"] else "no",
    "encoder": lambda s: "yes" if s["decision"]["adopt"] else "no",
    "genre-dropout": lambda s: "yes" if s["decision"]["adopt"] else "no",
}


def results_rows(summaries: dict[str, dict[str, Any]], targets: list[str]) -> list[dict[str, Any]]:
    """One row per model: overall + per-dimension test MAE, range compression, genre AUC, adoption."""
    rows = []
    for label, exp, key in _ROWS:
        summary = summaries.get(exp)
        if not summary or key not in summary:
            continue
        ev = summary[key]
        row: dict[str, Any] = {"model": label, "experiment": exp}
        for split in ("val", "test"):
            for metric in ("mae", "rmse", "r2", "spearman"):
                row[f"{split}_{metric}"] = ev[split]["overall"][metric]
        row["test_range_compression"] = ev["test"]["calibration"]["mean"]["range_compression"]
        row["test_calibration_error"] = ev["test"]["calibration"]["mean"]["calibration_error"]
        row["test_precision_at_50"] = ev["test"]["calibration"]["mean"]["precision_at_k"]
        row["test_genre_auc_pred"] = ev["test"]["genre_auc"]["mean_pred_auc"]
        row["test_genre_auc_label"] = ev["test"]["genre_auc"]["mean_label_auc"]
        row["test_genre_auc_gap"] = ev["test"]["genre_auc"]["mean_abs_gap"]
        for dim in targets:
            row[f"test_mae_{dim}"] = ev["test"]["per_dimension"][dim]["mae"]
            row[f"test_rc_{dim}"] = ev["test"]["calibration"]["per_dimension"][dim]["range_compression"]
        row["adopted"] = "reference" if key == "uncalibrated" else _ADOPTION[exp](summary)
        rows.append(row)
    return rows


def write_results(cfg: ModelConfig) -> dict[str, Any]:
    """``reports/v1_1/results.{csv,md}`` + a per-dimension plot from the experiment summaries."""
    import json

    import pandas as pd

    base = cfg.reports_subdir("v1_1")
    summaries = {}
    for name in ("lightgbm-wide", "calibration", "encoder", "genre-dropout"):
        path = base / name / "summary.json"
        if path.is_file():
            summaries[name] = json.loads(path.read_text(encoding="utf-8"))
    rows = results_rows(summaries, cfg.targets)
    if not rows:
        raise ConfigError(f"no experiment summaries under {base}; run the experiments first")
    table = pd.DataFrame(rows)
    table.to_csv(base / "results.csv", index=False, lineterminator="\n", float_format="%.5f")
    head = [
        "model",
        "val_mae",
        "test_mae",
        "test_rmse",
        "test_r2",
        "test_spearman",
        "test_range_compression",
        "test_calibration_error",
        "test_precision_at_50",
        "test_genre_auc_gap",
        "adopted",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        cells = [f"{row[h]:.4f}" if isinstance(row[h], float) else str(row[h]) for h in head]
        lines.append("| " + " | ".join(cells) + " |")
    dims = ["| model | " + " | ".join(cfg.targets) + " |", "|" + "---|" * (len(cfg.targets) + 1)]
    for row in rows:
        dims.append(
            f"| {row['model']} | " + " | ".join(f"{row[f'test_mae_{d}']:.4f}" for d in cfg.targets) + " |"
        )
    rc = ["| model | " + " | ".join(cfg.targets) + " |", "|" + "---|" * (len(cfg.targets) + 1)]
    for row in rows:
        rc.append(
            f"| {row['model']} | " + " | ".join(f"{row[f'test_rc_{d}']:.3f}" for d in cfg.targets) + " |"
        )
    text = "\n".join(
        [
            "# Model 1 v1.1: results (same fixed split, seed 42)",
            "",
            "Validation decides; test is reported. Range compression = prediction std / label std",
            "(1 = no compression); calibration error = binned |mean prediction - mean label| (10 bins);",
            "precision@50 = share of the top-50 predicted movies in the true top 20%; genre-AUC gap =",
            "mean |AUC(prediction) - AUC(label)| for each dimension's reference genre.",
            "",
            *lines,
            "",
            "## Test MAE per dimension",
            "",
            *dims,
            "",
            "## Test range compression per dimension",
            "",
            *rc,
            "",
        ]
    )
    (base / "results.md").write_text(text, encoding="utf-8")
    _results_plot(table, cfg.targets, base / "results_test_mae_per_dimension.png")
    return {"rows": len(rows), "path": str(base / "results.md")}


def _results_plot(table: Any, targets: list[str], path: Path) -> Path:  # pragma: no cover - plotting only
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4.5))
    width = 0.8 / len(table)
    for i, row in enumerate(table.itertuples(index=False)):
        values = [getattr(row, f"test_mae_{d}") for d in targets]
        ax.bar(np.arange(len(targets)) + i * width, values, width, label=row.model)
    ax.set_xticks(np.arange(len(targets)) + 0.4 - width / 2, targets, rotation=30, ha="right")
    ax.set_ylabel("test MAE")
    ax.set_ylim(0.1, None)
    ax.legend(fontsize=7)
    ax.set_title("Model 1 v1.1 experiments: test MAE per DNA dimension")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
