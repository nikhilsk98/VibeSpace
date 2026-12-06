"""Model 1 accuracy work for v2.1: plot-encoder fine-tune v2 and range-compression calibration.

``python -m vibespace_model.cli experiment --experiment <name>`` with ``<name>`` one of:

- ``encoder-v2``: the **current champion recipe** (tuned MLP + genre dropout, ``ci.params``) retrained on
  plot embeddings from the v2 fine-tuned encoder (``encoder_finetune --recipe v2``) and compared with the
  same recipe on the frozen encoder, on the same fixed split. Adopted only if the validation gate and the
  bias gate pass **and** validation MAE improves by at least ``encoder.min_val_mae_gain`` (0.002).
- ``calibration-v2``: if the champion recipe's validation range compression (prediction std / label std)
  is below ``calibration_v2.trigger_ratio`` (0.8) on any dimension, per-dimension monotone splines and
  quantile mapping (optionally only on the compressed dimensions, optionally blended towards the identity)
  are compared by K-fold cross-fitting **inside the validation split**; the selected map is refitted on all
  validation predictions and judged on test with the adoption rule (calibration error and precision@50 not
  worse / better, MAE at most 0.002 worse).
- ``report-v21``: ``reports/v21/results.{csv,md}`` from the two summaries.

Every experiment writes ``reports/v21/<name>/summary.json`` and logs one MLflow run (local store unless the
remote server is reachable). Test rows are never used for fitting or selection.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from vibespace_model import tracking
from vibespace_model.calibration import DimensionCalibrator, calibration_report
from vibespace_model.config import ModelConfig
from vibespace_model.errors import ConfigError, LeakageError
from vibespace_model.evaluate import write_json
from vibespace_model.experiments import _headline, evaluate_predictions, model_predictions
from vibespace_model.train import Prepared, fit_model

LOGGER = logging.getLogger(__name__)
EXPERIMENTS_V21: tuple[str, ...] = ("encoder-v2", "calibration-v2")


def report_dir_v21(cfg: ModelConfig, name: str | None = None) -> Path:
    """``reports/v21[/<name>]`` (under ``reports/sample`` for sample runs)."""
    path = cfg.reports_subdir("v21") / name if name else cfg.reports_subdir("v21")
    path.mkdir(parents=True, exist_ok=True)
    return path


def champion_recipe_params(cfg: ModelConfig) -> dict[str, Any]:
    """The current champion recipe: tuned MLP parameters incl. the adopted v1.1 genre dropout."""
    if cfg.ci.get("family") != "mlp" or "params" not in cfg.ci:
        raise ConfigError("ci.family must be 'mlp' with ci.params set (the tuned champion parameters)")
    return dict(cfg.ci["params"])


# ---------------------------------------------------------------------------- leakage guards


def assert_encoder_matches_split(info: dict[str, Any], prep: Prepared) -> None:
    """The fine-tuned encoder must come from the same split, so its training rows are this split's train rows.

    An encoder fine-tuned on another split may have seen current validation or test movies in gradient steps.
    """
    if not info.get("finetuned"):
        return
    if info.get("split_hash") != prep.split.split_hash:
        raise LeakageError(
            f"the fine-tuned encoder was trained on split {str(info.get('split_hash'))[:12]}, this run uses "
            f"{prep.split.split_hash[:12]}: its training rows may include validation/test movies"
        )
    n_train = int(info.get("train_movies", 0))
    if n_train > len(prep.ids["train"]):
        raise LeakageError(
            f"the fine-tuned encoder saw {n_train} training movies, "
            f"the split has only {len(prep.ids['train'])}"
        )


def assert_disjoint_splits(prep: Prepared) -> None:
    """Train, validation and test movie IDs must not overlap."""
    ids = {k: set(np.asarray(v).tolist()) for k, v in prep.ids.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        both = ids[a] & ids[b]
        if both:
            raise LeakageError(f"{len(both)} movies are in both {a} and {b}")


def with_embeddings(cfg: ModelConfig, prep: Prepared, embeddings: np.ndarray) -> Prepared:
    """``prep`` with features rebuilt from ``embeddings`` (aligned with ``prep.dataset`` rows).

    The feature builder is fitted on training rows only, exactly like the champion pipeline.
    """
    from vibespace_model.features import FeatureBuilder

    if embeddings.shape[0] != len(prep.dataset):
        raise ValueError(f"embeddings have {embeddings.shape[0]} rows, the dataset {len(prep.dataset)}")
    masks = prep.split.masks(prep.dataset.movie_ids)
    builder = FeatureBuilder(cfg.features, embeddings.shape[1])
    builder.fit(prep.catalog["train"], embeddings[masks["train"]])
    X = {s: builder.transform(prep.catalog[s], embeddings[masks[s]]) for s in ("train", "val", "test")}
    return Prepared(
        dataset=prep.dataset,
        split=prep.split,
        builder=builder,
        X=X,
        Y=prep.Y,
        ids=prep.ids,
        catalog=prep.catalog,
        slice_table=prep.slice_table,
    )


def _log(
    name: str, cfg: ModelConfig, prep: Prepared, params: dict[str, Any], metrics: dict[str, float]
) -> str:
    tracking.setup_tracking(cfg)
    tags = tracking.session_tags(cfg, prep.dataset.data_version, prep.split.split_hash, f"v2.1-{name}")
    with tracking.run(f"v2.1-{name}", tags=tags) as active:
        tracking.log_params(params)
        tracking.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        return str(active.info.run_id)


def _gates(cfg: ModelConfig, prep: Prepared, val_pred: np.ndarray, val_overall: dict[str, float]) -> tuple:
    from vibespace_model import bias as bias_mod
    from vibespace_model.promote import baseline_val_overall
    from vibespace_model.select import validation_gate

    table, overall = bias_mod.evaluate_slices(
        prep.Y["val"],
        val_pred,
        prep.catalog["val"],
        list(cfg.bias.get("slice_columns", cfg.slices)),
        cfg.bias,
        cfg.random_seed,
    )
    return (
        validation_gate(val_overall, baseline_val_overall(cfg, prep), cfg.gate),
        bias_mod.bias_gate(table, overall, cfg.bias),
    )


# ---------------------------------------------------------------------------- encoder v2


def encoder_decision(
    frozen_val_mae: float, finetuned_val_mae: float, val_gate_ok: bool, bias_gate_ok: bool, min_gain: float
) -> dict[str, Any]:
    """Adopt only if both gates pass and validation MAE improves by at least ``min_gain``."""
    gain = frozen_val_mae - finetuned_val_mae
    adopt = bool(val_gate_ok and bias_gate_ok and gain >= min_gain)
    return {
        "adopt": adopt,
        "val_mae_gain": gain,
        "min_val_mae_gain": min_gain,
        "reasons": [
            f"validation gate {'passed' if val_gate_ok else 'FAILED'}",
            f"bias gate {'passed' if bias_gate_ok else 'FAILED'}",
            f"validation MAE gain {gain:+.5f} (required >= {min_gain})",
        ],
    }


def run_encoder_v2(
    cfg: ModelConfig,
    prep: Prepared,
    embeddings: np.ndarray,
    encoder_info: dict[str, Any],
    registry_champion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Champion recipe on frozen vs v2 fine-tuned plot embeddings (same split, same seed); decide."""
    assert_disjoint_splits(prep)
    assert_encoder_matches_split(encoder_info, prep)
    params = champion_recipe_params(cfg)

    frozen_model, frozen_seconds = fit_model("mlp", params, prep, cfg.random_seed)
    frozen_preds = model_predictions(frozen_model, prep)
    frozen_eval = {**evaluate_predictions(cfg, prep, frozen_preds), "train_seconds": frozen_seconds}

    fine_prep = with_embeddings(cfg, prep, embeddings)
    fine_model, fine_seconds = fit_model("mlp", params, fine_prep, cfg.random_seed)
    fine_preds = model_predictions(fine_model, fine_prep)
    fine_eval = {**evaluate_predictions(cfg, fine_prep, fine_preds), "train_seconds": fine_seconds}

    val_gate, bias_gate = _gates(cfg, fine_prep, fine_preds["val"], fine_eval["val"]["overall"])
    decision = encoder_decision(
        frozen_eval["val"]["overall"]["mae"],
        fine_eval["val"]["overall"]["mae"],
        val_gate.passed,
        bias_gate.passed,
        float(cfg.encoder.get("min_val_mae_gain", 0.002)),
    )
    result = {
        "experiment": "encoder-v2",
        "recipe": "champion recipe (ci.params: tuned MLP + genre dropout)",
        "encoder": {k: v for k, v in encoder_info.items() if k != "search"},
        "search": encoder_info.get("search"),
        "registry_champion": registry_champion,
        "frozen_encoder": frozen_eval,
        "fine_tuned_encoder": fine_eval,
        "validation_gate": val_gate.to_dict(),
        "bias_gate": bias_gate.to_dict(),
        "decision": decision,
        "split_hash": prep.split.split_hash,
        "leakage_checks": [
            "train/val/test movie IDs disjoint",
            "encoder fine-tuned on this split (split hash checked); only training movies in gradient steps",
            "feature builder fitted on training rows only; validation only for early stopping",
            "test used only for reporting",
        ],
    }
    result["mlflow_run_id"] = _log(
        "encoder-v2",
        cfg,
        prep,
        {"encoder": encoder_info.get("name"), "adopted": decision["adopt"], "recipe": "champion"},
        {
            **{f"frozen_{k}": v for k, v in _headline(frozen_eval).items()},
            **{f"finetuned_{k}": v for k, v in _headline(fine_eval).items()},
            "val_mae_gain": decision["val_mae_gain"],
        },
    )
    write_json(report_dir_v21(cfg, "encoder-v2") / "summary.json", result)
    LOGGER.info("Encoder v2: %s (%s)", "ADOPTED" if decision["adopt"] else "not adopted", decision["reasons"])
    return result


# ---------------------------------------------------------------------------- calibration v2


def compressed_dimensions(
    labels: np.ndarray, preds: np.ndarray, targets: list[str], ratio: float
) -> list[str]:
    """Dimensions whose prediction std / label std is below ``ratio``."""
    out = []
    for j, dim in enumerate(targets):
        label_std = float(np.std(labels[:, j]))
        if label_std > 0 and float(np.std(preds[:, j])) / label_std < ratio:
            out.append(dim)
    return out


def calibration_candidates(cv2: dict[str, Any], compressed: list[str]) -> list[dict[str, Any]]:
    """Every (method, dimensions, strength) combination to compare."""
    out = []
    for method in cv2.get("methods", ["spline", "quantile"]):
        for scope in cv2.get("scopes", ["compressed", "all"]):
            for strength in cv2.get("strengths", [0.5, 1.0]):
                spec: dict[str, Any] = {"method": method, "strength": float(strength), "scope": scope}
                spec["dimensions"] = list(compressed) if scope == "compressed" else None
                out.append(spec)
    return out


def _cal_metrics(labels: np.ndarray, preds: np.ndarray, targets: list[str], cfg: dict[str, Any]) -> dict:
    report = calibration_report(labels, preds, targets, cfg)
    return {
        "mae": float(np.abs(preds - labels).mean()),
        "calibration_error": report["mean"]["calibration_error"],
        "precision_at_k": report["mean"]["precision_at_k"],
        "range_compression": report["mean"]["range_compression"],
    }


def cross_fit(
    preds: np.ndarray,
    labels: np.ndarray,
    targets: list[str],
    spec: dict[str, Any],
    cfg: dict,
    folds: int,
    seed: int,
) -> np.ndarray:
    """Out-of-fold calibrated predictions in one split (each fold mapped by a calibrator fit on the rest)."""
    rng = np.random.default_rng(seed)
    fold_of = rng.permutation(len(preds)) % folds
    out = np.empty_like(preds, dtype=float)
    for f in range(folds):
        hold = fold_of == f
        cal = DimensionCalibrator.fit(preds[~hold], labels[~hold], targets, {**cfg, **spec})
        out[hold] = cal.transform(preds[hold])
    return out


def select_calibration(
    rows: list[dict[str, Any]],
    base: dict[str, float],
    max_mae_increase: float,
    require_range_improvement: bool = True,
) -> dict[str, Any] | None:
    """Lowest cross-fitted calibration error among the candidates that may be adopted.

    A candidate must keep MAE within the tolerance and lower the calibration error and, with
    ``require_range_improvement`` (default), must not make range compression worse: this step exists to fix
    range compression. Precision@k is *not* compared here: the cross-fitted predictions come from a different
    map per fold, which reshuffles rankings across folds, whereas the single strictly increasing map that is
    finally adopted cannot change any ranking; precision@k is checked on test with that single map.
    """
    ok = [
        r
        for r in rows
        if r["cv"]["mae"] - base["mae"] <= max_mae_increase
        and r["cv"]["calibration_error"] < base["calibration_error"]
        and (not require_range_improvement or r["cv"]["range_compression"] >= base["range_compression"])
    ]
    return min(ok, key=lambda r: r["cv"]["calibration_error"]) if ok else None


def calibration_v2_decision(before: dict[str, float], after: dict[str, float], cfg: dict[str, Any]) -> dict:
    """Adoption rule on test: calibration error better, precision@k better (or equal, see below), MAE <= +tol.

    Per-dimension maps that are strictly increasing cannot change any ranking, so precision@k is unchanged by
    construction; ``precision_rule: non_decreasing`` (default) therefore accepts equality, ``strict``
    demands a
    real improvement (which only a map with ties, i.e. a worse ranking, could change).
    """
    tol = float(cfg.get("max_mae_increase", 0.002))
    rule = str(cfg.get("precision_rule", "non_decreasing"))
    ce_ok = after["calibration_error"] < before["calibration_error"]
    p_delta = after["precision_at_k"] - before["precision_at_k"]
    p_ok = p_delta > 1e-12 if rule == "strict" else p_delta >= -1e-12
    mae_delta = after["mae"] - before["mae"]
    rc_rule = bool(cfg.get("require_range_improvement", True))
    rc_ok = not rc_rule or after["range_compression"] >= before["range_compression"]
    adopt = bool(ce_ok and p_ok and rc_ok and mae_delta <= tol)
    return {
        "adopt": adopt,
        "precision_rule": rule,
        "calibration_error_before": before["calibration_error"],
        "calibration_error_after": after["calibration_error"],
        "precision_before": before["precision_at_k"],
        "precision_after": after["precision_at_k"],
        "mae_delta": mae_delta,
        "max_mae_increase": tol,
        "reasons": [
            f"mean calibration error {before['calibration_error']:.4f} -> {after['calibration_error']:.4f} "
            f"({'improved' if ce_ok else 'not improved'})",
            f"mean precision@k {before['precision_at_k']:.4f} -> {after['precision_at_k']:.4f} "
            f"({'ok' if p_ok else 'not ok'} under the '{rule}' rule)",
            f"mean MAE change {mae_delta:+.5f} (allowed <= +{tol})",
            f"mean range compression {before['range_compression']:.3f} -> {after['range_compression']:.3f}"
            + (f" ({'not worse' if rc_ok else 'WORSE'})" if rc_rule else " (not required)"),
        ],
    }


def run_calibration_v2(cfg: ModelConfig, prep: Prepared, embeddings_label: str = "frozen encoder") -> dict:
    """Range-compression calibration of the champion recipe (fitted on validation, judged on test)."""
    assert_disjoint_splits(prep)
    cv2 = {**cfg.calibration, **(cfg.calibration.get("v2") or {})}
    trigger = float(cv2.get("trigger_ratio", 0.8))
    folds, tol = int(cv2.get("folds", 5)), float(cv2.get("max_mae_increase", 0.002))
    model, _ = fit_model("mlp", champion_recipe_params(cfg), prep, cfg.random_seed)
    raw = model_predictions(model, prep)
    val_rc = calibration_report(prep.Y["val"], raw["val"], cfg.targets, cfg.calibration)["per_dimension"]
    compressed = compressed_dimensions(prep.Y["val"], raw["val"], cfg.targets, trigger)
    out = report_dir_v21(cfg, "calibration-v2")
    result: dict[str, Any] = {
        "experiment": "calibration-v2",
        "base": f"champion recipe ({embeddings_label})",
        "trigger_ratio": trigger,
        "val_range_compression": {d: val_rc[d]["range_compression"] for d in cfg.targets},
        "compressed_dimensions": compressed,
        "split_hash": prep.split.split_hash,
    }
    if not compressed:
        result["decision"] = {"adopt": False, "reasons": [f"no dimension below {trigger} on validation"]}
        write_json(out / "summary.json", result)
        return result

    base_val = _cal_metrics(prep.Y["val"], raw["val"], cfg.targets, cfg.calibration)
    rows = []
    for spec in calibration_candidates(cv2, compressed):
        oof = cross_fit(raw["val"], prep.Y["val"], cfg.targets, spec, cfg.calibration, folds, cfg.random_seed)
        rows.append({"spec": spec, "cv": _cal_metrics(prep.Y["val"], oof, cfg.targets, cfg.calibration)})
    rc_rule = bool(cv2.get("require_range_improvement", True))
    chosen = select_calibration(rows, base_val, tol, rc_rule)
    best_ce = select_calibration(rows, base_val, tol, require_range_improvement=False)
    result["best_without_range_rule"] = best_ce
    result.update({"cv_folds": folds, "validation_uncalibrated": base_val, "candidates": rows})
    uncal_eval = evaluate_predictions(cfg, prep, raw)
    result["uncalibrated"] = uncal_eval
    if chosen is None:
        result["selected"] = None
        result["decision"] = {
            "adopt": False,
            "reasons": [
                "no candidate lowered the calibration error with MAE within tolerance"
                + (" without making range compression worse" if rc_rule else "")
                + " (cross-fitted on validation)",
                (
                    f"best calibration-error candidate ignoring range compression: {best_ce['spec']} "
                    f"(CV calibration error {best_ce['cv']['calibration_error']:.4f}, range compression "
                    f"{best_ce['cv']['range_compression']:.3f} vs {base_val['range_compression']:.3f})"
                )
                if best_ce
                else "no candidate lowered the calibration error within the MAE tolerance at all",
            ],
        }
        metrics = {f"uncal_{k}": v for k, v in _headline(uncal_eval).items()}
        if best_ce:  # informational: what the best calibration-error map would do on test
            spec = {k: v for k, v in best_ce["spec"].items() if k != "scope"}
            cal = DimensionCalibrator.fit(raw["val"], prep.Y["val"], cfg.targets, {**cfg.calibration, **spec})
            before = _cal_metrics(prep.Y["test"], raw["test"], cfg.targets, cfg.calibration)
            after = _cal_metrics(prep.Y["test"], cal.transform(raw["test"]), cfg.targets, cfg.calibration)
            result["informational_best_without_range_rule"] = {
                "method": cal.method,
                "test_before": before,
                "test_after": after,
                "rule_ignoring_range": calibration_v2_decision(
                    before, after, {**cv2, "max_mae_increase": tol, "require_range_improvement": False}
                ),
            }
    else:
        spec = {k: v for k, v in chosen["spec"].items() if k != "scope"}
        calibrator = DimensionCalibrator.fit(
            raw["val"], prep.Y["val"], cfg.targets, {**cfg.calibration, **spec}
        )
        calibrated = {split: calibrator.transform(pred) for split, pred in raw.items()}
        cal_eval = evaluate_predictions(cfg, prep, calibrated)
        before = _cal_metrics(prep.Y["test"], raw["test"], cfg.targets, cfg.calibration)
        after = _cal_metrics(prep.Y["test"], calibrated["test"], cfg.targets, cfg.calibration)
        result.update(
            {
                "selected": chosen,
                "calibrator_method": calibrator.method,
                "calibrated": cal_eval,
                "test_before": before,
                "test_after": after,
                "decision": calibration_v2_decision(before, after, {**cv2, "max_mae_increase": tol}),
            }
        )
        _range_plot(cfg, prep, raw["test"], calibrated["test"], out)
        metrics = {
            **{f"uncal_{k}": v for k, v in _headline(uncal_eval).items()},
            **{f"cal_{k}": v for k, v in _headline(cal_eval).items()},
        }
    result["mlflow_run_id"] = _log(
        "calibration-v2",
        cfg,
        prep,
        {
            "selected": json.dumps(chosen["spec"]) if chosen else "none",
            "compressed": ",".join(compressed),
            "adopted": result["decision"]["adopt"],
        },
        metrics,
    )
    write_json(out / "summary.json", result)
    LOGGER.info("Calibration v2: %s", result["decision"])
    return result


def _range_plot(  # pragma: no cover - plotting only
    cfg: ModelConfig, prep: Prepared, raw: np.ndarray, cal: np.ndarray, out: Path
) -> Path:
    import matplotlib.pyplot as plt

    labels = prep.Y["test"]
    x = np.arange(len(cfg.targets))
    rc = lambda p: [float(np.std(p[:, j]) / np.std(labels[:, j])) for j in range(len(cfg.targets))]  # noqa: E731
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(x - 0.2, rc(raw), 0.4, label="uncalibrated")
    ax.bar(x + 0.2, rc(cal), 0.4, label="calibrated")
    ax.axhline(float(cfg.calibration.get("v2", {}).get("trigger_ratio", 0.8)), color="k", lw=0.8, ls="--")
    ax.set_xticks(x, cfg.targets, rotation=30, ha="right")
    ax.set_ylabel("test prediction std / label std")
    ax.legend()
    fig.tight_layout()
    path = out / "range_compression_test.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------- results table


def _row(label: str, ev: dict[str, Any], targets: list[str], adopted: str) -> dict[str, Any]:
    row: dict[str, Any] = {"model": label}
    for split in ("val", "test"):
        for metric in ("mae", "spearman"):
            row[f"{split}_{metric}"] = ev[split]["overall"][metric]
        row[f"{split}_range_compression"] = ev[split]["calibration"]["mean"]["range_compression"]
        row[f"{split}_calibration_error"] = ev[split]["calibration"]["mean"]["calibration_error"]
        row[f"{split}_precision_at_50"] = ev[split]["calibration"]["mean"]["precision_at_k"]
        row[f"{split}_genre_auc_pred"] = ev[split]["genre_auc"]["mean_pred_auc"]
        row[f"{split}_genre_auc_gap"] = ev[split]["genre_auc"]["mean_abs_gap"]
    for dim in targets:
        row[f"val_mae_{dim}"] = ev["val"]["per_dimension"][dim]["mae"]
        row[f"test_mae_{dim}"] = ev["test"]["per_dimension"][dim]["mae"]
        row[f"val_rc_{dim}"] = ev["val"]["calibration"]["per_dimension"][dim]["range_compression"]
    row["adopted"] = adopted
    return row


def results_rows_v21(summaries: dict[str, dict[str, Any]], targets: list[str]) -> list[dict[str, Any]]:
    """Reference row + one row per v2.1 candidate."""
    rows = []
    enc, cal = summaries.get("encoder-v2"), summaries.get("calibration-v2")
    if enc:
        rows.append(_row("champion recipe, frozen encoder", enc["frozen_encoder"], targets, "reference"))
        rows.append(
            _row(
                "champion recipe, fine-tuned encoder v2",
                enc["fine_tuned_encoder"],
                targets,
                "yes" if enc["decision"]["adopt"] else "no",
            )
        )
    run1 = summaries.get("encoder-v2-run1")
    if run1:
        rows.append(
            _row("fine-tuned encoder v2, run 1 (head-MAE search)", run1["fine_tuned_encoder"], targets, "no")
        )
    if cal and cal.get("calibrated"):
        if not enc:
            rows.append(_row("champion recipe, uncalibrated", cal["uncalibrated"], targets, "reference"))
        rows.append(
            _row(
                f"calibration v2: {cal['calibrator_method']}",
                cal["calibrated"],
                targets,
                "yes" if cal["decision"]["adopt"] else "no",
            )
        )
    return rows


def _calibration_lines(cal: dict[str, Any] | None) -> list[str]:
    """Test before/after of the calibration candidates (selected, or the best one ignoring range)."""
    if not cal:
        return []
    lines = [
        "## Calibration v2 on test",
        "",
        f"Compressed dimensions on validation (< {cal['trigger_ratio']}): "
        + (", ".join(cal["compressed_dimensions"]) or "none"),
        "",
    ]
    shown = []
    if cal.get("test_after"):
        shown.append((f"selected: {cal['calibrator_method']}", cal["test_before"], cal["test_after"]))
    info = cal.get("informational_best_without_range_rule")
    if info:
        shown.append(
            (
                f"best ignoring range (informational): {info['method']}",
                info["test_before"],
                info["test_after"],
            )
        )
    if shown:
        lines += [
            "| map | MAE | calibration error | precision@50 | range compression |",
            "|---|---|---|---|---|",
        ]
        for label, b, a in shown:
            lines.append(
                f"| {label} | {b['mae']:.5f} → {a['mae']:.5f} | {b['calibration_error']:.4f} → "
                f"{a['calibration_error']:.4f} | {b['precision_at_k']:.4f} → {a['precision_at_k']:.4f} | "
                f"{b['range_compression']:.3f} → {a['range_compression']:.3f} |"
            )
        lines.append("")
    return lines


def write_results_v21(cfg: ModelConfig) -> dict[str, Any]:
    """``reports/v21/results.{csv,md}``."""
    import pandas as pd

    base = report_dir_v21(cfg)
    summaries = {}
    for name in (*EXPERIMENTS_V21, "encoder-v2-run1"):
        path = base / name / "summary.json"
        if path.is_file():
            summaries[name] = json.loads(path.read_text(encoding="utf-8"))
    rows = results_rows_v21(summaries, cfg.targets)
    if not rows:
        raise ConfigError(f"no v2.1 experiment summaries under {base}; run the experiments first")
    table = pd.DataFrame(rows)
    table.to_csv(base / "results.csv", index=False, lineterminator="\n", float_format="%.5f")
    head = [
        "model",
        "val_mae",
        "test_mae",
        "val_spearman",
        "test_spearman",
        "val_range_compression",
        "test_range_compression",
        "test_calibration_error",
        "test_precision_at_50",
        "test_genre_auc_pred",
        "test_genre_auc_gap",
        "adopted",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(f"{row[h]:.4f}" if isinstance(row[h], float) else str(row[h]) for h in head)
            + " |"
        )
    dims = ["| model | " + " | ".join(cfg.targets) + " |", "|" + "---|" * (len(cfg.targets) + 1)]
    for row in rows:
        dims.append(
            f"| {row['model']} | " + " | ".join(f"{row[f'val_mae_{d}']:.4f}" for d in cfg.targets) + " |"
        )
    rc = ["| model | " + " | ".join(cfg.targets) + " |", "|" + "---|" * (len(cfg.targets) + 1)]
    for row in rows:
        rc.append(
            f"| {row['model']} | " + " | ".join(f"{row[f'val_rc_{d}']:.3f}" for d in cfg.targets) + " |"
        )
    decisions = []
    for name, summary in summaries.items():
        if name == "encoder-v2-run1":
            continue
        decisions.append(
            f"- **{name}**: {'adopted' if summary['decision']['adopt'] else 'not adopted'}; "
            + "; ".join(summary["decision"]["reasons"])
        )
    text = "\n".join(
        [
            "# Model 1 v2.1: results (same fixed split, seed 42)",
            "",
            "Validation decides; test is reported. Range compression = prediction std / label std (1 = same",
            "spread); calibration error = binned |mean prediction - mean label| (10 bins);",
            "precision@50 = share of the top-50 predicted movies in the true top 20%; genre AUC = AUC of",
            "the prediction for each dimension's reference genre (gap = |AUC(prediction) - AUC(label)|).",
            "",
            *lines,
            "",
            "## Decisions",
            "",
            *decisions,
            "",
            *_calibration_lines(summaries.get("calibration-v2")),
            "## Validation MAE per dimension",
            "",
            *dims,
            "",
            "## Validation range compression per dimension",
            "",
            *rc,
            "",
        ]
    )
    (base / "results.md").write_text(text, encoding="utf-8")
    return {"rows": len(rows), "path": str(base / "results.md")}
