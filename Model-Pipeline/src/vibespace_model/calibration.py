"""Per-dimension calibration of Movie DNA predictions (audit F11 and v2.1 range compression).

Methods: ``isotonic`` (v1.1), and since v2.1 ``spline`` (monotone PCHIP through binned means) and
``quantile`` (quantile mapping of the prediction distribution onto the label distribution), optionally
restricted to some dimensions and blended towards the identity (``strength``). All three are saved in the same
threshold format, so serving and loading are unchanged.

One monotone (isotonic) map per DNA dimension is fitted on the **validation** predictions of the model being
trained (never on test) and applied after the model's own [0, 1] clipping. The fitted maps are stored as
plain threshold arrays (``x`` -> ``y``, linear interpolation between thresholds, clipped outside), which is
exactly what scikit-learn's ``IsotonicRegression(out_of_bounds="clip").predict`` computes, so loading a
calibrator needs only NumPy (no scikit-learn version coupling between training and serving).

The calibrator lives inside the saved model folder as ``calibrator.pkl``; its SHA-256 is recorded in the
model's ``params.json`` and verified before the file is unpickled, and the bundle's ``checksums.sha256``
covers it as well. Models saved without a calibrator load and predict exactly as before.

This module also holds the calibration metrics used for the adoption decision: range-compression ratio,
binned calibration error and precision@k.
"""

from __future__ import annotations

import hashlib
import pickle  # noqa: S403  (only files whose SHA-256 was verified are unpickled)
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CALIBRATOR_FILE = "calibrator.pkl"
FORMAT_VERSION = 1
# isotonic (v1.1); spline and quantile (v2.1): all stored as increasing x -> y threshold arrays (np.interp)
METHODS: tuple[str, ...] = ("isotonic", "spline", "quantile")


class CalibratorChecksumError(ValueError):
    """``calibrator.pkl`` does not match the SHA-256 recorded with the model."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class DimensionCalibrator:
    """Isotonic map per output dimension, applied column by column."""

    targets: list[str]
    thresholds: list[tuple[np.ndarray, np.ndarray]]
    method: str = "isotonic"

    @classmethod
    def fit(
        cls,
        predictions: np.ndarray,
        labels: np.ndarray,
        targets: Sequence[str],
        cfg: dict[str, Any] | None = None,
    ) -> DimensionCalibrator:
        """Fit one increasing map per column (``cfg``: method, dimensions, strength, knots, quantiles)."""
        predictions, labels = np.asarray(predictions, float), np.asarray(labels, float)
        if predictions.shape != labels.shape or predictions.shape[1] != len(targets):
            raise ValueError(
                f"shape mismatch: {predictions.shape} vs {labels.shape} for {len(targets)} targets"
            )
        if len(predictions) < 2:
            raise ValueError("at least two rows are needed to fit a calibrator")
        cfg = cfg or {}
        method = str(cfg.get("method", "isotonic"))
        if method not in METHODS:
            raise ValueError(f"unsupported calibration method '{method}' (one of {', '.join(METHODS)})")
        dims = cfg.get("dimensions")
        selected = set(targets) if dims is None else set(dims)
        unknown = selected - set(targets)
        if unknown:
            raise ValueError(f"calibration dimensions not in the targets: {sorted(unknown)}")
        strength = float(cfg.get("strength", 1.0))
        if not 0.0 < strength <= 1.0:
            raise ValueError(f"calibration strength must be in (0, 1], got {strength}")

        thresholds = []
        for k, dim in enumerate(targets):
            if dim not in selected:
                thresholds.append((np.array([0.0, 1.0]), np.array([0.0, 1.0])))  # identity
                continue
            x, y = _fit_map(method, predictions[:, k], labels[:, k], cfg)
            if strength < 1.0:  # partial map: blend towards the identity
                y = strength * y + (1.0 - strength) * x
            thresholds.append((x, np.clip(y, 0.0, 1.0)))
        name = (
            method
            if dims is None and strength == 1.0
            else f"{method}(strength={strength:g}, dims={len(selected)})"
        )
        return cls(list(targets), thresholds, name)

    def transform(self, predictions: np.ndarray) -> np.ndarray:
        """Calibrated scores in [0, 1], same shape as ``predictions``."""
        predictions = np.asarray(predictions, float)
        if predictions.ndim != 2 or predictions.shape[1] != len(self.thresholds):
            raise ValueError(f"expected (n, {len(self.thresholds)}) predictions, got {predictions.shape}")
        columns = [
            np.interp(predictions[:, k], x, y) if len(x) > 1 else np.full(len(predictions), y[0])
            for k, (x, y) in enumerate(self.thresholds)
        ]
        return np.clip(np.column_stack(columns), 0.0, 1.0)

    def save(self, path: Path) -> str:
        """Write ``calibrator.pkl`` (plain lists and arrays only); return its SHA-256."""
        payload = {
            "format_version": FORMAT_VERSION,
            "method": self.method,
            "targets": list(self.targets),
            "thresholds": [(x.tolist(), y.tolist()) for x, y in self.thresholds],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(payload, handle, protocol=4)
        return _sha256(path)

    @classmethod
    def load(cls, path: Path, expected_sha256: str | None = None) -> DimensionCalibrator:
        """Verify the SHA-256 (when given), then read a file written by :meth:`save`."""
        if expected_sha256 is not None:
            actual = _sha256(path)
            if actual != expected_sha256:
                raise CalibratorChecksumError(
                    f"{path.name}: SHA-256 {actual} does not match the recorded {expected_sha256}"
                )
        with path.open("rb") as handle:
            payload = pickle.load(handle)  # noqa: S301  (checksum verified above)
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported calibrator format {payload.get('format_version')}")
        thresholds = [(np.asarray(x, float), np.asarray(y, float)) for x, y in payload["thresholds"]]
        return cls(list(payload["targets"]), thresholds, str(payload["method"]))


# ---------------------------------------------------------------------------- map fitting (v2.1)


def _strictly_increasing(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Make ``x`` strictly increasing (``np.interp`` needs it) by nudging ties upwards."""
    out = np.asarray(x, float).copy()
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + eps
    return out


def _with_anchors(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extend a map to the full [0, 1] input range by linear extrapolation of its end segments.

    Without this, ``np.interp`` would hold the end values flat outside the fitted range, which compresses the
    extremes again (the opposite of what range-compression calibration is for).
    """
    if x[0] > 0.0 and len(x) > 1:
        slope = (y[1] - y[0]) / max(x[1] - x[0], 1e-9)
        x, y = np.r_[0.0, x], np.r_[y[0] - slope * x[0], y]
    if x[-1] < 1.0 and len(x) > 1:
        slope = (y[-1] - y[-2]) / max(x[-1] - x[-2], 1e-9)
        x, y = np.r_[x, 1.0], np.r_[y, y[-1] + slope * (1.0 - x[-1])]
    return x, np.clip(y, 0.0, 1.0)


def _fit_map(
    method: str, pred: np.ndarray, label: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Increasing threshold arrays (x, y) for one dimension."""
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression  # fitting only; loading/applying needs NumPy only

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        iso.fit(pred, label)
        return np.asarray(iso.X_thresholds_, float), np.asarray(iso.y_thresholds_, float)
    if method == "quantile":
        # quantile mapping: the q-th quantile of the predictions goes to the q-th quantile of the labels
        probs = np.linspace(0.0, 1.0, int(cfg.get("quantiles", 101)))
        x = _strictly_increasing(np.quantile(pred, probs))
        y = np.maximum.accumulate(np.quantile(label, probs))
        return _with_anchors(x, y)
    # spline: monotone cubic (PCHIP) through the isotonic-smoothed means of equal-count prediction bins
    from scipy.interpolate import PchipInterpolator
    from sklearn.isotonic import IsotonicRegression

    knots = int(cfg.get("knots", 12))
    order = np.argsort(pred, kind="stable")
    groups = [g for g in np.array_split(order, min(knots, len(order))) if len(g)]
    bx = np.array([pred[g].mean() for g in groups])
    by = np.array([label[g].mean() for g in groups])
    by = IsotonicRegression(increasing=True).fit_transform(bx, by)
    bx = _strictly_increasing(bx)
    by = _strictly_increasing(by, 1e-7)  # strictly increasing knots keep the map rank-preserving
    grid = np.linspace(bx[0], bx[-1], int(cfg.get("grid", 101)))
    return _with_anchors(grid, PchipInterpolator(bx, by)(grid))


# ---------------------------------------------------------------------------- metrics


def range_compression(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Prediction std / label std (1.0 = same spread; below 1 = compressed towards the mean)."""
    label_std = float(np.std(labels))
    return float(np.std(predictions)) / label_std if label_std > 0 else float("nan")


def binned_curve(
    labels: np.ndarray, predictions: np.ndarray, bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Mean prediction and mean label of every non-empty equal-width bin of the predicted score."""
    idx = np.clip((np.asarray(predictions) * bins).astype(int), 0, bins - 1)
    centers, means = [], []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            centers.append(float(np.mean(predictions[mask])))
            means.append(float(np.mean(labels[mask])))
    return np.asarray(centers), np.asarray(means)


def calibration_error(labels: np.ndarray, predictions: np.ndarray, bins: int = 10) -> float:
    """Binned calibration error: count-weighted mean |mean prediction - mean label| over score bins."""
    labels, predictions = np.asarray(labels, float), np.asarray(predictions, float)
    idx = np.clip((predictions * bins).astype(int), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.sum() * abs(predictions[mask].mean() - labels[mask].mean())
    return float(total / len(labels)) if len(labels) else float("nan")


def precision_at_k(labels: np.ndarray, predictions: np.ndarray, k: int = 50, top_share: float = 0.2) -> float:
    """Share of the ``k`` highest-predicted movies whose label is in the true top ``top_share``."""
    labels, predictions = np.asarray(labels, float), np.asarray(predictions, float)
    if len(labels) == 0:
        return float("nan")
    k = min(k, len(labels))
    threshold = np.quantile(labels, 1.0 - top_share)
    top = np.argsort(-predictions, kind="stable")[:k]
    return float(np.mean(labels[top] >= threshold))


def calibration_report(
    labels: np.ndarray, predictions: np.ndarray, targets: Sequence[str], cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Range compression, binned calibration error and precision@k per dimension and their means."""
    cfg = cfg or {}
    bins, k, share = (
        int(cfg.get("bins", 10)),
        int(cfg.get("precision_k", 50)),
        float(cfg.get("top_share", 0.2)),
    )
    per_dim = {}
    for j, dim in enumerate(targets):
        y, p = labels[:, j], predictions[:, j]
        per_dim[dim] = {
            "range_compression": range_compression(y, p),
            "calibration_error": calibration_error(y, p, bins),
            "precision_at_k": precision_at_k(y, p, k, share),
        }
    keys = ("range_compression", "calibration_error", "precision_at_k")
    mean = {m: float(np.nanmean([per_dim[d][m] for d in targets])) for m in keys}
    return {"per_dimension": per_dim, "mean": mean, "bins": bins, "k": k, "top_share": share}


def adoption_decision(
    uncalibrated: dict[str, Any], calibrated: dict[str, Any], cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Adopt only if the mean calibration error improves and mean MAE is at most ``max_mae_increase`` worse.

    Both arguments are evaluation dicts with ``overall`` (from ``compute_metrics``) and ``calibration``
    (from :func:`calibration_report`), normally on the test split.
    """
    tol = float((cfg or {}).get("max_mae_increase", 0.002))
    ce_before = uncalibrated["calibration"]["mean"]["calibration_error"]
    ce_after = calibrated["calibration"]["mean"]["calibration_error"]
    mae_delta = calibrated["overall"]["mae"] - uncalibrated["overall"]["mae"]
    adopt = ce_after < ce_before and mae_delta <= tol
    return {
        "adopt": bool(adopt),
        "calibration_error_before": ce_before,
        "calibration_error_after": ce_after,
        "mae_delta": mae_delta,
        "max_mae_increase": tol,
        "reasons": [
            f"mean calibration error {ce_before:.4f} -> {ce_after:.4f} "
            f"({'improved' if ce_after < ce_before else 'not improved'})",
            f"mean MAE change {mae_delta:+.5f} (allowed <= +{tol})",
        ],
    }
