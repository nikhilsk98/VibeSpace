"""v1.1 calibration: isotonic fit/apply/serialize, checksum, bundle compatibility, metrics, adoption rule."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from vibespace_model.calibration import (
    CALIBRATOR_FILE,
    CalibratorChecksumError,
    DimensionCalibrator,
    adoption_decision,
    binned_curve,
    calibration_error,
    calibration_report,
    precision_at_k,
    range_compression,
)
from vibespace_model.models import create_model, load_model

TARGETS = ["a", "b", "c"]


def _data(rng: np.random.Generator, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    labels = rng.uniform(0, 1, size=(n, 3))
    preds = np.clip(0.3 + 0.4 * labels + rng.normal(0, 0.05, size=(n, 3)), 0, 1)  # compressed, biased
    return preds, labels


def test_fit_transform_matches_sklearn_isotonic(rng) -> None:
    preds, labels = _data(rng)
    cal = DimensionCalibrator.fit(preds, labels, TARGETS)
    probe = np.column_stack([np.linspace(-0.2, 1.2, 50)] * 3)
    out = cal.transform(probe)
    for k in range(3):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(preds[:, k], labels[:, k])
        np.testing.assert_allclose(out[:, k], iso.predict(probe[:, k]), atol=1e-12)
        assert np.all(np.diff(out[:, k]) >= -1e-12)  # monotone
    assert out.min() >= 0 and out.max() <= 1


def test_calibration_reduces_calibration_error(rng) -> None:
    preds, labels = _data(rng, 2000)
    cal = DimensionCalibrator.fit(preds, labels, TARGETS)
    before = calibration_report(labels, preds, TARGETS)["mean"]["calibration_error"]
    after = calibration_report(labels, cal.transform(preds), TARGETS)["mean"]["calibration_error"]
    assert after < before


def test_save_load_roundtrip_and_checksum(tmp_path, rng) -> None:
    preds, labels = _data(rng)
    cal = DimensionCalibrator.fit(preds, labels, TARGETS)
    path = tmp_path / CALIBRATOR_FILE
    digest = cal.save(path)
    loaded = DimensionCalibrator.load(path, digest)
    np.testing.assert_array_equal(loaded.transform(preds), cal.transform(preds))
    assert loaded.targets == TARGETS and loaded.method == "isotonic"
    with pytest.raises(CalibratorChecksumError):
        DimensionCalibrator.load(path, "0" * 64)
    path.write_bytes(pickle.dumps({"format_version": 99}))
    with pytest.raises(ValueError, match="unsupported calibrator format"):
        DimensionCalibrator.load(path)


def test_fit_errors(rng) -> None:
    preds, labels = _data(rng)
    with pytest.raises(ValueError, match="shape mismatch"):
        DimensionCalibrator.fit(preds, labels[:, :2], TARGETS)
    with pytest.raises(ValueError, match="two rows"):
        DimensionCalibrator.fit(preds[:1], labels[:1], TARGETS)
    with pytest.raises(ValueError, match="unsupported calibration method"):
        DimensionCalibrator.fit(preds, labels, TARGETS, {"method": "platt"})
    cal = DimensionCalibrator.fit(preds, labels, TARGETS)
    with pytest.raises(ValueError, match="expected"):
        cal.transform(preds[:, :2])


def test_constant_dimension_is_handled() -> None:
    preds = np.column_stack([np.full(10, 0.4), np.linspace(0, 1, 10)])
    labels = np.column_stack([np.linspace(0, 1, 10), np.linspace(0, 1, 10)])
    cal = DimensionCalibrator.fit(preds, labels, ["x", "y"])
    out = cal.transform(np.array([[0.1, 0.5], [0.9, 0.5]]))
    assert out[0, 0] == pytest.approx(out[1, 0])  # one threshold: constant output


@pytest.mark.parametrize("family", ["baseline", "mlp"])
def test_model_bundle_with_and_without_calibrator(tmp_path, rng, family) -> None:
    X = rng.normal(size=(120, 6)).astype(np.float32)
    Y = rng.uniform(0, 1, size=(120, 3))
    params = {"hidden_sizes": [8], "max_epochs": 3, "num_threads": 1} if family == "mlp" else {}
    model = create_model(family, params).fit(X, Y, X[:30], Y[:30])
    raw = model.predict(X)

    model.save(tmp_path / "old")  # v1.0 format: no calibrator
    old = load_model(tmp_path / "old")
    assert old.calibrator is None and not (tmp_path / "old" / CALIBRATOR_FILE).exists()
    np.testing.assert_allclose(old.predict(X), raw, atol=1e-7)

    model.calibrator = DimensionCalibrator.fit(raw, Y, TARGETS)
    model.save(tmp_path / "new")
    meta = json.loads((tmp_path / "new" / "params.json").read_text())
    assert meta["calibrator"]["file"] == CALIBRATOR_FILE and len(meta["calibrator"]["sha256"]) == 64
    new = load_model(tmp_path / "new")
    np.testing.assert_allclose(new.predict(X), model.calibrator.transform(raw), atol=1e-7)
    np.testing.assert_allclose(new.predict(X, calibrated=False), raw, atol=1e-7)

    (tmp_path / "new" / CALIBRATOR_FILE).write_bytes(b"tampered")
    with pytest.raises(CalibratorChecksumError):
        load_model(tmp_path / "new")


def test_metrics_known_values() -> None:
    labels = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert range_compression(labels, labels * 0.5) == pytest.approx(0.5)
    assert np.isnan(range_compression(np.ones(4), np.arange(4.0)))
    assert calibration_error(labels, labels) == pytest.approx(0.0)
    assert calibration_error(labels, np.full(5, 0.5)) == pytest.approx(0.0)  # one bin, means equal
    assert calibration_error(np.zeros(4), np.full(4, 0.35)) == pytest.approx(0.35)
    assert np.isnan(calibration_error(np.array([]), np.array([])))
    scores = np.arange(100) / 100
    assert precision_at_k(scores, scores, k=10) == 1.0
    assert precision_at_k(scores, -scores, k=10) == 0.0
    assert np.isnan(precision_at_k(np.array([]), np.array([])))
    centers, means = binned_curve(scores, scores, bins=10)
    assert len(centers) == 10 and np.allclose(centers, means)


def test_report_and_adoption_rule(rng) -> None:
    preds, labels = _data(rng)
    report = calibration_report(labels, preds, TARGETS, {"bins": 5, "precision_k": 20, "top_share": 0.1})
    assert set(report["per_dimension"]) == set(TARGETS) and report["bins"] == 5 and report["k"] == 20
    assert set(report["mean"]) == {"range_compression", "calibration_error", "precision_at_k"}

    def ev(mae: float, ce: float) -> dict:
        return {"overall": {"mae": mae}, "calibration": {"mean": {"calibration_error": ce}}}

    assert adoption_decision(ev(0.150, 0.03), ev(0.1515, 0.01))["adopt"] is True
    assert adoption_decision(ev(0.150, 0.03), ev(0.1525, 0.01))["adopt"] is False  # MAE too much worse
    assert adoption_decision(ev(0.150, 0.03), ev(0.149, 0.04))["adopt"] is False  # calibration not better
    assert adoption_decision(ev(0.150, 0.03), ev(0.153, 0.01), {"max_mae_increase": 0.005})["adopt"] is True
