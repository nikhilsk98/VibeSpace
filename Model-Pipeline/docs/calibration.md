# Per-dimension calibration (Model 1 v1.1, audit F11)

The end-to-end audit found that the Movie DNA predictor **compresses its range**: low label values are
over-predicted and high ones under-predicted (e.g. Inception's realism label 0.12 was predicted 0.75). v1.1
tests whether a per-dimension calibration step fixes this without hurting accuracy.

## Method

- Module: [`src/vibespace_model/calibration.py`](../src/vibespace_model/calibration.py).
- One **isotonic** (monotone, non-decreasing) regression per DNA dimension maps the model's clipped output
  to a calibrated score in [0, 1].
- Fitted on the **validation** predictions of the model family being trained (the tuned MLP). The test split
  is never used to fit anything; it is only used for the adoption decision below.
- Storage: `model/calibrator.pkl` inside the bundle (plain lists of thresholds, no scikit-learn objects), with
  its SHA-256 in `model/params.json` (`calibrator.sha256`) and in the bundle's `checksums.sha256`. The
  checksum is verified before the file is read; a tampered file stops loading.
- Applied inside Model-Pipeline's own API: `DnaModel.predict(X)` returns calibrated scores whenever the loaded
  model carries a calibrator (`predict(X, calibrated=False)` gives the raw output). The serving code in
  `Deployment/` loads models with `vibespace_model.models.load_model`, so it would pick the calibrator up
  without any change. Bundles without a calibrator (every v1.0 champion) load and predict exactly as before.
- CI: `calibration.enabled` in `configs/model_config.yaml` switches calibrator fitting on in `ci-run` (train
  step) and records it in the model card (`calibration`). It is **off**, following the decision below.

## Metrics (test split, 2,051 movies)

| Metric | Definition |
|---|---|
| MAE, RMSE, R², Spearman | as everywhere in the pipeline, mean over the 12 dimensions |
| Range-compression ratio | std(prediction) / std(label) per dimension (1 = same spread, < 1 = compressed) |
| Binned calibration error | 10 equal-width bins of the predicted score; count-weighted mean of \|mean prediction − mean label\| |
| Precision@50 | share of the 50 highest-predicted movies whose label is in the true top 20% |

## Adoption rule and result

Adopt only if the mean calibration error improves **and** mean MAE gets worse by at most 0.002.

| Test metric (mean of 12) | Uncalibrated (champion recipe) | Isotonic | Change |
|---|---|---|---|
| MAE | 0.15631 | 0.15886 | **+0.00255** |
| RMSE | 0.20289 | 0.20078 | −0.00211 |
| R² | 0.5005 | 0.5109 | +0.0104 |
| Spearman | 0.7082 | 0.7073 | −0.0009 |
| Calibration error | 0.0328 | 0.0138 | **−0.0190** |
| Range compression | 0.813 | 0.729 | −0.084 |
| Precision@50 | 0.935 | 0.930 | −0.005 |

**Decision: not adopted.** Calibration error falls by 58%, but MAE rises by 0.00255, more than the allowed
0.002. Isotonic regression fits the conditional **mean** (a squared-error criterion), so it lowers RMSE and
raises R² while it moves scores towards the bin means, which raises the absolute error and compresses the
range further (0.81 → 0.73). It removes the bias per score level, not the compression. The calibrator code,
tests and the switch stay in place; full numbers in
[`reports/v1_1/calibration/summary.json`](../reports/v1_1/calibration/summary.json), reliability curves in
[`reports/v1_1/calibration/reliability_test.png`](../reports/v1_1/calibration/reliability_test.png).

Reproduce:

```bash
.venv/bin/python -m vibespace_model.cli experiment --experiment calibration
```

## Notes

- Because the calibrator is fitted on validation, a calibrated model's **validation** MAE is in-sample for the
  calibrator (0.1539 vs 0.1541 raw); that is why the adoption rule uses test. If calibration is switched on
  later, the champion rule (which compares validation MAE) would be slightly optimistic for calibrated
  candidates; fitting the calibrator on a separate slice of the training data (cross-fitted predictions)
  avoids that and is the suggested follow-up.
- A rank-preserving alternative that targets the compression itself (for example a per-dimension linear
  stretch of the score distribution towards the label distribution, or quantile mapping) is the other
  suggested follow-up; it would trade a little MAE for spread rather than for calibration error.
