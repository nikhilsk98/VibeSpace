# Model 1 v2.1: plot-encoder fine-tune v2 and range-compression calibration

v2.1 Part B, first half: two attempts to make the Movie DNA predictor more accurate **within mapping v1**.
Every number below uses the **same fixed split** (split hash `30100836287cbcfc…`, 9,565 / 2,050 / 2,051
movies), seed 42, and the current champion recipe as the reference: tuned MLP + genre dropout
(`ci.params`), frozen `all-MiniLM-L6-v2` plot embeddings, no calibration. Validation decides; test is
reported. Owner: VibeSpace team.

Results table: [`reports/v21/results.md`](../reports/v21/results.md) (also `results.csv`), rebuilt with
`python -m vibespace_model.cli experiment --experiment report-v21`. Summaries with every metric:
`reports/v21/encoder-v2/summary.json`, `reports/v21/encoder-v2-run1/summary.json`,
`reports/v21/calibration-v2/summary.json`.

Reference: registry champion `v20261206-162846-404246b` has validation MAE 0.15485 and test MAE 0.15601. The
champion recipe retrained on the shared split gives 0.15488 / 0.15603.

## Outcome

| Change | Rule | Outcome | Decision |
|---|---|---|---|
| Plot-encoder fine-tune v2 | both gates pass **and** validation MAE improves by ≥ 0.002 | gates pass; validation MAE 0.15488 → 0.15299 (**+0.00189**) | **not adopted**: frozen encoder kept |
| Range-compression calibration (splines / quantile mapping) | calibration error and precision@50 improve, MAE at most 0.002 worse (and range compression must not get worse, see below) | no map improves calibration error and range compression together | **not adopted** |

Nothing was pushed to the registry: there is no `plot-encoder` package, the bundle has no `encoder.json`, and
training, `predict`, catalog DNA and serving keep using the frozen encoder. The guard that would enforce a
fine-tuned encoder end to end is already in place (`catalog_dna.check_encoder`, `encoder` card in the model
card).

## 1. Plot-encoder fine-tune v2

Code: [`src/vibespace_model/encoder_finetune.py`](../src/vibespace_model/encoder_finetune.py)
(`python -m vibespace_model.encoder_finetune --recipe v2`), settings in `encoder.finetune_v2`
(`configs/model_config.yaml`); comparison in
[`src/vibespace_model/accuracy_v21.py`](../src/vibespace_model/accuracy_v21.py)
(`experiment --experiment encoder-v2 --embeddings … --index … --encoder-info …`).

| Setting | Value |
|---|---|
| Base model | `sentence-transformers/all-MiniLM-L6-v2` + linear regression head on the 12 DNA labels (mean pooling, L2 normalisation, sigmoid) |
| Data | gradient steps on **training-split** plots only (9,565); validation (2,050) only for checkpoint selection and the search; test never loaded |
| Precision | mixed precision on CUDA (bf16 autocast, loss in float32; fp16 + loss scaling on GPUs without bf16; float32 on CPU) |
| Budget | up to 10 epochs, batch 32, max 256 tokens, evaluation every 150 steps, patience 6 evaluations, best checkpoint restored |
| Search | Optuna TPE (seed 42, 6 random start-up trials), median pruning, **20 trials**: encoder learning rate 5e-6–1e-4 (log), head learning rate 3e-4–5e-3 (log), epochs 1–10 |
| Device | NVIDIA laptop GPU (8 GB), CUDA 12.8 PyTorch build in a virtual environment outside the repository |

### Leakage guards

- `assert_training_rows_only` on the training frame and on **every batch** (no non-training movie reaches a
  gradient step);
- `assert_no_test_rows` on the train and validation frames of the final run and of every search trial;
- the early-stopping frame must contain only validation movies, and train and validation must not overlap;
- the comparison checks that the encoder was fine-tuned on **this** split (`split_hash` in
  `encoder_info.json`) and that the train/validation/test IDs are disjoint; the feature builder is fitted on
  training rows only.

Tests: `tests/test_encoder_finetune.py`, `tests/test_accuracy_v21.py`.

### Run 1: search scored by the text head (not adopted, kept as evidence)

The first search scored each trial by the **text head's own** validation MAE. It picked aggressive rates
(encoder 7.5e-5, head 4.5e-3; head validation MAE 0.1982 after 3 epochs, against 0.2052 in v1.1). The final
run stopped early at 6 epochs with its best checkpoint at epoch 3. The champion recipe on those embeddings was
**much worse**: validation MAE 0.16605 against 0.15488, Spearman 0.671 against 0.716.

The reason is that the encoder learns from the same training rows as the MLP. A strongly fine-tuned encoder
makes the *training* embeddings reveal their labels far more than validation and test embeddings do (final
training loss 0.009 against a validation MAE of 0.20). The MLP then fits that training-only signal and stops
early on validation. A better text head therefore does not mean a better Movie DNA model.

### Run 2: search scored by the downstream model (reported)

Each trial re-encodes the labelled plots, retrains the champion recipe on them (training rows, validation
early stopping) and returns its **validation MAE**. Pruning still uses the head's validation MAE at each
evaluation. 20 trials (14 complete, 6 pruned) took 17 minutes. Short, gentle fine-tunes won. Long or
high-rate fine-tunes were worse than the frozen encoder, for the reason above.

| | Frozen encoder (champion recipe) | Fine-tuned encoder v2 |
|---|---|---|
| Best trial | – | encoder lr 1.39e-5, head lr 4.46e-3, **1 epoch** (299 steps, 13 s) |
| Validation MAE | 0.15488 | **0.15299** (gain +0.00189) |
| Test MAE | 0.15603 | 0.15456 |
| Spearman (val / test) | 0.7155 / 0.7089 | 0.7217 / 0.7125 |
| Test range compression | 0.812 | 0.818 |
| Test calibration error / precision@50 | 0.0303 / 0.9283 | 0.0281 / 0.9367 |
| Test genre AUC of the prediction (gap to the labels) | 0.852 (0.0837) | 0.847 (0.0782) |
| Validation gate / bias gate | passed / passed | passed / passed |

Per-dimension validation MAE improves on 11 of 12 dimensions; hopefulness gets 0.0004 worse.

**Decision: not adopted.** The validation gain of +0.00189 is below the 0.002 threshold. It is also slightly
optimistic, because the best of 20 trials was chosen on that same validation MAE; the test gain is +0.00147.
Adopting would make the data pipeline, catalog DNA and serving depend on a new versioned encoder artifact for
a gain inside the threshold. The code, the search and the guards stay. The obvious next step is
cross-fitted encoders: K encoders, each fine-tuned without one fold of the training rows, so the MLP trains on
out-of-fold embeddings. That removes the effect behind run 1 and would let stronger fine-tunes help.

MLflow (local SQLite store `mlflow/mlflow.db`, not committed): fine-tune runs `v2.1-encoder-finetune`, comparison run
`v2.1-encoder-v2`. The remote server could not be used from this machine (the account cannot read the Cloud
Run service, so the proxy was refused).

## 2. Range-compression calibration

Code: `calibration.py` (methods `spline` and `quantile`, plus `dimensions` and `strength` options),
`accuracy_v21.run_calibration_v2` (`experiment --experiment calibration-v2`), settings in `calibration.v2`.
Both new maps are stored in the existing calibrator format (increasing x → y thresholds applied with
`np.interp`), so loading and serving would not change if a map were adopted.

**Trigger:** on validation, prediction std ÷ label std is below 0.8 for **intensity (0.787), hopefulness
(0.782), complexity (0.777) and inspiration (0.757)** (mean 0.816), so the step ran.

**Candidates:** monotone PCHIP spline through isotonic-smoothed bin means, and quantile mapping of the
prediction distribution onto the label distribution. Each was tried on the compressed dimensions only or on
all 12, at full strength or blended 50 % with the identity (8 candidates). Candidates were compared by
**5-fold cross-fitting inside the validation split**, so a map is never scored on the rows it was fitted on.
The selected map would be refitted on all validation predictions and judged on test.

| Candidate (cross-fitted on validation) | MAE change | calibration error | range compression |
|---|---|---|---|
| uncalibrated | – | 0.0282 | 0.816 |
| spline, all, 0.5 | +0.00085 | **0.0146** | 0.769 |
| spline, all, 1.0 | +0.00308 | 0.0050 | 0.723 |
| spline, compressed, 1.0 | +0.00130 | 0.0204 | 0.782 |
| quantile, compressed, 0.5 | +0.00051 | 0.0383 | 0.853 |
| quantile, all, 1.0 | +0.00745 | 0.0784 | **1.000** |

There is a direct trade-off. The model is already close to calibrated (calibration error 0.03). Mapping
towards the conditional mean (spline) lowers calibration error but **narrows** the range further. Stretching
the range (quantile mapping) moves predictions away from the conditional mean and raises calibration error.
No candidate improves both. The compression is mostly the normal shrinkage of a regressor with R² ≈ 0.5, not
a calibration defect.

**Decision: not adopted.** Two remarks on the rule:

- **Range compression is required not to get worse** (`require_range_improvement: true`), because this step
  exists to reduce it. Without that condition, the best map (spline, all, 0.5) would give on test: calibration
  error 0.0303 → 0.0190, MAE +0.00071, precision@50 0.9283 → 0.9283 (unchanged), range compression
  0.812 → 0.765.
- **Precision@50 cannot improve** under any strictly increasing per-dimension map, because the ranking
  within each dimension stays the same. The rule is therefore applied as "not worse"
  (`precision_rule: non_decreasing`); `strict` is available. Under a strict reading the spline map fails
  anyway (precision@50 is unchanged), so the decision is the same either way. For the same reason,
  precision@50 is not used to select between cross-fitted candidates: each fold has a different map, which
  reshuffles the ranking across folds.

## Reproduce

```bash
# GPU environment outside the repository (CUDA PyTorch), Model-Pipeline installed with -e
python -m vibespace_model.encoder_finetune --recipe v2          # search + final run -> artifacts/v21/encoder
A=artifacts/v21/encoder
.venv/bin/python -m vibespace_model.cli experiment --experiment encoder-v2 \
  --embeddings $A/plot_embeddings_finetuned.npy --index $A/plot_embeddings_finetuned_index.parquet \
  --encoder-info $A/encoder_info.json
.venv/bin/python -m vibespace_model.cli experiment --experiment calibration-v2
.venv/bin/python -m vibespace_model.cli experiment --experiment report-v21
```
