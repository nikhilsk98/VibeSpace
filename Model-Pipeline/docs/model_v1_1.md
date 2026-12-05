# Model 1 v1.1: wider search, calibration, plot-encoder fine-tune, genre dropout, catalog DNA

What changed in the Movie DNA predictor for Phase 4, how each experiment was run, and what was adopted.
Every experiment uses the **same fixed split** (split hash `30100836287cbcfc…`, 9,565 / 2,050 / 2,051
movies), seed 42, and the same reference: the **v1.0 champion recipe** (tuned MLP on the frozen
`all-MiniLM-L6-v2` plot embeddings + metadata, no calibration). Validation decides; test is reported.
Owner: VibeSpace team.

## Results

Full table (per-dimension MAE and range compression included):
[`reports/v1_1/results.md`](../reports/v1_1/results.md) (also `results.csv` and
`results_test_mae_per_dimension.png`), rebuilt with
`python -m vibespace_model.cli experiment --experiment report`.

| model | val_mae | test_mae | test_rmse | test_r2 | test_spearman | test_range_compression | test_calibration_error | test_precision_at_50 | test_genre_auc_gap | adopted |
|---|---|---|---|---|---|---|---|---|---|---|
| champion recipe (tuned MLP, frozen encoder) | 0.1541 | 0.1563 | 0.2029 | 0.5005 | 0.7082 | 0.8133 | 0.0328 | 0.9350 | 0.0880 | reference |
| wider LightGBM search (best trial, retrained) | 0.1631 | 0.1640 | 0.2030 | 0.4998 | 0.6985 | 0.6677 | 0.0156 | 0.9017 | 0.1001 | no (MLP stays) |
| isotonic calibration | 0.1539 | 0.1589 | 0.2008 | 0.5109 | 0.7073 | 0.7286 | 0.0138 | 0.9300 | 0.0875 | no |
| fine-tuned plot encoder + tuned MLP | 0.1532 | 0.1550 | 0.2018 | 0.5059 | 0.7099 | 0.8207 | 0.0308 | 0.9433 | 0.0757 | no |
| genre dropout p=0.3 (tuned MLP) | 0.1549 | 0.1560 | 0.2024 | 0.5029 | 0.7089 | 0.8117 | 0.0303 | 0.9283 | 0.0837 | yes |

The calibrated row's validation MAE is in-sample for the calibrator (it is fitted on validation), which is
why the calibration decision uses test.

Reference v1.0 champion in the registry: `v20261123-005112-62822a4`, validation MAE 0.15417, test MAE
0.15635. The retrained reference on this machine gives 0.15412 / 0.15631 (Linux PyTorch build; the
difference is float rounding, as documented for Docker in README §6).

## Adoption decisions

| Change | Rule | Outcome | Decision |
|---|---|---|---|
| Wider LightGBM search (5.1) | informational: does LightGBM now beat the tuned MLP? | 12 trials in 20 min; best `learning_rate` 0.0111, inside the range; validation MAE 0.16312 vs MLP 0.15412 | MLP stays the family |
| Isotonic calibration (5.2) | mean calibration error improves **and** test MAE worse by ≤ 0.002 | calibration error 0.0328 → 0.0138, MAE **+0.00255** | **not adopted** ([`calibration.md`](calibration.md)) |
| Fine-tuned plot encoder (5.3) | both gates pass **and** validation MAE improves by ≥ 0.002 | gates pass, validation MAE gain **+0.00092** | **not adopted**: frozen encoder kept |
| Genre dropout p = 0.3 (5.4) | validation MAE worse by ≤ 0.002 **and** genre-AUC gap shrinks | MAE +0.00076, gap 0.0829 → 0.0797 (test: MAE −0.00028, gap 0.0880 → 0.0837) | **adopted**: `ci.params.feature_dropout` |
| Dry run reads the real champion (5.5) | audit F14 | rule exercised against `v20261123-005112-62822a4` | adopted (default for `--dry-run`) |
| Full-catalog DNA (5.6) | contract C2 | published, SHA-256 verified | adopted ([`catalog_dna_contract.md`](catalog_dna_contract.md)) |

The adopted v1.1 recipe (tuned MLP + genre dropout) reaches the registry the normal way: `model-train` in CI
retrains it, the gates and the champion rule decide, and the new catalog DNA is published automatically. A
local `ci-run --dry-run` against the real champion gave validation MAE 0.15488 vs 0.15417 (+0.00071, within the
0.002 tolerance) → "promoted" (dry run only; nothing was written to GCP).

## 5.1 Wider LightGBM search

`configs/tuning.yaml`: `learning_rate` now 0.002–0.2 (log; was 0.01–0.2) and up to **5,000** trees (was
2,000) with early stopping (50 rounds on validation L1); every other range unchanged. The study
(`experiment --experiment lightgbm-wide`) is its own Optuna study (`lightgbm-30100836287c-seed42-wide-v1.1`,
TPE seed 42, 10 random start-up trials) capped at **20 minutes**, every trial a nested MLflow run under
`v1.1-lightgbm-wide` (run `fa279be5…`). The best configuration was then retrained on the training rows and
compared with the tuned MLP on the same split.

| Item | Value |
|---|---|
| Trials | 12 complete in the 20-minute cap (10 random start-up + 2 TPE), 22 min including the two retrains |
| Best trial | #11: `learning_rate` **0.0111**, `num_leaves` 24, `max_depth` 6, `min_child_samples` 55, `subsample` 0.907, `colsample_bytree` 0.687, `reg_alpha` 0.191, `reg_lambda` 1.1e-4 |
| Best `learning_rate` inside the range? | **yes**: relative log position 0.37 (0 = 0.002, 1 = 0.2); trials at 0.0029–0.0047 were all worse |
| Trees chosen by early stopping | 768–1,780 per dimension (well below the 5,000 cap) |
| LightGBM (retrained best), validation / test MAE | 0.16312 / 0.16396 |
| Tuned MLP (same split), validation / test MAE | **0.15412 / 0.15631** |
| Does LightGBM beat the MLP? | **no**: 5.8% worse on validation MAE and worse on all 12 dimensions |

The v1.0 limitation ("best learning rate at the bottom of the range") is closed: with the wider range the
optimum is in the interior, and the very slow learning rates did not help. The 20-minute study is shorter
than the v1.0 55-minute LightGBM search (24 trials, best 0.16266), so its best value is a little higher; the
conclusion (the MLP stays the model family) does not depend on that. Plots:
`reports/v1_1/lightgbm-wide/optuna_lightgbm_wide_*.png`.

## 5.3 Plot-encoder fine-tune

Code: [`src/vibespace_model/encoder_finetune.py`](../src/vibespace_model/encoder_finetune.py)
(`python -m vibespace_model.encoder_finetune`), comparison: `experiment --experiment encoder`.

| Setting | Value |
|---|---|
| Base model | `sentence-transformers/all-MiniLM-L6-v2` (the only pretrained model allowed in VibeSpace) |
| Model | encoder → mean pooling over the attention mask → L2 normalisation → linear head → sigmoid (12 DNA scores) |
| Loss | Huber (δ = 0.1), the 12 dimensions averaged |
| Data | **training split only** for gradient steps (9,565 plots); validation (2,050) only to pick the checkpoint (no gradients); test never loaded |
| Optimiser | AdamW, encoder learning rate 2e-5, head learning rate 1e-3, linear warm-up over 10% of the steps then linear decay, weight decay 0.01, gradient clipping 1.0 |
| Budget | max 3 epochs, batch 32, max 256 tokens, evaluation every 100 steps, best checkpoint restored; 60-minute cap |
| Device | CUDA (an NVIDIA GPU with a CUDA 12.8 PyTorch 2.11 build, in a virtual environment outside the repository); 3 epochs took 79 s |
| Seed | 42 |

**Leakage guard:** `assert_training_rows_only` runs on the full training frame and on **every batch**;
it fails if any movie outside the training split reaches a gradient step. The early-stopping frame must
contain only validation movies, train and validation must not overlap, and the test split is never read.
Tests cover all four failures on a tiny in-memory encoder (`tests/test_encoder_finetune.py`).

**Re-encoding:** the encode path reproduces the data pipeline's frozen vectors exactly (max difference
2.4e-7 on 500 movies before fine-tuning). After fine-tuning, all 13,666 labelled plots were re-encoded in the
row order of `plot_embeddings_index.parquet`, and the tuned MLP was retrained on them with the tuned
parameters (no new Optuna).

| | Frozen encoder (v1.0) | Fine-tuned encoder |
|---|---|---|
| Text-only head, validation MAE | – | 0.2052 (step 800 of 897) |
| Tuned MLP, validation MAE | 0.15412 | 0.15320 |
| Tuned MLP, test MAE | 0.15631 | 0.15500 |
| Test R² / Spearman | 0.5005 / 0.7082 | 0.5059 / 0.7099 |
| Test range compression | 0.813 | 0.821 |
| Test genre-AUC gap | 0.0880 | 0.0757 |
| Validation gate / bias gate | passed / passed | passed / passed |

**Decision: not adopted.** The gain on validation MAE is +0.00092, below the required 0.002. The fine-tuned
encoder is better on every metric, but by a margin within the noise of a retrain, and adopting it would make
every plot encoder in the system (data pipeline, serving, catalog DNA) depend on a new versioned artifact.
Nothing was pushed to the registry (no `plot-encoder` package), the bundle has no `encoder.json`, and the
model card records the frozen encoder (`encoder.finetuned = false`). The code, the comparison and the guard
stay for a later attempt (more epochs or a larger encoder are the obvious next steps: validation MAE was
still falling at the end of epoch 3).

A first run used one learning rate (2e-5) for the encoder **and** the new head: the randomly initialised
head barely moved in 3 epochs (validation MAE 0.2319, close to the mean baseline), so the head got its own
learning rate (1e-3); both runs are in the local MLflow store
(`artifacts/v1_1/mlflow-encoder`, runs `a079a31e…` and `fdca7992…`).

## 5.4 Genre dropout (audit F12)

The audit found that predictions separate genres more sharply than the labels do (the model leans on the
genre features). The experiment trains the tuned MLP with the **genre multi-hot columns set to 0 for a
random 30% of the rows of every training batch** (its own seeded generator; inference unchanged).

Genre face validity ([`src/vibespace_model/face_validity.py`](../src/vibespace_model/face_validity.py)):
for each DNA dimension a reference genre (`face_validity.genre_map`: energy → action, intensity → thriller,
pace → action, humor → comedy, darkness → horror, hopefulness → family, emotional_intensity → drama,
romance → romance, suspense → thriller, complexity → mystery, realism → documentary, inspiration → history);
ROC AUC of the label and of the prediction for "movie has that genre"; the gap is prediction AUC − label AUC.

| | v1.0 recipe | Genre dropout |
|---|---|---|
| Validation MAE | 0.15412 | 0.15488 (+0.00076) |
| Test MAE | 0.15631 | 0.15603 (−0.00028) |
| Validation mean genre-AUC gap | 0.0829 | 0.0797 |
| Test mean genre-AUC gap | 0.0880 | 0.0837 |

On test the prediction AUC is above the label AUC for all 12 dimensions with the v1.0 recipe (e.g. humor
0.978 vs 0.892, romance 0.970 vs 0.848, energy 0.972 vs 0.883), which confirms F12.

**Decision: adopted** (MAE within +0.002 and the gap shrinks). `configs/model_config.yaml` →
`ci.params.feature_dropout: {group: genres, p: 0.3}`; `train.fit_model` resolves the group to the genre
columns of the fitted feature builder. The effect is modest (gap −4%); genre dependence is mostly in the
labels' own genre correlation and in the data, not only in the model.

## 5.5 Champion rule in dry runs (audit F14)

Before v1.1, `ci-run --dry-run` used an empty local registry folder, so the "first model becomes champion"
branch always ran and the real comparison was never exercised. Now a dry run first mirrors the **real**
champion pointer and its verified bundle into the local folder through a `ReadOnlyBackend` (every write
raises), then runs the unchanged promotion rule against it. `--champion-source local` (or
`registry.dry_run_champion_source: local`) keeps the old behaviour for `act` runs without credentials and for
the offline tests. Tests: a fake champion that is much better blocks promotion, a worse one allows it, and
the fake "real" registry is byte-identical afterwards (`tests/test_dry_run_champion.py`).

## Reproduce everything

```bash
cd Model-Pipeline
.venv/bin/python -m vibespace_model.cli experiment --experiment lightgbm-wide      # 20-minute Optuna study
.venv/bin/python -m vibespace_model.cli experiment --experiment calibration
.venv/bin/python -m vibespace_model.cli experiment --experiment genre-dropout
# encoder fine-tune: needs `transformers` (not part of requirements.txt) and ideally a GPU; a separate venv
# with a CUDA build of PyTorch (use the CPU wheel index, or plain PyPI on Apple Silicon, without a GPU):
# any NVIDIA GPU with a CUDA 12.8 or newer PyTorch build; the virtual environment lives outside the repository
GPU_VENV=/path/outside/the/repo/gpu-venv
python3.11 -m venv "$GPU_VENV"
"$GPU_VENV"/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
grep -v '^torch==' requirements.txt | "$GPU_VENV"/bin/pip install -r /dev/stdin transformers==4.48.3
"$GPU_VENV"/bin/pip install --no-deps -e .
"$GPU_VENV"/bin/python -m vibespace_model.encoder_finetune --device cuda
E=artifacts/v1_1/encoder
.venv/bin/python -m vibespace_model.cli experiment --experiment encoder \
  --embeddings $E/plot_embeddings_finetuned.npy --index $E/plot_embeddings_finetuned_index.parquet \
  --encoder-info $E/encoder_info.json
.venv/bin/python -m vibespace_model.cli experiment --experiment report               # results table
.venv/bin/python -m vibespace_model.cli ci-run --dry-run                              # rule vs real champion
.venv/bin/python -m vibespace_model.cli predict-catalog --publish                     # contract C2
```

MLflow: every experiment is a run in the local store `mlflow/mlflow.db` (experiment `vibespace-movie-dna`;
the hosted `vibespace-mlflow` service of Part 4 did not exist yet). Run IDs are in each
`reports/v1_1/<experiment>/summary.json` (`mlflow_run_id`).
