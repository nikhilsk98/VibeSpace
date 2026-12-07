# Two-tower v2.1: more users, hard negatives, recency, larger towers, tuning

v2.1 Part B, second prompt: attempts to improve Model 2 (two-tower retrieval) **on the same prepared split**
(split hash `b2c72a1124a2…`, 30,000 evaluated users, genome catalog of 13,666 movies), compared with the
registry champion `v20261205-072351-da68598`. Owner: VibeSpace team.

Results table: [`reports/v21/results.md`](../reports/v21/results.md) (also `results.csv`). Per-run summaries:
`reports/v21/two_tower/<name>.json` (+ `<name>/two_tower_report.md`), tuning study
`reports/v21/two_tower/tuning.json`, decision `reports/v21/two_tower/decision.json`. Code:
[`src/vibespace_recsys/experiments_v21.py`](../src/vibespace_recsys/experiments_v21.py)
(`python -m vibespace_recsys.experiments_v21 champion | variant | tune | report | export-full`).

## Outcome

**Not adopted.** The adoption rule is that validation Recall@100 must improve **and** the quality gates and
the bias gate must pass.

The best candidate improves validation Recall@100 by **+0.048** (0.4593 → 0.5077; test 0.4143 → 0.4620)
and passes the quality gates. It also raises NDCG@10 for **every** user group. It fails the bias gate,
because the groups that were already better served gain more and the group ratios fall below 0.8. The gate
is left unchanged. Nothing was pushed to the registry, the ONNX export and full-catalog movie vectors were
not republished, and `configs/tuned_params.yaml` keeps `two_tower: {}`. CI (`recsys-train.yml`) therefore
keeps retraining the champion recipe; it never tunes.

## What was added (all off by default; older settings train exactly as before)

| Option (`two_tower`) | What it does |
|---|---|
| `extra_train_users` | more eligible MovieLens users (≥ 20 likes), **training period only**. They are drawn from the users not in the prepared sample, so the evaluated users, the split hash and the DVC-tracked datasets do not change. Their val/test interactions are never loaded, and a check fails if they overlap the prepared users. |
| `extra_train_focus: underserved` | draw those users only from international or heavy-history users (the groups the fairness gate protects) |
| `hard_negatives`, `hard_negative_ranks`, `hard_negative_start_epoch` | near-miss negatives: every epoch, for each example, sample k movies from the model's own ranks 10–200, skipping every movie the user interacted with in training, and add them to the in-batch softmax (no logQ term) |
| `recency_half_life` | history means weighted `0.5 ** (age / half-life)` (age 0 = most recent like or skip). The value is stored in `encoder.json`, and `TwoTowerEncoder.user_input` (serving, used by the backend) applies the same weights. Bundles without it keep the plain mean. Training and serving inputs are compared for 20 users on every run (`serving_parity_max_abs_diff`). |
| `group_reweight` (α) | fairness re-weighting: loss weight `∏ share(group)^-α` over the language and history groups, mean 1 |
| larger towers | `hidden_sizes` up to `[2048, 1024]` and `[1024, 512, 256]`; **embeddings stay 64-d** (contract C3; Postgres `Vector(64)`) |

Tuning: `experiments_v21 tune`, Optuna TPE (seed 42, 10 start-up trials), median pruning, **40 trials**,
8 epochs per trial, 70,000 extra users fixed. The search covered hidden sizes, hard negatives
{0, 4, 8, 16}, recency half-life {none, 10, 20, 40}, α {0, 0.5, 1}, temperature, learning rate,
weight decay and dropout. The fairness gate was a **constraint** of the sampler: the worst group ratio on
the 5,000 early-stopping users had to be ≥ 0.8. 11 trials completed and 29 were pruned, in 56 minutes on
the GPU. No trial satisfied the constraint, so the best unconstrained trial was retrained in full.

## Results (validation unless noted; full table in `reports/v21/results.md`)

| Model | R@50 | R@100 | NDCG@10 | coverage@100 | popularity pct (top 10) | history ratio | language ratio | bias gate |
|---|---|---|---|---|---|---|---|---|
| registry champion | 0.3247 | 0.4593 | 0.1082 | 0.683 | 0.963 | 0.804 | 0.834 | pass |
| champion recipe retrained here | 0.3264 | 0.4632 | 0.1103 | 0.676 | 0.964 | 0.791 | 0.803 | FAIL |
| + 70k extra users (100k) | 0.3463 | 0.4841 | 0.1205 | 0.538 | 0.964 | 0.783 | 0.764 | FAIL |
| + 8 hard negatives | 0.3535 | 0.4909 | 0.1229 | 0.511 | 0.966 | 0.795 | 0.764 | FAIL |
| + recency (half-life 20) | 0.3668 | 0.5026 | 0.1317 | 0.601 | 0.963 | 0.772 | 0.750 | FAIL |
| + recency, α = 1 | 0.3190 | 0.4515 | 0.1051 | 0.488 | 0.971 | 0.858 | 0.869 | pass |
| **tuned** (2048-1024, 16 hard negatives, half-life 10) | **0.3732** | **0.5077** | **0.1358** | 0.703 | 0.953 | 0.716 | 0.746 | FAIL |
| tuned + α = 0.5 | 0.3646 | 0.4985 | 0.1304 | 0.686 | 0.952 | 0.683 | 0.692 | FAIL |
| tuned, extra users from under-served groups | 0.3632 | 0.4997 | 0.1290 | **0.776** | 0.950 | 0.756 | 0.739 | FAIL |

Test Recall@100 of the tuned model is 0.4620, against 0.4143 for the champion. Tuned training took
17 epochs (best epoch 13) in 15 minutes on the GPU, with 1.19M training examples.

### Why the bias gate fails although every group improves

Validation NDCG@10 per group:

| Group | Champion | Tuned | Change |
|---|---|---|---|
| light history | 0.1299 | 0.1647 | +27% |
| medium history | 0.0899 | 0.1246 | +39% |
| heavy history | 0.1045 | 0.1179 | +13% |
| English | 0.1093 | 0.1379 | +26% |
| international | 0.0911 | 0.1029 | +13% |

The gate compares group means as a ratio (smaller / larger ≥ 0.8). The champion itself passes only narrowly
(0.804), and even the champion recipe retrained on this machine fails (0.791). Every change that makes the
model more accurate helps light-history and English-language users most. The mitigations behave as follows:

- **Loss re-weighting** closes the gap only by lowering every group. α = 1 passes the gate, but its
  Recall@100 of 0.4515 is below the champion.
- **The popularity penalty** (the built-in mitigation) makes the history ratio worse (0.716 → 0.523 at
  λ = 0.1).
- **Drawing extra users from under-served groups** improves coverage most (0.776) and the history ratio a
  little (0.756), but not enough.

Whether a model that is better for every group should be blocked by a ratio gate is a policy question for
the team. It was not changed here. One alternative would be to gate on "no group gets worse than the
champion" in addition to the ratio.

## Full-catalog export (ready, not used)

`experiments_v21 export-full --model-dir <model> --catalog-dna <C2 parquet> --out <dir>` builds a serving
folder with the same ONNX user tower and movie vectors for every C1 catalog movie. The movie-tower inputs
come from the trained input spec, the catalog plot embeddings and the catalog DNA (labels, or Model 1
predictions elsewhere). The published C2 table covers only the 13,666 genome movies, so a full-catalog DNA
table was produced locally with the Model 1 champion (`predict-catalog` on `catalog_full`, not published):
61,306 movies (13,666 labels, 47,640 predictions). A trial export of the retrained baseline gave 61,306
vectors. The 13,666 genome movies' vectors were identical to the trained ones (cosine 1.0), and ONNX parity
was 3e-7.

## Reproduce

```bash
cd Recsys-Pipeline   # the venv's torch 2.15 wheel uses the GPU when one is present
.venv/bin/python -m vibespace_recsys.experiments_v21 champion
.venv/bin/python -m vibespace_recsys.experiments_v21 variant --name users100k --set extra_train_users=70000
.venv/bin/python -m vibespace_recsys.experiments_v21 tune --trials 40 --minutes 120 --epochs 8 \
  --set extra_train_users=70000
.venv/bin/python -m vibespace_recsys.experiments_v21 variant --name tuned --set extra_train_users=70000 \
  --set 'hidden_sizes=[2048,1024]' --set hard_negatives=16 --set recency_half_life=10 \
  --set temperature_init=0.04248 --set learning_rate=0.000604 --set weight_decay=0.000126 --set dropout=0.1296
.venv/bin/python -m vibespace_recsys.experiments_v21 report --candidate tuned
```
