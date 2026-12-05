# Hyperparameter tuning

Optuna TPE sampler, seed 42 (`vibespace_recsys.tuning`, `python -m vibespace_recsys tune`). Every trial
is logged to MLflow as a nested run of `tuning_two_tower` / `tuning_ranker`; the full studies are in
[`reports/tuning/`](../reports/tuning/). The result goes to `configs/tuned_params.yaml`, which CI uses
(CI never runs Optuna).

## Two-tower (≤ 20 trials, 30-minute cap)

Search space: embedding size {32, 64, 128}, hidden sizes {256, 512-256, 1024-256, 512-512}, temperature
init 0.03–0.2 (log), learning rate 3e-4–3e-3 (log), weight decay 1e-6–1e-2 (log), dropout 0–0.3. Each trial
trains for at most 6 epochs (patience 2) and is scored by validation Recall@100 on the 5,000 early-stopping
users.

* 20 trials in 18.1 minutes. Best trial overall (and best 64-d trial): 0.4541 after 6 epochs
  (hidden 512-512, learning rate 3.6e-4, dropout 0.016, weight decay 1.0e-4, temperature init 0.143).
  The defaults reach about 0.446 after 6 epochs.
* Parameter importance: learning rate 0.51, dropout 0.38, weight decay 0.08, temperature init 0.02,
  hidden sizes 0.01, embedding size 0.004. The embedding size hardly matters, so the contract size (64,
  C3) costs nothing.
* **Decision:** trained to convergence (up to 40 epochs, early stopping), the best trial reaches validation
  Recall@100 **0.4555**, below the defaults in `recsys_config.yaml` (**0.4622**). The short-budget search
  favours settings that converge fast, not the best final model. The defaults are kept
  (`two_tower: {}` in `tuned_params.yaml`). A longer search with full-length trials is a follow-up.

## Ranker (30-minute cap, at most 40 trials)

Search space: num_leaves 15–127 (log), learning rate 0.01–0.2 (log), min_data_in_leaf 20–400 (log),
feature_fraction 0.5–1.0, bagging_fraction 0.5–1.0, lambdarank_truncation_level 10–60; early stopping (50
rounds) on validation NDCG@10.

* 40 trials in 7.5 minutes (on the candidates of the tuning-run two-tower model). Best validation NDCG@10
  0.1745 (num_leaves 28, learning rate 0.036, min_data_in_leaf 237, feature_fraction 0.865,
  bagging_fraction 0.865, truncation level 47).
* Parameter importance: feature_fraction 0.32, min_data_in_leaf 0.32, learning rate 0.18, truncation level
  0.07, bagging_fraction 0.06, num_leaves 0.04.
* On the champion two-tower model's candidates the tuned ranker reaches 0.1724 (defaults: 0.1723); the
  tuned parameters are used.
