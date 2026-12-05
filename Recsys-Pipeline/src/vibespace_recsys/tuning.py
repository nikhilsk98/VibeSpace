"""Light Optuna tuning (TPE, seed 42) for both models; results go to ``configs/tuned_params.yaml``.

* Two-tower: <= 20 trials / 30 minutes, short trainings (``tuning.two_tower.max_epochs``) scored by
  validation Recall@100 on the early-stopping users. Search space: embedding size, hidden sizes,
  temperature init, learning rate, weight decay, dropout. The serving contract (C3) fixes 64-d vectors,
  so the final parameters come from the best 64-d trial; the other sizes are reported for comparison.
* Ranker: <= 30 minutes over num_leaves, learning_rate, min_data_in_leaf, feature_fraction,
  bagging_fraction, lambdarank_truncation_level, early stopping on validation NDCG@10.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import yaml

from vibespace_recsys.config import RecsysConfig

LOGGER = logging.getLogger(__name__)
CONTRACT_EMBEDDING_DIM = 64
HIDDEN_CHOICES = {"256": [256], "512-256": [512, 256], "1024-256": [1024, 256], "512-512": [512, 512]}


def _sampler(seed: int) -> optuna.samplers.TPESampler:
    return optuna.samplers.TPESampler(seed=seed)


def suggest_two_tower(trial: optuna.Trial) -> dict[str, Any]:
    """Two-tower search space."""
    return {
        "embedding_dim": trial.suggest_categorical("embedding_dim", [32, 64, 128]),
        "hidden_sizes": HIDDEN_CHOICES[trial.suggest_categorical("hidden_sizes", list(HIDDEN_CHOICES))],
        "temperature_init": trial.suggest_float("temperature_init", 0.03, 0.2, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }


def suggest_ranker(trial: optuna.Trial) -> dict[str, Any]:
    """Ranker search space."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 400, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambdarank_truncation_level": trial.suggest_int("lambdarank_truncation_level", 10, 60),
    }


def tune_two_tower(ctx: Any, n_trials: int, timeout_minutes: float, max_epochs: int) -> dict[str, Any]:
    """Run the two-tower study; returns best params (64-d), all trials and parameter importances."""
    from vibespace_recsys.features import training_examples
    from vibespace_recsys.pipeline import eval_queries
    from vibespace_recsys.two_tower import train_two_tower

    cfg: RecsysConfig = ctx.cfg
    base = cfg.two_tower_params(use_tuned=False)
    rng = np.random.default_rng(cfg.random_seed)
    p = ctx.prepared
    examples = training_examples(
        p.train,
        ctx.rows,
        ctx.dna,
        int(base["history_len"]),
        int(base["min_history"]),
        int(base["examples_per_user"]),
        rng,
    )
    users = p.users["userId"].to_numpy()
    es_users = np.sort(rng.choice(users, size=min(int(base["eval_users"]), len(users)), replace=False))
    es_queries = eval_queries(ctx, "val", es_users)
    trials: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {**base, **suggest_two_tower(trial), "max_epochs": max_epochs, "patience": 2}
        result = train_two_tower(
            ctx.movie_inputs, examples, es_queries, ctx.popularity, params, cfg.random_seed
        )
        trials.append(
            {
                "number": trial.number,
                "params": dict(trial.params),
                "value": result.best_val_recall_at_100,
                "seconds": round(result.seconds, 1),
                "best_epoch": result.best_epoch,
            }
        )
        LOGGER.info(
            "two-tower trial %d: R@100 %.4f %s", trial.number, result.best_val_recall_at_100, trial.params
        )
        return result.best_val_recall_at_100

    study = optuna.create_study(
        direction="maximize", sampler=_sampler(cfg.random_seed), study_name="two_tower"
    )
    started = time.monotonic()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_minutes * 60)
    contract = [
        t
        for t in study.trials
        if t.value is not None and t.params.get("embedding_dim") == CONTRACT_EMBEDDING_DIM
    ]
    best = max(contract, key=lambda t: float(t.value or 0.0)) if contract else study.best_trial
    best_params = {
        "embedding_dim": CONTRACT_EMBEDDING_DIM,
        "hidden_sizes": HIDDEN_CHOICES[best.params["hidden_sizes"]],
        "temperature_init": round(float(best.params["temperature_init"]), 5),
        "learning_rate": round(float(best.params["learning_rate"]), 6),
        "weight_decay": float(f"{best.params['weight_decay']:.3g}"),
        "dropout": round(float(best.params["dropout"]), 4),
    }
    return {
        "best_params": best_params,
        "best_value": float(best.value or 0.0),
        "overall_best": {"params": study.best_trial.params, "value": float(study.best_value)},
        "trials": trials,
        "importance": _importance(study),
        "minutes": round((time.monotonic() - started) / 60, 1),
        "settings": {"n_trials": n_trials, "timeout_minutes": timeout_minutes, "max_epochs": max_epochs},
    }


def tune_ranker(ctx: Any, sets: dict[str, Any], n_trials: int, timeout_minutes: float) -> dict[str, Any]:
    """Run the ranker study on prepared query sets."""
    from vibespace_recsys.ranker import predict, ranking_metrics, train_ranker

    cfg: RecsysConfig = ctx.cfg
    base = cfg.ranker_params(use_tuned=False)
    trials: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {**base, **suggest_ranker(trial)}
        t0 = time.monotonic()
        booster = train_ranker(
            sets["train"], sets["val"], params, cfg.random_seed, int(cfg.ranker["early_stopping_rounds"])
        )
        value = float(ranking_metrics(sets["val"], predict(booster, sets["val"]))["ndcg_at_10"])
        trials.append(
            {
                "number": trial.number,
                "params": dict(trial.params),
                "value": value,
                "best_iteration": int(booster.best_iteration),
                "seconds": round(time.monotonic() - t0, 1),
            }
        )
        LOGGER.info("ranker trial %d: NDCG@10 %.4f %s", trial.number, value, trial.params)
        return value

    study = optuna.create_study(direction="maximize", sampler=_sampler(cfg.random_seed), study_name="ranker")
    started = time.monotonic()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_minutes * 60)
    best = dict(study.best_params)
    best["learning_rate"] = round(float(best["learning_rate"]), 5)
    best["feature_fraction"] = round(float(best["feature_fraction"]), 4)
    best["bagging_fraction"] = round(float(best["bagging_fraction"]), 4)
    return {
        "best_params": best,
        "best_value": float(study.best_value),
        "trials": trials,
        "importance": _importance(study),
        "minutes": round((time.monotonic() - started) / 60, 1),
        "settings": {"n_trials": n_trials, "timeout_minutes": timeout_minutes},
    }


def _importance(study: optuna.Study) -> dict[str, float]:
    try:
        return {k: round(float(v), 4) for k, v in optuna.importance.get_param_importances(study).items()}
    except (RuntimeError, ValueError, ZeroDivisionError):  # too few completed trials
        return {}


def write_tuned_params(path: Path, two_tower: dict[str, Any] | None, ranker: dict[str, Any] | None) -> Path:
    """Write ``tuned_params.yaml`` (keeps the other model's entry when only one is given)."""
    current: dict[str, Any] = {}
    if path.is_file():
        current = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if two_tower is not None:
        current["two_tower"] = two_tower
    if ranker is not None:
        current["ranker"] = ranker
    header = (
        "# Tuned parameters written by `vibespace-recsys tune` (Optuna, seed 42); CI trains with these.\n"
    )
    path.write_text(header + yaml.safe_dump(current, sort_keys=True), encoding="utf-8")
    return path
