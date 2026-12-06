"""v2.1 two-tower improvements, compared with the champion on the same split.

``python -m vibespace_recsys.experiments_v21 <action>``:

- ``champion``: pull the registry champion (read-only) and evaluate it on the prepared validation/test
  queries (same users, same split hash) -> ``reports/v21/two_tower/champion.json``;
- ``variant --name N [--set key=value ...]``: train the two-tower with the given settings over the
  ``recsys_config.yaml`` defaults (full training, early stopping, gates, bias check, ONNX export and parity)
  -> ``artifacts/v21/<N>/`` and ``reports/v21/two_tower/<N>.json``;
- ``tune [--trials 40] [--minutes 120] [--epochs 6] [--set ...]``: Optuna (TPE, seed 42, median pruning)
  over the v2.1 search space with the ``--set`` values fixed -> ``reports/v21/two_tower/tuning.json``;
- ``report``: ``reports/v21/results.{md,csv}`` and the adoption decision.

Adoption rule (prompt): validation Recall@100 better than the champion's on the same split, and the
two-tower quality gates and bias gate pass. Embeddings stay 64-d (contract C3, ``Vector(64)`` in Postgres).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from vibespace_recsys.config import RecsysConfig, load_config
from vibespace_recsys.evaluate import retrieval_metrics, topk_from_scores
from vibespace_recsys.features import user_inputs

LOGGER = logging.getLogger(__name__)
CONTRACT_EMBEDDING_DIM = 64
HIDDEN_CHOICES_V21 = {
    "512-256": [512, 256],
    "1024-512": [1024, 512],
    "1024-512-256": [1024, 512, 256],
    "2048-1024": [2048, 1024],
}
ROW_METRICS = (
    "recall_at_50",
    "recall_at_100",
    "ndcg_at_10",
    "coverage_at_100",
    "mean_popularity_pct_top10",
)


def reports_v21(cfg: RecsysConfig) -> Path:
    """``reports/v21/two_tower``."""
    path = cfg.paths.reports_dir / "v21" / "two_tower"
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_sets(items: list[str] | None) -> dict[str, Any]:
    """``key=value`` pairs; values parsed as JSON when possible (``hidden_sizes=[1024,512]``)."""
    out: dict[str, Any] = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        if not key or not _:
            raise ValueError(f"--set needs key=value, got '{item}'")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    if out.get("embedding_dim", CONTRACT_EMBEDDING_DIM) != CONTRACT_EMBEDDING_DIM:
        raise ValueError("embedding_dim is fixed at 64 by contract C3 (Postgres Vector(64))")
    return out


def with_two_tower(cfg: RecsysConfig, overrides: dict[str, Any]) -> RecsysConfig:
    """Copy of ``cfg`` whose ``two_tower`` section is the defaults (no tuned file) plus ``overrides``."""
    import copy

    new = copy.copy(cfg)
    new.two_tower = {**cfg.two_tower, **overrides}
    return new


# ---------------------------------------------------------------------------- champion on the same split


def evaluate_encoder(ctx: Any, encoder: Any, period: str) -> dict[str, float]:
    """Retrieval metrics of a serving encoder (ONNX user tower + movie vectors) on ``period`` queries."""
    from vibespace_recsys.pipeline import eval_queries

    if not np.array_equal(encoder.movie_ids, ctx.movies["movieId"].to_numpy()):
        raise ValueError("the encoder's movie order differs from the prepared catalog; cannot compare")
    queries = eval_queries(ctx, period)
    inputs = user_inputs(
        encoder.movie_inputs, queries, recency_half_life=encoder.meta.get("recency_half_life")
    )
    users = np.vstack([encoder.encode_inputs(inputs[i : i + 4096]) for i in range(0, len(inputs), 4096)])
    topk = topk_from_scores(lambda sl: users[sl] @ encoder.movie_vectors.T, queries, 100)
    return retrieval_metrics(topk, queries, len(encoder.movie_ids), ctx.popularity)


def run_champion(ctx: Any, dest: Path) -> dict[str, Any]:  # pragma: no cover - needs GCP read access
    """Pull the two-tower champion and evaluate it on this split."""
    from vibespace_recsys.registry import build_registry, pull_champion
    from vibespace_recsys.serving import TwoTowerEncoder

    registry = build_registry(ctx.cfg, "two_tower", dry_run=False)
    champion, root = pull_champion(registry, dest)
    encoder = TwoTowerEncoder.load(root)
    out = {
        "name": "registry champion",
        "version": champion["version"],
        "registry_gate_metric_value": champion.get("gate_metric_value"),
        "metrics": {
            **{f"val_{k}": v for k, v in evaluate_encoder(ctx, encoder, "val").items()},
            **{f"test_{k}": v for k, v in evaluate_encoder(ctx, encoder, "test").items()},
        },
        "split_hash": ctx.data_version["split_hash"],
    }
    (reports_v21(ctx.cfg) / "champion.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------- variants


def run_variant(ctx: Any, name: str, overrides: dict[str, Any], artifacts_root: Path) -> dict[str, Any]:
    """Full training of one setting with the production step (gates, bias, ONNX export + parity)."""
    from vibespace_recsys.pipeline import train_two_tower_step

    original = ctx.cfg
    ctx.cfg = with_two_tower(original, overrides)
    try:
        out = train_two_tower_step(ctx, artifacts_root / name, reports_v21(original) / name, use_tuned=False)
    finally:
        ctx.cfg = original
    card = out["card"]
    summary = {
        "name": name,
        "overrides": overrides,
        "metrics": card["metrics"],
        "gates": card["gates"],
        "bias_gate": card["bias_gate"],
        "exposure": card["bias_summary"]["exposure"],
        "gates_passed": card["gates_passed"],
        "training": card["training"],
        "onnx_parity_max_abs_diff": card["onnx_parity_max_abs_diff"],
        "serving_parity_max_abs_diff": card["serving_parity_max_abs_diff"],
        "split_hash": card["split_hash"],
        "params": card["params"],
    }
    (reports_v21(original) / f"{name}.json").write_text(json.dumps(summary, indent=2, default=str), "utf-8")
    return summary


# ---------------------------------------------------------------------------- tuning


def suggest_v21(trial: Any) -> dict[str, Any]:
    """v2.1 search space (64-d embeddings fixed)."""
    half_life = trial.suggest_categorical("recency_half_life", [0, 10, 20, 40])
    return {
        "hidden_sizes": HIDDEN_CHOICES_V21[
            trial.suggest_categorical("hidden_sizes", list(HIDDEN_CHOICES_V21))
        ],
        "hard_negatives": trial.suggest_categorical("hard_negatives", [0, 4, 8, 16]),
        "recency_half_life": half_life or None,
        "group_reweight": trial.suggest_categorical("group_reweight", [0.0, 0.5, 1.0]),
        "temperature_init": trial.suggest_float("temperature_init", 0.03, 0.2, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }


def tune_v21(
    ctx: Any, n_trials: int, minutes: float, max_epochs: int, fixed: dict[str, Any]
) -> dict[str, Any]:
    """Optuna study; each trial is a short training scored by early-stopping-user validation Recall@100.

    The fairness gate is a constraint (constrained TPE): ``fairness_min_ratio - worst group NDCG@10 ratio``
    on the early-stopping users must be <= 0; the best feasible trial is picked (else the best overall).
    """
    import optuna

    from vibespace_recsys import bias as bias_mod
    from vibespace_recsys.evaluate import per_query_retrieval
    from vibespace_recsys.pipeline import eval_queries, group_weights, training_frame, two_tower_training_data
    from vibespace_recsys.two_tower import evaluate_model, train_two_tower

    if not 1 <= n_trials <= 40:
        raise ValueError(f"n_trials must be between 1 and 40, got {n_trials}")
    cfg = ctx.cfg
    base = {**cfg.two_tower, **fixed}
    rng = np.random.default_rng(cfg.random_seed)
    examples, pairs, n_extra = two_tower_training_data(ctx, base, rng)
    users = ctx.prepared.users["userId"].to_numpy()
    es_users = np.sort(rng.choice(users, size=min(int(base["eval_users"]), len(users)), replace=False))
    es_queries = eval_queries(ctx, "val", es_users)
    es_groups = ctx.user_groups(es_queries.user_ids)
    min_ratio = float(cfg.bias["fairness_min_ratio"])
    weight_cache: dict[float, np.ndarray | None] = {}

    def objective(trial: optuna.Trial) -> float:
        params = {**base, **suggest_v21(trial), "max_epochs": max_epochs, "patience": 2}
        alpha = float(params.get("group_reweight") or 0.0)
        if alpha not in weight_cache:
            weight_cache[alpha] = group_weights(ctx, training_frame(ctx, base), examples.user_ids, alpha)

        def report(value: float, epoch: int) -> None:
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        result = train_two_tower(
            ctx.movie_inputs,
            examples,
            es_queries,
            ctx.popularity,
            params,
            cfg.random_seed,
            train_pairs=pairs,
            trial_report=report,
            example_weights=weight_cache[alpha],
        )
        _, topk, _ = evaluate_model(
            result.model.to(result.device),
            ctx.movie_inputs,
            es_queries,
            ctx.popularity,
            recency_half_life=params.get("recency_half_life"),
        )
        fairness = bias_mod.fairness_report(
            per_query_retrieval(topk, es_queries)["ndcg_at_10"],
            es_groups,
            int(cfg.bias["min_group_users"]),
            min_ratio,
        )
        ratios = [g["ratio"] for g in fairness["groups"].values() if g["ratio"] is not None]
        worst = min(ratios) if ratios else 1.0
        trial.set_user_attr("worst_fairness_ratio", worst)
        trial.set_user_attr("constraint", min_ratio - worst)  # <= 0 = fairness gate passes
        trial.set_user_attr("best_epoch", result.best_epoch)
        trial.set_user_attr("seconds", round(result.seconds, 1))
        LOGGER.info("trial %d: R@100 %.4f %s", trial.number, result.best_val_recall_at_100, trial.params)
        return result.best_val_recall_at_100

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=cfg.random_seed,
            n_startup_trials=10,
            constraints_func=lambda t: (t.user_attrs.get("constraint", 1.0),),
        ),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2),
    )
    started = time.monotonic()
    study.optimize(objective, n_trials=n_trials, timeout=minutes * 60, gc_after_trial=True)
    done = [t for t in study.trials if t.value is not None]
    feasible = [t for t in done if t.user_attrs.get("constraint", 1.0) <= 0]
    best = max(feasible or done, key=lambda t: float(t.value or 0.0))
    best_params = {
        "hidden_sizes": HIDDEN_CHOICES_V21[best.params["hidden_sizes"]],
        "hard_negatives": int(best.params["hard_negatives"]),
        "recency_half_life": best.params["recency_half_life"] or None,
        "group_reweight": float(best.params["group_reweight"]),
        "temperature_init": round(float(best.params["temperature_init"]), 5),
        "learning_rate": round(float(best.params["learning_rate"]), 6),
        "weight_decay": float(f"{best.params['weight_decay']:.3g}"),
        "dropout": round(float(best.params["dropout"]), 4),
    }
    out = {
        "best_params": {**fixed, **best_params},
        "best_value": float(best.value or 0.0),
        "best_trial": best.number,
        "best_is_fair_on_es_users": bool(feasible),
        "feasible_trials": len(feasible),
        "n_trials": len(study.trials),
        "states": {s: sum(t.state.name == s for t in study.trials) for s in ("COMPLETE", "PRUNED", "FAIL")},
        "seconds": round(time.monotonic() - started, 1),
        "max_epochs": max_epochs,
        "fixed": fixed,
        "extra_train_users": n_extra,
        "examples": len(examples),
        "trials": [
            {"number": t.number, "state": t.state.name, "value": t.value, **t.params, **t.user_attrs}
            for t in study.trials
        ],
    }
    (reports_v21(cfg) / "tuning.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------- full-catalog export


def export_full_catalog(
    cfg: RecsysConfig, model_dir: Path, catalog_dna_file: Path, out_dir: Path
) -> dict[str, Any]:
    """Serving folder for the full catalog (C1): same user tower, movie vectors for every catalog movie.

    Movie-tower inputs are built with the trained model's own input spec (``encoder.json``) from the C1
    catalog, its plot embeddings and the catalog DNA (C2 table: labels where they exist, Model 1 predictions
    elsewhere). The ONNX user tower is copied unchanged and its parity is re-checked; for movies in both
    catalogs the full-catalog vectors are compared with the trained (genome) vectors.
    """
    import copy
    import shutil

    import pandas as pd

    from vibespace_recsys.data import load_catalog
    from vibespace_recsys.features import MovieInputSpec, movie_input_matrix
    from vibespace_recsys.two_tower import load_model, movie_vectors, onnx_parity

    full_cfg = copy.copy(cfg)
    full_cfg.data = {**cfg.data, "catalog": "full", "dna_source": "catalog"}
    full_cfg.paths = copy.copy(cfg.paths)
    full_cfg.paths.catalog_dna_file = Path(catalog_dna_file)
    catalog = load_catalog(full_cfg)
    meta = json.loads((model_dir / "encoder.json").read_text(encoding="utf-8"))
    spec = MovieInputSpec.from_dict(meta["movie_input_spec"])
    inputs = movie_input_matrix(catalog.movies, catalog.plot, spec).astype(np.float32)
    if inputs.shape[1] != int(meta["movie_input_dim"]):
        raise ValueError(
            f"movie inputs have {inputs.shape[1]} columns, the model expects {meta['movie_input_dim']}"
        )
    model = load_model(model_dir)
    vectors = movie_vectors(model, inputs)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(model_dir, out_dir)
    ids = catalog.movies["movieId"].to_numpy(np.int64)
    np.save(out_dir / "movie_vectors.npy", vectors)
    np.save(out_dir / "movie_inputs.npy", inputs)
    pd.DataFrame({"movieId": ids}).to_parquet(out_dir / "movie_ids.parquet", index=False)
    meta.update({"n_movies": int(len(ids)), "catalog": "full", "catalog_dna_rows": int(len(catalog.movies))})
    (out_dir / "encoder.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    genome_ids = pd.read_parquet(model_dir / "movie_ids.parquet")["movieId"].to_numpy()
    genome_vecs = np.load(model_dir / "movie_vectors.npy")
    pos = pd.Index(ids).get_indexer(genome_ids)
    both = pos >= 0
    cos = (vectors[pos[both]] * genome_vecs[both]).sum(axis=1)
    rng = np.random.default_rng(0)
    parity = onnx_parity(
        model, out_dir / "user_tower.onnx", rng.normal(size=(1000, model.user_dim)).astype(np.float32)
    )
    report = {
        "n_movies": int(len(ids)),
        "n_with_dna_labels": int(catalog.movies["has_dna_labels"].sum()),
        "genome_movies_in_full": int(both.sum()),
        "genome_vector_cosine_mean": float(cos.mean()) if len(cos) else None,
        "genome_vector_cosine_p05": float(np.quantile(cos, 0.05)) if len(cos) else None,
        "onnx_parity_max_abs_diff": parity,
        "catalog_report": catalog.report,
    }
    if parity > 1e-5:
        raise RuntimeError(f"ONNX parity {parity:.2e} > 1e-5")
    (out_dir / "full_catalog_export.json").write_text(json.dumps(report, indent=2, default=str), "utf-8")
    return report


# ---------------------------------------------------------------------------- results + decision


def adoption(champion: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Adopt only if validation Recall@100 beats the champion's (same split) and every gate passes."""
    c = float(champion["metrics"]["val_recall_at_100"])
    v = float(candidate["metrics"]["val_recall_at_100"])
    gates_ok = bool(candidate["gates"]["passed"])
    bias_ok = bool(candidate["bias_gate"]["passed"])
    adopt = bool(v > c and gates_ok and bias_ok)
    return {
        "adopt": adopt,
        "candidate": candidate["name"],
        "val_recall_at_100": v,
        "champion_val_recall_at_100": c,
        "gain": v - c,
        "reasons": [
            f"validation Recall@100 {v:.4f} vs champion {c:.4f} ({v - c:+.4f})",
            f"quality gates {'passed' if gates_ok else 'FAILED'}",
            f"bias gate {'passed' if bias_ok else 'FAILED'}",
        ],
    }


def write_report(cfg: RecsysConfig, candidate: str | None = None) -> dict[str, Any]:
    """``reports/v21/results.{md,csv}`` from the JSON summaries; decision for ``candidate`` (or the best)."""
    import pandas as pd

    base = reports_v21(cfg)
    champ_path = base / "champion.json"
    if not champ_path.is_file():
        raise FileNotFoundError(f"{champ_path} missing: run the champion action first")
    champion = json.loads(champ_path.read_text(encoding="utf-8"))
    variants = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(base.glob("*.json"))
        if p.name not in ("champion.json", "tuning.json", "decision.json")
    ]
    champ_row: dict[str, Any] = {
        "model": f"registry champion {champion['version']}",
        **_metric_cells(champion["metrics"]),
    }
    champ_bias = champion.get("bias_on_this_split")
    if champ_bias:
        champ_row.update(
            {
                "long_tail_top10_share": champ_bias["exposure"]["long_tail_top10_share"],
                "non_english_top10_share": champ_bias["exposure"]["non_english_top10_share"],
                **_ratios(champ_bias["fairness"]),
                "bias_gate": "pass" if champ_bias["fairness"]["passed"] else "FAIL",
            }
        )
    rows = [champ_row]
    for v in variants:
        rows.append(
            {
                "model": v["name"],
                **_metric_cells(v["metrics"]),
                "long_tail_top10_share": v["exposure"]["long_tail_top10_share"],
                "non_english_top10_share": v["exposure"]["non_english_top10_share"],
                **_ratios(v["bias_gate"]["fairness"]),
                "gates": "pass" if v["gates"]["passed"] else "FAIL",
                "bias_gate": "pass" if v["bias_gate"]["passed"] else "FAIL",
                "epochs": v["training"]["epochs_run"],
                "seconds": v["training"]["seconds"],
            }
        )
    table = pd.DataFrame(rows)
    out_dir = cfg.paths.reports_dir / "v21"
    table.to_csv(out_dir / "results.csv", index=False, float_format="%.5f", lineterminator="\n")
    pick = next((v for v in variants if v["name"] == candidate), None) if candidate else None
    if pick is None and variants:
        pick = max(variants, key=lambda v: v["metrics"]["val_recall_at_100"])
    no_variant: dict[str, Any] = {"adopt": False, "reasons": ["no variant trained"]}
    decision = adoption(champion, pick) if pick else no_variant
    (base / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                f"{row.get(c):.4f}" if isinstance(row.get(c), float) else str(row.get(c, "")) for c in cols
            )
            + " |"
        )
    text = "\n".join(
        [
            "# Two-tower v2.1: results (same prepared split, same users)",
            "",
            f"Split hash `{champion['split_hash'][:16]}…`. Validation decides; test is reported.",
            "Coverage@100 = share of catalog movies appearing in any top-100 list; popularity pct = mean",
            "popularity percentile of the top-10 movies (1 = most popular); long-tail share = share of",
            "top-10 slots taken by the bottom 80% of movies by popularity; group ratios = smaller / larger",
            "mean validation NDCG@10 of light vs heavy and English vs international users (gate: >= 0.8).",
            "",
            *lines,
            "",
            "## Decision",
            "",
            f"Candidate **{decision.get('candidate', '-')}**: "
            + ("**adopted**" if decision["adopt"] else "**not adopted**")
            + "; "
            + "; ".join(decision["reasons"]),
            "",
        ]
    )
    (out_dir / "results.md").write_text(text, encoding="utf-8")
    return {"rows": len(rows), "decision": decision}


def _ratios(fairness: dict[str, Any]) -> dict[str, float]:
    groups = fairness.get("groups", {})
    return {
        f"{name}_ratio": float(groups[name]["ratio"])
        for name in ("history_group", "language_group")
        if name in groups and groups[name].get("ratio") is not None
    }


def _metric_cells(metrics: dict[str, float]) -> dict[str, float]:
    return {f"{s}_{m}": float(metrics[f"{s}_{m}"]) for s in ("val", "test") for m in ROW_METRICS}


# ---------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - real runs need the prepared data
    """Entry point (see module docstring)."""
    from vibespace_model.runtime import ensure_single_openmp

    from vibespace_recsys.pipeline import build_context

    ensure_single_openmp()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["champion", "variant", "tune", "report", "export-full", "ranker"])
    parser.add_argument("--model-dir")
    parser.add_argument("--catalog-dna")
    parser.add_argument("--out")
    parser.add_argument("--config", default=None)
    parser.add_argument("--name")
    parser.add_argument("--set", action="append", dest="sets")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--minutes", type=float, default=120)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--candidate")
    parser.add_argument("--two-tower-dir", help="ranker: two-tower model folder for the candidates")
    parser.add_argument("--champion-dir", help="ranker: champion ranker bundle")
    args = parser.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    from vibespace_recsys.cli import DEFAULT_CONFIG

    cfg = load_config(args.config or DEFAULT_CONFIG)
    if args.action == "report":
        print(json.dumps(write_report(cfg, args.candidate), indent=2))
        return 0
    if args.action == "export-full":
        res = export_full_catalog(cfg, Path(args.model_dir), Path(args.catalog_dna), Path(args.out))
        print(json.dumps({k: v for k, v in res.items() if k != "catalog_report"}, indent=2, default=str))
        return 0
    if args.action == "ranker":
        from vibespace_recsys.ranker_v21 import run as run_ranker_v21

        if not args.two_tower_dir or not args.champion_dir:
            parser.error("ranker needs --two-tower-dir and --champion-dir")
        decision = run_ranker_v21(
            cfg,
            Path(args.two_tower_dir),
            Path(args.champion_dir),
            reports_v21(cfg).parent / "ranker",
            cfg.paths.artifacts_dir / "v21" / "ranker",
        )
        print(json.dumps(decision, indent=2, default=str))
        return 0
    ctx = build_context(cfg)
    if args.action == "champion":
        res = run_champion(ctx, cfg.paths.artifacts_dir / "v21" / "champion")
    elif args.action == "variant":
        if not args.name:
            parser.error("variant needs --name")
        res = run_variant(ctx, args.name, parse_sets(args.sets), cfg.paths.artifacts_dir / "v21")
    else:
        res = tune_v21(ctx, args.trials, args.minutes, args.epochs, parse_sets(args.sets))
        res = {k: v for k, v in res.items() if k != "trials"}
    print(
        json.dumps(
            {
                k: v
                for k, v in res.items()
                if k in ("name", "version", "metrics", "best_params", "best_value", "states", "gates_passed")
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
