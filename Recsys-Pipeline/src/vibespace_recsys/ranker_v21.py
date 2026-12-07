"""v2.1 ranker experiment: app-like mood targets + serving-time features, compared with the champion ranker.

``python -m vibespace_recsys.experiments_v21 ranker --two-tower-dir <champion two-tower model> --champion-dir
<champion ranker bundle>`` builds both query sets on the same users and the same two-tower candidates:

* ``history`` = the v2 queries (whole history, target = mean DNA of the last 5 likes, uniform weights);
* ``app`` = app-like sessions (:mod:`vibespace_recsys.app_sessions`): UI mood target + weights, optional
  feeling, session vector, the last 5-20 likes / 0-5 dislikes; candidates from that session.

Models: the registry champion (v2 features), the v2 recipe retrained, and three v2.1 variants that separate
the
two changes (``app_legacy`` = app queries, v2 features; ``history_full`` = v2 queries, v2.1 features;
``app_full`` = both, the candidate) and a fairness mitigation (``app_full_rw``: training queries weighted
``share(history group) ** -alpha``, ``ranker_v21.group_reweight``). Every model is scored on the app
validation queries (what serving sees) and on the v2 validation queries.

Adoption (``ranker_v21`` in the config): on the app validation queries the candidate's NDCG@10 ratio to the
two-tower order must beat the champion's and reach the gate (1.05); the bias gate must pass; and exposure must
not shrink: long-tail and non-English top-10 shares >= ``exposure_tolerance`` x the champion's.
Also written: feature skew (PSI of the training rows against simulated app sessions, before = v2 queries,
after = app queries) and the mood-session evaluation of old vs new.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vibespace_recsys.config import RecsysConfig
from vibespace_recsys.serving import FEATURE_COLUMNS, Ranker, RankerCatalog, TwoTowerEncoder

LOGGER = logging.getLogger(__name__)
VARIANTS: dict[str, tuple[str, str, bool]] = {  # name -> (queries, feature set, fairness query weights)
    "v2_retrained": ("history", "legacy", False),
    "app_legacy": ("app", "legacy", False),
    "history_full": ("history", "full", False),
    "app_full": ("app", "full", False),
    "app_full_rw": ("app", "full", True),
}
CANDIDATE = "app_full"


def _scorer(booster: Any) -> Callable[[pd.DataFrame], np.ndarray]:
    cols = list(booster.feature_name())
    best = getattr(booster, "best_iteration", 0) or None

    def score(features: pd.DataFrame) -> np.ndarray:
        return np.asarray(booster.predict(features[cols].to_numpy(dtype=np.float64), num_iteration=best))

    return score


def history_group_weights(ctx: Any, data: Any, alpha: float) -> np.ndarray:
    """One weight per query: ``share(history group) ** -alpha``, normalised to mean 1."""
    groups = ctx.user_groups(data.user_ids)["history_group"]
    names, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = (counts[inverse] / len(groups)) ** -float(alpha)
    return w / w.mean()


def score_sets(scorer: Callable[[pd.DataFrame], np.ndarray], sets: dict[str, Any]) -> dict[str, np.ndarray]:
    """Scores of every row of the val and test query sets."""
    return {split: scorer(sets[split].features) for split in ("val", "test")}


def evaluate_model(
    ctx: Any, name: str, scorer: Callable[[pd.DataFrame], np.ndarray], query_sets: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """NDCG@10 / ratio to the two-tower order on each query set + bias and exposure on validation."""
    from vibespace_recsys.pipeline import ranker_bias
    from vibespace_recsys.ranker import compare_orders

    out: dict[str, Any] = {"name": name}
    for qname, sets in query_sets.items():
        scores = score_sets(scorer, sets)
        for split in ("val", "test"):
            cmp = compare_orders(sets[split], scores[split], ctx.popularity)
            r, tt = cmp["ranker"]["ndcg_at_10"], cmp["two_tower"]["ndcg_at_10"]
            out[f"{qname}_{split}_ndcg_at_10"] = r
            out[f"{qname}_{split}_two_tower_ndcg_at_10"] = tt
            out[f"{qname}_{split}_ratio"] = r / tt if tt > 0 else float("nan")
            out[f"{qname}_{split}_map_at_10"] = cmp["ranker"]["map_at_10"]
        bias = ranker_bias(ctx, sets["val"], scores["val"], out[f"{qname}_val_ndcg_at_10"])
        out[f"{qname}_bias"] = bias
    return out


def adoption(cfg: RecsysConfig, champion: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """The adoption rule of the module docstring (app validation queries)."""
    rule = cfg.raw.get("ranker_v21") or {}
    gate = float(cfg.gates["ranker_vs_two_tower"])
    tol = float(rule.get("exposure_tolerance", 0.9))
    c_ratio, k_ratio = champion["app_val_ratio"], candidate["app_val_ratio"]
    c_exp, k_exp = champion["app_bias"]["exposure"], candidate["app_bias"]["exposure"]
    checks = {
        "ratio_improves": bool(k_ratio > c_ratio),
        "ratio_gate": bool(k_ratio >= gate),
        "bias_gate": bool(candidate["app_bias"]["passed"]),
        "long_tail_exposure": bool(k_exp["long_tail_top10_share"] >= tol * c_exp["long_tail_top10_share"]),
        "non_english_exposure": bool(
            k_exp["non_english_top10_share"] >= tol * c_exp["non_english_top10_share"]
        ),
    }
    return {
        "candidate": candidate["name"],
        "adopt": all(checks.values()),
        "checks": checks,
        "champion_ratio": c_ratio,
        "candidate_ratio": k_ratio,
        "required_ratio": gate,
        "exposure_tolerance": tol,
    }


def _row(m: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"model": m["name"]}
    for q in ("app", "history"):
        for split in ("val", "test"):
            row[f"{q}_{split}_ndcg_at_10"] = m[f"{q}_{split}_ndcg_at_10"]
            row[f"{q}_{split}_ratio_vs_two_tower"] = m[f"{q}_{split}_ratio"]
        fair = m[f"{q}_bias"]["fairness"]["groups"]
        row[f"{q}_history_ratio"] = fair.get("history_group", {}).get("ratio")
        row[f"{q}_language_ratio"] = fair.get("language_group", {}).get("ratio")
        row[f"{q}_bias_gate"] = "pass" if m[f"{q}_bias"]["passed"] else "FAIL"
        row[f"{q}_long_tail_top10"] = m[f"{q}_bias"]["exposure"]["long_tail_top10_share"]
        row[f"{q}_non_english_top10"] = m[f"{q}_bias"]["exposure"]["non_english_top10_share"]
    return row


def write_markdown(
    path: Path, rows: list[dict[str, Any]], decision: dict[str, Any], skew: pd.DataFrame, info: dict[str, Any]
) -> None:
    """``reports/v21/ranker/results.md``."""

    def f(v: Any) -> str:
        return (
            "n/a"
            if v is None or (isinstance(v, float) and not np.isfinite(v))
            else (f"{v:.4f}" if isinstance(v, float) else str(v))
        )

    lines = [
        "# Ranker v2.1: app-like mood targets + serving-time features",
        "",
        f"Split hash `{info['split_hash'][:16]}` · two-tower candidates from `{info['two_tower']}` · "
        f"champion ranker `{info['champion']}` · signals: {info['signals']['complexity']}; "
        f"trailers {info['signals']['trailer']}; tiers {info['signals']['provider_tier']}.",
        "",
        "`app` = app-like session queries (what serving sees), `history` = the v2 queries. Ratio = NDCG@10 / "
        "two-tower order on the same candidates (gate >= 1.05).",
        "",
        "| Model | app val NDCG@10 | app val ratio | app test ratio | history val NDCG@10 "
        "| history val ratio | history / language ratio (app) | bias gate (app) "
        "| long-tail top-10 (app) | non-English top-10 (app) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {f(r['app_val_ndcg_at_10'])} | {f(r['app_val_ratio_vs_two_tower'])} | "
            f"{f(r['app_test_ratio_vs_two_tower'])} | {f(r['history_val_ndcg_at_10'])} | "
            f"{f(r['history_val_ratio_vs_two_tower'])} | "
            f"{f(r['app_history_ratio'])} / {f(r['app_language_ratio'])} | "
            f"{r['app_bias_gate']} | {f(r['app_long_tail_top10'])} | {f(r['app_non_english_top10'])} |"
        )
    checks = ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in decision["checks"].items())
    lines += [
        "",
        "## Decision",
        "",
        f"Candidate **{decision['candidate']}**: **{'adopted' if decision['adopt'] else 'not adopted'}** "
        f"(app validation ratio {decision['candidate_ratio']:.4f} vs champion "
        f"{decision['champion_ratio']:.4f}; "
        f"{checks}).",
        "",
        "## Feature skew (PSI of training rows vs simulated app sessions after 5 likes / 5 passes; "
        "< 0.1 small, "
        "> 0.25 large)",
        "",
        "| Feature | before (v2 queries) | after (app queries) |",
        "|---|---|---|",
    ]
    for feat, r in skew.iterrows():
        lines.append(f"| {feat} | {r['before']:.3f} | {r['after']:.3f} |")
    lines.append(f"| **mean** | **{skew['before'].mean():.3f}** | **{skew['after'].mean():.3f}** |")
    if "group" in skew.columns:
        lines += ["", "| Feature group | before | after |", "|---|---|---|"]
        for group, g in skew.groupby("group", sort=True):
            lines.append(f"| {group} | {g['before'].mean():.3f} | {g['after'].mean():.3f} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(  # pragma: no cover - full data run (minutes); the pieces are unit-tested
    cfg: RecsysConfig, two_tower_dir: Path, champion_dir: Path, out_dir: Path, artifacts_dir: Path
) -> dict[str, Any]:
    """The whole experiment; returns the decision."""
    from vibespace_recsys import mood_eval
    from vibespace_recsys.pipeline import build_context, ranking_sets, write_json
    from vibespace_recsys.ranker import feature_set, save_ranker_dir, train_ranker

    t0 = time.monotonic()
    ctx = build_context(cfg)
    query_sets = {q: ranking_sets(ctx, two_tower_dir, q) for q in ("app", "history")}
    LOGGER.info("query sets built in %.0fs", time.monotonic() - t0)
    champion = Ranker.load(champion_dir)
    models: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {"champion": champion.score}
    boosters: dict[str, Any] = {}
    params = cfg.ranker_params(True)
    alpha = float((cfg.raw.get("ranker_v21") or {}).get("group_reweight", 1.0))
    for name, (queries, fset, reweight) in VARIANTS.items():
        sets = query_sets[queries]
        boosters[name] = train_ranker(
            sets["train"],
            sets["val"],
            params,
            cfg.random_seed,
            int(cfg.ranker["early_stopping_rounds"]),
            feature_columns=feature_set(fset),
            query_weights=history_group_weights(ctx, sets["train"], alpha) if reweight else None,
        )
        models[name] = _scorer(boosters[name])
    results = {name: evaluate_model(ctx, name, scorer, query_sets) for name, scorer in models.items()}
    decision = adoption(cfg, results["champion"], results[CANDIDATE])

    # candidate bundle (local only; CI promotes after merge)
    meta = {
        "feature_set": "full",
        "training_queries": "app",
        "params": params,
        "best_iteration": int(boosters[CANDIDATE].best_iteration),
    }
    save_ranker_dir(
        boosters[CANDIDATE],
        artifacts_dir / CANDIDATE / "model",
        ctx.ranker_catalog_frame(),
        ctx.prepared.plot,
        meta,
    )

    # mood-session evaluation (old vs new) + simulated serving rows for the skew report
    mapping = ctx.session_sampler().mapping  # the app's mood file, already loaded for the app queries
    encoder = TwoTowerEncoder.load(two_tower_dir)
    catalog: RankerCatalog = query_sets["app"]["catalog"]
    eval_models = {
        "two_tower_order": mood_eval.two_tower_order,
        "champion": champion.score,
        "v2_retrained": models["v2_retrained"],
        CANDIDATE: models[CANDIDATE],
    }
    mood_results, serving_rows = mood_eval.evaluate_models(
        eval_models,
        mapping,
        catalog,
        encoder,
        (cfg.raw.get("mood_eval") or {}).get("intent_genres"),
        keep_features="two_tower_order",
    )
    mood_eval.write_reports(mood_results, out_dir, "Mood-session evaluation: champion vs v2.1 ranker")
    if serving_rows is None:
        raise RuntimeError("the mood evaluation kept no serving rows")
    skew = mood_eval.feature_skew(
        serving_rows,
        {"before": query_sets["history"]["train"].features, "after": query_sets["app"]["train"].features},
        FEATURE_COLUMNS,
    )
    skew.to_csv(out_dir / "feature_skew.csv", float_format="%.5f", lineterminator="\n")

    rows = [_row(results[n]) for n in ("champion", *VARIANTS)]
    pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False, float_format="%.5f", lineterminator="\n")
    info = {
        "split_hash": ctx.data_version["split_hash"],
        "two_tower": two_tower_dir.parent.name if two_tower_dir.name == "model" else two_tower_dir.name,
        "champion": champion_dir.name,
        "signals": ctx.signals()[1],
    }
    write_markdown(out_dir / "results.md", rows, decision, skew, info)
    write_json(out_dir / "decision.json", {**decision, **info, "seconds": round(time.monotonic() - t0, 1)})
    write_json(out_dir / "models.json", {n: dict(r) for n, r in results.items()})
    write_json(
        out_dir / "query_sets.json",
        {
            q: {
                s: {"queries": len(d[s].groups), "positive_rows": int((d[s].labels > 0).sum())}
                for s in ("train", "val", "test")
            }
            for q, d in query_sets.items()
        },
    )
    LOGGER.info("ranker v2.1 done in %.0fs: %s", time.monotonic() - t0, json.dumps(decision["checks"]))
    return decision
