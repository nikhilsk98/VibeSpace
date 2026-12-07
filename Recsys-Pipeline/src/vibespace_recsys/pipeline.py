"""Orchestration: train, gate, check bias, explain, save and track both models.

Outputs of a run (default ``artifacts/`` + ``reports/``; ``--out`` puts everything in one folder):

* ``<out>/two_tower/`` = ``model/`` (serving files), ``features.json``, ``model_card.json``;
* ``<out>/ranker/`` = ``model/`` (``ranker.txt``, catalog), ``features.json``, ``model_card.json``;
* reports: metrics JSON, markdown summaries, bias tables, SHAP and importance plots.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vibespace_recsys import bias as bias_mod
from vibespace_recsys import tracking
from vibespace_recsys.config import RecsysConfig
from vibespace_recsys.data import Prepared, data_version, load_prepared
from vibespace_recsys.errors import DataError
from vibespace_recsys.evaluate import (
    evaluate_baselines,
    per_query_retrieval,
    retrieval_metrics,
    topk_from_scores,
)
from vibespace_recsys.features import (
    MovieInputSpec,
    QuerySet,
    dna_matrix,
    fit_movie_inputs,
    history_queries,
    movie_input_matrix,
    row_index,
    training_examples,
    user_inputs,
)
from vibespace_recsys.serving import (
    CATALOG_COLUMNS,
    FEATURE_COLUMNS,
    SIGNAL_COLUMNS,
    RankerCatalog,
    TwoTowerEncoder,
)

LOGGER = logging.getLogger(__name__)
TWO_TOWER_GATE_METRIC = "val_recall_at_100"
RANKER_GATE_METRIC = "val_ndcg_at_10"


def write_json(path: Path, payload: Any) -> Path:
    """Pretty JSON (NumPy values converted)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _round(d: dict[str, Any], n: int = 4) -> dict[str, Any]:
    return {k: (round(float(v), n) if isinstance(v, int | float | np.floating) else v) for k, v in d.items()}


# ---------------------------------------------------------------------------- shared context


@dataclass
class Context:
    """Prepared data plus derived matrices used by both models."""

    cfg: RecsysConfig
    prepared: Prepared
    rows: pd.Series
    dna: np.ndarray
    spec: MovieInputSpec
    movie_inputs: np.ndarray
    popularity: np.ndarray
    data_version: dict[str, Any]
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def movies(self) -> pd.DataFrame:
        """Catalog movies (``movies_features``)."""
        return self.prepared.movies

    def user_groups(self, user_ids: np.ndarray) -> dict[str, np.ndarray]:
        """History and language group of each user id."""
        users = self.prepared.users.set_index("userId")
        return {
            col: users.loc[user_ids, col].astype(str).to_numpy()
            for col in ("history_group", "language_group")
        }

    def signals(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Movie signals of the v2.1 features (D1 + movie details), cached; see :mod:`vibespace_recsys.signals`."""
        if "signals" not in self.cache:
            from vibespace_recsys.signals import load_signals

            self.cache["signals"] = load_signals(self.cfg.paths.optional, self.movies)
        return self.cache["signals"]

    def ranker_catalog_frame(self) -> pd.DataFrame:
        """:data:`CATALOG_COLUMNS` + :data:`SIGNAL_COLUMNS` (the frame saved in the ranker bundle)."""
        frame = self.movies[list(CATALOG_COLUMNS)].reset_index(drop=True).copy()
        sig = self.signals()[0]
        for col in SIGNAL_COLUMNS:
            frame[col] = sig[col].to_numpy()
        return frame

    def ranker_catalog(self) -> RankerCatalog:
        """Catalog for the ranker features."""
        return RankerCatalog.from_frame(self.ranker_catalog_frame(), self.prepared.plot)

    def session_sampler(self) -> Any:
        """App-session sampler of the v2.1 ranker (``ranker.app_sessions``), cached."""
        if "sessions" not in self.cache:
            from vibespace_recsys.app_sessions import AppSessionSampler, load_mood_mapping

            path = self.cfg.paths.optional.get("mood_mapping_file")
            if path is None or not path.is_file():
                raise DataError(f"app-like ranker queries need the app's mood mapping ({path})")
            self.cache["sessions"] = AppSessionSampler(
                load_mood_mapping(path), self.cfg.ranker.get("app_sessions") or {}, self.cfg.random_seed
            )
        return self.cache["sessions"]


def build_context(cfg: RecsysConfig) -> Context:
    """Load the prepared data and derive the movie-tower inputs and popularity."""
    prepared = load_prepared(cfg)
    rows = row_index(prepared.movies)
    dna = dna_matrix(prepared.movies)
    spec = fit_movie_inputs(prepared.movies, int(cfg.data["embedding_dim"]), int(cfg.data["top_languages"]))
    inputs = movie_input_matrix(prepared.movies, prepared.plot, spec)
    likes = prepared.train.loc[prepared.train["label"] == 1, "movieId"]
    popularity = np.bincount(rows.reindex(likes).to_numpy(), minlength=len(rows)).astype(np.float64)
    return Context(cfg, prepared, rows, dna, spec, inputs, popularity, data_version(cfg, prepared))


def eval_queries(ctx: Context, period: str, users: np.ndarray | None = None) -> QuerySet:
    """``val``: history = train, relevant = validation likes; ``test``: history = train + val."""
    p = ctx.prepared
    users = p.users["userId"].to_numpy() if users is None else users
    history_len = int(ctx.cfg.two_tower["history_len"])
    if period == "val":
        return history_queries(p.train, p.val, users, ctx.rows, ctx.dna, history_len)
    if period == "test":
        hist = pd.concat([p.train, p.val], ignore_index=True)
        return history_queries(hist, p.test, users, ctx.rows, ctx.dna, history_len)
    raise ValueError(period)


# ---------------------------------------------------------------------------- two-tower


def training_frame(ctx: Context, params: dict[str, Any]) -> pd.DataFrame:
    """Prepared training interactions plus those of ``extra_train_users`` (cached per context).

    ``extra_train_focus: underserved`` draws the extra users only from the groups the fairness gate protects
    (international users and heavy-history users, as defined in :func:`user_group_labels`).
    """
    from vibespace_recsys.data import extra_training_interactions

    p = ctx.prepared
    n_extra = int(params.get("extra_train_users", 0) or 0)
    if not n_extra:
        return p.train
    focus = str(params.get("extra_train_focus") or "all")
    if focus not in ("all", "underserved"):
        raise ValueError(f"extra_train_focus must be 'all' or 'underserved', got '{focus}'")
    key = f"train_with_extra_{n_extra}_{focus}"
    if key not in ctx.cache:
        movie_ids, users = ctx.movies["movieId"].to_numpy(), p.users["userId"].to_numpy()
        if focus == "all":
            extra = extra_training_interactions(ctx.cfg, movie_ids, users, n_extra)
        else:
            pool = extra_training_interactions(ctx.cfg, movie_ids, users, 10**9)
            ids = np.unique(pool["userId"].to_numpy())
            language, history = user_group_labels(ctx, pool, ids)
            keep = ids[(language == "international") | (history == "heavy")]
            rng = np.random.default_rng(ctx.cfg.random_seed + 2)
            keep = rng.choice(keep, size=min(n_extra, len(keep)), replace=False)
            extra = pool[pool["userId"].isin(keep)]
        ctx.cache[key] = pd.concat([p.train, extra], ignore_index=True)
    return ctx.cache[key]


def user_group_labels(ctx: Context, train: pd.DataFrame, users: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Language group and history group of ``users`` from their training interactions (thresholds as in
    ``prepare_data``: non-English like share, terciles of the prepared users' training interactions)."""
    threshold = float(ctx.cfg.bias.get("non_english_share_threshold", 0.2))
    lang = ctx.movies.set_index("movieId")["language"].astype(str)
    likes = train[train["label"] == 1]
    non_en = (lang.reindex(likes["movieId"]).to_numpy() != "en").astype(float)
    share = pd.Series(non_en).groupby(likes["userId"].to_numpy()).mean()
    q1, q2 = ctx.prepared.train.groupby("userId").size().quantile([1 / 3, 2 / 3]).to_numpy()
    index = pd.Index(users)
    language = np.where(share.reindex(index).fillna(0.0).to_numpy() >= threshold, "international", "english")
    hist_n = train.groupby("userId").size().reindex(index).fillna(0).to_numpy()
    history = np.where(hist_n <= q1, "light", np.where(hist_n <= q2, "medium", "heavy"))
    return language, history


def group_weights(
    ctx: Context, train: pd.DataFrame, example_users: np.ndarray, alpha: float
) -> np.ndarray | None:
    """Per-example loss weights ``prod_g share(group)^-alpha`` (normalised to mean 1) over the two fairness
    groupings (language group, history group; :func:`user_group_labels`). ``alpha`` 0 = no weights.

    Groups are recomputed from the training interactions so the extra training users get them too.
    """
    if not alpha:
        return None
    users = np.unique(example_users)
    language, history = user_group_labels(ctx, train, users)
    pos = pd.Index(users).get_indexer(example_users)
    weights = np.ones(len(example_users))
    for labels in (language, history):
        per_example = labels[pos]
        values, counts = np.unique(per_example, return_counts=True)
        freq = dict(zip(values, counts / counts.sum(), strict=True))
        weights *= np.array([freq[v] for v in per_example]) ** (-float(alpha))
    return (weights / weights.mean()).astype(np.float32)


def two_tower_training_data(
    ctx: Context, params: dict[str, Any], rng: np.random.Generator
) -> tuple[QuerySet, np.ndarray, int]:
    """Training examples (prepared users + ``extra_train_users`` training-only users) and the
    (userId, catalog row) pairs of every training-period interaction (hard-negative exclusion).

    The extra users' interactions are loaded once per context (they need the raw ratings file).
    """
    train = training_frame(ctx, params)
    n_extra = int(train["userId"].nunique() - ctx.prepared.train["userId"].nunique())
    examples = training_examples(
        train,
        ctx.rows,
        ctx.dna,
        int(params["history_len"]),
        int(params["min_history"]),
        int(params["examples_per_user"]),
        rng,
    )
    pairs = np.column_stack(
        [train["userId"].to_numpy(np.int64), ctx.rows.reindex(train["movieId"]).to_numpy(np.int64)]
    )
    return examples, pairs, n_extra


def two_tower_gates(
    cfg: RecsysConfig, val: dict[str, float], baselines: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """Recall@100 >= 1.2 x popularity and >= DNA-similarity baseline (validation)."""
    r = val["recall_at_100"]
    pop = baselines["popularity"]["recall_at_100"]
    dna = baselines["dna_similarity"]["recall_at_100"]
    vs_pop = r >= cfg.gates["retrieval_vs_popularity"] * pop
    vs_dna = r >= cfg.gates["retrieval_vs_dna"] * dna
    return {
        "recall_at_100": r,
        "popularity_recall_at_100": pop,
        "dna_similarity_recall_at_100": dna,
        "ratio_vs_popularity": r / pop if pop > 0 else float("inf"),
        "vs_popularity_passed": bool(vs_pop),
        "vs_dna_passed": bool(vs_dna),
        "passed": bool(vs_pop and vs_dna),
    }


def two_tower_bias(
    ctx: Context, users_vec: np.ndarray, items: np.ndarray, queries: QuerySet, base_metrics: dict[str, float]
) -> dict[str, Any]:
    """Fairness on validation NDCG@10, exposure of the top-10 lists, popularity-penalty trade-off."""
    cfg = ctx.cfg
    groups = ctx.user_groups(queries.user_ids)
    languages = ctx.movies["language"].astype(str).to_numpy()

    def evaluate(weight: float) -> dict[str, Any]:
        pct = None
        if weight:
            from vibespace_recsys.evaluate import popularity_percentile

            pct = popularity_percentile(ctx.popularity).astype(np.float32)

        def score(sl: slice) -> np.ndarray:
            s = users_vec[sl] @ items.T
            return s - weight * pct[None, :] if pct is not None else s

        topk = topk_from_scores(score, queries, 100)
        per_q = per_query_retrieval(topk, queries)
        metrics = retrieval_metrics(topk, queries, len(items), ctx.popularity)
        return {
            "recall_at_100": metrics["recall_at_100"],
            "ndcg_at_10": metrics["ndcg_at_10"],
            "fairness": bias_mod.fairness_report(
                per_q["ndcg_at_10"],
                groups,
                int(cfg.bias["min_group_users"]),
                float(cfg.bias["fairness_min_ratio"]),
            ),
            "exposure": bias_mod.exposure(
                topk, ctx.popularity, languages, float(cfg.bias["long_tail_share"])
            ),
        }

    sweep = bias_mod.try_mitigations(
        evaluate,
        [float(w) for w in cfg.bias["popularity_penalties"]],
        "recall_at_100",
        float(cfg.bias["max_accuracy_loss"]),
    )
    base = sweep["trials"][0]
    gate_failed = not base["fairness"]["passed"]
    adopted = sweep["adopted_weight"] if gate_failed else None
    return {
        "fairness": base["fairness"],
        "exposure": base["exposure"],
        "mitigation": {
            "needed": gate_failed,
            "adopted_weight": adopted,
            "trials": [
                {
                    "weight": t["weight"],
                    "recall_at_100": t["recall_at_100"],
                    "ndcg_at_10": t["ndcg_at_10"],
                    "accuracy_loss": t.get("accuracy_loss", 0.0),
                    "fairness_passed": t["fairness"]["passed"],
                    "history_ratio": t["fairness"]["groups"].get("history_group", {}).get("ratio"),
                    "language_ratio": t["fairness"]["groups"].get("language_group", {}).get("ratio"),
                    "long_tail_top10_share": t["exposure"]["long_tail_top10_share"],
                    "non_english_top10_share": t["exposure"]["non_english_top10_share"],
                }
                for t in sweep["trials"]
            ],
        },
        "passed": (not gate_failed) or adopted is not None,
    }


def serving_input_parity(
    ctx: Context, encoder: TwoTowerEncoder, queries: QuerySet, inputs: np.ndarray
) -> float:
    """Max |serving user input - training user input| for a few users rebuilt through :class:`UserState`.

    Guards the recency weighting (and the plain mean) against drifting apart between training and serving.
    """
    from vibespace_recsys.serving import UserState

    movie_ids = ctx.movies["movieId"].to_numpy()
    worst = 0.0
    for i in range(min(20, len(queries))):
        if queries.profile is None:
            break
        pos = movie_ids[queries.pos[i][queries.pos[i] >= 0]].tolist()
        neg = movie_ids[queries.neg[i][queries.neg[i] >= 0]].tolist()
        state = UserState(liked_ids=pos, skipped_ids=neg, profile_dna=queries.profile[i])
        worst = max(worst, float(np.abs(encoder.user_input(state) - inputs[i]).max()))
    return worst


def train_two_tower_step(
    ctx: Context, out_dir: Path, reports_dir: Path, use_tuned: bool = True
) -> dict[str, Any]:
    """Train, evaluate, gate, bias-check and export the two-tower model."""
    from vibespace_recsys.two_tower import (
        evaluate_model,
        onnx_parity,
        save_model_dir,
        train_two_tower,
        user_vectors,
    )

    cfg = ctx.cfg
    params = cfg.two_tower_params(use_tuned)
    rng = np.random.default_rng(cfg.random_seed)
    p = ctx.prepared
    t0 = time.monotonic()
    examples, train_pairs, n_extra = two_tower_training_data(ctx, params, rng)
    weights = group_weights(
        ctx, training_frame(ctx, params), examples.user_ids, params.get("group_reweight", 0)
    )
    half_life = params.get("recency_half_life")
    all_users = p.users["userId"].to_numpy()
    n_eval = min(int(params["eval_users"]), len(all_users))
    es_users = np.sort(rng.choice(all_users, size=n_eval, replace=False))
    es_queries = eval_queries(ctx, "val", es_users)
    val_q, test_q = eval_queries(ctx, "val"), eval_queries(ctx, "test")
    LOGGER.info(
        "Two-tower: %d training examples, %d validation / %d test users",
        len(examples),
        len(val_q),
        len(test_q),
    )

    baselines = {
        "val": evaluate_baselines(val_q, ctx.popularity, ctx.dna, p.plot),
        "test": evaluate_baselines(test_q, ctx.popularity, ctx.dna, p.plot),
    }
    result = train_two_tower(
        ctx.movie_inputs,
        examples,
        es_queries,
        ctx.popularity,
        params,
        cfg.random_seed,
        train_pairs=train_pairs,
        example_weights=weights,
    )
    model = result.model
    val_metrics, _, val_users = evaluate_model(
        model, ctx.movie_inputs, val_q, ctx.popularity, recency_half_life=half_life
    )
    test_metrics, _, _ = evaluate_model(
        model, ctx.movie_inputs, test_q, ctx.popularity, recency_half_life=half_life
    )
    gates = two_tower_gates(cfg, val_metrics, baselines["val"])

    model_dir = out_dir / "model"
    files = save_model_dir(
        model,
        model_dir,
        ctx.movies["movieId"].to_numpy(),
        ctx.movie_inputs,
        ctx.spec,
        params,
        int(params["history_len"]),
    )
    parity_inputs = user_inputs(
        ctx.movie_inputs, val_q.subset(np.arange(min(1000, len(val_q)))), recency_half_life=half_life
    )
    parity = onnx_parity(model, files["user_tower.onnx"], parity_inputs)
    if parity > 1e-5:
        raise RuntimeError(f"ONNX parity {parity:.2e} > 1e-5")
    # serving path check: the encoder built from the saved files gives the same top-10 for a few users
    encoder = TwoTowerEncoder.load(model_dir)
    serving_vecs = encoder.encode_inputs(parity_inputs[:50])
    serving_diff = float(np.abs(serving_vecs - val_users[:50]).max())
    serving_diff = max(serving_diff, serving_input_parity(ctx, encoder, val_q, parity_inputs))

    items = encoder.movie_vectors
    bias = two_tower_bias(
        ctx,
        user_vectors(model, user_inputs(ctx.movie_inputs, val_q, recency_half_life=half_life)),
        items,
        val_q,
        val_metrics,
    )
    all_passed = bool(gates["passed"] and bias["passed"])
    metrics = {
        **{f"val_{k}": v for k, v in val_metrics.items()},
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }
    card = {
        "model_type": "two_tower",
        "stage": cfg.data["catalog"],
        "params": {k: v for k, v in params.items() if k != "device"},
        "metrics": metrics,
        "baselines": baselines,
        "gates": gates,
        "bias_gate": {"passed": bias["passed"], "fairness": bias["fairness"]},
        "bias_summary": {"exposure": bias["exposure"], "mitigation": bias["mitigation"]},
        "gates_passed": all_passed,
        "gate_metric": TWO_TOWER_GATE_METRIC,
        "training": {
            "examples": len(examples),
            "best_epoch": result.best_epoch,
            "epochs_run": len(result.history),
            "stopped_by": result.stopped_by,
            "seconds": round(result.seconds, 1),
            "device": result.device,
            "early_stopping_users": n_eval,
            "extra_train_users": n_extra,
            "hard_negatives": int(params.get("hard_negatives", 0) or 0),
            "recency_half_life": half_life,
            "group_reweight": params.get("group_reweight", 0) or 0,
            "extra_train_focus": params.get("extra_train_focus") or "all",
            "final_temperature": float(model.temperature.detach()),
        },
        "onnx_parity_max_abs_diff": parity,
        "serving_parity_max_abs_diff": serving_diff,
        "split_hash": ctx.data_version["split_hash"],
        "data_version": ctx.data_version,
        "n_movies": int(len(ctx.movies)),
        "contract": "C3",
        "owner": "VibeSpace team",
        "intended_use": "candidate retrieval (top-200) for the VibeSpace recommendation flow",
    }
    write_json(out_dir / "model_card.json", card)
    write_json(
        out_dir / "features.json",
        {
            "movie_input_layout": ctx.spec.layout(),
            "movie_input_spec": ctx.spec.to_dict(),
            "user_input": "[mean movie input of last 50 likes | mean movie input of last 50 dislikes | profile DNA (12)]"
            + (f"; means weighted 0.5 ** (age / {half_life}) towards recent swipes" if half_life else ""),
            "embedding_dim": int(params["embedding_dim"]),
        },
    )
    write_json(reports_dir / "two_tower_metrics.json", {**card, "history": result.history})
    _two_tower_markdown(reports_dir / "two_tower_report.md", card, result.history)
    LOGGER.info(
        "Two-tower done in %.0fs: val R@100 %.4f, gates %s",
        time.monotonic() - t0,
        val_metrics["recall_at_100"],
        all_passed,
    )
    return {"card": card, "history": result.history, "out_dir": out_dir}


def _two_tower_markdown(path: Path, card: dict[str, Any], history: list[dict[str, float]]) -> None:
    m, b, g = card["metrics"], card["baselines"], card["gates"]
    lines = [
        "# Two-tower retrieval: results",
        "",
        f"Catalog: {card['n_movies']:,} movies · training examples: {card['training']['examples']:,} · "
        f"best epoch {card['training']['best_epoch']} of {card['training']['epochs_run']} "
        f"({card['training']['stopped_by']}, {card['training']['seconds']} s on {card['training']['device']}) · "
        f"split hash `{card['split_hash'][:16]}`",
        "",
        "| Model | Split | Recall@50 | Recall@100 | NDCG@10 | Coverage@100 | Mean popularity pct (top-10) |",
        "|---|---|---|---|---|---|---|",
    ]
    for split in ("val", "test"):
        lines.append(
            f"| two-tower | {split} | {m[f'{split}_recall_at_50']:.4f} | {m[f'{split}_recall_at_100']:.4f} | "
            f"{m[f'{split}_ndcg_at_10']:.4f} | {m[f'{split}_coverage_at_100']:.3f} | "
            f"{m[f'{split}_mean_popularity_pct_top10']:.3f} |"
        )
        for name, vals in b[split].items():
            lines.append(
                f"| {name} | {split} | {vals['recall_at_50']:.4f} | {vals['recall_at_100']:.4f} | "
                f"{vals['ndcg_at_10']:.4f} | {vals['coverage_at_100']:.3f} | {vals['mean_popularity_pct_top10']:.3f} |"
            )
    lines += [
        "",
        f"**Gate (validation):** Recall@100 {g['recall_at_100']:.4f} = {g['ratio_vs_popularity']:.2f} x popularity "
        f"({'pass' if g['vs_popularity_passed'] else 'FAIL'}, needs >= 1.2) and vs DNA similarity "
        f"{g['dna_similarity_recall_at_100']:.4f} ({'pass' if g['vs_dna_passed'] else 'FAIL'}).",
        f"**ONNX parity:** max |PyTorch - ONNX| = {card['onnx_parity_max_abs_diff']:.2e} on 1,000 users.",
        "",
        "## Training curve (early-stopping users)",
        "",
        "| Epoch | Loss | Temperature | Val Recall@100 |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {int(h['epoch'])} | {h['loss']:.4f} | {h['temperature']:.4f} | {h['val_recall_at_100']:.4f} |"
        for h in history
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------- ranker


def ranker_gates(cfg: RecsysConfig, val: dict[str, dict[str, float]]) -> dict[str, Any]:
    """NDCG@10 >= 1.05 x two-tower order (validation)."""
    r, tt = val["ranker"]["ndcg_at_10"], val["two_tower"]["ndcg_at_10"]
    need = cfg.gates["ranker_vs_two_tower"]
    return {
        "ndcg_at_10": r,
        "two_tower_ndcg_at_10": tt,
        "ratio_vs_two_tower": r / tt if tt > 0 else float("inf"),
        "required_ratio": need,
        "passed": bool(r >= need * tt),
    }


def load_two_tower_for_ranker(model_dir: Path) -> tuple[TwoTowerEncoder, Any]:
    """Serving encoder + a callable user tower (ONNX) for candidate generation."""
    encoder = TwoTowerEncoder.load(model_dir)
    return encoder, encoder.encode_inputs


def ranking_sets(ctx: Context, two_tower_dir: Path, queries: str | None = None) -> dict[str, Any]:
    """Ranker train / val / test query sets from the two-tower candidates.

    ``queries``: ``history`` (v2: whole history, target = last likes) or ``app`` (v2.1 app-like sessions);
    default ``ranker.training_queries``."""
    from vibespace_recsys.ranker import build_ranking_data

    queries = queries or str(ctx.cfg.ranker.get("training_queries", "history"))
    if queries not in ("history", "app"):
        raise ValueError(f"ranker.training_queries must be 'history' or 'app', got {queries!r}")

    encoder, tower = load_two_tower_for_ranker(two_tower_dir)
    if not np.array_equal(encoder.movie_ids, ctx.movies["movieId"].to_numpy()):
        raise ValueError("the two-tower bundle was built on a different catalog")
    p = ctx.prepared
    users = p.users
    catalog = ctx.ranker_catalog()
    k = int(ctx.cfg.ranker["candidates"])
    hl = int(ctx.cfg.two_tower["history_len"])
    common = {
        "movies": ctx.movies,
        "catalog": catalog,
        "movie_inputs": encoder.movie_inputs,
        "movie_vecs": encoder.movie_vectors,
        "user_tower": tower,
        "rows": ctx.rows,
        "dna": ctx.dna,
        "history_len": hl,
        "n_candidates": k,
        "sessions": ctx.session_sampler() if queries == "app" else None,
    }
    train_users = users.loc[users["ranker_split"] == "ranker_train", "userId"].to_numpy()
    val_users = users.loc[users["ranker_split"] == "ranker_val", "userId"].to_numpy()
    history_test = pd.concat([p.train, p.val], ignore_index=True)
    return {
        "train": build_ranking_data(p.train, p.val, train_users, **common),
        "val": build_ranking_data(p.train, p.val, val_users, **common),
        "test": build_ranking_data(history_test, p.test, users["userId"].to_numpy(), **common),
        "catalog": catalog,
        "queries": queries,
    }


def ranker_bias(ctx: Context, data: Any, scores: np.ndarray, base_ndcg: float) -> dict[str, Any]:
    """Fairness on validation NDCG@10 + exposure of the re-ranked top-10, popularity-penalty trade-off."""
    from vibespace_recsys.evaluate import popularity_percentile
    from vibespace_recsys.ranker import ranking_metrics

    cfg = ctx.cfg
    groups = ctx.user_groups(data.user_ids)
    languages = ctx.movies["language"].astype(str).to_numpy()
    pct = popularity_percentile(ctx.popularity)
    slices = data.query_slices()

    def evaluate(weight: float) -> dict[str, Any]:
        adjusted = np.empty_like(scores)
        top = np.zeros((len(slices), 10), dtype=np.int64)
        for q, sl in enumerate(slices):
            s = scores[sl]
            z = (s - s.mean()) / (s.std() + 1e-9)
            adjusted[sl] = z - weight * pct[data.movie_rows[sl]] * 4.0
            top[q] = data.movie_rows[sl][np.argsort(-adjusted[sl], kind="stable")[:10]]
        metrics = ranking_metrics(data, adjusted)
        return {
            "ndcg_at_10": metrics["ndcg_at_10"],
            "fairness": bias_mod.fairness_report(
                metrics["per_query_ndcg"],
                groups,
                int(cfg.bias["min_group_users"]),
                float(cfg.bias["fairness_min_ratio"]),
            ),
            "exposure": bias_mod.exposure(top, ctx.popularity, languages, float(cfg.bias["long_tail_share"])),
        }

    sweep = bias_mod.try_mitigations(
        evaluate,
        [float(w) for w in cfg.bias["popularity_penalties"]],
        "ndcg_at_10",
        float(cfg.bias["max_accuracy_loss"]),
    )
    base = sweep["trials"][0]
    gate_failed = not base["fairness"]["passed"]
    adopted = sweep["adopted_weight"] if gate_failed else None
    return {
        "fairness": base["fairness"],
        "exposure": base["exposure"],
        "mitigation": {
            "needed": gate_failed,
            "adopted_weight": adopted,
            "note": "penalty applied to the per-request z-scored ranker score: z - 4·λ·popularity percentile",
            "trials": [
                {
                    "weight": t["weight"],
                    "ndcg_at_10": t["ndcg_at_10"],
                    "accuracy_loss": t.get("accuracy_loss", 0.0),
                    "fairness_passed": t["fairness"]["passed"],
                    "history_ratio": t["fairness"]["groups"].get("history_group", {}).get("ratio"),
                    "language_ratio": t["fairness"]["groups"].get("language_group", {}).get("ratio"),
                    "long_tail_top10_share": t["exposure"]["long_tail_top10_share"],
                    "non_english_top10_share": t["exposure"]["non_english_top10_share"],
                }
                for t in sweep["trials"]
            ],
        },
        "passed": (not gate_failed) or adopted is not None,
    }


def train_ranker_step(
    ctx: Context,
    two_tower_dir: Path,
    out_dir: Path,
    reports_dir: Path,
    use_tuned: bool = True,
    sets: dict[str, Any] | None = None,
    explain_rows: int | None = None,
) -> dict[str, Any]:
    """Build the query sets, train, compare orders, gate, bias-check, explain and save the ranker."""
    from vibespace_recsys.ranker import (
        compare_orders,
        explain,
        feature_set,
        predict,
        save_ranker_dir,
        train_ranker,
    )

    cfg = ctx.cfg
    t0 = time.monotonic()
    sets = sets or ranking_sets(ctx, two_tower_dir)
    params = cfg.ranker_params(use_tuned)
    feature_set_name = str(cfg.ranker.get("feature_set", "legacy"))
    columns = feature_set(feature_set_name)
    booster = train_ranker(
        sets["train"],
        sets["val"],
        params,
        cfg.random_seed,
        int(cfg.ranker["early_stopping_rounds"]),
        feature_columns=columns,
    )
    val_scores, test_scores = predict(booster, sets["val"]), predict(booster, sets["test"])
    val_cmp = compare_orders(sets["val"], val_scores, ctx.popularity)
    test_cmp = compare_orders(sets["test"], test_scores, ctx.popularity)
    gates = ranker_gates(cfg, val_cmp)
    bias = ranker_bias(ctx, sets["val"], val_scores, val_cmp["ranker"]["ndcg_at_10"])
    explanation = explain(
        booster,
        sets["val"],
        reports_dir / "explain",
        explain_rows or int(cfg.ranker["shap_rows"]),
        cfg.random_seed,
    )
    two_tower_card = (
        json.loads((two_tower_dir.parent / "model_card.json").read_text(encoding="utf-8"))
        if (two_tower_dir.parent / "model_card.json").is_file()
        else {}
    )
    meta = {
        "best_iteration": int(booster.best_iteration),
        "params": params,
        "candidates": int(cfg.ranker["candidates"]),
        "two_tower_version": two_tower_card.get("version"),
        "feature_set": feature_set_name,
        "training_queries": sets.get("queries", "history"),
    }
    save_ranker_dir(booster, out_dir / "model", ctx.ranker_catalog_frame(), ctx.prepared.plot, meta)
    metrics = {
        **{f"val_{k}": v for k, v in val_cmp["ranker"].items()},
        **{f"test_{k}": v for k, v in test_cmp["ranker"].items()},
    }
    stats = {
        name: {
            "queries": len(d.groups),
            "rows": len(d.labels),
            "queries_with_relevant": int(
                sum(1 for sl in d.query_slices() if d.labels[sl].max(initial=0) > 0)
            ),
            "positive_rows": int((d.labels > 0).sum()),
        }
        for name, d in sets.items()
        if name not in ("catalog", "queries")
    }
    all_passed = bool(gates["passed"] and bias["passed"])
    card = {
        "model_type": "lightgbm_lambdarank",
        "stage": cfg.data["catalog"],
        "params": params,
        "best_iteration": int(booster.best_iteration),
        "metrics": metrics,
        "comparison": {"val": val_cmp, "test": test_cmp},
        "gates": gates,
        "bias_gate": {"passed": bias["passed"], "fairness": bias["fairness"]},
        "bias_summary": {"exposure": bias["exposure"], "mitigation": bias["mitigation"]},
        "gates_passed": all_passed,
        "gate_metric": RANKER_GATE_METRIC,
        "query_sets": stats,
        "explainability": explanation,
        "feature_columns": list(columns),
        "feature_set": feature_set_name,
        "training_queries": sets.get("queries", "history"),
        "signals": ctx.signals()[1],
        "split_hash": ctx.data_version["split_hash"],
        "data_version": ctx.data_version,
        "two_tower_bundle": two_tower_card.get("bundle_version"),
        "contract": "C3",
        "owner": "VibeSpace team",
        "intended_use": "re-rank ~200 retrieved candidates before the MMR diversity step",
        "seconds": round(time.monotonic() - t0, 1),
    }
    write_json(out_dir / "model_card.json", card)
    write_json(
        out_dir / "features.json",
        {
            "feature_columns": list(columns),
            "all_feature_columns": list(FEATURE_COLUMNS),
            "catalog_columns": list(CATALOG_COLUMNS),
            "signal_columns": list(SIGNAL_COLUMNS),
        },
    )
    write_json(reports_dir / "ranker_metrics.json", card)
    _ranker_markdown(reports_dir / "ranker_report.md", card)
    LOGGER.info(
        "Ranker done in %.0fs: val NDCG@10 %.4f (two-tower %.4f), gates %s",
        time.monotonic() - t0,
        gates["ndcg_at_10"],
        gates["two_tower_ndcg_at_10"],
        all_passed,
    )
    return {"card": card, "out_dir": out_dir, "booster": booster, "sets": sets}


def _ranker_markdown(path: Path, card: dict[str, Any]) -> None:
    g = card["gates"]
    lines = [
        "# LightGBM LambdaRank ranker: results",
        "",
        f"Best iteration {card['best_iteration']} · split hash `{card['split_hash'][:16]}`",
        "",
        "| Query set | Queries | With a relevant candidate | Rows | Positive rows |",
        "|---|---|---|---|---|",
    ]
    for name, s in card["query_sets"].items():
        lines.append(
            f"| {name} | {s['queries']:,} | {s['queries_with_relevant']:,} | {s['rows']:,} | {s['positive_rows']:,} |"
        )
    lines += ["", "| Order | Split | NDCG@10 | MAP@10 | Recall@10 |", "|---|---|---|---|---|"]
    for split in ("val", "test"):
        for name, vals in card["comparison"][split].items():
            lines.append(
                f"| {name} | {split} | {vals['ndcg_at_10']:.4f} | {vals['map_at_10']:.4f} | {vals['recall_at_10']:.4f} |"
            )
    lines += [
        "",
        f"**Gate (validation):** NDCG@10 {g['ndcg_at_10']:.4f} = {g['ratio_vs_two_tower']:.3f} x two-tower order "
        f"({'pass' if g['passed'] else 'FAIL'}, needs >= {g['required_ratio']}).",
        "",
        "Metrics are computed on queries with at least one relevant candidate (graded labels 2 / 1 / 0).",
        "",
        "## Top features",
        "",
        "| Feature | Gain share | | Feature | Mean abs SHAP |",
        "|---|---|---|---|---|",
    ]
    gains = list(card["explainability"]["top_gain"].items())
    shaps = list(card["explainability"]["top_shap"].items())
    for (gf, gv), (sf, sv) in zip(gains, shaps, strict=False):
        lines.append(f"| {gf} | {gv:.3f} | | {sf} | {sv:.4f} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------- bias report


def bias_markdown(path: Path, two_tower: dict[str, Any], ranker: dict[str, Any]) -> Path:
    """``bias_report.md`` for both models (validation)."""
    lines = ["# Bias and exposure report (validation)", ""]
    for title, card in (("Two-tower retrieval", two_tower), ("LightGBM ranker", ranker)):
        fair = card["bias_gate"]["fairness"]
        expo = card["bias_summary"]["exposure"]
        mit = card["bias_summary"]["mitigation"]
        lines += [f"## {title}", "", "| Grouping | Group | Queries | NDCG@10 |", "|---|---|---|---|"]
        for col, g in fair["groups"].items():
            for name, vals in g["groups"].items():
                lines.append(f"| {col} | {name} | {int(vals['n']):,} | {vals['mean']:.4f} |")
        lines.append("")
        for col, g in fair["groups"].items():
            ratio = "n/a" if g["ratio"] is None else f"{g['ratio']:.3f}"
            state = "pass" if g["passed"] else "FAIL"
            lines.append(
                f"- {col}: {g['compared'][0]} vs {g['compared'][1]} ratio {ratio} ({state}"
                f"{'' if g['gated'] else ', not gated: group too small'})"
            )
        lines += [
            "",
            f"Exposure: long-tail movies (bottom 80% by popularity) are {expo['long_tail_catalog_share']:.1%} of the "
            f"catalog and {expo['long_tail_top10_share']:.1%} of top-10 slots; non-English movies are "
            f"{expo['non_english_catalog_share']:.1%} of the catalog and {expo['non_english_top10_share']:.1%} of top-10 slots.",
            "",
            "Popularity-penalty trade-off:",
            "",
            "| λ | Accuracy | Accuracy loss | Long-tail top-10 share | Non-English top-10 share | History ratio | Language ratio |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in mit["trials"]:
            acc = t.get("recall_at_100", t.get("ndcg_at_10"))
            hr = "n/a" if t["history_ratio"] is None else f"{t['history_ratio']:.3f}"
            lr = "n/a" if t["language_ratio"] is None else f"{t['language_ratio']:.3f}"
            lines.append(
                f"| {t['weight']} | {acc:.4f} | {t['accuracy_loss']:.1%} | {t['long_tail_top10_share']:.1%} | "
                f"{t['non_english_top10_share']:.1%} | {hr} | {lr} |"
            )
        adopted = mit["adopted_weight"]
        lines += [
            "",
            f"Mitigation needed: {'yes' if mit['needed'] else 'no'}; adopted: {adopted if adopted is not None else 'none'}.",
            "",
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------- tracking wrapper


def track(
    cfg: RecsysConfig, ctx: Context, name: str, card: dict[str, Any], artifacts: list[Path]
) -> str | None:
    """Log one finished step to MLflow; returns the run id."""
    try:
        tracking.setup_tracking(cfg)
        with tracking.run(name, tags=tracking.run_tags(cfg, ctx.data_version, name)) as active:
            tracking.log_params(dict(card.get("params") or {}))
            tracking.log_metrics(
                {k: v for k, v in card.get("metrics", {}).items() if isinstance(v, int | float)}
            )
            tracking.log_metrics(
                {
                    f"gate_{k}": float(v)
                    for k, v in card.get("gates", {}).items()
                    if isinstance(v, int | float | bool)
                }
            )
            tracking.log_artifacts([a for a in artifacts if a.exists()])
            return str(active.info.run_id)
    except Exception as exc:  # pragma: no cover - tracking must never fail a training run
        LOGGER.warning("MLflow logging failed: %s", exc)
        return None


def result_summary(card: dict[str, Any]) -> dict[str, Any]:
    """Short form for CLI output."""
    return {
        "model_type": card["model_type"],
        "gates_passed": card["gates_passed"],
        "gates": _round({k: v for k, v in card["gates"].items() if not isinstance(v, dict)}),
        "bias_passed": card["bias_gate"]["passed"],
        "metrics": _round({k: v for k, v in card["metrics"].items() if "n_queries" not in k}),
    }
