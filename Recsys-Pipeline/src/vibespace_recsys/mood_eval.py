"""Mood-session evaluator (v2.1): how a ranker behaves in app sessions, per UI mood.

For every UI mood of ``Deployment/configs/mood_mapping_ui.yaml``, without a feeling and with each feeling:

1. *start*: the app's state of a new viewer (target = session = profile = the resolved mood target, the
   mood's weights, no swipes); candidates = the 150 nearest movies by weighted DNA distance to the session
   vector (the app's DNA retriever) plus the two-tower top 100; the model orders them; the top 10 are shown;
2. *swipes*: a simulated viewer whose intent is the mood likes the 5 shown movies that fit it best (an intent
   genre first, then the smallest weighted DNA distance to the target) and passes the other 5; the session
   vector is replayed with the app rates (like 0.3, skip 0.15);
3. *after swipes*: new candidates (seen excluded), ordered again; the top 20 are measured.

Metrics of a top-20 list: ``genre_fit`` (share with an intent genre of the mood, ``mood_eval.intent_genres``),
``diversity`` (1 - mean pairwise cosine of the plot embeddings), ``playable_trailers`` (share),
``major_services`` (share on a major subscription service, D1 tier), ``complexity_kw`` (mean D1 complexity
keyword score; reported for Mind-blown and Thoughtful) and ``dna_distance`` (mean weighted distance to the
target).
These are offline proxies of what the app shows before its MMR diversity step and keyword boost; the report
is non-blocking (it never gates a promotion). Every compared model sees the same moods, feelings and rules.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vibespace_recsys.app_sessions import MoodMapping, resolve, session_vector
from vibespace_recsys.serving import RankerCatalog, TwoTowerEncoder, UserState, build_ranker_features

Scorer = Callable[[pd.DataFrame], np.ndarray]
KEYWORD_MOODS = ("mind_blown", "thoughtful")
DEFAULT_INTENT_GENRES: dict[str, list[str]] = {
    "hyped": ["action", "thriller", "adventure", "crime"],
    "cozy": ["comedy", "family", "animation", "romance"],
    "inspired": ["drama", "history", "music", "documentary"],
    "scared": ["horror", "thriller"],
    "laughing": ["comedy"],
    "mind_blown": ["science_fiction", "mystery", "thriller"],
    "in_love": ["romance"],
    "thoughtful": ["drama", "mystery", "history", "documentary"],
}
METRICS = ("genre_fit", "diversity", "playable_trailers", "major_services", "complexity_kw", "dna_distance")


@dataclass
class SessionResult:
    """Metrics of one model in one simulated session."""

    model: str
    mood: str
    feeling: str | None
    stage: str  # start | after_swipes
    metrics: dict[str, float]


def two_tower_order(features: pd.DataFrame) -> np.ndarray:
    """Reference order: the two-tower score."""
    return np.nan_to_num(features["two_tower_score"].to_numpy(dtype=np.float64), nan=-np.inf)


def dna_order(features: pd.DataFrame) -> np.ndarray:
    """Reference order: closest to the mood target (the app's score ranker without its quality term)."""
    return -np.nan_to_num(features["dna_dist_target"].to_numpy(dtype=np.float64), nan=np.inf)


def _weighted_distance(dna: np.ndarray, ref: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sqrt(((dna - ref[None, :]) ** 2) @ weights)


def candidates(
    state: UserState,
    catalog: RankerCatalog,
    encoder: TwoTowerEncoder | None,
    n_dna: int = 150,
    n_two_tower: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate ids (DNA neighbours of the session vector + two-tower top) and their two-tower scores."""
    seen = state.seen_ids()
    session = np.asarray(state.session_dna, dtype=np.float64)
    dist = _weighted_distance(catalog.dna, session, state.weights())
    if seen:
        dist = dist.copy()
        dist[catalog.known_rows(seen)] = np.inf
    near = catalog.movie_ids[np.argsort(dist, kind="stable")[:n_dna]]
    ids = list(dict.fromkeys(int(m) for m in near))
    scores: dict[int, float] = {}
    if encoder is not None:
        tt_ids, tt_scores = encoder.top_k(encoder.encode_user(state), n_two_tower, exclude=seen)
        for m, sc in zip(tt_ids, tt_scores, strict=True):
            scores[int(m)] = float(sc)
            if int(m) not in ids:
                ids.append(int(m))
        missing = [m for m in ids if m not in scores]
        if missing:
            for m, sc in zip(missing, encoder.score(encoder.encode_user(state), missing), strict=True):
                scores[m] = float(sc)
    arr = np.array(ids, dtype=np.int64)
    known = catalog.rows(arr) >= 0
    arr = arr[known]
    return arr, np.array([scores.get(int(m), np.nan) for m in arr], dtype=np.float64)


def list_metrics(
    ids: Sequence[int] | np.ndarray,
    catalog: RankerCatalog,
    intent: Sequence[str],
    target: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    """Metrics of one recommendation list (see the module docstring)."""
    rows = catalog.known_rows(ids)
    if not len(rows):
        return dict.fromkeys(METRICS, float("nan"))
    cols = [catalog.genre_names.index(g) for g in intent if g in catalog.genre_names]
    fit = float((catalog.genres[rows][:, cols].sum(axis=1) > 0).mean()) if cols else float("nan")
    plot = catalog.plot[rows][np.asarray(catalog.has_plot)[rows]]
    if len(plot) > 1:
        sims = plot @ plot.T
        n = len(plot)
        diversity = float(1.0 - (sims.sum() - np.trace(sims)) / (n * (n - 1)))
    else:
        diversity = float("nan")
    sig = catalog.signals
    return {
        "genre_fit": fit,
        "diversity": diversity,
        "playable_trailers": float(np.nanmean(sig["has_playable_trailer"][rows]))
        if np.isfinite(sig["has_playable_trailer"][rows]).any()
        else float("nan"),
        "major_services": float(np.mean(sig["provider_tier"][rows] >= 3.0))
        if np.isfinite(sig["provider_tier"][rows]).any()
        else float("nan"),
        "complexity_kw": float(np.nanmean(sig["complexity_kw_score"][rows]))
        if np.isfinite(sig["complexity_kw_score"][rows]).any()
        else float("nan"),
        "dna_distance": float(_weighted_distance(catalog.dna[rows], target, weights).mean()),
    }


def _order(
    scorer: Scorer,
    state: UserState,
    ids: np.ndarray,
    tt: np.ndarray,
    catalog: RankerCatalog,
    now_year: float,
    rows_out: list[pd.DataFrame] | None,
) -> np.ndarray:
    feats = build_ranker_features(state, ids, catalog, two_tower_scores=tt, now_year=now_year)
    if rows_out is not None:
        rows_out.append(feats)
    scores = np.asarray(scorer(feats), dtype=np.float64)
    return ids[np.argsort(-scores, kind="stable")]


def simulate_session(
    scorer: Scorer,
    mapping: MoodMapping,
    mood: str,
    feeling: str | None,
    catalog: RankerCatalog,
    encoder: TwoTowerEncoder | None,
    intent: Sequence[str],
    now_year: float = 2026.0,
    feature_rows: list[pd.DataFrame] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Metrics of the top 20 at the start and after 5 likes / 5 passes (one model, one mood, one feeling).

    ``feature_rows`` collects the feature rows after the swipes (a session with likes, like a training
    query)."""
    target, weights = resolve(mapping, [mood], feeling)
    state = UserState(session_dna=target, profile_dna=target, target_dna=target, target_weights=weights)
    ids, tt = candidates(state, catalog, encoder)
    ranked = _order(scorer, state, ids, tt, catalog, now_year, None)
    start = list_metrics(ranked[:20], catalog, intent, target, weights)
    shown = ranked[:10]
    rows = catalog.rows(shown)
    cols = [catalog.genre_names.index(g) for g in intent if g in catalog.genre_names]
    fits = catalog.genres[rows][:, cols].sum(axis=1) > 0 if cols else np.zeros(len(rows), dtype=bool)
    dist = _weighted_distance(catalog.dna[rows], target, weights)
    order = np.lexsort((dist, ~fits))  # intent genre first, then closest to the target
    liked = [int(m) for m in shown[order[:5]]]
    passed = [int(m) for m in shown[order[5:]]]
    steps = [(catalog.dna[catalog.rows([m])[0]], "skip") for m in passed]
    steps += [(catalog.dna[catalog.rows([m])[0]], "like") for m in liked]
    state = UserState(
        liked_ids=liked,
        skipped_ids=passed,
        session_dna=session_vector(target, steps),
        profile_dna=target,
        target_dna=target,
        target_weights=weights,
    )
    ids, tt = candidates(state, catalog, encoder)
    ranked = _order(scorer, state, ids, tt, catalog, now_year, feature_rows)
    return start, list_metrics(ranked[:20], catalog, intent, target, weights)


def evaluate_models(
    models: dict[str, Scorer],
    mapping: MoodMapping,
    catalog: RankerCatalog,
    encoder: TwoTowerEncoder | None,
    intent_genres: dict[str, list[str]] | None = None,
    feelings: Sequence[str | None] | None = None,
    now_year: float = 2026.0,
    keep_features: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """One row per model x mood x feeling x stage with the metrics; optionally the feature rows of model
    ``keep_features`` (the simulated serving rows used by the skew report)."""
    intent = {**DEFAULT_INTENT_GENRES, **(intent_genres or {})}
    feel: list[str | None] = list(feelings) if feelings is not None else [None, *sorted(mapping.feelings)]
    rows: list[dict[str, Any]] = []
    kept: list[pd.DataFrame] = []
    for name, scorer in models.items():
        for mood in mapping.mood_ids:
            for feeling in feel:
                out = kept if name == keep_features else None
                start, after = simulate_session(
                    scorer, mapping, mood, feeling, catalog, encoder, intent.get(mood, []), now_year, out
                )
                for stage, metrics in (("start", start), ("after_swipes", after)):
                    rows.append(
                        {"model": name, "mood": mood, "feeling": feeling or "none", "stage": stage, **metrics}
                    )
    return pd.DataFrame(rows), (pd.concat(kept, ignore_index=True) if kept else None)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics per model x mood after the swipes (over the feelings)."""
    after = results[results["stage"] == "after_swipes"]
    return after.groupby(["model", "mood"], sort=False)[list(METRICS)].mean().reset_index()


def report_markdown(results: pd.DataFrame, path: Path, title: str = "Mood-session evaluation") -> Path:
    """``mood_eval.md``: per-mood table after swipes, overall means per model and stage."""
    summary = summarise(results)
    overall = results.groupby(["model", "stage"], sort=False)[list(METRICS)].mean().reset_index()
    kw = results[(results["stage"] == "after_swipes") & results["mood"].isin(KEYWORD_MOODS)]
    kw_table = kw.groupby(["model", "mood"], sort=False)["complexity_kw"].mean().unstack("mood")
    lines = [
        f"# {title}",
        "",
        "Simulated app sessions per UI mood (no feeling and each feeling), 10 cards shown, "
        "5 likes / 5 passes by an intent-driven viewer, then the top 20 measured. Non-blocking report "
        "(offline proxies; the app adds MMR diversity and the keyword boost afterwards).",
        "",
        "## Overall (mean over moods and feelings)",
        "",
        "| Model | Stage | " + " | ".join(METRICS) + " |",
        "|---|---|" + "---|" * len(METRICS),
    ]
    for _, r in overall.iterrows():
        lines.append(f"| {r['model']} | {r['stage']} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |")
    lines += [
        "",
        "## Mind-blown / Thoughtful: mean complexity keyword score of the top 20 (after swipes)",
        "",
        "| Model | " + " | ".join(kw_table.columns) + " |",
        "|---|" + "---|" * len(kw_table.columns),
    ]
    for model, r in kw_table.iterrows():
        lines.append(f"| {model} | " + " | ".join(f"{v:.3f}" for v in r.to_numpy()) + " |")
    lines += [
        "",
        "## Per mood (after swipes, mean over feelings)",
        "",
        "| Model | Mood | " + " | ".join(METRICS) + " |",
        "|---|---|" + "---|" * len(METRICS),
    ]
    for _, r in summary.iterrows():
        lines.append(f"| {r['model']} | {r['mood']} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_reports(
    results: pd.DataFrame, out_dir: Path, title: str = "Mood-session evaluation"
) -> dict[str, Path]:
    """``mood_eval.csv``, ``mood_eval.json`` (overall means) and ``mood_eval.md`` in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / "mood_eval.csv"
    results.to_csv(csv, index=False, float_format="%.5f", lineterminator="\n")
    overall = results.groupby(["model", "stage"], sort=False)[list(METRICS)].mean()
    payload = {
        f"{m}|{s}": {k: (None if not np.isfinite(v) else round(float(v), 5)) for k, v in row.items()}
        for (m, s), row in overall.iterrows()
    }
    js = out_dir / "mood_eval.json"
    js.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"csv": csv, "json": js, "md": report_markdown(results, out_dir / "mood_eval.md", title)}


# ---------------------------------------------------------------------------- feature skew


def psi(reference: np.ndarray, other: np.ndarray, bins: int = 10) -> float:
    """Population stability index of ``other`` against ``reference``.

    Bin edges = the distinct quantiles of both samples together, so discrete features (flags, counts) get one
    bin per value instead of collapsing into one; a value equal to an edge falls in that edge's bin; missing
    values form their own bin."""
    ref = np.asarray(reference, dtype=np.float64)
    oth = np.asarray(other, dtype=np.float64)
    both = np.concatenate([ref[np.isfinite(ref)], oth[np.isfinite(oth)]])
    edges = np.unique(np.quantile(both, np.linspace(0, 1, bins + 1))) if len(both) else np.array([0.0])

    def shares(x: np.ndarray) -> np.ndarray:
        fin = np.isfinite(x)
        idx = np.clip(np.searchsorted(edges, x[fin], side="right") - 1, 0, len(edges) - 1)
        counts = np.bincount(idx, minlength=len(edges)).astype(float)
        counts = np.append(counts, float((~fin).sum()))
        return (counts + 0.5) / (counts.sum() + 0.5 * len(counts))

    p, q = shares(ref), shares(oth)
    return float(np.sum((q - p) * np.log(q / p)))


CANDIDATE_FEATURES = ("two_tower_score", "two_tower_rank")
STATE_FEATURES = (
    "dna_dist_profile",
    "dna_dist_target",
    "dna_dist_session",
    "plot_sim_profile",
    "genre_overlap",
    "language_match",
    "year_gap",
    "user_history_len",
)


def feature_group(column: str) -> str:
    """``user state`` (what the app-like targets change), ``candidates`` (retrieval) or ``movie``."""
    if column in CANDIDATE_FEATURES:
        return "candidates"
    if column in STATE_FEATURES or column.startswith("dna_absdiff_"):
        return "user state"
    return "movie"


def feature_skew(
    serving: pd.DataFrame, training: dict[str, pd.DataFrame], columns: Sequence[str]
) -> pd.DataFrame:
    """PSI of each feature: training rows (per named training set) against the simulated serving rows, with
    the feature group (see :func:`feature_group`)."""
    out = {
        name: [psi(serving[c].to_numpy(), frame[c].to_numpy()) for c in columns]
        for name, frame in training.items()
    }
    table = pd.DataFrame(out, index=list(columns))
    table["group"] = [feature_group(c) for c in columns]
    return table


# ---------------------------------------------------------------------------- CI / CLI entry point


def run_report(
    mapping_path: Path | None,
    two_tower_dir: Path,
    ranker_dir: Path,
    out_dir: Path,
    champion: Scorer | None = None,
    intent_genres: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Mood-session report of a trained ranker bundle (vs the champion when given) in ``out_dir``.

    Non-blocking by design: returns ``{"status": ...}`` and never raises for a missing mood file."""
    from vibespace_recsys.app_sessions import load_mood_mapping
    from vibespace_recsys.serving import Ranker

    if mapping_path is None or not Path(mapping_path).is_file():
        return {"status": "skipped", "reason": f"mood mapping not found ({mapping_path})"}
    mapping = load_mood_mapping(Path(mapping_path))
    catalog = RankerCatalog.load(ranker_dir)
    encoder = TwoTowerEncoder.load(two_tower_dir)
    models: dict[str, Scorer] = {"two_tower_order": two_tower_order}
    if champion is not None:
        models["champion"] = champion
    models["new"] = Ranker.load(ranker_dir).score
    results, _ = evaluate_models(models, mapping, catalog, encoder, intent_genres)
    paths = write_reports(results, out_dir, "Mood-session evaluation: new ranker vs champion")
    after = (
        results[results["stage"] == "after_swipes"].groupby("model")[["genre_fit", "complexity_kw"]].mean()
    )
    return {
        "status": "done",
        "report": str(paths["md"]),
        "models": list(models),
        "after_swipes": {m: {k: round(float(v), 4) for k, v in r.items()} for m, r in after.iterrows()},
    }
