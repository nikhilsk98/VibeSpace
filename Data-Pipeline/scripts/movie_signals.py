"""Movie signals (contract D1): a keyword-based complexity score for every full-catalog movie.

The Movie DNA mapping v1 builds ``complexity`` from Tag Genome tags; it separates mind-bending films poorly
(genre AUC ~0.59). This module adds an independent signal from TMDB keywords:

* :func:`derive_keywords` selects keywords that are frequent in a curated set of clearly complex films, absent
  from a curated set of clearly simple films, **and** enriched in the top-complexity Tag Genome movies (two
  independent sources, so one-off keywords such as ``"wealthy man"`` do not survive). Run it with
  ``python -m scripts.movie_signals derive`` to rewrite ``configs/complexity_keywords.yaml``.
* :func:`score_movie` turns the matched keywords into ``complexity_kw_score`` (0-1): saturating weighted
  evidence ``1 - exp(-E / tau)`` on top of a small Mystery / Science Fiction / Thriller prior.
* :func:`run_build_movie_signals` is the DVC stage ``build_movie_signals``: it writes
  ``catalog_full/movie_signals.parquet``, validates it (Great Expectations suite, genre AUC, curated accuracy,
  correlation with the existing complexity label) and writes ``reports/movie_signals_report.md``.

Offline and deterministic: the stage only reads the catalog, the DNA labels and the YAML file.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from scripts.config import PipelineConfig
from scripts.exceptions import ConfigError, ValidationFailedError
from scripts.gx_suites import ExpectationSpec, _between, _exists, _in_set, _min_rows, _not_null, _unique
from scripts.io_utils import ensure_dir, read_parquet, write_json, write_parquet, write_text
from scripts.logging_utils import get_logger

logger = get_logger(__name__)

KEYWORDS_FILE = "complexity_keywords.yaml"
SIGNALS_FILE = "movie_signals.parquet"
REPORT_FILE = "movie_signals_report.md"
CATALOG_FILE = "movies_catalog.parquet"
LABELS_FILE = "movie_dna_labels.parquet"
SIGNAL_COLUMNS = ["movieId", "complexity_kw_score", "complexity_keywords", "mindbend_flag", "signals_version"]
GENRE_TARGET = ("mystery", "science_fiction")  # positive class of the genre AUC check

# acceptance gates (v2.1 plan, Part A)
MIN_GENRE_AUC = 0.70
MIN_CURATED_ACCURACY = 0.90
MIN_CURATED_FILMS = 10  # below this (sample runs) the curated check is reported but not enforced


# ----- configuration --------------------------------------------------------------------------------


@dataclass(frozen=True)
class DeriveParams:
    """Thresholds of the keyword selection (stored in the YAML so the derivation is reproducible)."""

    label_high_quantile: float = 0.85  # Tag Genome "complex" = complexity label >= this quantile
    label_low_quantile: float = 0.50  # Tag Genome "simple" = complexity label <= this quantile
    min_curated_support: int = 2  # positive keyword: in >= 2 curated complex films ...
    max_simple_support: int = 0  # ... and in no curated simple film
    min_label_support: int = 5  # ... and in >= 5 top-complexity genome films
    min_label_lift: float = 4.0  # ... with lift >= 4 versus the low-complexity genome films
    neg_min_curated_support: int = 2  # negative keyword: in >= 2 curated simple films, no complex film
    neg_min_label_support: int = 20  # ... in >= 20 low-complexity genome films
    neg_min_label_lift: float = 4.0  # ... with lift >= 4 towards low complexity
    # manual review: time-period tags and plot-incidental keywords say nothing about how complex a film is
    exclude_pattern: str = r"^\d{2,4}s$"
    exclude: tuple[str, ...] = ("violent husband",)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out["exclude"] = list(self.exclude)
        return out

    def excluded(self, keyword: str) -> bool:
        return keyword in self.exclude or bool(re.match(self.exclude_pattern, keyword))


@dataclass(frozen=True)
class KeywordConfig:
    """Contents of ``configs/complexity_keywords.yaml``."""

    version: str
    positive: dict[str, float]
    negative: dict[str, float]
    genre_prior: dict[str, float]
    prior_cap: float = 0.12
    tau: float = 0.9
    flag_threshold: float = 0.6
    flag_min_keywords: int = 2
    curated_threshold: float = 0.5
    curated_complex: list[dict[str, Any]] = field(default_factory=list)
    curated_simple: list[dict[str, Any]] = field(default_factory=list)
    derive: DeriveParams = field(default_factory=DeriveParams)

    @property
    def complex_ids(self) -> list[int]:
        return [int(f["movieId"]) for f in self.curated_complex]

    @property
    def simple_ids(self) -> list[int]:
        return [int(f["movieId"]) for f in self.curated_simple]


def _weights(raw: Any, name: str) -> dict[str, float]:
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(f"{KEYWORDS_FILE}: '{name}' must be a non-empty mapping keyword -> weight")
    out: dict[str, float] = {}
    for key, value in raw.items():
        weight = float(value)
        if not 0.0 <= weight <= 1.0:
            raise ConfigError(f"{KEYWORDS_FILE}: weight of '{key}' in '{name}' must be in [0, 1], got {weight}")
        out[normalize_keyword(str(key))] = weight
    return out


def _derive_params(raw: dict[str, Any]) -> DeriveParams:
    values = dict(raw)
    if "exclude" in values:
        values["exclude"] = tuple(values["exclude"])
    return DeriveParams(**values)


def load_keyword_config(path: Path) -> KeywordConfig:
    """Read and check the keyword file."""
    if not path.exists():
        raise ConfigError(f"Keyword file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        scoring = raw.get("scoring", {})
        cfg = KeywordConfig(
            version=str(raw["version"]),
            positive=_weights(raw.get("positive"), "positive"),
            negative=_weights(raw.get("negative") or {"__none__": 0.0}, "negative"),
            genre_prior={str(k): float(v) for k, v in (scoring.get("genre_prior") or {}).items()},
            prior_cap=float(scoring.get("prior_cap", 0.12)),
            tau=float(scoring.get("tau", 0.9)),
            flag_threshold=float(scoring.get("flag_threshold", 0.6)),
            flag_min_keywords=int(scoring.get("flag_min_keywords", 2)),
            curated_threshold=float(scoring.get("curated_threshold", 0.5)),
            curated_complex=list((raw.get("curated") or {}).get("complex") or []),
            curated_simple=list((raw.get("curated") or {}).get("simple") or []),
            derive=_derive_params((raw.get("method") or {}).get("params") or {}),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{KEYWORDS_FILE} is malformed: {exc}") from exc
    if cfg.tau <= 0 or not 0 <= cfg.prior_cap < 1:
        raise ConfigError(f"{KEYWORDS_FILE}: tau must be > 0 and prior_cap in [0, 1)")
    overlap = set(cfg.positive) & set(cfg.negative)
    if overlap:
        raise ConfigError(f"{KEYWORDS_FILE}: keywords in both lists: {sorted(overlap)}")
    return cfg


# ----- scoring --------------------------------------------------------------------------------------


def normalize_keyword(keyword: str) -> str:
    """Lower-case, trimmed, single-spaced keyword (TMDB keywords are already lower-case)."""
    return " ".join(keyword.strip().lower().split())


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def score_movie(keywords: Any, genres: Any, cfg: KeywordConfig) -> tuple[float, list[str]]:
    """``(complexity_kw_score, matched positive keywords)`` of one movie.

    ``E`` = sum of matched positive weights - sum of matched negative weights (floored at 0);
    ``score = prior + (1 - prior) * (1 - exp(-E / tau))`` where ``prior`` is the capped genre prior.
    """
    kws = sorted({normalize_keyword(k) for k in _as_list(keywords)})
    matched = [k for k in kws if k in cfg.positive]
    evidence = sum(cfg.positive[k] for k in matched) - sum(cfg.negative[k] for k in kws if k in cfg.negative)
    prior = min(cfg.prior_cap, sum(cfg.genre_prior.get(g, 0.0) for g in set(_as_list(genres))))
    score = prior + (1.0 - prior) * (1.0 - math.exp(-max(evidence, 0.0) / cfg.tau))
    # most informative keywords first
    matched.sort(key=lambda k: (-cfg.positive[k], k))
    return round(min(max(score, 0.0), 1.0), 6), matched


def build_signals(catalog: pd.DataFrame, cfg: KeywordConfig) -> pd.DataFrame:
    """One row per catalog movie with the D1 columns."""
    missing = {"movieId", "keywords", "genres"} - set(catalog.columns)
    if missing:
        raise ValidationFailedError(f"{CATALOG_FILE} lacks columns {sorted(missing)}")
    scored = [score_movie(k, g, cfg) for k, g in zip(catalog["keywords"], catalog["genres"])]
    out = pd.DataFrame({
        "movieId": catalog["movieId"].astype("int64").to_numpy(),
        "complexity_kw_score": np.array([s for s, _ in scored], dtype="float64"),
        "complexity_keywords": [m for _, m in scored],
    })
    out["mindbend_flag"] = (out["complexity_kw_score"] >= cfg.flag_threshold) & (
        out["complexity_keywords"].map(len) >= cfg.flag_min_keywords
    )
    out["signals_version"] = cfg.version
    return out.sort_values("movieId", kind="stable").reset_index(drop=True)[SIGNAL_COLUMNS]


# ----- derivation -----------------------------------------------------------------------------------


def _keyword_sets(catalog: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [frozenset(normalize_keyword(k) for k in _as_list(v)) for v in catalog["keywords"]],
        index=catalog["movieId"].astype("int64").to_numpy(),
    )


def _label_counts(kw: pd.Series, labels: pd.DataFrame, params: DeriveParams
                  ) -> tuple[Counter[str], int, Counter[str], int]:
    lab = labels[["movieId", "complexity"]].dropna()
    lab = lab[lab["movieId"].isin(kw.index)]
    lab = lab[np.array([len(kw[i]) > 0 for i in lab["movieId"]], dtype=bool)]  # empty-safe boolean mask
    hi = lab[lab["complexity"] >= lab["complexity"].quantile(params.label_high_quantile)]["movieId"]
    lo = lab[lab["complexity"] <= lab["complexity"].quantile(params.label_low_quantile)]["movieId"]
    return (Counter(k for i in hi for k in kw[i]), len(hi), Counter(k for i in lo for k in kw[i]), len(lo))


@dataclass
class Derivation:
    """Result of :func:`derive_keywords`."""

    positive: dict[str, float]
    negative: dict[str, float]
    table: pd.DataFrame  # one row per selected keyword with its evidence


def derive_keywords(catalog: pd.DataFrame, labels: pd.DataFrame, complex_ids: Sequence[int],
                    simple_ids: Sequence[int], params: DeriveParams | None = None,
                    _cache: tuple[pd.Series, tuple[Any, ...]] | None = None) -> Derivation:
    """Select and weight keywords from the curated lists and the Tag Genome complexity label.

    Positive weight ``0.4 + 0.6 * min(1, ln(lift) / ln(20))`` (genome lift), damped for keywords seen in only
    two curated films; negative weight ``0.3 + 0.5 * min(1, ln(lift) / ln(20))``.
    """
    params = params or DeriveParams()
    if _cache is None:
        kw = _keyword_sets(catalog)
        counts = _label_counts(kw, labels, params)
    else:
        kw, counts = _cache
    fh, nh, fl, nl = counts
    if not nh or not nl:
        raise ValidationFailedError("No Tag Genome movies with keywords to derive complexity keywords from")
    fc = Counter(k for i in complex_ids if i in kw.index for k in kw[i])
    fs = Counter(k for i in simple_ids if i in kw.index for k in kw[i])

    def lift_up(k: str) -> float:
        return (fh[k] / nh) / ((fl[k] + 1) / nl)

    def lift_down(k: str) -> float:
        return (fl[k] / nl) / ((fh[k] + 1) / nh)

    rows: list[dict[str, Any]] = []
    positive: dict[str, float] = {}
    for k, n in fc.items():
        if params.excluded(k):
            continue
        if (n >= params.min_curated_support and fs[k] <= params.max_simple_support
                and fh[k] >= params.min_label_support and lift_up(k) >= params.min_label_lift):
            w = 0.4 + 0.6 * min(1.0, math.log(lift_up(k)) / math.log(20))
            w *= min(1.0, 0.7 + 0.1 * n)
            positive[k] = round(min(w, 1.0), 2)
            rows.append({"keyword": k, "list": "positive", "weight": positive[k], "curated_complex": n,
                         "curated_simple": fs[k], "genome_high": fh[k], "genome_low": fl[k],
                         "genome_lift": round(lift_up(k), 2)})
    negative: dict[str, float] = {}
    for k, n in fs.items():
        if (n >= params.neg_min_curated_support and fc[k] == 0 and fl[k] >= params.neg_min_label_support
                and lift_down(k) >= params.neg_min_label_lift):
            negative[k] = round(min(1.0, 0.3 + 0.5 * min(1.0, math.log(lift_down(k)) / math.log(20))), 2)
            rows.append({"keyword": k, "list": "negative", "weight": negative[k], "curated_complex": fc[k],
                         "curated_simple": n, "genome_high": fh[k], "genome_low": fl[k],
                         "genome_lift": round(1 / lift_down(k), 3)})
    table = pd.DataFrame(rows, columns=["keyword", "list", "weight", "curated_complex", "curated_simple",
                                        "genome_high", "genome_low", "genome_lift"])
    table = table.sort_values(["list", "weight", "keyword"], ascending=[False, False, True]).reset_index(drop=True)
    return Derivation(positive=dict(sorted(positive.items())), negative=dict(sorted(negative.items())), table=table)


def resolve_titles(catalog: pd.DataFrame, films: Iterable[tuple[str, int]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Map ``(title, year)`` pairs to catalog movies; return the found films and the missing titles."""
    found: list[dict[str, Any]] = []
    missing: list[str] = []
    titles = catalog["title"].astype(str).str.lower()
    for title, year in films:
        hit = catalog[(titles == title.lower()) & (catalog["year"] == year)]
        if hit.empty:
            missing.append(f"{title} ({year})")
            continue
        row = hit.sort_values("vote_count", ascending=False).iloc[0]
        found.append({"movieId": int(row["movieId"]), "title": str(row["title"]), "year": int(year)})
    return found, missing


# ----- evaluation -----------------------------------------------------------------------------------


def _auc(y: np.ndarray, s: np.ndarray) -> float | None:
    if y.min() == y.max():
        return None
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(y, s)), 4)


def genre_target(catalog: pd.DataFrame) -> np.ndarray:
    """1 for Mystery or Science Fiction movies, else 0."""
    return np.array([int(any(g in GENRE_TARGET for g in _as_list(v))) for v in catalog["genres"]])


def curated_accuracy(scores: pd.Series, complex_ids: Sequence[int], simple_ids: Sequence[int],
                     threshold: float) -> tuple[float | None, int]:
    """Share of curated films on the right side of ``threshold`` (complex >=, simple <)."""
    cx = [i for i in complex_ids if i in scores.index]
    sp = [i for i in simple_ids if i in scores.index]
    n = len(cx) + len(sp)
    if not n:
        return None, 0
    ok = sum(scores[i] >= threshold for i in cx) + sum(scores[i] < threshold for i in sp)
    return round(ok / n, 4), n


def leave_one_out_accuracy(catalog: pd.DataFrame, labels: pd.DataFrame, cfg: KeywordConfig) -> float | None:
    """Curated accuracy when each curated film is left out of the keyword derivation (honest estimate)."""
    cx = [i for i in cfg.complex_ids if i in set(catalog["movieId"])]
    sp = [i for i in cfg.simple_ids if i in set(catalog["movieId"])]
    if len(cx) + len(sp) < MIN_CURATED_FILMS:
        return None
    kw = _keyword_sets(catalog)
    cache = (kw, _label_counts(kw, labels, cfg.derive))
    genres = catalog.set_index("movieId")["genres"]
    ok = 0
    for group, is_complex in ((cx, True), (sp, False)):
        for movie in group:
            d = derive_keywords(catalog, labels, [i for i in cx if i != movie], [i for i in sp if i != movie],
                                cfg.derive, _cache=cache)
            loo = KeywordConfig(version=cfg.version, positive=d.positive, negative=d.negative,
                                genre_prior=cfg.genre_prior, prior_cap=cfg.prior_cap, tau=cfg.tau)
            score, _ = score_movie(list(kw[movie]), genres[movie], loo)
            ok += (score >= cfg.curated_threshold) == is_complex
    return round(ok / (len(cx) + len(sp)), 4)


def evaluate(signals: pd.DataFrame, catalog: pd.DataFrame, labels: pd.DataFrame, cfg: KeywordConfig,
             loo: bool = True) -> dict[str, Any]:
    """Metrics of the signal (all deterministic)."""
    merged = catalog[["movieId", "genres", "keywords"]].merge(signals, on="movieId", how="inner")
    y = genre_target(merged)
    no_prior = KeywordConfig(version=cfg.version, positive=cfg.positive, negative=cfg.negative, genre_prior={},
                             tau=cfg.tau)
    kw_only = np.array([score_movie(k, [], no_prior)[0] for k in merged["keywords"]])
    has_kw = merged["keywords"].map(lambda v: len(_as_list(v)) > 0).to_numpy()
    scores = signals.set_index("movieId")["complexity_kw_score"]
    acc, n_curated = curated_accuracy(scores, cfg.complex_ids, cfg.simple_ids, cfg.curated_threshold)
    lab = labels[["movieId", "complexity"]].merge(signals[["movieId", "complexity_kw_score"]], on="movieId")
    matched = Counter(k for ks in signals["complexity_keywords"] for k in ks)
    metrics: dict[str, Any] = {
        "signals_version": cfg.version,
        "rows": int(len(signals)),
        "n_positive_keywords": len(cfg.positive),
        "n_negative_keywords": len(cfg.negative),
        "genre_auc": _auc(y, merged["complexity_kw_score"].to_numpy()),
        "genre_auc_keywords_only": _auc(y, kw_only),
        "genre_auc_movies_with_keywords": _auc(y[has_kw], merged["complexity_kw_score"].to_numpy()[has_kw])
        if has_kw.any() else None,
        "genre_positive_share": round(float(y.mean()), 4) if len(y) else None,
        "curated_accuracy": acc,
        "curated_films": n_curated,
        "curated_threshold": cfg.curated_threshold,
        "curated_accuracy_leave_one_out": leave_one_out_accuracy(catalog, labels, cfg) if loo else None,
        "label_movies": int(len(lab)),
        "label_spearman": round(float(lab["complexity"].corr(lab["complexity_kw_score"], method="spearman")), 4)
        if len(lab) > 2 else None,
        "label_pearson": round(float(lab["complexity"].corr(lab["complexity_kw_score"])), 4)
        if len(lab) > 2 else None,
        "share_with_keywords": round(float(has_kw.mean()), 4) if len(has_kw) else None,
        "share_with_match": round(float((signals["complexity_keywords"].map(len) > 0).mean()), 4),
        "mindbend_flag_share": round(float(signals["mindbend_flag"].mean()), 4),
        "mindbend_flag_count": int(signals["mindbend_flag"].sum()),
        "score_mean": round(float(signals["complexity_kw_score"].mean()), 4),
        "score_quantiles": {str(q): round(float(signals["complexity_kw_score"].quantile(q)), 4)
                            for q in (0.5, 0.9, 0.99)},
        "top_matched_keywords": [[k, int(n)] for k, n in sorted(matched.items(), key=lambda x: (-x[1], x[0]))[:15]],
    }
    if len(lab) > 2:
        top = lab[lab["complexity"] >= lab["complexity"].quantile(0.9)]
        metrics["label_top_decile_mean_score"] = round(float(top["complexity_kw_score"].mean()), 4)
        metrics["label_rest_mean_score"] = round(float(lab.drop(top.index)["complexity_kw_score"].mean()), 4)
    return metrics


def gate_failures(metrics: dict[str, Any]) -> list[str]:
    """Acceptance gates; an empty list means the signal passes."""
    problems = []
    auc = metrics.get("genre_auc")
    if auc is not None and auc < MIN_GENRE_AUC:
        problems.append(f"genre AUC {auc} < {MIN_GENRE_AUC}")
    acc = metrics.get("curated_accuracy")
    if acc is not None and metrics.get("curated_films", 0) >= MIN_CURATED_FILMS and acc < MIN_CURATED_ACCURACY:
        problems.append(f"curated accuracy {acc} < {MIN_CURATED_ACCURACY}")
    return problems


# ----- Great Expectations ---------------------------------------------------------------------------


def signals_frame(signals: pd.DataFrame) -> pd.DataFrame:
    """Scalar view for GX: the keyword list becomes ``n_complexity_keywords``."""
    frame = signals.drop(columns=["complexity_keywords"]).copy()
    frame["n_complexity_keywords"] = signals["complexity_keywords"].map(len)
    frame["mindbend_flag"] = frame["mindbend_flag"].astype(object)
    return frame


def signals_suites(catalog_rows: int, version: str, max_keywords: int) -> dict[str, list[ExpectationSpec]]:
    """Suite ``movie_signals``: one row per catalog movie, valid ranges, the configured version."""
    specs = [
        _min_rows(max(int(catalog_rows), 1)),
        *[_exists(c) for c in ("movieId", "complexity_kw_score", "n_complexity_keywords", "mindbend_flag",
                               "signals_version")],
        _not_null("movieId"),
        _unique("movieId"),
        _not_null("complexity_kw_score"),
        _between("complexity_kw_score", 0, 1),
        _between("n_complexity_keywords", 0, max(int(max_keywords), 0)),
        _in_set("mindbend_flag", [True, False]),
        _in_set("signals_version", [version]),
        ExpectationSpec("ExpectTableRowCountToEqual", {"value": int(catalog_rows)}),
    ]
    return {"movie_signals": specs}


# ----- report ---------------------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{value}"


def render_report(metrics: dict[str, Any], cfg: KeywordConfig, validation_success: bool,
                  examples: pd.DataFrame) -> str:
    """Markdown report (no timestamps: regenerated identically from the same inputs)."""
    gates = gate_failures(metrics)
    lines = [
        "# Movie signals report",
        "",
        f"Signals version `{cfg.version}`: `complexity_kw_score` from TMDB keywords "
        f"({metrics['n_positive_keywords']} positive, {metrics['n_negative_keywords']} negative keywords; "
        "method in `docs/movie_signals.md`). Produced by the DVC stage `build_movie_signals`.",
        "",
        "## Acceptance checks",
        "",
        "| Check | Value | Target | Result |",
        "|---|---|---|---|",
        f"| Genre AUC (Mystery/Sci-Fi vs rest) | {_fmt(metrics['genre_auc'])} | >= {MIN_GENRE_AUC} | "
        f"{'pass' if metrics['genre_auc'] is not None and metrics['genre_auc'] >= MIN_GENRE_AUC else 'FAIL'} |",
        f"| Curated complex vs simple accuracy ({metrics['curated_films']} films, threshold "
        f"{metrics['curated_threshold']}) | {_fmt(metrics['curated_accuracy'])} | >= {MIN_CURATED_ACCURACY} | "
        f"{'pass' if (metrics['curated_accuracy'] or 0) >= MIN_CURATED_ACCURACY else 'FAIL'} |",
        f"| Great Expectations suite `movie_signals` | {'success' if validation_success else 'failed'} | success | "
        f"{'pass' if validation_success else 'FAIL'} |",
        "",
        f"Overall: **{'pass' if not gates and validation_success else 'FAIL'}**.",
        "",
        "## Honest reading of the numbers",
        "",
        f"- Leave-one-out curated accuracy (each film removed from the keyword derivation before it is scored): "
        f"**{_fmt(metrics['curated_accuracy_leave_one_out'])}**. The in-sample figure above is optimistic because "
        "the curated films also chose the keywords.",
        f"- Genre AUC from the keywords alone (no genre prior): **{_fmt(metrics['genre_auc_keywords_only'])}**; "
        f"movies that have TMDB keywords: {_fmt(metrics['genre_auc_movies_with_keywords'])}. Most of the genre "
        "AUC comes from the small genre prior (it ranks Mystery/Sci-Fi/Thriller films above other films with no "
        "evidence). The keywords target *mind-bending* films, a small subset of Mystery/Sci-Fi, so they add "
        "precision at the top rather than recall over the whole genre.",
        f"- Correlation with the existing Tag Genome complexity label ({metrics['label_movies']} movies): "
        f"Spearman {_fmt(metrics['label_spearman'])}, Pearson {_fmt(metrics['label_pearson'])}; mean score "
        f"{_fmt(metrics.get('label_top_decile_mean_score'))} in the label's top decile vs "
        f"{_fmt(metrics.get('label_rest_mean_score'))} for the rest. The two signals agree on direction but "
        "measure different things (the genome label also rewards serious dramas, politics and courtroom films).",
        "",
        "## Coverage",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Movies | {metrics['rows']} |",
        f"| With any TMDB keyword | {_fmt(metrics['share_with_keywords'])} |",
        f"| With at least one complexity keyword | {_fmt(metrics['share_with_match'])} |",
        f"| `mindbend_flag` (score >= {cfg.flag_threshold} and >= {cfg.flag_min_keywords} keywords) | "
        f"{metrics['mindbend_flag_count']} ({_fmt(metrics['mindbend_flag_share'])}) |",
        f"| Score mean / median / p90 / p99 | {metrics['score_mean']} / {metrics['score_quantiles']['0.5']} / "
        f"{metrics['score_quantiles']['0.9']} / {metrics['score_quantiles']['0.99']} |",
        "",
        "## Most matched keywords",
        "",
        "| Keyword | Weight | Movies |",
        "|---|---|---|",
        *[f"| {k} | {cfg.positive.get(k, 0)} | {n} |" for k, n in metrics["top_matched_keywords"]],
        "",
        "## Curated films (score)",
        "",
        "| Film | Group | Score | Keywords |",
        "|---|---|---|---|",
        *[f"| {title} | {group} | {score:.3f} | {', '.join(list(kws)[:4])} |"
          for title, group, score, kws in zip(examples["title"], examples["group"],
                                              examples["complexity_kw_score"], examples["complexity_keywords"])],
        "",
    ]
    return "\n".join(lines)


def _curated_examples(signals: pd.DataFrame, cfg: KeywordConfig) -> pd.DataFrame:
    films = ([{**f, "group": "complex"} for f in cfg.curated_complex]
             + [{**f, "group": "simple"} for f in cfg.curated_simple])
    if not films:
        return pd.DataFrame(columns=["title", "group", "complexity_kw_score", "complexity_keywords"])
    table = pd.DataFrame(films).merge(signals, on="movieId", how="inner")
    return table.sort_values(["group", "complexity_kw_score", "title"], ascending=[True, False, True])


# ----- DVC stage ------------------------------------------------------------------------------------


def run_build_movie_signals(cfg: PipelineConfig) -> dict[str, Any]:
    """Build, validate and report ``catalog_full/movie_signals.parquet`` (only with ``catalog=full``)."""
    if not cfg.builds_full_catalog:
        logger.info("build_movie_signals skipped (catalog=%s)", cfg.catalog)
        return {"skipped": True, "reason": f"catalog={cfg.catalog}"}
    kcfg = load_keyword_config(cfg.configs_dir / KEYWORDS_FILE)
    catalog = read_parquet(cfg.catalog_processed_dir / CATALOG_FILE)
    if cfg.sample_size:
        catalog = catalog.sort_values("movieId").head(cfg.sample_size)
    labels = read_parquet(cfg.processed_dir / LABELS_FILE, columns=["movieId", "complexity"])
    signals = build_signals(catalog, kcfg)
    write_parquet(cfg.catalog_processed_dir / SIGNALS_FILE, signals)

    from scripts.validate import export_suites, run_suites

    suites = signals_suites(len(catalog), kcfg.version, len(kcfg.positive))
    validation = run_suites({"movie_signals": signals_frame(signals)}, suites)
    metrics = evaluate(signals, catalog, labels, kcfg, loo=not cfg.sample_size)
    metrics_dir = ensure_dir(cfg.metrics_dir / "movie_signals")
    write_json(metrics_dir / "validation.json", validation)
    write_json(metrics_dir / "metrics.json", metrics)
    export_suites(suites, cfg.gx_dir / "expectations")
    write_text(cfg.run_reports_dir / REPORT_FILE,
               render_report(metrics, kcfg, bool(validation["success"]), _curated_examples(signals, kcfg)))

    problems = gate_failures(metrics)
    if not validation["success"]:
        from scripts.validate import raise_on_failure

        raise_on_failure(validation, "movie_signals")
    if problems:
        raise ValidationFailedError("movie_signals: " + "; ".join(problems))
    logger.info("movie_signals: %d movies, genre AUC %s, curated accuracy %s (LOO %s), flagged %d",
                metrics["rows"], metrics["genre_auc"], metrics["curated_accuracy"],
                metrics["curated_accuracy_leave_one_out"], metrics["mindbend_flag_count"])
    return {key: metrics[key] for key in ("rows", "genre_auc", "genre_auc_keywords_only", "curated_accuracy",
                                          "curated_accuracy_leave_one_out", "label_spearman",
                                          "mindbend_flag_count")}


# ----- keyword file writer (derivation CLI) ---------------------------------------------------------

# Curated reference films (title, year). Clearly complex / mind-bending vs clearly simple / light.
CURATED_COMPLEX: tuple[tuple[str, int], ...] = (
    ("Inception", 2010), ("Memento", 2000), ("Interstellar", 2014), ("Primer", 2004), ("Arrival", 2016),
    ("The Prestige", 2006), ("Shutter Island", 2010), ("Donnie Darko", 2001),
    ("Eternal Sunshine of the Spotless Mind", 2004), ("Mulholland Drive", 2001), ("Tenet", 2020),
    ("Predestination", 2014), ("Coherence", 2014), ("Fight Club", 1999), ("The Matrix", 1999),
    ("Synecdoche, New York", 2008), ("Being John Malkovich", 1999), ("Enemy", 2014), ("Triangle", 2009),
    ("The Sixth Sense", 1999), ("Vanilla Sky", 2001), ("Source Code", 2011), ("Looper", 2012),
    ("Twelve Monkeys", 1995), ("Ex Machina", 2015), ("Annihilation", 2018), ("Moon", 2009), ("Dark City", 1998),
    ("Pi", 1998), ("Lost Highway", 1997), ("Paprika", 2006), ("Upstream Color", 2013),
    ("The Usual Suspects", 1995), ("Gattaca", 1997), ("Solaris", 1972), ("2001: A Space Odyssey", 1968),
    ("Stalker", 1979), ("Inland Empire", 2006), ("The Machinist", 2004), ("Identity", 2003),
    ("Minority Report", 2002), ("Total Recall", 1990), ("Cube", 1998), ("Oldboy", 2003), ("The Others", 2001),
    ("Blade Runner", 1982),
)
CURATED_SIMPLE: tuple[tuple[str, int], ...] = (
    ("Home Alone", 1990), ("Paul Blart: Mall Cop", 2009), ("Grown Ups", 2010), ("The Proposal", 2009),
    ("Legally Blonde", 2001), ("Mean Girls", 2004), ("Elf", 2003), ("Bride Wars", 2009), ("Step Brothers", 2008),
    ("Talladega Nights: The Ballad of Ricky Bobby", 2006), ("Dumb and Dumber", 1994), ("The Hangover", 2009),
    ("Big Momma's House", 2000), ("Daddy Day Care", 2003), ("Cheaper by the Dozen", 2003),
    ("Night at the Museum", 2006), ("Just Go with It", 2011), ("Blended", 2014), ("Mr. Deeds", 2002),
    ("Hitch", 2005), ("Wedding Crashers", 2005), ("27 Dresses", 2008), ("The Wedding Planner", 2001),
    ("Miss Congeniality", 2000), ("Rush Hour", 1998), ("The Fast and the Furious", 2001), ("Notting Hill", 1999),
    ("Pretty Woman", 1990), ("Sleepless in Seattle", 1993), ("How to Lose a Guy in 10 Days", 2003),
    ("Bad Boys", 1995), ("Jingle All the Way", 1996), ("Kindergarten Cop", 1990), ("Beethoven", 1992),
    ("Free Willy", 1993), ("Air Bud", 1997), ("The Pacifier", 2005), ("Scary Movie", 2000), ("White Chicks", 2004),
    ("Click", 2006), ("50 First Dates", 2004), ("Happy Gilmore", 1996), ("Ace Ventura: Pet Detective", 1994),
    ("Bridesmaids", 2011), ("Shrek", 2001),
)
DEFAULT_SCORING: dict[str, Any] = {
    "genre_prior": {"mystery": 0.06, "science_fiction": 0.06, "thriller": 0.04},
    "prior_cap": 0.12,
    "tau": 0.9,
    "flag_threshold": 0.6,
    "flag_min_keywords": 2,
    "curated_threshold": 0.5,
}


def keyword_file_text(version: str, derivation: Derivation, complex_films: list[dict[str, Any]],
                      simple_films: list[dict[str, Any]], params: DeriveParams, missing: list[str]) -> str:
    """The YAML file written by ``derive`` (stable key order, no timestamps)."""
    header = (
        "# Complexity keyword signal (contract D1). Generated by `python -m scripts.movie_signals derive`;\n"
        "# edit by changing the curated lists or method params there and re-running, not by hand.\n"
        "# Method: docs/movie_signals.md. Read by the DVC stage build_movie_signals.\n"
    )
    body = {
        "version": version,
        "method": {
            "summary": "keywords in >= min_curated_support curated complex films, in no curated simple film, and "
                       "enriched (lift) in the top-complexity Tag Genome movies; weight from the genome lift",
            "params": params.to_dict(),
        },
        "scoring": DEFAULT_SCORING,
        "positive": derivation.positive,
        "negative": derivation.negative,
        "curated": {"complex": complex_films, "simple": simple_films, "not_in_catalog": missing},
    }
    return header + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=120)


def main(argv: list[str] | None = None) -> int:
    """CLI: ``derive`` rewrites the keyword file from the processed data."""
    from scripts.config import load_config

    parser = argparse.ArgumentParser(description="Movie signals tools")
    parser.add_argument("command", choices=["derive"])
    parser.add_argument("--version", default="1.0")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--table", type=Path, default=None, help="Optional CSV of the selected keywords' evidence")
    args = parser.parse_args(argv)
    cfg = load_config(catalog="full")
    catalog = read_parquet(cfg.catalog_processed_dir / CATALOG_FILE)
    labels = read_parquet(cfg.processed_dir / LABELS_FILE, columns=["movieId", "complexity"])
    complex_films, miss_c = resolve_titles(catalog, CURATED_COMPLEX)
    simple_films, miss_s = resolve_titles(catalog, CURATED_SIMPLE)
    params = DeriveParams()
    derivation = derive_keywords(catalog, labels, [f["movieId"] for f in complex_films],
                                 [f["movieId"] for f in simple_films], params)
    out = args.out or cfg.configs_dir / KEYWORDS_FILE
    write_text(out, keyword_file_text(args.version, derivation, complex_films, simple_films, params,
                                      miss_c + miss_s))
    if args.table:
        write_text(args.table, derivation.table.to_csv(index=False))
    print(f"{len(derivation.positive)} positive, {len(derivation.negative)} negative keywords -> {out}; "
          f"curated {len(complex_films)} complex / {len(simple_films)} simple; not in catalog: {miss_c + miss_s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
