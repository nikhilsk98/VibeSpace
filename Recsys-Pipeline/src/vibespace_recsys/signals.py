"""Movie signals of the v2.1 ranker features (contract D1 in, contract D3 out).

One row per catalog movie with the :data:`~vibespace_recsys.serving.SIGNAL_COLUMNS`:

* ``complexity_kw_score`` (0-1) and ``mindbend_flag`` from Part A's ``movie_signals.parquet`` (D1). Fallback
  when that file is missing: the same scoring computed here from the TMDB keywords (the full lists in the C1
  ``movies_catalog.parquet``, else ``movie_details.parquet``, which keeps at most 20) and the D1 keyword list
  ``complexity_keywords.yaml`` (``E`` = matched positive weights - matched negative
  weights, ``score = prior + (1 - prior)(1 - exp(-E / tau))`` with the capped genre prior; flag = score >=
  ``flag_threshold`` with at least ``flag_min_keywords`` matched keywords).
* ``has_playable_trailer``: ``trailer_key`` set and ``trailer_embeddable`` not False (``movie_details``).
* ``provider_tier``: best D1 tier among the movie's US stream offers (flatrate / free / ads), as a number
  (:data:`~vibespace_recsys.serving.PROVIDER_TIER_SCORES`: major 3, free with ads 2, library 1, other or
  none 0).
  Provider ids are canonicalised with the app's own ``ProviderCatalog`` (Deployment/app/api/providers.py,
  loaded
  from its file as Data-Pipeline does), then mapped with ``provider_tiers.yaml``.

Missing inputs give the serving defaults (NaN, False) and are reported in the returned ``info``.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from vibespace_recsys.serving import PROVIDER_TIER_SCORES, SIGNAL_COLUMNS

LOGGER = logging.getLogger(__name__)
STREAM_KINDS = ("flatrate", "free", "ads")


def _as_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def load_keyword_config(path: Path) -> dict[str, Any]:
    """The scoring part of ``complexity_keywords.yaml``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    scoring = raw.get("scoring") or {}
    norm = {
        " ".join(str(k).strip().lower().split()): float(v) for k, v in (raw.get("positive") or {}).items()
    }
    neg = {" ".join(str(k).strip().lower().split()): float(v) for k, v in (raw.get("negative") or {}).items()}
    return {
        "version": str(raw.get("version", "unknown")),
        "positive": norm,
        "negative": neg,
        "genre_prior": {str(k): float(v) for k, v in (scoring.get("genre_prior") or {}).items()},
        "prior_cap": float(scoring.get("prior_cap", 0.12)),
        "tau": float(scoring.get("tau", 0.9)),
        "flag_threshold": float(scoring.get("flag_threshold", 0.6)),
        "flag_min_keywords": int(scoring.get("flag_min_keywords", 2)),
    }


def keyword_score(keywords: Any, genres: Any, kw: dict[str, Any]) -> tuple[float, int]:
    """``(complexity_kw_score, number of matched positive keywords)`` of one movie (D1 method)."""
    kws = {" ".join(k.strip().lower().split()) for k in _as_list(keywords)}
    matched = [k for k in kws if k in kw["positive"]]
    evidence = sum(kw["positive"][k] for k in matched) - sum(
        kw["negative"][k] for k in kws if k in kw["negative"]
    )
    prior = min(kw["prior_cap"], sum(kw["genre_prior"].get(g, 0.0) for g in set(_as_list(genres))))
    score = prior + (1.0 - prior) * (1.0 - math.exp(-max(evidence, 0.0) / kw["tau"]))
    return round(min(max(score, 0.0), 1.0), 6), len(matched)


def keyword_signals(details: pd.DataFrame, genres: pd.Series, kw: dict[str, Any]) -> pd.DataFrame:
    """Fallback D1 columns from TMDB keywords (``genres`` indexed by movieId)."""
    rows = []
    for movie_id, keywords in zip(details["movieId"], details["keywords"], strict=True):
        score, n = keyword_score(keywords, genres.get(int(movie_id)), kw)
        flag = score >= kw["flag_threshold"] and n >= kw["flag_min_keywords"]
        rows.append((int(movie_id), score, bool(flag)))
    return pd.DataFrame(rows, columns=["movieId", "complexity_kw_score", "mindbend_flag"])


def trailer_playable(details: pd.DataFrame) -> pd.Series:
    """1.0 when the movie has an embeddable trailer, else 0.0 (indexed by movieId)."""
    key = details["trailer_key"].map(lambda v: isinstance(v, str) and bool(v.strip()))
    embeddable = (
        details["trailer_embeddable"].map(lambda v: v is not False and v is not np.False_)
        if "trailer_embeddable" in details.columns
        else True
    )
    return pd.Series((key & embeddable).astype(np.float64).to_numpy(), index=details["movieId"].astype(int))


def load_provider_catalog(module_path: Path | None, services: Path | None, tiers: Path | None) -> Any | None:
    """The app's ``ProviderCatalog`` (None when its files are not available)."""
    if module_path is None or services is None or not module_path.is_file() or not services.is_file():
        return None
    spec = importlib.util.spec_from_file_location("vibespace_app_providers_recsys", module_path)
    if spec is None or spec.loader is None:  # pragma: no cover - importlib contract
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.ProviderCatalog.load(services, tiers if tiers is not None and tiers.is_file() else None)


def _tier_file(path: Path | None) -> dict[int, str]:
    if path is None or not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        int(k): str(v.get("tier")) for k, v in (raw.get("providers") or {}).items() if isinstance(v, dict)
    }


def provider_tiers(details: pd.DataFrame, catalog: Any | None, tiers: dict[int, str]) -> pd.Series:
    """Best stream tier per movie as a number (indexed by movieId); 0 when it has no stream offer."""
    out = np.zeros(len(details), dtype=np.float64)
    for kind in STREAM_KINDS:
        column = f"providers_{kind}"
        if column not in details.columns:
            continue
        for i, value in enumerate(details[column]):
            for p in value if value is not None else []:
                pid = p.get("provider_id")
                if pid is None:
                    continue
                if catalog is not None:
                    service = catalog.canonical(
                        int(pid), str(p.get("provider_name") or ""), p.get("logo_path"), kind
                    )
                    tier = tiers.get(int(service.id), getattr(service, "tier", "other"))
                else:
                    tier = tiers.get(int(pid), "free_ad_supported" if kind != "flatrate" else "other")
                out[i] = max(out[i], PROVIDER_TIER_SCORES.get(str(tier), 0.0))
    return pd.Series(out, index=details["movieId"].astype(int))


def _keyword_source(
    catalog_path: Path | None, details: pd.DataFrame | None
) -> tuple[pd.DataFrame, str] | None:
    """TMDB keyword lists: the C1 catalog (full lists) when it has them, else movie_details (top 20)."""
    if catalog_path is not None:
        catalog = pd.read_parquet(catalog_path)
        if "keywords" in catalog.columns:
            return catalog[["movieId", "keywords"]].drop_duplicates("movieId"), "movies_catalog.parquet"
    if details is not None and "keywords" in details.columns:
        return details[["movieId", "keywords"]], "movie_details.parquet"
    return None


def load_signals(paths: dict[str, Path | None], movies: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``movieId`` + :data:`SIGNAL_COLUMNS` for ``movies`` (same row order) and where each came from."""
    ids = movies["movieId"].astype(int)
    out = pd.DataFrame({"movieId": ids.to_numpy()})
    out["complexity_kw_score"] = np.nan
    out["mindbend_flag"] = False
    out["has_playable_trailer"] = np.nan
    out["provider_tier"] = np.nan
    info: dict[str, Any] = {}

    def existing(key: str) -> Path | None:
        path = paths.get(key)
        return path if path is not None and path.is_file() else None

    details_path = existing("movie_details_file")
    details = pd.read_parquet(details_path) if details_path else None
    if details is not None:
        details = details.drop_duplicates("movieId").reset_index(drop=True)

    signals_path = existing("movie_signals_file")
    kw_path = existing("complexity_keywords_file")
    if signals_path is not None:
        sig = pd.read_parquet(signals_path, columns=["movieId", "complexity_kw_score", "mindbend_flag"])
        info["complexity"] = f"D1 movie_signals.parquet ({signals_path.name})"
    elif kw_path is not None and (
        keyword_source := _keyword_source(existing("movies_catalog_file"), details)
    ):
        kw = load_keyword_config(kw_path)
        genres = pd.Series(movies["genres"].to_numpy(), index=ids.to_numpy())
        sig = keyword_signals(keyword_source[0], genres, kw)
        info["complexity"] = (
            f"fallback: {keyword_source[1]} keywords + complexity_keywords.yaml v{kw['version']}"
        )
    else:
        sig = None
        info["complexity"] = "missing (NaN / False defaults)"
    if sig is not None:
        sig = sig.drop_duplicates("movieId").set_index("movieId")
        out["complexity_kw_score"] = ids.map(sig["complexity_kw_score"]).astype(np.float64).to_numpy()
        flags = ids.map(sig["mindbend_flag"])
        out["mindbend_flag"] = flags.fillna(False).astype(bool).to_numpy()

    if details is not None and "trailer_key" in details.columns:
        out["has_playable_trailer"] = ids.map(trailer_playable(details)).to_numpy(dtype=np.float64)
        info["trailer"] = "movie_details.parquet"
    else:
        info["trailer"] = "missing (NaN)"
    if details is not None and any(f"providers_{k}" in details.columns for k in STREAM_KINDS):
        tiers_path = paths.get("provider_tiers_file")
        catalog = load_provider_catalog(
            paths.get("providers_module"), paths.get("providers_file"), tiers_path
        )
        out["provider_tier"] = ids.map(provider_tiers(details, catalog, _tier_file(tiers_path))).to_numpy(
            dtype=np.float64
        )
        info["provider_tier"] = "movie_details.parquet + " + (
            "app ProviderCatalog + provider_tiers.yaml"
            if catalog is not None
            else "provider_tiers.yaml (raw ids)"
        )
    else:
        info["provider_tier"] = "missing (NaN)"
    info["coverage"] = {c: float(out[c].notna().mean()) for c in SIGNAL_COLUMNS if c != "mindbend_flag"}
    info["mindbend_share"] = float(out["mindbend_flag"].mean()) if len(out) else 0.0
    LOGGER.info("Movie signals: %s", info)
    return out, info
