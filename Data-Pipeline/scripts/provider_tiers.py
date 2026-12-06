"""Provider tiers (contract D1): every canonical US provider id -> ``major_subscription`` | ``free_ad_supported`` |
``library`` | ``other``.

Canonical ids are the ones the app shows: TMDB provider variants ("Netflix Standard with Ads", "HBO Max Amazon
Channel", ...) are folded into one service by ``Deployment/app/api/providers.py`` with
``Deployment/configs/providers_us.yaml``. This module loads that same canonicaliser (one source of truth), so the
tiers here key on exactly the ids the backend sees.

* ``python -m scripts.provider_tiers sync`` adds any canonical id that is missing from
  ``configs/provider_tiers.yaml`` with a suggested tier (:func:`suggest_tier`); existing entries are never changed.
* The DVC stage ``build_provider_tiers`` (:func:`run_build_provider_tiers`) fails when a canonical id in
  ``movie_details.parquet`` has no tier, and writes ``reports/provider_tiers_report.md`` (top 30 providers by
  coverage with their tiers).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import yaml

from scripts.config import PIPELINE_ROOT, PipelineConfig
from scripts.exceptions import ConfigError, ValidationFailedError
from scripts.io_utils import ensure_dir, read_parquet, write_json, write_text
from scripts.logging_utils import get_logger

logger = get_logger(__name__)

TIERS = ("major_subscription", "free_ad_supported", "library", "other")
TIERS_FILE = "provider_tiers.yaml"
REPORT_FILE = "provider_tiers_report.md"
DETAILS_FILE = "movie_details.parquet"
KINDS = ("flatrate", "free", "ads", "rent", "buy")
REPO_ROOT = PIPELINE_ROOT.parent
CANONICALISER = REPO_ROOT / "Deployment" / "app" / "api" / "providers.py"
SERVICES_FILE = REPO_ROOT / "Deployment" / "configs" / "providers_us.yaml"
TOP_N = 30

# Suggestions for new ids (sync). Reviewed decisions live in the YAML, not here.
MAJOR_IDS = frozenset({8, 9, 1899, 15, 337, 350, 386, 531, 43, 34, 526, 2061, 289})
LIBRARY_IDS = frozenset({212, 191})
FREE_IDS = frozenset({73, 300, 207, 538, 1898, 1963, 2785, 2285, 1957, 83, 1960, 439, 2533, 559})
FREE_KINDS = frozenset({"free", "ads"})


def suggest_tier(provider_id: int, kinds: set[str]) -> str:
    """Suggested tier: explicit lists first, then 'only ever free / with ads' -> free_ad_supported, else other."""
    if provider_id in MAJOR_IDS:
        return "major_subscription"
    if provider_id in LIBRARY_IDS:
        return "library"
    if provider_id in FREE_IDS or (kinds and kinds <= FREE_KINDS):
        return "free_ad_supported"
    return "other"


# ----- tiers file -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class TierEntry:
    """One provider of the tiers file."""

    name: str
    tier: str


def load_tiers(path: Path) -> dict[int, TierEntry]:
    """Read and check ``provider_tiers.yaml`` (``providers: {id: {name, tier}}``)."""
    if not path.exists():
        raise ConfigError(f"Provider tiers file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    providers = raw.get("providers")
    if not isinstance(providers, dict) or not providers:
        raise ConfigError(f"{TIERS_FILE}: 'providers' must be a non-empty mapping id -> {{name, tier}}")
    out: dict[int, TierEntry] = {}
    for key, spec in providers.items():
        try:
            pid = int(key)
            entry = TierEntry(name=str(spec["name"]), tier=str(spec["tier"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"{TIERS_FILE}: bad entry {key!r}: {exc}") from exc
        if entry.tier not in TIERS:
            raise ConfigError(f"{TIERS_FILE}: provider {pid} has unknown tier {entry.tier!r} (allowed: {TIERS})")
        out[pid] = entry
    return out


def tier_map(path: Path) -> dict[int, str]:
    """Plain ``{canonical id: tier}`` (the D1 contract view)."""
    return {pid: e.tier for pid, e in load_tiers(path).items()}


def render_tiers_file(entries: dict[int, TierEntry]) -> str:
    """The YAML file, one line per provider grouped by tier (stable order: tier, then id)."""
    lines = [
        "# Provider tiers (contract D1): canonical US provider id -> tier.",
        "# Ids are the canonical service ids of Deployment/configs/providers_us.yaml (app/api/providers.py), i.e.",
        "# what the app shows. Tiers: major_subscription (big paid streaming services), free_ad_supported (free",
        "# with ads / FAST), library (free with a library card), other (stores, live-TV bundles, niche services).",
        "# New ids: `python -m scripts.provider_tiers sync` adds them with a suggested tier; review and commit.",
        "# The DVC stage build_provider_tiers fails if a provider in movie_details.parquet has no tier.",
        "version: 1",
        f"tiers: [{', '.join(TIERS)}]",
        "providers:",
    ]
    for tier in TIERS:
        ids = sorted(pid for pid, e in entries.items() if e.tier == tier)
        if not ids:
            continue
        lines.append(f"  # --- {tier} ({len(ids)})")
        for pid in ids:
            name = entries[pid].name.replace('"', "'")
            lines.append(f'  {pid}: {{name: "{name}", tier: {tier}}}')
    return "\n".join(lines) + "\n"


# ----- canonical providers in the data --------------------------------------------------------------


def load_canonicaliser(module_path: Path = CANONICALISER, services: Path = SERVICES_FILE) -> Any:
    """The app's ``ProviderCatalog`` (loaded from its file, so the pipeline needs no Deployment install)."""
    if not module_path.exists() or not services.exists():
        raise ConfigError(f"Provider canonicaliser not found ({module_path}, {services}); run from the repo")
    spec = importlib.util.spec_from_file_location("vibespace_app_providers", module_path)
    if spec is None or spec.loader is None:
        raise ConfigError(f"Cannot load {module_path}")
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.ProviderCatalog.load(services)


def _rows(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    return [dict(p) for p in value]


def canonical_coverage(details: pd.DataFrame, catalog: Any) -> pd.DataFrame:
    """One row per canonical provider: ``id, name, movies, stream_movies, kinds`` (sorted by coverage)."""
    movies: dict[int, set[int]] = defaultdict(set)
    stream: dict[int, set[int]] = defaultdict(set)
    kinds: dict[int, set[str]] = defaultdict(set)
    names: dict[int, str] = {}
    for kind in KINDS:
        column = f"providers_{kind}"
        if column not in details.columns:
            continue
        for movie_id, value in zip(details["movieId"], details[column]):
            for p in _rows(value):
                if p.get("provider_id") is None:
                    continue
                service = catalog.canonical(int(p["provider_id"]), str(p.get("provider_name") or ""),
                                            p.get("logo_path"), kind)
                movies[service.id].add(int(movie_id))
                kinds[service.id].add(kind)
                names.setdefault(service.id, service.name)
                if kind in ("flatrate", "free", "ads"):
                    stream[service.id].add(int(movie_id))
    table = pd.DataFrame(
        [{"id": pid, "name": names[pid], "movies": len(movies[pid]), "stream_movies": len(stream[pid]),
          "kinds": ",".join(k for k in KINDS if k in kinds[pid])} for pid in movies],
        columns=["id", "name", "movies", "stream_movies", "kinds"],
    )
    return table.sort_values(["movies", "id"], ascending=[False, True]).reset_index(drop=True)


def unmapped(coverage: pd.DataFrame, tiers: dict[int, Any]) -> list[int]:
    """Canonical ids in the data with no tier."""
    return sorted(int(pid) for pid in coverage["id"] if int(pid) not in tiers)


def sync_entries(coverage: pd.DataFrame, entries: dict[int, TierEntry]) -> tuple[dict[int, TierEntry], list[int]]:
    """Add missing ids with a suggested tier; never change an existing entry."""
    out = dict(entries)
    added = []
    for row in coverage.itertuples():
        pid = int(row.id)
        if pid not in out:
            out[pid] = TierEntry(name=str(row.name), tier=suggest_tier(pid, set(str(row.kinds).split(","))))
            added.append(pid)
    return out, sorted(added)


# ----- report ---------------------------------------------------------------------------------------


def stream_tier_shares(details: pd.DataFrame, catalog: Any, tiers: dict[int, str]) -> dict[str, float]:
    """Share of movies streamable (flatrate / free / ads) on at least one provider of each tier."""
    n = max(len(details), 1)
    has: dict[str, set[int]] = {t: set() for t in TIERS}
    for kind in ("flatrate", "free", "ads"):
        column = f"providers_{kind}"
        if column not in details.columns:
            continue
        for movie_id, value in zip(details["movieId"], details[column]):
            for p in _rows(value):
                if p.get("provider_id") is None:
                    continue
                cid = catalog.canonical(int(p["provider_id"]), str(p.get("provider_name") or ""),
                                        p.get("logo_path"), kind).id
                tier = tiers.get(cid)
                if tier:
                    has[tier].add(int(movie_id))
    return {t: round(len(has[t]) / n, 4) for t in TIERS}


def render_report(coverage: pd.DataFrame, tiers: dict[int, str], shares: dict[str, float], n_movies: int) -> str:
    """Markdown report (no timestamps)."""
    counts = {t: sum(1 for pid in coverage["id"] if tiers.get(int(pid)) == t) for t in TIERS}
    missing = unmapped(coverage, tiers)
    top = coverage.head(TOP_N)
    lines = [
        "# Provider tiers report",
        "",
        f"{len(coverage)} canonical US providers in `movie_details.parquet` ({n_movies} movies); tiers from "
        "`configs/provider_tiers.yaml`. Produced by the DVC stage `build_provider_tiers`.",
        "",
        f"Unmapped providers: **{len(missing)}**{' (' + ', '.join(map(str, missing)) + ')' if missing else ''}.",
        "",
        "| Tier | Providers | Movies streamable on one |",
        "|---|---|---|",
        *[f"| {t} | {counts[t]} | {shares[t]:.1%} |" for t in TIERS],
        "",
        f"## Top {TOP_N} providers by coverage",
        "",
        "| # | Id | Provider | Tier | Movies | Streaming movies | Lists |",
        "|---|---|---|---|---|---|---|",
        *[f"| {i} | {r.id} | {r.name} | {tiers.get(int(r.id), 'UNMAPPED')} | {r.movies} | {r.stream_movies} | "
          f"{r.kinds} |" for i, r in enumerate(top.itertuples(), start=1)],
        "",
        "Movies = movies listing the provider in any list (stream, rent or buy); streaming movies = flatrate, free "
        "or ads lists only.",
        "",
    ]
    return "\n".join(lines)


# ----- DVC stage ------------------------------------------------------------------------------------


def run_build_provider_tiers(cfg: PipelineConfig, catalog: Any | None = None) -> dict[str, Any]:
    """Check that every canonical provider has a tier; write the coverage metrics and the report."""
    if not cfg.builds_full_catalog:
        logger.info("build_provider_tiers skipped (catalog=%s)", cfg.catalog)
        return {"skipped": True, "reason": f"catalog={cfg.catalog}"}
    tiers = tier_map(cfg.configs_dir / TIERS_FILE)
    details = read_parquet(cfg.catalog_processed_dir / DETAILS_FILE,
                           columns=["movieId", *[f"providers_{k}" for k in KINDS]])
    catalog = catalog or load_canonicaliser()
    coverage = canonical_coverage(details, catalog)
    shares = stream_tier_shares(details, catalog, tiers)
    missing = unmapped(coverage, tiers)
    out_dir = ensure_dir(cfg.metrics_dir / "provider_tiers")
    write_json(out_dir / "coverage.json", {
        "providers": len(coverage), "unmapped": missing, "stream_tier_shares": shares,
        "coverage": coverage.to_dict(orient="records"),
    })
    write_text(cfg.run_reports_dir / REPORT_FILE, render_report(coverage, tiers, shares, len(details)))
    if missing:
        raise ValidationFailedError(f"provider_tiers: {len(missing)} canonical providers have no tier: {missing}; "
                                    "run `python -m scripts.provider_tiers sync`")
    logger.info("provider_tiers: %d providers, all mapped; stream shares %s", len(coverage), shares)
    return {"providers": len(coverage), "unmapped": 0, "stream_tier_shares": shares}


def main(argv: list[str] | None = None) -> int:
    """CLI: ``sync`` adds missing canonical ids to the tiers file with suggested tiers."""
    from scripts.config import load_config

    parser = argparse.ArgumentParser(description="Provider tiers tools")
    parser.add_argument("command", choices=["sync"])
    args = parser.parse_args(argv)
    cfg = load_config(catalog="full")
    path = cfg.configs_dir / TIERS_FILE
    entries = load_tiers(path) if path.exists() else {}
    details = read_parquet(cfg.catalog_processed_dir / DETAILS_FILE,
                           columns=["movieId", *[f"providers_{k}" for k in KINDS]])
    merged, added = sync_entries(canonical_coverage(details, load_canonicaliser()), entries)
    write_text(path, render_tiers_file(merged))
    print(f"{args.command}: {len(merged)} providers in {path.name}; added {len(added)}: {added}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
