"""Tests for provider tiers (contract D1): tiers file, canonical coverage, unmapped check, report, stage."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml

import scripts.provider_tiers as pt
from scripts.config import PIPELINE_ROOT
from scripts.exceptions import ConfigError, ValidationFailedError
from tests.helpers import make_config

REPO_TIERS = PIPELINE_ROOT / "configs" / pt.TIERS_FILE


def _p(pid: int, name: str) -> dict:
    return {"provider_id": pid, "provider_name": name, "logo_path": None, "display_priority": 1}


def _details() -> pd.DataFrame:
    return pd.DataFrame({
        "movieId": [1, 2, 3],
        "providers_flatrate": [[_p(8, "Netflix"), _p(1796, "Netflix Standard with Ads")], [_p(191, "Kanopy")], None],
        "providers_free": [None, [_p(73, "Tubi TV")], [_p(9999, "Brand New Free Thing")]],
        "providers_ads": [[_p(73, "Tubi TV")], None, None],
        "providers_rent": [[_p(10, "Amazon Video")], None, [_p(10, "Amazon Video")]],
        "providers_buy": [None, None, [_p(2, "Apple TV Store")]],
    })


@pytest.fixture(scope="module")
def catalog():
    return pt.load_canonicaliser()


# ----- the committed tiers file ---------------------------------------------------------------------


def test_repo_tiers_file_is_valid():
    tiers = pt.load_tiers(REPO_TIERS)
    assert len(tiers) >= 200
    assert {e.tier for e in tiers.values()} == set(pt.TIERS)
    by_name = {e.name: e.tier for e in tiers.values()}
    for major in ("Netflix", "Prime Video", "Max", "Hulu", "Disney+", "Apple TV+", "Peacock", "Paramount+"):
        assert by_name[major] == "major_subscription", major
    for free in ("Tubi", "Pluto TV", "Plex", "The Roku Channel", "JustWatch TV Plus"):
        assert by_name[free] == "free_ad_supported", free
    assert by_name["Kanopy"] == by_name["Hoopla"] == "library"
    assert by_name["Amazon"] == "other"  # stores are never a subscription


def test_every_app_service_has_a_tier(catalog):
    """Needs no data: every service the app can show (providers_us.yaml) is in the tiers file."""
    tiers = pt.tier_map(REPO_TIERS)
    assert [s.id for s in catalog.services if s.id not in tiers] == []


def test_repo_tiers_file_matches_its_renderer():
    """The committed file is in the canonical layout, so `sync` produces no spurious diff."""
    assert pt.render_tiers_file(pt.load_tiers(REPO_TIERS)) == REPO_TIERS.read_text()


def test_every_provider_in_the_data_is_mapped(catalog):
    """With the real details table (after `dvc pull`): no canonical provider without a tier."""
    path = PIPELINE_ROOT / "data" / "processed" / "catalog_full" / pt.DETAILS_FILE
    if not path.exists():
        pytest.skip("movie_details.parquet not pulled")
    details = pd.read_parquet(path, columns=["movieId", *[f"providers_{k}" for k in pt.KINDS]])
    assert pt.unmapped(pt.canonical_coverage(details, catalog), pt.tier_map(REPO_TIERS)) == []


# ----- loading --------------------------------------------------------------------------------------


def test_load_tiers_errors(tmp_path):
    p = tmp_path / pt.TIERS_FILE
    with pytest.raises(ConfigError, match="not found"):
        pt.load_tiers(p)
    p.write_text(yaml.safe_dump({"providers": {}}))
    with pytest.raises(ConfigError, match="non-empty"):
        pt.load_tiers(p)
    p.write_text(yaml.safe_dump({"providers": {8: {"name": "Netflix", "tier": "premium"}}}))
    with pytest.raises(ConfigError, match="unknown tier"):
        pt.load_tiers(p)
    p.write_text(yaml.safe_dump({"providers": {"x": {"name": "A", "tier": "other"}}}))
    with pytest.raises(ConfigError, match="bad entry"):
        pt.load_tiers(p)
    p.write_text(yaml.safe_dump({"providers": {8: {"tier": "other"}}}))
    with pytest.raises(ConfigError, match="bad entry"):
        pt.load_tiers(p)


def test_render_roundtrip(tmp_path):
    entries = {8: pt.TierEntry('Net "flix"', "major_subscription"), 73: pt.TierEntry("Tubi", "free_ad_supported"),
               10: pt.TierEntry("Amazon", "other")}
    p = tmp_path / pt.TIERS_FILE
    p.write_text(pt.render_tiers_file(entries))
    loaded = pt.load_tiers(p)
    assert loaded[8].name == "Net 'flix'" and loaded[73].tier == "free_ad_supported"
    assert "# --- library" not in p.read_text()  # empty tiers are left out


def test_suggest_tier():
    assert pt.suggest_tier(8, {"flatrate"}) == "major_subscription"
    assert pt.suggest_tier(212, {"flatrate"}) == "library"
    assert pt.suggest_tier(2785, {"flatrate"}) == "free_ad_supported"  # explicit FAST list
    assert pt.suggest_tier(5555, {"free", "ads"}) == "free_ad_supported"  # only ever free
    assert pt.suggest_tier(5555, {"free", "rent"}) == "other"
    assert pt.suggest_tier(5555, set()) == "other"


# ----- coverage -------------------------------------------------------------------------------------


def test_canonical_coverage_folds_variants(catalog):
    cov = pt.canonical_coverage(_details(), catalog).set_index("id")
    assert cov.loc[8, "movies"] == 1  # Netflix + "Netflix Standard with Ads" are one service
    assert cov.loc[73, "name"] == "Tubi" and cov.loc[73, "kinds"] == "free,ads"
    assert cov.loc[10, "movies"] == 2 and cov.loc[10, "stream_movies"] == 0
    assert 9999 in cov.index  # long tail keeps its own id


def test_unmapped_and_sync(catalog):
    cov = pt.canonical_coverage(_details(), catalog)
    entries = {8: pt.TierEntry("Netflix", "major_subscription"), 73: pt.TierEntry("Tubi", "other")}
    assert pt.unmapped(cov, entries) == sorted({2, 10, 191, 9999})
    merged, added = pt.sync_entries(cov, entries)
    assert added == [2, 10, 191, 9999]
    assert merged[73].tier == "other"  # existing decisions are never changed
    assert merged[9999].tier == "free_ad_supported" and merged[191].tier == "library"
    assert pt.unmapped(cov, merged) == []


def test_stream_tier_shares(catalog):
    tiers = {8: "major_subscription", 73: "free_ad_supported", 191: "library", 10: "other"}
    shares = pt.stream_tier_shares(_details(), catalog, tiers)
    assert shares == {"major_subscription": 0.3333, "free_ad_supported": 0.6667, "library": 0.3333, "other": 0.0}


def test_render_report(catalog):
    cov = pt.canonical_coverage(_details(), catalog)
    tiers = {8: "major_subscription"}
    text = pt.render_report(cov, tiers, dict.fromkeys(pt.TIERS, 0.0), 3)
    assert text.startswith("# Provider tiers report") and "UNMAPPED" in text
    assert "Unmapped providers: **5** (2, 10, 73, 191, 9999)" in text
    assert "UTC" not in text


def test_load_canonicaliser_missing(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        pt.load_canonicaliser(tmp_path / "nope.py", tmp_path / "nope.yaml")


# ----- stage and CLI --------------------------------------------------------------------------------


def _stage(tmp_path, entries):
    cfg = make_config(tmp_path, catalog="full", configs_dir=tmp_path / "configs")
    cfg.configs_dir.mkdir(parents=True)
    (cfg.configs_dir / pt.TIERS_FILE).write_text(pt.render_tiers_file(entries))
    cfg.catalog_processed_dir.mkdir(parents=True, exist_ok=True)
    _details().to_parquet(cfg.catalog_processed_dir / pt.DETAILS_FILE)
    return cfg


ALL = {8: pt.TierEntry("Netflix", "major_subscription"), 73: pt.TierEntry("Tubi", "free_ad_supported"),
       191: pt.TierEntry("Kanopy", "library"), 10: pt.TierEntry("Amazon", "other"),
       2: pt.TierEntry("Apple TV", "other"), 9999: pt.TierEntry("Brand New Free Thing", "free_ad_supported")}


def test_stage_skips_without_full_catalog(tmp_path):
    assert pt.run_build_provider_tiers(make_config(tmp_path))["skipped"] is True


def test_stage_passes_and_reports(tmp_path, catalog):
    cfg = _stage(tmp_path, ALL)
    result = pt.run_build_provider_tiers(cfg, catalog=catalog)
    assert result["providers"] == 6 and result["unmapped"] == 0
    data = json.loads((cfg.metrics_dir / "provider_tiers" / "coverage.json").read_text())
    assert data["unmapped"] == [] and len(data["coverage"]) == 6
    assert "Unmapped providers: **0**" in (cfg.reports_dir / pt.REPORT_FILE).read_text()


def test_stage_fails_on_unmapped_provider(tmp_path, catalog):
    entries = dict(ALL)
    del entries[9999]
    cfg = _stage(tmp_path, entries)
    with pytest.raises(ValidationFailedError, match=r"have no tier: \[9999\]"):
        pt.run_build_provider_tiers(cfg, catalog=catalog)
    assert "9999" in (cfg.reports_dir / pt.REPORT_FILE).read_text()  # the report still says which


def test_sync_cli(tmp_path, monkeypatch, capsys, catalog):
    cfg = _stage(tmp_path, {8: pt.TierEntry("Netflix", "major_subscription")})
    monkeypatch.setattr("scripts.config.load_config", lambda **_: cfg)
    monkeypatch.setattr(pt, "load_canonicaliser", lambda: catalog)
    assert pt.main(["sync"]) == 0
    assert "added 5" in capsys.readouterr().out
    assert pt.unmapped(pt.canonical_coverage(_details(), catalog), pt.tier_map(cfg.configs_dir / pt.TIERS_FILE)) == []
    (cfg.configs_dir / pt.TIERS_FILE).unlink()  # first run without a file
    assert pt.main(["sync"]) == 0


def test_task_wrapper(monkeypatch):
    import scripts.tasks as tasks

    monkeypatch.setattr("scripts.provider_tiers.run_build_provider_tiers", lambda cfg: {"ok": cfg.catalog})
    assert tasks.build_provider_tiers(params={"catalog": "full"}) == {"ok": "full"}
