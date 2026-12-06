"""Provider tiers (contract D1): majors first without services, the user's services first with a tick, D1 overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.config import load_api_settings
from app.api.providers import ProviderCatalog, availability_summary, load_provider_tiers, major_ids
from tests.api.conftest import api_test_settings, session

KANOPY, HOOPLA, NETFLIX, TUBI, STARZ = 191, 212, 8, 73, 43


def raw(*entries: tuple[str, int, str]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for i, (kind, pid, name) in enumerate(entries):
        out.setdefault(kind, []).append({"provider_id": pid, "provider_name": name, "display_priority": i})
    return out


@pytest.fixture
def catalog() -> ProviderCatalog:
    return ProviderCatalog.load(api_test_settings().providers_file)


def test_majors_first_then_other_free_and_library_without_services(catalog: ProviderCatalog) -> None:
    lists = raw(
        ("free", KANOPY, "Kanopy"),
        ("free", 99999, "JustWatch TV Plus"),
        ("flatrate", STARZ, "Starz"),
        ("ads", TUBI, "Tubi TV"),
        ("flatrate", NETFLIX, "Netflix"),
    )
    stream = catalog.providers(lists, set())["stream"]
    assert [p["name"] for p in stream] == ["Netflix", "Starz", "JustWatch TV Plus", "Tubi", "Kanopy"]
    assert [p["tier"] for p in stream][:2] == ["major_subscription", "other"]
    assert availability_summary(catalog.providers(lists, set())) == "Netflix and Starz"


def test_the_users_services_come_first_with_a_tick(catalog: ProviderCatalog) -> None:
    lists = raw(("free", HOOPLA, "Hoopla"), ("flatrate", NETFLIX, "Netflix"))
    out = catalog.providers(lists, {HOOPLA})
    assert [p["name"] for p in out["stream"]] == ["Hoopla", "Netflix"]
    assert availability_summary(out) == "Hoopla ✓ and Netflix"


def test_d1_provider_tiers_override_and_shapes(tmp_path: Path) -> None:
    by_id = tmp_path / "a.yaml"
    by_id.write_text("tiers:\n  43: major_subscription\n  8: bogus\n")
    assert load_provider_tiers(by_id) == {43: "major_subscription"}
    by_tier = tmp_path / "b.yaml"
    by_tier.write_text("tiers:\n  library: [73]\n")
    assert load_provider_tiers(by_tier) == {73: "library"}
    as_list = tmp_path / "c.yaml"
    as_list.write_text("- {id: 11, tier: free_ad_supported}\n")
    assert load_provider_tiers(as_list) == {11: "free_ad_supported"}
    nested = tmp_path / "d.yaml"
    nested.write_text("providers:\n  9: {tier: library}\n")
    assert load_provider_tiers(nested) == {9: "library"}
    assert load_provider_tiers(None) == {} and load_provider_tiers(tmp_path / "missing.yaml") == {}
    cat = ProviderCatalog.load(api_test_settings().providers_file, by_id)
    assert cat.by_id[STARZ].tier == "major_subscription" and STARZ in major_ids(cat)
    assert cat.canonical(43, "Starz", None, "flatrate").tier == "major_subscription"


def test_settings_find_the_tiers_file(tmp_path: Path) -> None:
    env = {"FRONTEND_DIST": "/x", "PROVIDER_TIERS_FILE": str(tmp_path / "t.yaml")}
    assert load_api_settings(env).provider_tiers_file == tmp_path / "t.yaml"
    assert load_api_settings({"FRONTEND_DIST": "/x"}).major_boost == 0.04


def test_no_services_prefers_movies_on_majors(client: TestClient, svc: Any) -> None:
    plain = [c["id"] for c in client.post("/api/recommendations", json=session(count=10)).json()["cards"]]
    svc.settings.major_boost = 5.0  # overwhelming, to see the effect on the fixture catalog
    try:
        cards = client.post("/api/recommendations", json=session(count=10)).json()["cards"]
        on_major = [
            c for c in cards if c["providers"]["stream"] and c["providers"]["stream"][0]["tier"] == "major_subscription"
        ]
        assert len(on_major) >= len(
            [m for m in plain if svc.details.get(m) and svc.details.get(m).stream_ids & svc.majors]
        )
    finally:
        svc.settings.major_boost = 0.04


def test_channels_of_one_unknown_brand_are_listed_once(catalog: ProviderCatalog) -> None:
    """Regression: two TMDB channel ids of a long-tail brand ("Cinemax Amazon Channel", "Cinemax Apple TV Channel")
    both became "Cinemax" in the stream list."""
    lists = raw(("flatrate", 70001, "Cinemax Amazon Channel"), ("flatrate", 70002, "Cinemax Apple TV Channel"))
    assert [p["name"] for p in catalog.providers(lists, set())["stream"]] == ["Cinemax"]
