"""US streaming providers: TMDB provider variants -> canonical services (``configs/providers_us.yaml``).

A TMDB provider is mapped in this order: its id in a service's ``tmdb_ids``; in stream lists, the brand left after
removing a channel suffix ("HBO Max Amazon Channel" -> "HBO Max"); the brand left after removing a tier suffix
("Netflix Standard with Ads" -> "Netflix"); a service ``pattern``. Anything else stays its own long-tail service
(id = its TMDB id, name = the brand without suffixes). Within one list a service appears once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

STREAM_KINDS = ("flatrate", "free", "ads")
# contract D1 provider tiers, in the order availability lists them when the user picked no services
TIER_ORDER = ("major_subscription", "other", "free_ad_supported", "library")
TIER_RANK = {t: i for i, t in enumerate(TIER_ORDER)}


@dataclass(frozen=True)
class Service:
    """One canonical service."""

    id: int
    name: str
    short_name: str
    logo_path: str | None
    subscription: bool
    popular: int
    tier: str = "other"


@dataclass
class ProviderCatalog:
    """The canonical services and the rules that map TMDB providers onto them."""

    services: list[Service]
    logo_base_url: str
    attribution: str
    channel_suffixes: list[str]
    tier_suffixes: list[str]
    by_tmdb_id: dict[int, Service] = field(default_factory=dict)
    patterns: list[tuple[re.Pattern[str], Service]] = field(default_factory=list)
    by_id: dict[int, Service] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path, tiers_file: Path | None = None) -> ProviderCatalog:
        """Read the YAML (raises ``ValueError`` on duplicate ids); D1's ``provider_tiers.yaml`` overrides tiers."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        catalog = cls(
            services=[],
            logo_base_url=str(raw.get("logo_base_url", "https://image.tmdb.org/t/p/w92")),
            attribution=str(raw.get("attribution", "JustWatch")),
            channel_suffixes=list(raw.get("channel_suffixes") or []),
            tier_suffixes=list(raw.get("tier_suffixes") or []),
        )
        for spec in raw.get("services") or []:
            service = Service(
                id=int(spec["id"]),
                name=str(spec["name"]),
                short_name=str(spec.get("short_name") or spec["name"]),
                logo_path=spec.get("logo_path"),
                subscription=bool(spec.get("subscription", True)),
                popular=int(spec.get("popular", 999)),
                tier=str(spec.get("tier", "other")),
            )
            if service.id in catalog.by_id:
                raise ValueError(f"duplicate service id {service.id}")
            catalog.services.append(service)
            catalog.by_id[service.id] = service
            for tmdb_id in spec.get("tmdb_ids") or []:
                if int(tmdb_id) in catalog.by_tmdb_id:
                    raise ValueError(f"TMDB provider {tmdb_id} is listed twice")
                catalog.by_tmdb_id[int(tmdb_id)] = service
            for pattern in spec.get("patterns") or []:
                catalog.patterns.append((re.compile(str(pattern), re.IGNORECASE), service))
        overrides = load_provider_tiers(tiers_file)
        if overrides:
            catalog.apply_tiers(overrides)
        return catalog

    def apply_tiers(self, tiers: dict[int, str]) -> None:
        """Replace the tier of every listed canonical service (unknown tiers are ignored)."""
        for i, service in enumerate(self.services):
            tier = tiers.get(service.id)
            if tier in TIER_RANK and tier != service.tier:
                updated = replace(service, tier=tier)
                self.services[i] = updated
                self.by_id[service.id] = updated
                for k, v in list(self.by_tmdb_id.items()):
                    if v.id == service.id:
                        self.by_tmdb_id[k] = updated
                self.patterns = [(p, updated if s.id == service.id else s) for p, s in self.patterns]

    # ------------------------------------------------------------------ mapping
    def _strip(self, name: str, suffixes: list[str]) -> str:
        for suffix in suffixes:
            if name.lower().endswith(suffix.lower()):
                return name[: -len(suffix)].strip()
        return name

    def _match(self, name: str) -> Service | None:
        for pattern, service in self.patterns:
            if pattern.search(name):
                return service
        return None

    def canonical(self, provider_id: int, provider_name: str, logo_path: str | None, kind: str) -> Service:
        """Canonical service of one TMDB provider in a list of ``kind`` (flatrate, free, ads, rent, buy)."""
        name = (provider_name or "").strip()
        is_channel = self._strip(name, self.channel_suffixes) != name
        if is_channel and kind not in STREAM_KINDS:
            return Service(provider_id, name, name, logo_path, False, 999)  # a channel sold as rent/buy: its own
        known = self.by_tmdb_id.get(int(provider_id))
        if known is not None:
            return known
        brand = self._strip(name, self.channel_suffixes) if kind in STREAM_KINDS else name
        brand = self._strip(brand, self.tier_suffixes)
        match = self._match(brand) or self._match(name)
        if match is not None:
            return match
        tier = "free_ad_supported" if kind in ("free", "ads") else "other"  # long tail
        return Service(int(provider_id), brand or name, brand or name, logo_path, kind in STREAM_KINDS, 999, tier)

    def logo_url(self, service: Service) -> str | None:
        """Full logo URL (TMDB w92)."""
        return f"{self.logo_base_url}{service.logo_path}" if service.logo_path else None

    def providers(self, raw: dict[str, list[dict[str, Any]]], user_services: set[int]) -> dict[str, Any]:
        """``{stream, rent, buy, attribution}`` from TMDB lists; the user's services first in each list.

        The stream list then follows the tiers (major subscriptions, other subscriptions, free, library), so a
        viewer with no services sees Netflix before "JustWatch TV Plus"; TMDB's order is kept within a tier.
        """
        out: dict[str, list[dict[str, Any]]] = {"stream": [], "rent": [], "buy": []}
        seen: dict[str, set[int]] = {k: set() for k in out}
        names: dict[str, set[str]] = {k: set() for k in out}  # long-tail channels can share a brand name
        lists = [("stream", k) for k in STREAM_KINDS] + [("rent", "rent"), ("buy", "buy")]
        for target, kind in lists:
            for p in sorted(raw.get(kind) or [], key=lambda p: int(p.get("display_priority") or 999)):
                if p.get("provider_id") is None:
                    continue
                service = self.canonical(
                    int(p["provider_id"]), str(p.get("provider_name") or ""), p.get("logo_path"), kind
                )
                if service.id in seen[target] or service.name.lower() in names[target]:
                    continue
                seen[target].add(service.id)
                names[target].add(service.name.lower())
                out[target].append(
                    {
                        "id": service.id,
                        "name": service.name,
                        "short_name": service.short_name,
                        "logo_url": self.logo_url(service) or "",
                        "is_user_service": service.id in user_services,
                        "tier": service.tier,
                    }
                )
        out["stream"].sort(key=lambda p: (not p["is_user_service"], TIER_RANK.get(p["tier"], len(TIER_RANK))))
        for target in ("rent", "buy"):
            out[target].sort(key=lambda p: not p["is_user_service"])  # stable: TMDB order otherwise
        return {**out, "attribution": self.attribution}

    def subscription_services(self) -> list[Service]:
        """Services a user can pick, popular first."""
        return sorted((s for s in self.services if s.subscription), key=lambda s: (s.popular, s.name))

    def stream_ids(self, raw: dict[str, list[dict[str, Any]]]) -> set[int]:
        """Canonical ids of every service that streams the movie (for the services boost)."""
        ids: set[int] = set()
        for kind in STREAM_KINDS:
            for p in raw.get(kind) or []:
                if p.get("provider_id") is not None:
                    ids.add(
                        self.canonical(
                            int(p["provider_id"]), str(p.get("provider_name") or ""), p.get("logo_path"), kind
                        ).id
                    )
        return ids


def major_ids(catalog: ProviderCatalog) -> set[int]:
    """Canonical ids of the major subscription services."""
    return {s.id for s in catalog.services if s.tier == "major_subscription"}


def load_provider_tiers(path: Path | None) -> dict[int, str]:
    """D1 ``provider_tiers.yaml``: canonical provider id -> tier; {} when absent.

    Accepted shapes: ``{tiers: {id: tier}}``, ``{id: tier}``, ``{tiers: {tier: [ids]}}`` or ``[{id, tier}]``.
    """
    if path is None or not Path(path).is_file():
        return {}
    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    body = raw.get("tiers", raw.get("providers", raw)) if isinstance(raw, dict) else raw
    out: dict[int, str] = {}
    if isinstance(body, dict):
        for k, v in body.items():
            if str(k) in TIER_RANK and isinstance(v, list):
                out.update({int(i): str(k) for i in v})
            elif str(k).lstrip("-").isdigit() and isinstance(v, str):
                out[int(k)] = v
            elif str(k).lstrip("-").isdigit() and isinstance(v, dict) and v.get("tier"):
                out[int(k)] = str(v["tier"])
    elif isinstance(body, list):
        out = {int(e["id"]): str(e["tier"]) for e in body if isinstance(e, dict) and "id" in e and "tier" in e}
    return {k: v for k, v in out.items() if v in TIER_RANK}


def availability_summary(providers: dict[str, Any]) -> str:
    """Short line for a card: "Netflix ✓", "Prime Video ✓ and Max", "rent only" or "not streaming"."""
    stream = providers.get("stream") or []
    if stream:
        names = [p["name"] + (" ✓" if p["is_user_service"] else "") for p in stream[:2]]
        return " and ".join(names)
    if providers.get("rent") or providers.get("buy"):
        return "rent only"
    return "not streaming"


def availability_text(providers: dict[str, Any]) -> str:
    """Line on the match screen: "On Prime Video ✓ and Max", "Rent it on Apple TV", "Not streaming right now"."""
    stream = providers.get("stream") or []
    if stream:
        return "On " + availability_summary(providers)
    rent = providers.get("rent") or providers.get("buy") or []
    if rent:
        return f"Rent it on {rent[0]['name']}"
    return "Not streaming right now"
