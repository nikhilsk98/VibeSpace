"""Public ``/api`` layer of the VibeSpace app (guest-first, optional Firebase sign-in).

See ``docs/ui_api_plan.md`` for the endpoints and where every field comes from.
"""

from __future__ import annotations

from typing import Any

from app.api.config import ApiSettings
from app.api.service import AppService


def build_app_service(
    v2: Any, settings: ApiSettings, *, versions: dict[str, str | None] | None = None, log: Any = None
) -> AppService:  # pragma: no cover - wiring of real clients, exercised on staging
    """Production wiring over the running v2 services (same Postgres engine)."""
    import httpx

    from app.api.details import DetailsStore
    from app.api.external import OmdbClient, TrailerChecker
    from app.api.moods import AppMoods
    from app.api.providers import ProviderCatalog
    from app.api.repo import SqlAppRepository
    from app.v2.db.engine import make_sessionmaker

    repo = SqlAppRepository(make_sessionmaker(v2.engine))
    providers = ProviderCatalog.load(settings.providers_file, settings.provider_tiers_file)
    http = httpx.AsyncClient(headers={"User-Agent": "VibeSpace/2.0"}, follow_redirects=False)
    v2.closers.append(http.aclose)
    return AppService(
        v2,
        repo,
        DetailsStore(repo, providers, settings.details_refresh_seconds, settings.details_startup_timeout_ms),
        AppMoods.load(settings.mood_mapping_file, v2.dimensions),
        providers,
        settings,
        omdb=OmdbClient(settings.omdb_api_key, http),
        trailers=TrailerChecker(http),
        versions=versions,
        log=log,
    )


__all__ = ["AppService", "build_app_service"]
