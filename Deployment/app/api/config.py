"""Settings of the public /api layer: ``configs/api.yaml`` plus environment overrides.

=======================  ==========================================================================
``OMDB_API_KEY``         OMDb key for IMDb ratings (Secret Manager ``vibespace-omdb-key``); optional
``TMDB_API_KEY``         TMDB key (Secret Manager ``vibespace-tmdb-key``); used by the provider refresh
``PUBLIC_BASE_URL``      base of share links (default: the request's own URL)
``FRONTEND_DIST``        folder of the built frontend (default ``<repo>/frontend/dist``, ``/app/frontend`` in the image)
=======================  ==========================================================================
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.api.scoring import MatchCalibration, MeterSettings

DEPLOYMENT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DeckTier:
    """One widening step of the deck."""

    playable_only: bool
    min_votes: int


DEFAULT_TIERS = (DeckTier(True, 50), DeckTier(False, 50), DeckTier(False, 10), DeckTier(False, 0))


@dataclass
class KeywordBoost:
    """Complexity keyword signal in the deck (contract D1): rank boosts and per-mood DNA weight scales."""

    moods: dict[str, float] = field(default_factory=dict)  # mood -> boost x complexity_kw_score (averaged over moods)
    feelings: dict[str, float] = field(default_factory=dict)  # feeling -> boost (negative = avoid) x score
    weight_scale: dict[str, dict[str, float]] = field(default_factory=dict)  # mood -> dimension -> weight factor
    candidate_factor: int = 3  # candidates per card for keyword moods (more room for the boost to work)
    keywords_file: Path | None = None  # D1 complexity_keywords.yaml; None = the built-in list (app/signals.py)


@dataclass
class ApiSettings:
    """Resolved settings."""

    mood_mapping_file: Path
    providers_file: Path
    provider_tiers_file: Path | None = None  # contract D1 provider_tiers.yaml (overrides tiers in providers_us.yaml)
    image_base_url: str = "https://image.tmdb.org/t/p"
    poster_card: str = "w342"
    poster_details: str = "w500"
    backdrop: str = "w780"
    cast: str = "w185"
    tiers: list[DeckTier] = field(default_factory=lambda: list(DEFAULT_TIERS))
    candidate_factor: int = 3
    memory_candidates: int = 400
    services_boost: float = 0.15
    major_boost: float = 0.04  # no services picked: a small preference for movies on a major subscription
    superlike_bonus: float = 0.03
    calibration: MatchCalibration = field(default_factory=MatchCalibration)
    runners_up: int = 3
    match_min_percent: int = 60  # the match is never below this live % when a candidate reaches it
    keyword_boost: KeywordBoost = field(default_factory=KeywordBoost)
    meter: MeterSettings = field(default_factory=MeterSettings)
    match_pool: str = "liked"  # liked | fresh: where the match winner comes from (app/exclusion.py)
    more_like_this: int = 4
    similar_default: int = 8
    details_refresh_seconds: float = 600.0
    details_startup_timeout_ms: int = 60000
    landing_posters: int = 45
    rate_limit_anonymous: str = "240/minute"
    rate_limit_authenticated: str = "480/minute"
    rate_limit_events: str = "600/minute"
    share_token_bytes: int = 9
    omdb_api_key: str | None = field(default=None, repr=False)
    public_base_url: str | None = None
    frontend_dist: Path = DEPLOYMENT_DIR.parent / "frontend" / "dist"
    firebase_web: dict[str, str] | None = None
    auth_emulator_host: str | None = None

    def image(self, size: str, path: str | None) -> str | None:
        """TMDB image URL of ``path`` at ``size`` (None without a path)."""
        return f"{self.image_base_url}/{size}{path}" if path else None


def _provider_tiers_file(env: dict[str, str]) -> Path | None:
    """``PROVIDER_TIERS_FILE``, else Data-Pipeline/configs/provider_tiers.yaml when it exists (D1), else None."""
    if env.get("PROVIDER_TIERS_FILE"):
        return Path(env["PROVIDER_TIERS_FILE"])
    default = DEPLOYMENT_DIR.parent / "Data-Pipeline" / "configs" / "provider_tiers.yaml"
    return default if default.is_file() else None


def load_api_settings(env: dict[str, str] | None = None, config_file: Path | None = None) -> ApiSettings:
    """Read ``configs/api.yaml`` and apply the environment."""
    env = dict(os.environ if env is None else env)
    config_dir = Path(env.get("VIBESPACE_CONFIG_DIR") or DEPLOYMENT_DIR / "configs")
    path = config_file or config_dir / "api.yaml"
    if not path.is_file():
        path = DEPLOYMENT_DIR / "configs" / "api.yaml"
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.parent
    images = raw.get("images") or {}
    deck = raw.get("deck") or {}
    match = raw.get("match") or {}
    kw = raw.get("keyword_boost") or {}
    meter = raw.get("meter") or {}
    meter_fields = {k: type(getattr(MeterSettings, k))(v) for k, v in meter.items() if hasattr(MeterSettings, k)}
    if env.get("METER_FORMULA"):  # smart | counter
        meter_fields["formula"] = env["METER_FORMULA"]
    kw_file = env.get("COMPLEXITY_KEYWORDS_FILE") or kw.get("keywords_file")
    details = raw.get("details") or {}
    limits = raw.get("rate_limits") or {}
    tiers = [DeckTier(bool(t.get("playable_only")), int(t.get("min_votes", 0))) for t in deck.get("tiers") or []]
    dist = env.get("FRONTEND_DIST")
    return ApiSettings(
        mood_mapping_file=base / str(raw.get("mood_mapping", "mood_mapping_ui.yaml")),
        providers_file=base / str(raw.get("providers", "providers_us.yaml")),
        provider_tiers_file=_provider_tiers_file(env),
        image_base_url=str(images.get("base_url", "https://image.tmdb.org/t/p")).rstrip("/"),
        poster_card=str(images.get("poster_card", "w342")),
        poster_details=str(images.get("poster_details", "w500")),
        backdrop=str(images.get("backdrop", "w780")),
        cast=str(images.get("cast", "w185")),
        tiers=tiers or list(DEFAULT_TIERS),
        candidate_factor=int(deck.get("candidate_factor", 3)),
        memory_candidates=int(deck.get("memory_candidates", 400)),
        services_boost=float(deck.get("services_boost", 0.15)),
        major_boost=float(deck.get("major_boost", 0.04)),
        superlike_bonus=float(deck.get("superlike_bonus", 0.03)),
        calibration=MatchCalibration(
            float(match.get("lo", 0.70)), float(match.get("hi", 0.97)), float(match.get("gamma", 0.6))
        ),
        runners_up=int(match.get("runners_up", 3)),
        match_min_percent=int(match.get("min_percent", 60)),
        match_pool=str(match.get("pool", "liked")),
        meter=MeterSettings(**meter_fields),
        keyword_boost=KeywordBoost(
            moods={str(k): float(v) for k, v in (kw.get("moods") or {}).items()},
            feelings={str(k): float(v) for k, v in (kw.get("feelings") or {}).items()},
            weight_scale={
                str(m): {str(d): float(x) for d, x in (dims or {}).items()}
                for m, dims in (kw.get("weight_scale") or {}).items()
            },
            candidate_factor=int(kw.get("candidate_factor", deck.get("candidate_factor", 3))),
            keywords_file=(base / str(kw_file)) if kw_file else None,
        ),
        more_like_this=int(details.get("more_like_this", 4)),
        similar_default=int(details.get("similar_default", 8)),
        details_refresh_seconds=float(details.get("refresh_seconds", 600)),
        details_startup_timeout_ms=int(details.get("startup_timeout_ms", 60000)),
        landing_posters=int((raw.get("landing") or {}).get("posters", 45)),
        rate_limit_anonymous=str(limits.get("anonymous", "240/minute")),
        rate_limit_authenticated=str(limits.get("authenticated", "480/minute")),
        rate_limit_events=str(limits.get("events", "600/minute")),
        share_token_bytes=int((raw.get("share") or {}).get("token_bytes", 9)),
        omdb_api_key=env.get("OMDB_API_KEY") or None,
        public_base_url=(env.get("PUBLIC_BASE_URL") or "").rstrip("/") or None,
        frontend_dist=Path(dist) if dist else DEPLOYMENT_DIR.parent / "frontend" / "dist",
        firebase_web=firebase_web_config(env),
        auth_emulator_host=(
            env.get("FIREBASE_AUTH_EMULATOR_HOST") or None if env.get("VIBESPACE_ENV") != "production" else None
        ),
    )


def firebase_web_config(env: dict[str, str]) -> dict[str, str] | None:
    """Public Firebase web config for the browser (``GET /api/config``), from the environment.

    ``FIREBASE_WEB_API_KEY`` and ``FIREBASE_WEB_APP_ID`` (set by the deploy scripts from the project's Firebase web
    app; public client values, not secrets), the project from ``FIREBASE_PROJECT_ID`` / ``GOOGLE_CLOUD_PROJECT``.
    None until the key and the project are known (the app then offers guest mode only).
    """
    key = env.get("FIREBASE_WEB_API_KEY")
    project = env.get("FIREBASE_PROJECT_ID") or env.get("GOOGLE_CLOUD_PROJECT")
    if not key or not project:
        return None
    config = {
        "apiKey": key,
        "authDomain": env.get("FIREBASE_AUTH_DOMAIN") or f"{project}.firebaseapp.com",
        "projectId": project,
    }
    if env.get("FIREBASE_WEB_APP_ID"):
        config["appId"] = env["FIREBASE_WEB_APP_ID"]
    return config
