"""Calls the API makes to other services on demand, each with a short timeout and a safe fallback.

- :class:`OmdbClient`: IMDb rating by IMDb id (``OMDB_API_KEY``); the answer is cached in ``omdb_ratings``.
- :class:`TrailerChecker`: YouTube oEmbed embeddability of a trailer key (non-2xx = cannot be embedded).

Keys never leave the server: they are read from the environment (Secret Manager on Cloud Run).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

LOGGER = logging.getLogger("vibespace.api.external")
OMDB_URL = "https://www.omdbapi.com/"
OEMBED_URL = "https://www.youtube.com/oembed"


@dataclass(frozen=True)
class OmdbAnswer:
    """IMDb rating (None when unknown), votes and ``status`` (ok, not_found, error)."""

    rating: float | None
    votes: int | None
    status: str


def parse_omdb(payload: dict[str, Any]) -> OmdbAnswer:
    """An OMDb JSON answer -> :class:`OmdbAnswer` (``"N/A"`` means unknown)."""
    if str(payload.get("Response", "")).lower() != "true":
        error = str(payload.get("Error", "")).lower()
        return OmdbAnswer(None, None, "not_found" if "not found" in error or "incorrect" in error else "error")
    try:
        rating: float | None = float(payload.get("imdbRating", "N/A"))
    except (TypeError, ValueError):
        rating = None
    try:
        votes: int | None = int(str(payload.get("imdbVotes", "N/A")).replace(",", ""))
    except (TypeError, ValueError):
        votes = None
    return OmdbAnswer(rating, votes, "ok")


class OmdbClient:
    """OMDb by IMDb id."""

    def __init__(self, api_key: str | None, http: httpx.AsyncClient, timeout: float = 2.5) -> None:
        self.api_key = api_key
        self.http = http
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        """False without a key (ratings stay empty)."""
        return bool(self.api_key)

    async def rating(self, imdb_id: str) -> OmdbAnswer:
        """Ask OMDb; network problems and over-quota answers come back as ``status="error"`` (not cached)."""
        if not self.api_key:
            return OmdbAnswer(None, None, "error")
        try:
            resp = await self.http.get(OMDB_URL, params={"i": imdb_id, "apikey": self.api_key}, timeout=self.timeout)
        except httpx.HTTPError as exc:
            LOGGER.warning("omdb %s failed: %s", imdb_id, type(exc).__name__)
            return OmdbAnswer(None, None, "error")
        if resp.status_code != 200:
            return OmdbAnswer(None, None, "error")
        try:
            return parse_omdb(resp.json())
        except ValueError:
            return OmdbAnswer(None, None, "error")


class TrailerChecker:
    """YouTube oEmbed: True (embeddable), False (not embeddable or restricted), None (could not ask)."""

    def __init__(self, http: httpx.AsyncClient, timeout: float = 2.0) -> None:
        self.http = http
        self.timeout = timeout

    async def embeddable(self, key: str) -> bool | None:
        """Check one key."""
        try:
            resp = await self.http.get(
                OEMBED_URL,
                params={"url": f"https://www.youtube.com/watch?v={key}", "format": "json"},
                timeout=self.timeout,
            )
        except httpx.HTTPError:
            return None
        if resp.status_code == 429 or resp.status_code >= 500:
            return None
        return 200 <= resp.status_code < 300
