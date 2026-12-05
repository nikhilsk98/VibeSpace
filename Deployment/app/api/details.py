"""Card facts of every movie, kept in memory (loaded from ``movie_details`` + ``movie_providers``).

The deck filters and ranks hundreds of candidates per request, so the facts a card needs (intro, certification,
images, trailer, top-4 cast, keywords, US providers) are held in memory: about 61k small records. The details page
reads the rest (full overview, crew, full cast) from Postgres for one movie. The snapshot reloads when the tables
change (checked every ``refresh_seconds``), e.g. after the daily provider refresh.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

from app.api.providers import ProviderCatalog
from app.api.repo import AppRepository

LOGGER = logging.getLogger("vibespace.api.details")


def slugify(title: str, year: int | None) -> str:
    """``"Rocky", 1976`` -> ``"rocky-1976"`` (ASCII, lowercase, hyphens; at most 200 characters)."""
    text = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "movie"
    slug = f"{text}-{int(year)}" if year else text
    return slug[:200].strip("-")


@dataclass(slots=True)
class CardFacts:
    """What a card needs about one movie besides the catalog fields."""

    movie_id: int
    slug: str
    intro: str
    has_overview: bool
    certification: str | None
    poster_path: str | None
    backdrop_path: str | None
    adult: bool
    trailer_key: str | None
    trailer_embeddable: bool | None
    trailer_start: int
    cast: tuple[tuple[str, str | None], ...]
    keywords: tuple[str, ...]
    tmdb_rating: float | None
    imdb_id: str | None
    providers: dict[str, Any]
    stream_ids: frozenset[int]

    @property
    def eligible(self) -> bool:
        """Can be shown in the deck: poster and overview, never adult."""
        return bool(self.poster_path) and self.has_overview and not self.adult

    @property
    def playable(self) -> bool:
        """Has a trailer known to play embedded."""
        return bool(self.trailer_key) and self.trailer_embeddable is True


def facts_from_row(row: dict[str, Any], providers: ProviderCatalog) -> CardFacts:
    """One :class:`CardFacts` from a ``details_index`` row."""
    raw = dict(row.get("providers") or {})
    return CardFacts(
        movie_id=int(row["movie_id"]),
        slug=str(row["slug"]),
        intro=str(row.get("intro") or ""),
        has_overview=bool(row.get("has_overview")),
        certification=row.get("certification") or None,
        poster_path=row.get("poster_path") or None,
        backdrop_path=row.get("backdrop_path") or None,
        adult=bool(row.get("adult")),
        trailer_key=row.get("trailer_key") or None,
        trailer_embeddable=row.get("trailer_embeddable"),
        trailer_start=int(row.get("trailer_start_seconds") or 0),
        cast=tuple(
            (str(c.get("name") or ""), c.get("profile_path"))
            for c in (row.get("cast_members") or [])[:4]
            if c.get("name")
        ),
        keywords=tuple(str(k) for k in row.get("keywords") or []),
        tmdb_rating=float(row["tmdb_rating"]) if row.get("tmdb_rating") is not None else None,
        imdb_id=row.get("imdb_id") or None,
        providers=raw,
        stream_ids=frozenset(providers.stream_ids(raw)),
    )


class DetailsStore:
    """The in-memory snapshot."""

    def __init__(
        self,
        repo: AppRepository,
        providers: ProviderCatalog,
        refresh_seconds: float = 600.0,
        startup_timeout_ms: int | None = None,
    ) -> None:
        self.repo = repo
        self.providers = providers
        self.refresh_seconds = refresh_seconds
        self.startup_timeout_ms = startup_timeout_ms
        self.facts: dict[int, CardFacts] = {}
        self.by_slug: dict[str, int] = {}
        self.version: str | None = None
        self._checked = float("-inf")  # the first check always runs, however recently the machine booted
        self._lock = asyncio.Lock()

    def __len__(self) -> int:
        return len(self.facts)

    async def start(self) -> None:
        """First load, with the longer startup statement timeout (later reloads keep the per-request limit)."""
        await self.load(self.startup_timeout_ms)

    async def load(self, statement_timeout_ms: int | None = None) -> None:
        """(Re)load every row."""
        version = await self.repo.details_version(statement_timeout_ms)
        rows = await self.repo.details_index(statement_timeout_ms)
        facts = {}
        for row in rows:
            f = facts_from_row(row, self.providers)
            facts[f.movie_id] = f
        self.facts = facts
        self.by_slug = {f.slug: f.movie_id for f in facts.values()}
        self.version = version
        self._checked = time.monotonic()
        LOGGER.info(
            "details %s loaded: %d movies, %d playable trailers",
            version,
            len(facts),
            sum(1 for f in facts.values() if f.playable),
        )

    async def fresh(self) -> None:
        """Reload when the tables changed (checked at most every ``refresh_seconds``)."""
        if time.monotonic() - self._checked < self.refresh_seconds:
            return
        async with self._lock:
            if time.monotonic() - self._checked < self.refresh_seconds:
                return
            self._checked = time.monotonic()
            try:
                if await self.repo.details_version() != self.version:
                    await self.load()
            except Exception as exc:  # noqa: BLE001 - keep serving the snapshot we have
                LOGGER.warning("details version check failed: %s", exc)

    def get(self, movie_id: int) -> CardFacts | None:
        """Facts of one movie (None when it has no details row)."""
        return self.facts.get(int(movie_id))

    def resolve(self, id_or_slug: str) -> int | None:
        """Movie id from ``"1234"``, ``"1234-rocky-1976"`` or ``"rocky-1976"``."""
        value = id_or_slug.strip().lower()
        head = value.split("-", 1)[0]
        if head.isdigit() and int(head) in self.facts:
            return int(head)
        if value.isdigit():
            return int(value)
        return self.by_slug.get(value)

    def set_trailer(self, movie_id: int, key: str | None, embeddable: bool | None) -> None:
        """Apply a runtime trailer check to the snapshot."""
        f = self.facts.get(int(movie_id))
        if f is not None:
            f.trailer_key, f.trailer_embeddable = key, embeddable
