"""In-memory fakes for the /api layer: the app repository, details rows, OMDb and oEmbed."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from app.api.details import slugify
from app.api.external import OmdbAnswer
from app.api.repo import TONIGHT_HOURS, MatchRecord, SavedRecord
from app.v2.db.repository import ProfileRecord
from tests.v2.fakes import MemoryRepository

NETFLIX, PRIME, APPLE_STORE = 8, 9, 2
ADULT_ID = 7  # never shown
NO_POSTER_ID = 11  # never shown
UNCHECKED_ID = 13  # trailer not checked yet (background oEmbed check)


def details_row(movie_id: int, title: str, year: int | None) -> dict[str, Any]:
    """One ``movie_details`` + ``movie_providers`` row of the fixture catalog (deterministic by id)."""
    playable = movie_id % 3 != 0
    providers: dict[str, list[dict[str, Any]]] = {}
    if movie_id % 4 == 0:
        providers["flatrate"] = [{"provider_id": NETFLIX, "provider_name": "Netflix", "logo_path": "/n.png"}]
    elif movie_id % 4 == 1:
        providers["flatrate"] = [{"provider_id": PRIME, "provider_name": "Amazon Prime Video", "logo_path": "/p.png"}]
    providers["rent"] = [{"provider_id": APPLE_STORE, "provider_name": "Apple TV", "logo_path": "/a.png"}]
    return {
        "movie_id": movie_id,
        "slug": slugify(title, year),
        "intro": f"Intro of {title}.",
        "overview": f"Intro of {title}. The full overview goes on.",
        "has_overview": True,
        "certification": "PG-13" if movie_id % 2 else "R",
        "poster_path": None if movie_id == NO_POSTER_ID else f"/poster{movie_id}.jpg",
        "backdrop_path": f"/backdrop{movie_id}.jpg",
        "adult": movie_id == ADULT_ID,
        "trailer_key": f"yt{movie_id:05d}" if playable or movie_id == UNCHECKED_ID else None,
        "trailer_embeddable": None if movie_id == UNCHECKED_ID else (True if playable else None),
        "trailer_start_seconds": 5 if movie_id == 1 else 0,
        "cast_members": [
            {
                "name": f"Actor {movie_id}-{i}",
                "character": f"Role {i}",
                "profile_path": f"/c{movie_id}{i}.jpg" if i % 2 == 0 else None,
            }
            for i in range(6)
        ],
        "keywords": ["friendship", "based on novel", f"kw{movie_id % 5}"],
        "tmdb_rating": 7.25,
        "imdb_id": f"tt{movie_id:07d}",
        "providers": providers,
        "director": f"Director {movie_id}",
        "writers": [f"Writer {movie_id}"],
        "us_release_date": f"{year or 2000}-06-01",
        "language": "English",
    }


@dataclass
class MemoryAppRepository:
    """:class:`~app.api.repo.AppRepository` in memory (shares the v2 fake for swipes and profiles)."""

    v2: MemoryRepository
    details: dict[int, dict[str, Any]] = field(default_factory=dict)
    version: str = "details-1"
    omdb: dict[str, dict[str, Any]] = field(default_factory=dict)
    shares: dict[str, dict[str, Any]] = field(default_factory=dict)
    settings: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)
    saved: dict[uuid.UUID, dict[int, SavedRecord]] = field(default_factory=dict)
    matches: dict[uuid.UUID, list[MatchRecord]] = field(default_factory=dict)
    seen: dict[uuid.UUID, dict[int, str | None]] = field(default_factory=dict)
    trailer_updates: list[tuple[int, str | None, bool | None]] = field(default_factory=list)
    fail_version: bool = False
    fail_index: int = 0  # the next n index reads time out
    timeouts: list[int | None] = field(default_factory=list)  # statement timeout of every version read
    _t: int = 0

    @classmethod
    def for_catalog(cls, v2: MemoryRepository) -> MemoryAppRepository:
        """Details for every fixture movie."""
        rows = {
            int(r.movie_id): details_row(int(r.movie_id), str(r.title), int(r.year) if r.year == r.year else None)
            for r in v2.movies.itertuples()
        }
        return cls(v2, rows)

    def reset(self) -> None:
        """Forget every account's saved data (E2E server between tests)."""
        for store in (self.settings, self.saved, self.matches, self.seen, self.shares):
            store.clear()

    def _now(self) -> datetime:
        self._t += 1
        return datetime(2026, 12, 5, 20, 0, tzinfo=UTC) + timedelta(seconds=self._t)

    # details
    async def details_version(self, statement_timeout_ms: int | None = None) -> str:
        self.timeouts.append(statement_timeout_ms)
        if self.fail_version:
            raise ConnectionError("database down")
        return self.version

    async def details_index(self, statement_timeout_ms: int | None = None) -> list[dict[str, Any]]:
        if self.fail_index:
            self.fail_index -= 1
            raise TimeoutError("canceling statement due to statement timeout")
        out = []
        for row in self.details.values():
            r = dict(row)
            r["cast_members"] = list(r["cast_members"])[:4]
            out.append(r)
        return out

    async def movie_full(self, movie_id: int) -> dict[str, Any] | None:
        row = self.details.get(int(movie_id))
        if row is None:
            return None
        return {
            k: row[k]
            for k in (
                "overview",
                "director",
                "writers",
                "cast_members",
                "us_release_date",
                "language",
                "keywords",
                "imdb_id",
            )
        }

    async def movie_by_slug(self, slug: str) -> int | None:
        return next((m for m, r in self.details.items() if r["slug"] == slug), None)

    async def set_trailer(self, movie_id: int, key: str | None, embeddable: bool | None) -> None:
        self.trailer_updates.append((movie_id, key, embeddable))

    async def omdb_get(self, imdb_id: str) -> dict[str, Any] | None:
        return self.omdb.get(imdb_id)

    async def omdb_put(self, imdb_id: str, rating: float | None, votes: int | None, status: str) -> None:
        self.omdb[imdb_id] = {"imdb_rating": rating, "imdb_votes": votes, "status": status}

    # shares
    async def create_share(self, token: str, movie_id: int, moods: list[str], match_percent: int) -> None:
        self.shares[token] = {"movie_id": movie_id, "moods": list(moods), "match_percent": match_percent}

    async def get_share(self, token: str) -> dict[str, Any] | None:
        return self.shares.get(token)

    # accounts
    async def get_settings(self, user_id: uuid.UUID) -> dict[str, Any] | None:
        return dict(self.settings[user_id]) if user_id in self.settings else None

    async def put_settings(self, user_id: uuid.UUID, values: dict[str, Any]) -> dict[str, Any]:
        current = self.settings.setdefault(
            user_id,
            {
                "email": None,
                "photo_url": None,
                "services": [],
                "theme": "dark",
                "trailer_autoplay": True,
                "trailer_sound": False,
                "guest_synced": False,
            },
        )
        current.update(values)
        return dict(current)

    async def list_saved(self, user_id: uuid.UUID) -> list[SavedRecord]:
        return sorted(self.saved.get(user_id, {}).values(), key=lambda r: r.created_at, reverse=True)

    async def add_saved(self, user_id: uuid.UUID, movie_id: int, source: str) -> SavedRecord:
        mine = self.saved.setdefault(user_id, {})
        existing = mine.get(movie_id)
        if existing is not None and not (source == "manual" and existing.source != "manual"):
            return existing
        rec = SavedRecord(movie_id, source, existing.created_at if existing else self._now())
        mine[movie_id] = rec
        return rec

    async def remove_saved(self, user_id: uuid.UUID, movie_id: int) -> bool:
        return self.saved.get(user_id, {}).pop(movie_id, None) is not None

    async def list_matches(self, user_id: uuid.UUID, limit: int = 50) -> list[MatchRecord]:
        return sorted(self.matches.get(user_id, []), key=lambda m: m.created_at, reverse=True)[:limit]

    async def add_match(
        self, user_id: uuid.UUID, movie_id: int, moods: list[str], feeling: str | None, match_percent: int
    ) -> MatchRecord:
        mine = self.matches.setdefault(user_id, [])
        now = self._now()
        for i, old in enumerate(mine):  # tonight's match revealed again: one row per movie a night
            if old.movie_id == movie_id and now - old.created_at < timedelta(hours=12):
                mine[i] = MatchRecord(old.id, movie_id, list(moods), feeling, match_percent, now)
                return mine[i]
        rec = MatchRecord(uuid.uuid4(), movie_id, list(moods), feeling, match_percent, now)
        mine.append(rec)
        return rec

    async def put_seen(self, user_id: uuid.UUID, movie_id: int, rating: str | None) -> None:
        self.seen.setdefault(user_id, {})[movie_id] = rating

    async def seen_ratings(self, user_id: uuid.UUID) -> list[tuple[int, str | None]]:
        return list(self.seen.get(user_id, {}).items())

    async def excluded_movies(self, user_id: uuid.UUID) -> set[int]:
        swiped = {int(s["movie_id"]) for s in self.v2.swipes if s["user_id"] == user_id}
        matched = {int(m.movie_id) for m in self.matches.get(user_id, [])}
        return swiped | set(self.seen.get(user_id, {})) | matched

    def _tonight(self, user_id: uuid.UUID, now: datetime | None) -> list[uuid.UUID]:
        since = (now or datetime.now(UTC)) - timedelta(hours=TONIGHT_HOURS)
        return [
            s.id
            for s in self.v2.sessions.values()
            if s.user_id == user_id and s.filters.get("source") == "app" and s.started_at >= since
        ]

    async def tonight_session(self, user_id: uuid.UUID, now: datetime | None = None) -> uuid.UUID | None:
        ids = self._tonight(user_id, now)
        return ids[-1] if ids else None

    async def clear_tonight(self, user_id: uuid.UUID, dna_of: Any, now: datetime | None = None) -> int:
        tonight = set(self._tonight(user_id, now))
        before = len(self.v2.swipes)
        self.v2.swipes = [s for s in self.v2.swipes if not (s["user_id"] == user_id and s["session_id"] in tonight)]
        liked = [s["movie_id"] for s in self.v2.swipes if s["user_id"] == user_id and s["action"] in ("like", "love")]
        vectors = [v for v in (dna_of(int(m)) for m in liked) if v is not None]
        self.v2.profiles.pop(user_id, None)
        if vectors:
            self.v2.profiles[user_id] = ProfileRecord(np.mean(np.asarray(vectors), axis=0), len(vectors), None)
        return before - len(self.v2.swipes)

    async def reset_taste(self, user_id: uuid.UUID) -> None:
        self.v2.profiles.pop(user_id, None)
        self.seen[user_id] = dict.fromkeys(self.seen.get(user_id, {}))  # marks stay (excluded), ratings go


@dataclass
class FakeOmdb:
    """OMDb answers by IMDb id (missing = not found); counts calls."""

    answers: dict[str, OmdbAnswer] = field(default_factory=dict)
    enabled: bool = True
    calls: list[str] = field(default_factory=list)

    async def rating(self, imdb_id: str) -> OmdbAnswer:
        self.calls.append(imdb_id)
        return self.answers.get(imdb_id, OmdbAnswer(None, None, "not_found"))


@dataclass
class FakeTrailers:
    """oEmbed answers by key (default embeddable); ``error`` raises."""

    answers: dict[str, bool | None] = field(default_factory=dict)
    error: Exception | None = None
    calls: list[str] = field(default_factory=list)

    async def embeddable(self, key: str) -> bool | None:
        self.calls.append(key)
        if self.error is not None:
            raise self.error
        return self.answers.get(key, True)
