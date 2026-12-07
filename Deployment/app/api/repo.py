"""Storage of the public /api layer (Postgres): movie details and providers, OMDb ratings, shares and the
signed-in user's settings, saved movies, matches and seen answers.

Users, profiles, sessions and swipes are the ``/v2`` tables and go through :class:`app.v2.db.repository.SqlRepository`;
this module only adds the app tables of migration 0002. Tests use the in-memory fake in ``tests/api``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol

import numpy as np
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.v2.db.models import (
    Match,
    MovieDetails,
    MovieProviders,
    OmdbRating,
    Profile,
    SavedMovie,
    SeenRating,
    Session,
    Share,
    Swipe,
    UserSettings,
)
from app.v2.recommend.session_math import POSITIVE_ACTIONS

APP_SESSION_SOURCE = "app"
TONIGHT_HOURS = 12
SETTINGS_FIELDS = ("email", "photo_url", "services", "theme", "trailer_autoplay", "trailer_sound", "guest_synced")


@dataclass(frozen=True)
class SavedRecord:
    """A saved movie."""

    movie_id: int
    source: str
    created_at: datetime


@dataclass(frozen=True)
class MatchRecord:
    """An accepted match."""

    id: uuid.UUID
    movie_id: int
    moods: list[str]
    feeling: str | None
    match_percent: int
    created_at: datetime


class AppRepository(Protocol):
    """What the /api layer stores."""

    async def details_version(self, statement_timeout_ms: int | None = None) -> str: ...

    async def details_index(self, statement_timeout_ms: int | None = None) -> list[dict[str, Any]]: ...

    async def movie_full(self, movie_id: int) -> dict[str, Any] | None: ...

    async def movie_by_slug(self, slug: str) -> int | None: ...

    async def set_trailer(self, movie_id: int, key: str | None, embeddable: bool | None) -> None: ...

    async def omdb_get(self, imdb_id: str) -> dict[str, Any] | None: ...

    async def omdb_put(self, imdb_id: str, rating: float | None, votes: int | None, status: str) -> None: ...

    async def create_share(self, token: str, movie_id: int, moods: list[str], match_percent: int) -> None: ...

    async def get_share(self, token: str) -> dict[str, Any] | None: ...

    async def get_settings(self, user_id: uuid.UUID) -> dict[str, Any] | None: ...

    async def put_settings(self, user_id: uuid.UUID, values: dict[str, Any]) -> dict[str, Any]: ...

    async def list_saved(self, user_id: uuid.UUID) -> list[SavedRecord]: ...

    async def add_saved(self, user_id: uuid.UUID, movie_id: int, source: str) -> SavedRecord: ...

    async def remove_saved(self, user_id: uuid.UUID, movie_id: int) -> bool: ...

    async def list_matches(self, user_id: uuid.UUID, limit: int = 50) -> list[MatchRecord]: ...

    async def add_match(
        self, user_id: uuid.UUID, movie_id: int, moods: list[str], feeling: str | None, match_percent: int
    ) -> MatchRecord: ...

    async def put_seen(self, user_id: uuid.UUID, movie_id: int, rating: str | None) -> None: ...

    async def seen_ratings(self, user_id: uuid.UUID) -> list[tuple[int, str | None]]: ...

    async def excluded_movies(self, user_id: uuid.UUID) -> set[int]: ...

    async def tonight_session(self, user_id: uuid.UUID, now: datetime | None = None) -> uuid.UUID | None: ...

    async def clear_tonight(self, user_id: uuid.UUID, dna_of: Any, now: datetime | None = None) -> int: ...

    async def reset_taste(self, user_id: uuid.UUID) -> None: ...


async def _statement_timeout(session: AsyncSession, ms: int | None) -> None:
    """``SET LOCAL statement_timeout`` for the session's transaction (None: keep the engine's limit)."""
    if ms is not None:
        await session.execute(text(f"SET LOCAL statement_timeout = {int(ms)}"))


def _saved(row: SavedMovie) -> SavedRecord:
    return SavedRecord(int(row.movie_id), str(row.source), row.created_at)


def _match(row: Match) -> MatchRecord:
    return MatchRecord(row.id, int(row.movie_id), list(row.moods), row.feeling, int(row.match_percent), row.created_at)


def _settings(row: UserSettings) -> dict[str, Any]:
    return {k: getattr(row, k) for k in SETTINGS_FIELDS} | {"services": list(row.services or [])}


class SqlAppRepository:
    """:class:`AppRepository` on Postgres."""

    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self._sm = sessionmaker

    # ------------------------------------------------------------------ details
    async def details_version(self, statement_timeout_ms: int | None = None) -> str:
        """Changes whenever details or providers change (reload check)."""
        async with self._sm() as s:
            await _statement_timeout(s, statement_timeout_ms)
            details = await s.scalar(select(func.max(MovieDetails.updated_at)))
            providers = await s.scalar(select(func.max(MovieProviders.refreshed_at)))
            n = await s.scalar(select(func.count()).select_from(MovieDetails))
        return f"{details}|{providers}|{n}"

    async def details_index(self, statement_timeout_ms: int | None = None) -> list[dict[str, Any]]:
        """Card facts of every movie (cast trimmed to 4, keywords to 12) with its US providers.

        ``statement_timeout_ms`` replaces the per-request limit of the engine for this read only (the startup load
        reads every row, which a cold Cloud SQL can take longer than a request may).
        """
        stmt = select(
            MovieDetails.movie_id,
            MovieDetails.slug,
            MovieDetails.intro,
            (MovieDetails.overview != "").label("has_overview"),
            MovieDetails.certification,
            MovieDetails.poster_path,
            MovieDetails.backdrop_path,
            MovieDetails.adult,
            MovieDetails.trailer_key,
            MovieDetails.trailer_embeddable,
            MovieDetails.trailer_start_seconds,
            MovieDetails.cast_members,
            MovieDetails.keywords,
            MovieDetails.tmdb_rating,
            MovieDetails.imdb_id,
            MovieProviders.providers,
        ).outerjoin(
            MovieProviders, (MovieProviders.movie_id == MovieDetails.movie_id) & (MovieProviders.region == "US")
        )
        async with self._sm() as s:
            await _statement_timeout(s, statement_timeout_ms)
            rows = (await s.execute(stmt)).mappings().all()
        out = []
        for r in rows:
            row = dict(r)
            row["cast_members"] = list(row["cast_members"] or [])[:4]
            row["keywords"] = list(row["keywords"] or [])[:12]
            row["providers"] = dict(row["providers"] or {})
            out.append(row)
        return out

    async def movie_full(self, movie_id: int) -> dict[str, Any] | None:
        """Everything the details page needs that is not in the index."""
        async with self._sm() as s:
            row = await s.get(MovieDetails, int(movie_id))
        if row is None:
            return None
        return {
            "overview": row.overview,
            "tagline": None,
            "director": row.director,
            "writers": list(row.writers or []),
            "cast_members": list(row.cast_members or []),
            "us_release_date": row.us_release_date,
            "language": row.language,
            "keywords": list(row.keywords or []),
            "imdb_id": row.imdb_id,
        }

    async def movie_by_slug(self, slug: str) -> int | None:
        """Movie id of a slug (``rocky-1976``)."""
        async with self._sm() as s:
            return await s.scalar(select(MovieDetails.movie_id).where(MovieDetails.slug == slug).limit(1))

    async def set_trailer(self, movie_id: int, key: str | None, embeddable: bool | None) -> None:
        """Record a runtime trailer check (``updated_at`` stays, so the check does not make every instance reload)."""
        async with self._sm() as s, s.begin():
            await s.execute(
                update(MovieDetails)
                .where(MovieDetails.movie_id == int(movie_id))
                .values(trailer_key=key, trailer_embeddable=embeddable, trailer_checked_at=func.now())
            )

    async def omdb_get(self, imdb_id: str) -> dict[str, Any] | None:
        """Cached OMDb answer."""
        async with self._sm() as s:
            row = await s.get(OmdbRating, imdb_id)
        if row is None:
            return None
        return {
            "imdb_rating": row.imdb_rating,
            "imdb_votes": row.imdb_votes,
            "status": row.status,
            "fetched_at": row.fetched_at,
        }

    async def omdb_put(self, imdb_id: str, rating: float | None, votes: int | None, status: str) -> None:
        """Store an OMDb answer."""
        stmt = insert(OmdbRating).values(imdb_id=imdb_id, imdb_rating=rating, imdb_votes=votes, status=status)
        stmt = stmt.on_conflict_do_update(
            index_elements=[OmdbRating.imdb_id],
            set_={"imdb_rating": rating, "imdb_votes": votes, "status": status, "fetched_at": func.now()},
        )
        async with self._sm() as s, s.begin():
            await s.execute(stmt)

    # ------------------------------------------------------------------ shares
    async def create_share(self, token: str, movie_id: int, moods: list[str], match_percent: int) -> None:
        """Insert a share."""
        async with self._sm() as s, s.begin():
            s.add(Share(token=token, movie_id=movie_id, moods=moods, match_percent=match_percent))

    async def get_share(self, token: str) -> dict[str, Any] | None:
        """A share by token."""
        async with self._sm() as s:
            row = await s.get(Share, token)
        if row is None:
            return None
        return {"movie_id": int(row.movie_id), "moods": list(row.moods), "match_percent": int(row.match_percent)}

    # ------------------------------------------------------------------ accounts
    async def get_settings(self, user_id: uuid.UUID) -> dict[str, Any] | None:
        """Settings row or None."""
        async with self._sm() as s:
            row = await s.get(UserSettings, user_id)
        return _settings(row) if row is not None else None

    async def put_settings(self, user_id: uuid.UUID, values: dict[str, Any]) -> dict[str, Any]:
        """Insert or update the given fields; returns the full settings."""
        values = {k: v for k, v in values.items() if k in SETTINGS_FIELDS}
        stmt = (
            insert(UserSettings)
            .values(user_id=user_id, **values)
            .on_conflict_do_update(
                index_elements=[UserSettings.user_id],
                set_={**values, "updated_at": func.now()} if values else {"updated_at": func.now()},
            )
            .returning(UserSettings)
        )
        async with self._sm() as s, s.begin():
            row = (await s.execute(stmt)).scalar_one()
            return _settings(row)

    async def list_saved(self, user_id: uuid.UUID) -> list[SavedRecord]:
        """Saved movies, newest first."""
        stmt = select(SavedMovie).where(SavedMovie.user_id == user_id).order_by(SavedMovie.created_at.desc())
        async with self._sm() as s:
            return [_saved(r) for r in (await s.scalars(stmt)).all()]

    async def add_saved(self, user_id: uuid.UUID, movie_id: int, source: str) -> SavedRecord:
        """Save (idempotent; a manual save upgrades a super-like save)."""
        stmt = (
            insert(SavedMovie)
            .values(user_id=user_id, movie_id=movie_id, source=source)
            .on_conflict_do_update(
                index_elements=[SavedMovie.user_id, SavedMovie.movie_id],
                set_={"source": source} if source == "manual" else {"source": SavedMovie.source},
            )
            .returning(SavedMovie)
        )
        async with self._sm() as s, s.begin():
            return _saved((await s.execute(stmt)).scalar_one())

    async def remove_saved(self, user_id: uuid.UUID, movie_id: int) -> bool:
        """Unsave; False when it was not saved."""
        async with self._sm() as s, s.begin():
            result = await s.execute(
                delete(SavedMovie).where(SavedMovie.user_id == user_id, SavedMovie.movie_id == movie_id)
            )
            return bool(getattr(result, "rowcount", 0))

    async def list_matches(self, user_id: uuid.UUID, limit: int = 50) -> list[MatchRecord]:
        """Accepted matches, newest first."""
        stmt = select(Match).where(Match.user_id == user_id).order_by(Match.created_at.desc()).limit(limit)
        async with self._sm() as s:
            return [_match(r) for r in (await s.scalars(stmt)).all()]

    async def add_match(
        self, user_id: uuid.UUID, movie_id: int, moods: list[str], feeling: str | None, match_percent: int
    ) -> MatchRecord:
        """Record an accepted match; revealing tonight's match again updates it (one row per movie a night)."""
        async with self._sm() as s, s.begin():
            # every match timestamp comes from the database's clock: mixing it with the app's clock (an updated row
            # stamped by the app, a new row by the column default) can put the newer match second
            now: datetime = (await s.execute(select(func.now()))).scalar_one()
            same = (
                select(Match)
                .where(
                    Match.user_id == user_id,
                    Match.movie_id == movie_id,
                    Match.created_at >= now - timedelta(hours=TONIGHT_HOURS),
                )
                .order_by(Match.created_at.desc())
                .limit(1)
                .with_for_update()
            )
            row = await s.scalar(same)
            if row is not None:
                row.moods, row.feeling, row.match_percent, row.created_at = moods, feeling, match_percent, now
                await s.flush()
                return _match(row)
            row = Match(
                id=uuid.uuid4(),
                user_id=user_id,
                movie_id=movie_id,
                moods=moods,
                feeling=feeling,
                match_percent=match_percent,
                created_at=now,
            )
            s.add(row)
            await s.flush()
            await s.refresh(row)
            return _match(row)

    async def put_seen(self, user_id: uuid.UUID, movie_id: int, rating: str | None) -> None:
        """Record (or change) a seen answer."""
        stmt = insert(SeenRating).values(user_id=user_id, movie_id=movie_id, rating=rating)
        stmt = stmt.on_conflict_do_update(
            index_elements=[SeenRating.user_id, SeenRating.movie_id], set_={"rating": rating}
        )
        async with self._sm() as s, s.begin():
            await s.execute(stmt)

    async def seen_ratings(self, user_id: uuid.UUID) -> list[tuple[int, str | None]]:
        """Every seen answer."""
        stmt = select(SeenRating.movie_id, SeenRating.rating).where(SeenRating.user_id == user_id)
        async with self._sm() as s:
            return [(int(m), r) for m, r in (await s.execute(stmt)).all()]

    async def excluded_movies(self, user_id: uuid.UUID) -> set[int]:
        """Movies the user swiped, rated as seen or was matched with in any session (never suggested again)."""
        async with self._sm() as s:
            swiped = (await s.scalars(select(Swipe.movie_id).where(Swipe.user_id == user_id))).all()
            seen = (await s.scalars(select(SeenRating.movie_id).where(SeenRating.user_id == user_id))).all()
            matched = (await s.scalars(select(Match.movie_id).where(Match.user_id == user_id))).all()
        return {int(m) for m in [*swiped, *seen, *matched]}

    async def tonight_session(self, user_id: uuid.UUID, now: datetime | None = None) -> uuid.UUID | None:
        """The user's app session of tonight (started in the last 12 hours), if any."""
        since = (now or datetime.now().astimezone()) - timedelta(hours=TONIGHT_HOURS)
        stmt = (
            select(Session.id)
            .where(
                Session.user_id == user_id,
                Session.started_at >= since,
                Session.filters["source"].astext == APP_SESSION_SOURCE,
            )
            .order_by(Session.started_at.desc())
            .limit(1)
        )
        async with self._sm() as s:
            return await s.scalar(stmt)

    async def clear_tonight(self, user_id: uuid.UUID, dna_of: Any, now: datetime | None = None) -> int:
        """Delete tonight's app swipes and rebuild the profile from the remaining likes; returns swipes removed."""
        since = (now or datetime.now().astimezone()) - timedelta(hours=TONIGHT_HOURS)
        sessions = select(Session.id).where(
            Session.user_id == user_id,
            Session.started_at >= since,
            Session.filters["source"].astext == APP_SESSION_SOURCE,
        )
        async with self._sm() as s, s.begin():
            result = await s.execute(delete(Swipe).where(Swipe.user_id == user_id, Swipe.session_id.in_(sessions)))
            removed = int(getattr(result, "rowcount", 0) or 0)
            liked = (
                await s.scalars(
                    select(Swipe.movie_id).where(Swipe.user_id == user_id, Swipe.action.in_(POSITIVE_ACTIONS))
                )
            ).all()
            vectors = [v for v in (dna_of(int(m)) for m in liked) if v is not None]
            await s.execute(delete(Profile).where(Profile.user_id == user_id))
            if vectors:
                s.add(
                    Profile(
                        user_id=user_id, profile_dna=np.mean(np.asarray(vectors), axis=0).tolist(), n_likes=len(vectors)
                    )
                )
        return removed

    async def reset_taste(self, user_id: uuid.UUID) -> None:
        """Forget the long-term profile and the seen ratings; swipes and "seen it" marks stay, so they stay excluded."""
        async with self._sm() as s, s.begin():
            await s.execute(delete(Profile).where(Profile.user_id == user_id))
            await s.execute(update(SeenRating).where(SeenRating.user_id == user_id).values(rating=None))
