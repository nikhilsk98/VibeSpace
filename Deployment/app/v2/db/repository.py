"""Data access of API v2: the :class:`Repository` interface and its Postgres implementation.

Routes only talk to :class:`Repository` (plain records in, plain records out), so the offline tests run the whole API
against an in-memory fake (``tests/v2/fakes.py``) and the integration tests run it against Postgres + pgvector.
Every method is one transaction; :meth:`SqlRepository.record_swipe` writes the swipe and the profile update together.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.v2.db.models import (
    CatalogVersion,
    Movie,
    Profile,
    Room,
    RoomMember,
    RoomSwipe,
    Session,
    Swipe,
    User,
)
from app.v2.recommend.session_math import POSITIVE_ACTIONS, update_profile


# ---------------------------------------------------------------------------- records
@dataclass(frozen=True)
class UserRecord:
    """A user."""

    id: uuid.UUID
    firebase_uid: str
    display_name: str | None
    created_at: datetime


@dataclass(frozen=True)
class ProfileRecord:
    """Long-term profile (``dna`` is None before the first like)."""

    dna: np.ndarray | None
    n_likes: int
    updated_at: datetime | None = None


@dataclass(frozen=True)
class SessionRecord:
    """A solo session."""

    id: uuid.UUID
    user_id: uuid.UUID
    mood: str
    current_mood: str | None
    filters: dict[str, Any]
    started_at: datetime


@dataclass(frozen=True)
class SwipeRecord:
    """A swipe (solo or room)."""

    movie_id: int
    action: str
    created_at: datetime
    user_id: uuid.UUID | None = None
    id: int | None = None


@dataclass(frozen=True)
class SwipeResult:
    """Outcome of recording a swipe: ``inserted`` False means the movie was already swiped (``existing``)."""

    inserted: bool
    existing_action: str | None
    profile: ProfileRecord | None = None


@dataclass(frozen=True)
class RoomRecord:
    """A room."""

    id: uuid.UUID
    code: str
    created_by: uuid.UUID | None
    mood: str
    current_mood: str | None
    filters: dict[str, Any]
    status: str
    created_at: datetime


@dataclass(frozen=True)
class MemberRecord:
    """A room member."""

    user_id: uuid.UUID
    display_name: str | None
    joined_at: datetime


@dataclass(frozen=True)
class DeletedUser:
    """What ``delete_user`` removed (the caller also clears the matching Redis state)."""

    session_ids: list[uuid.UUID] = field(default_factory=list)
    room_codes: list[str] = field(default_factory=list)


class DuplicateRoomCodeError(Exception):
    """The generated room code is taken (the caller draws a new one)."""


class Repository(Protocol):
    """Everything the API v2 routes need from the database."""

    async def ping(self) -> None:
        """Raise when the database is unreachable."""
        ...

    async def upsert_user(self, firebase_uid: str, display_name: str | None) -> UserRecord:
        """The user with this Firebase uid, created on first sight; the display name is kept up to date."""
        ...

    async def get_profile(self, user_id: uuid.UUID) -> ProfileRecord:
        """Long-term profile (empty when the user never liked anything)."""
        ...

    async def create_session(
        self, user_id: uuid.UUID, mood: str, current_mood: str | None, filters: dict[str, Any]
    ) -> SessionRecord:
        """New solo session."""
        ...

    async def get_session(self, session_id: uuid.UUID) -> SessionRecord | None:
        """Session by id."""
        ...

    async def session_swipes(self, session_id: uuid.UUID) -> list[SwipeRecord]:
        """Swipes of a session in order."""
        ...

    async def record_swipe(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        movie_id: int,
        action: str,
        mood: str | None,
        movie_dna: np.ndarray | None,
    ) -> SwipeResult:
        """Store a swipe; a like / love also updates the long-term profile (same transaction)."""
        ...

    async def list_likes(
        self, user_id: uuid.UUID, limit: int, before_id: int | None
    ) -> tuple[list[SwipeRecord], int | None]:
        """Liked / loved swipes, newest first, and the cursor of the next page (None when done)."""
        ...

    async def user_stats(self, user_id: uuid.UUID) -> dict[str, int]:
        """Counts: sessions, swipes, likes, loves, skips, rooms."""
        ...

    async def delete_user(self, user_id: uuid.UUID) -> DeletedUser:
        """Delete the user and everything that belongs to them."""
        ...

    async def create_room(
        self, code: str, created_by: uuid.UUID, mood: str, current_mood: str | None, filters: dict[str, Any]
    ) -> RoomRecord:
        """New open room with the creator as its first member (raises DuplicateRoomCodeError)."""
        ...

    async def get_room(self, code: str) -> RoomRecord | None:
        """Room by code."""
        ...

    async def add_member(self, room_id: uuid.UUID, user_id: uuid.UUID) -> bool:
        """Add a member; False when already a member."""
        ...

    async def room_members(self, room_id: uuid.UUID) -> list[MemberRecord]:
        """Members in join order."""
        ...

    async def record_room_swipe(
        self, room_id: uuid.UUID, user_id: uuid.UUID, movie_id: int, action: str
    ) -> SwipeResult:
        """Store a room swipe (one per member and movie)."""
        ...

    async def room_swipes(self, room_id: uuid.UUID) -> list[SwipeRecord]:
        """All swipes in a room in order."""
        ...

    async def get_movie(self, movie_id: int) -> dict[str, Any] | None:
        """Full movie row (``dna`` as a list) or None."""
        ...

    async def knn_dna(
        self,
        vector: Sequence[float],
        k: int,
        *,
        languages: Sequence[str],
        max_runtime: float | None,
        exclude_genres: Sequence[str],
        exclude_ids: Sequence[int],
        min_votes: int,
    ) -> list[int]:
        """DNA nearest neighbours that pass the filters."""
        ...

    async def current_catalog_version(self) -> str | None:
        """Version marked current in ``catalog_versions``."""
        ...

    async def catalog_snapshot(self, dimensions: list[str]) -> tuple[str, pd.DataFrame]:
        """Current version and every movie (DNA expanded into one column per dimension)."""
        ...


# ---------------------------------------------------------------------------- Postgres implementation
def _vec(value: Any) -> np.ndarray | None:
    return None if value is None else np.asarray(value, dtype=np.float64)


def _user(row: User) -> UserRecord:
    return UserRecord(row.id, row.firebase_uid, row.display_name, row.created_at)


def _session(row: Session) -> SessionRecord:
    return SessionRecord(row.id, row.user_id, row.mood, row.current_mood, dict(row.filters or {}), row.started_at)


def _room(row: Room) -> RoomRecord:
    return RoomRecord(
        row.id,
        row.code,
        row.created_by,
        row.mood,
        row.current_mood,
        dict(row.filters or {}),
        row.status,
        row.created_at,
    )


class SqlRepository:
    """:class:`Repository` on Postgres + pgvector."""

    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession], knn_ef_search: int = 200) -> None:
        self._sm = sessionmaker
        self.knn_ef_search = knn_ef_search
        self.iterative_scan: bool | None = None  # pgvector >= 0.8, detected on first use

    async def ping(self) -> None:
        """``SELECT 1``."""
        async with self._sm() as s:
            await s.execute(text("SELECT 1"))

    async def upsert_user(self, firebase_uid: str, display_name: str | None) -> UserRecord:
        """The user's row: a read when it exists and is up to date, else insert / refresh the display name."""
        async with self._sm() as s:
            existing = await s.scalar(select(User).where(User.firebase_uid == firebase_uid))
            if existing is not None and (display_name is None or existing.display_name == display_name):
                return _user(existing)
        stmt = (
            insert(User)
            .values(id=uuid.uuid4(), firebase_uid=firebase_uid, display_name=display_name)
            .on_conflict_do_update(
                index_elements=[User.firebase_uid],
                set_={"display_name": func.coalesce(insert(User).excluded.display_name, User.display_name)},
            )
            .returning(User)
        )
        async with self._sm() as s, s.begin():
            row = (await s.execute(stmt)).scalar_one()
            return _user(row)

    async def get_profile(self, user_id: uuid.UUID) -> ProfileRecord:
        """Profile row or an empty profile."""
        async with self._sm() as s:
            row = await s.get(Profile, user_id)
            if row is None:
                return ProfileRecord(None, 0, None)
            return ProfileRecord(_vec(row.profile_dna), int(row.n_likes), row.updated_at)

    async def create_session(
        self, user_id: uuid.UUID, mood: str, current_mood: str | None, filters: dict[str, Any]
    ) -> SessionRecord:
        """Insert a session."""
        async with self._sm() as s, s.begin():
            row = Session(id=uuid.uuid4(), user_id=user_id, mood=mood, current_mood=current_mood, filters=filters)
            s.add(row)
            await s.flush()
            await s.refresh(row)
            return _session(row)

    async def get_session(self, session_id: uuid.UUID) -> SessionRecord | None:
        """Session by id."""
        async with self._sm() as s:
            row = await s.get(Session, session_id)
            return _session(row) if row else None

    async def session_swipes(self, session_id: uuid.UUID) -> list[SwipeRecord]:
        """Swipes of a session in insertion order."""
        stmt = select(Swipe).where(Swipe.session_id == session_id).order_by(Swipe.id)
        async with self._sm() as s:
            return [
                SwipeRecord(r.movie_id, r.action, r.created_at, r.user_id, r.id) for r in (await s.scalars(stmt)).all()
            ]

    async def record_swipe(
        self,
        user_id: uuid.UUID,
        session_id: uuid.UUID,
        movie_id: int,
        action: str,
        mood: str | None,
        movie_dna: np.ndarray | None,
    ) -> SwipeResult:
        """Insert the swipe (unique per session and movie) and update the profile on a like / love."""
        async with self._sm() as s, s.begin():
            inserted = (
                await s.execute(
                    insert(Swipe)
                    .values(user_id=user_id, session_id=session_id, movie_id=movie_id, action=action, mood=mood)
                    .on_conflict_do_nothing(constraint="uq_swipes_session_movie")
                    .returning(Swipe.id)
                )
            ).scalar_one_or_none()
            if inserted is None:
                existing = await s.scalar(
                    select(Swipe.action).where(Swipe.session_id == session_id, Swipe.movie_id == movie_id)
                )
                return SwipeResult(False, existing)
            if action not in POSITIVE_ACTIONS or movie_dna is None:
                return SwipeResult(True, None)
            await s.execute(
                insert(Profile).values(user_id=user_id, n_likes=0).on_conflict_do_nothing(index_elements=["user_id"])
            )
            profile = (
                await s.execute(select(Profile).where(Profile.user_id == user_id).with_for_update())
            ).scalar_one()
            new_dna, n = update_profile(_vec(profile.profile_dna), int(profile.n_likes), movie_dna)
            await s.execute(
                update(Profile)
                .where(Profile.user_id == user_id)
                .values(profile_dna=new_dna.tolist(), n_likes=n, updated_at=func.now())
            )
            return SwipeResult(True, None, ProfileRecord(new_dna, n, None))

    async def list_likes(
        self, user_id: uuid.UUID, limit: int, before_id: int | None
    ) -> tuple[list[SwipeRecord], int | None]:
        """Keyset pagination on the swipe id (newest first)."""
        stmt = (
            select(Swipe)
            .where(Swipe.user_id == user_id, Swipe.action.in_(sorted(POSITIVE_ACTIONS)))
            .order_by(Swipe.id.desc())
            .limit(limit + 1)
        )
        if before_id is not None:
            stmt = stmt.where(Swipe.id < before_id)
        async with self._sm() as s:
            rows = list((await s.scalars(stmt)).all())
        page = rows[:limit]
        cursor = page[-1].id if len(rows) > limit and page else None
        return [SwipeRecord(r.movie_id, r.action, r.created_at, r.user_id, r.id) for r in page], cursor

    async def user_stats(self, user_id: uuid.UUID) -> dict[str, int]:
        """Counts for ``GET /v2/me``."""
        async with self._sm() as s:
            sessions = await s.scalar(select(func.count()).select_from(Session).where(Session.user_id == user_id))
            by_action = dict(
                (
                    await s.execute(
                        select(Swipe.action, func.count()).where(Swipe.user_id == user_id).group_by(Swipe.action)
                    )
                ).all()
            )
            rooms = await s.scalar(select(func.count()).select_from(RoomMember).where(RoomMember.user_id == user_id))
        counts = {a: int(by_action.get(a, 0)) for a in ("like", "love", "skip")}
        return {
            "sessions": int(sessions or 0),
            "swipes": sum(counts.values()),
            "likes": counts["like"],
            "loves": counts["love"],
            "skips": counts["skip"],
            "rooms": int(rooms or 0),
        }

    async def delete_user(self, user_id: uuid.UUID) -> DeletedUser:
        """Delete the user row; foreign keys cascade to profile, sessions, swipes and room data."""
        async with self._sm() as s, s.begin():
            session_ids = list((await s.scalars(select(Session.id).where(Session.user_id == user_id))).all())
            codes = list(
                (
                    await s.scalars(
                        select(Room.code)
                        .join(RoomMember, RoomMember.room_id == Room.id)
                        .where(RoomMember.user_id == user_id)
                    )
                ).all()
            )
            await s.execute(delete(User).where(User.id == user_id))
        return DeletedUser(session_ids, codes)

    async def create_room(
        self, code: str, created_by: uuid.UUID, mood: str, current_mood: str | None, filters: dict[str, Any]
    ) -> RoomRecord:
        """Insert the room and its first member."""
        async with self._sm() as s, s.begin():
            room_id = (
                await s.execute(
                    insert(Room)
                    .values(
                        id=uuid.uuid4(),
                        code=code,
                        created_by=created_by,
                        mood=mood,
                        current_mood=current_mood,
                        filters=filters,
                    )
                    .on_conflict_do_nothing(index_elements=["code"])
                    .returning(Room.id)
                )
            ).scalar_one_or_none()
            if room_id is None:
                raise DuplicateRoomCodeError(code)
            s.add(RoomMember(room_id=room_id, user_id=created_by))
            await s.flush()
            row = await s.get(Room, room_id)
            assert row is not None  # noqa: S101 - inserted above in this transaction
            return _room(row)

    async def get_room(self, code: str) -> RoomRecord | None:
        """Room by code."""
        async with self._sm() as s:
            row = await s.scalar(select(Room).where(Room.code == code))
            return _room(row) if row else None

    async def add_member(self, room_id: uuid.UUID, user_id: uuid.UUID) -> bool:
        """Insert the membership unless it exists."""
        async with self._sm() as s, s.begin():
            added = (
                await s.execute(
                    insert(RoomMember)
                    .values(room_id=room_id, user_id=user_id)
                    .on_conflict_do_nothing()
                    .returning(RoomMember.user_id)
                )
            ).scalar_one_or_none()
            return added is not None

    async def room_members(self, room_id: uuid.UUID) -> list[MemberRecord]:
        """Members with their display names."""
        stmt = (
            select(RoomMember.user_id, User.display_name, RoomMember.joined_at)
            .join(User, User.id == RoomMember.user_id)
            .where(RoomMember.room_id == room_id)
            .order_by(RoomMember.joined_at, RoomMember.user_id)
        )
        async with self._sm() as s:
            return [MemberRecord(u, n, j) for u, n, j in (await s.execute(stmt)).all()]

    async def record_room_swipe(
        self, room_id: uuid.UUID, user_id: uuid.UUID, movie_id: int, action: str
    ) -> SwipeResult:
        """Insert unless this member already swiped the movie."""
        async with self._sm() as s, s.begin():
            inserted = (
                await s.execute(
                    insert(RoomSwipe)
                    .values(room_id=room_id, user_id=user_id, movie_id=movie_id, action=action)
                    .on_conflict_do_nothing(constraint="uq_room_swipes_member_movie")
                    .returning(RoomSwipe.id)
                )
            ).scalar_one_or_none()
            if inserted is not None:
                return SwipeResult(True, None)
            existing = await s.scalar(
                select(RoomSwipe.action).where(
                    RoomSwipe.room_id == room_id, RoomSwipe.user_id == user_id, RoomSwipe.movie_id == movie_id
                )
            )
            return SwipeResult(False, existing)

    async def room_swipes(self, room_id: uuid.UUID) -> list[SwipeRecord]:
        """Room swipes in order."""
        stmt = select(RoomSwipe).where(RoomSwipe.room_id == room_id).order_by(RoomSwipe.id)
        async with self._sm() as s:
            return [
                SwipeRecord(r.movie_id, r.action, r.created_at, r.user_id, r.id) for r in (await s.scalars(stmt)).all()
            ]

    async def get_movie(self, movie_id: int) -> dict[str, Any] | None:
        """Movie row as a dict."""
        async with self._sm() as s:
            row = await s.get(Movie, movie_id)
        if row is None:
            return None
        dna = _vec(row.dna)
        return {
            "movie_id": row.movie_id,
            "title": row.title,
            "year": row.year,
            "language": row.language,
            "genres": list(row.genres or []),
            "runtime": row.runtime,
            "popularity": row.popularity,
            "vote_average": row.vote_average,
            "vote_count": row.vote_count,
            "poster_path": row.poster_path,
            "trailer_key": row.trailer_key,
            "has_dna_labels": bool(row.has_dna_labels),
            "dna": None if dna is None else dna.tolist(),
            "dna_source": row.dna_source,
            "catalog_version": row.catalog_version,
        }

    @staticmethod
    async def _has_signal_columns(s: AsyncSession) -> bool:
        """True once ``movies`` has the D1 signal columns (a database not yet migrated to 0003 still works)."""
        stmt = text(
            "SELECT count(*) FROM information_schema.columns WHERE table_name = 'movies' "
            "AND column_name IN ('complexity_kw_score', 'mindbend_flag')"
        )
        return int(await s.scalar(stmt) or 0) == 2

    async def _supports_iterative_scan(self, s: AsyncSession) -> bool:
        if self.iterative_scan is None:
            version = await s.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
            parts = [int(p) for p in str(version or "0").split(".")[:2] if p.isdigit()]
            self.iterative_scan = tuple(parts) >= (0, 8)
        return self.iterative_scan

    async def knn_dna(
        self,
        vector: Sequence[float],
        k: int,
        *,
        languages: Sequence[str],
        max_runtime: float | None,
        exclude_genres: Sequence[str],
        exclude_ids: Sequence[int],
        min_votes: int,
    ) -> list[int]:
        """HNSW search ordered by L2 distance, filters in the WHERE clause."""
        stmt = select(Movie.movie_id).where(Movie.dna.is_not(None), Movie.vote_count >= float(min_votes))
        if languages:
            stmt = stmt.where(Movie.language.in_(list(languages)))
        if max_runtime is not None:
            stmt = stmt.where(Movie.runtime <= float(max_runtime))
        if exclude_genres:
            stmt = stmt.where(~Movie.genres.overlap(list(exclude_genres)))
        if exclude_ids:
            stmt = stmt.where(Movie.movie_id.not_in([int(i) for i in exclude_ids]))
        stmt = stmt.order_by(Movie.dna.l2_distance(list(map(float, vector)))).limit(int(k))
        async with self._sm() as s, s.begin():
            # Transaction-local, like SET LOCAL, but both settings in one round trip
            settings = "SELECT set_config('hnsw.ef_search', :ef, true)"
            if await self._supports_iterative_scan(s):
                settings += ", set_config('hnsw.iterative_scan', 'relaxed_order', true)"
            await s.execute(text(settings), {"ef": str(int(self.knn_ef_search))})
            return [int(m) for m in (await s.scalars(stmt)).all()]

    async def current_catalog_version(self) -> str | None:
        """Version marked current."""
        async with self._sm() as s:
            return await s.scalar(select(CatalogVersion.version).where(CatalogVersion.is_current.is_(True)))

    async def catalog_snapshot(self, dimensions: list[str]) -> tuple[str, pd.DataFrame]:
        """Every movie, for the in-memory catalog."""
        cols = [
            Movie.movie_id,
            Movie.title,
            Movie.year,
            Movie.language,
            Movie.genres,
            Movie.runtime,
            Movie.popularity,
            Movie.vote_average,
            Movie.vote_count,
            Movie.poster_path,
            Movie.trailer_key,
            Movie.has_dna_labels,
            Movie.dna_source,
            Movie.dna,
        ]
        async with self._sm() as s:
            if await self._has_signal_columns(s):  # migration 0003 applied (contract D1)
                cols += [Movie.complexity_kw_score, Movie.mindbend_flag]
            version = await s.scalar(select(CatalogVersion.version).where(CatalogVersion.is_current.is_(True)))
            rows = (await s.execute(select(*cols).order_by(Movie.movie_id))).all()
        frame = pd.DataFrame(rows, columns=[c.key for c in cols])
        dna = np.full((len(frame), len(dimensions)), np.nan)
        for i, value in enumerate(frame["dna"] if len(frame) else []):
            if value is not None:
                dna[i] = np.asarray(value, dtype=np.float64)
        frame = frame.drop(columns=["dna"])
        for j, d in enumerate(dimensions):
            frame[d] = dna[:, j]
        return version or "none", frame
