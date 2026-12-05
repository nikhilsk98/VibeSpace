"""In-memory fakes of the API v2 dependencies: repository, token verifier, retrievers and rankers.

``MemoryRepository`` follows the same contract as ``SqlRepository`` (the integration tests run both against the
same expectations), so the routes and the service logic are tested offline.
"""

from __future__ import annotations

import itertools
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.v2.auth import AuthUser
from app.v2.catalog import Catalog
from app.v2.db.repository import (
    DeletedUser,
    DuplicateRoomCodeError,
    MemberRecord,
    ProfileRecord,
    RoomRecord,
    SessionRecord,
    SwipeRecord,
    SwipeResult,
    UserRecord,
)
from app.v2.errors import ApiError
from app.v2.recommend.interfaces import Query
from app.v2.recommend.session_math import POSITIVE_ACTIONS, update_profile

CARD_COLUMNS = [
    "movie_id",
    "title",
    "year",
    "language",
    "genres",
    "runtime",
    "popularity",
    "vote_average",
    "vote_count",
    "poster_path",
    "trailer_key",
    "has_dna_labels",
    "dna_source",
]


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@dataclass
class MemoryRepository:
    """:class:`~app.v2.db.repository.Repository` in memory."""

    movies: pd.DataFrame
    dimensions: list[str]
    catalog_version: str = "fixture-1"
    fail_ping: bool = False
    users: dict[uuid.UUID, UserRecord] = field(default_factory=dict)
    profiles: dict[uuid.UUID, ProfileRecord] = field(default_factory=dict)
    sessions: dict[uuid.UUID, SessionRecord] = field(default_factory=dict)
    swipes: list[dict[str, Any]] = field(default_factory=list)
    rooms: dict[uuid.UUID, RoomRecord] = field(default_factory=dict)
    members: dict[uuid.UUID, list[MemberRecord]] = field(default_factory=dict)
    room_swipes_: list[dict[str, Any]] = field(default_factory=list)
    knn_calls: int = 0
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _clock: _Clock = field(default_factory=_Clock)

    # ------------------------------------------------------------------ helpers for tests
    def by_uid(self, firebase_uid: str) -> UserRecord | None:
        """User by Firebase uid."""
        return next((u for u in self.users.values() if u.firebase_uid == firebase_uid), None)

    # ------------------------------------------------------------------ Repository
    async def ping(self) -> None:
        """Fails on demand."""
        if self.fail_ping:
            raise ConnectionError("database down")

    async def upsert_user(self, firebase_uid: str, display_name: str | None) -> UserRecord:
        """Insert or refresh the display name."""
        user = self.by_uid(firebase_uid)
        if user is None:
            user = UserRecord(uuid.uuid4(), firebase_uid, display_name, self._clock())
        elif display_name is not None and display_name != user.display_name:
            user = UserRecord(user.id, firebase_uid, display_name, user.created_at)
        self.users[user.id] = user
        return user

    async def get_profile(self, user_id: uuid.UUID) -> ProfileRecord:
        """Profile or an empty one."""
        return self.profiles.get(user_id, ProfileRecord(None, 0, None))

    async def create_session(
        self, user_id: uuid.UUID, mood: str, current_mood: str | None, filters: dict[str, Any]
    ) -> SessionRecord:
        """Insert a session."""
        record = SessionRecord(uuid.uuid4(), user_id, mood, current_mood, dict(filters), self._clock())
        self.sessions[record.id] = record
        return record

    async def get_session(self, session_id: uuid.UUID) -> SessionRecord | None:
        """Session by id."""
        return self.sessions.get(session_id)

    async def session_swipes(self, session_id: uuid.UUID) -> list[SwipeRecord]:
        """Swipes of a session in order."""
        return [
            SwipeRecord(s["movie_id"], s["action"], s["created_at"], s["user_id"], s["id"])
            for s in self.swipes
            if s["session_id"] == session_id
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
        """Unique per (session, movie); likes / loves update the running-mean profile."""
        for s in self.swipes:
            if s["session_id"] == session_id and s["movie_id"] == movie_id:
                return SwipeResult(False, s["action"])
        self.swipes.append(
            {
                "id": next(self._ids),
                "user_id": user_id,
                "session_id": session_id,
                "movie_id": movie_id,
                "action": action,
                "mood": mood,
                "created_at": self._clock(),
            }
        )
        if action not in POSITIVE_ACTIONS or movie_dna is None:
            return SwipeResult(True, None)
        current = await self.get_profile(user_id)
        start = current.dna if current.dna is not None else np.zeros(len(self.dimensions))
        dna, n = update_profile(start, current.n_likes, movie_dna)
        profile = ProfileRecord(dna, n, self._clock())
        self.profiles[user_id] = profile
        return SwipeResult(True, None, profile)

    async def list_likes(
        self, user_id: uuid.UUID, limit: int, before_id: int | None
    ) -> tuple[list[SwipeRecord], int | None]:
        """Keyset pagination, newest first."""
        rows = sorted(
            (
                s
                for s in self.swipes
                if s["user_id"] == user_id
                and s["action"] in POSITIVE_ACTIONS
                and (before_id is None or s["id"] < before_id)
            ),
            key=lambda s: -s["id"],
        )
        page = rows[:limit]
        cursor = page[-1]["id"] if len(rows) > limit and page else None
        return [SwipeRecord(s["movie_id"], s["action"], s["created_at"], s["user_id"], s["id"]) for s in page], cursor

    async def user_stats(self, user_id: uuid.UUID) -> dict[str, int]:
        """Counts."""
        mine = [s for s in self.swipes if s["user_id"] == user_id]
        counts = {a: sum(1 for s in mine if s["action"] == a) for a in ("like", "love", "skip")}
        rooms = sum(1 for ms in self.members.values() if any(m.user_id == user_id for m in ms))
        return {
            "sessions": sum(1 for s in self.sessions.values() if s.user_id == user_id),
            "swipes": len(mine),
            "likes": counts["like"],
            "loves": counts["love"],
            "skips": counts["skip"],
            "rooms": rooms,
        }

    async def delete_user(self, user_id: uuid.UUID) -> DeletedUser:
        """Cascade like the foreign keys do."""
        session_ids = [s.id for s in self.sessions.values() if s.user_id == user_id]
        codes = [self.rooms[r].code for r, ms in self.members.items() if any(m.user_id == user_id for m in ms)]
        self.users.pop(user_id, None)
        self.profiles.pop(user_id, None)
        for sid in session_ids:
            self.sessions.pop(sid, None)
        self.swipes = [s for s in self.swipes if s["user_id"] != user_id]
        for room_id in list(self.members):
            self.members[room_id] = [m for m in self.members[room_id] if m.user_id != user_id]
        self.room_swipes_ = [s for s in self.room_swipes_ if s["user_id"] != user_id]
        return DeletedUser(session_ids, codes)

    async def create_room(
        self, code: str, created_by: uuid.UUID, mood: str, current_mood: str | None, filters: dict[str, Any]
    ) -> RoomRecord:
        """Insert the room and its first member."""
        if any(r.code == code for r in self.rooms.values()):
            raise DuplicateRoomCodeError(code)
        room = RoomRecord(uuid.uuid4(), code, created_by, mood, current_mood, dict(filters), "open", self._clock())
        self.rooms[room.id] = room
        user = self.users[created_by]
        self.members[room.id] = [MemberRecord(created_by, user.display_name, self._clock())]
        return room

    async def get_room(self, code: str) -> RoomRecord | None:
        """Room by code."""
        return next((r for r in self.rooms.values() if r.code == code), None)

    async def add_member(self, room_id: uuid.UUID, user_id: uuid.UUID) -> bool:
        """Insert the membership unless it exists."""
        members = self.members.setdefault(room_id, [])
        if any(m.user_id == user_id for m in members):
            return False
        members.append(MemberRecord(user_id, self.users[user_id].display_name, self._clock()))
        return True

    async def room_members(self, room_id: uuid.UUID) -> list[MemberRecord]:
        """Members in join order."""
        return list(self.members.get(room_id, []))

    async def record_room_swipe(
        self, room_id: uuid.UUID, user_id: uuid.UUID, movie_id: int, action: str
    ) -> SwipeResult:
        """Unique per (room, member, movie)."""
        for s in self.room_swipes_:
            if s["room_id"] == room_id and s["user_id"] == user_id and s["movie_id"] == movie_id:
                return SwipeResult(False, s["action"])
        self.room_swipes_.append(
            {
                "id": next(self._ids),
                "room_id": room_id,
                "user_id": user_id,
                "movie_id": movie_id,
                "action": action,
                "created_at": self._clock(),
            }
        )
        return SwipeResult(True, None)

    async def room_swipes(self, room_id: uuid.UUID) -> list[SwipeRecord]:
        """Room swipes in order."""
        return [
            SwipeRecord(s["movie_id"], s["action"], s["created_at"], s["user_id"], s["id"])
            for s in self.room_swipes_
            if s["room_id"] == room_id
        ]

    async def get_movie(self, movie_id: int) -> dict[str, Any] | None:
        """Movie as a dict (``dna`` as a list or None)."""
        rows = self.movies[self.movies["movie_id"] == movie_id]
        if rows.empty:
            return None
        r = rows.iloc[0]
        dna = r["dna"]
        out = {c: (None if not isinstance(r[c], list) and pd.isna(r[c]) else r[c]) for c in CARD_COLUMNS}
        out["genres"] = list(r["genres"])
        out["movie_id"] = int(r["movie_id"])
        out["has_dna_labels"] = bool(r["has_dna_labels"])
        out["dna"] = None if dna is None else [float(x) for x in dna]
        out["catalog_version"] = self.catalog_version
        return out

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
        """Exact L2 search with the same filters as the SQL query."""
        self.knn_calls += 1
        q = np.asarray(vector, dtype=np.float64)
        scored = []
        for r in self.movies.itertuples(index=False):
            if r.dna is None or (r.vote_count or 0) < min_votes or r.movie_id in set(exclude_ids):
                continue
            if languages and r.language not in languages:
                continue
            if max_runtime is not None and (r.runtime is None or r.runtime > max_runtime):
                continue
            if exclude_genres and set(r.genres) & set(exclude_genres):
                continue
            scored.append((float(np.linalg.norm(np.asarray(r.dna) - q)), int(r.movie_id)))
        return [m for _, m in sorted(scored)[:k]]

    async def current_catalog_version(self) -> str | None:
        """The loaded version."""
        return self.catalog_version

    async def catalog_snapshot(self, dimensions: list[str]) -> tuple[str, pd.DataFrame]:
        """Same frame layout as ``SqlRepository.catalog_snapshot``."""
        frame = self.movies[CARD_COLUMNS].copy()
        dna = np.array([d if d is not None else [np.nan] * len(dimensions) for d in self.movies["dna"]], dtype=float)
        for j, d in enumerate(dimensions):
            frame[d] = dna[:, j]
        return self.catalog_version, frame


CHALLENGE = {"WWW-Authenticate": 'Bearer realm="vibespace"'}


@dataclass
class FakeVerifier:
    """Tokens are ``<provider>:<uid>[:<name>]``; ``expired`` and anything malformed are rejected."""

    calls: int = 0

    async def verify(self, token: str) -> AuthUser:
        """Parse the fake token."""
        self.calls += 1
        if token == "expired":  # noqa: S105 - a fake token, not a password
            raise ApiError(401, "unauthenticated", "token expired or revoked", headers=CHALLENGE)
        parts = token.split(":")
        if len(parts) < 2 or parts[0] not in ("google.com", "custom", "password") or not parts[1]:
            raise ApiError(401, "unauthenticated", "invalid token", headers=CHALLENGE)
        name = parts[2] if len(parts) > 2 else None
        return AuthUser(uid=parts[1], name=name, sign_in_provider=parts[0])


def token(uid: str, name: str | None = None, provider: str = "google.com") -> dict[str, str]:
    """``Authorization`` header for a fake user."""
    return {"Authorization": f"Bearer {provider}:{uid}" + (f":{name}" if name else "")}


@dataclass
class FakeRetriever:
    """Returns fixed ids (or raises), records calls."""

    ids: list[int]
    name: str = "fake_retriever"
    error: Exception | None = None
    calls: list[Query] = field(default_factory=list)

    async def retrieve(self, query: Query, k: int) -> list[int]:
        """The configured ids."""
        self.calls.append(query)
        if self.error is not None:
            raise self.error
        return list(self.ids[:k])


@dataclass
class FakeRanker:
    """Scores rows by a fixed per-movie table (missing = 0), or raises."""

    scores: dict[int, float] = field(default_factory=dict)
    name: str = "fake_ranker"
    error: Exception | None = None

    def score(self, query: Query, rows: np.ndarray, catalog: Catalog) -> np.ndarray:
        """Configured scores."""
        if self.error is not None:
            raise self.error
        return np.array([self.scores.get(int(catalog.ids[r]), 0.0) for r in rows], dtype=float)
