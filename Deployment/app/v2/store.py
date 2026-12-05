"""Live session and room state in Redis (Upstash in the cloud, ``redis:7`` locally).

One JSON document per solo session (``vs:session:<id>``) and per room (``vs:room:<code>``), with a 24 h TTL that
every write refreshes. Updates use optimistic transactions (``WATCH`` / ``MULTI``), so two swipes arriving at the
same time never lose an update. Postgres stays the source of truth: when a key has expired the routes rebuild the
state from the stored swipes (``app.v2.recommend.session_math.replay``).
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import WatchError

PREFIX = "vs"
MAX_RETRIES = 25


@dataclass
class SessionState:
    """Live state of one solo session."""

    session_id: str
    user_id: str
    mood: str
    current_mood: str | None
    filters: dict[str, Any]
    target: list[float]
    weights: list[float]
    vector: list[float]
    liked: list[int] = field(default_factory=list)
    loved: list[int] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    seen: list[int] = field(default_factory=list)

    def to_json(self) -> str:
        """Compact JSON."""
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> SessionState:
        """Parse a stored document."""
        return cls(**json.loads(raw))

    def apply(self, movie_id: int, action: str, vector: list[float]) -> None:
        """Record a swipe and the new session vector."""
        self.vector = vector
        {"like": self.liked, "love": self.loved, "skip": self.skipped}[action].append(int(movie_id))
        if int(movie_id) not in self.seen:
            self.seen.append(int(movie_id))


@dataclass
class MemberState:
    """Live state of one room member."""

    user_id: str
    display_name: str | None
    vector: list[float]
    liked: list[int] = field(default_factory=list)
    loved: list[int] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    seen: list[int] = field(default_factory=list)

    def apply(self, movie_id: int, action: str, vector: list[float]) -> None:
        """Record a swipe and the new member vector."""
        self.vector = vector
        {"like": self.liked, "love": self.loved, "skip": self.skipped}[action].append(int(movie_id))
        if int(movie_id) not in self.seen:
            self.seen.append(int(movie_id))

    def action_on(self, movie_id: int) -> str | None:
        """This member's swipe on a movie (None when not swiped)."""
        for action, ids in (("love", self.loved), ("like", self.liked), ("skip", self.skipped)):
            if int(movie_id) in ids:
                return action
        return None


@dataclass
class RoomState:
    """Live state of one room."""

    code: str
    room_id: str
    mood: str
    current_mood: str | None
    filters: dict[str, Any]
    target: list[float]
    weights: list[float]
    status: str = "open"
    members: dict[str, MemberState] = field(default_factory=dict)

    def to_json(self) -> str:
        """Compact JSON."""
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> RoomState:
        """Parse a stored document."""
        data = json.loads(raw)
        data["members"] = {uid: MemberState(**m) for uid, m in (data.get("members") or {}).items()}
        return cls(**data)


class SessionStore:
    """Typed access to the Redis documents above."""

    def __init__(self, redis: Redis, ttl_seconds: int = 24 * 3600, prefix: str = PREFIX) -> None:
        self.redis = redis
        self.ttl = int(ttl_seconds)
        self.prefix = prefix

    def _session_key(self, session_id: str) -> str:
        return f"{self.prefix}:session:{session_id}"

    def _room_key(self, code: str) -> str:
        return f"{self.prefix}:room:{code}"

    async def ping(self) -> None:
        """Raise when Redis is unreachable."""
        await self.redis.ping()

    async def get_session(self, session_id: str) -> SessionState | None:
        """Session document or None (unknown or expired)."""
        raw = await self.redis.get(self._session_key(session_id))
        return SessionState.from_json(raw) if raw else None

    async def put_session(self, state: SessionState) -> None:
        """Write a session document (TTL refreshed)."""
        await self.redis.set(self._session_key(state.session_id), state.to_json(), ex=self.ttl)

    async def update_session(self, session_id: str, fn: Callable[[SessionState], None]) -> SessionState | None:
        """Apply ``fn`` to the stored session atomically; None when the key does not exist."""
        return await self._update(self._session_key(session_id), SessionState.from_json, fn)

    async def get_room(self, code: str) -> RoomState | None:
        """Room document or None."""
        raw = await self.redis.get(self._room_key(code))
        return RoomState.from_json(raw) if raw else None

    async def put_room(self, state: RoomState) -> None:
        """Write a room document (TTL refreshed)."""
        await self.redis.set(self._room_key(state.code), state.to_json(), ex=self.ttl)

    async def update_room(self, code: str, fn: Callable[[RoomState], None]) -> RoomState | None:
        """Apply ``fn`` to the stored room atomically; None when the key does not exist."""
        return await self._update(self._room_key(code), RoomState.from_json, fn)

    async def delete_sessions(self, session_ids: Iterable[str]) -> int:
        """Delete session documents (``DELETE /v2/me``)."""
        keys = [self._session_key(s) for s in session_ids]
        return int(await self.redis.delete(*keys)) if keys else 0

    async def remove_member(self, codes: Iterable[str], user_id: str) -> None:
        """Remove a user from the live state of the given rooms."""

        def drop(room: RoomState) -> None:
            room.members.pop(user_id, None)

        for code in codes:
            await self.update_room(code, drop)

    async def _update(self, key: str, parse: Callable[[Any], Any], fn: Callable[[Any], None]) -> Any:
        async with self.redis.pipeline(transaction=True) as pipe:
            for attempt in range(MAX_RETRIES):
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if raw is None:
                        await pipe.reset()
                        return None
                    state = parse(raw)
                    fn(state)
                    pipe.multi()
                    pipe.set(key, state.to_json(), ex=self.ttl)
                    await pipe.execute()
                    return state
                except WatchError:  # another writer got there first: back off a little (with jitter), retry
                    await asyncio.sleep(random.uniform(0.0, 0.002 * (attempt + 1)))  # noqa: S311 - jitter only
        raise RuntimeError(f"could not update {key}: too many concurrent writers")
