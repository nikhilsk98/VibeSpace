"""API v2 application logic (routes stay thin): sessions, swipes, profiles, rooms, movies, health.

:class:`V2Services` holds the runtime dependencies (repository, Redis store, token verifier, mood mapping, catalog
snapshot, recommendation pipeline). :func:`build_v2_services` wires the production ones from
:class:`~app.v2.config.V2Settings`; tests build it from fakes.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.events import user_hash
from app.exclusion import excluded_ids
from app.logging_utils import JsonLogger
from app.recommend import MoodMapping, UnknownMoodError, load_mood_mapping
from app.v2.auth import AuthUser, TokenVerifier
from app.v2.catalog import Catalog, empty_catalog
from app.v2.config import V2Settings
from app.v2.db.repository import DuplicateRoomCodeError, ProfileRecord, Repository, UserRecord
from app.v2.errors import ApiError, not_found
from app.v2.recommend.fairness import adjust_for_feedback, fairness_score, member_matches
from app.v2.recommend.interfaces import PluginUnavailableError, Query, Ranker, Retriever, UserState
from app.v2.recommend.pipeline import MoodTarget, Recommendation, RecommendationPipeline, mood_target
from app.v2.recommend.rankers import LightGBMRanker, ScoreRanker
from app.v2.recommend.retrievers import InMemoryDnaRetriever, PgVectorDnaRetriever, TwoTowerRetriever
from app.v2.recommend.session_math import POSITIVE_ACTIONS, history_weight, query_vector, replay, update_session
from app.v2.store import MemberState, RoomState, SessionState, SessionStore

LOGGER = logging.getLogger("vibespace.v2")
ROOM_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I: codes are read aloud


MAX_BIGINT = 2**63 - 1


def encode_page_token(swipe_id: int | None) -> str | None:
    """Opaque page token for a swipe id cursor."""
    if swipe_id is None:
        return None
    return base64.urlsafe_b64encode(f"s{swipe_id}".encode()).decode().rstrip("=")


def decode_page_token(token: str | None) -> int | None:
    """Swipe id cursor from a page token (422 when malformed)."""
    if not token:
        return None
    try:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode()
        digits = raw[1:]
        if not raw.startswith("s") or not (digits.isascii() and digits.isdigit()) or int(digits) > MAX_BIGINT:
            raise ValueError(raw)
        return int(digits)
    except (ValueError, UnicodeDecodeError, binascii.Error) as exc:
        raise ApiError(422, "validation_error", "invalid page_token") from exc


def parse_uuid(value: str, what: str) -> uuid.UUID:
    """UUID path parameter (404 when malformed, so ids cannot be probed)."""
    try:
        return uuid.UUID(str(value))
    except ValueError as exc:
        raise not_found(what) from exc


@dataclass
class V2Services:
    """Runtime dependencies of API v2."""

    settings: V2Settings
    repo: Repository
    store: SessionStore
    verifier: TokenVerifier
    mapping: MoodMapping
    dimensions: list[str]
    retrievers: list[tuple[Retriever, int]]
    ranker: Ranker
    plugins: dict[str, str] = field(default_factory=dict)
    versions: dict[str, str | None] = field(default_factory=dict)  # model versions for the swipe log (C2/C3)
    log: JsonLogger | None = None
    poster_base_url: str = "https://image.tmdb.org/t/p/w342"
    trailer_base_url: str = "https://www.youtube.com/watch?v="
    closers: list[Callable[[], Awaitable[Any]]] = field(default_factory=list)
    engine: Any = None
    # every movie a signed-in user swiped, rated or matched in any session (wired by the /api layer)
    exclusions: Callable[[uuid.UUID], Awaitable[set[int]]] | None = None
    started: bool = field(init=False, default=False)
    catalog: Catalog = field(init=False)
    pipeline: RecommendationPipeline = field(init=False)
    # -inf: the first check always runs (time.monotonic() starts near 0 on a freshly booted machine)
    _catalog_checked: float = field(init=False, default=float("-inf"))
    _catalog_lock: asyncio.Lock = field(init=False, default_factory=asyncio.Lock)

    def __post_init__(self) -> None:
        self.catalog = empty_catalog(self.dimensions)
        s = self.settings
        self.pipeline = RecommendationPipeline(
            lambda: self.catalog,
            self.retrievers,
            self.ranker,
            fallback_retriever=InMemoryDnaRetriever(lambda: self.catalog, s.min_vote_count),
            fallback_ranker=ScoreRanker(s.current_mood_penalty, s.quality_weight),
            mmr_lambda=s.mmr_lambda,
            explain_top=s.explain_top,
            min_votes=s.min_vote_count,
            current_mood_penalty=s.current_mood_penalty,
            poster_base_url=self.poster_base_url,
            trailer_base_url=self.trailer_base_url,
        )

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Load the catalog snapshot (the database must be migrated and loaded)."""
        await self.reload_catalog()
        self.started = True

    async def close(self) -> None:
        """Close connections."""
        for close in self.closers:
            await close()

    async def reload_catalog(self) -> None:
        """Replace the in-memory catalog with the current database catalog."""
        version, frame = await self.repo.catalog_snapshot(self.dimensions)
        self.catalog = Catalog(version=version, frame=frame, dimensions=self.dimensions)
        self._catalog_checked = time.monotonic()
        LOGGER.info("catalog %s loaded: %d movies, %d with DNA", version, len(self.catalog), self.catalog.n_with_dna)

    async def fresh_catalog(self) -> Catalog:
        """The catalog, reloaded when ``catalog_versions`` names a newer version (checked every few minutes)."""
        if time.monotonic() - self._catalog_checked >= self.settings.catalog_refresh_seconds:
            async with self._catalog_lock:
                if time.monotonic() - self._catalog_checked >= self.settings.catalog_refresh_seconds:
                    self._catalog_checked = time.monotonic()
                    try:
                        current = await self.repo.current_catalog_version()
                        if current and current != self.catalog.version:
                            await self.reload_catalog()
                    except Exception as exc:  # noqa: BLE001 - keep serving the snapshot we have
                        LOGGER.warning("catalog version check failed: %s", exc)
        return self.catalog

    # ------------------------------------------------------------------ helpers
    def _emit(self, message: str, **fields: Any) -> None:
        if self.log is not None:
            self.log.emit("INFO", message, **fields)

    def _swipe_fields(self, rec: Recommendation) -> dict[str, Any]:
        """Retriever / ranker / model versions on every swipe line (monitoring and the quality check read them)."""
        return {
            "retriever": ",".join(rec.retrievers),
            "retriever_version": self.versions.get("two_tower") or "none",
            "ranker": rec.ranker,
            "ranker_version": self.versions.get("ranker") or "none",
            "model_version": self.versions.get("catalog_dna") or "none",
            "catalog_version": rec.catalog_version,
        }

    def _k(self, k: int | None) -> int:
        return max(1, min(int(k or self.settings.default_k), self.settings.max_k))

    def _mood(self, mood: str, current_mood: str | None) -> MoodTarget:
        try:
            return mood_target(self.mapping, mood, current_mood, self.dimensions)
        except UnknownMoodError as exc:
            raise ApiError(422, "unknown_mood", str(exc)) from exc

    def _limits(self, current_mood: str | None) -> dict[str, dict[str, float]]:
        now = self.mapping.current(current_mood) if current_mood else None
        return dict(now.limits) if now else {}

    def _dna_dict(self, vector: Any) -> dict[str, float]:
        return {d: round(float(v), 4) for d, v in zip(self.dimensions, vector, strict=True)}

    def _query(
        self,
        *,
        vector: list[float],
        profile: ProfileRecord,
        target: list[float],
        weights: list[float],
        current_mood: str | None,
        filters: dict[str, Any],
        liked: list[int],
        loved: list[int],
        skipped: list[int],
        seen: list[int],
        k: int,
        group_vector: np.ndarray | None = None,
        stored: set[int] | None = None,
    ) -> Query:
        limits = self._limits(current_mood)
        if group_vector is not None:
            q = query_vector(group_vector, None, 0, limits, self.dimensions)
        else:
            q = query_vector(
                np.asarray(vector),
                profile.dna,
                profile.n_likes,
                limits,
                self.dimensions,
                self.settings.rates.history_prior,
            )
        state = UserState(
            liked_ids=list(liked),
            loved_ids=list(loved),
            skipped_ids=list(skipped),
            session_dna=np.asarray(vector, dtype=np.float64),
            # a new user has no profile yet: the mood target stands in (it is what their session starts from)
            profile_dna=profile.dna if profile.dna is not None else np.asarray(target, dtype=np.float64),
            target_dna=np.asarray(target, dtype=np.float64),
            target_weights=np.asarray(weights, dtype=np.float64),
            languages=list(filters.get("languages") or []),
            max_runtime=filters.get("max_runtime"),
            exclude_genres=list(filters.get("exclude_genres") or []),
        )
        return Query(
            state=state,
            vector=q,
            weights=np.asarray(weights, dtype=np.float64),
            limits=limits,
            seen=excluded_ids(liked=liked, superliked=loved, passed=skipped, seen=seen, stored=stored or ()),
            k=k,
        )

    def _meta(self, rec: Recommendation) -> dict[str, Any]:
        return {
            "retrievers": rec.retrievers,
            "ranker": rec.ranker,
            "catalog_version": rec.catalog_version,
            "candidates": rec.n_candidates,
            "after_filters": rec.n_after_filters,
            "fallbacks": rec.fallbacks,
            "timings_ms": rec.timings_ms,
        }

    def _poster(self, path: Any) -> str | None:
        return f"{self.poster_base_url}{path}" if isinstance(path, str) and path else None

    def _trailer(self, key: Any) -> str | None:
        return f"{self.trailer_base_url}{key}" if isinstance(key, str) and key else None

    async def _movie_dna(self, movie_id: int) -> np.ndarray | None:
        """DNA of a swiped movie (404 when the movie is not in the catalog)."""
        catalog = await self.fresh_catalog()
        if catalog.row(movie_id) is not None:
            return catalog.dna_of(movie_id)
        movie = await self.repo.get_movie(movie_id)
        if movie is None:
            raise not_found("movie")
        return np.asarray(movie["dna"], dtype=np.float64) if movie.get("dna") is not None else None

    # ------------------------------------------------------------------ accounts
    def check_sign_in(self, user: AuthUser) -> None:
        """Custom-token sign-ins are for automated tests only: their uid must carry a test prefix (403 otherwise)."""
        if user.sign_in_provider == "custom" and not user.uid.startswith(tuple(self.settings.test_uid_prefixes)):
            raise ApiError(403, "forbidden", "custom-token sign-in is limited to test accounts")

    async def account(self, user: AuthUser) -> UserRecord:
        """The ``users`` row of a verified caller (created on first call)."""
        return await self.repo.upsert_user(user.uid, user.name)

    async def me(self, user: UserRecord) -> dict[str, Any]:
        """Profile and counts."""
        profile = await self.repo.get_profile(user.id)
        stats = await self.repo.user_stats(user.id)
        return {
            "user_id": str(user.id),
            "display_name": user.display_name,
            "created_at": user.created_at,
            "profile": {
                "dna": self._dna_dict(profile.dna) if profile.dna is not None else None,
                "n_likes": profile.n_likes,
                "history_weight": round(history_weight(profile.n_likes, self.settings.rates.history_prior), 4),
                "updated_at": profile.updated_at,
            },
            "stats": stats,
        }

    async def likes(self, user: UserRecord, page_size: int, page_token: str | None) -> dict[str, Any]:
        """One page of liked / loved movies with card fields."""
        before = decode_page_token(page_token)
        rows, cursor = await self.repo.list_likes(user.id, page_size, before)
        catalog = await self.fresh_catalog()
        items = []
        for r in rows:
            row = catalog.row(r.movie_id)
            movie = catalog.record(row) if row is not None else (await self.repo.get_movie(r.movie_id)) or {}
            items.append(
                {
                    "movie_id": r.movie_id,
                    "action": r.action,
                    "liked_at": r.created_at,
                    "title": movie.get("title"),
                    "year": movie.get("year"),
                    "genres": movie.get("genres") or [],
                    "poster_url": self._poster(movie.get("poster_path")),
                }
            )
        return {"items": items, "next_page_token": encode_page_token(cursor)}

    async def delete_me(self, user: UserRecord) -> None:
        """Delete the user's data in Postgres and their live state in Redis."""
        deleted = await self.repo.delete_user(user.id)
        await self.store.delete_sessions([str(s) for s in deleted.session_ids])
        await self.store.remove_member(deleted.room_codes, str(user.id))
        self._emit(
            "user deleted", event="user_deleted", sessions=len(deleted.session_ids), rooms=len(deleted.room_codes)
        )

    # ------------------------------------------------------------------ solo sessions
    async def start_session(
        self, user: UserRecord, mood: str, current_mood: str | None, filters: dict[str, Any], k: int | None
    ) -> dict[str, Any]:
        """Create a session (Postgres + Redis) and return its first cards."""
        target = self._mood(mood, current_mood)
        record = await self.repo.create_session(user.id, target.mood, target.current_mood, filters)
        state = SessionState(
            session_id=str(record.id),
            user_id=str(user.id),
            mood=target.mood,
            current_mood=target.current_mood,
            filters=filters,
            target=target.target.tolist(),
            weights=target.weights.tolist(),
            vector=target.target.tolist(),
        )
        await self.store.put_session(state)
        rec = await self._session_cards(state, await self.repo.get_profile(user.id), self._k(k))
        self._emit(
            "session started",
            event="session_start",
            mood=target.mood,
            current_mood=target.current_mood,
            filters=filters,
            cards=len(rec.cards),
            timings_ms=rec.timings_ms,
        )
        return {
            "session_id": state.session_id,
            "mood": target.mood,
            "current_mood": target.current_mood,
            "filters": filters,
            "target_dna": self._dna_dict(target.target),
            "started_at": record.started_at,
            "cards": rec.cards,
            "meta": self._meta(rec),
        }

    async def _session_cards(self, state: SessionState, profile: ProfileRecord, k: int) -> Recommendation:
        await self.fresh_catalog()
        query = self._query(
            vector=state.vector,
            profile=profile,
            target=state.target,
            weights=state.weights,
            current_mood=state.current_mood,
            filters=state.filters,
            liked=state.liked,
            loved=state.loved,
            skipped=state.skipped,
            seen=state.seen,
            k=k,
            stored=await self._stored_exclusions(state.user_id),
        )
        return await self.pipeline.recommend(query)

    async def _stored_exclusions(self, user_id: str | None) -> set[int]:
        """Movies from the user's earlier sessions (empty without the /api layer or a user)."""
        if self.exclusions is None or not user_id:
            return set()
        return await self.exclusions(uuid.UUID(str(user_id)))

    async def load_session(self, user: UserRecord, session_id: str) -> SessionState:
        """Live session state, rebuilt from Postgres when the Redis key expired (404 for other users)."""
        sid = parse_uuid(session_id, "session")
        state = await self.store.get_session(str(sid))
        if state is not None:
            if state.user_id != str(user.id):
                raise not_found("session")
            return state
        record = await self.repo.get_session(sid)
        if record is None or record.user_id != user.id:
            raise not_found("session")
        target = self._mood(record.mood, record.current_mood)
        state = SessionState(
            session_id=str(record.id),
            user_id=str(user.id),
            mood=target.mood,
            current_mood=target.current_mood,
            filters=record.filters,
            target=target.target.tolist(),
            weights=target.weights.tolist(),
            vector=target.target.tolist(),
        )
        catalog = await self.fresh_catalog()
        for swipe in await self.repo.session_swipes(sid):
            dna = catalog.dna_of(swipe.movie_id)
            vector = update_session(np.asarray(state.vector), dna, swipe.action) if dna is not None else state.vector
            state.apply(swipe.movie_id, swipe.action, list(np.asarray(vector, dtype=float)))
        await self.store.put_session(state)
        return state

    async def cards(self, user: UserRecord, session_id: str, k: int | None) -> dict[str, Any]:
        """Next cards of a session."""
        state = await self.load_session(user, session_id)
        rec = await self._session_cards(state, await self.repo.get_profile(user.id), self._k(k))
        return {"session_id": state.session_id, "cards": rec.cards, "meta": self._meta(rec)}

    async def swipe(
        self, user: UserRecord, session_id: str, movie_id: int, action: str, k: int | None
    ) -> dict[str, Any]:
        """Record a swipe, update the session vector (and the profile on like / love), return the next cards."""
        state = await self.load_session(user, session_id)
        dna = await self._movie_dna(movie_id)
        result = await self.repo.record_swipe(user.id, uuid.UUID(state.session_id), movie_id, action, state.mood, dna)
        replayed = False
        if not result.inserted:
            if result.existing_action != action:
                raise ApiError(
                    409, "conflict", f"movie {movie_id} was already swiped '{result.existing_action}' in this session"
                )
            replayed = True
        else:

            def apply(st: SessionState) -> None:
                vec = (
                    update_session(np.asarray(st.vector), dna, action, self.settings.rates) if dna is not None else None
                )
                st.apply(movie_id, action, st.vector if vec is None else vec.tolist())

            updated = await self.store.update_session(state.session_id, apply)
            state = updated if updated is not None else await self.load_session(user, state.session_id)
        profile = result.profile or await self.repo.get_profile(user.id)
        rec = await self._session_cards(state, profile, self._k(k))
        self._emit(
            "swipe",
            event="swipe",
            kind="solo",
            session_id=state.session_id,
            user=user_hash(str(user.id)),
            movie_id=movie_id,
            action=action,
            liked=action in ("like", "love"),
            mood=state.mood,
            feeling=state.current_mood,
            position=len(state.seen),
            replayed=replayed,
            timings_ms=rec.timings_ms,
            **self._swipe_fields(rec),
        )
        return {
            "session_id": state.session_id,
            "swipe": {
                "movie_id": movie_id,
                "action": action,
                "replayed": replayed,
                "session_dna": self._dna_dict(state.vector),
                "profile_likes": profile.n_likes,
            },
            "cards": rec.cards,
            "meta": self._meta(rec),
        }

    # ------------------------------------------------------------------ rooms
    def _new_code(self) -> str:
        return "".join(secrets.choice(ROOM_ALPHABET) for _ in range(self.settings.room_code_length))

    @staticmethod
    def _norm_code(code: str) -> str:
        clean = "".join(ch for ch in str(code).upper() if ch.isalnum())
        if not 4 <= len(clean) <= 12:
            raise not_found("room")
        return clean

    async def load_room(self, code: str) -> RoomState:
        """Live room state, rebuilt from Postgres when the Redis key expired."""
        code = self._norm_code(code)
        state = await self.store.get_room(code)
        if state is not None:
            return state
        room = await self.repo.get_room(code)
        if room is None:
            raise not_found("room")
        target = self._mood(room.mood, room.current_mood)
        state = RoomState(
            code=room.code,
            room_id=str(room.id),
            mood=target.mood,
            current_mood=target.current_mood,
            filters=room.filters,
            target=target.target.tolist(),
            weights=target.weights.tolist(),
            status=room.status,
        )
        for m in await self.repo.room_members(room.id):
            state.members[str(m.user_id)] = MemberState(str(m.user_id), m.display_name, target.target.tolist())
        catalog = await self.fresh_catalog()
        for swipe in await self.repo.room_swipes(room.id):
            member = state.members.get(str(swipe.user_id))
            if member is None:
                continue
            dna = catalog.dna_of(swipe.movie_id)
            vec = update_session(np.asarray(member.vector), dna, swipe.action) if dna is not None else None
            member.apply(swipe.movie_id, swipe.action, member.vector if vec is None else vec.tolist())
        await self.store.put_room(state)
        return state

    def _members_out(self, room: RoomState, user: UserRecord) -> list[dict[str, Any]]:
        return [
            {
                "member": i + 1,
                "display_name": m.display_name,
                "is_you": uid == str(user.id),
                "swipes": len(m.seen),
            }
            for i, (uid, m) in enumerate(room.members.items())
        ]

    async def _room_cards(self, room: RoomState, member: MemberState, k: int) -> Recommendation:
        await self.fresh_catalog()
        group = np.mean([np.asarray(m.vector) for m in room.members.values()], axis=0)
        query = self._query(
            vector=member.vector,
            profile=ProfileRecord(group, len(room.members)),
            target=room.target,
            weights=room.weights,
            current_mood=room.current_mood,
            filters=room.filters,
            liked=member.liked,
            loved=member.loved,
            skipped=member.skipped,
            seen=member.seen,
            k=k,
            group_vector=group,
        )
        return await self.pipeline.recommend(query)

    def _room_out(self, room: RoomState, user: UserRecord, rec: Recommendation) -> dict[str, Any]:
        return {
            "code": room.code,
            "mood": room.mood,
            "current_mood": room.current_mood,
            "filters": room.filters,
            "status": room.status,
            "members": self._members_out(room, user),
            "cards": rec.cards,
            "meta": self._meta(rec),
        }

    async def create_room(
        self, user: UserRecord, mood: str, current_mood: str | None, filters: dict[str, Any], k: int | None
    ) -> dict[str, Any]:
        """Open a room with the caller as its first member."""
        target = self._mood(mood, current_mood)
        for _ in range(8):
            try:
                room = await self.repo.create_room(self._new_code(), user.id, target.mood, target.current_mood, filters)
                break
            except DuplicateRoomCodeError:
                continue
        else:  # pragma: no cover - 32^6 codes make eight collisions in a row practically impossible
            raise ApiError(503, "unavailable", "could not allocate a room code; try again")
        state = RoomState(
            code=room.code,
            room_id=str(room.id),
            mood=target.mood,
            current_mood=target.current_mood,
            filters=filters,
            target=target.target.tolist(),
            weights=target.weights.tolist(),
            status=room.status,
            members={str(user.id): MemberState(str(user.id), user.display_name, target.target.tolist())},
        )
        await self.store.put_room(state)
        rec = await self._room_cards(state, state.members[str(user.id)], self._k(k))
        self._emit("room created", event="room_create", mood=target.mood, current_mood=target.current_mood)
        return self._room_out(state, user, rec)

    async def join_room(self, user: UserRecord, code: str, k: int | None) -> dict[str, Any]:
        """Join (idempotent) and return the caller's cards."""
        room = await self.load_room(code)
        uid = str(user.id)
        if uid not in room.members:
            if room.status != "open":
                raise ApiError(409, "room_closed", "this room is closed")
            if len(room.members) >= self.settings.room_max_members:
                raise ApiError(409, "room_full", f"rooms hold at most {self.settings.room_max_members} members")
            await self.repo.add_member(uuid.UUID(room.room_id), user.id)

            def add(st: RoomState) -> None:
                st.members.setdefault(uid, MemberState(uid, user.display_name, list(st.target)))

            room = await self.store.update_room(room.code, add) or await self.load_room(room.code)
            self._emit("room joined", event="room_join", members=len(room.members))
        rec = await self._room_cards(room, room.members[uid], self._k(k))
        return self._room_out(room, user, rec)

    def _member(self, room: RoomState, user: UserRecord) -> MemberState:
        member = room.members.get(str(user.id))
        if member is None:
            raise ApiError(403, "forbidden", "join the room first (POST /v2/rooms/{code}/join)")
        return member

    async def room_swipe(
        self, user: UserRecord, code: str, movie_id: int, action: str, k: int | None
    ) -> dict[str, Any]:
        """Record a member's swipe and return their next cards (room swipes do not change long-term profiles)."""
        room = await self.load_room(code)
        self._member(room, user)
        dna = await self._movie_dna(movie_id)
        result = await self.repo.record_room_swipe(uuid.UUID(room.room_id), user.id, movie_id, action)
        replayed = False
        if not result.inserted:
            if result.existing_action != action:
                raise ApiError(409, "conflict", f"movie {movie_id} was already swiped '{result.existing_action}' here")
            replayed = True
        else:
            uid = str(user.id)

            def apply(st: RoomState) -> None:
                m = st.members[uid]
                vec = (
                    update_session(np.asarray(m.vector), dna, action, self.settings.rates) if dna is not None else None
                )
                m.apply(movie_id, action, m.vector if vec is None else vec.tolist())

            room = await self.store.update_room(room.code, apply) or await self.load_room(room.code)
        member = self._member(room, user)
        rec = await self._room_cards(room, member, self._k(k))
        self._emit(
            "swipe",
            event="swipe",
            kind="room",
            session_id=room.room_id,
            room_id=room.room_id,
            user=user_hash(str(user.id)),
            movie_id=movie_id,
            action=action,
            liked=action in ("like", "love"),
            mood=room.mood,
            feeling=room.current_mood,
            position=len(member.seen),
            replayed=replayed,
            **self._swipe_fields(rec),
        )
        out = self._room_out(room, user, rec)
        out["swipe"] = {
            "movie_id": movie_id,
            "action": action,
            "replayed": replayed,
            "session_dna": self._dna_dict(member.vector),
            "profile_likes": 0,
        }
        return out

    async def room_results(self, user: UserRecord, code: str) -> dict[str, Any]:
        """Movies ranked by the group fairness score, with every member's match."""
        room = await self.load_room(code)
        self._member(room, user)
        catalog = await self.fresh_catalog()
        members = list(room.members.items())
        weights = np.asarray(room.weights)
        limits = self._limits(room.current_mood)
        queries = np.vstack([query_vector(np.asarray(m.vector), None, 0, limits, self.dimensions) for _, m in members])
        candidates: list[int] = []
        for _, m in members:
            for movie_id in m.loved + m.liked:
                if movie_id not in candidates:
                    candidates.append(movie_id)
        group_pick = await self._room_cards(room, members[0][1], self.settings.room_results_k)
        for card in group_pick.cards:
            if card["movie_id"] not in candidates:
                candidates.append(card["movie_id"])
        f = self.settings
        results = []
        for movie_id in candidates:
            row = catalog.row(movie_id)
            if row is None or not catalog.has_dna[row]:
                continue
            raw = member_matches(catalog.dna[row], queries, weights)
            actions = [m.action_on(movie_id) for _, m in members]
            matches = [adjust_for_feedback(float(x), a, f.room_feedback) for x, a in zip(raw, actions, strict=True)]
            movie = catalog.record(row)
            results.append(
                {
                    "movie_id": movie_id,
                    "title": movie["title"],
                    "year": movie.get("year"),
                    "poster_url": self._poster(movie.get("poster_path")),
                    "fairness_score": round(fairness_score(matches, f.fairness_penalty, f.fairness_floor), 4),
                    "mean_match": round(float(np.mean(matches)), 4),
                    "min_match": round(float(np.min(matches)), 4),
                    "everyone_liked": all(a in POSITIVE_ACTIONS for a in actions),
                    "members": [
                        {
                            "member": i + 1,
                            "display_name": m.display_name,
                            "is_you": uid == str(user.id),
                            "match": round(x, 4),
                            "action": a,
                        }
                        for i, ((uid, m), x, a) in enumerate(zip(members, matches, actions, strict=True))
                    ],
                }
            )
        results.sort(key=lambda r: (-r["everyone_liked"], -r["fairness_score"], r["movie_id"]))
        return {
            "code": room.code,
            "status": room.status,
            "members": self._members_out(room, user),
            "results": results[: f.room_results_k],
            "match_found": any(r["everyone_liked"] for r in results),
        }

    # ------------------------------------------------------------------ movies and health
    def moods(self) -> dict[str, Any]:
        """Target moods and current moods (same shape as v1 ``GET /moods``)."""
        m = self.mapping
        return {
            "version": m.version,
            "moods": [
                {
                    "id": mood.id,
                    "name": mood.name,
                    "emoji": mood.emoji,
                    "description": mood.description,
                    "examples": [str(e.get("title")) for e in mood.examples],
                    "top_dimensions": mood.top_dimensions(),
                }
                for mood in m.moods.values()
            ],
            "current_moods": [{"id": c.id, "name": c.name, "limits": c.limits} for c in m.current_moods.values()],
        }

    async def movie(self, movie_id: int) -> dict[str, Any]:
        """One movie with its DNA (404 when unknown)."""
        movie = await self.repo.get_movie(movie_id)
        if movie is None:
            raise not_found("movie")
        dna = movie.get("dna")
        return {
            **{k: v for k, v in movie.items() if k not in ("dna", "poster_path", "trailer_key")},
            "poster_url": self._poster(movie.get("poster_path")),
            "trailer_url": self._trailer(movie.get("trailer_key")),
            "dna": self._dna_dict(dna) if dna is not None else None,
        }

    async def health(self) -> dict[str, Any]:
        """Database and Redis round trips (2 s timeout each) plus catalog and plugin facts."""

        async def check(fn: Callable[[], Awaitable[None]]) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                await asyncio.wait_for(fn(), timeout=2.0)
                return {"status": "ok", "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                return {"status": "error", "error": type(exc).__name__}

        database, redis = await asyncio.gather(check(self.repo.ping), check(self.store.ping))
        ok = database["status"] == "ok" and redis["status"] == "ok"
        return {
            "status": "ok" if ok else "degraded",
            "environment": self.settings.environment,
            "database": database,
            "redis": redis,
            "catalog_version": self.catalog.version,
            "catalog_size": len(self.catalog),
            "recommendable": self.catalog.n_with_dna,
            "retriever": self.pipeline.retriever_names,
            "ranker": self.ranker.name,
            "plugins": self.plugins,
        }


def build_plugins(settings: V2Settings, repo: Repository) -> tuple[list[tuple[Retriever, int]], Ranker, dict[str, str]]:
    """Retrievers and ranker from the ``RETRIEVER`` / ``RANKER`` flags, falling back to the DNA plugins."""
    plugins: dict[str, str] = {}
    retrievers: list[tuple[Retriever, int]] = [
        (PgVectorDnaRetriever(lambda: repo, settings.min_vote_count), settings.dna_knn_k)
    ]
    plugins["dna_knn"] = "on"
    if settings.retriever == "two_tower":
        try:
            retrievers.insert(0, (TwoTowerRetriever.load(settings.two_tower_bundle_dir), settings.two_tower_k))
            plugins["two_tower"] = "on"
        except PluginUnavailableError as exc:
            LOGGER.warning("RETRIEVER=two_tower unavailable, using DNA-KNN only: %s", exc)
            plugins["two_tower"] = f"fallback: {exc}"
    ranker: Ranker = ScoreRanker(settings.current_mood_penalty, settings.quality_weight)
    plugins["ranker"] = "score"
    if settings.ranker == "lightgbm":
        try:
            ranker = LightGBMRanker.load(settings.ranker_bundle_dir)
            plugins["ranker"] = "lightgbm"
        except PluginUnavailableError as exc:
            LOGGER.warning("RANKER=lightgbm unavailable, using the score ranker: %s", exc)
            plugins["ranker"] = f"score (fallback: {exc})"
    return retrievers, ranker, plugins


def build_v2_services(
    settings: V2Settings,
    mood_mapping_file: Any,
    dimensions: list[str],
    *,
    log: JsonLogger | None = None,
    poster_base_url: str = "https://image.tmdb.org/t/p/w342",
    trailer_base_url: str = "https://www.youtube.com/watch?v=",
) -> V2Services:  # pragma: no cover - wiring of real clients, exercised by the integration tests and staging
    """Production wiring: Postgres engine, Redis client, Firebase verifier, plugins."""
    from redis.asyncio import Redis

    from app.v2.auth import FirebaseVerifier
    from app.v2.db.engine import make_engine, make_sessionmaker
    from app.v2.db.repository import SqlRepository

    if not settings.database_url:
        raise ValueError("DATABASE_URL is not set")
    engine = make_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_seconds,
        statement_timeout_ms=settings.db_statement_timeout_ms,
    )
    repo = SqlRepository(make_sessionmaker(engine), knn_ef_search=settings.knn_ef_search)
    redis = Redis.from_url(
        settings.redis_url or "redis://localhost:6379/0",
        decode_responses=True,
        socket_timeout=2.0,
        socket_connect_timeout=2.0,
        health_check_interval=30,
    )
    retrievers, ranker, plugins = build_plugins(settings, repo)
    services = V2Services(
        settings=settings,
        repo=repo,
        store=SessionStore(redis, settings.session_ttl_seconds),
        verifier=FirebaseVerifier(settings.firebase_project_id, settings.auth_emulator_host),
        mapping=load_mood_mapping(mood_mapping_file, dimensions),
        dimensions=list(dimensions),
        retrievers=retrievers,
        ranker=ranker,
        plugins=plugins,
        log=log,
        poster_base_url=poster_base_url,
        trailer_base_url=trailer_base_url,
    )
    services.closers = [redis.aclose, engine.dispose]
    services.engine = engine
    return services


__all__ = ["V2Services", "build_plugins", "build_v2_services", "replay"]
