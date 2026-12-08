"""Watch party: friends swipe on their own phones and the app picks the movie the whole group is happiest with.

Compact v1 on top of the solo ``/api`` service, so party cards are the solo cards (trailer, providers, match %):

* **State.** One Redis document per party (``<prefix>:party:<CODE>``, 24 h TTL), updated with optimistic
  transactions. Guests need no account: create and join return a random member token (only its SHA-256 is
  stored), sent back as ``X-Party-Token``. Party swipes never touch a signed-in user's profile or history.
* **Decks.** A member's deck is the solo deck of their own swipes with the query blended toward the rest of the
  group (``GROUP_BLEND``). Every third card is a movie another member liked that this member has not swiped yet
  (``liked_by`` names them), so the group converges on shared picks.
* **Winner.** Each member's match % for a candidate is the solo match % of that member's session, moved by their
  swipe on it (like +10, super like +15, pass -30). The group % is the "least misery" fairness score of
  ``app.v2.recommend.fairness``: ``mean - 0.5 * max(0, 50 - min)``. A movie everyone liked is an instant group
  match; the host can reveal the best group pick at any time. A pass is a veto: a movie somebody passed on only
  wins when every candidate was passed on by someone.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, Header, Path, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from app.api import schemas
from app.api.service import AppService, Context
from app.v2.errors import ApiError
from app.v2.recommend.fairness import fairness_score

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I: codes are read aloud
CODE_LENGTH = 6
MAX_MEMBERS = 8
TTL_SECONDS = 24 * 3600
GROUP_BLEND = 0.35  # share of the rest of the group in a member's query
INJECT_EVERY = 3  # every third card is one another member liked
FEEDBACK = {"like": 10.0, "superlike": 15.0, "pass": -30.0}  # match % points after the member's own swipe
RUNNER_UP_FLOOR = 60  # runners-up under this group % are not shown
RUNNERS_UP = 2
POSITIVE = ("like", "superlike")
Action = Literal["like", "pass", "superlike", "seen"]


# ---------------------------------------------------------------------------- state
@dataclass
class Member:
    """One person in a party."""

    id: str
    name: str
    token_hash: str
    joined_at: float
    liked: list[int] = field(default_factory=list)
    superliked: list[int] = field(default_factory=list)
    passed: list[int] = field(default_factory=list)
    seen: list[int] = field(default_factory=list)

    def action_on(self, movie_id: int) -> str | None:
        """This member's swipe on a movie, if any."""
        for action, ids in (("superlike", self.superliked), ("like", self.liked), ("pass", self.passed)):
            if movie_id in ids:
                return action
        return "seen" if movie_id in self.seen else None

    def swiped(self) -> set[int]:
        """Every movie this member swiped."""
        return {*self.liked, *self.superliked, *self.passed, *self.seen}


@dataclass
class Party:
    """The live party document."""

    code: str
    moods: list[str]
    feeling: str | None
    services: list[int]
    host: str
    created_at: float
    status: str = "open"  # open | matched
    members: dict[str, Member] = field(default_factory=dict)
    match: dict[str, Any] | None = None  # {"movie_id", "everyone_liked"} once matched
    runners_up: list[int] = field(default_factory=list)

    def to_json(self) -> str:
        """Compact JSON."""
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> Party:
        """Parse a stored document."""
        data = json.loads(raw)
        data["members"] = {k: Member(**m) for k, m in (data.get("members") or {}).items()}
        return cls(**data)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _clean_name(name: str) -> str:
    text = " ".join(name.split())
    if not text:
        raise ApiError(422, "validation_error", "a name is required")
    return text[:24]


# ---------------------------------------------------------------------------- schemas
class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PartyCreateIn(_In):
    """Start a party."""

    moods: list[schemas.MoodId] = Field(min_length=1, max_length=3, json_schema_extra={"uniqueItems": True})
    feeling: schemas.FeelingId | None = None
    services: list[schemas.ServiceId] = Field(default_factory=list, max_length=40)
    name: str = Field(min_length=1, max_length=40)


class PartyJoinIn(_In):
    """Join a party."""

    name: str = Field(min_length=1, max_length=40)


class PartyCardsIn(_In):
    """Ask for the next cards."""

    count: int = Field(default=10, ge=1, le=20)
    queued: list[schemas.MovieId] = Field(default_factory=list, max_length=60)


class PartySwipeIn(_In):
    """One swipe in a party."""

    movie_id: schemas.MovieId
    action: Action


class PartyMemberOut(BaseModel):
    """A member as everyone sees them."""

    id: str
    name: str
    swipes: int
    likes: int
    is_host: bool
    is_you: bool


class MemberPercentOut(BaseModel):
    """One member's match with the group pick."""

    id: str
    name: str
    percent: int = Field(ge=0, le=100)
    action: Action | None = None


class PartyMatchOut(BaseModel):
    """A group pick."""

    movie: schemas.CardOut
    group_percent: int = Field(ge=0, le=100)
    everyone_liked: bool
    members: list[MemberPercentOut]


class PartyStateOut(BaseModel):
    """The party as the caller sees it."""

    code: str
    moods: list[str]
    feeling: str | None = None
    status: Literal["open", "matched"]
    host_member_id: str
    you: str
    members: list[PartyMemberOut]
    match: PartyMatchOut | None = None
    runners_up: list[PartyMatchOut] = Field(default_factory=list)


class PartyJoinedOut(BaseModel):
    """Create or join: the member token (keep it; it is shown once) and the party."""

    code: str
    token: str
    member_id: str
    party: PartyStateOut


class PartyCardOut(schemas.CardOut):
    """A party card: a solo card plus who else in the party liked it."""

    liked_by: list[str] = Field(default_factory=list)


class PartyCardsOut(BaseModel):
    """The member's next cards."""

    cards: list[PartyCardOut]


class PartySwipeOut(BaseModel):
    """The party after the swipe."""

    party: PartyStateOut


# ---------------------------------------------------------------------------- service
class PartyService:
    """Party logic over the solo app service and its Redis store."""

    def __init__(self, app: AppService) -> None:
        self.app = app
        self.store = app.v2.store

    def _key(self, code: str) -> str:
        return f"{self.store.prefix}:party:{code}"

    async def _load(self, code: str) -> Party:
        raw = await self.store.redis.get(self._key(code.upper()))
        if not raw:
            raise ApiError(404, "not_found", "no party with this code (it may have ended)")
        return Party.from_json(raw)

    async def _update(self, code: str, fn: Any) -> Party:
        party = await self.store._update(self._key(code.upper()), Party.from_json, fn)  # noqa: SLF001 - same store
        if party is None:
            raise ApiError(404, "not_found", "no party with this code (it may have ended)")
        return party

    @staticmethod
    def _member(party: Party, token: str | None) -> Member:
        if not token:
            raise ApiError(401, "unauthorized", "join the party first")
        digest = _hash(token)
        for member in party.members.values():
            if secrets.compare_digest(member.token_hash, digest):
                return member
        raise ApiError(401, "unauthorized", "not a member of this party")

    def _new_member(self, name: str) -> tuple[Member, str]:
        token = secrets.token_urlsafe(24)
        member = Member(id=secrets.token_hex(6), name=_clean_name(name), token_hash=_hash(token), joined_at=time.time())
        return member, token

    # -------------------------------------------------------------- create / join
    async def create(self, body: PartyCreateIn) -> dict[str, Any]:
        member, token = self._new_member(body.name)
        moods: list[str] = [str(m) for m in dict.fromkeys(body.moods)]
        for _ in range(8):
            code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
            party = Party(
                code=code,
                moods=moods,
                feeling=body.feeling,
                services=list(body.services),
                host=member.id,
                created_at=time.time(),
                members={member.id: member},
            )
            if await self.store.redis.set(self._key(code), party.to_json(), ex=TTL_SECONDS, nx=True):
                break
        else:  # pragma: no cover - 32^6 codes
            raise ApiError(503, "unavailable", "could not allocate a party code; try again")
        return {"code": code, "token": token, "member_id": member.id, "party": await self.state(party, member)}

    async def join(self, code: str, body: PartyJoinIn) -> dict[str, Any]:
        member, token = self._new_member(body.name)

        def add(party: Party) -> None:
            if len(party.members) >= MAX_MEMBERS:
                raise ApiError(409, "party_full", f"a party holds at most {MAX_MEMBERS} people")
            party.members[member.id] = member

        party = await self._update(code, add)
        return {"code": party.code, "token": token, "member_id": member.id, "party": await self.state(party, member)}

    # -------------------------------------------------------------- per-member context
    def _session(self, party: Party, member: Member) -> schemas.SessionState:
        return schemas.SessionState.model_validate(
            {
                "moods": party.moods,
                "feeling": party.feeling,
                "services": party.services,
                "liked": member.liked,
                "superliked": member.superliked,
                "passed": member.passed,
                "seen": [{"id": m} for m in member.seen],
            }
        )

    async def _contexts(self, party: Party, k: int = 10) -> dict[str, Context]:
        return {mid: await self.app.context(self._session(party, m), None, k) for mid, m in party.members.items()}

    def _blend(self, ctx: Context, others: list[Context]) -> Context:
        if not others:
            return ctx
        group = np.mean([o.query.vector for o in others], axis=0)
        vector = (1.0 - GROUP_BLEND) * ctx.query.vector + GROUP_BLEND * group
        return replace(ctx, query=replace(ctx.query, vector=vector))

    # -------------------------------------------------------------- cards
    async def cards(self, code: str, token: str | None, body: PartyCardsIn) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)
        contexts = await self._contexts(party, body.count)
        others = [m for mid, m in party.members.items() if mid != member.id]
        ctx = self._blend(contexts[member.id], [contexts[m.id] for m in others if m.swiped()])
        blocked = member.swiped() | set(body.queued)

        liked_by: dict[int, list[str]] = {}
        strength: dict[int, float] = {}
        for other in others:
            for movie_id in [*other.superliked, *other.liked]:
                if other.name not in liked_by.setdefault(movie_id, []):
                    liked_by[movie_id].append(other.name)
                strength[movie_id] = strength.get(movie_id, 0.0) + (1.5 if movie_id in other.superliked else 1.0)
        shared = [m for m in sorted(strength, key=lambda m: (-strength[m], m)) if m not in blocked]
        shared = [m for m in shared if ctx.catalog.row(m) is not None]

        n_shared = min(len(shared), max(1, body.count // INJECT_EVERY)) if shared else 0
        picked = await self.app.deck(ctx, body.count - n_shared, blocked | set(shared[:n_shared]))
        deck_cards = [self.app.card(ctx, m, s) for m, s in picked]
        shared_cards = [self.app.card(ctx, m) for m in shared[:n_shared]]
        out: list[dict[str, Any]] = []
        for i in range(body.count):
            if shared_cards and (i % INJECT_EVERY == INJECT_EVERY - 1 or not deck_cards):
                out.append(shared_cards.pop(0))
            elif deck_cards:
                out.append(deck_cards.pop(0))
        for card in out:
            card["liked_by"] = list(liked_by.get(int(card["id"]), []))
        return {"cards": out}

    # -------------------------------------------------------------- swipe / reveal
    async def swipe(self, code: str, token: str | None, body: PartySwipeIn) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)

        def apply(p: Party) -> None:
            m = p.members[member.id]
            if body.movie_id in m.swiped():
                return  # a replay keeps the first answer
            {"like": m.liked, "superlike": m.superliked, "pass": m.passed, "seen": m.seen}[body.action].append(
                body.movie_id
            )

        party = await self._update(code, apply)
        if party.status == "open" and len(party.members) >= 2:
            ranked = await self._ranked(party)
            if ranked and ranked[0]["everyone_liked"]:
                party = await self._set_match(code, ranked)
        return {"party": await self.state(party, party.members[member.id])}

    async def reveal(self, code: str, token: str | None) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)
        if member.id != party.host:
            raise ApiError(403, "forbidden", "only the host can reveal the group pick")
        ranked = await self._ranked(party)
        if not ranked:
            raise ApiError(404, "no_candidates", "nobody has liked a movie yet")
        party = await self._set_match(code, ranked)
        return {"party": await self.state(party, party.members[member.id])}

    async def _set_match(self, code: str, ranked: list[dict[str, Any]]) -> Party:
        winner = ranked[0]
        runners = [r["movie_id"] for r in ranked[1:] if r["group_percent"] >= RUNNER_UP_FLOOR][:RUNNERS_UP]

        def mark(p: Party) -> None:
            p.status = "matched"
            p.match = {"movie_id": winner["movie_id"], "everyone_liked": winner["everyone_liked"]}
            p.runners_up = runners

        return await self._update(code, mark)

    # -------------------------------------------------------------- group scoring
    def _percents(self, party: Party, contexts: dict[str, Context], movie_id: int) -> list[tuple[Member, int]]:
        pct = self.app.settings.calibration.percent
        out = []
        for mid, m in party.members.items():
            base = float(pct(self.app.match_score(contexts[mid], movie_id)))
            action = m.action_on(movie_id)
            out.append((m, int(round(min(100.0, max(0.0, base + FEEDBACK.get(action or "", 0.0)))))))
        return out

    async def _ranked(self, party: Party) -> list[dict[str, Any]]:
        """Candidates (every liked movie nobody has seen), best group pick first."""
        contexts = await self._contexts(party)
        seen = {m for member in party.members.values() for m in member.seen}
        candidates: list[int] = []
        for member in party.members.values():
            for movie_id in [*member.superliked, *member.liked]:
                if movie_id not in candidates and movie_id not in seen:
                    candidates.append(movie_id)
        ranked = []
        for movie_id in candidates:
            if next(iter(contexts.values())).catalog.row(movie_id) is None:
                continue
            percents = self._percents(party, contexts, movie_id)
            group = fairness_score([p / 100.0 for _, p in percents]) * 100.0
            everyone = all(m.action_on(movie_id) in POSITIVE for m, _ in percents)
            vetoed = any(m.action_on(movie_id) == "pass" for m, _ in percents)
            ranked.append(
                {"movie_id": movie_id, "group_percent": int(round(group)), "everyone_liked": everyone, "vetoed": vetoed}
            )
        # everyone liked first, then movies nobody passed on (a pass is a veto), then the group %
        ranked.sort(key=lambda r: (not r["everyone_liked"], r["vetoed"], -r["group_percent"], r["movie_id"]))
        return ranked

    async def _match_out(
        self, party: Party, contexts: dict[str, Context], viewer: Member, movie_id: int
    ) -> dict[str, Any] | None:
        ctx = contexts[viewer.id]
        if ctx.catalog.row(movie_id) is None:
            return None
        percents = self._percents(party, contexts, movie_id)
        group = int(round(fairness_score([p / 100.0 for _, p in percents]) * 100.0))
        card = self.app.card(ctx, movie_id)
        card["match_percent"] = max(0, min(100, group))
        return {
            "movie": card,
            "group_percent": max(0, min(100, group)),
            "everyone_liked": all(m.action_on(movie_id) in POSITIVE for m, _ in percents),
            "members": [
                {"id": m.id, "name": m.name, "percent": p, "action": m.action_on(movie_id)} for m, p in percents
            ],
        }

    async def state(self, party: Party, viewer: Member) -> dict[str, Any]:
        """The party as ``viewer`` sees it."""
        match = None
        runners: list[dict[str, Any]] = []
        if party.status == "matched" and party.match:
            contexts = await self._contexts(party)
            match = await self._match_out(party, contexts, viewer, int(party.match["movie_id"]))
            for movie_id in party.runners_up:
                out = await self._match_out(party, contexts, viewer, movie_id)
                if out is not None:
                    runners.append(out)
        members = sorted(party.members.values(), key=lambda m: m.joined_at)
        return {
            "code": party.code,
            "moods": party.moods,
            "feeling": party.feeling,
            "status": "matched" if match else "open",
            "host_member_id": party.host,
            "you": viewer.id,
            "members": [
                {
                    "id": m.id,
                    "name": m.name,
                    "swipes": len(m.swiped()),
                    "likes": len(m.liked) + len(m.superliked),
                    "is_host": m.id == party.host,
                    "is_you": m.id == viewer.id,
                }
                for m in members
            ],
            "match": match,
            "runners_up": runners,
        }

    async def get(self, code: str, token: str | None) -> dict[str, Any]:
        party = await self._load(code)
        return await self.state(party, self._member(party, token))


# ---------------------------------------------------------------------------- routes
PartyCode = Annotated[str, Path(min_length=4, max_length=12, pattern=r"^[A-Za-z0-9]+$", description="Party code")]
PartyToken = Annotated[str | None, Header(alias="X-Party-Token", max_length=200)]


def _app(request: Request) -> AppService:
    """The running /api service (503 while starting), as ``app.api.routes.app_service``."""
    current: AppService | None = getattr(request.app.state, "api", None)
    if current is None or not current.started:
        raise ApiError(503, "unavailable", "the app API is starting or not enabled in this deployment")
    return current


PartyApi = Annotated[AppService, Depends(_app)]


def _member_rate_key(request: Request, x_party_token: PartyToken = None) -> None:
    """Rate-limit party calls per member token, not per IP: every phone behind the Vercel proxy shares an IP."""
    if x_party_token:
        request.state.rate_key = f"party:{_hash(x_party_token)[:16]}"


MEMBER = [Depends(_member_rate_key)]


def add_party_routes(router: APIRouter, limit: Any, poll_limit: Any, extra: dict[str, Any]) -> None:
    """Register ``/api/party`` on the app router."""

    @router.post(
        "/party",
        tags=["party"],
        response_model=PartyJoinedOut,
        status_code=status.HTTP_201_CREATED,
        summary="Start a watch party (you are its host)",
        **extra,
    )
    @limit
    async def party_create(request: Request, response: Response, api: PartyApi, body: PartyCreateIn) -> dict[str, Any]:
        return await PartyService(api).create(body)

    @router.post(
        "/party/{code}/join",
        tags=["party"],
        response_model=PartyJoinedOut,
        summary="Join a watch party with a name (no account needed)",
        **extra,
    )
    @limit
    async def party_join(
        request: Request, response: Response, api: PartyApi, code: PartyCode, body: PartyJoinIn
    ) -> dict[str, Any]:
        return await PartyService(api).join(code, body)

    @router.get(
        "/party/{code}",
        tags=["party"],
        response_model=PartyStateOut,
        dependencies=MEMBER,
        summary="The party now (poll it)",
        **extra,
    )
    @poll_limit
    async def party_get(
        request: Request, response: Response, api: PartyApi, code: PartyCode, x_party_token: PartyToken = None
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        return await PartyService(api).get(code, x_party_token)

    @router.post(
        "/party/{code}/cards",
        tags=["party"],
        response_model=PartyCardsOut,
        dependencies=MEMBER,
        summary="Your next party cards",
        **extra,
    )
    @limit
    async def party_cards(
        request: Request,
        response: Response,
        api: PartyApi,
        code: PartyCode,
        body: PartyCardsIn,
        x_party_token: PartyToken = None,
    ) -> dict[str, Any]:
        return await PartyService(api).cards(code, x_party_token, body)

    @router.post(
        "/party/{code}/swipes",
        tags=["party"],
        response_model=PartySwipeOut,
        dependencies=MEMBER,
        summary="Swipe in a party",
        **extra,
    )
    @limit
    async def party_swipe(
        request: Request,
        response: Response,
        api: PartyApi,
        code: PartyCode,
        body: PartySwipeIn,
        x_party_token: PartyToken = None,
    ) -> dict[str, Any]:
        return await PartyService(api).swipe(code, x_party_token, body)

    @router.post(
        "/party/{code}/reveal",
        tags=["party"],
        dependencies=MEMBER,
        response_model=PartySwipeOut,
        summary="Host only: reveal the best group pick now",
        **extra,
    )
    @limit
    async def party_reveal(
        request: Request, response: Response, api: PartyApi, code: PartyCode, x_party_token: PartyToken = None
    ) -> dict[str, Any]:
        return await PartyService(api).reveal(code, x_party_token)
