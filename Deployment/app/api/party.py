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
* **Different tastes.** "Something for everyone" bridge cards (the movies whose *lowest* member match is highest,
  from a pool around the group's average taste) are mixed into every deck: one card in four, one in three once the
  members' tastes are far apart (``taste_gap``). After everyone has swiped ``STUCK_SWIPES`` cards without a group
  match the host is offered the best compromise or a quick vote between the top three picks.
* **Logs.** Party swipes and matches are logged as ``event="party_swipe"`` / ``"party_match"`` (``kind="party"``),
  so they never mix into the solo swipe logs that recsys training and drift monitoring read.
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
# an explicit swipe outweighs the model: a like counts as at least 70%, a super like 80%, a pass at most 35%
LIKE_FLOOR = {"like": 70.0, "superlike": 80.0}
PASS_CAP = 35.0
RUNNER_UP_FLOOR = 60  # runners-up under this group % are not shown
RUNNERS_UP = 2
PERFECT_FLOOR = 50  # a pick where someone is under this %, or that someone passed on, is a compromise
BRIDGE_EVERY = 4  # one "something for everyone" card in four ...
BRIDGE_EVERY_FAR = 3  # ... one in three once the tastes are far apart
BRIDGE_POOL = 40  # candidates around the group's average taste that the bridge cards are chosen from
BRIDGE_CANDIDATES = 5  # bridge movies that also compete for the group pick
BRIDGE_CARD_FLOOR = 40  # a bridge card's lowest member match % (the label must be true)
BRIDGE_PICK_FLOOR = 50  # ... and a bridge movie's lowest member match % to compete for the group pick
GAP_MIN_SWIPES = 5  # members need this many swipes before their taste counts for the taste gap
GAP_FAR = 0.15  # weighted DNA distance between two members' tastes above which the tastes are "far"
STUCK_SWIPES = 15  # everyone swiped this many cards and still no group match: offer a compromise or a vote
VOTE_OPTIONS = 3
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
    order: list[int] = field(default_factory=list)  # swipe order (for undo)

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
    status: str = "open"  # open | matched | voting | closed
    members: dict[str, Member] = field(default_factory=dict)
    match: dict[str, Any] | None = None  # {"movie_id", "everyone_liked", "vote_winner"} once matched
    runners_up: list[int] = field(default_factory=list)
    vote_options: list[int] = field(default_factory=list)
    votes: dict[str, int] = field(default_factory=dict)  # member id -> movie id
    voters: list[str] = field(default_factory=list)  # active members when the vote started (all must vote)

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


def active_members(party: Party) -> dict[str, Member]:
    """Members who swiped at least once (someone who joined and left at once never blocks the group)."""
    active = {mid: m for mid, m in party.members.items() if m.swiped()}
    return active or dict(party.members)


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


class PartyVoteIn(_In):
    """A vote in a quick vote."""

    movie_id: schemas.MovieId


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
    perfect: bool = Field(description="False for a compromise: someone is under 50% or passed on it")
    vote_winner: bool = False
    members: list[MemberPercentOut]


class PartyVoteOut(BaseModel):
    """A quick vote in progress."""

    options: list[PartyMatchOut]
    votes_cast: int
    members_total: int
    your_vote: int | None = None


class PartyStateOut(BaseModel):
    """The party as the caller sees it."""

    code: str
    moods: list[str]
    feeling: str | None = None
    status: Literal["open", "matched", "voting", "closed"]
    host_member_id: str
    you: str
    members: list[PartyMemberOut]
    match: PartyMatchOut | None = None
    runners_up: list[PartyMatchOut] = Field(default_factory=list)
    taste_gap: Literal["close", "far"] | None = Field(
        default=None, description="How far apart the members' tastes are (null until two members swiped 5 cards)"
    )
    suggest_reveal: bool = Field(
        default=False, description="Everyone swiped 15+ cards without a group match: offer a compromise or a vote"
    )
    vote: PartyVoteOut | None = None


class PartyJoinedOut(BaseModel):
    """Create or join: the member token (keep it; it is shown once) and the party."""

    code: str
    token: str
    member_id: str
    party: PartyStateOut


class PartyCardOut(schemas.CardOut):
    """A party card: a solo card plus who else in the party liked it."""

    liked_by: list[str] = Field(default_factory=list)
    bridge: bool = Field(default=False, description="A 'something for everyone' pick for this group")


class PartyCardsOut(BaseModel):
    """The member's next cards."""

    cards: list[PartyCardOut]


class PartyUndoOut(BaseModel):
    """The swipe taken back and the party after it."""

    movie_id: int
    party: PartyStateOut


class PartyLeftOut(BaseModel):
    """You left the party."""

    left: bool
    members: int


class PartySwipeOut(BaseModel):
    """The party after the swipe."""

    party: PartyStateOut


def _tally(p: Party) -> None:
    """Close the vote: most votes wins, a tie goes to the better group pick (options are in ranking order)."""
    counts = {m: list(p.votes.values()).count(m) for m in p.vote_options}
    winner = max(p.vote_options, key=lambda m: (counts[m], -p.vote_options.index(m)))
    everyone = all(m.action_on(winner) in POSITIVE for m in active_members(p).values())
    p.status = "matched"
    p.match = {"movie_id": winner, "everyone_liked": everyone, "vote_winner": True}
    p.runners_up = [m for m in p.vote_options if m != winner][:RUNNERS_UP]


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
            if party.status == "closed":
                raise ApiError(409, "party_closed", "the host ended this party")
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

    # -------------------------------------------------------------- taste gap and bridge cards
    @staticmethod
    def _taste_gap(party: Party, contexts: dict[str, Context]) -> str | None:
        """``far`` when two members with enough swipes want clearly different movies, ``close`` otherwise."""
        ready = [contexts[mid] for mid, m in party.members.items() if len(m.swiped()) >= GAP_MIN_SWIPES]
        if len(ready) < 2:
            return None
        weights = np.asarray(ready[0].query.weights, dtype=np.float64)
        worst = max(
            float(np.abs(np.asarray(a.query.vector) - np.asarray(b.query.vector)) @ weights)
            for i, a in enumerate(ready)
            for b in ready[i + 1 :]
        )
        return "far" if worst > GAP_FAR else "close"

    async def _bridges(
        self, party: Party, contexts: dict[str, Context], blocked: set[int], n: int, floor: int | None = None
    ) -> list[int]:
        """Up to ``n`` movies whose lowest member match is highest ("something for everyone"), not in ``blocked``."""
        # a new joiner sees bridge cards at once: one member's swipes are enough to know where the group differs
        if n <= 0 or len(party.members) < 2 or not any(m.swiped() for m in party.members.values()):
            return []
        base = next(iter(contexts.values()))
        group = np.mean([c.query.vector for c in contexts.values()], axis=0)
        centre = replace(base, query=replace(base.query, vector=group))
        pool = await self.app.deck(centre, BRIDGE_POOL, blocked)
        scored = [
            (min(self.app.match_score(c, movie_id) for c in contexts.values()), movie_id)
            for movie_id, _ in pool
            if movie_id not in blocked
        ]
        scored.sort(key=lambda t: (-t[0], t[1]))
        pct = self.app.settings.calibration.percent
        least = BRIDGE_CARD_FLOOR if floor is None else floor
        return [movie_id for low, movie_id in scored if pct(low) >= least][:n]

    # -------------------------------------------------------------- cards
    async def cards(self, code: str, token: str | None, body: PartyCardsIn) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)
        self._open(party)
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
        shared = shared[:n_shared]

        far = self._taste_gap(party, contexts) == "far"
        every = BRIDGE_EVERY_FAR if far else BRIDGE_EVERY
        bridges = await self._bridges(party, contexts, blocked | set(shared), max(1, body.count // every))

        picked = await self.app.deck(ctx, body.count - len(shared) - len(bridges), blocked | set(shared) | set(bridges))
        deck_cards = [self.app.card(ctx, m, s) for m, s in picked]
        shared_cards = [self.app.card(ctx, m) for m in shared]
        bridge_cards = [self.app.card(ctx, m) for m in bridges]
        bridge_slot = 1 if far else every - 1
        out: list[dict[str, Any]] = []
        for i in range(body.count):
            if shared_cards and (i % INJECT_EVERY == INJECT_EVERY - 1 or not (deck_cards or bridge_cards)):
                out.append(shared_cards.pop(0))
            elif bridge_cards and (i % every == bridge_slot or not deck_cards):
                card = bridge_cards.pop(0)
                card["bridge"] = True
                out.append(card)
            elif deck_cards:
                out.append(deck_cards.pop(0))
        for card in out:
            card["liked_by"] = list(liked_by.get(int(card["id"]), []))
            card.setdefault("bridge", False)
        return {"cards": out}

    # -------------------------------------------------------------- swipe / reveal / vote / close
    @staticmethod
    def _open(party: Party) -> None:
        if party.status == "closed":
            raise ApiError(409, "party_closed", "the host ended this party")

    def _host(self, party: Party, member: Member, what: str) -> None:
        if member.id != party.host:
            raise ApiError(403, "forbidden", f"only the host can {what}")

    def _emit(self, message: str, party: Party, **fields: Any) -> None:
        self.app.v2._emit(  # noqa: SLF001 - same service family; party lines stay out of the solo swipe logs
            message, kind="party", party=_hash(party.code)[:12], members=len(party.members), **fields
        )

    async def swipe(self, code: str, token: str | None, body: PartySwipeIn) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)
        self._open(party)
        if (await self.app.v2.fresh_catalog()).row(body.movie_id) is None:
            raise ApiError(404, "not_found", "movie not found")
        replayed = body.movie_id in member.swiped()

        def apply(p: Party) -> None:
            m = p.members[member.id]
            if body.movie_id in m.swiped():
                return  # a replay keeps the first answer
            {"like": m.liked, "superlike": m.superliked, "pass": m.passed, "seen": m.seen}[body.action].append(
                body.movie_id
            )
            m.order.append(body.movie_id)

        party = await self._update(code, apply)
        self._emit(
            "party swipe",
            party,
            event="party_swipe",
            movie_id=body.movie_id,
            action=body.action,
            position=len(party.members[member.id].swiped()),
            replayed=replayed,
        )
        # an instant match: everyone (who swiped) liked the same movie; it also replaces an earlier compromise
        current = party.match or {}
        can_match = party.status == "open" or (
            party.status == "matched" and not current.get("everyone_liked") and not current.get("vote_winner")
        )  # a compromise is replaced by a unanimous like; the group's vote result is not
        active = list(active_members(party).values())
        common = set.intersection(*[{*m.liked, *m.superliked} for m in active]) if len(active) >= 2 else set()
        if can_match and common:
            ranked = await self._ranked(party, bridges=False)
            if ranked and ranked[0]["everyone_liked"] and ranked[0]["movie_id"] != current.get("movie_id"):
                party = await self._set_match(
                    code, ranked, how="everyone_liked", allowed=("open", "matched"), strict=False
                )
        return {"party": await self.state(party, party.members[member.id])}

    async def reveal(self, code: str, token: str | None) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)
        self._open(party)
        self._host(party, member, "reveal the group pick")
        if party.status == "voting":
            raise ApiError(409, "conflict", "a vote is running; finish it instead")
        ranked = await self._ranked(party)
        if not ranked:
            raise ApiError(404, "no_candidates", "nobody has liked a movie yet")
        party = await self._set_match(code, ranked, how="reveal", allowed=("open", "matched"))
        return {"party": await self.state(party, party.members[member.id])}

    async def vote_start(self, code: str, token: str | None) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)
        self._open(party)
        self._host(party, member, "start a vote")
        if party.status == "voting":
            raise ApiError(409, "conflict", "a vote is already running")
        ranked = await self._ranked(party)
        if not ranked:
            raise ApiError(404, "no_candidates", "nobody has liked a movie yet")
        options = [r["movie_id"] for r in ranked[:VOTE_OPTIONS]]

        def start(p: Party) -> None:
            if p.status not in ("open", "matched"):
                raise ApiError(409, "party_closed" if p.status == "closed" else "conflict", "cannot start a vote now")
            p.status = "voting"
            p.vote_options = options
            p.votes = {}
            p.voters = list(active_members(p))

        party = await self._update(code, start)
        self._emit("party vote", party, event="party_vote_start", options=len(options))
        return {"party": await self.state(party, party.members[member.id])}

    async def vote(self, code: str, token: str | None, body: PartyVoteIn) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)
        self._open(party)
        if party.status != "voting":
            raise ApiError(409, "conflict", "there is no vote right now")
        if body.movie_id not in party.vote_options:
            raise ApiError(422, "validation_error", "vote for one of the options")

        def cast(p: Party) -> None:
            if p.status != "voting" or body.movie_id not in p.vote_options:
                raise ApiError(409, "conflict", "this vote has ended or changed")
            p.votes[member.id] = body.movie_id
            if p.voters and member.id not in p.voters:
                p.voters.append(member.id)  # a late joiner who votes counts like everyone else (and in x of y)
            # the vote ends when everyone active at its start (and still here) has voted; late joiners may vote too
            voters = [v for v in (p.voters or list(p.members)) if v in p.members]
            if all(v in p.votes for v in voters):
                _tally(p)

        party = await self._update(code, cast)
        if party.status == "matched" and party.match:
            self._emit("party match", party, event="party_match", how="vote", movie_id=party.match["movie_id"])
        return {"party": await self.state(party, party.members[member.id])}

    async def vote_finish(self, code: str, token: str | None) -> dict[str, Any]:
        """Host only: end the vote now with the votes cast so far (someone left or stopped answering)."""
        party = await self._load(code)
        member = self._member(party, token)
        self._open(party)
        self._host(party, member, "finish the vote")

        def finish(p: Party) -> None:
            if p.status != "voting":
                raise ApiError(409, "conflict", "there is no vote right now")
            if not p.votes:
                raise ApiError(409, "conflict", "nobody has voted yet")
            _tally(p)

        party = await self._update(code, finish)
        if party.match:
            self._emit("party match", party, event="party_match", how="vote", movie_id=party.match["movie_id"])
        return {"party": await self.state(party, party.members[member.id])}

    async def leave(self, code: str, token: str | None) -> dict[str, Any]:
        """Leave the party (the host ends it instead)."""
        party = await self._load(code)
        member = self._member(party, token)
        if member.id == party.host:
            raise ApiError(409, "conflict", "the host ends the party instead")

        def drop(p: Party) -> None:
            p.members.pop(member.id, None)
            p.votes.pop(member.id, None)
            if p.status == "voting":
                voters = [v for v in (p.voters or list(p.members)) if v in p.members]
                if p.votes and all(v in p.votes for v in voters):
                    _tally(p)

        party = await self._update(code, drop)
        self._emit("party leave", party, event="party_leave")
        return {"left": True, "members": len(party.members)}

    async def undo(self, code: str, token: str | None) -> dict[str, Any]:
        """Take back your last swipe (not during a vote, and not the movie that is the group pick)."""
        party = await self._load(code)
        member = self._member(party, token)
        self._open(party)
        undone: dict[str, Any] = {}

        def back(p: Party) -> None:
            m = p.members[member.id]
            if p.status == "voting":
                raise ApiError(409, "conflict", "a vote is running")
            if not m.order:
                raise ApiError(409, "conflict", "nothing to undo")
            movie_id = m.order[-1]
            if p.match and int(p.match.get("movie_id", 0)) == movie_id:
                raise ApiError(409, "conflict", "this movie is the group pick")
            m.order.pop()
            for ids in (m.liked, m.superliked, m.passed, m.seen):
                if movie_id in ids:
                    ids.remove(movie_id)
            undone["movie_id"] = movie_id

        party = await self._update(code, back)
        self._emit("party undo", party, event="party_undo", movie_id=undone["movie_id"])
        return {"movie_id": undone["movie_id"], "party": await self.state(party, party.members[member.id])}

    async def close(self, code: str, token: str | None) -> dict[str, Any]:
        party = await self._load(code)
        member = self._member(party, token)
        self._host(party, member, "end the party")

        was_open = party.status != "closed"

        def shut(p: Party) -> None:
            p.status = "closed"

        party = await self._update(code, shut)
        if was_open:
            self._emit("party closed", party, event="party_close")
        return {"party": await self.state(party, party.members[member.id])}

    async def _set_match(
        self, code: str, ranked: list[dict[str, Any]], how: str, allowed: tuple[str, ...], strict: bool = True
    ) -> Party:
        """Set the group pick, only from the ``allowed`` statuses (re-checked inside the transaction)."""
        winner = ranked[0]
        runners = [r["movie_id"] for r in ranked[1:] if r["group_percent"] >= RUNNER_UP_FLOOR][:RUNNERS_UP]
        applied = False

        def mark(p: Party) -> None:
            nonlocal applied
            if p.status not in allowed:
                if strict:
                    raise ApiError(
                        409, "party_closed" if p.status == "closed" else "conflict", f"the party is {p.status}"
                    )
                return  # an instant match racing a vote or the host ending the party: leave the party as it is
            applied = True
            p.status = "matched"
            p.match = {"movie_id": winner["movie_id"], "everyone_liked": winner["everyone_liked"], "vote_winner": False}
            p.runners_up = runners

        party = await self._update(code, mark)
        if not applied:
            return party
        self._emit(
            "party match",
            party,
            event="party_match",
            how=how,
            movie_id=winner["movie_id"],
            group_percent=winner["group_percent"],
            everyone_liked=winner["everyone_liked"],
        )
        return party

    # -------------------------------------------------------------- group scoring
    def _percents(self, party: Party, contexts: dict[str, Context], movie_id: int) -> list[tuple[Member, int]]:
        pct = self.app.settings.calibration.percent
        out = []
        for mid, m in active_members(party).items():
            base = float(pct(self.app.match_score(contexts[mid], movie_id)))
            action = m.action_on(movie_id) or ""
            value = base + FEEDBACK.get(action, 0.0)
            if action in LIKE_FLOOR:
                value = max(value, LIKE_FLOOR[action])
            elif action == "pass":
                value = min(value, PASS_CAP)
            out.append((m, int(round(min(100.0, max(0.0, value))))))
        return out

    async def _ranked(self, party: Party, bridges: bool = True) -> list[dict[str, Any]]:
        """Candidates (every liked movie nobody has seen, plus bridge movies), best group pick first."""
        contexts = await self._contexts(party)
        seen = {m for member in party.members.values() for m in member.seen}
        candidates: list[int] = []
        for member in party.members.values():
            for movie_id in [*member.superliked, *member.liked]:
                if movie_id not in candidates and movie_id not in seen:
                    candidates.append(movie_id)
        if not candidates:
            return []  # the group pick needs at least one like
        if bridges:
            swiped = {m for member in party.members.values() for m in member.swiped()}
            pool = await self._bridges(party, contexts, swiped | set(candidates), BRIDGE_CANDIDATES, BRIDGE_PICK_FLOOR)
            for movie_id in pool:
                candidates.append(movie_id)
        catalog = next(iter(contexts.values())).catalog
        ranked = []
        for movie_id in candidates:
            if catalog.row(movie_id) is None:
                continue
            percents = self._percents(party, contexts, movie_id)
            group = fairness_score([p / 100.0 for _, p in percents]) * 100.0
            everyone = all(m.action_on(movie_id) in POSITIVE for m, _ in percents)
            vetoed = any(m.action_on(movie_id) == "pass" for m, _ in percents)
            liked = any(m.action_on(movie_id) in POSITIVE for m, _ in percents)
            ranked.append(
                {
                    "movie_id": movie_id,
                    "group_percent": int(round(group)),
                    "everyone_liked": everyone,
                    "vetoed": vetoed,
                    "liked": liked,
                }
            )
        # everyone liked first, then movies nobody passed on (a pass is a veto), then something somebody liked over
        # a bridge movie nobody swiped, then the group %
        ranked.sort(
            key=lambda r: (not r["everyone_liked"], r["vetoed"], not r["liked"], -r["group_percent"], r["movie_id"])
        )
        return ranked

    async def _match_out(
        self, party: Party, contexts: dict[str, Context], viewer: Member, movie_id: int, vote_winner: bool = False
    ) -> dict[str, Any] | None:
        ctx = contexts[viewer.id]
        if ctx.catalog.row(movie_id) is None:
            return None
        percents = self._percents(party, contexts, movie_id)
        group = max(0, min(100, int(round(fairness_score([p / 100.0 for _, p in percents]) * 100.0))))
        card = self.app.card(ctx, movie_id)
        card["match_percent"] = group
        actions = [m.action_on(movie_id) for m, _ in percents]
        return {
            "movie": card,
            "group_percent": group,
            "everyone_liked": all(a in POSITIVE for a in actions),
            "perfect": all(p >= PERFECT_FLOOR for _, p in percents) and "pass" not in actions,
            "vote_winner": vote_winner,
            "members": [
                {"id": m.id, "name": m.name, "percent": p, "action": m.action_on(movie_id)} for m, p in percents
            ],
        }

    async def state(self, party: Party, viewer: Member) -> dict[str, Any]:
        """The party as ``viewer`` sees it."""
        contexts = await self._contexts(party)
        match = None
        runners: list[dict[str, Any]] = []
        vote = None
        if party.status == "matched" and party.match:
            match = await self._match_out(
                party, contexts, viewer, int(party.match["movie_id"]), bool(party.match.get("vote_winner"))
            )
            for movie_id in party.runners_up:
                out = await self._match_out(party, contexts, viewer, movie_id)
                if out is not None:
                    runners.append(out)
        if party.status == "voting":
            options = [await self._match_out(party, contexts, viewer, m) for m in party.vote_options]
            vote = {
                "options": [o for o in options if o is not None],
                "votes_cast": len(party.votes),
                "members_total": len([v for v in (party.voters or list(party.members)) if v in party.members]),
                "your_vote": party.votes.get(viewer.id),
            }
        status = party.status if party.status in ("voting", "closed") else ("matched" if match else "open")
        members = sorted(party.members.values(), key=lambda m: m.joined_at)
        active = [m for m in members if m.swiped()]  # someone who joined and never swiped does not block it
        everyone_stuck = len(active) >= 2 and all(len(m.swiped()) >= STUCK_SWIPES for m in active)
        return {
            "code": party.code,
            "moods": party.moods,
            "feeling": party.feeling,
            "status": status,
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
            "taste_gap": self._taste_gap(party, contexts) if status == "open" else None,
            "suggest_reveal": status == "open" and everyone_stuck,
            "vote": vote,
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

    @router.post(
        "/party/{code}/vote/start",
        tags=["party"],
        dependencies=MEMBER,
        response_model=PartySwipeOut,
        summary="Host only: start a quick vote between the top three group picks",
        **extra,
    )
    @limit
    async def party_vote_start(
        request: Request, response: Response, api: PartyApi, code: PartyCode, x_party_token: PartyToken = None
    ) -> dict[str, Any]:
        return await PartyService(api).vote_start(code, x_party_token)

    @router.post(
        "/party/{code}/vote",
        tags=["party"],
        dependencies=MEMBER,
        response_model=PartySwipeOut,
        summary="Vote in the quick vote (you can change your vote until everyone voted)",
        **extra,
    )
    @limit
    async def party_vote(
        request: Request,
        response: Response,
        api: PartyApi,
        code: PartyCode,
        body: PartyVoteIn,
        x_party_token: PartyToken = None,
    ) -> dict[str, Any]:
        return await PartyService(api).vote(code, x_party_token, body)

    @router.post(
        "/party/{code}/close",
        tags=["party"],
        dependencies=MEMBER,
        response_model=PartySwipeOut,
        summary="Host only: end the party for everyone",
        **extra,
    )
    @limit
    async def party_close(
        request: Request, response: Response, api: PartyApi, code: PartyCode, x_party_token: PartyToken = None
    ) -> dict[str, Any]:
        return await PartyService(api).close(code, x_party_token)

    @router.post(
        "/party/{code}/vote/finish",
        tags=["party"],
        dependencies=MEMBER,
        response_model=PartySwipeOut,
        summary="Host only: end the vote now with the votes cast so far",
        **extra,
    )
    @limit
    async def party_vote_finish(
        request: Request, response: Response, api: PartyApi, code: PartyCode, x_party_token: PartyToken = None
    ) -> dict[str, Any]:
        return await PartyService(api).vote_finish(code, x_party_token)

    @router.post(
        "/party/{code}/leave",
        tags=["party"],
        dependencies=MEMBER,
        response_model=PartyLeftOut,
        summary="Leave the party (the host ends it instead)",
        **extra,
    )
    @limit
    async def party_leave(
        request: Request, response: Response, api: PartyApi, code: PartyCode, x_party_token: PartyToken = None
    ) -> dict[str, Any]:
        return await PartyService(api).leave(code, x_party_token)

    @router.post(
        "/party/{code}/undo",
        tags=["party"],
        dependencies=MEMBER,
        response_model=PartyUndoOut,
        summary="Take back your last party swipe",
        **extra,
    )
    @limit
    async def party_undo(
        request: Request, response: Response, api: PartyApi, code: PartyCode, x_party_token: PartyToken = None
    ) -> dict[str, Any]:
        return await PartyService(api).undo(code, x_party_token)
