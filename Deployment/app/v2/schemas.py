"""Request and response models of API v2 (contract C4; ``Deployment/openapi.json`` is generated from them)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas import CANONICAL_GENRES, normalize_genre

SwipeAction = Literal["like", "love", "skip"]
# a language code as the OpenAPI document gives it (letters and hyphens, at least one letter)
LANGUAGE_PATTERN = r"^-*[A-Za-z][A-Za-z-]*$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------- requests
class Filters(_Strict):
    """Hard constraints applied to every card of a session or room."""

    languages: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="ISO 639-1 codes, e.g. en, hi",
        json_schema_extra={"items": {"type": "string", "minLength": 2, "maxLength": 8, "pattern": LANGUAGE_PATTERN}},
    )
    max_runtime: float | None = Field(default=None, gt=0, le=1000, description="Minutes")
    exclude_genres: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Genre ids (MovieLens and TMDB spellings are accepted too)",
        json_schema_extra={"items": {"type": "string", "enum": list(CANONICAL_GENRES)}},
    )

    @field_validator("languages")
    @classmethod
    def _languages(cls, value: list[str]) -> list[str]:
        out = []
        for code in value:
            if not (2 <= len(code) <= 8) or not re.fullmatch(LANGUAGE_PATTERN, code):
                raise ValueError(f"invalid language code '{code}'")
            out.append(code.lower())
        return sorted(set(out))

    @field_validator("exclude_genres")
    @classmethod
    def _genres(cls, value: list[str]) -> list[str]:
        return sorted({normalize_genre(g) for g in value})


class SessionCreate(_Strict):
    """Start a solo session."""

    mood: str = Field(min_length=1, max_length=40, description="Target mood id from GET /moods", examples=["cozy"])
    current_mood: str | None = Field(default=None, max_length=40, description="Optional: how you feel now")
    filters: Filters = Field(default_factory=Filters)
    k: int | None = Field(default=None, ge=1, le=30, description="Number of cards (default 10)")


class SwipeCreate(_Strict):
    """One swipe on a card."""

    movie_id: int = Field(gt=0)
    action: SwipeAction
    k: int | None = Field(default=None, ge=1, le=30, description="Number of next cards to return")


class RoomCreate(_Strict):
    """Open a group room."""

    mood: str = Field(min_length=1, max_length=40, examples=["laugh_out_loud"])
    current_mood: str | None = Field(default=None, max_length=40)
    filters: Filters = Field(default_factory=Filters)
    k: int | None = Field(default=None, ge=1, le=30)


class RoomJoin(_Strict):
    """Join a room (body optional)."""

    k: int | None = Field(default=None, ge=1, le=30)


# ---------------------------------------------------------------------------- responses
class Reason(BaseModel):
    """One "why" of a card."""

    dimension: str
    movie_score: float
    target: float = Field(description="The value your session asks for on this dimension")
    text: str


class Card(BaseModel):
    """A movie card."""

    movie_id: int
    title: str
    year: int | None = None
    language: str | None = None
    genres: list[str] = Field(default_factory=list)
    runtime: float | None = None
    poster_url: str | None = None
    trailer_url: str | None = None
    match_score: float = Field(description="1 - weighted DNA distance to your session vector, in [0, 1]")
    rank_score: float = Field(description="Ranker relevance, normalised to [0, 1] over this request's candidates")
    dna_source: str | None = Field(default=None, description="label (Tag Genome) or predicted (Model 1)")
    sources: list[str] = Field(default_factory=list, description="Retrievers that proposed this movie")
    why: list[Reason]


class CardsMeta(BaseModel):
    """How the cards were produced."""

    retrievers: list[str]
    ranker: str
    catalog_version: str
    candidates: int
    after_filters: int
    fallbacks: list[str] = Field(default_factory=list, description="Plugins that failed and were replaced")
    timings_ms: dict[str, float]


class CardsResponse(BaseModel):
    """Next cards of a session."""

    session_id: str
    cards: list[Card]
    meta: CardsMeta
    request_id: str | None = None


class SessionResponse(CardsResponse):
    """A new session and its first cards."""

    mood: str
    current_mood: str | None = None
    filters: Filters
    target_dna: dict[str, float] = Field(description="Mood target after the current-mood caps")
    started_at: datetime


class SwipeOutcome(BaseModel):
    """What a swipe changed."""

    movie_id: int
    action: SwipeAction
    replayed: bool = Field(description="True when this exact swipe was already recorded (safe retry)")
    session_dna: dict[str, float] = Field(description="Session vector after the swipe")
    profile_likes: int = Field(description="Likes + loves in the long-term profile")


class SwipeResponse(CardsResponse):
    """Swipe outcome and the next cards."""

    swipe: SwipeOutcome


class ProfileOut(BaseModel):
    """Long-term taste."""

    dna: dict[str, float] | None = Field(description="Running mean DNA of liked movies (null before the first like)")
    n_likes: int
    history_weight: float = Field(description="n / (n + 5): how much the profile shapes new sessions")
    updated_at: datetime | None = None


class MeResponse(BaseModel):
    """The signed-in user."""

    user_id: str
    display_name: str | None
    created_at: datetime
    profile: ProfileOut
    stats: dict[str, int]
    request_id: str | None = None


class LikeItem(BaseModel):
    """A liked or loved movie."""

    movie_id: int
    action: SwipeAction
    liked_at: datetime
    title: str | None = None
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    poster_url: str | None = None


class LikesResponse(BaseModel):
    """One page of likes, newest first."""

    items: list[LikeItem]
    next_page_token: str | None = Field(description="Pass as page_token for the next page; null on the last page")
    request_id: str | None = None


class MemberOut(BaseModel):
    """A room member as other members see them."""

    member: int = Field(description="Join order, starting at 1")
    display_name: str | None
    is_you: bool
    swipes: int


class RoomResponse(BaseModel):
    """A room and the caller's next cards."""

    code: str
    mood: str
    current_mood: str | None = None
    filters: Filters
    status: str
    members: list[MemberOut]
    cards: list[Card]
    meta: CardsMeta
    request_id: str | None = None


class RoomSwipeResponse(RoomResponse):
    """A room swipe's outcome and the member's next cards (``profile_likes`` is 0: rooms leave profiles alone)."""

    swipe: SwipeOutcome


class MemberMatch(BaseModel):
    """One member's match with a movie."""

    member: int
    display_name: str | None
    is_you: bool
    match: float
    action: SwipeAction | None = None


class RoomResult(BaseModel):
    """A candidate movie for the group."""

    movie_id: int
    title: str
    year: int | None = None
    poster_url: str | None = None
    fairness_score: float = Field(description="mean match - 0.5 * max(0, 0.5 - min match)")
    mean_match: float
    min_match: float
    everyone_liked: bool
    members: list[MemberMatch]


class RoomResultsResponse(BaseModel):
    """Group results, best fairness score first."""

    code: str
    status: str
    members: list[MemberOut]
    results: list[RoomResult]
    match_found: bool = Field(description="True when at least one movie was liked or loved by every member")
    request_id: str | None = None


class MovieResponse(BaseModel):
    """One catalog movie with its Movie DNA."""

    movie_id: int
    title: str
    year: int | None = None
    language: str | None = None
    genres: list[str] = Field(default_factory=list)
    runtime: float | None = None
    popularity: float | None = None
    vote_average: float | None = None
    vote_count: float | None = None
    poster_url: str | None = None
    trailer_url: str | None = None
    has_dna_labels: bool
    dna_source: str | None = None
    dna: dict[str, float] | None = None
    catalog_version: str | None = None
    request_id: str | None = None


class DependencyHealth(BaseModel):
    """State of one backing service."""

    status: Literal["ok", "error", "disabled"]
    latency_ms: float | None = None
    error: str | None = None


class V2HealthResponse(BaseModel):
    """Readiness of API v2."""

    status: Literal["ok", "degraded", "disabled"]
    environment: str
    database: DependencyHealth
    redis: DependencyHealth
    catalog_version: str
    catalog_size: int
    recommendable: int
    retriever: list[str]
    ranker: str
    plugins: dict[str, str]


class ErrorBody(BaseModel):
    """Error details."""

    code: str = Field(examples=["not_found"])
    message: str
    details: object | None = None


class ErrorResponse(BaseModel):
    """Every non-success ``/v2`` response."""

    error: ErrorBody
    request_id: str | None = None
