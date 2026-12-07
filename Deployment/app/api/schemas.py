"""Request and response models of the public /api layer (see ``docs/ui_api_plan.md``).

Request models forbid unknown fields; ids are positive integers; lists are bounded. The frontend's TypeScript
types are generated from the OpenAPI document these models produce (``Deployment/openapi.json``).
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictBool, field_validator, model_validator

MoodId = Literal["hyped", "cozy", "inspired", "scared", "laughing", "mind_blown", "in_love", "thoughtful"]
FeelingId = Literal["drained", "stressed", "bored", "restless", "heartbroken", "fine_actually"]
SeenValue = Literal["loved", "not_for_me"]


def _json_integer(value: object) -> object:
    """A JSON integer: 5 and 5.0 are, true and "5" are not (the OpenAPI document says integer)."""
    if isinstance(value, bool | str):
        raise ValueError("must be an integer")
    return value


MovieId = Annotated[int, Field(ge=1, le=2_147_483_647), BeforeValidator(_json_integer)]
ServiceId = Annotated[int, Field(ge=1, le=1_000_000), BeforeValidator(_json_integer)]
Percent = Annotated[int, Field(ge=0, le=100), BeforeValidator(_json_integer)]
MAX_IDS = 1000


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _unique(values: list[int]) -> list[int]:
    seen: set[int] = set()
    out = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


class SeenAnswer(_Request):
    """A movie marked "Seen it" and the answer (null = rate later)."""

    id: MovieId
    rating: SeenValue | None = None


def _merge_earlier(exclude: list[int], earlier: list[int]) -> list[int]:
    """`earlier` is the deprecated name of `exclude` (sent by older clients): both mean "never suggest again"."""
    return _unique([*exclude, *earlier]) if earlier else exclude


class SessionState(_Request):
    """Tonight's session as the browser keeps it (sent with every request; nothing is stored for guests)."""

    moods: list[MoodId] = Field(
        min_length=1, max_length=3, description="1-3 moods, no duplicates", json_schema_extra={"uniqueItems": True}
    )
    feeling: FeelingId | None = None
    services: list[ServiceId] = Field(default_factory=list, max_length=40, description="canonical service ids")
    liked: list[MovieId] = Field(default_factory=list, max_length=MAX_IDS)
    superliked: list[MovieId] = Field(default_factory=list, max_length=MAX_IDS)
    passed: list[MovieId] = Field(default_factory=list, max_length=MAX_IDS)
    seen: list[SeenAnswer] = Field(default_factory=list, max_length=MAX_IDS)
    earlier: list[MovieId] = Field(
        default_factory=list,
        max_length=MAX_IDS,
        description="deprecated alias of `exclude` (older clients): merged into `exclude` on the server",
        json_schema_extra={"deprecated": True},
    )
    seed_movie_id: MovieId | None = None
    exclude: list[MovieId] = Field(
        default_factory=list,
        max_length=MAX_IDS,
        description=(
            "ids never to suggest again: earlier evenings (seen, passed, liked, matched) and earlier rounds tonight"
        ),
    )

    @field_validator("moods")
    @classmethod
    def _distinct_moods(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("moods must not repeat")
        return value

    @model_validator(mode="after")
    def _earlier_into_exclude(self) -> Self:
        self.exclude = _merge_earlier(self.exclude, self.earlier)
        return self

    @field_validator("services", "liked", "superliked", "passed", "earlier")
    @classmethod
    def _dedupe(cls, value: list[int]) -> list[int]:
        return _unique(value)


class OptionalSessionState(_Request):
    """A session for the details page: empty (or without moods) = mood-free details."""

    moods: list[MoodId] = Field(default_factory=list, max_length=3, json_schema_extra={"uniqueItems": True})
    feeling: FeelingId | None = None
    services: list[ServiceId] = Field(default_factory=list, max_length=40)
    liked: list[MovieId] = Field(default_factory=list, max_length=MAX_IDS)
    superliked: list[MovieId] = Field(default_factory=list, max_length=MAX_IDS)
    passed: list[MovieId] = Field(default_factory=list, max_length=MAX_IDS)
    seen: list[SeenAnswer] = Field(default_factory=list, max_length=MAX_IDS)
    earlier: list[MovieId] = Field(
        default_factory=list,
        max_length=MAX_IDS,
        description="deprecated alias of `exclude` (older clients): merged into `exclude` on the server",
        json_schema_extra={"deprecated": True},
    )
    seed_movie_id: MovieId | None = None
    exclude: list[MovieId] = Field(
        default_factory=list,
        max_length=MAX_IDS,
        description=(
            "ids never to suggest again: earlier evenings (seen, passed, liked, matched) and earlier rounds tonight"
        ),
    )

    @field_validator("moods")
    @classmethod
    def _distinct_moods(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("moods must not repeat")
        return value

    @model_validator(mode="after")
    def _earlier_into_exclude(self) -> Self:
        self.exclude = _merge_earlier(self.exclude, self.earlier)
        return self


class RecommendationsRequest(SessionState):
    """Session plus how many cards to return and the cards already queued in the browser."""

    count: Annotated[int, Field(ge=1, le=30), BeforeValidator(_json_integer)] = 10
    queued: list[MovieId] = Field(default_factory=list, max_length=60, description="cards already in the deck")


class ProviderOut(BaseModel):
    """One canonical streaming service on a card."""

    id: int
    name: str
    short_name: str
    logo_url: str
    is_user_service: bool
    tier: str = Field(
        default="other", description="major_subscription | other | free_ad_supported | library (contract D1)"
    )


class ProvidersOut(BaseModel):
    """Where to watch (US)."""

    stream: list[ProviderOut]
    rent: list[ProviderOut]
    buy: list[ProviderOut]
    attribution: Literal["JustWatch"] = "JustWatch"


class TrailerOut(BaseModel):
    """A YouTube trailer known to play embedded."""

    youtube_key: str
    start_seconds: int = 0
    playable: Literal[True] = True


class CastOut(BaseModel):
    """A cast member on a card (the UI shows initials when ``photo_url`` is null)."""

    name: str
    photo_url: str | None


class CardOut(BaseModel):
    """A movie card."""

    id: int
    slug: str
    title: str
    year: int | None
    runtime: int | None
    genres: list[str]
    certification: str | None
    intro: str
    poster_url: str | None
    backdrop_url: str | None
    trailer: TrailerOut | None
    match_percent: int = Field(ge=0, le=100)
    vibe_tags: list[str]
    cast: list[CastOut]
    providers: ProvidersOut
    availability_summary: str


class RelatedTitle(BaseModel):
    """A liked movie similar to this one."""

    id: int
    title: str


class WhyOut(BaseModel):
    """Why the movie was picked (templates only)."""

    text: str
    related_titles: list[RelatedTitle]
    tags: list[str]
    basis: Literal["Based on your mood and swipes", "Based on your mood"]


class MeterComponentsOut(BaseModel):
    """Points behind the meter: fit (likes x their match %), consistency (up to 15), lead (up to 20)."""

    fit: float
    consistency: float
    lead: float


class MeterOut(BaseModel):
    """Match meter (contract D2): fit + consistency + lead, capped at 100; ready at 75."""

    percent: int = Field(ge=0, le=100)
    ready: bool
    lead: float = Field(description="deprecated: top deck score minus the next three (kept for v2 clients)")
    reason: str = Field(description="one sentence for the meter sheet")
    components: MeterComponentsOut


class RecommendationsOut(BaseModel):
    """Cards and the meter."""

    cards: list[CardOut]
    meter: MeterOut


class MatchOut(BaseModel):
    """Tonight's match."""

    movie: CardOut
    match_percent: int
    why: WhyOut
    availability_text: str
    runners_up: list[CardOut]
    meter_percent: int
    meter: MeterOut


class CastFullOut(BaseModel):
    """A cast member with their character."""

    name: str
    character: str | None
    photo_url: str | None


class RatingsOut(BaseModel):
    """Your match, IMDb and TMDB ratings."""

    match_percent: int
    imdb: float | None
    tmdb: float | None


class FactsOut(BaseModel):
    """The facts line at the bottom of the details page."""

    certification: str | None
    language: str
    runtime_text: str | None
    release_year: int | None


class MovieDetailsOut(CardOut):
    """Everything on the details page."""

    overview: str
    director: str | None
    writers: list[str]
    release_date: str | None
    language: str
    cast_full: list[CastFullOut]
    ratings: RatingsOut
    why: WhyOut
    keywords: list[str]
    facts: FactsOut
    more_like_this: list[CardOut]


class SimilarOut(BaseModel):
    """More like a movie."""

    cards: list[CardOut]


class Option(BaseModel):
    """A mood or feeling."""

    id: str
    label: str


class MoodsOut(BaseModel):
    """The 8 moods and 6 feelings."""

    moods: list[Option]
    feelings: list[Option]


class ServiceOut(BaseModel):
    """A service a user can pick."""

    id: int
    name: str
    short_name: str
    logo_url: str


class ProvidersListOut(BaseModel):
    """Subscription services, popular first."""

    providers: list[ServiceOut]
    attribution: Literal["JustWatch"] = "JustWatch"


class PostersOut(BaseModel):
    """Poster URLs for the landing wall."""

    posters: list[str]


class ShareIn(_Request):
    """A match to share."""

    movie_id: MovieId
    moods: list[MoodId] = Field(min_length=1, max_length=3)
    match_percent: Percent


class ShareOut(BaseModel):
    """The share link."""

    url: str


class AttributionOut(BaseModel):
    """Data credits."""

    tmdb: str
    justwatch: str


class FirebaseWebConfig(BaseModel):
    """Public Firebase web config (client values, not secrets)."""

    apiKey: str  # noqa: N815 - Firebase's own field names
    authDomain: str  # noqa: N815
    projectId: str  # noqa: N815
    appId: str | None = None  # noqa: N815


class ClientConfigOut(BaseModel):
    """What the browser needs at start: sign-in config (null = guest mode only)."""

    firebase: FirebaseWebConfig | None
    auth_emulator_host: str | None = None


class ModelVersionsOut(BaseModel):
    """Versions served (None = not served): Movie DNA model, two-tower, ranker, catalog DNA, keyword signals."""

    movie_dna: str | None
    two_tower: str | None
    ranker: str | None
    catalog_dna: str | None
    signals: str | None


class ApiHealthOut(BaseModel):
    """Readiness of the /api layer."""

    status: Literal["ok", "degraded"]
    catalog_size: int
    deck_movies: int
    playable_trailers: int
    details_version: str | None
    mood_mapping: str
    retriever: list[str]
    ranker: str
    imdb_ratings: bool
    model_versions: ModelVersionsOut


class EventIn(_Request):
    """One swipe for monitoring (logged, not stored)."""

    session_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    moods: list[MoodId] = Field(min_length=1, max_length=3)
    feeling: FeelingId | None = None
    movie_id: MovieId
    action: Literal["like", "superlike", "pass", "seen"]
    position: Annotated[int, Field(ge=0, le=100_000), BeforeValidator(_json_integer)]
    match_percent: Percent | None = None


# ---------------------------------------------------------------------------- signed-in
class MeOut(BaseModel):
    """The signed-in user's account and settings."""

    display_name: str | None
    email: str | None
    photo_url: str | None
    services: list[int]
    theme: Literal["dark", "light"]
    trailer_autoplay: bool
    trailer_sound: bool


class MeIn(_Request):
    """Settings to change (omitted fields stay)."""

    display_name: str | None = Field(default=None, max_length=200)
    photo_url: str | None = Field(default=None, max_length=2000)
    services: list[ServiceId] | None = Field(default=None, max_length=40)
    theme: Literal["dark", "light"] | None = None
    trailer_autoplay: StrictBool | None = None
    trailer_sound: StrictBool | None = None


class SavedIn(_Request):
    """A movie to save."""

    movie_id: MovieId
    source: Literal["manual"] = "manual"


class SavedOut(BaseModel):
    """A saved movie."""

    movie: CardOut
    source: Literal["manual", "superlike"]
    saved_at: str


class SavedListOut(BaseModel):
    """Saved movies, newest first."""

    items: list[SavedOut]


class MatchIn(_Request):
    """A match the user accepted."""

    movie_id: MovieId
    moods: list[MoodId] = Field(min_length=1, max_length=3)
    feeling: FeelingId | None = None
    match_percent: Percent


class MatchRecordOut(BaseModel):
    """A past match."""

    id: str
    matched_at: str
    moods: list[str]
    feeling: str | None
    movie: CardOut
    match_percent: int


class HistoryOut(BaseModel):
    """Past matches, newest first."""

    items: list[MatchRecordOut]


class SwipeIn(_Request):
    """One swipe."""

    movie_id: MovieId
    action: Literal["like", "superlike", "pass"]


class SwipeBatchIn(_Request):
    """Swipes to store (also the one-time guest -> signed-in sync)."""

    swipes: list[SwipeIn] = Field(default_factory=list, max_length=500)
    moods: list[MoodId] = Field(min_length=1, max_length=3)
    feeling: FeelingId | None = None
    seen: list[SeenAnswer] = Field(default_factory=list, max_length=500)
    match: MatchIn | None = None
    guest_sync: StrictBool = False

    @model_validator(mode="after")
    def _one_action_per_movie(self) -> SwipeBatchIn:
        # a movie swiped twice (undo, then a different swipe) keeps its last swipe
        last = {s.movie_id: s for s in self.swipes}
        self.swipes = list(last.values())
        return self


class SwipeBatchOut(BaseModel):
    """How many swipes were stored (repeats are ignored)."""

    stored: int
    synced: bool


class SeenIn(_Request):
    """A seen answer."""

    movie_id: MovieId
    rating: SeenValue | None = None
