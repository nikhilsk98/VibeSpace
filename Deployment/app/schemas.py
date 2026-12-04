"""Request and response models of the serving API (pydantic v2).

Validation happens here, before any model code runs: an empty overview, an unknown genre or an out-of-range
number is answered with HTTP 422 and a readable message.
"""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

MIN_YEAR = 1874  # earliest surviving motion picture (same bound as the data pipeline)
MAX_OVERVIEW_CHARS = 5000
MAX_GENRES = 10

# Canonical genre vocabulary of the data pipeline, plus the MovieLens / TMDB spellings it maps from.
CANONICAL_GENRES: tuple[str, ...] = (
    "action",
    "adventure",
    "animation",
    "comedy",
    "crime",
    "documentary",
    "drama",
    "family",
    "fantasy",
    "film_noir",
    "history",
    "horror",
    "music",
    "mystery",
    "romance",
    "science_fiction",
    "thriller",
    "tv_movie",
    "war",
    "western",
)
GENRE_ALIASES: dict[str, str] = {
    "children": "family",
    "film-noir": "film_noir",
    "film noir": "film_noir",
    "musical": "music",
    "sci-fi": "science_fiction",
    "science fiction": "science_fiction",
    "sci fi": "science_fiction",
    "tv movie": "tv_movie",
}


def normalize_genre(name: str) -> str:
    """Canonical genre name (case-insensitive, MovieLens and TMDB spellings accepted)."""
    key = name.strip().lower()
    key = GENRE_ALIASES.get(key, key)
    if key not in CANONICAL_GENRES:
        raise ValueError(f"unknown genre '{name}'; use one of {', '.join(CANONICAL_GENRES)}")
    return key


def max_release_year() -> int:
    """Latest accepted release year (next year, announced movies)."""
    return datetime.now(UTC).year + 2


class MovieFeatures(BaseModel):
    """Input of ``POST /predict``: what is known about a movie before anyone has tagged it."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str | None = Field(default=None, max_length=300, description="Shown in logs only, not a feature")
    overview: str = Field(min_length=1, max_length=MAX_OVERVIEW_CHARS, description="Plot summary")
    genres: list[str] = Field(default_factory=list, max_length=MAX_GENRES)
    runtime: float | None = Field(default=None, gt=0, le=1000, description="Minutes")
    release_year: int | None = Field(default=None, ge=MIN_YEAR)
    language: str | None = Field(
        default=None, max_length=10, description="Original language, ISO 639-1 code such as 'en' or 'hi'"
    )
    popularity: float | None = Field(default=None, ge=0)
    vote_count: float | None = Field(default=None, ge=0)
    vote_average: float | None = Field(default=None, ge=0, le=10)

    @field_validator("genres")
    @classmethod
    def _genres(cls, value: list[str]) -> list[str]:
        return sorted({normalize_genre(g) for g in value if g.strip()})

    @field_validator("release_year")
    @classmethod
    def _year(cls, value: int | None) -> int | None:
        if value is not None and value > max_release_year():
            raise ValueError(f"release_year must be <= {max_release_year()}")
        return value


class DnaScores(BaseModel):
    """The 12 Movie DNA scores, each in [0, 1]."""

    energy: float
    intensity: float
    pace: float
    humor: float
    darkness: float
    hopefulness: float
    emotional_intensity: float
    romance: float
    suspense: float
    complexity: float
    realism: float
    inspiration: float


class PredictResponse(BaseModel):
    """Output of ``POST /predict``."""

    title: str | None
    dna: DnaScores
    model_version: str
    request_id: str


class RecommendRequest(BaseModel):
    """Input of ``POST /recommend``."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    mood: str = Field(min_length=1, max_length=40, description="Target mood id from GET /moods")
    current_mood: str | None = Field(default=None, max_length=40, description="Optional: how you feel now")
    languages: list[str] = Field(default_factory=list, max_length=20, description="ISO 639-1 codes")
    max_runtime: float | None = Field(default=None, gt=0, le=1000, description="Minutes")
    exclude_genres: list[str] = Field(default_factory=list, max_length=20)
    k: int = Field(default=10, ge=1, le=30)

    @field_validator("exclude_genres")
    @classmethod
    def _exclude(cls, value: list[str]) -> list[str]:
        return sorted({normalize_genre(g) for g in value if g.strip()})

    @field_validator("languages")
    @classmethod
    def _languages(cls, value: list[str]) -> list[str]:
        cleaned = sorted({v.strip().lower() for v in value if v.strip()})
        bad = [v for v in cleaned if not (len(v) == 2 and v.isalpha())]
        if bad:
            raise ValueError(f"languages must be ISO 639-1 codes such as 'en', got {bad}")
        return cleaned


class Reason(BaseModel):
    """One DNA dimension that explains a match."""

    dimension: str
    movie_score: float
    target: float
    text: str


class Recommendation(BaseModel):
    """One recommended movie."""

    movie_id: int
    title: str
    year: int | None
    language: str | None
    genres: list[str]
    runtime: float | None
    poster_url: str | None
    trailer_url: str | None
    match_score: float = Field(description="1 - weighted DNA distance to the mood target, in [0, 1]")
    why: list[Reason]


class RecommendResponse(BaseModel):
    """Output of ``POST /recommend``."""

    mood: str
    current_mood: str | None
    results: list[Recommendation]
    candidates_after_filters: int
    model_version: str
    request_id: str


class MoodInfo(BaseModel):
    """One entry of ``GET /moods``."""

    id: str
    name: str
    emoji: str
    description: str
    examples: list[str]
    top_dimensions: list[str]


class CurrentMoodInfo(BaseModel):
    """A current mood and the DNA limits it adds."""

    id: str
    name: str
    limits: dict[str, dict[str, float]]


class MoodsResponse(BaseModel):
    """Output of ``GET /moods``."""

    version: str
    moods: list[MoodInfo]
    current_moods: list[CurrentMoodInfo]


class HealthResponse(BaseModel):
    """Output of ``GET /health``."""

    status: str
    model_version: str
    catalog_size: int
