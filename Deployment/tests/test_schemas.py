"""Request validation: genres, ranges, languages, extra fields."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import MovieFeatures, RecommendRequest, max_release_year, normalize_genre


def test_genre_aliases_are_normalised() -> None:
    assert normalize_genre("Sci-Fi") == "science_fiction"
    assert normalize_genre(" Children ") == "family"
    assert normalize_genre("Film-Noir") == "film_noir"
    assert normalize_genre("DRAMA") == "drama"


def test_unknown_genre_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown genre"):
        normalize_genre("space opera")


def test_movie_features_valid(movie: dict) -> None:
    item = MovieFeatures(**movie)
    assert item.genres == ["action", "thriller"]
    assert item.release_year == 2014


@pytest.mark.parametrize(
    "change",
    [
        {"overview": ""},
        {"overview": "   "},
        {"runtime": 0},
        {"runtime": 2000},
        {"release_year": 1800},
        {"release_year": max_release_year() + 1},
        {"vote_average": 11},
        {"popularity": -1},
        {"genres": ["nonsense"]},
        {"unexpected": 1},
    ],
)
def test_movie_features_invalid(movie: dict, change: dict) -> None:
    with pytest.raises(ValidationError):
        MovieFeatures(**{**movie, **change})


def test_minimal_movie_needs_only_overview() -> None:
    item = MovieFeatures(overview="Just a plot.")
    assert item.genres == [] and item.runtime is None and item.language is None


def test_recommend_request_cleans_lists() -> None:
    req = RecommendRequest(mood="cozy", languages=["EN", "hi", "en"], exclude_genres=["Horror", "horror"])
    assert req.languages == ["en", "hi"]
    assert req.exclude_genres == ["horror"]
    assert req.k == 10


@pytest.mark.parametrize(
    "body",
    [
        {"mood": ""},
        {"mood": "cozy", "k": 0},
        {"mood": "cozy", "k": 99},
        {"mood": "cozy", "languages": ["eng"]},
        {"mood": "cozy", "max_runtime": -5},
        {"mood": "cozy", "exclude_genres": ["xyz"]},
    ],
)
def test_recommend_request_invalid(body: dict) -> None:
    with pytest.raises(ValidationError):
        RecommendRequest(**body)
