"""Great Expectations suite ``movie_details`` for ``data/processed/catalog_full/movie_details.parquet``.

Uses the same :class:`~scripts.gx_suites.ExpectationSpec` helpers as the other suites. List and struct columns are
summarised into plain columns first (counts, flags), because GX checks scalar values.
"""

from __future__ import annotations

import pandas as pd

from scripts.gx_suites import ExpectationSpec, _between, _exists, _in_set, _min_rows, _not_null, _regex, _unique

CERTIFICATIONS = ["G", "PG", "PG-13", "R", "NC-17", "NR", "Unrated", "X", "M", "GP", "M/PG", "TV-Y", "TV-Y7",
                  "TV-G", "TV-PG", "TV-14", "TV-MA", "Approved", "Passed", "Not Rated"]
LIST_COLUMNS = ("writers", "cast", "keywords", "trailer_candidates", "providers_flatrate", "providers_free",
                "providers_ads", "providers_rent", "providers_buy")


def details_frame(details: pd.DataFrame) -> pd.DataFrame:
    """Scalar view of the details table: list columns become ``n_<column>`` counts."""
    frame = details.drop(columns=list(LIST_COLUMNS)).copy()
    for col in LIST_COLUMNS:
        frame[f"n_{col}"] = details[col].map(lambda v: len(v) if v is not None else 0)
    frame["intro_len"] = details["intro"].fillna("").str.len()
    frame["trailer_embeddable"] = details["trailer_embeddable"].astype("object").where(
        details["trailer_embeddable"].notna(), None
    )
    return frame


def details_suites(catalog_rows: int = 1) -> dict[str, list[ExpectationSpec]]:
    """One suite: one row per catalog movie, coverage of the fields the app shows, and value ranges."""
    specs = [
        _min_rows(max(int(catalog_rows), 1)),
        *[_exists(c) for c in ("movieId", "tmdbId", "status", "intro", "trailer_key", "certification",
                               "n_cast", "n_providers_flatrate")],
        _not_null("movieId"),
        _unique("movieId"),
        _in_set("status", ["ok", "missing"]),
        _not_null("status"),
        _between("intro_len", 0, 160),
        _regex("imdb_id", r"^tt\d{7,9}$", mostly=0.95),
        _between("tmdb_rating", 0, 10, mostly=1.0),
        _between("n_cast", 0, 10),
        _between("n_writers", 0, 3),
        _between("n_keywords", 0, 20),
        # coverage: most catalog movies have the fields the cards show
        _not_null("director", mostly=0.85),
        _not_null("poster_path", mostly=0.95),
        _not_null("language", mostly=0.95),
        _not_null("trailer_key", mostly=0.50),
        # US certifications (MPA and TV ratings; TMDB has a few one-off labels, hence mostly)
        ExpectationSpec("ExpectColumnValuesToBeInSet", {"column": "certification", "value_set": CERTIFICATIONS,
                                                        "mostly": 0.99}),
    ]
    return {"movie_details": specs}
