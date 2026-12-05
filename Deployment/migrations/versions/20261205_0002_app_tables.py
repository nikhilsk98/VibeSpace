"""App tables for the public /api layer: movie details, providers, OMDb ratings, user settings, saved movies,
matches, seen ratings and shares (additive; nothing existing changes).

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-05
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

seen_rating = postgresql.ENUM("loved", "not_for_me", name="seen_rating", create_type=False)


def _ts(name: str) -> sa.Column:  # type: ignore[type-arg]
    return sa.Column(name, sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False)


def _user_fk(table: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(["user_id"], ["users.id"], name=f"fk_{table}_user_id_users", ondelete="CASCADE")


def _movie_fk(table: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(["movie_id"], ["movies.movie_id"], name=f"fk_{table}_movie_id_movies")


def upgrade() -> None:
    """Create the app tables."""
    seen_rating.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "movie_details",
        sa.Column("movie_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("tmdb_id", sa.Integer(), nullable=True),
        sa.Column("imdb_id", sa.String(length=16), nullable=True),
        sa.Column("slug", sa.String(length=200), nullable=False),
        sa.Column("overview", sa.Text(), server_default="", nullable=False),
        sa.Column("intro", sa.Text(), server_default="", nullable=False),
        sa.Column("director", sa.Text(), nullable=True),
        sa.Column("writers", postgresql.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column("cast_members", postgresql.JSONB(astext_type=sa.Text()), server_default="[]", nullable=False),
        sa.Column("certification", sa.String(length=16), nullable=True),
        sa.Column("us_release_date", sa.String(length=10), nullable=True),
        sa.Column("language", sa.String(length=64), nullable=True),
        sa.Column("keywords", postgresql.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column("poster_path", sa.Text(), nullable=True),
        sa.Column("backdrop_path", sa.Text(), nullable=True),
        sa.Column("tmdb_rating", sa.Float(), nullable=True),
        sa.Column("tmdb_votes", sa.Float(), nullable=True),
        sa.Column("adult", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("trailer_candidates", postgresql.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column("trailer_key", sa.String(length=32), nullable=True),
        sa.Column("trailer_embeddable", sa.Boolean(), nullable=True),
        sa.Column("trailer_checked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("trailer_start_seconds", sa.Integer(), server_default="0", nullable=False),
        sa.Column("details_version", sa.String(length=64), nullable=False),
        _ts("updated_at"),
        sa.PrimaryKeyConstraint("movie_id", name="pk_movie_details"),
    )
    op.create_index("ix_movie_details_imdb_id", "movie_details", ["imdb_id"])
    op.create_index("ix_movie_details_slug", "movie_details", ["slug"])
    op.create_table(
        "movie_providers",
        sa.Column("movie_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("region", sa.String(length=2), server_default="US", nullable=False),
        sa.Column("providers", postgresql.JSONB(astext_type=sa.Text()), server_default="{}", nullable=False),
        _ts("refreshed_at"),
        sa.PrimaryKeyConstraint("movie_id", "region", name="pk_movie_providers"),
    )
    op.create_table(
        "omdb_ratings",
        sa.Column("imdb_id", sa.String(length=16), nullable=False),
        sa.Column("imdb_rating", sa.Float(), nullable=True),
        sa.Column("imdb_votes", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        _ts("fetched_at"),
        sa.PrimaryKeyConstraint("imdb_id", name="pk_omdb_ratings"),
    )
    op.create_table(
        "user_settings",
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=True),
        sa.Column("photo_url", sa.Text(), nullable=True),
        sa.Column("services", postgresql.ARRAY(sa.Integer()), server_default="{}", nullable=False),
        sa.Column("theme", sa.String(length=8), server_default="dark", nullable=False),
        sa.Column("trailer_autoplay", sa.Boolean(), server_default="true", nullable=False),
        sa.Column("trailer_sound", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("guest_synced", sa.Boolean(), server_default="false", nullable=False),
        _ts("updated_at"),
        _user_fk("user_settings"),
        sa.PrimaryKeyConstraint("user_id", name="pk_user_settings"),
    )
    op.create_table(
        "saved_movies",
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("movie_id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=16), server_default="manual", nullable=False),
        _ts("created_at"),
        _user_fk("saved_movies"),
        _movie_fk("saved_movies"),
        sa.PrimaryKeyConstraint("user_id", "movie_id", name="pk_saved_movies"),
    )
    op.create_table(
        "matches",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("movie_id", sa.Integer(), nullable=False),
        sa.Column("moods", postgresql.ARRAY(sa.String(length=20)), nullable=False),
        sa.Column("feeling", sa.String(length=20), nullable=True),
        sa.Column("match_percent", sa.Integer(), nullable=False),
        _ts("created_at"),
        _user_fk("matches"),
        _movie_fk("matches"),
        sa.PrimaryKeyConstraint("id", name="pk_matches"),
    )
    op.create_index("ix_matches_user_id_created_at", "matches", ["user_id", "created_at"])
    op.create_table(
        "seen_ratings",
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("movie_id", sa.Integer(), nullable=False),
        sa.Column("rating", seen_rating, nullable=True),
        _ts("created_at"),
        _user_fk("seen_ratings"),
        _movie_fk("seen_ratings"),
        sa.PrimaryKeyConstraint("user_id", "movie_id", name="pk_seen_ratings"),
    )
    op.create_table(
        "shares",
        sa.Column("token", sa.String(length=24), nullable=False),
        sa.Column("movie_id", sa.Integer(), nullable=False),
        sa.Column("moods", postgresql.ARRAY(sa.String(length=20)), nullable=False),
        sa.Column("match_percent", sa.Integer(), nullable=False),
        _ts("created_at"),
        _movie_fk("shares"),
        sa.PrimaryKeyConstraint("token", name="pk_shares"),
    )


def downgrade() -> None:
    """Drop the app tables (the 0001 tables are untouched)."""
    op.drop_table("shares")
    op.drop_table("seen_ratings")
    op.drop_index("ix_matches_user_id_created_at", table_name="matches")
    op.drop_table("matches")
    op.drop_table("saved_movies")
    op.drop_table("user_settings")
    op.drop_table("omdb_ratings")
    op.drop_table("movie_providers")
    op.drop_index("ix_movie_details_slug", table_name="movie_details")
    op.drop_index("ix_movie_details_imdb_id", table_name="movie_details")
    op.drop_table("movie_details")
    seen_rating.drop(op.get_bind(), checkfirst=True)
