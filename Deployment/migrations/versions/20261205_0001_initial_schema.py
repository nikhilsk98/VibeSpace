"""Initial API v2 schema: pgvector, users, profiles, movies, sessions, swipes, rooms, catalog versions.

Revision ID: 0001
Revises:
Create Date: 2026-12-05
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

swipe_action = postgresql.ENUM("like", "love", "skip", name="swipe_action", create_type=False)
room_status = postgresql.ENUM("open", "closed", name="room_status", create_type=False)


def _now() -> sa.Column:  # type: ignore[type-arg]
    return sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False)


def upgrade() -> None:
    """Create the extension, enums, tables and indexes."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    swipe_action.create(op.get_bind(), checkfirst=True)
    room_status.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "users",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("firebase_uid", sa.String(length=128), nullable=False),
        sa.Column("display_name", sa.String(length=200), nullable=True),
        _now(),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
        sa.UniqueConstraint("firebase_uid", name="uq_users_firebase_uid"),
    )
    op.create_table(
        "profiles",
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("profile_dna", Vector(12), nullable=True),
        sa.Column("n_likes", sa.Integer(), server_default="0", nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_profiles_user_id_users", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id", name="pk_profiles"),
    )
    op.create_table(
        "movies",
        sa.Column("movie_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("year", sa.Integer(), nullable=True),
        sa.Column("language", sa.String(length=16), nullable=True),
        sa.Column("genres", postgresql.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column("runtime", sa.Float(), nullable=True),
        sa.Column("popularity", sa.Float(), nullable=True),
        sa.Column("vote_average", sa.Float(), nullable=True),
        sa.Column("vote_count", sa.Float(), nullable=True),
        sa.Column("poster_path", sa.Text(), nullable=True),
        sa.Column("trailer_key", sa.Text(), nullable=True),
        sa.Column("has_dna_labels", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("dna", Vector(12), nullable=True),
        sa.Column("dna_source", sa.String(length=16), nullable=True),
        sa.Column("tower_vec", Vector(64), nullable=True),
        sa.Column("catalog_version", sa.String(length=64), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("movie_id", name="pk_movies"),
    )
    op.create_index(
        "ix_movies_dna_hnsw",
        "movies",
        ["dna"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"dna": "vector_l2_ops"},
    )
    op.create_index(
        "ix_movies_tower_vec_hnsw",
        "movies",
        ["tower_vec"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"tower_vec": "vector_ip_ops"},
    )
    op.create_table(
        "sessions",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("mood", sa.String(length=40), nullable=False),
        sa.Column("current_mood", sa.String(length=40), nullable=True),
        sa.Column("filters", postgresql.JSONB(astext_type=sa.Text()), server_default="{}", nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_sessions_user_id_users", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_sessions"),
    )
    op.create_index("ix_sessions_user_id", "sessions", ["user_id"])
    op.create_table(
        "swipes",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("session_id", sa.UUID(), nullable=False),
        sa.Column("movie_id", sa.Integer(), nullable=False),
        sa.Column("action", swipe_action, nullable=False),
        sa.Column("mood", sa.String(length=40), nullable=True),
        _now(),
        sa.ForeignKeyConstraint(["movie_id"], ["movies.movie_id"], name="fk_swipes_movie_id_movies"),
        sa.ForeignKeyConstraint(
            ["session_id"], ["sessions.id"], name="fk_swipes_session_id_sessions", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_swipes_user_id_users", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_swipes"),
        sa.UniqueConstraint("session_id", "movie_id", name="uq_swipes_session_movie"),
    )
    op.create_index("ix_swipes_user_id_id", "swipes", ["user_id", "id"])
    op.create_table(
        "rooms",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("code", sa.String(length=12), nullable=False),
        sa.Column("created_by", sa.UUID(), nullable=True),
        sa.Column("mood", sa.String(length=40), nullable=False),
        sa.Column("current_mood", sa.String(length=40), nullable=True),
        sa.Column("filters", postgresql.JSONB(astext_type=sa.Text()), server_default="{}", nullable=False),
        sa.Column("status", room_status, server_default="open", nullable=False),
        _now(),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"], name="fk_rooms_created_by_users", ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id", name="pk_rooms"),
        sa.UniqueConstraint("code", name="uq_rooms_code"),
    )
    op.create_table(
        "room_members",
        sa.Column("room_id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("joined_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["room_id"], ["rooms.id"], name="fk_room_members_room_id_rooms", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_room_members_user_id_users", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("room_id", "user_id", name="pk_room_members"),
    )
    op.create_table(
        "room_swipes",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("room_id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("movie_id", sa.Integer(), nullable=False),
        sa.Column("action", swipe_action, nullable=False),
        _now(),
        sa.ForeignKeyConstraint(["movie_id"], ["movies.movie_id"], name="fk_room_swipes_movie_id_movies"),
        sa.ForeignKeyConstraint(["room_id"], ["rooms.id"], name="fk_room_swipes_room_id_rooms", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_room_swipes_user_id_users", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_room_swipes"),
        sa.UniqueConstraint("room_id", "user_id", "movie_id", name="uq_room_swipes_member_movie"),
    )
    op.create_table(
        "catalog_versions",
        sa.Column("version", sa.String(length=64), nullable=False),
        _now(),
        sa.Column("n_movies", sa.Integer(), nullable=False),
        sa.Column("n_with_dna", sa.Integer(), nullable=False),
        sa.Column("n_with_tower", sa.Integer(), server_default="0", nullable=False),
        sa.Column("catalog_source", sa.Text(), nullable=False),
        sa.Column("dna_source", sa.Text(), nullable=False),
        sa.Column("dna_model_version", sa.String(length=80), nullable=True),
        sa.Column("tower_version", sa.String(length=80), nullable=True),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("is_current", sa.Boolean(), server_default="false", nullable=False),
        sa.PrimaryKeyConstraint("version", name="pk_catalog_versions"),
    )


def downgrade() -> None:
    """Drop everything this revision created (the database is dedicated to VibeSpace)."""
    op.drop_table("catalog_versions")
    op.drop_table("room_swipes")
    op.drop_table("room_members")
    op.drop_table("rooms")
    op.drop_index("ix_swipes_user_id_id", table_name="swipes")
    op.drop_table("swipes")
    op.drop_index("ix_sessions_user_id", table_name="sessions")
    op.drop_table("sessions")
    op.drop_index("ix_movies_tower_vec_hnsw", table_name="movies")
    op.drop_index("ix_movies_dna_hnsw", table_name="movies")
    op.drop_table("movies")
    op.drop_table("profiles")
    op.drop_table("users")
    room_status.drop(op.get_bind(), checkfirst=True)
    swipe_action.drop(op.get_bind(), checkfirst=True)
    op.execute("DROP EXTENSION IF EXISTS vector")
