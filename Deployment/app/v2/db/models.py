"""Tables of the VibeSpace application database (Postgres 15 + pgvector).

Schema changes go through Alembic (``Deployment/migrations``); an integration test checks that these models and
the migrations agree. Personal data is limited to ``users.display_name`` and the Firebase uid;
``DELETE /v2/me`` removes a user and, through ``ON DELETE CASCADE``, everything that belongs to them.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

DNA_DIM = 12
TOWER_DIM = 64
NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

swipe_action = Enum("like", "love", "skip", name="swipe_action")
room_status = Enum("open", "closed", name="room_status")


class Base(DeclarativeBase):
    """Declarative base with stable constraint names (so migrations can refer to them)."""

    metadata = MetaData(naming_convention=NAMING)


def _now() -> Any:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class User(Base):
    """A signed-in person (created on their first authenticated call)."""

    __tablename__ = "users"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    firebase_uid: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = _now()


class Profile(Base):
    """Long-term taste: running mean of the DNA of liked / loved movies."""

    __tablename__ = "profiles"
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    profile_dna: Mapped[Any | None] = mapped_column(Vector(DNA_DIM))
    n_likes: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    updated_at: Mapped[datetime] = _now()


class Movie(Base):
    """One catalog movie with its Movie DNA (and two-tower vector once Part 3 publishes one)."""

    __tablename__ = "movies"
    movie_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    year: Mapped[int | None] = mapped_column(Integer)
    language: Mapped[str | None] = mapped_column(String(16))
    genres: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, server_default="{}")
    runtime: Mapped[float | None] = mapped_column(Float)
    popularity: Mapped[float | None] = mapped_column(Float)
    vote_average: Mapped[float | None] = mapped_column(Float)
    vote_count: Mapped[float | None] = mapped_column(Float)
    poster_path: Mapped[str | None] = mapped_column(Text)
    trailer_key: Mapped[str | None] = mapped_column(Text)
    has_dna_labels: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    dna: Mapped[Any | None] = mapped_column(Vector(DNA_DIM))
    dna_source: Mapped[str | None] = mapped_column(String(16))
    tower_vec: Mapped[Any | None] = mapped_column(Vector(TOWER_DIM))
    catalog_version: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_at: Mapped[datetime] = _now()

    __table_args__ = (
        Index(
            "ix_movies_dna_hnsw",
            "dna",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"dna": "vector_l2_ops"},
        ),
        Index(
            "ix_movies_tower_vec_hnsw",
            "tower_vec",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"tower_vec": "vector_ip_ops"},
        ),
    )


class Session(Base):
    """A solo swiping session (its live state is in Redis; this row is the durable record)."""

    __tablename__ = "sessions"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    mood: Mapped[str] = mapped_column(String(40), nullable=False)
    current_mood: Mapped[str | None] = mapped_column(String(40))
    filters: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    started_at: Mapped[datetime] = _now()


class Swipe(Base):
    """One swipe in a solo session (one per movie per session)."""

    __tablename__ = "swipes"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), nullable=False)
    action: Mapped[str] = mapped_column(swipe_action, nullable=False)
    mood: Mapped[str | None] = mapped_column(String(40))
    created_at: Mapped[datetime] = _now()

    __table_args__ = (
        UniqueConstraint("session_id", "movie_id", name="uq_swipes_session_movie"),
        Index("ix_swipes_user_id_id", "user_id", "id"),
    )


class Room(Base):
    """A group room: members swipe independently, results use the fairness score."""

    __tablename__ = "rooms"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code: Mapped[str] = mapped_column(String(12), unique=True, nullable=False)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    mood: Mapped[str] = mapped_column(String(40), nullable=False)
    current_mood: Mapped[str | None] = mapped_column(String(40))
    filters: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default="{}")
    status: Mapped[str] = mapped_column(room_status, nullable=False, server_default="open")
    created_at: Mapped[datetime] = _now()


class RoomMember(Base):
    """Membership of a user in a room."""

    __tablename__ = "room_members"
    room_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("rooms.id", ondelete="CASCADE"), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    joined_at: Mapped[datetime] = _now()


class RoomSwipe(Base):
    """One swipe of a member in a room (one per movie per member)."""

    __tablename__ = "room_swipes"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    room_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("rooms.id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.movie_id"), nullable=False)
    action: Mapped[str] = mapped_column(swipe_action, nullable=False)
    created_at: Mapped[datetime] = _now()

    __table_args__ = (UniqueConstraint("room_id", "user_id", "movie_id", name="uq_room_swipes_member_movie"),)


class CatalogVersion(Base):
    """One loaded catalog (sources, sizes, content hash); exactly one row has ``is_current``."""

    __tablename__ = "catalog_versions"
    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = _now()
    n_movies: Mapped[int] = mapped_column(Integer, nullable=False)
    n_with_dna: Mapped[int] = mapped_column(Integer, nullable=False)
    n_with_tower: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    catalog_source: Mapped[str] = mapped_column(Text, nullable=False)
    dna_source: Mapped[str] = mapped_column(Text, nullable=False)
    dna_model_version: Mapped[str | None] = mapped_column(String(80))
    tower_version: Mapped[str | None] = mapped_column(String(80))
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
