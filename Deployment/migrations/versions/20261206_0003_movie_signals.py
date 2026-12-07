"""Complexity keyword signal on movies (contract D1): ``complexity_kw_score`` and ``mindbend_flag``.

Additive and nullable: code that does not know the columns keeps working, and the API falls back to computing the
signal from the TMDB keywords in ``movie_details`` while they are empty.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-06
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the two signal columns."""
    op.add_column("movies", sa.Column("complexity_kw_score", sa.Float(), nullable=True))
    op.add_column("movies", sa.Column("mindbend_flag", sa.Boolean(), nullable=True))


def downgrade() -> None:
    """Drop them."""
    op.drop_column("movies", "mindbend_flag")
    op.drop_column("movies", "complexity_kw_score")
