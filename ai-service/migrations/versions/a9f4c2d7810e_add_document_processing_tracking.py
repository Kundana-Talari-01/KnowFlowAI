"""add document processing tracking

Revision ID: a9f4c2d7810e
Revises: e21398836fde
Create Date: 2026-11-30 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a9f4c2d7810e"
down_revision: Union[str, Sequence[str], None] = "e21398836fde"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("processing_started_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("processing_error", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("documents", "processing_error")
    op.drop_column("documents", "processing_started_at")
