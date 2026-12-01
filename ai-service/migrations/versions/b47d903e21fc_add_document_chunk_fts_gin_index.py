"""add English full-text GIN index for document chunks

Revision ID: b47d903e21fc
Revises: a9f4c2d7810e
Create Date: 2026-11-30 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "b47d903e21fc"
down_revision: Union[str, Sequence[str], None] = "a9f4c2d7810e"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


INDEX_NAME = "ix_document_chunks_content_fts_en"


def _existing_index_state(connection):
    return connection.execute(
        sa.text(
            """
            SELECT index_class.relname,
                   table_class.relname AS table_name,
                   index_data.indisvalid,
                   index_data.indisready,
                   pg_get_indexdef(index_class.oid) AS index_definition
            FROM pg_class AS index_class
            JOIN pg_namespace AS index_schema
              ON index_schema.oid = index_class.relnamespace
            JOIN pg_index AS index_data
              ON index_data.indexrelid = index_class.oid
            JOIN pg_class AS table_class
              ON table_class.oid = index_data.indrelid
            JOIN pg_namespace AS table_schema
              ON table_schema.oid = table_class.relnamespace
            WHERE index_schema.nspname = current_schema()
              AND index_class.relname = :index_name
              AND table_schema.nspname = current_schema()
            """
        ),
        {"index_name": INDEX_NAME},
    ).mappings().one_or_none()


def _is_expected_index(index_state) -> bool:
    definition = " ".join(index_state["index_definition"].lower().split())
    definition = definition.replace('"', "").replace("::regconfig", "")
    return (
        index_state["relname"] == INDEX_NAME
        and index_state["table_name"] == "document_chunks"
        and index_state["indisvalid"]
        and index_state["indisready"]
        and "using gin" in definition
        and "to_tsvector('english', content)" in definition
    )


def upgrade() -> None:
    connection = op.get_bind()
    existing_index = _existing_index_state(connection)

    if existing_index is not None:
        if not existing_index["indisvalid"] or not existing_index["indisready"]:
            raise RuntimeError(
                f"Index {INDEX_NAME} is invalid or not ready, possibly from a "
                "failed concurrent build. Inspect it first; if confirmed invalid, "
                "drop only that index with DROP INDEX CONCURRENTLY, then rerun "
                "the migration. Existing table data is unaffected."
            )
        if not _is_expected_index(existing_index):
            raise RuntimeError(
                f"Index {INDEX_NAME} already exists with an unexpected definition. "
                "Inspect pg_index/pg_get_indexdef before "
                "taking action; do not reset the database."
            )
        # Handles a successful concurrent build if Alembic did not get to stamp
        # the revision before the process stopped.
        return

    # CREATE INDEX CONCURRENTLY cannot run inside Alembic's transaction.
    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY ix_document_chunks_content_fts_en "
            "ON document_chunks USING GIN "
            "(to_tsvector('english', content))"
        )


def downgrade() -> None:
    # DROP INDEX CONCURRENTLY also requires an autocommit block.
    with op.get_context().autocommit_block():
        op.execute(
            "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_content_fts_en"
        )
