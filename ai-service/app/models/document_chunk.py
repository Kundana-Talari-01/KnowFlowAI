
from sqlalchemy import ForeignKey, Index, Integer, Text, func, literal_column
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector

from app.db.base import Base


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        Index(
            "ix_document_chunks_content_fts_en",
            func.to_tsvector(
                literal_column("'english'"),
                literal_column("content"),
            ),
            postgresql_using="gin",
        ).ddl_if(dialect="postgresql"),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )

    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    content: Mapped[str] = mapped_column(
        Text, nullable=False
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    page_number: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )

    extra_metadata: Mapped[dict] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        nullable=False,
    )

    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(768),
        nullable=True,
    )

    document = relationship(
        "Document",
        back_populates="chunks",
    )
