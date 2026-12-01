
import math
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.embedding_service import (
    EMBEDDING_DIMENSIONS,
    generate_embedding,
)


def generate_document_embeddings(
    db: Session,
    document_id: int,
) -> dict:
    processed_count = 0
    while True:
        # Lock and claim one missing vector at a time. Under PostgreSQL's
        # READ COMMITTED isolation, a concurrent worker rechecks this NULL
        # predicate after waiting for the row lock and won't embed it twice.
        chunk = db.scalar(
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.embedding.is_(None),
            )
            .order_by(DocumentChunk.chunk_index)
            .limit(1)
            .with_for_update()
        )

        if chunk is None:
            break

        try:
            vector = generate_embedding(
                chunk.content,
                task_type="RETRIEVAL_DOCUMENT",
            )

            if len(vector) != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"Expected {EMBEDDING_DIMENSIONS} dimensions, got {len(vector)}"
                )
            if not all(math.isfinite(value) for value in vector):
                raise ValueError("Embedding contains a non-finite value.")

            chunk.embedding = vector
            processed_count += 1

            # Persist each completed chunk. If a later provider call fails,
            # retries skip these vectors and resume at the first missing one.
            document = db.get(Document, document_id)
            if document is not None and document.status == "processing":
                document.processing_started_at = datetime.now(timezone.utc)

            db.commit()
        except Exception:
            db.rollback()
            raise

    return {
        "document_id": document_id,
        "processed_chunks": processed_count,
        "message": "Embeddings generated and stored successfully."
        if processed_count
        else "No chunks need embeddings.",
    }
