from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.document_processor import process_pdf
from app.services.embedding_pipeline import generate_document_embeddings


# A crashed request can be reclaimed after this interval. Successful vector
# writes refresh the lease, so long documents continue to be owned by the
# active processor.
PROCESSING_LEASE = timedelta(minutes=30)


def process_document(db: Session, document_id: int) -> Document:
    """Extract, chunk and embed a stored PDF, safely resuming missing work."""
    document = db.get(Document, document_id)
    if document is None:
        raise ValueError("Document not found.")

    chunks = db.scalars(
        select(DocumentChunk).where(
            DocumentChunk.document_id == document_id
        )
    ).all()
    if chunks and all(chunk.embedding is not None for chunk in chunks):
        if document.status != "processed" or document.processing_error:
            document.status = "processed"
            document.processing_started_at = None
            document.processing_error = None
            db.commit()
            db.refresh(document)
        return document

    now = datetime.now(timezone.utc)
    stale_before = now - PROCESSING_LEASE
    claim = db.execute(
        update(Document)
        .where(
            Document.id == document_id,
            or_(
                Document.status.in_(("uploaded", "failed")),
                Document.status == "processed",
                and_(
                    Document.status == "processing",
                    or_(
                        Document.processing_started_at.is_(None),
                        Document.processing_started_at < stale_before,
                    ),
                ),
            ),
        )
        .values(
            status="processing",
            processing_started_at=now,
            processing_error=None,
        )
    )
    db.commit()

    if claim.rowcount != 1:
        db.refresh(document)
        return document

    stage = "extraction"
    try:
        document = db.get(Document, document_id)
        if document is None:
            raise ValueError("Document not found.")

        stored_chunks = db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()

        if not stored_chunks:
            chunks = process_pdf(document.file_path)
            if not chunks:
                raise ValueError("No readable text found in the PDF.")

            for chunk in chunks:
                db.add(
                    DocumentChunk(
                        document_id=document_id,
                        content=chunk["content"],
                        chunk_index=chunk["chunk_index"],
                        page_number=chunk["page_number"],
                        extra_metadata=chunk["metadata"],
                    )
                )
            # Keep extraction results so a provider failure can retry without
            # recreating chunk rows or losing page/source metadata.
            db.commit()

        stage = "embedding"
        generate_document_embeddings(db, document_id)

        remaining = db.scalar(
            select(DocumentChunk.id)
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.embedding.is_(None),
            )
            .limit(1)
        )
        if remaining is not None:
            raise RuntimeError("Some document chunks remain unembedded.")

        document = db.get(Document, document_id)
        if document is None:
            raise ValueError("Document not found.")
        document.status = "processed"
        document.processing_started_at = None
        document.processing_error = None
        db.commit()
        db.refresh(document)
        return document

    except Exception as error:
        db.rollback()
        document = db.get(Document, document_id)
        if document is not None:
            document.status = "failed"
            document.processing_started_at = None
            if stage == "extraction" and isinstance(error, ValueError):
                document.processing_error = str(error)
            elif stage == "extraction":
                document.processing_error = (
                    "PDF extraction failed. Check the PDF and retry."
                )
            else:
                document.processing_error = (
                    "Embedding generation failed. Check provider availability and retry."
                )
            db.commit()
            db.refresh(document)
            return document
        raise
