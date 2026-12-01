import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi import UploadFile
from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.document_ingestion import process_document


@compiles(JSONB, "sqlite")
def compile_jsonb_for_sqlite(_type, _compiler, **_kwargs):
    return "JSON"


class DocumentIngestionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine, expire_on_commit=False)
        self.pdf_path = Path(self.temp_dir.name) / "source.pdf"

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Learner support is available Monday through Friday.")
        pdf.save(self.pdf_path)
        pdf.close()

        self.document = Document(
            filename="source.pdf",
            file_type="pdf",
            file_path=str(self.pdf_path),
            status="uploaded",
        )
        self.session.add(self.document)
        self.session.commit()
        self.session.refresh(self.document)

    def tearDown(self):
        self.session.close()
        self.engine.dispose()
        self.temp_dir.cleanup()

    @staticmethod
    def embedding(_text, task_type):
        assert task_type == "RETRIEVAL_DOCUMENT"
        return [1.0] + [0.0] * 767

    def test_pdf_is_extracted_chunked_embedded_and_persisted(self):
        from app.api.routes.documents import upload_document

        with patch(
            "app.services.embedding_pipeline.generate_embedding",
            side_effect=self.embedding,
        ) as generate:
            # Exercise the upload endpoint's direct connection to ingestion.
            self.session.delete(self.document)
            self.session.commit()
            upload_dir = Path(self.temp_dir.name) / "uploads"
            with patch("app.api.routes.documents.UPLOAD_DIR", upload_dir):
                result = asyncio.run(
                    upload_document(
                        UploadFile(
                            filename="source.pdf",
                            file=io.BytesIO(self.pdf_path.read_bytes()),
                        ),
                        self.session,
                    )
                )

        self.assertEqual(result.status, "processed")
        self.assertIsNone(result.processing_error)
        chunks = self.session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == result.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page_number, 1)
        self.assertEqual(chunks[0].extra_metadata["source_type"], "pdf")
        self.assertEqual(chunks[0].extra_metadata["page_number"], 1)
        self.assertEqual(len(chunks[0].embedding), 768)
        self.assertEqual(generate.call_count, 1)

        # A retry of a completed document is idempotent.
        process_document(self.session, result.id)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(
            self.session.scalar(
                select(DocumentChunk.id).where(
                    DocumentChunk.document_id == result.id
                ).limit(1)
            ),
            chunks[0].id,
        )

    def test_failed_embedding_keeps_chunks_and_retry_resumes_missing_vectors(self):
        pdf = pymupdf.open()
        first_page = pdf.new_page()
        first_page.insert_text((72, 72), "First page source content.")
        second_page = pdf.new_page()
        second_page.insert_text((72, 72), "Second page source content.")
        replacement_pdf = Path(self.temp_dir.name) / "two-pages.pdf"
        pdf.save(replacement_pdf)
        pdf.close()
        replacement_pdf.replace(self.pdf_path)

        original_embedding = self.embedding
        generated = 0

        def fail_on_second_chunk(text, task_type):
            nonlocal generated
            generated += 1
            if generated == 2:
                raise RuntimeError("provider unavailable")
            return original_embedding(text, task_type)

        with patch(
            "app.services.embedding_pipeline.generate_embedding",
            side_effect=fail_on_second_chunk,
        ):
            failed = process_document(self.session, self.document.id)

        self.assertEqual(failed.status, "failed")
        self.assertIn("Embedding generation failed", failed.processing_error)
        self.assertTrue(self.pdf_path.exists())
        chunks_before_retry = self.session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == self.document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        self.assertEqual(len(chunks_before_retry), 2)
        self.assertEqual(chunks_before_retry[0].page_number, 1)
        self.assertEqual(chunks_before_retry[1].page_number, 2)
        self.assertEqual(len(chunks_before_retry[0].embedding), 768)
        self.assertIsNone(chunks_before_retry[1].embedding)

        with patch(
            "app.services.embedding_pipeline.generate_embedding",
            side_effect=self.embedding,
        ) as generate:
            retried = process_document(self.session, self.document.id)

        self.assertEqual(retried.status, "processed")
        self.assertIsNone(retried.processing_error)
        self.assertEqual(generate.call_count, 1)
        chunks_after_retry = self.session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == self.document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        self.assertEqual(len(chunks_after_retry), 2)
        self.assertTrue(all(len(chunk.embedding) == 768 for chunk in chunks_after_retry))

    def test_invalid_embedding_dimension_marks_document_failed(self):
        with patch(
            "app.services.embedding_pipeline.generate_embedding",
            return_value=[0.1] * 767,
        ):
            failed = process_document(self.session, self.document.id)

        self.assertEqual(failed.status, "failed")
        self.assertIn("Embedding generation failed", failed.processing_error)
        chunk = self.session.scalar(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == self.document.id)
            .order_by(DocumentChunk.chunk_index)
        )
        self.assertIsNone(chunk.embedding)


if __name__ == "__main__":
    unittest.main()
