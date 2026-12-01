
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.document import Document
from app.schemas.document import DocumentUploadResponse
from app.services.document_ingestion import process_document


router = APIRouter(prefix="/documents", tags=["Documents"])

BASE_DIR = Path(__file__).resolve().parents[3]
UPLOAD_DIR = BASE_DIR / "storage" / "uploads"

# PDF only for this ingestion milestone.
ALLOWED_EXTENSIONS = {".pdf"}
MAX_FILE_SIZE = 20 * 1024 * 1024


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process a PDF",
    description=(
        "Stores the PDF, extracts page-aware chunks, generates 768-dimensional "
        "embeddings, and persists them in pgvector. If processing fails, the "
        "document and uploaded file remain available with status `failed` for retry."
    ),
)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    original_filename = Path(file.filename or "").name
    file_extension = Path(original_filename).suffix.lower()

    if not original_filename:
        raise HTTPException(400, "Filename is required.")

    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            "Only PDF files are supported for now.",
        )

    file_content = await file.read(MAX_FILE_SIZE + 1)

    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(413, "File size must not exceed 20 MB.")

    if not file_content:
        raise HTTPException(400, "Uploaded file is empty.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    stored_filename = f"{uuid4().hex}{file_extension}"
    stored_path = UPLOAD_DIR / stored_filename

    try:
        stored_path.write_bytes(file_content)

        document = Document(
            filename=original_filename,
            file_type="pdf",
            file_path=str(stored_path),
            status="uploaded",
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        process_document(db, document.id)
        db.refresh(document)
        return document
    except Exception as error:
        db.rollback()
        # Remove an unreferenced file if persistence failed before the
        # document record was created. Keep it once a record exists so that
        # failed processing can be retried.
        if stored_path.exists() and not db.query(Document).filter(
            Document.file_path == str(stored_path)
        ).first():
            stored_path.unlink()
        raise HTTPException(
            status_code=500,
            detail="Document upload could not be saved.",
        ) from error

    finally:
        await file.close()


@router.get(
    "/{document_id}",
    response_model=DocumentUploadResponse,
    summary="Get document processing status",
)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
):
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


@router.post(
    "/{document_id}/process",
    response_model=DocumentUploadResponse,
    summary="Retry document processing",
    description=(
        "Retries extraction or embedding for an incomplete document. Completed "
        "embeddings are retained and skipped; a recent active processing attempt "
        "is not started a second time."
    ),
)
def retry_document_processing(
    document_id: int,
    db: Session = Depends(get_db),
):
    try:
        document = process_document(db, document_id)
    except ValueError as error:
        if str(error) == "Document not found.":
            raise HTTPException(status_code=404, detail=str(error)) from error
        raise HTTPException(status_code=500, detail="Document processing failed.") from error
    except Exception as error:
        raise HTTPException(status_code=500, detail="Document processing failed.") from error
    return document
