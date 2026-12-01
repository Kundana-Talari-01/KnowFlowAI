
import pymupdf


def extract_pdf_pages(file_path: str) -> list[dict]:
    """
    Extract text from each page of a PDF.
    Page numbers start from 1.
    """
    extracted_pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                extracted_pages.append({
                    "page_number": page_number,
                    "text": text,
                })

    return extracted_pages


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[str]:
    """
    Split text into overlapping character-based chunks.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to end at a word boundary.
        if end < len(text):
            boundary = text.rfind(" ", start + int(chunk_size * 0.75), end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def process_pdf(file_path: str) -> list[dict]:
    """
    Extract PDF text and create chunks while preserving page numbers.
    """
    pages = extract_pdf_pages(file_path)

    all_chunks = []
    chunk_index = 0

    for page in pages:
        page_chunks = split_text_into_chunks(page["text"])

        for chunk in page_chunks:
            all_chunks.append({
                "chunk_index": chunk_index,
                "page_number": page["page_number"],
                "content": chunk,
                "metadata": {
                    "source_type": "pdf",
                    "page_number": page["page_number"],
                },
            })

            chunk_index += 1

    return all_chunks
