
from sqlalchemy import func, literal_column, select
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.services.embedding_service import generate_embedding


def search_similar_chunks(
    db: Session,
    query: str,
    top_k: int = 3,
    document_id: int | None = None,
    *,
    _allow_candidate_pool: bool = False,
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    max_top_k = 100 if _allow_candidate_pool else 20
    if not 1 <= top_k <= max_top_k:
        raise ValueError(f"top_k must be between 1 and {max_top_k}.")

    query_vector = generate_embedding(
        query,
        task_type="RETRIEVAL_QUERY",
    )

    distance = DocumentChunk.embedding.cosine_distance(
        query_vector
    ).label("cosine_distance")

    statement = (
        select(DocumentChunk, distance)
        .where(DocumentChunk.embedding.is_not(None))
    )

    if document_id is not None:
        statement = statement.where(
            DocumentChunk.document_id == document_id
        )

    statement = (
        statement
        .order_by(distance.asc())
        .limit(top_k)
    )

    results = db.execute(statement).all()

    return [
        {
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.page_number,
            "content": chunk.content,
            "cosine_distance": float(score),
        }
        for chunk, score in results
    ]


def search_full_text_chunks(
    db: Session,
    query: str,
    top_k: int = 3,
    document_id: int | None = None,
    *,
    _allow_candidate_pool: bool = False,
) -> list[dict]:
    """Search chunk content with PostgreSQL English full-text search."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    max_top_k = 100 if _allow_candidate_pool else 20
    if not 1 <= top_k <= max_top_k:
        raise ValueError(f"top_k must be between 1 and {max_top_k}.")

    # Keep this expression identical to ix_document_chunks_content_fts_en.
    text_vector = func.to_tsvector(
        literal_column("'english'"),
        DocumentChunk.content,
    )
    text_query = func.websearch_to_tsquery(
        literal_column("'english'"),
        query,
    )
    lexical_score = func.ts_rank_cd(
        text_vector,
        text_query,
    ).label("lexical_score")

    statement = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.content,
            DocumentChunk.chunk_index,
            DocumentChunk.page_number,
            lexical_score,
        )
        .where(text_vector.op("@@")(text_query))
    )

    if document_id is not None:
        statement = statement.where(
            DocumentChunk.document_id == document_id
        )

    statement = (
        statement
        .order_by(lexical_score.desc(), DocumentChunk.id.asc())
        .limit(top_k)
    )

    results = db.execute(statement).all()

    return [
        {
            "chunk_id": chunk_id,
            "document_id": found_document_id,
            "content": content,
            "chunk_index": chunk_index,
            "page_number": page_number,
            "lexical_score": float(score),
        }
        for (
            chunk_id,
            found_document_id,
            content,
            chunk_index,
            page_number,
            score,
        ) in results
    ]


def search_hybrid_chunks(
    db: Session,
    query: str,
    top_k: int = 3,
    document_id: int | None = None,
    rrf_k: int = 60,
) -> list[dict]:
    """Fuse vector and full-text rankings with Reciprocal Rank Fusion."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")
    if not isinstance(rrf_k, int) or rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    candidate_pool = min(max(4 * top_k, 20), 100)
    vector_results = search_similar_chunks(
        db,
        query,
        top_k=candidate_pool,
        document_id=document_id,
        _allow_candidate_pool=True,
    )
    lexical_results = search_full_text_chunks(
        db,
        query,
        top_k=candidate_pool,
        document_id=document_id,
        _allow_candidate_pool=True,
    )

    fused: dict[int, dict] = {}

    def add_ranked_results(results: list[dict], rank_field: str) -> None:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]
            entry = fused.setdefault(
                chunk_id,
                {
                    key: value
                    for key, value in result.items()
                    if key not in {"cosine_distance", "lexical_score"}
                },
            )
            # Keep useful retriever-specific scores when a result is shared.
            for score_field in ("cosine_distance", "lexical_score"):
                if score_field in result:
                    entry[score_field] = result[score_field]
            entry[rank_field] = rank
            entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1 / (rrf_k + rank)

    add_ranked_results(vector_results, "vector_rank")
    add_ranked_results(lexical_results, "lexical_rank")

    for entry in fused.values():
        entry.setdefault("vector_rank", None)
        entry.setdefault("lexical_rank", None)

    ordered = sorted(
        fused.values(),
        key=lambda entry: (
            -entry["rrf_score"],
            min(
                rank
                for rank in (entry["vector_rank"], entry["lexical_rank"])
                if rank is not None
            ),
            entry["chunk_id"],
        ),
    )
    return ordered[:top_k]
