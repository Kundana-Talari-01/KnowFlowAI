
from datetime import datetime, timezone
import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.core.config import settings
from app.models.conversation import Conversation
from app.models.chat_message import ChatMessage
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.retrieval_service import search_hybrid_chunks
from app.services.answer_service import (
    GeminiGenerationError,
    generate_grounded_answer,
    generate_conversation_title,
)
from app.services.query_rewrite_service import rewrite_query


router = APIRouter(
    prefix="/api/v1/chat",
    tags=["Chat"],
)
logger = logging.getLogger(__name__)


def _request_correlation_id() -> str:
    return uuid.uuid4().hex


def _log_chat_event(
    event: str,
    *,
    correlation_id: str,
    conversation_id: int | None,
    request_started: float,
    stage_started: float | None = None,
    **attributes,
) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "correlation_id": correlation_id,
        "conversation_id": conversation_id,
        "elapsed_ms": round((time.perf_counter() - request_started) * 1000),
    }
    if stage_started is not None:
        record["stage_elapsed_ms"] = round(
            (time.perf_counter() - stage_started) * 1000
        )
    record.update(attributes)
    logger.info(json.dumps(record, separators=(",", ":"), sort_keys=True))


@router.post("", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
):
    request_started = time.perf_counter()
    correlation_id = _request_correlation_id()
    conversation_id = request.conversation_id
    current_stage = "request_received"
    current_stage_started = request_started
    _log_chat_event(
        "chat.request.received",
        correlation_id=correlation_id,
        conversation_id=conversation_id,
        request_started=request_started,
        stage_started=request_started,
    )

    try:
        # Step 1: Find the requested conversation
        current_stage = "conversation_load"
        stage_started = time.perf_counter()
        current_stage_started = stage_started
        conversation = db.get(
            Conversation,
            request.conversation_id,
        )
        _log_chat_event(
            "chat.conversation.loaded",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=stage_started,
            found=conversation is not None,
        )

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )
        # Check whether this is the first message
        is_first_message = (
            db.query(ChatMessage)
            .filter(ChatMessage.conversation_id == conversation.id)
            .first()
            is None
        )


        # Retrieve previous conversation messages
        current_stage = "conversation_history_load"
        stage_started = time.perf_counter()
        current_stage_started = stage_started
        previous_messages = (
            db.query(ChatMessage)
            .filter(ChatMessage.conversation_id == conversation.id)
            .order_by(ChatMessage.created_at.asc())
            .all()
        )

        conversation_history = [
             {
               "role": message.role,
               "content": message.content,
             }
             for message in previous_messages
        ]
        _log_chat_event(
            "chat.conversation_history.loaded",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=stage_started,
            message_count=len(previous_messages),
        )

        # Shadow mode only: record the rewrite outcome, but keep the original
        # question as the authoritative retrieval query.
        if settings.QUERY_REWRITING_ENABLED:
            rewrite_query(
                question=request.question,
                conversation_history=conversation_history,
                correlation_id=correlation_id,
            )

        # Step 2: Save the user's question
        user_message = ChatMessage(
            conversation_id=conversation.id,
            role="user",
            content=request.question,
        )

        current_stage = "user_message_flush"
        stage_started = time.perf_counter()
        current_stage_started = stage_started
        db.add(user_message)
        db.flush()
        _log_chat_event(
            "chat.user_message.flushed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=stage_started,
        )

        # Step 3: Retrieve relevant document chunks
        current_stage = "hybrid_retrieval"
        stage_started = time.perf_counter()
        current_stage_started = stage_started
        _log_chat_event(
            "chat.hybrid_retrieval.started",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
        )
        retrieved_chunks = search_hybrid_chunks(
            db=db,
            query=request.question,
            top_k=request.top_k,
            document_id=request.document_id,
        )
        _log_chat_event(
            "chat.hybrid_retrieval.completed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=stage_started,
            result_count=len(retrieved_chunks),
        )

        # Step 4: Generate the answer using Gemini
        current_stage = "answer_generation"
        stage_started = time.perf_counter()
        current_stage_started = stage_started
        _log_chat_event(
            "chat.answer_generation.started",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
        )
        result = generate_grounded_answer(
            question=request.question,
            retrieved_chunks=retrieved_chunks,
            conversation_history=conversation_history,
        )
        _log_chat_event(
            "chat.answer_generation.completed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=stage_started,
        )
        # Step 4.1: Generate a title for the first message
        if is_first_message and conversation.title == "New conversation":
            current_stage = "title_generation"
            stage_started = time.perf_counter()
            current_stage_started = stage_started
            _log_chat_event(
                "chat.title_generation.started",
                correlation_id=correlation_id,
                conversation_id=conversation_id,
                request_started=request_started,
            )
            try:
                conversation.title = generate_conversation_title(
                    request.question
                )
            except GeminiGenerationError as error:
                _log_chat_event(
                    "chat.title_generation.failed",
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    request_started=request_started,
                    stage_started=stage_started,
                    error_class=type(error).__name__,
                    provider_code=error.provider_code,
                    provider_status=error.provider_status,
                )
                # Keep the chat usable if only title generation fails.
                conversation.title = request.question[:60]
                title_outcome = "fallback"
            except ValueError as error:
                _log_chat_event(
                    "chat.title_generation.failed",
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    request_started=request_started,
                    stage_started=stage_started,
                    error_class=type(error).__name__,
                )
                conversation.title = request.question[:60]
                title_outcome = "fallback"
            else:
                title_outcome = "generated"
            _log_chat_event(
                "chat.title_generation.completed",
                correlation_id=correlation_id,
                conversation_id=conversation_id,
                request_started=request_started,
                stage_started=stage_started,
                outcome=title_outcome,
            )

        # Step 5: Save Gemini's answer
        assistant_message = ChatMessage(
            conversation_id=conversation.id,
            role="assistant",
            content=result["answer"],
        )

        db.add(assistant_message)

        # Step 6: Update conversation timestamp
        conversation.updated_at = datetime.now(timezone.utc)

        # Step 7: Commit both messages together
        current_stage = "database_commit"
        stage_started = time.perf_counter()
        current_stage_started = stage_started
        _log_chat_event(
            "chat.database_commit.started",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
        )
        db.commit()
        _log_chat_event(
            "chat.database_commit.completed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=stage_started,
        )

        db.refresh(user_message)
        db.refresh(assistant_message)

        # Step 8: Return the answer and references
        response_payload = {
            "conversation_id": conversation.id,
            "user_message_id": user_message.id,
            "assistant_message_id": assistant_message.id,
            "answer": result["answer"],
            "sources": result["sources"],
        }
        _log_chat_event(
            "chat.request.completed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            source_count=len(result["sources"]),
        )
        return response_payload

    except HTTPException as error:
        db.rollback()
        _log_chat_event(
            "chat.request.failed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=current_stage_started,
            stage=current_stage,
            error_class=type(error).__name__,
            http_status=error.status_code,
        )
        raise

    except ValueError as error:
        db.rollback()
        _log_chat_event(
            "chat.request.failed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=current_stage_started,
            stage=current_stage,
            error_class=type(error).__name__,
            http_status=400,
        )
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except GeminiGenerationError as error:
        db.rollback()
        _log_chat_event(
            "chat.request.failed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=current_stage_started,
            stage=current_stage,
            error_class=type(error).__name__,
            http_status=error.http_status_code,
            provider_code=error.provider_code,
            provider_status=error.provider_status,
        )
        raise HTTPException(
            status_code=error.http_status_code,
            detail=error.public_detail,
        ) from error

    except Exception as error:
        db.rollback()
        _log_chat_event(
            "chat.request.failed",
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            request_started=request_started,
            stage_started=current_stage_started,
            stage=current_stage,
            error_class=type(error).__name__,
            http_status=500,
        )
        raise HTTPException(
            status_code=500,
            detail="Chat processing failed unexpectedly. Please retry.",
        ) from None
