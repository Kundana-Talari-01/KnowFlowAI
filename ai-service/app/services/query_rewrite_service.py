"""Conservative, retrieval-only Gemini query rewriting for shadow evaluation."""

from __future__ import annotations

import json
import logging
import re
import time

import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import settings
from app.services.answer_service import GENERATION_MODEL


MAX_REWRITE_LENGTH = 512
MAX_HISTORY_USER_TURNS = 4
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*(?:%|\b)")
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|without|cannot|can't|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|won't|wouldn't|shouldn't|mustn't|"
    r"neither|nor|except)\b",
    re.IGNORECASE,
)
_CONSTRAINT_RE = re.compile(
    r"\b(?:before|after|since|until|through|between|within|at least|"
    r"at most|no more than|less than|more than|exactly|only|unless|"
    r"minimum|maximum|older than|newer than)\b",
    re.IGNORECASE,
)
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
_PROPER_NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_QUOTED_RE = re.compile(r"(['\"])(.+?)\1")
_SAFE_STATUS_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
_SAFE_FIELD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.\[\]]{0,127}$")
_SAFE_FIELD_ROOTS = {
    "model", "contents", "config", "generationConfig", "generation_config",
    "systemInstruction", "system_instruction", "safetySettings",
    "safety_settings", "tools", "toolConfig", "tool_config",
    "responseMimeType", "response_mime_type", "responseSchema",
    "response_schema", "temperature", "candidateCount", "candidate_count",
    "maxOutputTokens", "max_output_tokens", "thinkingConfig", "thinking_config",
}

# Use the existing chat diagnostic logger so events are visible under the
# application's centralized logging setup. Never include question or rewrite text.
logger = logging.getLogger("app.api.routes.chat")


def _build_client(timeout_ms: int):
    """Create a separate Gemini client with a bounded, single-attempt request."""
    return genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(
                attempts=1,
                http_status_codes=[],
            ),
        ),
    )


_client = _build_client(settings.QUERY_REWRITE_TIMEOUT_MS)


def _log_event(
    event: str,
    *,
    correlation_id: str | None,
    duration_ms: int,
    failure_category: str | None = None,
    exception_class: str | None = None,
    provider_code: int | None = None,
    provider_status: str | None = None,
    invalid_argument_fields: list[str] | None = None,
) -> None:
    record = {
        "event": event,
        "correlation_id": correlation_id,
        "duration_ms": duration_ms,
    }
    if failure_category is not None:
        record["failure_category"] = failure_category
    if exception_class is not None:
        record["exception_class"] = exception_class
    if provider_code is not None:
        record["provider_code"] = provider_code
    if provider_status is not None:
        record["provider_status"] = provider_status
    if invalid_argument_fields:
        record["invalid_argument_fields"] = invalid_argument_fields
    logger.info(json.dumps(record, separators=(",", ":"), sort_keys=True))


def _safe_provider_status(error: genai_errors.APIError) -> str | None:
    status = getattr(error, "status", None)
    if isinstance(status, str) and _SAFE_STATUS_RE.fullmatch(status):
        return status
    return None


def _safe_provider_code(error: genai_errors.APIError) -> int | None:
    code = getattr(error, "code", None)
    if type(code) is int and 100 <= code <= 599:
        return code
    return None


def _invalid_argument_fields(error: genai_errors.APIError) -> list[str]:
    """Extract only sanitized field paths; never include provider descriptions."""
    if _safe_provider_code(error) != 400 or _safe_provider_status(error) != "INVALID_ARGUMENT":
        return []

    fields: set[str] = set()

    def visit(value: object, depth: int = 0) -> None:
        if depth > 6 or len(fields) >= 10:
            return
        if isinstance(value, dict):
            violations = value.get("fieldViolations", value.get("field_violations"))
            if isinstance(violations, list):
                for violation in violations:
                    if not isinstance(violation, dict):
                        continue
                    field_name = violation.get("field", violation.get("fieldName"))
                    if (
                        isinstance(field_name, str)
                        and len(field_name) <= 128
                        and _SAFE_FIELD_RE.fullmatch(field_name)
                        and field_name.split(".", 1)[0].split("[", 1)[0]
                        in _SAFE_FIELD_ROOTS
                    ):
                        fields.add(field_name)
            for child in value.values():
                visit(child, depth + 1)
        elif isinstance(value, list):
            for child in value:
                visit(child, depth + 1)

    visit(getattr(error, "details", None))
    return sorted(fields)[:10]


def _user_history_context(
    conversation_history: list[dict] | None,
) -> list[str]:
    """Use only recent user turns to resolve references, never assistant claims."""
    if not conversation_history:
        return []
    user_turns = [
        message.get("content", "")
        for message in conversation_history
        if message.get("role") == "user"
        and isinstance(message.get("content"), str)
        and message.get("content", "").strip()
    ]
    return user_turns[-MAX_HISTORY_USER_TURNS:]


def _protected_literals(text: str) -> set[str]:
    """Find numeric, quoted, acronym, and likely proper-name anchors."""
    values = {match.group(0).casefold() for match in _NUMBER_RE.finditer(text)}
    values.update(match.group(0).casefold() for match in _CONSTRAINT_RE.finditer(text))
    values.update(match.group(2).casefold() for match in _QUOTED_RE.finditer(text))
    values.update(match.group(0).casefold() for match in _ACRONYM_RE.finditer(text))
    for match in _PROPER_NAME_RE.finditer(text):
        # A sentence-initial capitalized word is not treated as an entity.
        if match.start() == 0 or text[match.start() - 1] in ".!?\n":
            continue
        values.add(match.group(0).casefold())
    return values


def _validate_rewrite(
    question: str,
    history_context: list[str],
    candidate: object,
) -> tuple[str | None, str | None]:
    if not isinstance(candidate, str):
        return None, "malformed_output"
    rewritten = candidate.strip()
    if not rewritten:
        return None, "empty_output"
    if len(rewritten) > MAX_REWRITE_LENGTH:
        return None, "output_too_long"
    if (
        "\n" in rewritten
        or "\r" in rewritten
        or "```" in rewritten
        or re.match(r"^(?:query|rewrite|answer)\s*:", rewritten, re.I)
        or not re.search(r"[A-Za-z0-9]", rewritten)
    ):
        return None, "malformed_output"

    original_negation = sorted(
        match.group(0).casefold() for match in _NEGATION_RE.finditer(question)
    )
    rewritten_negation = sorted(
        match.group(0).casefold() for match in _NEGATION_RE.finditer(rewritten)
    )
    if original_negation != rewritten_negation:
        return None, "protected_terms_changed"

    original_literals = _protected_literals(question)
    rewrite_literals = _protected_literals(rewritten)
    context_literals = set().union(
        *(_protected_literals(turn) for turn in history_context)
    ) if history_context else set()
    if not original_literals.issubset(rewrite_literals):
        return None, "protected_terms_changed"
    if not rewrite_literals.issubset(original_literals | context_literals):
        return None, "unsupported_entity_or_number"
    return rewritten, None


def _build_prompt(question: str, history_context: list[str]) -> str:
    prior_questions = "\n".join(
        f"- {turn}" for turn in history_context
    ) or "(none)"
    return f"""Rewrite the latest user question as one concise query for document retrieval.

Do not answer it. Do not add facts, entities, numbers, dates, constraints, or assumptions.
Preserve its exact intent, all entities, numbers, negation, and constraints.
Use prior user questions only to resolve references in the latest question. Do not use
prior assistant answers as facts. If a reference cannot be resolved from those questions,
return the latest question unchanged. Return only one query, on one line, with no label.

Prior user questions (reference resolution only):
{prior_questions}

Latest user question:
{question}
"""


def rewrite_query(
    question: str,
    conversation_history: list[dict] | None = None,
    *,
    correlation_id: str | None = None,
) -> str:
    """Return a validated retrieval query, falling back to the original question."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    started = time.perf_counter()
    _log_event(
        "chat.query_rewrite.attempted",
        correlation_id=correlation_id,
        duration_ms=0,
    )
    history_context = _user_history_context(conversation_history)

    try:
        response = _client.models.generate_content(
            model=GENERATION_MODEL,
            contents=_build_prompt(question, history_context),
            config=types.GenerateContentConfig(temperature=0.0),
        )
    except (httpx2.TimeoutException, TimeoutError) as error:
        return _fallback(
            question, correlation_id, started, "timeout",
            exception_class=type(error).__name__,
        )
    except genai_errors.ClientError as error:
        return _fallback(
            question, correlation_id, started, "provider_client_error",
            exception_class=type(error).__name__,
            provider_code=_safe_provider_code(error),
            provider_status=_safe_provider_status(error),
            invalid_argument_fields=_invalid_argument_fields(error),
        )
    except genai_errors.ServerError as error:
        return _fallback(
            question, correlation_id, started, "provider_server_error",
            exception_class=type(error).__name__,
            provider_code=_safe_provider_code(error),
            provider_status=_safe_provider_status(error),
        )
    except genai_errors.APIError as error:
        return _fallback(
            question, correlation_id, started, "provider_api_error",
            exception_class=type(error).__name__,
            provider_code=_safe_provider_code(error),
            provider_status=_safe_provider_status(error),
        )
    except httpx2.TransportError as error:
        return _fallback(
            question, correlation_id, started, "transport_error",
            exception_class=type(error).__name__,
        )
    except Exception as error:
        # No exception text is logged or returned to the client.
        return _fallback(
            question, correlation_id, started, "unexpected_local_error",
            exception_class=type(error).__name__,
        )

    rewritten, failure_category = _validate_rewrite(
        question,
        history_context,
        getattr(response, "text", None),
    )
    if failure_category is not None:
        return _fallback(question, correlation_id, started, failure_category)

    _log_event(
        "chat.query_rewrite.succeeded",
        correlation_id=correlation_id,
        duration_ms=round((time.perf_counter() - started) * 1000),
    )
    return rewritten


def _fallback(
    question: str,
    correlation_id: str | None,
    started: float,
    failure_category: str,
    *,
    exception_class: str | None = None,
    provider_code: int | None = None,
    provider_status: str | None = None,
    invalid_argument_fields: list[str] | None = None,
) -> str:
    _log_event(
        "chat.query_rewrite.failed",
        correlation_id=correlation_id,
        duration_ms=round((time.perf_counter() - started) * 1000),
        failure_category=failure_category,
        exception_class=exception_class,
        provider_code=provider_code,
        provider_status=provider_status,
        invalid_argument_fields=invalid_argument_fields,
    )
    return question
