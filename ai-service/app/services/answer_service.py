
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import settings


GENERATION_TIMEOUT_MS = 120_000
GENERATION_RETRY_ATTEMPTS = 2

client = genai.Client(
    api_key=settings.GEMINI_API_KEY,
    http_options=types.HttpOptions(
        timeout=GENERATION_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=GENERATION_RETRY_ATTEMPTS,
            initial_delay=1,
            max_delay=2,
            jitter=0,
            http_status_codes=[408, 500, 502, 503, 504],
        ),
    ),
)

GENERATION_MODEL = "gemini-3.5-flash"


class GeminiGenerationError(RuntimeError):
    """Safe wrapper around a Gemini generation API error."""

    def __init__(self, provider_code: int, provider_status: str | None):
        self.provider_code = provider_code
        self.provider_status = provider_status
        super().__init__("Gemini generation request failed.")

    @property
    def http_status_code(self) -> int:
        if self.provider_code == 429:
            return 429
        if self.provider_code >= 500:
            return 503
        return 502

    @property
    def public_detail(self) -> str:
        if self.provider_code == 429:
            return "Gemini is rate-limiting requests. Please retry shortly."
        if self.provider_code >= 500:
            return "Gemini is temporarily unavailable. Please retry shortly."
        return "Gemini rejected the generation request. Check service configuration."


def _generate_content(prompt: str):
    try:
        return client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
            ),
        )
    except genai_errors.APIError as error:
        raise GeminiGenerationError(
            provider_code=error.code,
            provider_status=error.status,
        ) from error


def generate_grounded_answer(
    question: str,
    retrieved_chunks: list[dict],
    conversation_history: list[dict] | None = None,
) -> dict:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:
        return {
            "answer": "I couldn't find relevant information in the uploaded documents.",
            "sources": [],
        }

    context_parts = []

    for chunk in retrieved_chunks:
        context_parts.append(
            f"""
[Chunk ID: {chunk['chunk_id']}]
[Document ID: {chunk['document_id']}]
[Page Number: {chunk['page_number']}]

Content:
{chunk['content']}
"""
        )

    context = "\n".join(context_parts)
    # Format previous conversation messages
    history_parts = []

    for message in conversation_history or []:
        history_parts.append(
           f"{message['role'].upper()}: {message['content']}"
       )

    history_context = "\n".join(history_parts)


    prompt = f"""
You are KnowFlow AI, an enterprise document question-answering assistant.

You must answer the user's latest question using ONLY the supplied
document context.

CONVERSATION HISTORY:
{history_context if history_context else "No previous conversation."}

DOCUMENT CONTEXT:
{context}

LATEST USER QUESTION:
{question}

RULES:
1. Use conversation history only to understand the context of follow-up questions.
2. Use ONLY the supplied document context as the source of factual answers.
3. Do not use outside knowledge.
4. Do not invent facts or missing information.
5. If the document context does not contain the answer, clearly say
   that the uploaded documents do not provide enough information.
6. Keep the answer clear and concise.
7. Cite supporting chunks using their exact IDs, like [Chunk ID: 2].
8. Never invent a chunk ID or page number.

ANSWER:
"""

    response = _generate_content(prompt)

    answer = response.text

    if not answer:
        raise ValueError("Gemini returned an empty answer.")

    sources = [
        {
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "page_number": chunk["page_number"],
        }
        for chunk in retrieved_chunks
    ]

    return {
        "answer": answer.strip(),
        "sources": sources,
    }

def generate_conversation_title(question: str) -> str:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    prompt = f"""
Generate a short, meaningful title for a conversation
based on the user's first question.

Rules:
1. Maximum 6 words.
2. Use simple, clear language.
3. Do not use quotation marks.
4. Return only the title.
5. Do not answer the user's question.

User's first question:
{question}

Conversation title:
"""

    response = _generate_content(prompt)

    title = response.text

    if not title or not title.strip():
        raise ValueError("Gemini returned an empty conversation title.")

    return title.strip().strip('"').strip("'")[:255]
