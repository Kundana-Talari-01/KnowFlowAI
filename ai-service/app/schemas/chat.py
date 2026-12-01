
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    conversation_id: int = Field(gt=0)
    question: str = Field(min_length=1, max_length=4000)
    document_id: int | None = Field(default=None, gt=0)
    top_k: int = Field(default=3, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot be empty.")
        return value.strip()


class ChatSource(BaseModel):
    chunk_id: int
    document_id: int
    page_number: int | None = None


class ChatResponse(BaseModel):
    conversation_id: int
    user_message_id: int
    assistant_message_id: int
    answer: str
    sources: list[ChatSource]
