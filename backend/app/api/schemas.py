"""Pydantic request and response models for the REST API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class UploadResponse(BaseModel):
    session_id: str
    documents: list[str]
    pages_indexed: int
    chunks_indexed: int


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    answer_mode: Literal["concise", "detailed"] = "concise"
    retrieval_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("session_id", "question")
    @classmethod
    def reject_blank_values(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Value must not be blank.")
        return normalized


class SourceReferenceResponse(BaseModel):
    citation: str
    document_name: str
    page_number: int
    excerpt: str
    retrieval_score: float | None


class AskResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceReferenceResponse]
    document_names: list[str]
    page_numbers: list[int]
    response_time_seconds: float
    retrieval_score_meaning: str


class DocumentListResponse(BaseModel):
    session_id: str
    documents: list[str]
    total_documents: int


class HistoryMessageResponse(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessageResponse]


class ClearHistoryResponse(BaseModel):
    session_id: str
    cleared_messages: int


class ClearDocumentsResponse(BaseModel):
    session_id: str
    deleted_documents: int
