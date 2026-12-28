"""Pydantic request/response models for the RAG API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Customer question")
    conversation_id: str | None = Field(
        default=None,
        max_length=100,
        description="Optional session identifier for follow-up questions",
    )
    category: str | None = Field(
        default=None,
        description="Optional explicit category hint, e.g. personal_loans",
    )
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceReference(BaseModel):
    document: str
    category: str
    category_label: str
    page: int
    section: str
    clause: str | None = None
    effective_date: str | None = None
    score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    grounded: bool
    confidence: float
    conversation_id: str
    rewritten_query: str | None = None
    category: str | None = None
    mode: str = "llm"
    latency_ms: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ConversationTurn(BaseModel):
    role: str
    content: str
    timestamp: datetime


class ConversationHistoryResponse(BaseModel):
    conversation_id: str
    turns: list[ConversationTurn]


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    documents_indexed: list[str]
    embedding_model: str
    llm_provider: str
    llm_configured: bool
