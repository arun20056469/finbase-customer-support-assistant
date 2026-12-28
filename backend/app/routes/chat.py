"""Chat and conversation endpoints."""

from __future__ import annotations

import json
import logging
import re
import time

from fastapi import APIRouter, HTTPException, Request

from app.config import CATEGORY_LABELS, get_settings
from app.schemas.chat_schema import ChatRequest, ChatResponse, ConversationHistoryResponse
from app.services.conversation import conversation_store
from app.services.llm_service import ABSTENTION_TEXT, LLMService, is_prompt_injection
from app.services.retriever import Retriever
from app.utils.observability import InMemoryRateLimiter

logger = logging.getLogger("finbase.chat")
router = APIRouter(prefix="/api", tags=["chat"])

_settings = get_settings()
_retriever = Retriever()
_llm = LLMService()
_limiter = InMemoryRateLimiter(max_requests=_settings.rate_limit_per_minute)

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def run_rag_pipeline(
    question: str,
    conversation_id: str | None = None,
    category: str | None = None,
    top_k: int | None = None,
) -> ChatResponse:
    """Core RAG flow shared by the API and the evaluation script."""
    started = time.perf_counter()
    settings = get_settings()
    cid = conversation_id or conversation_store.new_id()
    if is_prompt_injection(question):
        return ChatResponse(
            answer=ABSTENTION_TEXT,
            sources=[],
            grounded=False,
            confidence=0.0,
            conversation_id=cid,
            category=None,
            mode="blocked_prompt_injection",
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
    history = conversation_store.get_history(cid)
    rewritten = _llm.rewrite_query(question, history) if history else None
    retrieval_query = rewritten or question

    chunks = _retriever.retrieve(retrieval_query, top_k=top_k, explicit_category=category)
    try:
        answer, grounded, sources, mode = _llm.generate(retrieval_query, chunks)
    except Exception as exc:  # noqa: BLE001 - never fail the API on transient LLM errors
        logger.warning("LLM generation failed, using extractive fallback: %s", exc)
        answer, grounded, sources = _llm.extractive_fallback(retrieval_query, chunks)
        mode = "extractive_fallback"
    confidence = round(float(chunks[0].similarity), 4) if chunks else 0.0

    conversation_store.add_turn(cid, "user", question)
    conversation_store.add_turn(cid, "assistant", answer)
    latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "RAG response",
        extra={
            "question": question[:160],
            "chunks": len(chunks),
            "grounded": grounded,
            "latency_ms": latency_ms,
        },
    )
    return ChatResponse(
        answer=answer,
        sources=sources,
        grounded=grounded,
        confidence=confidence,
        conversation_id=cid,
        rewritten_query=rewritten,
        category=category or (str(chunks[0].metadata.get("category")) if chunks else None),
        mode=mode,
        latency_ms=latency_ms,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
    if not _limiter.allow(_client_key(http_request)):
        raise HTTPException(status_code=429, detail="Too many requests. Please try again shortly.")
    question = CONTROL_CHARS_RE.sub("", request.question).strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    if request.category and request.category not in CATEGORY_LABELS:
        raise HTTPException(status_code=422, detail=f"Unknown category: {request.category}")
    try:
        return run_rag_pipeline(
            question=question,
            conversation_id=request.conversation_id,
            category=request.category,
            top_k=request.top_k,
        )
    except Exception as exc:  # noqa: BLE001 - avoid leaking internals to clients
        logger.exception("Chat pipeline failed")
        raise HTTPException(status_code=503, detail="The assistant is temporarily unavailable. Please try again.") from exc


@router.get("/conversations/{conversation_id}", response_model=ConversationHistoryResponse)
def get_conversation(conversation_id: str) -> ConversationHistoryResponse:
    from app.schemas.chat_schema import ConversationTurn

    turns = conversation_store.get_history(conversation_id, max_turns=100)
    return ConversationHistoryResponse(
        conversation_id=conversation_id,
        turns=[
            ConversationTurn(
                role=t["role"],
                content=t["content"],
                timestamp=t.get("timestamp") or "1970-01-01T00:00:00+00:00",
            )
            for t in turns
        ],
    )


@router.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str) -> dict[str, bool]:
    return {"deleted": conversation_store.delete(conversation_id)}


@router.get("/categories")
def list_categories() -> dict[str, object]:
    return {"categories": [{"id": k, "label": v} for k, v in CATEGORY_LABELS.items()]}


@router.get("/evaluation")
def get_evaluation_report() -> dict[str, object]:
    """Serve the measured evaluation report for the frontend dashboard."""
    from app.evaluation.evaluate import ANSWER_RESULTS_FILE, RESULTS_FILE

    retrieval = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.exists() else None
    answers = json.loads(ANSWER_RESULTS_FILE.read_text(encoding="utf-8")) if ANSWER_RESULTS_FILE.exists() else None
    if retrieval is None and answers is None:
        raise HTTPException(status_code=404, detail="Evaluation report not generated yet.")
    return {"retrieval": retrieval, "answers": answers}
