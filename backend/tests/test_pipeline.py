"""Unit and integration tests for the FinBase RAG pipeline."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from app.config import BASE_DIR, Settings, get_settings
from app.schemas.chat_schema import ChatRequest
from app.services.chunking import build_chunks
from app.services.document_loader import load_all_documents, load_pdf
from app.services.embeddings import get_embedding_service
from app.services.llm_service import LLMService, check_numerical_grounding
from app.services.preprocessing import clean_text
from app.services.retriever import Retriever, detect_category
from app.services.vector_store import VectorStore

DATA_DIR = BASE_DIR / "data"


def test_all_six_pdfs_load_with_metadata():
    docs = load_all_documents(DATA_DIR)
    assert len(docs) == 6
    assert {d.source for d in docs} == {f"sample_{i}.pdf" for i in range(1, 7)}
    assert all(d.effective_date == "October 1, 2026" for d in docs)
    assert all(len(d.pages) >= 25 for d in docs)
    assert all(d.sha256 for d in docs)


def test_preprocessing_repairs_currency_and_preserves_numbers():
    raw = "Minimum deposit of I1,000 with **0.50% p.a.**\nSection 1: Rates\nT+2 business days"
    cleaned = clean_text(raw)
    assert "₹1,000" in cleaned
    assert "0.50% p.a." in cleaned
    assert "T+2 business days" in cleaned
    assert "**" not in cleaned


def test_table_extraction_preserves_header_value_pairs():
    doc = load_pdf(DATA_DIR / "sample_1.pdf")
    text = "\n".join(p.text for p in doc.pages[:1])
    assert "Table row —" in text
    assert "Senior Citizen Rate (60+ yrs): 6.00% p.a." in text


def test_chunking_preserves_source_and_section_metadata():
    docs = load_all_documents(DATA_DIR)
    chunks = build_chunks(docs, chunk_size=700, chunk_overlap=120)
    assert len(chunks) > 500
    assert all(c.metadata.get("source", "").endswith(".pdf") for c in chunks)
    assert all(c.metadata.get("page", 0) >= 1 for c in chunks)
    assert all(c.metadata.get("section") for c in chunks)
    assert any(c.metadata.get("clause") for c in chunks)
    assert any(c.metadata.get("faq_id") for c in chunks)
    assert any("₹1,000" in c.text for c in chunks)


def test_category_detection():
    assert detect_category("What is the foreclosure charge on my personal loan?") == "personal_loans"
    assert detect_category("Which documents are accepted for Video KYC?") == "kyc_security"
    assert detect_category("Does FinBase offer a 30-year home loan?") is None


@pytest.fixture(scope="module")
def indexed_store():
    tmp = Path(tempfile.mkdtemp(prefix="finbase_test_"))
    settings = Settings(
        _env_file=None,
        vector_db_path=str(tmp),
        collection_name="test_collection",
        chunk_size=700,
        chunk_overlap=120,
        relevance_threshold=0.30,
    )
    store = VectorStore(settings)
    store.index_documents(force=True)
    yield store, settings
    shutil.rmtree(tmp, ignore_errors=True)


def test_embeddings_dimension(indexed_store):
    vec = get_embedding_service().encode_one("personal loan foreclosure charge")
    assert len(vec) == 384


def test_incremental_index_is_idempotent(indexed_store):
    store, _ = indexed_store
    before = store.count()
    result = store.index_documents()
    assert result == {"added": 0, "removed": 0}
    assert store.count() == before


@pytest.mark.parametrize(
    "question,expected_source",
    [
        ("What is the minimum FD deposit?", "sample_1.pdf"),
        ("How long does UPI auto-reversal take?", "sample_2.pdf"),
        ("What is the Neo credit card cashback?", "sample_3.pdf"),
        ("Is the FinBase savings account zero balance?", "sample_4.pdf"),
        ("What is the loan foreclosure charge?", "sample_5.pdf"),
        ("Which documents are accepted for KYC?", "sample_6.pdf"),
    ],
)
def test_retrieval_returns_correct_document(question, expected_source, indexed_store):
    store, settings = indexed_store
    retriever = Retriever(store, settings)
    results = retriever.retrieve(question, top_k=4)
    assert results, f"No chunks retrieved for {question}"
    assert any(c.metadata["source"] == expected_source for c in results)


def test_retrieval_abstains_on_unsupported_question(indexed_store):
    store, settings = indexed_store
    retriever = Retriever(store, settings)
    assert retriever.retrieve("Does FinBase offer a 30-year home loan?") == []


def test_numerical_grounding_check():
    assert check_numerical_grounding("The charge is 3% plus 18% GST.", "foreclosure charge is 3% ... plus 18% GST")
    assert not check_numerical_grounding("The charge is 7% plus 18% GST.", "foreclosure charge is 3% ... plus 18% GST")


def test_citations_built_only_from_retrieved_metadata(indexed_store):
    store, settings = indexed_store
    retriever = Retriever(store, settings)
    chunks = retriever.retrieve("What is the loan foreclosure charge before 24 months?", top_k=3)
    service = LLMService()
    answer = "The foreclosure charge is 3% of the outstanding principal. [1]"
    sources = service.build_sources(answer, chunks)
    assert sources
    assert all(s.document == chunks[0].metadata["source"] for s in sources[:1])
    assert all(s.page == int(c.metadata["page"]) for s, c in zip(sources, chunks[: len(sources)]))


def test_api_endpoints():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["indexed_chunks"] > 500
        assert health.json()["documents_indexed"] == [f"sample_{i}.pdf" for i in range(1, 7)]
        assert client.get("/api/categories").status_code == 200
        empty = client.post("/api/chat", json={"question": "   "})
        assert empty.status_code == 422
        bad_cat = client.post("/api/chat", json={"question": "hi", "category": "crypto"})
        assert bad_cat.status_code == 422

        resp = client.post("/api/chat", json={"question": "What is the minimum fixed deposit amount?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["grounded"] is True
        assert any(s["document"] == "sample_1.pdf" for s in body["sources"])

        unsupported = client.post("/api/chat", json={"question": "Does FinBase offer a 30-year home loan?"})
        assert unsupported.status_code == 200
        assert unsupported.json()["grounded"] is False
        assert unsupported.json()["sources"] == []

        followup = client.post(
            "/api/chat",
            json={"question": "What is the interest rate for a 1-year fixed deposit?", "conversation_id": "test_conv"},
        )
        assert followup.status_code == 200
        followup2 = client.post("/api/chat", json={"question": "What about senior citizens?", "conversation_id": "test_conv"})
        assert followup2.status_code == 200
        assert followup2.json()["conversation_id"] == "test_conv"
        assert client.get("/api/conversations/test_conv").status_code == 200
        assert client.delete("/api/conversations/test_conv").json() == {"deleted": True}
