"""
Unit tests. The LLM call is mocked so tests run offline / without an API key.
Run with: pytest -v
"""
import io
import pytest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.pdf_processor import chunk_pages

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chunking_respects_overlap():
    pages = [{"page": 1, "text": "a" * 2500}]
    chunks = chunk_pages(pages, chunk_size=1000, chunk_overlap=150)
    assert len(chunks) == 3
    assert all(c["page"] == 1 for c in chunks)
    # verify overlap: end of chunk 0 should reappear at start of chunk 1
    assert chunks[0]["text"][-150:] == chunks[1]["text"][:150]


def test_upload_rejects_non_pdf():
    resp = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 400


def test_upload_rejects_empty_file():
    resp = client.post(
        "/documents/upload",
        files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
    )
    assert resp.status_code == 400


def test_ask_unknown_document_returns_404():
    resp = client.post("/ask", json={"question": "hi?", "document_id": "does-not-exist"})
    assert resp.status_code == 404


@patch("app.main.vector_store.query", return_value=[])
def test_ask_with_no_matching_context_says_cannot_answer(mock_query):
    with patch("app.llm_service.llm_service.answer", new=AsyncMock(
        return_value="I cannot answer this question based on the provided document."
    )):
        resp = client.post("/ask", json={"question": "What is the eligibility criteria?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answerable"] is False
        assert data["sources"] == []


@patch("app.main.vector_store.query")
def test_ask_returns_sources_when_answerable(mock_query):
    mock_query.return_value = [
        {"text": "Eligibility: applicants must be 18+.", "page": 4,
         "document_id": "doc1", "filename": "policy.pdf", "distance": 0.1}
    ]
    with patch("app.llm_service.llm_service.answer", new=AsyncMock(
        return_value="Applicants must be at least 18 years old."
    )):
        resp = client.post("/ask", json={"question": "What is the eligibility criteria?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answerable"] is True
        assert data["sources"][0]["page"] == 4
