"""
Integration Tests — Full API Pipeline

Tests the complete flow: HTTP request → API handler → service → response.
OpenAI is mocked so tests run instantly without API keys.

WHAT WE'RE TESTING:
  1. Authentication (API key validation + rate limiting)
  2. Health endpoint
  3. Document ingestion endpoint (PDF upload)
  4. Query endpoint
  5. Query logs & stats endpoints

TESTING STRATEGY:
  - Unit tests test one function in isolation
  - Integration tests test the whole stack together
  - We mock only external services (OpenAI), not our own code
  - Using pytest-asyncio for async test support
  - Using httpx.AsyncClient to call the FastAPI app directly

WHY MOCK OPENAI:
  Real API calls would:
  - Cost money (even a few cents per test run adds up fast)
  - Require an API key in CI
  - Be non-deterministic (different answers each run)
  - Be slow (100-500ms per call)
  With mocks, tests run in <100ms total and are fully deterministic.
"""

import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ── Health Check ─────────────────────────────────────────────────────────────

class TestHealth:

    @pytest.mark.asyncio
    async def test_root_endpoint(self, client):
        """Root endpoint returns app info."""
        response = await client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
        assert "app" in data

    @pytest.mark.asyncio
    async def test_health_endpoint(self, client):
        """Health endpoint returns circuit breaker status."""
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        # Circuit breakers added in Option 2
        assert "circuit_breakers" in data
        assert "openai_chat" in data["circuit_breakers"]
        assert "openai_embeddings" in data["circuit_breakers"]


# ── Authentication ────────────────────────────────────────────────────────────

class TestAuthentication:

    @pytest.mark.asyncio
    async def test_request_without_api_key_returns_401(self, client):
        """Requests without API key should be rejected."""
        response = await client.post(
            "/api/v1/query",
            json={"question": "What is the project scope?"},
        )
        assert response.status_code == 401
        assert "Missing API key" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_request_with_wrong_api_key_returns_401(self, client):
        """Requests with invalid API key should be rejected."""
        response = await client.post(
            "/api/v1/query",
            json={"question": "What is the project scope?"},
            headers={"X-API-Key": "wrong-key-totally-invalid"},
        )
        assert response.status_code == 401
        assert "Invalid API key" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_valid_api_key_passes_auth(self, client, auth_headers, mock_embedding):
        """Valid API key should allow the request through."""
        # We still need to mock OpenAI even after auth passes
        with patch("app.ingestion.embedder.Embedder.embed_query", new_callable=AsyncMock, return_value=mock_embedding):
            with patch("app.generation.llm_client.LLMClient._call_openai") as mock_llm:
                mock_response = MagicMock()
                mock_response.choices = [MagicMock()]
                mock_response.choices[0].message.content = "Test answer"
                mock_response.usage.prompt_tokens = 100
                mock_response.usage.completion_tokens = 20
                mock_response.usage.total_tokens = 120
                mock_llm.return_value = mock_response

                # With no documents ingested, retrieval returns empty
                # but auth should pass
                response = await client.post(
                    "/api/v1/query",
                    json={"question": "What is the scope?"},
                    headers=auth_headers,
                )

        # 200 OK (not 401) means auth passed
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_ingest_endpoint_requires_auth(self, client):
        """Ingest endpoint also requires API key."""
        # Create a minimal fake PDF binary
        fake_pdf = b"%PDF-1.4 test content"
        response = await client.post(
            "/api/v1/ingest/upload",
            files={"file": ("test.pdf", io.BytesIO(fake_pdf), "application/pdf")},
        )
        assert response.status_code == 401


# ── Query API ─────────────────────────────────────────────────────────────────

class TestQueryAPI:

    @pytest.mark.asyncio
    async def test_query_too_short_returns_422(self, client, auth_headers):
        """Questions shorter than 3 chars should be rejected by Pydantic validation."""
        response = await client.post(
            "/api/v1/query",
            json={"question": "hi"},  # 2 chars, below min_length=3
            headers=auth_headers,
        )
        assert response.status_code == 422  # Unprocessable Entity

    @pytest.mark.asyncio
    async def test_query_returns_expected_fields(self, client, auth_headers, mock_embedding):
        """Query response should include all required fields."""
        with patch("app.ingestion.embedder.Embedder.embed_query", new_callable=AsyncMock, return_value=mock_embedding):
            with patch("app.generation.llm_client.LLMClient._call_openai") as mock_llm:
                mock_resp = MagicMock()
                mock_resp.choices = [MagicMock()]
                mock_resp.choices[0].message.content = "The answer is 42."
                mock_resp.usage.prompt_tokens = 50
                mock_resp.usage.completion_tokens = 10
                mock_resp.usage.total_tokens = 60
                mock_llm.return_value = mock_resp

                response = await client.post(
                    "/api/v1/query",
                    json={"question": "What is the answer to everything?"},
                    headers=auth_headers,
                )

        assert response.status_code == 200
        data = response.json()

        # Check all required fields are present
        assert "query" in data
        assert "response" in data
        assert "chunks_used" in data
        assert "status" in data
        assert "evaluation_status" in data

    @pytest.mark.asyncio
    async def test_query_with_invalid_rewrite_strategy(self, client, auth_headers, mock_embedding):
        """
        Unknown rewrite_strategy should fall back to 'expand' gracefully
        (the rewriter's else branch uses expand as default).
        """
        with patch("app.ingestion.embedder.Embedder.embed_query", new_callable=AsyncMock, return_value=mock_embedding):
            with patch("app.retrieval.query_rewriter.QueryRewriter.expand") as mock_expand:
                mock_expand.return_value = "expanded query"
                with patch("app.generation.llm_client.LLMClient._call_openai") as mock_llm:
                    mock_resp = MagicMock()
                    mock_resp.choices = [MagicMock()]
                    mock_resp.choices[0].message.content = "Answer"
                    mock_resp.usage.prompt_tokens = 50
                    mock_resp.usage.completion_tokens = 10
                    mock_resp.usage.total_tokens = 60
                    mock_llm.return_value = mock_resp

                    response = await client.post(
                        "/api/v1/query",
                        json={
                            "question": "What is the scope of work?",
                            "rewrite_strategy": "unknown_strategy",
                        },
                        headers=auth_headers,
                    )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_query_logs_endpoint(self, client, auth_headers):
        """Query logs endpoint should return a list."""
        response = await client.get("/api/v1/query/logs", headers=auth_headers)
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    @pytest.mark.asyncio
    async def test_query_stats_endpoint(self, client, auth_headers):
        """Stats endpoint should return aggregate metrics."""
        response = await client.get("/api/v1/query/stats", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()

        assert "total_queries" in data
        assert "error_rate" in data
        assert "avg_latency_ms" in data
        assert "total_cost_usd" in data

    @pytest.mark.asyncio
    async def test_prompt_versions_endpoint(self, client, auth_headers):
        """Prompts endpoint should list available versions."""
        response = await client.get("/api/v1/query/prompts", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()

        assert "active_version" in data
        assert "prompts" in data
        assert len(data["prompts"]) > 0

    @pytest.mark.asyncio
    async def test_monitoring_dashboard_endpoint(self, client, auth_headers):
        """Monitoring dashboard should return KPI status."""
        response = await client.get(
            "/api/v1/monitoring/dashboard", headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()

        assert "summary" in data
        assert "kpi_status" in data
        assert "faithfulness_target" in data["kpi_status"]
        assert "latency_target_ms" in data["kpi_status"]


# ── Ingestion Pipeline ────────────────────────────────────────────────────────

class TestIngestionAPI:

    @pytest.mark.asyncio
    async def test_ingest_non_pdf_returns_400(self, client, auth_headers):
        """Only PDF files should be accepted."""
        fake_txt = b"This is a text file, not a PDF"
        response = await client.post(
            "/api/v1/ingest/upload",
            files={"file": ("document.txt", io.BytesIO(fake_txt), "text/plain")},
            headers=auth_headers,
        )
        assert response.status_code == 400
        assert "PDF" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_list_documents_empty(self, client, auth_headers):
        """Documents list should return empty list initially."""
        response = await client.get("/api/v1/ingest/documents", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        # The endpoint returns a plain list (not a wrapped object)
        assert isinstance(data, list)
        assert len(data) == 0

    @pytest.mark.asyncio
    async def test_ingest_pdf_success(self, client, auth_headers, mock_embedding):
        """
        Full ingestion flow with mocked PDF parsing and OpenAI embeddings.

        This tests the integration between:
          HTTP upload → save file → parse PDF → chunk → embed → FAISS → DB

        We mock:
          - pdfplumber (PDF parsing) — avoids needing a real PDF
          - OpenAI embeddings API — avoids real API calls
        """
        # Create minimal valid PDF content
        fake_pdf_content = b"%PDF-1.4\nfake pdf content for testing\n%%EOF"

        # Mock the PDF parser to return fake pages
        mock_pages = [
            {"page": 1, "text": "This document describes the project scope and requirements."},
            {"page": 2, "text": "The timeline is 6 months. Budget is $500,000."},
        ]

        with patch("app.ingestion.pdf_parser.PDFParser.extract_text", return_value=mock_pages):
            with patch("app.ingestion.embedder.Embedder._call_embeddings_api") as mock_embed:
                # Return a fake embedding for each chunk
                mock_embed.return_value = [mock_embedding, mock_embedding, mock_embedding, mock_embedding]

                response = await client.post(
                    "/api/v1/ingest/upload",
                    files={"file": ("project.pdf", io.BytesIO(fake_pdf_content), "application/pdf")},
                    headers=auth_headers,
                )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ready"
        assert data["filename"] == "project.pdf"
        assert data["chunk_count"] > 0

    @pytest.mark.asyncio
    async def test_list_documents_after_ingest(self, client, auth_headers, mock_embedding):
        """After ingesting, document should appear in the list."""
        mock_pages = [
            {"page": 1, "text": "Project scope and requirements document."}
        ]

        with patch("app.ingestion.pdf_parser.PDFParser.extract_text", return_value=mock_pages):
            with patch("app.ingestion.embedder.Embedder._call_embeddings_api") as mock_embed:
                mock_embed.return_value = [mock_embedding, mock_embedding]

                await client.post(
                    "/api/v1/ingest/upload",
                    files={"file": ("scope.pdf", io.BytesIO(b"%PDF scope doc"), "application/pdf")},
                    headers=auth_headers,
                )

        # Now list documents
        response = await client.get("/api/v1/ingest/documents", headers=auth_headers)
        assert response.status_code == 200
        docs = response.json()
        assert isinstance(docs, list)
        assert len(docs) >= 1
        doc_names = [d["filename"] for d in docs]
        assert "scope.pdf" in doc_names


# ── End-to-End Flow ───────────────────────────────────────────────────────────

class TestEndToEndFlow:
    """
    Full pipeline: ingest a document, then query it.

    This is the most important integration test — it exercises
    every component of the RAG pipeline in sequence.
    """

    @pytest.mark.asyncio
    async def test_ingest_then_query(self, client, auth_headers, mock_embedding):
        """
        Ingest a document, then ask a question about it.
        Verifies the full RAG pipeline works end-to-end.
        """
        # ── Step 1: Ingest ──────────────────────────────────────────────
        mock_pages = [
            {
                "page": 1,
                "text": (
                    "The EKI system achieves 85% faithfulness score. "
                    "Latency is under 5 seconds per query. "
                    "The system processes PDF documents and answers questions."
                )
            }
        ]

        with patch("app.ingestion.pdf_parser.PDFParser.extract_text", return_value=mock_pages):
            with patch("app.ingestion.embedder.Embedder._call_embeddings_api") as mock_embed:
                mock_embed.return_value = [mock_embedding, mock_embedding, mock_embedding]

                ingest_response = await client.post(
                    "/api/v1/ingest/upload",
                    files={"file": ("eki_specs.pdf", io.BytesIO(b"%PDF specs"), "application/pdf")},
                    headers=auth_headers,
                )

        assert ingest_response.status_code == 200
        assert ingest_response.json()["status"] == "ready"

        # ── Step 2: Query ───────────────────────────────────────────────
        with patch("app.ingestion.embedder.Embedder.embed_query", new_callable=AsyncMock, return_value=mock_embedding):
            with patch("app.generation.llm_client.LLMClient._call_openai") as mock_llm:
                mock_resp = MagicMock()
                mock_resp.choices = [MagicMock()]
                mock_resp.choices[0].message.content = (
                    "The EKI system achieves 85% faithfulness score and "
                    "responds in under 5 seconds."
                )
                mock_resp.usage.prompt_tokens = 200
                mock_resp.usage.completion_tokens = 40
                mock_resp.usage.total_tokens = 240
                mock_llm.return_value = mock_resp

                query_response = await client.post(
                    "/api/v1/query",
                    json={
                        "question": "What is the faithfulness score of EKI?",
                        "rewrite_strategy": "none",
                    },
                    headers=auth_headers,
                )

        assert query_response.status_code == 200
        data = query_response.json()
        assert data["status"] == "success"
        assert "faithfulness" in data["response"].lower() or "85%" in data["response"]
        assert data["metrics"]["total_tokens"] == 240

        # ── Step 3: Verify log was created ──────────────────────────────
        logs_response = await client.get("/api/v1/query/logs", headers=auth_headers)
        assert logs_response.status_code == 200
        logs = logs_response.json()
        assert len(logs) >= 1

        # The logged query should match what we asked
        last_log = logs[0]
        assert "faithfulness" in last_log["query"].lower()
        assert last_log["status"] == "success"
        assert last_log["total_tokens"] == 240
