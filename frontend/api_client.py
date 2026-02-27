"""
EKI API Client
==============
Thin synchronous wrapper around the EKI REST API.
Streamlit is not async, so we use the `requests` library.

All methods raise requests.HTTPError on non-2xx responses.
Callers should catch this (or use safe_api_call in app.py).
"""

import requests


class EKIClient:
    """HTTP client for the Enterprise Knowledge Intelligence API."""

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({"X-API-Key": api_key})

    def _request(self, method: str, path: str, **kwargs) -> dict | list:
        """
        Central HTTP dispatcher.
        - Prepends base_url to path
        - Sets 30s timeout
        - Raises HTTPError on 4xx/5xx
        - Returns parsed JSON
        """
        url = f"{self.base_url}{path}"
        kwargs.setdefault("timeout", 30)
        response = self.session.request(method, url, **kwargs)
        response.raise_for_status()
        return response.json()

    # ── Health ────────────────────────────────────────────────────────────────

    def health(self) -> dict:
        """GET /health — returns status + circuit breaker info (short 5s timeout)."""
        return self._request("GET", "/health", timeout=5)

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        top_k: int = 5,
        rewrite_strategy: str = "expand",
        prompt_version: str | None = None,
    ) -> dict:
        """POST /api/v1/query — ask a question, get a grounded answer (90s timeout for LLM calls)."""
        payload = {
            "question": question,
            "top_k": top_k,
            "rewrite_strategy": rewrite_strategy,
        }
        if prompt_version:
            payload["prompt_version"] = prompt_version
        return self._request("POST", "/api/v1/query", json=payload, timeout=90)

    def get_logs(self, limit: int = 20) -> list:
        """GET /api/v1/query/logs — recent query history with eval scores."""
        return self._request("GET", f"/api/v1/query/logs?limit={limit}")

    def get_stats(self) -> dict:
        """GET /api/v1/query/stats — aggregate stats (latency, cost, scores)."""
        return self._request("GET", "/api/v1/query/stats")

    def get_prompts(self) -> dict:
        """GET /api/v1/query/prompts — available prompt versions."""
        return self._request("GET", "/api/v1/query/prompts")

    def get_dashboard(self) -> dict:
        """GET /api/v1/monitoring/dashboard — full KPI + per-prompt breakdown."""
        return self._request("GET", "/api/v1/monitoring/dashboard")

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def upload_document(self, file_bytes: bytes, filename: str) -> dict:
        """POST /api/v1/ingest/upload — upload and ingest a PDF."""
        files = {"file": (filename, file_bytes, "application/pdf")}
        return self._request("POST", "/api/v1/ingest/upload", files=files)

    def list_documents(self) -> list:
        """GET /api/v1/ingest/documents — list all ingested documents."""
        return self._request("GET", "/api/v1/ingest/documents")

    def get_ingest_stats(self) -> dict:
        """GET /api/v1/ingest/stats — vector store stats."""
        return self._request("GET", "/api/v1/ingest/stats")
