"""
Core configuration for EKI (Enterprise Knowledge Intelligence).

Pydantic Settings reads values from environment variables or a .env file.
This means we never hardcode secrets in code - they come from the environment.
"""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # === App ===
    app_name: str = "Enterprise Knowledge Intelligence (EKI)"
    app_version: str = "1.0.0"
    debug: bool = False

    # === OpenAI ===
    openai_api_key: str = Field(..., description="Your OpenAI API key")
    openai_embedding_model: str = "text-embedding-3-small"  # 1536 dimensions, cheap
    openai_chat_model: str = "gpt-4o-mini"                  # Fast + cheap for MVP
    openai_temperature: float = 0.0                          # 0 = deterministic, less hallucination

    # === Database (PostgreSQL) ===
    database_url: str = "postgresql+asyncpg://eki_user:eki_pass@localhost:5432/eki_db"

    # === Vector Search (FAISS) ===
    faiss_index_path: str = "data/faiss/index"   # Where to save the FAISS index file
    embedding_dimension: int = 1536              # Must match the embedding model output size

    # === Ingestion ===
    chunk_size: int = 512        # Characters per chunk (tune this for quality vs cost)
    chunk_overlap: int = 64      # Overlap between chunks (helps context continuity)
    max_file_size_mb: int = 50   # Max PDF upload size

    # === Retrieval ===
    retrieval_top_k: int = 5     # How many chunks to retrieve per query
    retrieval_score_threshold: float = 0.0  # Min similarity score (0 = no filter)

    # === Upload ===
    upload_dir: str = "data/uploads"

    # === Security ===
    # Comma-separated list of valid API keys loaded from .env
    # e.g. EKI_API_KEYS=eki-key-dev-abc123,eki-key-prod-xyz789
    eki_api_keys: str = "eki-dev-key-changeme"

    @property
    def valid_api_keys(self) -> set[str]:
        """Parse comma-separated API keys into a set for O(1) lookup."""
        return {k.strip() for k in self.eki_api_keys.split(",") if k.strip()}

    # === Rate Limiting ===
    rate_limit_requests: int = 60   # Max requests per key per minute
    rate_limit_window: int = 60     # Window in seconds

    # === Redis / Semantic Cache ===
    # Optional — leave blank to disable semantic caching
    # e.g. REDIS_URL=redis://localhost:6379
    redis_url: str = ""
    cache_similarity_threshold: float = 0.95   # Min cosine similarity for a cache hit
    cache_ttl_seconds: int = 3600              # 1 hour TTL for cached responses
    cache_max_entries: int = 1000              # LRU evict oldest when over this limit

    class Config:
        env_file = ".env"         # Load from .env file if present
        env_file_encoding = "utf-8"
        case_sensitive = False    # OPENAI_API_KEY or openai_api_key both work


# Singleton instance - import this everywhere
settings = Settings()
