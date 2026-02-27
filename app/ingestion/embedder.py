"""
Embedder - Convert text chunks into vector embeddings via OpenAI.

KEY CONCEPT:
  An embedding is a list of numbers (e.g., 1536 floats) that represents
  the *semantic meaning* of text. Texts with similar meaning have
  vectors that are close together in high-dimensional space.

  This is what makes semantic search possible:
  "How do I reset my password?" ≈ "Password recovery steps"
  even though they share no words.

  We use text-embedding-3-small:
  - 1536 dimensions
  - Very cheap ($0.02 per 1M tokens)
  - Good quality for RAG

Resilience:
  All OpenAI embedding calls are wrapped with:
  1. Circuit Breaker — stops calling if embeddings API is down
  2. Retry + Backoff — retries 429/502/503 errors automatically
"""

import logging

import tiktoken
from openai import AsyncOpenAI

from app.core.config import settings
from app.core.resilience import (
    CircuitOpenError,
    openai_embeddings_breaker,
    retry_with_backoff,
)

logger = logging.getLogger(__name__)


class Embedder:
    """Generates embeddings using OpenAI's embedding API with resilience."""

    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_embedding_model
        # Tokenizer for counting tokens before sending to API
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    async def _call_embeddings_api(self, texts: list[str]) -> list[list[float]]:
        """
        Raw OpenAI embeddings call (no resilience wrappers).
        This is what retry_with_backoff will retry on failure.
        """
        response = await self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    async def embed_chunks(self, chunks: list[dict]) -> list[dict]:
        """
        Embed a list of chunk dicts. Adds 'embedding' and 'token_count' to each.

        We batch chunks to minimize API calls (OpenAI allows up to 2048 inputs per call).

        Args:
            chunks: List of chunk dicts with 'text' key

        Returns:
            Same list with 'embedding' (list[float]) and 'token_count' (int) added
        """
        if not chunks:
            return chunks

        texts = [chunk["text"] for chunk in chunks]

        # Count tokens for each chunk (for monitoring)
        token_counts = [len(self.tokenizer.encode(t)) for t in texts]

        logger.info(
            f"Embedding {len(texts)} chunks | "
            f"Total tokens: {sum(token_counts)} | "
            f"Estimated cost: ${sum(token_counts) * 0.00000002:.6f}"
        )

        # Batch into groups of 100 (safe batch size for API)
        batch_size = 100
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_num = i // batch_size + 1
            logger.debug(f"Embedding batch {batch_num}, size={len(batch_texts)}")

            try:
                # Circuit breaker + retry for each batch
                batch_embeddings = await openai_embeddings_breaker.call(
                    retry_with_backoff,
                    self._call_embeddings_api,
                    batch_texts,
                    max_attempts=3,
                    base_delay=1.0,
                )
            except CircuitOpenError:
                logger.error("OpenAI embeddings circuit is OPEN — service unavailable")
                raise

            all_embeddings.extend(batch_embeddings)

        # Attach embeddings back to chunk dicts
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = all_embeddings[i]
            chunk["token_count"] = token_counts[i]

        logger.info(f"Embedding complete for {len(chunks)} chunks.")
        return chunks

    async def embed_query(self, query: str) -> list[float]:
        """
        Embed a single query string for retrieval.
        Used at query time (not ingestion time).
        Wrapped with circuit breaker + retry.
        """
        try:
            embeddings = await openai_embeddings_breaker.call(
                retry_with_backoff,
                self._call_embeddings_api,
                [query],
                max_attempts=3,
                base_delay=1.0,
            )
            return embeddings[0]
        except CircuitOpenError:
            logger.error("OpenAI embeddings circuit is OPEN — cannot embed query")
            raise
