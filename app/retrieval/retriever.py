"""
Retriever - Combines FAISS search with database chunk fetching.

The retrieval flow:
  1. Embed the user query
  2. Search FAISS for top-K similar vectors
  3. Fetch the actual chunk text from PostgreSQL using the IDs
  4. Return enriched results (text + score + metadata)

This separation is important:
  - FAISS stores vectors (fast math operations)
  - PostgreSQL stores text + metadata (relational queries)
  - They're linked via chunk_id
"""

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.ingestion.embedder import Embedder
from app.models.document import Chunk
from app.retrieval.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """Fetches relevant chunks for a query using vector similarity search."""

    def __init__(self, db: AsyncSession, vector_store: FAISSVectorStore):
        self.db = db
        self.vector_store = vector_store
        self.embedder = Embedder()

    async def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        """
        Retrieve the top-K most relevant chunks for a query.

        Args:
            query: User's question in natural language
            top_k: Number of chunks to return

        Returns:
            List of dicts with chunk text, score, page number, document filename
        """
        if top_k is None:
            top_k = settings.retrieval_top_k

        logger.info(f"Retrieving top-{top_k} chunks for query: '{query[:80]}...'")

        # Step 1: Embed the query
        query_embedding = await self.embedder.embed_query(query)

        # Step 2: Search FAISS
        faiss_results = self.vector_store.search(query_embedding, top_k=top_k)

        if not faiss_results:
            logger.warning("No FAISS results returned.")
            return []

        # Step 3: Fetch chunk text + metadata from PostgreSQL
        chunk_ids = [r["chunk_id"] for r in faiss_results]
        stmt = (
            select(Chunk)
            .where(Chunk.id.in_(chunk_ids))
        )
        result = await self.db.execute(stmt)
        chunks_by_id = {chunk.id: chunk for chunk in result.scalars().all()}

        # Step 4: Enrich results with text and metadata
        enriched = []
        for faiss_result in faiss_results:
            chunk_id = faiss_result["chunk_id"]
            chunk = chunks_by_id.get(chunk_id)

            if not chunk:
                logger.warning(f"Chunk {chunk_id} found in FAISS but not in DB - index may be stale.")
                continue

            enriched.append({
                "chunk_id": chunk.id,
                "text": chunk.text,
                "score": faiss_result["score"],
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "document_id": chunk.document_id,
                "char_count": chunk.char_count,
            })

        scores = [f"{r['score']:.3f}" for r in enriched]
        logger.info(f"Retrieved {len(enriched)} chunks (scores: {scores})")
        return enriched
