"""
Hybrid Retriever — Combines FAISS (vector) + BM25 (keyword) search.

KEY CONCEPT — Reciprocal Rank Fusion (RRF):

  We have two ranked lists:
    FAISS: [chunk_A(0.92), chunk_C(0.81), chunk_B(0.74), ...]
    BM25:  [chunk_B(12.3), chunk_A(8.1),  chunk_D(5.2), ...]

  Problem: scores are in different scales (0-1 vs 0-∞).
  We can't just average them.

  Solution — RRF:
    RRF_score(chunk) = Σ 1 / (k + rank_in_list)
    where k=60 is a constant that reduces the impact of high ranks.

    chunk_A: 1/(60+1) + 1/(60+2) = 0.01639 + 0.01613 = 0.03252
    chunk_B: 1/(60+3) + 1/(60+1) = 0.01587 + 0.01639 = 0.03226
    chunk_C: 1/(60+2) + 0         = 0.01613             = 0.01613

  Result: chunk_A wins (top in both lists).

  RRF was introduced in this paper:
  "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods"
  (Cormack, Clarke, Buettcher, SIGIR 2009)

  It's now used in Elasticsearch, Weaviate, and most production hybrid search systems.
"""

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.ingestion.embedder import Embedder
from app.models.document import Chunk
from app.retrieval.bm25_store import BM25Store
from app.retrieval.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)

# RRF constant — higher k = less penalty for lower-ranked results
RRF_K = 60


class HybridRetriever:
    """
    Retrieves chunks using both vector similarity and keyword matching,
    then fuses the rankings using Reciprocal Rank Fusion.
    """

    def __init__(
        self,
        db: AsyncSession,
        vector_store: FAISSVectorStore,
        bm25_store: BM25Store,
        use_hybrid: bool = True,
    ):
        self.db = db
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.embedder = Embedder()
        self.use_hybrid = use_hybrid

    async def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        """
        Retrieve top-K chunks using hybrid search.

        Args:
            query: Natural language question
            top_k: Number of final chunks to return

        Returns:
            List of enriched chunk dicts with rrf_score, vector_score, bm25_score
        """
        if top_k is None:
            top_k = settings.retrieval_top_k

        # Fetch more candidates than needed, then re-rank down to top_k
        candidate_k = top_k * 3

        if not self.use_hybrid or self.bm25_store.total_chunks == 0:
            # Fallback to pure vector search if BM25 not ready
            logger.info("Using pure vector search (BM25 not available)")
            return await self._vector_only(query, top_k)

        logger.info(f"Hybrid retrieval for: '{query[:60]}'")

        # Step 1: Run both searches concurrently
        import asyncio
        query_embedding = await self.embedder.embed_query(query)

        vector_task = asyncio.create_task(
            asyncio.to_thread(self.vector_store.search, query_embedding, candidate_k)
        )
        bm25_results = self.bm25_store.search(query, top_k=candidate_k)
        vector_results = await vector_task

        # Step 2: Apply Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(vector_results, bm25_results)

        # Step 3: Take top-K chunk IDs from fused ranking
        top_chunk_ids = [r["chunk_id"] for r in fused[:top_k]]

        # Step 4: Fetch chunk text from PostgreSQL
        enriched = await self._fetch_chunks(top_chunk_ids, fused[:top_k])

        logger.info(
            f"Hybrid retrieved {len(enriched)} chunks "
            f"(vector={len(vector_results)}, bm25={len(bm25_results)} candidates)"
        )
        return enriched

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[dict],
        bm25_results: list[dict],
    ) -> list[dict]:
        """
        Combine two ranked lists using RRF.

        Each result gets: score += 1 / (k + rank)
        Final ranking is by total RRF score descending.
        """
        rrf_scores: dict[str, dict] = {}

        # Process vector search results
        for rank, result in enumerate(vector_results, start=1):
            cid = result["chunk_id"]
            if cid not in rrf_scores:
                rrf_scores[cid] = {"chunk_id": cid, "rrf_score": 0.0,
                                    "vector_score": None, "bm25_score": None,
                                    "vector_rank": None, "bm25_rank": None}
            rrf_scores[cid]["rrf_score"] += 1.0 / (RRF_K + rank)
            rrf_scores[cid]["vector_score"] = result.get("score")
            rrf_scores[cid]["vector_rank"] = rank

        # Process BM25 results
        for rank, result in enumerate(bm25_results, start=1):
            cid = result["chunk_id"]
            if cid not in rrf_scores:
                rrf_scores[cid] = {"chunk_id": cid, "rrf_score": 0.0,
                                    "vector_score": None, "bm25_score": None,
                                    "vector_rank": None, "bm25_rank": None}
            rrf_scores[cid]["rrf_score"] += 1.0 / (RRF_K + rank)
            rrf_scores[cid]["bm25_score"] = result.get("bm25_score")
            rrf_scores[cid]["bm25_rank"] = rank

        # Sort by RRF score descending
        fused = sorted(rrf_scores.values(), key=lambda x: x["rrf_score"], reverse=True)
        return fused

    async def _fetch_chunks(
        self, chunk_ids: list[str], fused_results: list[dict]
    ) -> list[dict]:
        """Fetch chunk text/metadata from PostgreSQL and merge with RRF scores."""
        if not chunk_ids:
            return []

        stmt = select(Chunk).where(Chunk.id.in_(chunk_ids))
        result = await self.db.execute(stmt)
        chunks_by_id = {c.id: c for c in result.scalars().all()}

        # Build a lookup from fused results for scores
        scores_by_id = {r["chunk_id"]: r for r in fused_results}

        enriched = []
        for cid in chunk_ids:
            chunk = chunks_by_id.get(cid)
            if not chunk:
                continue
            scores = scores_by_id.get(cid, {})
            enriched.append({
                "chunk_id": chunk.id,
                "text": chunk.text,
                "score": scores.get("rrf_score", 0.0),      # Used by prompt engine
                "vector_score": scores.get("vector_score"),
                "bm25_score": scores.get("bm25_score"),
                "vector_rank": scores.get("vector_rank"),
                "bm25_rank": scores.get("bm25_rank"),
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "document_id": chunk.document_id,
                "char_count": chunk.char_count,
            })
        return enriched

    async def _vector_only(self, query: str, top_k: int) -> list[dict]:
        """Fallback: pure vector search (same as Phase 1 Retriever)."""
        query_embedding = await self.embedder.embed_query(query)
        vector_results = self.vector_store.search(query_embedding, top_k=top_k)
        if not vector_results:
            return []

        chunk_ids = [r["chunk_id"] for r in vector_results]
        stmt = select(Chunk).where(Chunk.id.in_(chunk_ids))
        result = await self.db.execute(stmt)
        chunks_by_id = {c.id: c for c in result.scalars().all()}
        scores_by_id = {r["chunk_id"]: r for r in vector_results}

        enriched = []
        for cid in chunk_ids:
            chunk = chunks_by_id.get(cid)
            if not chunk:
                continue
            enriched.append({
                "chunk_id": chunk.id,
                "text": chunk.text,
                "score": scores_by_id[cid]["score"],
                "vector_score": scores_by_id[cid]["score"],
                "bm25_score": None,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "document_id": chunk.document_id,
                "char_count": chunk.char_count,
            })
        return enriched
