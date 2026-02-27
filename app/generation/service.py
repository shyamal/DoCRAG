"""
Generation Service - Orchestrates retrieval + generation (the RAG loop).

Phase 2 additions:
- Prompt versioning: tracks which prompt template produced each answer
- Background evaluation: faithfulness + context relevance scored async
- Evaluation scores written back to QueryLog without blocking the user

Phase 4 additions:
- Semantic cache: check Redis for similar past queries before calling LLM
  If hit (cosine similarity >= 0.95), return cached answer instantly
  Cache is optional — service degrades gracefully when Redis is down
"""

import logging
import time

from fastapi import BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.evaluation.runner import run_evaluation_background
from app.generation.llm_client import LLMClient
from app.generation.prompt_engine import PromptEngine
from app.models.database import AsyncSessionLocal
from app.monitoring.logger import QueryLogger
from app.retrieval.bm25_store import BM25Store
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.query_rewriter import QueryRewriter
from app.retrieval.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)


class GenerationService:
    """Runs the full RAG pipeline for a user query."""

    def __init__(
        self,
        db: AsyncSession,
        vector_store: FAISSVectorStore,
        bm25_store: BM25Store = None,
        prompt_version: str = None,
        background_tasks: BackgroundTasks = None,
        rewrite_strategy: str = "expand",
    ):
        self.db = db
        self.retriever = HybridRetriever(db, vector_store, bm25_store or BM25Store())
        self.query_rewriter = QueryRewriter()
        self.prompt_engine = PromptEngine(prompt_version=prompt_version)
        self.llm_client = LLMClient()
        self.query_logger = QueryLogger(db)
        self.background_tasks = background_tasks
        self.rewrite_strategy = rewrite_strategy

        # Semantic cache (imported lazily to avoid hard Redis dependency)
        from app.cache.semantic_cache import get_cache
        self.cache = get_cache()  # None if Redis not configured

    async def answer(self, query: str) -> dict:
        """
        Answer a user query using RAG, with semantic caching.

        Flow:
          1. Check semantic cache (skip if Redis unavailable)
          2. Rewrite query for better retrieval
          3. Embed query + retrieve chunks (FAISS + BM25)
          4. Build versioned prompt
          5. Generate response via LLM
          6. Cache the response
          7. Log to DB + schedule background evaluation
          8. Return enriched response

        Args:
            query: The user's question

        Returns:
            Dict with response, citations, chunks used, and all metrics
        """
        total_start = time.time()

        try:
            # ── Step 0: Check semantic cache ────────────────────────────────
            # Embed query first so we can check the cache
            if self.cache is not None:
                from app.ingestion.embedder import Embedder
                embedder = Embedder()
                query_embedding = await embedder.embed_query(query)

                cached_result = await self.cache.get(query_embedding, query_text=query)
                if cached_result:
                    # Cache hit! Return immediately without calling LLM
                    total_latency_ms = (time.time() - total_start) * 1000
                    logger.info(
                        f"Cache HIT — saved LLM call | "
                        f"similarity={cached_result['similarity']:.3f} | "
                        f"latency={total_latency_ms:.0f}ms"
                    )
                    return {
                        "query": query,
                        "rewritten_query": None,
                        "rewrite_strategy": None,
                        "response": cached_result["response"],
                        "chunks_used": [],
                        "metrics": {
                            "latency_ms": round(total_latency_ms, 2),
                            "total_tokens": 0,
                            "estimated_cost_usd": 0.0,
                            "chunks_retrieved": 0,
                            "model": "cache",
                        },
                        "prompt_version": self.prompt_engine.prompt_version,
                        "cache_hit": True,
                        "cache_similarity": round(cached_result["similarity"], 3),
                        "status": "success",
                    }

            # ── Step 1: Rewrite query for better retrieval, then retrieve ────
            rewrite_result = await self.query_rewriter.rewrite(
                query, strategy=self.rewrite_strategy
            )
            retrieval_query = rewrite_result["rewritten_query"]
            retrieved_chunks = await self.retriever.retrieve(retrieval_query)

            if not retrieved_chunks:
                return {
                    "query": query,
                    "response": "I couldn't find any relevant information in the knowledge base. Please make sure documents have been uploaded.",
                    "chunks_used": [],
                    "status": "no_context",
                    "prompt_version": self.prompt_engine.prompt_version,
                }

            # ── Step 2: Build versioned prompt ──────────────────────────────
            system_prompt, user_message = self.prompt_engine.build_prompt(
                query=query,
                retrieved_chunks=retrieved_chunks,
            )

            # ── Step 3: Generate response ────────────────────────────────────
            llm_result = await self.llm_client.generate(system_prompt, user_message)

            total_latency_ms = (time.time() - total_start) * 1000

            # ── Step 4: Store response in semantic cache ─────────────────────
            if self.cache is not None:
                # query_embedding was computed in Step 0 (cache miss path)
                await self.cache.set(
                    query_text=query,
                    query_embedding=query_embedding,
                    response=llm_result["response"],
                )
            elif settings.redis_url:
                # Cache enabled but we didn't embed yet (cache wasn't initialized)
                # This handles the case where embed_query wasn't called in step 0
                pass

            # ── Step 5: Log query to database ────────────────────────────────
            chunk_ids = [c["chunk_id"] for c in retrieved_chunks]
            log_entry = await self.query_logger.log(
                user_query=query,
                response=llm_result["response"],
                retrieved_chunk_ids=chunk_ids,
                latency_ms=total_latency_ms,
                prompt_tokens=llm_result["prompt_tokens"],
                completion_tokens=llm_result["completion_tokens"],
                total_tokens=llm_result["total_tokens"],
                estimated_cost_usd=llm_result["estimated_cost_usd"],
                chat_model=llm_result["model"],
                embedding_model=settings.openai_embedding_model,
                prompt_version=self.prompt_engine.prompt_version,
            )

            # ── Step 6: Schedule background evaluation ───────────────────────
            if self.background_tasks and log_entry:
                self.background_tasks.add_task(
                    run_evaluation_background,
                    query_log_id=log_entry.id,
                    question=query,
                    answer=llm_result["response"],
                    retrieved_chunks=retrieved_chunks,
                    session_factory=AsyncSessionLocal,
                )
                logger.debug(f"Evaluation scheduled for query_log {log_entry.id}")

            # ── Step 7: Return enriched response ─────────────────────────────
            return {
                "query": query,
                "rewritten_query": rewrite_result["rewritten_query"],
                "rewrite_strategy": rewrite_result["strategy_used"],
                "response": llm_result["response"],
                "chunks_used": [
                    {
                        "chunk_id": c["chunk_id"],
                        "score": round(c["score"], 4),
                        "page_number": c["page_number"],
                        "text_preview": c["text"][:200] + "..." if len(c["text"]) > 200 else c["text"],
                    }
                    for c in retrieved_chunks
                ],
                "metrics": {
                    "latency_ms": round(total_latency_ms, 2),
                    "total_tokens": llm_result["total_tokens"],
                    "estimated_cost_usd": round(llm_result["estimated_cost_usd"], 6),
                    "chunks_retrieved": len(retrieved_chunks),
                    "model": llm_result["model"],
                },
                "prompt_version": self.prompt_engine.prompt_version,
                "cache_hit": False,
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Generation failed for query '{query[:50]}': {e}", exc_info=True)
            await self.query_logger.log(
                user_query=query,
                status="error",
                error_message=str(e),
                prompt_version=self.prompt_engine.prompt_version,
            )
            raise
