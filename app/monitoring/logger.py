"""
Query Logger - Persists every query and its metrics to PostgreSQL.

This is your observability layer. Every query gets logged with:
- The question asked
- The answer given
- Which chunks were used
- Latency, token count, cost
- Model versions used
- Prompt version (Phase 2)

This data lets you:
- Debug poor answers (which chunks were retrieved?)
- Track costs over time
- Build monitoring dashboards
- Run offline evaluations
- Compare prompt versions by their evaluation scores
"""

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import QueryLog

logger = logging.getLogger(__name__)


class QueryLogger:
    """Logs query executions to the database."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def log(
        self,
        user_query: str,
        response: str | None = None,
        retrieved_chunk_ids: list[str] | None = None,
        latency_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        estimated_cost_usd: float | None = None,
        chat_model: str | None = None,
        embedding_model: str | None = None,
        prompt_version: str | None = None,
        faithfulness_score: float | None = None,
        context_relevance_score: float | None = None,
        status: str = "success",
        error_message: str | None = None,
    ) -> QueryLog:
        """
        Create a QueryLog record in the database.
        Silently handles DB errors to avoid breaking the user-facing response.
        """
        try:
            log_entry = QueryLog(
                user_query=user_query,
                response=response,
                retrieved_chunk_ids=retrieved_chunk_ids,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=estimated_cost_usd,
                chat_model=chat_model,
                embedding_model=embedding_model,
                prompt_version=prompt_version,
                faithfulness_score=faithfulness_score,
                context_relevance_score=context_relevance_score,
                status=status,
                error_message=error_message,
            )
            self.db.add(log_entry)
            await self.db.commit()
            await self.db.refresh(log_entry)

            logger.debug(f"Query logged: id={log_entry.id} status={status} prompt={prompt_version}")
            return log_entry

        except Exception as e:
            logger.error(f"Failed to log query: {e}", exc_info=True)
            # Don't re-raise - logging failure shouldn't break the response
