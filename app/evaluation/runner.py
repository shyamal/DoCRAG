"""
Evaluation Runner - Runs evaluation asynchronously after each query.

KEY DESIGN DECISION: Why run evaluation in the background?

Option A (inline): Score every answer before returning it to the user.
  ✅ Score is immediately available
  ❌ Adds 1-3 seconds to every query (bad UX)

Option B (background task): Return the answer immediately, score it async.
  ✅ No added latency for the user
  ✅ Scores appear in the DB a few seconds later
  ❌ Score not in the immediate API response (available via /query/logs)

We use Option B (FastAPI BackgroundTasks) for production-like behavior.
This is how systems like LangSmith and Arize work — they collect data
in the background without blocking the user.
"""

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.evaluation.scorer import EvaluationScorer
from app.models.document import QueryLog

logger = logging.getLogger(__name__)


async def run_evaluation_background(
    query_log_id: str,
    question: str,
    answer: str,
    retrieved_chunks: list[dict],
    session_factory: async_sessionmaker,
):
    """
    Background task: score a query response and update the QueryLog record.

    Called via FastAPI BackgroundTasks after the response is sent to the user.

    Args:
        query_log_id: The QueryLog DB record to update with scores
        question: Original user question
        answer: The generated answer
        retrieved_chunks: Chunks that were used as context
        session_factory: DB session factory (can't pass the request-scoped session)
    """
    logger.info(f"Running background evaluation for query_log {query_log_id}")

    scorer = EvaluationScorer()

    try:
        scores = await scorer.score(
            question=question,
            context_chunks=retrieved_chunks,
            answer=answer,
        )

        # Write scores back to the QueryLog record
        # We need a fresh DB session since the request session is already closed
        async with session_factory() as db:
            result = await db.execute(
                select(QueryLog).where(QueryLog.id == query_log_id)
            )
            log = result.scalar_one_or_none()

            if log:
                log.faithfulness_score = scores["faithfulness_score"]
                log.context_relevance_score = scores["context_relevance_score"]
                await db.commit()
                logger.info(
                    f"Evaluation saved: faithfulness={scores['faithfulness_score']:.2f}, "
                    f"relevance={scores['context_relevance_score']:.2f}"
                )
            else:
                logger.warning(f"QueryLog {query_log_id} not found for evaluation update")

    except Exception as e:
        logger.error(f"Background evaluation failed for {query_log_id}: {e}", exc_info=True)
        # Don't re-raise — background task failure should not surface to the user
