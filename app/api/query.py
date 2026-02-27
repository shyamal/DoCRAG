"""
Query API Routes

POST /api/v1/query              - Ask a question (with background evaluation)
GET  /api/v1/query/logs         - View query history with evaluation scores
GET  /api/v1/query/stats        - Aggregate monitoring stats
GET  /api/v1/query/prompts      - List available prompt versions
GET  /api/v1/monitoring/dashboard - Full monitoring dashboard
"""

import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.ingest import bm25_store, vector_store
from app.core.security import require_api_key
from app.generation.prompt_registry import ACTIVE_PROMPT_VERSION, list_prompts
from app.generation.service import GenerationService
from app.models.database import get_db
from app.models.document import QueryLog

logger = logging.getLogger(__name__)
router = APIRouter(dependencies=[Depends(require_api_key)])


# --- Request/Response Models ---

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    prompt_version: str | None = Field(
        default=None,
        description="Prompt version to use (e.g. 'v1.0', 'v1.1'). Defaults to active version."
    )
    rewrite_strategy: str = Field(
        default="expand",
        description="Query rewriting strategy: 'expand' (synonyms), 'hyde' (hypothetical doc), 'none'"
    )


class ChunkPreview(BaseModel):
    chunk_id: str
    score: float
    page_number: int | None
    text_preview: str


class QueryMetrics(BaseModel):
    latency_ms: float
    total_tokens: int
    estimated_cost_usd: float
    chunks_retrieved: int
    model: str


class QueryResponse(BaseModel):
    query: str
    rewritten_query: str | None = None
    rewrite_strategy: str | None = None
    response: str
    chunks_used: list[ChunkPreview]
    metrics: QueryMetrics | None = None
    prompt_version: str | None = None
    evaluation_status: str = "pending"
    status: str


# --- Routes ---

@router.post("/query", response_model=QueryResponse)
async def query_knowledge_base(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """
    Ask a question and get a grounded answer with citations.

    Evaluation (faithfulness + context relevance) runs in the background
    and appears in /query/logs a few seconds after the response.
    """
    logger.info(f"Query: '{request.question[:80]}' | prompt={request.prompt_version or ACTIVE_PROMPT_VERSION}")

    service = GenerationService(
        db=db,
        vector_store=vector_store,
        bm25_store=bm25_store,
        prompt_version=request.prompt_version,
        background_tasks=background_tasks,
        rewrite_strategy=request.rewrite_strategy,
    )

    try:
        result = await service.answer(query=request.question)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

    return QueryResponse(
        query=result["query"],
        rewritten_query=result.get("rewritten_query"),
        rewrite_strategy=result.get("rewrite_strategy"),
        response=result["response"],
        chunks_used=[ChunkPreview(**c) for c in result.get("chunks_used", [])],
        metrics=QueryMetrics(**result["metrics"]) if result.get("metrics") else None,
        prompt_version=result.get("prompt_version"),
        evaluation_status="running_in_background",
        status=result["status"],
    )


@router.get("/query/logs")
async def get_query_logs(
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """
    Get recent query logs including evaluation scores.
    Evaluation scores appear a few seconds after each query completes.
    """
    result = await db.execute(
        select(QueryLog)
        .order_by(QueryLog.created_at.desc())
        .limit(limit)
    )
    logs = result.scalars().all()

    return [
        {
            "id": log.id,
            "query": log.user_query[:100] + "..." if len(log.user_query) > 100 else log.user_query,
            "status": log.status,
            "prompt_version": log.prompt_version,
            "latency_ms": log.latency_ms,
            "total_tokens": log.total_tokens,
            "estimated_cost_usd": log.estimated_cost_usd,
            "model": log.chat_model,
            "faithfulness_score": log.faithfulness_score,
            "context_relevance_score": log.context_relevance_score,
            "created_at": log.created_at.isoformat() if log.created_at else None,
        }
        for log in logs
    ]


@router.get("/query/stats")
async def get_query_stats(db: AsyncSession = Depends(get_db)):
    """Aggregate stats: total queries, avg latency, total cost, avg eval scores."""
    result = await db.execute(
        select(
            func.count(QueryLog.id).label("total_queries"),
            func.avg(QueryLog.latency_ms).label("avg_latency_ms"),
            func.sum(QueryLog.estimated_cost_usd).label("total_cost_usd"),
            func.avg(QueryLog.total_tokens).label("avg_tokens"),
            func.avg(QueryLog.faithfulness_score).label("avg_faithfulness"),
            func.avg(QueryLog.context_relevance_score).label("avg_context_relevance"),
            func.count(QueryLog.id).filter(QueryLog.status == "error").label("error_count"),
        )
    )
    row = result.one()
    total = row.total_queries or 0

    return {
        "total_queries": total,
        "error_rate": round((row.error_count or 0) / total, 3) if total > 0 else 0,
        "avg_latency_ms": round(row.avg_latency_ms or 0, 2),
        "total_cost_usd": round(row.total_cost_usd or 0, 6),
        "avg_tokens_per_query": round(row.avg_tokens or 0, 1),
        "avg_faithfulness_score": round(row.avg_faithfulness or 0, 3),
        "avg_context_relevance_score": round(row.avg_context_relevance or 0, 3),
    }


@router.get("/query/prompts")
async def list_prompt_versions():
    """List all available prompt versions and which is currently active."""
    return {
        "active_version": ACTIVE_PROMPT_VERSION,
        "prompts": list_prompts(),
    }


@router.get("/monitoring/dashboard")
async def monitoring_dashboard(db: AsyncSession = Depends(get_db)):
    """
    Full monitoring dashboard with stats broken down by prompt version.
    Use this to compare prompt versions and track KPIs from the PRD.
    """
    # Overall stats
    overall = await db.execute(
        select(
            func.count(QueryLog.id).label("total_queries"),
            func.avg(QueryLog.latency_ms).label("avg_latency_ms"),
            func.sum(QueryLog.estimated_cost_usd).label("total_cost_usd"),
            func.avg(QueryLog.faithfulness_score).label("avg_faithfulness"),
            func.avg(QueryLog.context_relevance_score).label("avg_relevance"),
            func.count(QueryLog.id).filter(QueryLog.status == "error").label("errors"),
        )
    )
    o = overall.one()
    total = o.total_queries or 0

    # Per-prompt-version breakdown — see which prompt performs best
    by_prompt = await db.execute(
        select(
            QueryLog.prompt_version,
            func.count(QueryLog.id).label("count"),
            func.avg(QueryLog.latency_ms).label("avg_latency_ms"),
            func.avg(QueryLog.faithfulness_score).label("avg_faithfulness"),
            func.avg(QueryLog.context_relevance_score).label("avg_relevance"),
            func.sum(QueryLog.estimated_cost_usd).label("total_cost"),
        )
        .group_by(QueryLog.prompt_version)
        .order_by(func.count(QueryLog.id).desc())
    )

    prompt_breakdown = [
        {
            "prompt_version": row.prompt_version or "unknown",
            "query_count": row.count,
            "avg_latency_ms": round(row.avg_latency_ms or 0, 2),
            "avg_faithfulness_score": round(row.avg_faithfulness or 0, 3),
            "avg_context_relevance_score": round(row.avg_relevance or 0, 3),
            "total_cost_usd": round(row.total_cost or 0, 6),
        }
        for row in by_prompt
    ]

    avg_faith = o.avg_faithfulness or 0
    avg_latency = o.avg_latency_ms or 0

    return {
        "summary": {
            "total_queries": total,
            "error_rate": round((o.errors or 0) / total, 3) if total > 0 else 0,
            "avg_latency_ms": round(avg_latency, 2),
            "total_cost_usd": round(o.total_cost_usd or 0, 6),
            "avg_faithfulness_score": round(avg_faith, 3),
            "avg_context_relevance_score": round(o.avg_relevance or 0, 3),
        },
        "by_prompt_version": prompt_breakdown,
        # PRD KPI targets — are we meeting them?
        "kpi_status": {
            "faithfulness_target": 0.85,
            "latency_target_ms": 5000,
            "faithfulness_met": avg_faith >= 0.85,
            "latency_met": avg_latency <= 5000,
        },
    }
