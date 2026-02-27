"""
EKI - Enterprise Knowledge Intelligence
Main FastAPI application entry point.

Run with: uvicorn main:app --reload
"""

import logging
from contextlib import asynccontextmanager

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings

# Configure basic logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_migrations():
    """
    Run Alembic migrations on startup (applies any pending schema changes).

    KEY CONCEPT — production pattern:
      Instead of create_all(), we run 'alembic upgrade head' programmatically.
      This means:
      - New columns are added safely with ALTER TABLE
      - Already-applied migrations are skipped (idempotent)
      - Every schema change is tracked and reversible
    """
    logger.info("Running database migrations...")
    alembic_cfg = AlembicConfig("alembic.ini")
    alembic_command.upgrade(alembic_cfg, "head")
    logger.info("Database migrations complete.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan events: run migrations and init optional Redis cache on startup."""
    logger.info("Starting EKI application...")
    run_migrations()

    # Initialize semantic cache (optional — skipped if REDIS_URL not set)
    if settings.redis_url:
        from app.cache.semantic_cache import init_cache
        await init_cache(
            redis_url=settings.redis_url,
            similarity_threshold=settings.cache_similarity_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
            max_entries=settings.cache_max_entries,
        )
    else:
        logger.info(
            "Redis not configured — semantic cache disabled "
            "(set REDIS_URL=redis://localhost:6379 to enable)"
        )

    yield
    logger.info("EKI application shutting down.")


# Create the FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Production-grade RAG system with evaluation and monitoring.",
    lifespan=lifespan,
)

# CORS middleware - allows a frontend (React, etc.) to call our API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint."""
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "status": "running",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """
    Detailed health check including circuit breaker status.
    Docker and load balancers call this endpoint to verify the service is alive.
    """
    from app.core.resilience import openai_chat_breaker, openai_embeddings_breaker
    return {
        "status": "healthy",
        "debug": settings.debug,
        "circuit_breakers": {
            "openai_chat": openai_chat_breaker.get_status(),
            "openai_embeddings": openai_embeddings_breaker.get_status(),
        },
    }


# Register API routers
from app.api import ingest, query

app.include_router(ingest.router, prefix="/api/v1", tags=["Ingestion"])
app.include_router(query.router, prefix="/api/v1", tags=["Query"])
