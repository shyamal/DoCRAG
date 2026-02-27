"""
Database connection setup using SQLAlchemy async engine.

Key concept: We use async database access so FastAPI can handle
many requests concurrently without blocking on DB calls.
"""

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings

# Create the async engine - this is the connection pool to PostgreSQL
engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,   # Log SQL queries when debug=True (great for learning!)
    pool_size=10,
    max_overflow=20,
)

# Session factory - use this to create DB sessions in route handlers
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""
    pass


async def get_db():
    """
    FastAPI dependency: yields a database session per request.
    The 'async with' ensures the session is always closed, even on errors.
    """
    async with AsyncSessionLocal() as session:
        yield session


async def create_tables():
    """Create all tables in the database. Called on app startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
