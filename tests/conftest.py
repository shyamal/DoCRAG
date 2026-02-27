import tempfile

"""
Pytest configuration and shared fixtures for the EKI test suite.

KEY CONCEPT — Test Fixtures:
  Fixtures are reusable setup functions. Instead of repeating setup code
  in every test, you declare it once and pytest injects it.

  @pytest.fixture
  def my_thing():
      return create_the_thing()

  def test_uses_thing(my_thing):  # ← pytest injects it
      assert my_thing.works()

KEY CONCEPT — In-Memory SQLite for Tests:
  Tests should NEVER use the real PostgreSQL database (it's stateful, slow,
  and tests could corrupt real data). Instead, we use SQLite in-memory mode:
  - Lives entirely in RAM
  - Deleted after each test
  - SQLAlchemy ORM works identically on both

KEY CONCEPT — AsyncClient for HTTP tests:
  httpx.AsyncClient with ASGITransport lets us call our FastAPI app
  directly in memory — no running server needed. Much faster than
  spinning up uvicorn and hitting it over the network.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

# Import singletons so we can reset them between tests
import app.api.ingest as ingest_module
from app.models.database import Base, get_db
from app.retrieval.bm25_store import BM25Store
from app.retrieval.vector_store import FAISSVectorStore
from main import app

# ── Database Fixtures ────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def test_db():
    """
    In-memory async SQLite database for testing.

    Creates fresh tables before each test, drops them after.
    Using aiosqlite driver for async SQLite support.
    """
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )

    # Create all tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Session factory for tests
    TestSessionLocal = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )

    yield TestSessionLocal

    # Tear down
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(test_db):
    """Single async DB session for a test."""
    async with test_db() as session:
        yield session


# ── Mock Fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def mock_openai_chat():
    """
    Mock OpenAI chat completion response.

    Returns a realistic-looking response object so tests don't need
    a real API key and run instantly.
    """
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = (
        "Based on the provided context, the answer is: This is a test response."
    )
    mock_response.usage.prompt_tokens = 150
    mock_response.usage.completion_tokens = 30
    mock_response.usage.total_tokens = 180
    return mock_response


@pytest.fixture
def mock_embedding():
    """A realistic fake embedding vector (1536 dims, all 0.1)."""
    return [0.1] * 1536


@pytest.fixture
def mock_openai_embedding_response(mock_embedding):
    """Mock OpenAI embeddings response."""
    mock_response = MagicMock()
    mock_response.data = [MagicMock(embedding=mock_embedding)]
    return mock_response


# ── HTTP Client Fixture ──────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def client(test_db):
    """
    AsyncClient with the FastAPI app + test database.

    We override the get_db dependency so the app uses our in-memory
    SQLite database instead of the real PostgreSQL one.
    This is FastAPI's Dependency Override pattern.

    We also reset the vector_store and bm25_store singletons so each test
    starts with clean, empty indices (no contamination from previous tests
    or from real on-disk FAISS/BM25 data).
    """
    async def override_get_db():
        async with test_db() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    # ── Reset in-memory vector/BM25 stores for test isolation ──
    # The singletons load from disk at import time. We reset their in-memory
    # state directly, so each test starts with empty indices without
    # corrupting the real on-disk data.
    import faiss as _faiss

    # Save original state
    orig_faiss_index = ingest_module.vector_store.index
    orig_faiss_map = list(ingest_module.vector_store.chunk_id_map)
    orig_bm25 = ingest_module.bm25_store.bm25
    orig_bm25_ids = list(ingest_module.bm25_store.chunk_ids)
    orig_bm25_texts = list(ingest_module.bm25_store.chunk_texts)

    # Reset to empty state
    ingest_module.vector_store.index = _faiss.IndexFlatL2(
        ingest_module.vector_store.dimension
    )
    ingest_module.vector_store.chunk_id_map = []
    ingest_module.bm25_store.bm25 = None
    ingest_module.bm25_store.chunk_ids = []
    ingest_module.bm25_store.chunk_texts = []

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac

    # Restore original state
    ingest_module.vector_store.index = orig_faiss_index
    ingest_module.vector_store.chunk_id_map = orig_faiss_map
    ingest_module.bm25_store.bm25 = orig_bm25
    ingest_module.bm25_store.chunk_ids = orig_bm25_ids
    ingest_module.bm25_store.chunk_texts = orig_bm25_texts

    app.dependency_overrides.clear()


@pytest.fixture
def api_key():
    """Test API key matching what's in the test settings."""
    return "eki-dev-key-changeme"


@pytest.fixture
def auth_headers(api_key):
    """Authorization headers for authenticated requests."""
    return {"X-API-Key": api_key}
