# Enterprise Knowledge Intelligence (EKI)

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?logo=openai)
![License](https://img.shields.io/badge/License-MIT-green)

## 🚀 Overview

EKI is a production-ready Retrieval-Augmented Generation (RAG) system designed for enterprise knowledge retrieval.

It combines hybrid search (vector + keyword), query rewriting, and LLM evaluation to deliver accurate, low-latency responses over large document collections.
> **Production-grade RAG system** — upload your documents, get grounded AI answers with citations, and monitor quality in real time.

EKI lets you build a private knowledge base from PDF documents and query it with natural language. Every answer is grounded in your documents, backed by citations, and scored for faithfulness — no hallucinations, no guesswork.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Streamlit Frontend :8501                      │
│        Chat │ Documents │ Monitoring │ Settings                  │
└─────────────────────┬───────────────────────────────────────────┘
                      │ HTTP  X-API-Key
┌─────────────────────▼───────────────────────────────────────────┐
│                    FastAPI Backend :8000                          │
│                                                                   │
│  INGEST PIPELINE (offline)      QUERY PIPELINE (online)          │
│  ─────────────────────────      ──────────────────────────       │
│  PDF                            Question                         │
│   └─ Parse (pdfplumber)          └─ Rewrite (expand / HyDE)      │
│       └─ Chunk (512 chars)           └─ Hybrid Search            │
│           └─ Embed (OpenAI)              ├─ FAISS (vector)       │
│               ├─ PostgreSQL             ├─ BM25  (keyword)       │
│               ├─ FAISS index             └─ RRF  fusion          │
│               └─ BM25 index                 └─ Build Prompt      │
│                                                 └─ GPT-4o-mini   │
│                                                     └─ Answer    │
└───────┬──────────────┬─────────────────┬───────────────────────-┘
        │              │                 │
   PostgreSQL        Redis           FAISS / BM25
   :5432            :6379           (disk files)
 (metadata,        (semantic       (vector & keyword
  chunks,           query          index)
  logs)             cache)
```

---
## 📊 Performance

- ≤5s average latency
- ≥85% response faithfulness
- Reduced redundant LLM calls via semantic caching

---

## Features

- **Hybrid Retrieval** — combines FAISS vector search and BM25 keyword search, fused with Reciprocal Rank Fusion (RRF) for best-of-both results
- **Query Rewriting** — automatically expands synonyms or generates a Hypothetical Document Embedding (HyDE) before searching
- **Prompt Versioning** — three built-in prompt styles (balanced, strict, structured) with per-version performance metrics so you can A/B test prompts
- **LLM-as-Judge Evaluation** — every response is scored in the background for faithfulness (no hallucination) and context relevance (0–1 scale)
- **Semantic Cache** — identical or near-identical questions (cosine similarity ≥ 0.95) return instantly from Redis without hitting OpenAI
- **Circuit Breaker + Retry** — exponential backoff with jitter; circuit opens after 5 consecutive OpenAI failures and self-heals after 30 seconds
- **API Key Authentication** — sliding-window rate limiting (60 req/min per key), configurable via environment variable
- **Monitoring Dashboard** — real-time KPIs: latency target (≤5 s), faithfulness target (≥85%), cost per query, prompt-version breakdowns
- **Streamlit Frontend** — four-page UI: Chat, Documents, Monitoring, Settings; no JavaScript required
- **One-Command Deploy** — `docker compose up --build` starts Postgres, Redis, and the API together

---

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI 0.115, Uvicorn |
| Database | PostgreSQL 16, SQLAlchemy 2 (async), Alembic |
| Vector search | FAISS-CPU 1.13 |
| Keyword search | BM25 (rank-bm25) |
| Embeddings | OpenAI `text-embedding-3-small` (1 536 dimensions) |
| LLM | OpenAI `gpt-4o-mini` |
| Semantic cache | Redis 7, cosine similarity |
| Frontend | Streamlit |
| PDF parsing | pdfplumber |
| Text chunking | LangChain `RecursiveCharacterTextSplitter` |
| Configuration | Pydantic Settings |
| Containerisation | Docker + Docker Compose |
| Testing | pytest, pytest-asyncio, httpx |
| Linting | Ruff |

---

## Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Docker | 24+ | Required for the recommended setup |
| Docker Compose | v2+ | Bundled with Docker Desktop |
| OpenAI API key | — | [Get one here](https://platform.openai.com/api-keys) |
| Python | 3.12+ | Only needed for local development |

---

## Quick Start (Docker — recommended)

```bash
# 1. Clone the repository
git clone https://github.com/your-org/DoCRAG.git
cd DoCRAG

# 2. Set your OpenAI key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...

# 3. Start the full stack (Postgres + Redis + API)
docker compose up --build

# API is now running at http://localhost:8000
# Interactive API docs at http://localhost:8000/docs
```

```bash
# 4. Start the Streamlit frontend (in a separate terminal)
pip install streamlit requests
streamlit run frontend/app.py

# Frontend is now running at http://localhost:8501
```

Open `http://localhost:8501`, go to **📄 Documents**, upload a PDF, then ask questions in **💬 Chat**.

---

## Environment Variables

Copy `.env.example` to `.env` and fill in the values.

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | ✅ | — | Your OpenAI API key |
| `EKI_API_KEYS` | ✅ | `eki-dev-key-changeme` | Comma-separated valid API keys |
| `DATABASE_URL` | ✅ | `postgresql+asyncpg://eki_user:eki_pass@localhost:5432/eki_db` | PostgreSQL connection string |
| `REDIS_URL` | ❌ | *(empty — cache disabled)* | Redis URL; leave blank to disable semantic cache |
| `DEBUG` | ❌ | `false` | Enable verbose SQL and debug logging |
| `OPENAI_CHAT_MODEL` | ❌ | `gpt-4o-mini` | LLM model for generation |
| `OPENAI_EMBEDDING_MODEL` | ❌ | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | ❌ | `512` | Characters per text chunk |
| `CHUNK_OVERLAP` | ❌ | `64` | Overlap characters between chunks |
| `RETRIEVAL_TOP_K` | ❌ | `5` | Number of chunks retrieved per query |
| `MAX_FILE_SIZE_MB` | ❌ | `50` | Maximum PDF upload size |
| `RATE_LIMIT_REQUESTS` | ❌ | `60` | Max requests per API key per minute |
| `CACHE_SIMILARITY_THRESHOLD` | ❌ | `0.95` | Cosine similarity threshold for cache hit |

**Generate a new API key:**
```bash
python3 -c "import secrets; print('eki-' + secrets.token_hex(16))"
```

---

## API Reference

All endpoints under `/api/v1/` require the header `X-API-Key: <your-key>`.
Interactive docs: `http://localhost:8000/docs`

### Health

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/` | No | Basic health check |
| `GET` | `/health` | No | Health + circuit breaker status |

### Ingestion

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/api/v1/ingest/upload` | Yes | Upload a PDF and ingest it |
| `GET` | `/api/v1/ingest/documents` | Yes | List all ingested documents |
| `GET` | `/api/v1/ingest/documents/{id}` | Yes | Get document details |
| `GET` | `/api/v1/ingest/stats` | No | FAISS index statistics |

### Query

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/api/v1/query` | Yes | Ask a question and get a grounded answer |
| `GET` | `/api/v1/query/logs` | Yes | Recent query history with evaluation scores |
| `GET` | `/api/v1/query/stats` | Yes | Aggregate metrics (latency, cost, faithfulness) |
| `GET` | `/api/v1/query/prompts` | No | Available prompt versions |
| `GET` | `/api/v1/monitoring/dashboard` | Yes | Full dashboard with KPI status |

### Example: Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/ingest/upload \
  -H "X-API-Key: eki-dev-key-changeme" \
  -F "file=@my-document.pdf"
```

### Example: Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "X-API-Key: eki-dev-key-changeme" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the remote work policy?",
    "top_k": 5,
    "rewrite_strategy": "expand"
  }'
```

**Response:**
```json
{
  "query": "What is the remote work policy?",
  "rewritten_query": "remote work, work from home, WFH, telecommute...",
  "response": "Remote employees may work from any approved location...",
  "chunks_used": [
    {
      "chunk_id": "abc-123",
      "score": 0.87,
      "page_number": 3,
      "text_preview": "Remote employees may work from any location..."
    }
  ],
  "metrics": {
    "latency_ms": 1842,
    "total_tokens": 784,
    "estimated_cost_usd": 0.000163
  },
  "evaluation_status": "running_in_background",
  "status": "success"
}
```

---

## How It Works

### Ingestion Pipeline (offline — runs on PDF upload)

```
1. Parse     pdfplumber extracts text page-by-page, cleans artifacts
2. Chunk     LangChain splits text into 512-character chunks with 64-char overlap
             (overlap ensures context is never lost at a boundary)
3. Embed     OpenAI text-embedding-3-small turns each chunk into 1 536 floats
             Processed in batches of 100 to stay under API rate limits
4. Store     Each chunk saved to PostgreSQL with its text, page number, and metadata
5. Index     Each embedding added to FAISS (position 0, 1, 2…)
             The FAISS position is written back into the PostgreSQL chunk row
6. BM25      All chunk texts added to the BM25 keyword index
7. Persist   FAISS index and BM25 model saved to disk
```

### Query Pipeline (online — runs on every question)

```
1. Cache      Embed the question; if cosine similarity ≥ 0.95 to a cached query,
              return the cached answer instantly (no OpenAI call)
2. Rewrite    Expand synonyms (default) or generate a HyDE hypothetical document
3. Retrieve   Run the rewritten query through both FAISS and BM25 simultaneously
4. Fuse       Reciprocal Rank Fusion merges the two ranked lists:
              score = 1/(60 + rank_vector) + 1/(60 + rank_bm25)
5. Fetch      Load the top-K chunk texts from PostgreSQL
6. Prompt     Assemble system prompt + numbered context blocks + user question
7. Generate   Call GPT-4o-mini with temperature=0.0 for deterministic answers
8. Cache      Store the new answer in Redis for future similar queries
9. Log        Write all metrics (latency, tokens, cost) to the query_logs table
10. Evaluate  Background task scores faithfulness and context relevance (LLM-as-judge)
```

### Hybrid Retrieval — Why Both FAISS and BM25?

| | FAISS (vector) | BM25 (keyword) |
|---|---|---|
| Strength | Semantic similarity ("right to be forgotten" ≈ "erasure right") | Exact term matching ("GDPR Article 17") |
| Weakness | Misses precise product codes, names, acronyms | Misses paraphrases and synonyms |

**RRF fusion** means you get the best of both: a document that ranks highly in either search is promoted in the final results.

---

## Prompt Versions

Three prompt templates are registered at startup. You can specify which to use per query, and the monitoring dashboard shows per-version metrics so you can compare them.

| Version | Style | Best for |
|---|---|---|
| `v1.0` | Balanced | General-purpose Q&A |
| `v1.1` | Strict | When minimising hallucination is critical |
| `v1.2` | Structured | When you want bullet-point formatted answers |

Switch prompt version in the Chat page settings, or via the API: `"prompt_version": "v1.1"`.

---

## Project Structure

```
DoCRAG/
├── main.py                         # FastAPI app entry point, migrations on startup
├── requirements.txt                # Backend Python dependencies
├── Dockerfile                      # Multi-stage build (builder + runtime)
├── docker-compose.yml              # Postgres + Redis + API orchestration
├── alembic.ini                     # Database migration config
├── pytest.ini                      # Test runner config
├── ruff.toml                       # Linter config
│
├── app/
│   ├── api/
│   │   ├── ingest.py               # Upload, list, stats endpoints
│   │   └── query.py                # Query, logs, stats, dashboard endpoints
│   ├── cache/
│   │   └── semantic_cache.py       # Redis semantic cache (cosine similarity)
│   ├── core/
│   │   ├── config.py               # All settings via Pydantic Settings + .env
│   │   ├── security.py             # API key auth + sliding window rate limiter
│   │   └── resilience.py           # Circuit breaker + exponential backoff retry
│   ├── evaluation/
│   │   ├── scorer.py               # LLM-as-judge: faithfulness + context relevance
│   │   └── runner.py               # Background evaluation task
│   ├── generation/
│   │   ├── llm_client.py           # OpenAI chat completion wrapper
│   │   ├── prompt_engine.py        # Assembles system + context + user prompt
│   │   ├── prompt_registry.py      # Versioned prompt templates (v1.0, v1.1, v1.2)
│   │   └── service.py              # Full query pipeline orchestrator
│   ├── ingestion/
│   │   ├── pdf_parser.py           # pdfplumber text extraction
│   │   ├── chunker.py              # RecursiveCharacterTextSplitter
│   │   ├── embedder.py             # OpenAI embeddings, batched
│   │   └── service.py              # Full ingestion pipeline orchestrator
│   ├── models/
│   │   ├── database.py             # Async SQLAlchemy engine + session factory
│   │   └── document.py             # Document, Chunk, QueryLog ORM models
│   ├── monitoring/
│   │   └── logger.py               # QueryLog persistence helper
│   └── retrieval/
│       ├── vector_store.py         # FAISS index wrapper (add, search, save, load)
│       ├── bm25_store.py           # BM25 keyword index wrapper
│       ├── retriever.py            # Pure vector retriever
│       ├── hybrid_retriever.py     # FAISS + BM25 with RRF fusion
│       └── query_rewriter.py       # Synonym expansion + HyDE strategies
│
├── migrations/
│   ├── env.py                      # Alembic environment (async → sync URL conversion)
│   └── versions/
│       └── da7b11ac2845_initial_schema.py  # Creates documents, chunks, query_logs
│
├── frontend/
│   ├── app.py                      # Streamlit app: Chat, Documents, Monitoring, Settings
│   ├── api_client.py               # EKIClient HTTP wrapper
│   └── requirements.txt            # streamlit, requests
│
├── tests/
│   ├── conftest.py                 # Pytest fixtures
│   ├── test_api_integration.py     # End-to-end API tests
│   ├── test_semantic_cache.py      # Cache hit/miss tests
│   ├── test_resilience.py          # Circuit breaker state tests
│   └── test_evaluation.py          # Scorer tests
│
└── data/                           # Runtime data (git-ignored)
    ├── uploads/                    # Uploaded PDFs
    └── faiss/                      # FAISS index files
```

---

## Local Development

Useful if you want auto-reload during development without rebuilding Docker images.

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt

# Start external services (Postgres + Redis via Docker)
docker compose up postgres redis -d

# Run the API with hot reload
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Run the Streamlit frontend (separate terminal)
pip install -r frontend/requirements.txt
streamlit run frontend/app.py
```

### Database Migrations

```bash
# Apply all pending migrations
alembic upgrade head

# Create a new migration after changing models
alembic revision --autogenerate -m "add new column"

# Roll back the last migration
alembic downgrade -1

# View migration history
alembic history
```

---

## Running Tests

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v --tb=short

# Run a specific test file
pytest tests/test_api_integration.py

# Run tests matching a pattern
pytest -k "cache"

# Run with coverage report
pytest --cov=app tests/
```

---

## Docker Reference

```bash
# First run — build images and start all services
docker compose up --build

# Start in background
docker compose up -d

# Tail API logs
docker compose logs -f api

# Rebuild API image only (after code changes)
docker compose build api && docker compose up -d api

# Stop all services (data volumes preserved)
docker compose down

# Stop and delete all data volumes (fresh start)
docker compose down -v

# Open a shell inside the API container
docker exec -it eki_api bash

# Check data directory inside the container
docker exec eki_api ls -la /app/data/
```

---

## Monitoring & Evaluation

The **📊 Monitoring** page and `/api/v1/monitoring/dashboard` endpoint show:

| KPI | Target | Description |
|---|---|---|
| Faithfulness | ≥ 85% | Answers grounded in retrieved context |
| Avg Latency | ≤ 5 000 ms | End-to-end response time |
| Context Relevance | — | How well retrieved chunks match the question |
| Cost per Query | — | Estimated USD, tracked per prompt version |

Evaluation scores are computed **after** the response is returned to the user (background task), so they never add latency. Scores appear in the logs within a few seconds.

---

## Security Notes

- Never commit `.env` to version control (it is in `.gitignore`)
- Rotate `EKI_API_KEYS` regularly; generate new keys with the command above
- Set `allow_origins` in `main.py` to your specific frontend domain in production (currently `["*"]`)
- Run behind a reverse proxy (nginx, Caddy) with TLS in production
- The default PostgreSQL password (`eki_pass`) should be changed in production

---

## License

MIT License — see [LICENSE](LICENSE) for details.
