"""
Ingestion API Routes

POST /api/v1/ingest/upload  - Upload a PDF document
GET  /api/v1/ingest/documents - List all documents
GET  /api/v1/ingest/documents/{id} - Get document details
"""

import logging
import os
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.security import require_api_key
from app.ingestion.service import IngestionService
from app.models.database import get_db
from app.models.document import Document
from app.retrieval.bm25_store import BM25Store
from app.retrieval.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)
# All routes in this router require a valid API key
router = APIRouter(dependencies=[Depends(require_api_key)])

# Shared singleton stores (loaded once, reused across all requests)
vector_store = FAISSVectorStore()
bm25_store = BM25Store()


# --- Response Models ---

class DocumentResponse(BaseModel):
    id: str
    filename: str
    status: str
    chunk_count: int
    file_size_bytes: int
    embedding_model: str
    upload_date: str

    class Config:
        from_attributes = True


# --- Routes ---

@router.post("/ingest/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a PDF document and ingest it into the knowledge base.

    Steps:
    1. Validate file type and size
    2. Save to disk
    3. Run ingestion pipeline (parse -> chunk -> embed -> store)
    4. Return document record
    """
    # Validate file type
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Validate file size (read into memory briefly to check size)
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size: {settings.max_file_size_mb}MB"
        )

    # Save file to upload directory
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / file.filename

    with open(file_path, "wb") as f:
        f.write(content)

    logger.info(f"File saved: {file_path} ({len(content)} bytes)")

    # Run ingestion pipeline
    service = IngestionService(db=db, vector_store=vector_store, bm25_store=bm25_store)

    try:
        document = await service.ingest_document(
            file_path=str(file_path),
            filename=file.filename,
        )
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return DocumentResponse(
        id=document.id,
        filename=document.filename,
        status=document.status,
        chunk_count=document.chunk_count,
        file_size_bytes=document.file_size_bytes,
        embedding_model=document.embedding_model,
        upload_date=document.upload_date.isoformat(),
    )


@router.get("/ingest/documents", response_model=list[DocumentResponse])
async def list_documents(db: AsyncSession = Depends(get_db)):
    """List all uploaded documents."""
    result = await db.execute(select(Document).order_by(Document.upload_date.desc()))
    documents = result.scalars().all()

    return [
        DocumentResponse(
            id=d.id,
            filename=d.filename,
            status=d.status,
            chunk_count=d.chunk_count,
            file_size_bytes=d.file_size_bytes,
            embedding_model=d.embedding_model,
            upload_date=d.upload_date.isoformat(),
        )
        for d in documents
    ]


@router.get("/ingest/documents/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: str, db: AsyncSession = Depends(get_db)):
    """Get details for a specific document."""
    result = await db.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    return DocumentResponse(
        id=document.id,
        filename=document.filename,
        status=document.status,
        chunk_count=document.chunk_count,
        file_size_bytes=document.file_size_bytes,
        embedding_model=document.embedding_model,
        upload_date=document.upload_date.isoformat(),
    )


@router.get("/ingest/stats")
async def vector_store_stats():
    """Get vector store statistics."""
    return {
        "total_vectors": vector_store.total_vectors,
        "embedding_dimension": settings.embedding_dimension,
        "index_path": settings.faiss_index_path,
    }
