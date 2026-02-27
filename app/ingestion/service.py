"""
Ingestion Service - Orchestrates the full document ingestion pipeline.

Pipeline:
  1. Save uploaded file to disk
  2. Parse PDF -> extract text per page
  3. Chunk text into overlapping segments
  4. Generate embeddings for each chunk
  5. Save chunks to PostgreSQL
  6. Add embeddings to FAISS vector index
  7. Update BM25 index with new chunks  ← Phase 3 addition
  8. Update document status to "ready"
"""

import logging
import os
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.ingestion.chunker import TextChunker
from app.ingestion.embedder import Embedder
from app.ingestion.pdf_parser import PDFParser
from app.models.document import Chunk, Document

logger = logging.getLogger(__name__)


class IngestionService:
    """Coordinates the full document ingestion pipeline."""

    def __init__(self, db: AsyncSession, vector_store, bm25_store=None):
        self.db = db
        self.vector_store = vector_store  # FAISS wrapper (injected)
        self.bm25_store = bm25_store      # BM25 index (injected, optional)
        self.parser = PDFParser()
        self.chunker = TextChunker()
        self.embedder = Embedder()

    async def ingest_document(self, file_path: str, filename: str) -> Document:
        """
        Run the full ingestion pipeline for a document.

        Args:
            file_path: Path to the saved PDF file
            filename: Original filename (for display)

        Returns:
            The Document record (with status "ready" or "error")
        """
        # 1. Create document record in DB (status = "processing")
        file_size = os.path.getsize(file_path)
        document = Document(
            filename=filename,
            file_path=file_path,
            file_size_bytes=file_size,
            embedding_model=settings.openai_embedding_model,
            status="processing",
        )
        self.db.add(document)
        await self.db.commit()
        await self.db.refresh(document)

        logger.info(f"Ingesting document: {filename} (id={document.id})")

        try:
            # 2. Parse PDF
            pages = self.parser.extract_text(file_path)

            # 3. Chunk
            chunks_data = self.chunker.chunk_pages(pages, document.id)

            # 4. Embed
            chunks_data = await self.embedder.embed_chunks(chunks_data)

            # 5. Save chunks to PostgreSQL + add to FAISS
            chunk_records = []
            embeddings_to_add = []

            for chunk_data in chunks_data:
                embedding = chunk_data.pop("embedding")  # Don't store in SQL

                chunk = Chunk(
                    document_id=chunk_data["document_id"],
                    text=chunk_data["text"],
                    chunk_index=chunk_data["chunk_index"],
                    page_number=chunk_data["page_number"],
                    char_count=chunk_data["char_count"],
                    token_count=chunk_data.get("token_count"),
                    metadata_=chunk_data.get("metadata"),
                )
                self.db.add(chunk)
                chunk_records.append(chunk)
                embeddings_to_add.append(embedding)

            # Flush to DB so chunks get their IDs
            await self.db.flush()

            # 6. Add embeddings to FAISS with the chunk DB IDs as metadata
            for i, chunk in enumerate(chunk_records):
                faiss_idx = self.vector_store.add_embedding(
                    embedding=embeddings_to_add[i],
                    chunk_id=chunk.id,
                )
                chunk.faiss_index = faiss_idx

            # Save FAISS index to disk
            self.vector_store.save()

            # 7. Update BM25 index with the new chunks
            if self.bm25_store is not None:
                new_chunks_for_bm25 = [
                    {"id": chunk.id, "text": chunk.text}
                    for chunk in chunk_records
                ]
                self.bm25_store.add_chunks(new_chunks_for_bm25)
                logger.info(f"BM25 index updated: {self.bm25_store.total_chunks} total chunks")

            # 8. Update document status
            document.status = "ready"
            document.chunk_count = len(chunk_records)
            await self.db.commit()

            logger.info(
                f"Document {document.id} ingested successfully: "
                f"{len(chunk_records)} chunks created."
            )
            return document

        except Exception as e:
            logger.error(f"Ingestion failed for {filename}: {e}", exc_info=True)
            document.status = "error"
            document.error_message = str(e)
            await self.db.commit()
            raise
