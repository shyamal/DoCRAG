"""
Text Chunker - Split document text into overlapping chunks.

KEY CONCEPT for RAG:
  Chunk size is one of the most important hyperparameters.
  - Too small: chunks lose context, answers are fragmented
  - Too large: noisy retrieval, more tokens = higher cost
  - Overlap: ensures sentences near chunk boundaries aren't lost

We use LangChain's RecursiveCharacterTextSplitter which splits by:
  1. Double newlines (paragraph breaks) first
  2. Single newlines
  3. Sentences (". ")
  4. Words
  5. Characters (last resort)

This produces semantically coherent chunks.
"""

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings

logger = logging.getLogger(__name__)


class TextChunker:
    """Splits extracted text into overlapping chunks for embedding."""

    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],  # Priority order
            length_function=len,
        )

    def chunk_pages(self, pages: list[dict], document_id: str) -> list[dict]:
        """
        Chunk a list of pages into a flat list of chunk dicts.

        Args:
            pages: Output from PDFParser.extract_text()
            document_id: UUID of the parent document

        Returns:
            List of chunk dicts ready to be embedded and stored.
        """
        all_chunks = []
        global_index = 0

        for page in pages:
            page_chunks = self.splitter.split_text(page["text"])

            for chunk_text in page_chunks:
                if not chunk_text.strip():
                    continue

                all_chunks.append({
                    "document_id": document_id,
                    "text": chunk_text,
                    "chunk_index": global_index,
                    "page_number": page["page"],
                    "char_count": len(chunk_text),
                    "metadata": {
                        "page": page["page"],
                        "chunk_size_setting": settings.chunk_size,
                        "chunk_overlap_setting": settings.chunk_overlap,
                    },
                })
                global_index += 1

        logger.info(
            f"Document {document_id}: {len(pages)} pages -> {len(all_chunks)} chunks "
            f"(avg {sum(c['char_count'] for c in all_chunks) // max(len(all_chunks), 1)} chars/chunk)"
        )

        return all_chunks
