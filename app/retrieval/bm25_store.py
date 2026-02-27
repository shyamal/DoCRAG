"""
BM25 Keyword Search Store

KEY CONCEPT — BM25 vs Vector Search:

  Vector (FAISS):
    - Finds semantically similar chunks
    - Great for: "what are the performance requirements?" → finds "latency < 5s"
    - Misses: exact terms, product codes, names, numbers

  BM25 (this file):
    - Classic TF-IDF style keyword scoring
    - Great for: "JWT authentication" → finds chunks containing exactly "JWT"
    - Misses: paraphrasing ("fast" ≠ "low latency")

  Hybrid = both combined → best of both worlds
  This is how Elasticsearch, Weaviate, and production RAG systems work.

BM25 Score Formula:
  score(q, d) = Σ IDF(qi) * (f(qi,d) * (k1+1)) / (f(qi,d) + k1*(1-b+b*|d|/avgdl))

  Where:
  - f(qi,d) = frequency of term qi in document d
  - |d| = document length, avgdl = average doc length
  - k1=1.5, b=0.75 are tuning constants

Persistence:
  Unlike FAISS, BM25 is rebuilt from the database on startup.
  We store the chunk IDs in the same order as the BM25 corpus.
"""

import logging
import os
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

BM25_INDEX_PATH = "data/bm25_index.pkl"


class BM25Store:
    """
    Manages a BM25 keyword index over all document chunks.

    The corpus is a list of tokenized chunk texts.
    chunk_ids[i] maps corpus position i → chunk DB ID.
    """

    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.chunk_ids: list[str] = []
        self.chunk_texts: list[str] = []
        self._load_if_exists()

    def _load_if_exists(self):
        """Load persisted BM25 index from disk if available."""
        if Path(BM25_INDEX_PATH).exists():
            try:
                with open(BM25_INDEX_PATH, "rb") as f:
                    data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.chunk_ids = data["chunk_ids"]
                self.chunk_texts = data["chunk_texts"]
                logger.info(f"Loaded BM25 index: {len(self.chunk_ids)} chunks")
            except Exception as e:
                logger.warning(f"Failed to load BM25 index: {e}. Will rebuild.")
                self.bm25 = None
                self.chunk_ids = []
                self.chunk_texts = []

    def build_index(self, chunks: list[dict]):
        """
        Build BM25 index from a list of chunk dicts.
        Called during ingestion after chunks are saved to DB.

        Args:
            chunks: list of {"id": str, "text": str}
        """
        if not chunks:
            return

        self.chunk_ids = [c["id"] for c in chunks]
        self.chunk_texts = [c["text"] for c in chunks]

        # Tokenize: lowercase, split on non-alphanumeric characters
        tokenized_corpus = [self._tokenize(text) for text in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self._save()
        logger.info(f"BM25 index built with {len(self.chunk_ids)} chunks")

    def add_chunks(self, new_chunks: list[dict]):
        """
        Add new chunks to the index (incremental update).
        Rebuilds the full index since BM25 requires full corpus stats.

        Args:
            new_chunks: list of {"id": str, "text": str}
        """
        # Merge existing with new
        existing = [{"id": cid, "text": t}
                    for cid, t in zip(self.chunk_ids, self.chunk_texts)]
        all_chunks = existing + new_chunks
        self.build_index(all_chunks)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Search for top-K chunks using BM25 keyword scoring.

        Returns:
            list of {"chunk_id": str, "bm25_score": float}
            sorted by score descending
        """
        if self.bm25 is None or not self.chunk_ids:
            logger.warning("BM25 index is empty — no documents indexed yet.")
            return []

        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        # Pair each score with its chunk_id and sort
        scored = [
            {"chunk_id": self.chunk_ids[i], "bm25_score": float(scores[i])}
            for i in range(len(self.chunk_ids))
        ]
        scored.sort(key=lambda x: x["bm25_score"], reverse=True)

        # Filter out zero scores (no keyword overlap at all)
        results = [r for r in scored[:top_k] if r["bm25_score"] > 0]
        return results

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + punctuation tokenizer. Lowercase."""
        text = text.lower()
        tokens = re.split(r"[^a-z0-9]+", text)
        return [t for t in tokens if len(t) > 1]  # Remove single chars

    def _save(self):
        """Persist BM25 index to disk."""
        os.makedirs(Path(BM25_INDEX_PATH).parent, exist_ok=True)
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump({
                "bm25": self.bm25,
                "chunk_ids": self.chunk_ids,
                "chunk_texts": self.chunk_texts,
            }, f)
        logger.info(f"BM25 index saved ({len(self.chunk_ids)} chunks)")

    @property
    def total_chunks(self) -> int:
        return len(self.chunk_ids)
