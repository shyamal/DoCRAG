"""
FAISS Vector Store - Manages the vector index for similarity search.

KEY CONCEPT - How FAISS Works:
  FAISS stores embeddings as rows in a matrix.
  When you query with a vector, it computes cosine similarity (or L2 distance)
  against ALL stored vectors and returns the top-K closest ones.

  Index types:
  - IndexFlatL2: Exact search (brute force). Perfect for MVP (<100k chunks).
  - IndexIVFFlat: Approximate search. Faster for millions of vectors.

  We use IndexFlatL2 for MVP - simple and exact.

  The chunk_id_map links FAISS position (integer) -> chunk DB ID (UUID string).
  This is needed because FAISS only knows about integer indices.
"""

import json
import logging
import os
from pathlib import Path

import faiss
import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """
    Wraps FAISS index with persistence and chunk ID mapping.

    Why we need a chunk_id_map:
      FAISS stores vectors at positions 0, 1, 2, ...
      We need to link position 42 -> chunk UUID "abc-123-..."
      so we know which DB record to fetch for context.
    """

    def __init__(self):
        self.index_path = Path(settings.faiss_index_path)
        self.map_path = Path(str(self.index_path) + "_id_map.json")
        self.dimension = settings.embedding_dimension

        # chunk_id_map[faiss_position] = chunk_db_id
        self.chunk_id_map: list[str] = []

        self._load_or_create()

    def _load_or_create(self):
        """Load existing index from disk, or create a fresh one."""
        if self.index_path.exists() and self.map_path.exists():
            logger.info(f"Loading FAISS index from {self.index_path}")
            self.index = faiss.read_index(str(self.index_path))

            with open(self.map_path) as f:
                self.chunk_id_map = json.load(f)

            logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors.")
        else:
            logger.info("Creating new FAISS index (IndexFlatL2).")
            # L2 (Euclidean distance) - standard for OpenAI embeddings
            self.index = faiss.IndexFlatL2(self.dimension)
            self.chunk_id_map = []

    def add_embedding(self, embedding: list[float], chunk_id: str) -> int:
        """
        Add a single embedding to the index.

        Returns:
            The FAISS index position (used to link back to DB chunk)
        """
        vector = np.array([embedding], dtype=np.float32)
        faiss_position = self.index.ntotal  # Position before adding
        self.index.add(vector)
        self.chunk_id_map.append(chunk_id)
        return faiss_position

    def search(self, query_embedding: list[float], top_k: int = None) -> list[dict]:
        """
        Find the top-K most similar chunks to a query embedding.

        Args:
            query_embedding: Embedding of the user's query
            top_k: Number of results (defaults to settings.retrieval_top_k)

        Returns:
            List of dicts: [{"chunk_id": "...", "score": 0.87, "faiss_index": 42}, ...]
            Sorted by score descending (most similar first).

        How similarity works:
            FAISS returns L2 distances (lower = more similar).
            We convert to a similarity score: score = 1 / (1 + distance)
            So score=1.0 means identical, score~0 means unrelated.
        """
        if top_k is None:
            top_k = settings.retrieval_top_k

        if self.index.ntotal == 0:
            logger.warning("FAISS index is empty - no documents ingested yet.")
            return []

        query_vector = np.array([query_embedding], dtype=np.float32)

        # k can't exceed total vectors in index
        k = min(top_k, self.index.ntotal)

        distances, indices = self.index.search(query_vector, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue

            # Convert L2 distance to similarity score (0-1 range)
            similarity_score = float(1 / (1 + dist))

            if similarity_score >= settings.retrieval_score_threshold:
                results.append({
                    "chunk_id": self.chunk_id_map[idx],
                    "score": similarity_score,
                    "faiss_index": int(idx),
                })

        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    def save(self):
        """Persist the FAISS index and ID map to disk."""
        os.makedirs(self.index_path.parent, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))

        with open(self.map_path, "w") as f:
            json.dump(self.chunk_id_map, f)

        logger.info(f"FAISS index saved ({self.index.ntotal} vectors).")

    @property
    def total_vectors(self) -> int:
        return self.index.ntotal
