"""
Semantic Query Cache — Avoid redundant LLM calls with similarity-based caching.

WHY NOT EXACT STRING MATCHING?
  "What is the project deadline?" and
  "When is the project due?" are semantically identical.
  String matching would miss this. Embedding similarity catches it.

HOW IT WORKS:
  1. Embed the incoming query (1536-dim vector)
  2. Check Redis for cached queries
  3. Compute cosine similarity against each cached embedding
  4. If max similarity >= threshold (0.95), return cached response
  5. Otherwise, call LLM, then store (embedding, response) in Redis

STORAGE LAYOUT IN REDIS:
  eki:cache:index     → Sorted set of cache entry IDs (by timestamp, for LRU eviction)
  eki:cache:{id}      → Hash with fields:
                          query_text:   original query string
                          response:     cached LLM response
                          embedding:    JSON-encoded vector (1536 floats)
                          hits:         cache hit count
                          created_at:   unix timestamp

WHY REDIS?
  - Sub-millisecond reads
  - Built-in TTL (entries expire automatically — no stale cache)
  - Scales horizontally
  - LRU eviction when memory is full

ALTERNATIVES:
  - In-memory dict: simple but lost on restart, not shared across workers
  - PostgreSQL: persistent but ~10ms vs ~0.1ms for Redis
  - Redis with HNSW (using RediSearch module): true vector search at scale
    (we implement simpler brute-force for MVP)

PERFORMANCE:
  With N cached queries, each lookup is O(N) cosine similarity computations.
  For typical workloads (< 10,000 cached queries), this is fast enough.
  At scale, use RediSearch vector index for O(log N).
"""

import json
import logging
import math
import time
import uuid
from typing import Optional

logger = logging.getLogger(__name__)


# ── Math Utilities ───────────────────────────────────────────────────────────

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    cos(θ) = (A · B) / (|A| × |B|)

    Range: [-1, 1], where:
      1.0 = identical direction (semantically equivalent)
      0.0 = orthogonal (unrelated)
     -1.0 = opposite (antonyms)

    For typical query pairs, scores > 0.95 indicate near-identical meaning.
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a * a for a in vec_a))
    magnitude_b = math.sqrt(sum(b * b for b in vec_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# ── Semantic Cache ────────────────────────────────────────────────────────────

class SemanticCache:
    """
    Redis-backed semantic query cache.

    Caches query → response pairs, looked up by embedding similarity.
    Falls back gracefully when Redis is unavailable.

    Usage:
        cache = SemanticCache(redis_client)

        # Check cache before calling LLM
        cached = await cache.get(query_embedding, query_text)
        if cached:
            return cached["response"]

        # Call LLM, then store result
        response = await llm.generate(...)
        await cache.set(query_text, query_embedding, response)
    """

    CACHE_PREFIX = "eki:cache:"
    INDEX_KEY = "eki:cache:index"

    def __init__(
        self,
        redis_client,
        similarity_threshold: float = 0.95,
        ttl_seconds: int = 3600,     # 1 hour default TTL
        max_entries: int = 1000,     # LRU evict when over this limit
    ):
        """
        Args:
            redis_client:         An initialized redis.asyncio.Redis client
            similarity_threshold: Min cosine similarity to consider a cache hit (0-1)
            ttl_seconds:          How long entries live in Redis (0 = no expiry)
            max_entries:          Max entries before oldest are evicted
        """
        self.redis = redis_client
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries

    async def get(
        self,
        query_embedding: list[float],
        query_text: str = "",
    ) -> dict | None:
        """
        Look up a cached response for a semantically similar query.

        Args:
            query_embedding: Embedding vector of the incoming query
            query_text:      Original query (for logging only)

        Returns:
            Dict with 'response' and cache metadata if hit, else None
        """
        try:
            # Get all cache entry IDs from the index
            entry_ids = await self.redis.zrange(self.INDEX_KEY, 0, -1)

            if not entry_ids:
                return None

            best_similarity = 0.0
            best_entry = None

            for entry_id in entry_ids:
                entry_key = f"{self.CACHE_PREFIX}{entry_id.decode()}"
                entry = await self.redis.hgetall(entry_key)

                if not entry:
                    continue  # Entry expired (TTL) but still in index

                # Decode bytes → strings
                entry = {k.decode(): v.decode() for k, v in entry.items()}

                # Deserialize stored embedding
                cached_embedding = json.loads(entry["embedding"])

                # Compute similarity
                sim = cosine_similarity(query_embedding, cached_embedding)

                if sim > best_similarity:
                    best_similarity = sim
                    best_entry = entry

            if best_similarity >= self.similarity_threshold and best_entry:
                entry_id = best_entry.get("entry_id", "?")
                logger.info(
                    f"Cache HIT (similarity={best_similarity:.3f}) | "
                    f"query='{query_text[:50]}'"
                )
                # Increment hit counter (async, best-effort)
                try:
                    await self.redis.hincrby(
                        f"{self.CACHE_PREFIX}{entry_id}", "hits", 1
                    )
                except Exception:
                    pass

                return {
                    "response": best_entry["response"],
                    "cache_hit": True,
                    "similarity": best_similarity,
                    "original_query": best_entry.get("query_text", ""),
                }

            logger.debug(
                f"Cache MISS (best_similarity={best_similarity:.3f}) | "
                f"query='{query_text[:50]}'"
            )
            return None

        except Exception as e:
            # Redis failure should NEVER break query serving
            logger.warning(f"Cache lookup failed (Redis error?): {e}")
            return None

    async def set(
        self,
        query_text: str,
        query_embedding: list[float],
        response: str,
    ) -> bool:
        """
        Store a query → response pair in the cache.

        Args:
            query_text:      The user's original question
            query_embedding: Embedding vector of the query
            response:        The LLM's generated answer

        Returns:
            True if stored successfully, False if Redis unavailable
        """
        try:
            entry_id = str(uuid.uuid4())
            entry_key = f"{self.CACHE_PREFIX}{entry_id}"
            now = time.time()

            # Store the entry as a Redis hash
            await self.redis.hset(entry_key, mapping={
                "entry_id": entry_id,
                "query_text": query_text[:500],  # Truncate very long queries
                "response": response,
                "embedding": json.dumps(query_embedding),
                "hits": "0",
                "created_at": str(now),
            })

            # Set TTL if configured
            if self.ttl_seconds > 0:
                await self.redis.expire(entry_key, self.ttl_seconds)

            # Add to index (score = timestamp for LRU ordering)
            await self.redis.zadd(self.INDEX_KEY, {entry_id: now})

            # Evict oldest entries if over capacity
            current_size = await self.redis.zcard(self.INDEX_KEY)
            if current_size > self.max_entries:
                evict_count = current_size - self.max_entries
                oldest_ids = await self.redis.zrange(
                    self.INDEX_KEY, 0, evict_count - 1
                )
                for old_id in oldest_ids:
                    await self.redis.delete(f"{self.CACHE_PREFIX}{old_id.decode()}")
                    await self.redis.zrem(self.INDEX_KEY, old_id)
                logger.info(f"Cache evicted {evict_count} oldest entries")

            logger.debug(
                f"Cache SET: '{query_text[:50]}' → {len(response)} char response"
            )
            return True

        except Exception as e:
            logger.warning(f"Cache store failed (Redis error?): {e}")
            return False

    async def invalidate_all(self) -> int:
        """
        Clear the entire cache. Returns the number of entries deleted.
        Useful when documents change and cached answers may be stale.
        """
        try:
            entry_ids = await self.redis.zrange(self.INDEX_KEY, 0, -1)
            count = 0
            for entry_id in entry_ids:
                await self.redis.delete(f"{self.CACHE_PREFIX}{entry_id.decode()}")
                count += 1
            await self.redis.delete(self.INDEX_KEY)
            logger.info(f"Cache invalidated: {count} entries deleted")
            return count
        except Exception as e:
            logger.warning(f"Cache invalidation failed: {e}")
            return 0

    async def get_stats(self) -> dict:
        """Return cache statistics for monitoring."""
        try:
            total_entries = await self.redis.zcard(self.INDEX_KEY)
            return {
                "total_entries": total_entries,
                "max_entries": self.max_entries,
                "similarity_threshold": self.similarity_threshold,
                "ttl_seconds": self.ttl_seconds,
            }
        except Exception:
            return {"error": "Redis unavailable"}


# ── Cache Factory (connection management) ────────────────────────────────────

_cache_instance: SemanticCache | None = None


def get_cache() -> SemanticCache | None:
    """
    Get the global SemanticCache instance.
    Returns None if Redis is not configured / unavailable.

    Call init_cache() at startup to initialize.
    """
    return _cache_instance


async def init_cache(redis_url: str, **kwargs) -> SemanticCache | None:
    """
    Initialize the semantic cache with a Redis connection.

    Args:
        redis_url: Redis connection string (e.g., "redis://localhost:6379")
        **kwargs:  Passed to SemanticCache constructor

    Returns:
        SemanticCache instance, or None if connection fails

    Call this in your FastAPI lifespan startup.
    """
    global _cache_instance

    try:
        import redis.asyncio as aioredis

        client = aioredis.from_url(
            redis_url,
            encoding="utf-8",
            decode_responses=False,  # We handle decoding ourselves
            socket_connect_timeout=2,  # Don't block startup if Redis is slow
        )

        # Test the connection
        await client.ping()

        _cache_instance = SemanticCache(client, **kwargs)
        logger.info(f"Semantic cache initialized: {redis_url}")
        return _cache_instance

    except ImportError:
        logger.warning("redis package not installed — semantic cache disabled")
        return None
    except Exception as e:
        logger.warning(f"Redis connection failed ({e}) — semantic cache disabled")
        return None
