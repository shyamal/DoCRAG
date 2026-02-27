"""
Tests for SemanticCache.

These are pure unit tests — no Redis needed.
We use a fake Redis client (FakeRedis from fakeredis package, or
we build our own minimal fake using dict).

KEY CONCEPT — Testing without external services:
  We shouldn't require Redis to run unit tests. Instead, we mock it.
  fakeredis provides an in-memory Redis implementation that behaves
  identically to the real one, without network I/O.

Since fakeredis may not be installed, we use unittest.mock.AsyncMock
to simulate the exact Redis calls our cache makes.
"""

import json
import math
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.cache.semantic_cache import SemanticCache, cosine_similarity

# ── Cosine Similarity Tests ───────────────────────────────────────────────────

class TestCosineSimilarity:

    def test_identical_vectors_return_1(self):
        """Two identical vectors should have similarity = 1.0."""
        vec = [1.0, 0.0, 0.0, 1.0]
        assert math.isclose(cosine_similarity(vec, vec), 1.0, rel_tol=1e-6)

    def test_orthogonal_vectors_return_0(self):
        """Perpendicular vectors have zero cosine similarity."""
        vec_a = [1.0, 0.0]
        vec_b = [0.0, 1.0]
        assert math.isclose(cosine_similarity(vec_a, vec_b), 0.0, abs_tol=1e-9)

    def test_opposite_vectors_return_neg_1(self):
        """Opposite direction vectors have similarity = -1.0."""
        vec_a = [1.0, 0.0]
        vec_b = [-1.0, 0.0]
        assert math.isclose(cosine_similarity(vec_a, vec_b), -1.0, rel_tol=1e-6)

    def test_similar_vectors_high_score(self):
        """Vectors pointing in roughly the same direction should score high."""
        vec_a = [1.0, 1.0, 0.0]
        vec_b = [1.0, 0.9, 0.1]
        sim = cosine_similarity(vec_a, vec_b)
        assert sim > 0.9

    def test_zero_vector_returns_0(self):
        """Zero vector should return 0 (no meaningful direction)."""
        zero = [0.0, 0.0, 0.0]
        other = [1.0, 0.0, 0.0]
        assert cosine_similarity(zero, other) == 0.0


# ── SemanticCache Tests ───────────────────────────────────────────────────────

def make_fake_redis():
    """
    Build a minimal fake Redis client that simulates the exact methods
    our SemanticCache uses:
      - zrange, zadd, zrem, zcard
      - hgetall, hset, hincrby
      - expire, delete, ping

    This uses a simple dict to store data in memory.
    """
    # In-memory storage
    _hashes = {}    # key → {field: value}
    _sorted_sets = {}  # key → {member: score}

    mock = AsyncMock()

    # zrange: return members of sorted set (in score order)
    async def zrange(key, start, stop):
        if key not in _sorted_sets:
            return []
        members = sorted(_sorted_sets[key].items(), key=lambda x: x[1])
        if stop == -1:
            stop = len(members)
        return [m[0].encode() if isinstance(m[0], str) else m[0]
                for m in members[start:stop + 1 if stop != -1 else None]]

    # zadd: add member to sorted set
    async def zadd(key, mapping):
        if key not in _sorted_sets:
            _sorted_sets[key] = {}
        for member, score in mapping.items():
            _sorted_sets[key][member] = score

    # zcard: count of sorted set members
    async def zcard(key):
        return len(_sorted_sets.get(key, {}))

    # zrem: remove members from sorted set
    async def zrem(key, *members):
        if key in _sorted_sets:
            for m in members:
                _sorted_sets[key].pop(m if isinstance(m, str) else m.decode(), None)

    # hset: set hash fields
    async def hset(key, mapping=None, **kwargs):
        if key not in _hashes:
            _hashes[key] = {}
        if mapping:
            _hashes[key].update(mapping)

    # hgetall: get all hash fields
    async def hgetall(key):
        if key not in _hashes:
            return {}
        # Return as bytes (like real Redis)
        return {
            k.encode() if isinstance(k, str) else k:
            v.encode() if isinstance(v, str) else v
            for k, v in _hashes[key].items()
        }

    # hincrby: increment integer field
    async def hincrby(key, field, amount):
        if key in _hashes:
            current = int(_hashes[key].get(field, 0))
            _hashes[key][field] = str(current + amount)

    # expire: (no-op in tests)
    async def expire(key, ttl):
        pass

    # delete: remove key
    async def delete(*keys):
        for key in keys:
            _hashes.pop(key, None)
            _sorted_sets.pop(key, None)

    # ping
    async def ping():
        return True

    mock.zrange = zrange
    mock.zadd = zadd
    mock.zcard = zcard
    mock.zrem = zrem
    mock.hset = hset
    mock.hgetall = hgetall
    mock.hincrby = hincrby
    mock.expire = expire
    mock.delete = delete
    mock.ping = ping

    return mock, _hashes, _sorted_sets


class TestSemanticCache:

    def make_cache(self, threshold=0.95):
        redis_mock, hashes, sorted_sets = make_fake_redis()
        cache = SemanticCache(
            redis_client=redis_mock,
            similarity_threshold=threshold,
            ttl_seconds=3600,
            max_entries=100,
        )
        return cache, hashes, sorted_sets

    @pytest.mark.asyncio
    async def test_cache_miss_on_empty_cache(self):
        """Empty cache should always miss."""
        cache, _, _ = self.make_cache()
        embedding = [0.1] * 1536

        result = await cache.get(embedding, "test query")
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_set_and_exact_hit(self):
        """Setting a cache entry then querying with the same embedding should hit."""
        cache, _, _ = self.make_cache(threshold=0.95)
        embedding = [0.1] * 1536

        # Store the response
        await cache.set("What is the deadline?", embedding, "The deadline is June 30.")

        # Retrieve with the same embedding (similarity = 1.0)
        result = await cache.get(embedding, "What is the deadline?")

        assert result is not None
        assert result["response"] == "The deadline is June 30."
        assert result["cache_hit"] is True
        assert result["similarity"] >= 0.99

    @pytest.mark.asyncio
    async def test_cache_hit_on_similar_query(self):
        """
        Queries with high cosine similarity should hit the cache.
        This simulates "What is the deadline?" and "When is the due date?" being similar.
        """
        cache, _, _ = self.make_cache(threshold=0.90)

        # Original query embedding
        embedding_original = [1.0] + [0.0] * 1535

        await cache.set("What is the deadline?", embedding_original, "June 30.")

        # Slightly different but very similar embedding (cosine sim ~0.9999)
        # Just nudge one value slightly
        embedding_similar = [1.0] + [0.001] + [0.0] * 1534
        # Normalize it
        mag = (1.0 ** 2 + 0.001 ** 2) ** 0.5
        embedding_similar = [embedding_similar[0] / mag, embedding_similar[1] / mag] + [0.0] * 1534

        result = await cache.get(embedding_similar, "When is the due date?")

        # Should hit (high similarity)
        assert result is not None
        assert result["response"] == "June 30."

    @pytest.mark.asyncio
    async def test_cache_miss_on_dissimilar_query(self):
        """Queries with low cosine similarity should miss the cache."""
        cache, _, _ = self.make_cache(threshold=0.95)

        # Store a query about deadlines
        embedding_deadline = [1.0] + [0.0] * 1535
        await cache.set("What is the deadline?", embedding_deadline, "June 30.")

        # Query about budget — completely different direction
        embedding_budget = [0.0] + [1.0] + [0.0] * 1534  # cosine sim = 0.0

        result = await cache.get(embedding_budget, "What is the budget?")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_stats_returns_count(self):
        """Stats should reflect current cache size."""
        cache, _, _ = self.make_cache()

        embedding = [0.1] * 1536
        await cache.set("Q1", embedding, "A1")
        await cache.set("Q2", embedding, "A2")

        stats = await cache.get_stats()
        assert stats["total_entries"] == 2
        assert stats["similarity_threshold"] == 0.95

    @pytest.mark.asyncio
    async def test_invalidate_clears_all(self):
        """invalidate_all() should clear all cache entries."""
        cache, _, _ = self.make_cache()

        embedding = [0.1] * 1536
        await cache.set("Q1", embedding, "A1")
        await cache.set("Q2", embedding, "A2")

        count = await cache.invalidate_all()
        assert count == 2

        # Cache should be empty now
        stats = await cache.get_stats()
        assert stats["total_entries"] == 0

    @pytest.mark.asyncio
    async def test_redis_failure_returns_none_gracefully(self):
        """
        If Redis throws an exception, get() should return None (not crash).
        This ensures Redis failure never breaks query serving.
        """
        bad_redis = AsyncMock()
        bad_redis.zrange.side_effect = ConnectionError("Redis is down")

        cache = SemanticCache(
            redis_client=bad_redis,
            similarity_threshold=0.95,
        )

        # Should NOT raise — just return None
        result = await cache.get([0.1] * 10, "test")
        assert result is None

    @pytest.mark.asyncio
    async def test_redis_set_failure_returns_false_gracefully(self):
        """
        If Redis set fails, the cache should return False without crashing.
        """
        bad_redis = AsyncMock()
        bad_redis.hset.side_effect = ConnectionError("Redis is down")
        bad_redis.zadd.side_effect = ConnectionError("Redis is down")

        cache = SemanticCache(redis_client=bad_redis, similarity_threshold=0.95)

        # Should NOT raise — just return False
        result = await cache.set("test query", [0.1] * 10, "test response")
        assert result is False
