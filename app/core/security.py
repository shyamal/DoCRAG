"""
API Security — Authentication and Rate Limiting.

KEY CONCEPTS:

1. API Key Authentication:
   Every request includes a header: X-API-Key: eki-abc123
   FastAPI checks it before running the route handler.
   Invalid keys get a 401 Unauthorized response immediately.

   In production: keys live in a database (not in code).
   For MVP: keys come from the .env file.

2. Rate Limiting (Sliding Window):
   We track (api_key, minute_bucket) → request_count.
   If count > limit, return 429 Too Many Requests.

   Sliding window = we count requests in the last 60 seconds,
   not just "this calendar minute". More accurate than fixed windows.

   Why not use Redis for rate limiting yet?
   In-memory is fine for a single server. When you go multi-instance,
   swap the dict for Redis INCR + EXPIRE. The logic stays the same.

3. FastAPI Security Integration:
   We use APIKeyHeader — a FastAPI built-in that reads the header
   and provides it to dependency-injected route handlers.
"""

import logging
import time
from collections import defaultdict
from threading import Lock

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings

logger = logging.getLogger(__name__)

# FastAPI extracts this header from every request automatically
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


# ── Rate Limiter ────────────────────────────────────────────

class SlidingWindowRateLimiter:
    """
    In-memory sliding window rate limiter.

    Stores a list of request timestamps per API key.
    On each request: prune timestamps older than window_seconds, then count.
    Thread-safe via Lock (needed since uvicorn can use multiple threads).
    """

    def __init__(self, max_requests: int, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        # key → list of timestamps (float, unix seconds)
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._lock = Lock()

    def is_allowed(self, key: str) -> tuple[bool, int]:
        """
        Check if a request from `key` is allowed.

        Returns:
            (allowed: bool, requests_remaining: int)
        """
        now = time.time()
        window_start = now - self.window_seconds

        with self._lock:
            # Remove timestamps outside the sliding window
            self._requests[key] = [
                t for t in self._requests[key] if t > window_start
            ]

            count = len(self._requests[key])

            if count >= self.max_requests:
                remaining = 0
                return False, remaining

            # Record this request
            self._requests[key].append(now)
            remaining = self.max_requests - count - 1
            return True, remaining


# Singleton limiter: 60 requests per minute per API key
# Tune these values based on your OpenAI tier limits
_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60)


# ── API Key Validation ──────────────────────────────────────

async def require_api_key(api_key: str = Security(api_key_header)) -> str:
    """
    FastAPI dependency: validates the X-API-Key header.

    Usage in a route:
        @router.get("/endpoint")
        async def my_route(api_key: str = Depends(require_api_key)):
            ...

    Raises:
        401: Missing or invalid API key
        429: Rate limit exceeded
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Include 'X-API-Key' header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if api_key not in settings.valid_api_keys:
        logger.warning(f"Rejected invalid API key: {api_key[:8]}...")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Check rate limit
    allowed, remaining = _limiter.is_allowed(api_key)
    if not allowed:
        logger.warning(f"Rate limit exceeded for key: {api_key[:8]}...")
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Max 60 requests per minute.",
            headers={"Retry-After": "60"},
        )

    logger.debug(f"Auth OK: key={api_key[:8]}... remaining={remaining}/min")
    return api_key
