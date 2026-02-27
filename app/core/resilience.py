"""
Resilience Utilities — Retry + Circuit Breaker

WHY THIS EXISTS:
  OpenAI and external APIs fail transiently:
    - 429 Too Many Requests (rate limit)
    - 502 Bad Gateway (infra blip)
    - Timeout (slow response)

  Without resilience: one blip → user gets a 500 error.
  With resilience: blip → retry after a short wait → success.

TWO PATTERNS:

1. Exponential Backoff Retry
   ─────────────────────────
   Attempt 1: fail → wait 1s
   Attempt 2: fail → wait 2s
   Attempt 3: fail → wait 4s
   Attempt 4: fail → give up, raise

   "Exponential" = each wait doubles.
   Jitter = add random noise (0-1s) so many clients don't all retry at the same moment.

2. Circuit Breaker
   ────────────────
   States:
     CLOSED  → normal operation, requests pass through
     OPEN    → too many failures, requests blocked immediately
     HALF-OPEN → cooldown expired, allow ONE test request through

   Transition rules:
     CLOSED  → OPEN:      failure_count >= threshold (default: 5)
     OPEN    → HALF-OPEN: cooldown elapsed (default: 30s)
     HALF-OPEN → CLOSED:  test request succeeds
     HALF-OPEN → OPEN:    test request fails

   WHY: If OpenAI is down for 5 minutes, without a circuit breaker every
   user request still waits for 3 retries × 30s = 90s before failing.
   With a circuit breaker, requests fail-fast after the first 5 failures.
"""

import asyncio
import logging
import random
import time
from collections.abc import Callable
from enum import Enum
from functools import wraps
from typing import Any

logger = logging.getLogger(__name__)


# ── Exceptions ──────────────────────────────────────────────────────────────

class RetryError(Exception):
    """Raised when all retry attempts are exhausted."""
    pass


class CircuitOpenError(Exception):
    """Raised when the circuit breaker is OPEN (service unavailable)."""
    pass


# ── Retry with Exponential Backoff ──────────────────────────────────────────

# OpenAI status codes that are worth retrying (transient failures)
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _is_retryable(exc: Exception) -> bool:
    """
    Check if an exception is worth retrying.

    openai library raises specific exception types:
      - RateLimitError (429)
      - APIStatusError with retryable status codes
      - APIConnectionError (network issue)
      - APITimeoutError
    """
    try:
        import openai
        if isinstance(exc, openai.RateLimitError | openai.APIConnectionError | openai.APITimeoutError):
            return True
        if isinstance(exc, openai.APIStatusError):
            return exc.status_code in RETRYABLE_STATUS_CODES
    except ImportError:
        pass

    # Fallback: retry on generic timeouts and connection errors
    return isinstance(exc, TimeoutError | ConnectionError | OSError)


async def retry_with_backoff(
    func: Callable,
    *args,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
    **kwargs,
) -> Any:
    """
    Call an async function with exponential backoff retry.

    Args:
        func:         The async function to call
        *args:        Positional args to pass to func
        max_attempts: Maximum number of attempts (default 3)
        base_delay:   Initial wait in seconds (doubles each retry)
        max_delay:    Cap on wait time to avoid very long waits
        jitter:       Add random 0-1s to avoid thundering herd
        **kwargs:     Keyword args to pass to func

    Returns:
        Result of func on success

    Raises:
        RetryError: If all attempts fail (wraps the last exception)

    Example:
        result = await retry_with_backoff(
            client.chat.completions.create,
            model="gpt-4o-mini",
            messages=[...],
            max_attempts=3,
        )
    """
    last_exc = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = await func(*args, **kwargs)
            if attempt > 1:
                logger.info(f"Succeeded on attempt {attempt}/{max_attempts}")
            return result

        except Exception as exc:
            last_exc = exc

            if not _is_retryable(exc):
                # Non-transient error (e.g. AuthenticationError, invalid request)
                # Don't waste time retrying — it won't help
                logger.error(f"Non-retryable error: {type(exc).__name__}: {exc}")
                raise

            if attempt == max_attempts:
                logger.error(
                    f"All {max_attempts} attempts failed. "
                    f"Last error: {type(exc).__name__}: {exc}"
                )
                break

            # Calculate wait time: base_delay * 2^(attempt-1)
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            if jitter:
                delay += random.uniform(0, 1.0)

            logger.warning(
                f"Attempt {attempt}/{max_attempts} failed: {type(exc).__name__}: {exc}. "
                f"Retrying in {delay:.1f}s..."
            )
            await asyncio.sleep(delay)

    raise RetryError(f"All {max_attempts} attempts failed") from last_exc


# ── Circuit Breaker ──────────────────────────────────────────────────────────

class CircuitState(Enum):
    CLOSED = "closed"       # Normal — requests pass through
    OPEN = "open"           # Tripped — requests blocked
    HALF_OPEN = "half_open" # Testing — one request allowed


class CircuitBreaker:
    """
    Circuit breaker for external service calls.

    Usage:
        breaker = CircuitBreaker(failure_threshold=5, cooldown_seconds=30)

        try:
            result = await breaker.call(my_async_func, arg1, arg2)
        except CircuitOpenError:
            return fallback_response()
        except Exception as e:
            handle_real_error(e)
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        name: str = "circuit",
    ):
        """
        Args:
            failure_threshold: Consecutive failures before opening circuit
            cooldown_seconds:  How long to wait in OPEN state before testing
            name:              Label for logging (e.g. "openai", "embeddings")
        """
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.name = name

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float | None = None

    @property
    def state(self) -> CircuitState:
        """Current circuit state (with OPEN→HALF_OPEN transition check)."""
        if self._state == CircuitState.OPEN:
            if self._last_failure_time and (
                time.monotonic() - self._last_failure_time >= self.cooldown_seconds
            ):
                logger.info(
                    f"Circuit '{self.name}': OPEN → HALF_OPEN "
                    f"(cooldown of {self.cooldown_seconds}s elapsed)"
                )
                self._state = CircuitState.HALF_OPEN
        return self._state

    def _on_success(self):
        """Reset circuit after a successful call."""
        if self._state != CircuitState.CLOSED:
            logger.info(f"Circuit '{self.name}': {self._state.value} → CLOSED (success)")
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time = None

    def _on_failure(self, exc: Exception):
        """Record failure; open circuit if threshold reached."""
        self._failure_count += 1
        self._last_failure_time = time.monotonic()

        if self._state == CircuitState.HALF_OPEN:
            # Test request failed — back to OPEN
            logger.warning(f"Circuit '{self.name}': HALF_OPEN → OPEN (test failed: {exc})")
            self._state = CircuitState.OPEN

        elif self._failure_count >= self.failure_threshold:
            logger.error(
                f"Circuit '{self.name}': CLOSED → OPEN "
                f"({self._failure_count} consecutive failures)"
            )
            self._state = CircuitState.OPEN

        else:
            logger.warning(
                f"Circuit '{self.name}': failure {self._failure_count}/{self.failure_threshold}"
            )

    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute func through the circuit breaker.

        Raises:
            CircuitOpenError: If circuit is OPEN (fail fast)
            Exception:        The original exception if func raises
        """
        current_state = self.state  # Triggers OPEN→HALF_OPEN transition if due

        if current_state == CircuitState.OPEN:
            raise CircuitOpenError(
                f"Circuit '{self.name}' is OPEN. "
                f"Service unavailable, try again later."
            )

        try:
            result = await func(*args, **kwargs)
            self._on_success()
            return result

        except Exception as exc:
            self._on_failure(exc)
            raise

    def get_status(self) -> dict:
        """Return current circuit state for health checks / monitoring."""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self._failure_count,
            "failure_threshold": self.failure_threshold,
            "cooldown_seconds": self.cooldown_seconds,
        }


# ── Pre-built Instances ──────────────────────────────────────────────────────
#
# One circuit breaker per external service.
# Import these singletons wherever you call OpenAI.

openai_chat_breaker = CircuitBreaker(
    failure_threshold=5,
    cooldown_seconds=30.0,
    name="openai_chat",
)

openai_embeddings_breaker = CircuitBreaker(
    failure_threshold=5,
    cooldown_seconds=30.0,
    name="openai_embeddings",
)


# ── Convenience Decorator ────────────────────────────────────────────────────

def with_retry(max_attempts: int = 3, base_delay: float = 1.0):
    """
    Decorator to add retry logic to any async function.

    Usage:
        @with_retry(max_attempts=3)
        async def call_openai(...):
            ...
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            return await retry_with_backoff(
                func, *args,
                max_attempts=max_attempts,
                base_delay=base_delay,
                **kwargs,
            )
        return wrapper
    return decorator
