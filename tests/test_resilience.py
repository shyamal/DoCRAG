"""
Tests for resilience utilities (retry + circuit breaker).

These are pure unit tests — no database, no HTTP, no OpenAI calls.
We test the retry and circuit breaker logic in isolation.

KEY TESTING TECHNIQUES:

1. AsyncMock — mock for async functions:
   mock_fn = AsyncMock(side_effect=[Exception("fail"), "success"])
   await mock_fn()  # raises Exception
   await mock_fn()  # returns "success"

2. side_effect as a list — each call returns the next value.
   Great for testing "fail twice then succeed" retry scenarios.

3. pytest.raises — assert that an exception IS raised:
   with pytest.raises(MyError):
       do_thing_that_should_fail()
"""

import time
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from app.core.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    RetryError,
    retry_with_backoff,
)

# ── Retry Tests ──────────────────────────────────────────────────────────────

class TestRetryWithBackoff:

    @pytest.mark.asyncio
    async def test_succeeds_on_first_attempt(self):
        """Happy path: no retries needed."""
        mock_fn = AsyncMock(return_value="success")

        result = await retry_with_backoff(mock_fn, max_attempts=3)

        assert result == "success"
        assert mock_fn.call_count == 1  # Called only once

    @pytest.mark.asyncio
    async def test_retries_on_rate_limit_error(self):
        """
        Should retry when OpenAI raises RateLimitError (429).

        NOTE: OpenAI SDK v1.x RateLimitError requires a real httpx.Response
        (not None). We use MagicMock to satisfy that constructor requirement.
        """
        from unittest.mock import MagicMock

        import openai

        mock_http_response = MagicMock()
        mock_http_response.request = MagicMock()
        mock_http_response.status_code = 429
        mock_http_response.headers = {}

        rate_limit_err = openai.RateLimitError(
            message="Rate limit exceeded",
            response=mock_http_response,
            body=None,
        )

        # Fail twice with rate limit, succeed on 3rd attempt
        mock_fn = AsyncMock(side_effect=[rate_limit_err, rate_limit_err, "ok"])

        result = await retry_with_backoff(
            mock_fn,
            max_attempts=3,
            base_delay=0.001,  # Fast for tests — don't wait 1s
        )

        assert result == "ok"
        assert mock_fn.call_count == 3

    @pytest.mark.asyncio
    async def test_raises_after_max_attempts(self):
        """Should raise RetryError after all attempts fail."""
        from unittest.mock import MagicMock

        import openai

        mock_http_response = MagicMock()
        mock_http_response.request = MagicMock()
        mock_http_response.status_code = 429
        mock_http_response.headers = {}

        rate_limit_err = openai.RateLimitError(
            message="Always failing",
            response=mock_http_response,
            body=None,
        )

        mock_fn = AsyncMock(side_effect=rate_limit_err)

        with pytest.raises(RetryError):
            await retry_with_backoff(
                mock_fn,
                max_attempts=3,
                base_delay=0.001,
            )

        assert mock_fn.call_count == 3

    @pytest.mark.asyncio
    async def test_does_not_retry_non_retryable_error(self):
        """
        Authentication errors should NOT be retried.
        Retrying a bad API key wastes time — it will always fail.
        """
        from unittest.mock import MagicMock

        import openai

        mock_http_response = MagicMock()
        mock_http_response.request = MagicMock()
        mock_http_response.status_code = 401
        mock_http_response.headers = {}

        auth_err = openai.AuthenticationError(
            message="Invalid API key",
            response=mock_http_response,
            body=None,
        )

        mock_fn = AsyncMock(side_effect=auth_err)

        with pytest.raises(openai.AuthenticationError):
            await retry_with_backoff(mock_fn, max_attempts=3, base_delay=0.001)

        # Should have given up immediately (1 attempt only)
        assert mock_fn.call_count == 1

    @pytest.mark.asyncio
    async def test_passes_args_and_kwargs(self):
        """Retry wrapper should correctly forward arguments to the function."""
        mock_fn = AsyncMock(return_value="result")

        result = await retry_with_backoff(
            mock_fn, "arg1", "arg2",
            max_attempts=2,
            keyword="value",
        )

        assert result == "result"
        mock_fn.assert_called_once_with("arg1", "arg2", keyword="value")


# ── Circuit Breaker Tests ────────────────────────────────────────────────────

class TestCircuitBreaker:

    def make_breaker(self, threshold=3, cooldown=0.1):
        """Helper to create a fresh circuit breaker for each test."""
        return CircuitBreaker(
            failure_threshold=threshold,
            cooldown_seconds=cooldown,
            name="test",
        )

    @pytest.mark.asyncio
    async def test_starts_closed(self):
        """Circuit should start in CLOSED state (normal operation)."""
        breaker = self.make_breaker()
        assert breaker.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_passes_successful_calls(self):
        """CLOSED circuit should pass through successful calls."""
        breaker = self.make_breaker()
        mock_fn = AsyncMock(return_value="ok")

        result = await breaker.call(mock_fn)

        assert result == "ok"
        assert breaker.state == CircuitState.CLOSED
        assert breaker._failure_count == 0

    @pytest.mark.asyncio
    async def test_opens_after_threshold_failures(self):
        """Circuit should OPEN after hitting the failure threshold."""
        breaker = self.make_breaker(threshold=3)
        mock_fn = AsyncMock(side_effect=ConnectionError("API down"))

        # Fail 3 times — should open the circuit
        for _ in range(3):
            with pytest.raises(ConnectionError):
                await breaker.call(mock_fn)

        assert breaker.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_open_circuit_blocks_calls(self):
        """OPEN circuit should block calls immediately without calling the function."""
        breaker = self.make_breaker(threshold=2)
        mock_fn = AsyncMock(side_effect=ConnectionError("fail"))

        # Trip the circuit
        for _ in range(2):
            with pytest.raises(ConnectionError):
                await breaker.call(mock_fn)

        assert breaker.state == CircuitState.OPEN

        # Now try calling through the open circuit
        fresh_mock = AsyncMock(return_value="would succeed")

        with pytest.raises(CircuitOpenError):
            await breaker.call(fresh_mock)

        # The function should NOT have been called (circuit blocked it)
        fresh_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_transitions_to_half_open_after_cooldown(self):
        """After cooldown, circuit should move to HALF_OPEN for testing."""
        breaker = self.make_breaker(threshold=2, cooldown=0.05)  # 50ms cooldown
        mock_fn = AsyncMock(side_effect=ConnectionError("fail"))

        # Trip the circuit
        for _ in range(2):
            with pytest.raises(ConnectionError):
                await breaker.call(mock_fn)

        assert breaker.state == CircuitState.OPEN

        # Wait for cooldown
        time.sleep(0.1)

        # Accessing .state triggers the OPEN→HALF_OPEN transition
        assert breaker.state == CircuitState.HALF_OPEN

    @pytest.mark.asyncio
    async def test_closes_after_successful_half_open_call(self):
        """Successful call in HALF_OPEN state should close the circuit."""
        breaker = self.make_breaker(threshold=2, cooldown=0.05)
        mock_fn = AsyncMock(side_effect=ConnectionError("fail"))

        # Trip the circuit
        for _ in range(2):
            with pytest.raises(ConnectionError):
                await breaker.call(mock_fn)

        # Wait for cooldown → HALF_OPEN
        time.sleep(0.1)
        assert breaker.state == CircuitState.HALF_OPEN

        # Successful call → CLOSED
        success_mock = AsyncMock(return_value="recovered")
        result = await breaker.call(success_mock)

        assert result == "recovered"
        assert breaker.state == CircuitState.CLOSED
        assert breaker._failure_count == 0

    @pytest.mark.asyncio
    async def test_reopens_on_half_open_failure(self):
        """Failed test in HALF_OPEN state should reopen the circuit."""
        breaker = self.make_breaker(threshold=2, cooldown=0.05)
        fail_fn = AsyncMock(side_effect=ConnectionError("still failing"))

        # Trip the circuit
        for _ in range(2):
            with pytest.raises(ConnectionError):
                await breaker.call(fail_fn)

        # Wait for cooldown → HALF_OPEN
        time.sleep(0.1)
        assert breaker.state == CircuitState.HALF_OPEN

        # Fail the test request → back to OPEN
        with pytest.raises(ConnectionError):
            await breaker.call(fail_fn)

        assert breaker.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_get_status(self):
        """get_status() should return current state info."""
        breaker = self.make_breaker(threshold=5, cooldown=30)
        status = breaker.get_status()

        assert status["name"] == "test"
        assert status["state"] == "closed"
        assert status["failure_count"] == 0
        assert status["failure_threshold"] == 5
        assert status["cooldown_seconds"] == 30

    @pytest.mark.asyncio
    async def test_resets_failure_count_on_success(self):
        """Failure count should reset after any successful call."""
        breaker = self.make_breaker(threshold=5)

        # Fail twice (below threshold, circuit stays CLOSED)
        fail_fn = AsyncMock(side_effect=ConnectionError("fail"))
        for _ in range(2):
            with pytest.raises(ConnectionError):
                await breaker.call(fail_fn)

        assert breaker._failure_count == 2
        assert breaker.state == CircuitState.CLOSED  # Not open yet

        # Now succeed — should reset count
        success_fn = AsyncMock(return_value="ok")
        await breaker.call(success_fn)

        assert breaker._failure_count == 0
