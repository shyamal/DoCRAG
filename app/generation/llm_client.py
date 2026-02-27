"""
LLM Client - Calls OpenAI's chat completion API.

KEY CONCEPTS:

Temperature=0.0:
  Controls randomness. 0 = deterministic (same input -> same output).
  For RAG/factual Q&A, use 0.0 to minimize hallucination.
  For creative tasks, use 0.7-1.0.

Token tracking:
  OpenAI returns usage stats with every response.
  We capture these to track cost per query.

Cost calculation:
  GPT-4o-mini pricing (as of 2024):
  - Input:  $0.150 per 1M tokens
  - Output: $0.600 per 1M tokens

Resilience:
  All OpenAI calls go through:
  1. Circuit Breaker — stops calling a broken service (fail-fast)
  2. Retry + Exponential Backoff — retries transient errors (429, 502, etc.)
"""

import logging
import time

from openai import AsyncOpenAI

from app.core.config import settings
from app.core.resilience import (
    CircuitOpenError,
    openai_chat_breaker,
    retry_with_backoff,
)

logger = logging.getLogger(__name__)

# GPT-4o-mini pricing per token (update if pricing changes)
COST_PER_INPUT_TOKEN = 0.150 / 1_000_000
COST_PER_OUTPUT_TOKEN = 0.600 / 1_000_000


class LLMClient:
    """Async wrapper for OpenAI chat completions with retry + circuit breaker."""

    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_chat_model

    async def _call_openai(self, system_prompt: str, user_message: str):
        """
        Raw OpenAI call (no resilience wrappers).
        This is the function that retry_with_backoff will retry.
        """
        return await self.client.chat.completions.create(
            model=self.model,
            temperature=settings.openai_temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )

    async def generate(
        self,
        system_prompt: str,
        user_message: str,
    ) -> dict:
        """
        Call OpenAI chat completion with retry + circuit breaker.

        Flow:
          circuit breaker check → retry loop → _call_openai → parse result

        Returns:
            Dict with:
              - response: str (the LLM's answer)
              - prompt_tokens: int
              - completion_tokens: int
              - total_tokens: int
              - estimated_cost_usd: float
              - latency_ms: float
              - model: str

        Raises:
            CircuitOpenError: If OpenAI circuit is OPEN (too many recent failures)
            RetryError: If all retry attempts are exhausted
        """
        start_time = time.time()

        logger.debug(f"Calling {self.model} (temperature={settings.openai_temperature})")

        try:
            # Circuit breaker wraps the entire retry operation
            # If the circuit is OPEN, this raises CircuitOpenError immediately
            response = await openai_chat_breaker.call(
                retry_with_backoff,
                self._call_openai,
                system_prompt,
                user_message,
                max_attempts=3,
                base_delay=1.0,
            )
        except CircuitOpenError:
            logger.error("OpenAI chat circuit is OPEN — service unavailable")
            raise

        latency_ms = (time.time() - start_time) * 1000

        answer = response.choices[0].message.content
        usage = response.usage

        prompt_tokens = usage.prompt_tokens
        completion_tokens = usage.completion_tokens
        total_tokens = usage.total_tokens

        cost = (
            prompt_tokens * COST_PER_INPUT_TOKEN
            + completion_tokens * COST_PER_OUTPUT_TOKEN
        )

        logger.info(
            f"LLM response: {latency_ms:.0f}ms | "
            f"{prompt_tokens}+{completion_tokens}={total_tokens} tokens | "
            f"${cost:.6f}"
        )

        return {
            "response": answer,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": cost,
            "latency_ms": latency_ms,
            "model": self.model,
        }
