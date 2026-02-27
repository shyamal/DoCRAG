"""
Prompt Engine - Assembles the prompt sent to the LLM.

KEY CONCEPTS:

1. System Prompt:
   Tells the LLM its role and rules. Critical for grounding:
   "Only use information from the provided context."
   This is how we prevent hallucination.

2. Context Assembly:
   We inject the retrieved chunks into the prompt.
   The LLM reads these and grounds its answer in them.

3. Citation Formatting:
   We number the chunks [1], [2], ... so the LLM can
   reference them in its answer: "According to [1]..."

4. Token Management:
   LLMs have context limits. We track token counts to
   ensure we don't exceed the model's context window.

5. Prompt Versioning (Phase 2):
   The engine now pulls its system prompt from the PromptRegistry,
   so every call is tied to a specific, trackable prompt version.
"""

import logging

import tiktoken

from app.core.config import settings
from app.generation.prompt_registry import ACTIVE_PROMPT_VERSION, get_prompt

logger = logging.getLogger(__name__)

# GPT-4o-mini context window is 128k tokens.
# We reserve tokens for the response.
MAX_CONTEXT_TOKENS = 6000   # Max tokens for retrieved chunks
RESPONSE_RESERVE = 1000     # Reserved for LLM response


class PromptEngine:
    """Builds versioned prompts for the LLM with retrieved context."""

    def __init__(self, prompt_version: str = None):
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")
        # Load the prompt template from registry (defaults to active version)
        self.prompt_template = get_prompt(prompt_version)
        logger.debug(f"PromptEngine using prompt version: {self.prompt_template.version}")

    @property
    def prompt_version(self) -> str:
        return self.prompt_template.version

    def build_prompt(self, query: str, retrieved_chunks: list[dict]) -> tuple[str, str]:
        """
        Build the system and user messages for the LLM.

        Args:
            query: The user's question
            retrieved_chunks: List of chunk dicts from retriever

        Returns:
            Tuple of (system_prompt, user_message)
        """
        system_prompt = self.prompt_template.system_prompt

        # Build context block with numbered citations
        context_block, used_chunks = self._build_context(retrieved_chunks)

        user_message = f"""Context Documents:
{context_block}

Question: {query}

Please answer the question based on the context above. Include citation numbers like [1], [2] where relevant."""

        total_tokens = self._count_tokens(system_prompt + user_message)
        logger.debug(
            f"Prompt built [{self.prompt_template.version}]: {total_tokens} tokens total"
        )

        return system_prompt, user_message

    def _build_context(self, chunks: list[dict]) -> tuple[str, list[dict]]:
        """
        Format retrieved chunks into a numbered context block.
        Truncates if total exceeds MAX_CONTEXT_TOKENS.

        Returns:
            (formatted_context_string, list_of_used_chunks)
        """
        context_parts = []
        used_chunks = []
        total_tokens = 0

        for i, chunk in enumerate(chunks, start=1):
            chunk_text = chunk["text"]
            page_info = f"Page {chunk['page_number']}" if chunk.get("page_number") else "Unknown page"

            formatted = f"[{i}] (Source: {page_info})\n{chunk_text}"
            chunk_tokens = self._count_tokens(formatted)

            if total_tokens + chunk_tokens > MAX_CONTEXT_TOKENS:
                logger.warning(
                    f"Truncating context at chunk {i}: would exceed {MAX_CONTEXT_TOKENS} token limit."
                )
                break

            context_parts.append(formatted)
            used_chunks.append(chunk)
            total_tokens += chunk_tokens

        context_block = "\n\n---\n\n".join(context_parts)
        return context_block, used_chunks

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))
