"""
Query Rewriter - Improves retrieval by rewriting vague user queries.

KEY CONCEPT — Why rewrite queries?

Users ask questions naturally:
  "what's the deadline?"
  "how does it work?"
  "tell me about security"

These are too vague for good retrieval. A rewriter expands them into
richer, more specific queries that match document language better.

Two strategies we implement:

1. EXPANSION:
   "what's the deadline?" →
   "project deadline, milestone date, delivery schedule, timeline requirements"

   Generates multiple alternative phrasings. The expanded query is used
   for BOTH vector and BM25 search, dramatically improving recall.

2. HyDE (Hypothetical Document Embeddings):
   Instead of embedding the query, we ask the LLM to generate a
   *hypothetical answer* and embed THAT instead.

   "how does FAISS work?" →
   LLM generates: "FAISS (Facebook AI Similarity Search) works by storing
   vectors in an index and using L2 distance to find nearest neighbors..."
   → This hypothetical answer is more similar to actual document chunks
     than the bare question.

   HyDE was introduced in: "Precise Zero-Shot Dense Retrieval without
   Relevance Labels" (Gao et al., 2022)

We use EXPANSION as the default (cheaper, works well).
HyDE is available as an option for more complex queries.
"""

import logging

from openai import AsyncOpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)


EXPANSION_PROMPT = """You are a search query optimizer for a document retrieval system.

Given a user question, generate an expanded search query that will retrieve the most relevant documents.

Rules:
1. Keep the core meaning intact
2. Add synonyms and related terms
3. Include both technical and plain-language versions
4. Separate key concepts with commas
5. Keep it under 50 words total

User question: {query}

Respond with ONLY the expanded query string, nothing else."""


HYDE_PROMPT = """You are a knowledgeable assistant. Write a short, factual paragraph (3-5 sentences)
that would answer the following question if it existed in a document.
Be specific and use technical language appropriate to the domain.
Do NOT say "I don't know" — generate a plausible answer.

Question: {query}

Hypothetical answer paragraph:"""


class QueryRewriter:
    """Rewrites user queries to improve retrieval quality."""

    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_chat_model

    async def expand(self, query: str) -> str:
        """
        Expand a query with synonyms and related terms.

        Example:
          "how fast is it?" → "performance speed latency response time throughput benchmark"

        Returns the expanded query string. Falls back to original on error.
        """
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=0.3,   # Slight creativity for varied synonyms
                messages=[{
                    "role": "user",
                    "content": EXPANSION_PROMPT.format(query=query)
                }],
            )
            expanded = response.choices[0].message.content.strip()
            logger.info(f"Query expanded: '{query[:50]}' → '{expanded[:80]}'")
            return expanded

        except Exception as e:
            logger.warning(f"Query expansion failed, using original: {e}")
            return query  # Graceful fallback

    async def hyde(self, query: str) -> str:
        """
        Generate a Hypothetical Document Embedding (HyDE) for the query.

        Returns a hypothetical answer paragraph to use as the search query.
        Falls back to original query on error.
        """
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=0.5,
                messages=[{
                    "role": "user",
                    "content": HYDE_PROMPT.format(query=query)
                }],
            )
            hypothesis = response.choices[0].message.content.strip()
            logger.info(f"HyDE generated ({len(hypothesis)} chars) for: '{query[:50]}'")
            return hypothesis

        except Exception as e:
            logger.warning(f"HyDE generation failed, using original: {e}")
            return query

    async def rewrite(self, query: str, strategy: str = "expand") -> dict:
        """
        Rewrite a query using the specified strategy.

        Args:
            query: Original user question
            strategy: "expand" | "hyde" | "none"

        Returns:
            dict with original_query, rewritten_query, strategy_used
        """
        if strategy == "none":
            return {
                "original_query": query,
                "rewritten_query": query,
                "strategy_used": "none",
            }
        elif strategy == "hyde":
            rewritten = await self.hyde(query)
        else:  # default: expand
            rewritten = await self.expand(query)

        return {
            "original_query": query,
            "rewritten_query": rewritten,
            "strategy_used": strategy,
        }
