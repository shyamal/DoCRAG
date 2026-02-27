"""
Evaluation Scorer - Automatically scores RAG answers for quality.

KEY CONCEPTS:

1. Faithfulness Score (0.0 - 1.0):
   "Is the answer grounded in the retrieved context?"
   - 1.0 = every claim in the answer can be traced to a context chunk
   - 0.0 = the answer contains information NOT in the context (hallucination!)

   Why this matters: Without faithfulness scoring, you have no way to know
   if your RAG system is making things up. This is the #1 failure mode.

2. Context Relevance Score (0.0 - 1.0):
   "Did we retrieve the RIGHT chunks for this question?"
   - 1.0 = retrieved chunks directly answer the question
   - 0.0 = retrieved chunks are unrelated to the question

   Why this matters: If retrieval is bad, even a perfect LLM gives wrong answers.
   This score tells you whether to tune your chunking, embeddings, or top-K.

3. LLM-as-a-Judge:
   We use GPT-4o-mini itself to evaluate answers. This is standard practice
   (used by RAGAS, LangSmith, DeepEval, etc.).

   The judge sees: question + context + answer → scores 0-10 → we normalize to 0-1.

4. Why not use RAGAS directly?
   Building it from scratch teaches you HOW evaluation works, not just how
   to call a library. You can always swap this for RAGAS later.
"""

import json
import logging

from openai import AsyncOpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)


FAITHFULNESS_PROMPT = """You are an expert evaluator for AI-generated answers.

Your task: Evaluate whether the ANSWER is faithful to the CONTEXT.
A faithful answer only contains information that is explicitly stated in the context.

QUESTION: {question}

CONTEXT:
{context}

ANSWER:
{answer}

Scoring criteria:
- 10: Every claim in the answer is directly supported by the context. No hallucination.
- 7-9: Most claims are supported, minor extrapolations that are reasonable.
- 4-6: Some claims are supported, but some information comes from outside the context.
- 1-3: Answer contains significant information NOT found in the context (hallucination).
- 0: Answer is completely made up, no grounding in context at all.

Respond with ONLY a JSON object, nothing else:
{{"score": <integer 0-10>, "reason": "<one sentence explanation>"}}"""


CONTEXT_RELEVANCE_PROMPT = """You are an expert evaluator for information retrieval systems.

Your task: Evaluate whether the CONTEXT is relevant to answering the QUESTION.

QUESTION: {question}

CONTEXT:
{context}

Scoring criteria:
- 10: The context contains exactly the information needed to answer the question completely.
- 7-9: The context is mostly relevant, contains the answer but with some noise.
- 4-6: The context is partially relevant, contains some useful information.
- 1-3: The context is mostly irrelevant to the question.
- 0: The context has nothing to do with the question.

Respond with ONLY a JSON object, nothing else:
{{"score": <integer 0-10>, "reason": "<one sentence explanation>"}}"""


class EvaluationScorer:
    """
    Scores RAG responses using LLM-as-a-Judge pattern.

    Runs asynchronously and does NOT block the user-facing response.
    Scores are written back to the QueryLog after the fact.
    """

    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        # Use the same model for evaluation (cheap + fast)
        self.model = settings.openai_chat_model

    async def score(
        self,
        question: str,
        context_chunks: list[dict],
        answer: str,
    ) -> dict:
        """
        Score a RAG response for faithfulness and context relevance.

        Args:
            question: The user's original question
            context_chunks: The chunks that were retrieved (list of dicts with 'text')
            answer: The LLM's generated answer

        Returns:
            Dict with faithfulness_score, context_relevance_score, and reasons
        """
        # Format context into a readable string for the judge
        context_text = self._format_context(context_chunks)

        # Run both evaluations concurrently (saves latency)
        import asyncio
        faithfulness_task = asyncio.create_task(
            self._evaluate(FAITHFULNESS_PROMPT, question, context_text, answer)
        )
        relevance_task = asyncio.create_task(
            self._evaluate(CONTEXT_RELEVANCE_PROMPT, question, context_text, answer)
        )

        faithfulness_result = await faithfulness_task
        relevance_result = await relevance_task

        # Normalize from 0-10 to 0.0-1.0
        faithfulness_score = faithfulness_result["score"] / 10.0
        context_relevance_score = relevance_result["score"] / 10.0

        logger.info(
            f"Evaluation scores — "
            f"faithfulness: {faithfulness_score:.2f} ({faithfulness_result['reason']}) | "
            f"relevance: {context_relevance_score:.2f} ({relevance_result['reason']})"
        )

        return {
            "faithfulness_score": round(faithfulness_score, 3),
            "context_relevance_score": round(context_relevance_score, 3),
            "faithfulness_reason": faithfulness_result["reason"],
            "context_relevance_reason": relevance_result["reason"],
        }

    async def _evaluate(
        self,
        prompt_template: str,
        question: str,
        context: str,
        answer: str,
    ) -> dict:
        """
        Call the LLM judge with a specific evaluation prompt.
        Returns {"score": int, "reason": str}
        """
        prompt = prompt_template.format(
            question=question,
            context=context,
            answer=answer,
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=0.0,   # Deterministic scoring
                messages=[{"role": "user", "content": prompt}],
            )

            raw = response.choices[0].message.content.strip()

            # Parse JSON response from judge
            result = json.loads(raw)
            return {
                "score": max(0, min(10, int(result["score"]))),  # Clamp 0-10
                "reason": result.get("reason", "No reason provided"),
            }

        except json.JSONDecodeError as e:
            logger.warning(f"Evaluation JSON parse failed: {e}. Raw: '{raw}'")
            return {"score": 5, "reason": "Could not parse evaluation response"}
        except Exception as e:
            logger.error(f"Evaluation call failed: {e}", exc_info=True)
            return {"score": -1, "reason": f"Evaluation error: {str(e)}"}

    def _format_context(self, chunks: list[dict]) -> str:
        """Format chunks into numbered context block for the judge prompt."""
        parts = []
        for i, chunk in enumerate(chunks, start=1):
            text = chunk.get("text", "")
            page = chunk.get("page_number", "?")
            parts.append(f"[{i}] (Page {page})\n{text}")
        return "\n\n".join(parts)
