"""
Tests for the Evaluation Layer.

KEY CONCEPT — What to test in AI systems:
  Unlike traditional software, AI outputs are probabilistic — you can't assert
  exact strings. Instead you test:

  1. Score range: faithfulness must be 0.0-1.0
  2. Direction: a clearly faithful answer should score > unfaithful one
  3. Format: the scorer returns the expected dict structure
  4. Edge cases: empty context, very short answer, etc.

  We use mocking to avoid real API calls in tests (fast + no cost).
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.evaluation.scorer import EvaluationScorer
from app.generation.prompt_registry import ACTIVE_PROMPT_VERSION, get_prompt, list_prompts

# ============================================================
# Evaluation Scorer Tests
# ============================================================

class TestEvaluationScorer:

    @pytest.fixture
    def scorer(self):
        return EvaluationScorer()

    @pytest.fixture
    def sample_chunks(self):
        return [
            {"text": "FAISS is a library for efficient similarity search.", "page_number": 1},
            {"text": "It stores vectors and finds nearest neighbors.", "page_number": 1},
        ]

    @pytest.mark.asyncio
    async def test_faithful_answer_scores_high(self, scorer, sample_chunks):
        """A faithful answer (grounded in context) should score >= 0.7"""
        faithful_answer = "FAISS is a library for efficient similarity search that stores vectors and finds nearest neighbors."

        # Mock the OpenAI call to return a high faithfulness score
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "score": 9,
            "reason": "Every claim is directly stated in the context."
        })

        with patch.object(scorer.client.chat.completions, "create", new=AsyncMock(return_value=mock_response)):
            scores = await scorer.score(
                question="What is FAISS?",
                context_chunks=sample_chunks,
                answer=faithful_answer,
            )

        assert 0.0 <= scores["faithfulness_score"] <= 1.0
        assert scores["faithfulness_score"] >= 0.7
        assert "faithfulness_reason" in scores

    @pytest.mark.asyncio
    async def test_hallucinated_answer_scores_low(self, scorer, sample_chunks):
        """An answer with hallucinated content should score < 0.5"""
        hallucinated_answer = "FAISS was invented by Microsoft in 2010 and runs on quantum computers."

        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "score": 1,
            "reason": "The answer contains claims not present in the context."
        })

        with patch.object(scorer.client.chat.completions, "create", new=AsyncMock(return_value=mock_response)):
            scores = await scorer.score(
                question="What is FAISS?",
                context_chunks=sample_chunks,
                answer=hallucinated_answer,
            )

        assert scores["faithfulness_score"] < 0.5

    @pytest.mark.asyncio
    async def test_scores_are_normalized_0_to_1(self, scorer, sample_chunks):
        """Scores must always be in [0.0, 1.0] range regardless of LLM output"""
        # Even if LLM returns edge values (0 or 10), output should be 0.0-1.0
        for raw_score in [0, 5, 10]:
            mock_response = MagicMock()
            mock_response.choices[0].message.content = json.dumps({
                "score": raw_score,
                "reason": "test"
            })

            with patch.object(scorer.client.chat.completions, "create", new=AsyncMock(return_value=mock_response)):
                scores = await scorer.score("q", sample_chunks, "a")

            assert 0.0 <= scores["faithfulness_score"] <= 1.0
            assert 0.0 <= scores["context_relevance_score"] <= 1.0

    @pytest.mark.asyncio
    async def test_handles_bad_json_gracefully(self, scorer, sample_chunks):
        """If the LLM returns malformed JSON, scorer should not crash"""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "I cannot evaluate this."  # Not JSON

        with patch.object(scorer.client.chat.completions, "create", new=AsyncMock(return_value=mock_response)):
            scores = await scorer.score("q", sample_chunks, "a")

        # Should return a fallback score, not raise an exception
        assert "faithfulness_score" in scores
        assert "context_relevance_score" in scores

    def test_format_context_numbered(self, scorer):
        """Context should be formatted with numbered citations"""
        chunks = [
            {"text": "First chunk.", "page_number": 1},
            {"text": "Second chunk.", "page_number": 2},
        ]
        formatted = scorer._format_context(chunks)

        assert "[1]" in formatted
        assert "[2]" in formatted
        assert "First chunk." in formatted
        assert "Page 1" in formatted


# ============================================================
# Prompt Registry Tests
# ============================================================

class TestPromptRegistry:

    def test_active_prompt_exists(self):
        """The active prompt version must exist in the registry"""
        prompt = get_prompt(ACTIVE_PROMPT_VERSION)
        assert prompt is not None
        assert prompt.version == ACTIVE_PROMPT_VERSION

    def test_all_prompts_have_required_fields(self):
        """Every prompt in registry must have version, system_prompt, description"""
        prompts = list_prompts()
        assert len(prompts) >= 1

        for p in prompts:
            assert "version" in p
            assert "description" in p
            assert "is_active" in p

    def test_exactly_one_active_prompt(self):
        """Only one prompt should be marked as active"""
        prompts = list_prompts()
        active_count = sum(1 for p in prompts if p["is_active"])
        assert active_count == 1

    def test_get_specific_version(self):
        """Can retrieve a specific prompt version by name"""
        prompt = get_prompt("v1.1")
        assert prompt.version == "v1.1"
        assert len(prompt.system_prompt) > 50  # Must have real content

    def test_invalid_version_raises(self):
        """Requesting a non-existent version should raise ValueError"""
        with pytest.raises(ValueError, match="not found"):
            get_prompt("v99.99")

    def test_prompts_are_unique(self):
        """No two prompts should have the same system_prompt"""
        from app.generation.prompt_registry import PROMPT_REGISTRY
        system_prompts = [p.system_prompt for p in PROMPT_REGISTRY.values()]
        assert len(system_prompts) == len(set(system_prompts)), "Duplicate prompt content found!"
