"""
Prompt Registry - Version and track prompt templates.

KEY CONCEPT — Why version prompts?

Imagine you have a RAG system in production with faithfulness=0.72.
You tweak the system prompt to be more strict. Now faithfulness=0.89.

Without versioning, you can't:
- Know which prompt produced which query log
- Roll back if a new prompt performs worse
- A/B test two prompts simultaneously
- Reproduce a past result

With versioning, every QueryLog knows exactly which prompt_version was used.
This is standard practice in MLOps (same idea as model versioning).

We store prompts in a registry dict here for simplicity.
In production this would be a database table or a tool like LangSmith.
"""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class PromptTemplate:
    """A versioned prompt template."""
    version: str           # e.g. "v1.0", "v1.1-strict"
    system_prompt: str
    description: str
    created_at: str


# === PROMPT REGISTRY ===
# Add new versions here. Never delete old ones (audit trail).
PROMPT_REGISTRY: dict[str, PromptTemplate] = {

    "v1.0": PromptTemplate(
        version="v1.0",
        description="Base prompt - balanced, citation-aware",
        created_at="2024-01-01",
        system_prompt="""You are a precise knowledge assistant. Your job is to answer questions based ONLY on the provided context documents.

Rules:
1. Answer using ONLY information found in the context below.
2. If the context doesn't contain enough information, say: "I don't have enough information in the provided documents to answer this question."
3. Always cite your sources using [1], [2], etc. corresponding to the context chunks.
4. Be concise and accurate. Do not add information not present in the context.
5. If multiple chunks support your answer, cite all of them.""",
    ),

    "v1.1": PromptTemplate(
        version="v1.1",
        description="Stricter anti-hallucination, asks for verbatim evidence",
        created_at="2024-01-15",
        system_prompt="""You are a strict fact-checking assistant. Answer questions using ONLY the provided context.

Rules:
1. Use ONLY information explicitly stated in the context. Never infer or extrapolate.
2. For each claim you make, you MUST cite the source chunk using [1], [2], etc.
3. If the answer is not fully contained in the context, respond with:
   "The provided documents do not contain sufficient information to answer this question fully."
4. Keep your answer concise — one paragraph maximum unless the question requires more.
5. Do not use phrases like "based on my knowledge" or "generally speaking" — only cite the context.""",
    ),

    "v1.2": PromptTemplate(
        version="v1.2",
        description="Structured output - answer + key points + confidence",
        created_at="2024-02-01",
        system_prompt="""You are a knowledge assistant that provides structured, grounded answers.

Answer using ONLY the provided context documents. Structure your response as:

**Answer:** [Your direct answer in 1-2 sentences, with citations like [1], [2]]

**Key Points:**
- [Key point 1, cited from context]
- [Key point 2, cited from context]

**Confidence:** [High/Medium/Low] — [One sentence explaining your confidence based on how well the context covers the question]

If the context doesn't cover the question, say so clearly instead of guessing.""",
    ),
}

# The currently active prompt version used by the system
ACTIVE_PROMPT_VERSION = "v1.0"


def get_prompt(version: str = None) -> PromptTemplate:
    """
    Get a prompt template by version.
    Defaults to the active version if not specified.
    """
    version = version or ACTIVE_PROMPT_VERSION
    if version not in PROMPT_REGISTRY:
        raise ValueError(f"Prompt version '{version}' not found. Available: {list(PROMPT_REGISTRY.keys())}")
    return PROMPT_REGISTRY[version]


def list_prompts() -> list[dict]:
    """List all available prompt versions (for the API)."""
    return [
        {
            "version": p.version,
            "description": p.description,
            "created_at": p.created_at,
            "is_active": p.version == ACTIVE_PROMPT_VERSION,
        }
        for p in PROMPT_REGISTRY.values()
    ]
