"""
Grounded Generation Node — Phase 4 Task 4.4 / 4.10

Constructs strictly grounded prompts from retrieved parent chunks and calls
the clinical LLM client using deterministic sampling (temperature=0.0).
"""

from __future__ import annotations

from typing import Any, Optional

import structlog

from src.graph.prompts.clinical_prompt import construct_clinical_prompt
from src.graph.state import ClinicalGraphState
from src.llm.client import ClinicalLLMClient, get_llm_client

logger = structlog.get_logger(__name__)


async def generation_node(
    state: ClinicalGraphState,
    llm_client: Optional[ClinicalLLMClient] = None,
) -> dict[str, Any]:
    """
    LangGraph Node 4: Grounded Generation.

    Formats prompt with retrieved parent context and generates answer.
    """
    query = state.get("query_sanitized", state.get("query_raw", ""))
    parents = state.get("retrieved_parents", [])

    if not parents:
        logger.warning("generation_node_no_parents_available")
        return {
            "generated_answer": "No authorized context available to generate response.",
            "refusal_triggered": True,
            "dlq_reason": "low_rerank_score",
        }

    system_prompt, user_prompt = construct_clinical_prompt(
        query=query,
        retrieved_parents=parents,
    )

    client = llm_client or get_llm_client()

    logger.info("generating_clinical_response", parents_count=len(parents))
    response = await client.generate(
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.0,
    )

    return {
        "generated_answer": response.text,
    }
