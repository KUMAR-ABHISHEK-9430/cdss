"""
Clinical System & User Prompts — Phase 4 Task 4.5 / 4.7

Designs strictly grounded prompts enforcing Closed-World Assumption (CWA),
verbatim numerical exactness, and mandatory citation anchoring.
"""

from __future__ import annotations

from typing import Any, Union

from src.models.retrieval import RetrievedParent

CLINICAL_SYSTEM_PROMPT = """You are an authorized Clinical Decision Support AI assisting licensed medical practitioners in India.
You must strictly adhere to the CLOSED-WORLD ASSUMPTION (CWA).

NON-NEGOTIABLE SAFETY RULES:
1. ONLY USE RETRIEVED CONTEXT: Answer the user's clinical question using EXCLUSIVELY the provided authorized medical evidence below. Do NOT use outside knowledge, unverified medical lore, or clinical assumptions.
2. VERBATIM NUMERICAL & DOSAGE ACCURACY: All drug dosages, titration intervals, administration frequencies (e.g. BD, OD, TID), numerical ranges, and laboratory cutoffs MUST match the source context verbatim. Do NOT modify, round, or extrapolate dosages.
3. MANDATORY CITATIONS: Every paragraph and substantive clinical claim MUST contain an exact citation anchor corresponding to the source document, formatted exactly as:
   [SOURCE_ID: ...]
4. INSUFFICIENT EVIDENCE REFUSAL: If the provided evidence does not contain the complete information necessary to answer the question safely and conclusively, state:
   "The provided authorized clinical guidelines do not contain sufficient evidence to answer this inquiry safely."
5. CONTRAINDICATIONS & WARNINGS: Always explicitly include any contraindications, black-box warnings, or monitoring parameters mentioned in the evidence.
"""


def construct_clinical_prompt(
    query: str,
    retrieved_parents: list[Union[dict[str, Any], RetrievedParent]],
) -> tuple[str, str]:
    """
    Format system and user prompt with structured retrieved evidence.

    Args:
        query: Sanitized clinical query.
        retrieved_parents: List of RetrievedParent objects or dicts.

    Returns:
        (system_prompt, user_prompt)
    """
    context_blocks: list[str] = []

    for i, p in enumerate(retrieved_parents, start=1):
        if isinstance(p, dict):
            content = p.get("content", "")
            tag = p.get("citation_tag", "")
            tier = p.get("evidence_tier", "TIER_1")
            sec = p.get("section_title", "General")
        else:
            content = getattr(p, "content", "")
            tag = getattr(p, "citation_tag", "")
            tier = getattr(p, "evidence_tier")
            tier_name = tier.name if hasattr(tier, "name") else str(tier)
            sec = getattr(p, "section_title", "General") or "General"

        block = f"--- EVIDENCE ITEM {i} ---\nCitation: {tag}\nTier: {tier}\nSection: {sec}\nContent:\n{content.strip()}\n"
        context_blocks.append(block)

    formatted_context = "\n".join(context_blocks)

    user_prompt = f"""RETRIEVED AUTHORIZED MEDICAL EVIDENCE:
=========================================
{formatted_context}
=========================================

CLINICAL INQUIRY:
{query}

Provide a direct, concise, and structured clinical response strictly grounded in the evidence above. Every paragraph must end with its verified citation anchor."""

    return CLINICAL_SYSTEM_PROMPT, user_prompt
