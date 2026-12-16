"""
Hallucination Audit Node — Phase 4 Task 4.6 / 4.11

Executes the three-layer zero-tolerance hallucination audit:
  1. Verbatim numerical and dosage regex verification
  2. Mandatory citation anchor coverage
  3. DeBERTa-v3 NLI semantic entailment (NLI_ENTAILMENT_THRESHOLD)
"""

from __future__ import annotations

from typing import Any, Optional

import structlog

from src.config import settings
from src.graph.state import ClinicalGraphState
from src.safety.citation_validator import audit_citations
from src.safety.dosage_verifier import audit_numerical_exactness
from src.safety.nli_checker import audit_nli_entailment

logger = structlog.get_logger(__name__)

# Refusal sentence required by the system prompt
INSUFFICIENT_EVIDENCE_MARKER = "do not contain sufficient evidence"


def is_insufficient_evidence_refusal(answer: str) -> bool:
    """True if the model declined for lack of evidence."""
    return INSUFFICIENT_EVIDENCE_MARKER in answer.lower()


async def hallucination_audit_node(
    state: ClinicalGraphState,
    mock_nli_score: Optional[float] = None,
) -> dict[str, Any]:
    """
    LangGraph Node 5: Hallucination & Clinical Safety Audit.

    Verifies generated text across all three safety gates before releasing to clinician.
    """
    answer = state.get("generated_answer", "").strip()
    parents = state.get("retrieved_parents", [])

    if not answer or not parents:
        return {
            "audit_passed": False,
            "refusal_triggered": True,
            "dlq_reason": "low_rerank_score",
            "grounding_score": 0.0,
            "numeric_verified": False,
            "citation_verified": False,
            "audit_details": {"error": "missing_answer_or_parents"},
        }

    # 0. Explicit refusal
    if is_insufficient_evidence_refusal(answer):
        logger.info("model_declined_insufficient_evidence")
        return {
            "audit_passed": False,
            "refusal_triggered": True,
            "dlq_reason": "insufficient_evidence",
            "grounding_score": 0.0,
            "numeric_verified": True,
            "citation_verified": False,
            "audit_details": {"model_refusal": True},
            "final_answer": "",
        }

    # 1. Verbatim Dosage & Numerical Exactness Audit
    numeric_passed, unverified_numbers = audit_numerical_exactness(answer, parents)

    # 2. Citation Anchor Validation
    citations_passed, citation_details = audit_citations(answer, parents)

    # 3. NLI Natural Language Entailment Audit
    nli_passed, min_nli_score, nli_evals = audit_nli_entailment(
        claim_text=answer,
        premises=parents,
        threshold=settings.thresholds.nli_entailment_threshold,
        mock_score=mock_nli_score,
    )

    all_passed = numeric_passed and citations_passed and nli_passed

    # Determine failure reason if any
    dlq_reason: Optional[str] = None
    if not all_passed:
        if not numeric_passed:
            dlq_reason = "dosage_mismatch"
        elif not citations_passed:
            dlq_reason = "citation_validation_failure"
        elif not nli_passed:
            dlq_reason = "nli_entailment_failure"

    audit_details = {
        "numeric_passed": numeric_passed,
        "unverified_numbers": unverified_numbers,
        "citations_passed": citations_passed,
        "citation_details": citation_details,
        "nli_passed": nli_passed,
        "min_nli_score": min_nli_score,
        "claims_evaluated": len(nli_evals),
    }

    logger.info(
        "hallucination_audit_result",
        passed=all_passed,
        dlq_reason=dlq_reason,
        min_nli_score=min_nli_score,
    )

    return {
        "audit_passed": all_passed,
        "refusal_triggered": not all_passed,
        "numeric_verified": numeric_passed,
        "citation_verified": citations_passed,
        "grounding_score": min_nli_score,
        "dlq_reason": dlq_reason,
        "audit_details": audit_details,
        "final_answer": answer if all_passed else "",
    }
