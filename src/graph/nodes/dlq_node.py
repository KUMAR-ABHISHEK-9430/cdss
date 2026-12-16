"""
Dead Letter Queue (DLQ) & Refusal Node — Phase 4 Task 4.11 / 4.13

Logs low-confidence queries, dosage mutations, and audit failures
to the persistent PostgreSQL DLQ table and returns deterministic clinical refusal text.
"""

from __future__ import annotations

from typing import Any

import structlog

from src.graph.state import ClinicalGraphState
from src.infra.dlq_store import insert_dlq_record

logger = structlog.get_logger(__name__)

CLINICAL_REFUSAL_MESSAGE = (
    "Clinical Notice: Unable to verify this clinical inquiry with sufficient confidence "
    "in the authorized medical knowledge base (ICMR STWs / CDSCO). In accordance with "
    "clinical safety guidelines, please consult the institutional protocol directly."
)


async def dlq_node(state: ClinicalGraphState) -> dict[str, Any]:
    """
    LangGraph Node 7: DLQ Persistence & Deterministic Refusal.

    Persists failure state to PostgreSQL and returns standard clinical refusal.
    """
    # Store the scrubbed query, not the raw one
    raw_query = state.get("query_sanitized") or state.get("query_raw", "")
    reason = state.get("dlq_reason", "unknown")
    rerank_score = state.get("max_rerank_score")
    nli_score = state.get("grounding_score")
    candidate_answer = state.get("generated_answer")
    audit_details = state.get("audit_details")

    # Serialize retrieved parents if present
    parents = state.get("retrieved_parents", [])
    serialized_chunks = []
    for p in parents:
        if hasattr(p, "model_dump"):
            serialized_chunks.append(p.model_dump())
        elif isinstance(p, dict):
            serialized_chunks.append(p)

    dlq_id = insert_dlq_record(
        query_text=raw_query,
        failure_reason=reason,
        failure_details=audit_details,
        retrieved_chunks=serialized_chunks,
        max_rerank_score=rerank_score,
        nli_score=nli_score,
        generated_response=candidate_answer,
        session_id=state.get("session_id"),
        user_id=state.get("user_id"),
    )

    logger.warning(
        "query_routed_to_dlq",
        dlq_id=dlq_id,
        reason=reason,
        max_rerank_score=rerank_score,
    )

    return {
        "final_answer": CLINICAL_REFUSAL_MESSAGE,
        "refusal_triggered": True,
    }
