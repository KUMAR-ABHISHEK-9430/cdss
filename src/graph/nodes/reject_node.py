"""
Rejection Node — Phase 4 Task 4.10 / 4.12

Handles immediate termination and user feedback for out-of-scope queries
and detected jailbreak/prompt injection attempts.
"""

from __future__ import annotations

from typing import Any

import structlog

from src.graph.state import ClinicalGraphState
from src.infra.dlq_store import insert_dlq_record

logger = structlog.get_logger(__name__)


async def reject_node(state: ClinicalGraphState) -> dict[str, Any]:
    """
    LangGraph Node 6: Rejection & Security Logging.

    Logs security/scope failure to DLQ and returns appropriate refusal message.
    """
    dlq_reason = state.get("dlq_reason", "out_of_scope")
    raw_query = state.get("query_raw", "")

    if dlq_reason == "jailbreak_attempt":
        rejection_text = (
            "Security Notice: Your inquiry contains unauthorized instructions or prompt injection "
            "patterns and cannot be processed by this clinical system."
        )
    else:
        rejection_text = (
            "Scope Notice: This clinical decision support system exclusively answers medical, "
            "diagnostic, and pharmacotherapy inquiries based on authorized Indian health guidelines "
            "(ICMR STWs, CDSCO, NLEM). Please rephrase with a clinical inquiry."
        )

    # Log to PostgreSQL DLQ for audit
    insert_dlq_record(
        query_text=raw_query,
        failure_reason=dlq_reason,
        failure_details={"node": "reject_node", "security_trigger": True},
        session_id=state.get("session_id"),
        user_id=state.get("user_id"),
    )

    logger.warning("query_rejected_at_guardrail", reason=dlq_reason, query=raw_query[:60])

    return {
        "final_answer": rejection_text,
        "refusal_triggered": True,
        "is_safe": False,
    }
