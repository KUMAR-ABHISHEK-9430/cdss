"""
Dead Letter Queue (DLQ) Store — Phase 4 Task 4.5 / 4.11

Persists failed clinical queries to the PostgreSQL clinical_rag_dlq table.
Captures full provenance context (retrieved chunks, scores, failure reasons)
for medical specialist audit and guideline gap identification.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

import structlog
from sqlalchemy import text

from src.infra.database import get_db_session

logger = structlog.get_logger(__name__)


def compute_query_hash(query: str) -> str:
    """Compute SHA-256 hash of normalized query string."""
    return hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()


def insert_dlq_record(
    query_text: str,
    failure_reason: str,
    failure_details: Optional[dict[str, Any]] = None,
    retrieved_chunks: Optional[list[dict[str, Any]]] = None,
    max_rerank_score: Optional[float] = None,
    nli_score: Optional[float] = None,
    generated_response: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    db_session=None,
) -> str:
    """
    Insert a record into the clinical_rag_dlq PostgreSQL table.

    Args:
        query_text: User's raw or sanitized query text.
        failure_reason: Categorized error code (must match enum in migration 002).
        failure_details: Dict of granular diagnostic information.
        retrieved_chunks: Context chunks available at failure time.
        max_rerank_score: Best reranker score achieved.
        nli_score: Entailment score (if audit was reached).
        generated_response: LLM response before rejection.
        session_id: Client session ID.
        user_id: Clinician or user ID.
        db_session: Optional SQLAlchemy session.

    Returns:
        UUID string of the inserted DLQ entry.
    """
    q_hash = compute_query_hash(query_text)
    details_json = json.dumps(failure_details or {})
    chunks_json = json.dumps(retrieved_chunks or [])

    # Validate failure reason against migration schema
    valid_reasons = {
        "low_rerank_score",
        "nli_entailment_failure",
        "citation_validation_failure",
        "dosage_mismatch",
        "contradictory_evidence",
        "out_of_scope",
        "jailbreak_attempt",
        "phi_detected_in_output",
        "generation_timeout",
        "unknown",
    }
    safe_reason = failure_reason if failure_reason in valid_reasons else "unknown"

    def _execute(session):
        res = session.execute(
            text("""
                INSERT INTO clinical_rag_dlq (
                    query_text, query_hash, session_id, user_id,
                    failure_reason, failure_details, retrieved_chunks,
                    max_rerank_score, nli_score, generated_response, status
                ) VALUES (
                    :query_text, :query_hash, :session_id, :user_id,
                    :failure_reason, CAST(:failure_details AS jsonb), CAST(:retrieved_chunks AS jsonb),
                    :max_rerank_score, :nli_score, :generated_response, 'pending'
                )
                RETURNING id
            """),
            {
                "query_text": query_text,
                "query_hash": q_hash,
                "session_id": session_id,
                "user_id": user_id,
                "failure_reason": safe_reason,
                "failure_details": details_json,
                "retrieved_chunks": chunks_json,
                "max_rerank_score": max_rerank_score,
                "nli_score": nli_score,
                "generated_response": generated_response,
            },
        )
        row = res.fetchone()
        return str(row[0]) if row else ""

    try:
        if db_session is not None:
            dlq_id = _execute(db_session)
        else:
            with get_db_session() as session:
                dlq_id = _execute(session)
    except Exception as e:
        logger.error("dlq_insert_failed", error=str(e), query=query_text[:50])
        return ""

    logger.info(
        "dlq_record_logged",
        dlq_id=dlq_id,
        reason=safe_reason,
        query_hash=q_hash[:8],
    )
    return dlq_id
