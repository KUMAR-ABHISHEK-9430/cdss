"""
Langfuse Observability & Telemetry Configuration — Phase 5 Task 5.4 / 5.7

Provides configuration and helper utilities for logging clinical RAG traces,
prompts, model generations, and evaluation scores to Langfuse.
Includes a graceful no-op mode when Langfuse credentials are not provided.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import structlog

logger = structlog.get_logger(__name__)

# Check Langfuse configuration from environment
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

_langfuse_client = None
_LANGFUSE_ENABLED = bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)


def get_langfuse_client():
    """Get the initialized Langfuse client or None if disabled."""
    global _langfuse_client
    if not _LANGFUSE_ENABLED:
        return None

    if _langfuse_client is None:
        try:
            from langfuse import Langfuse

            _langfuse_client = Langfuse(
                public_key=LANGFUSE_PUBLIC_KEY,
                secret_key=LANGFUSE_SECRET_KEY,
                host=LANGFUSE_HOST,
            )
            logger.info("langfuse_client_initialized", host=LANGFUSE_HOST)
        except Exception as e:
            logger.warning("langfuse_initialization_failed", error=str(e))
            _langfuse_client = None

    return _langfuse_client


class ClinicalTelemetryLogger:
    """
    Records clinical decision support execution telemetry.
    """

    def __init__(self) -> None:
        self.client = get_langfuse_client()

    def log_query_trace(
        self,
        query: str,
        answer: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        max_rerank_score: float = 0.0,
        grounding_score: float = 0.0,
        audit_passed: bool = True,
        dlq_reason: Optional[str] = None,
        latency_ms: float = 0.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Log an end-to-end clinical query trace with quality metrics.

        Returns:
            Trace ID string if logged to Langfuse, or None.
        """
        trace_data = {
            "query": query,
            "answer": answer,
            "session_id": session_id,
            "user_id": user_id,
            "max_rerank_score": max_rerank_score,
            "grounding_score": grounding_score,
            "audit_passed": audit_passed,
            "dlq_reason": dlq_reason,
            "latency_ms": latency_ms,
            "metadata": metadata or {},
        }

        if self.client is not None:
            try:
                trace = self.client.trace(
                    name="clinical_query_execution",
                    user_id=user_id,
                    session_id=session_id,
                    metadata=trace_data,
                    input={"query": query},
                    output={"answer": answer},
                )

                # Log evaluation scores as metrics
                trace.score(name="retrieval_confidence", value=max_rerank_score)
                trace.score(name="nli_faithfulness", value=grounding_score)
                trace.score(name="audit_passed", value=1.0 if audit_passed else 0.0)

                return trace.id
            except Exception as e:
                logger.warning("langfuse_trace_failed", error=str(e))

        logger.debug("clinical_query_telemetry_logged_locally", **trace_data)
        return None
