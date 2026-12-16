"""
Retrieval & Reranking Node — Phase 4 Task 4.3 / 4.9

Executes the Phase 3 hybrid retrieval pipeline and enforces the
clinical safety cutoff (rerank_score_threshold = 0.65).
"""

from __future__ import annotations

from typing import Any

import structlog

from src.config import settings
from src.graph.state import ClinicalGraphState
from src.models.retrieval import RetrievalResult
from src.retrieval.pipeline import retrieve
from src.safety.interactions import check_interactions

logger = structlog.get_logger(__name__)


async def retrieval_node(
    state: ClinicalGraphState,
    retrieval_override: RetrievalResult | None = None,
) -> dict[str, Any]:
    """
    LangGraph Node 2: Hybrid Retrieval & Reranking.

    Retrieves evidence from PostgreSQL (pgvector + full-text), verifies the 0.65 cutoff,
    and populates retrieved parents for grounded generation.
    """
    query = state.get("query_sanitized", state.get("query_raw", ""))

    if retrieval_override is not None:
        result = retrieval_override
    else:
        try:
            result = retrieve(
                query=query,
                top_k=settings.retrieval.final_top_k,
                expand_kg=settings.retrieval.enable_kg_expansion,
            )
        except Exception as e:
            logger.error("retrieval_node_execution_failed", error=str(e), query=query[:60])
            return {
                "retrieval_result": None,
                "retrieved_parents": [],
                "top_children": [],
                "max_rerank_score": 0.0,
                "meets_confidence_threshold": False,
                "refusal_triggered": True,
                "dlq_reason": "low_rerank_score",
            }

    drugs = [e["generic_name"] for e in result.expanded_entities if e.get("entity_type") == "drug"]
    alerts = check_interactions(drugs) if len(set(drugs)) >= 2 else []

    max_score = result.max_rerank_score
    meets_cutoff = result.meets_confidence_threshold and len(result.parents) > 0

    if not meets_cutoff:
        logger.warning(
            "retrieval_below_clinical_threshold",
            max_rerank_score=max_score,
            cutoff=settings.thresholds.rerank_score_threshold,
            parents_count=len(result.parents),
        )
        return {
            "retrieval_result": result,
            "retrieved_parents": result.parents,
            "top_children": result.top_children,
            "max_rerank_score": max_score,
            "meets_confidence_threshold": False,
            "refusal_triggered": True,
            "dlq_reason": "low_rerank_score",
            "interaction_alerts": alerts,
        }

    logger.info(
        "retrieval_node_passed",
        max_score=max_score,
        parents=len(result.parents),
        entities=len(result.expanded_entities),
    )

    return {
        "retrieval_result": result,
        "retrieved_parents": result.parents,
        "top_children": result.top_children,
        "entities": result.expanded_entities,
        "interaction_alerts": alerts,
        "max_rerank_score": max_score,
        "meets_confidence_threshold": True,
        "refusal_triggered": False,
        "dlq_reason": None,
    }
