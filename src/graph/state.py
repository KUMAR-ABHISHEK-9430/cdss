"""
LangGraph State Schema — Phase 4 Task 4.1

Defines the centralized state dictionary for the asynchronous
Clinical RAG StateGraph workflow.
"""

from __future__ import annotations

from typing import Any, TypedDict

from src.models.retrieval import RetrievalResult, RetrievedParent, ScoredChunk


class ClinicalGraphState(TypedDict, total=False):
    """
    Centralized state passed between all nodes in the Clinical RAG LangGraph.
    """

    # --- Query & Session Tracking ---
    query_raw: str
    query_sanitized: str
    session_id: str | None
    user_id: str | None

    # --- Medical Entities from KG ---
    entities: list[dict[str, Any]]
    interaction_alerts: list[dict[str, Any]]

    # --- Retrieval & Reranking ---
    retrieval_result: RetrievalResult | None
    retrieved_parents: list[RetrievedParent]
    top_children: list[ScoredChunk]
    max_rerank_score: float
    meets_confidence_threshold: bool

    # --- Generation & Grounding ---
    generated_answer: str
    final_answer: str

    # --- 3-Layer Hallucination Audit Signals ---
    grounding_score: float         # NLI entailment confidence (0.0 to 1.0)
    numeric_verified: bool         # Verbatim dosage regex audit passed
    citation_verified: bool        # Mandatory [SOURCE_ID] tag coverage passed
    audit_passed: bool             # Overall audit boolean

    # --- Guardrail & Routing Controls ---
    is_safe: bool                  # Input guardrail approval
    refusal_triggered: bool        # True if query routed to DLQ refusal
    dlq_reason: str | None      # Categorized failure code
    audit_details: dict[str, Any]  # Granular audit telemetry and debug info
    cache_hit: bool                # Served from query_cache
