"""
FastAPI Routes — Phase 4 Task 4.14

Defines the REST API endpoints for clinical decision support queries:
  - POST /api/v1/query: executes the LangGraph state machine
  - POST /api/v1/interactions: drug-drug interaction check
  - GET  /api/v1/health: verifies infrastructure and model readiness
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.graph.clinical_graph import run_clinical_query
from src.safety.citation_validator import extract_citation_ids

router = APIRouter(prefix="/api/v1", tags=["Clinical RAG"])


class ClinicalQueryRequest(BaseModel):
    """Incoming clinical query request payload."""
    query: str = Field(..., min_length=3, description="Doctor or patient clinical question")
    session_id: str | None = Field(None, description="Optional client session ID")
    user_id: str | None = Field(None, description="Clinician identifier or role")


class ClinicalQueryResponse(BaseModel):
    """Audited clinical response payload."""
    query: str
    answer: str
    is_safe: bool
    refusal_triggered: bool
    dlq_reason: str | None = None
    confidence_score: float = 0.0
    citations: list[str] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    interaction_alerts: list[dict[str, Any]] = Field(default_factory=list)
    cached: bool = False


class InteractionRequest(BaseModel):
    """Drug names (generic or brand) to check against each other."""
    drugs: list[str] = Field(..., min_length=2, max_length=20)


class InteractionResponse(BaseModel):
    resolved_drugs: list[str]
    unresolved: list[str]
    alerts: list[dict[str, Any]]


@router.post("/query", response_model=ClinicalQueryResponse)
async def handle_clinical_query(request: ClinicalQueryRequest) -> ClinicalQueryResponse:
    """
    Execute the asynchronous Clinical RAG state machine for an incoming inquiry.
    """
    try:
        final_state = await run_clinical_query(
            query=request.query,
            session_id=request.session_id,
            user_id=request.user_id,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Clinical pipeline execution error: {str(e)}",
        ) from e

    answer = final_state.get("final_answer", "")
    citations = extract_citation_ids(answer)

    # Format parent sources summary
    sources = []
    for p in final_state.get("retrieved_parents", []):
        if hasattr(p, "model_dump"):
            meta = p.model_dump()
        elif isinstance(p, dict):
            meta = p
        else:
            meta = {"content": str(p)}

        sources.append({
            "citation_tag": meta.get("citation_tag"),
            "section_title": meta.get("section_title"),
            "evidence_tier": str(meta.get("evidence_tier")),
            "page_numbers": meta.get("page_numbers"),
        })

    return ClinicalQueryResponse(
        query=request.query,
        answer=answer,
        is_safe=final_state.get("is_safe", False),
        refusal_triggered=final_state.get("refusal_triggered", False),
        dlq_reason=final_state.get("dlq_reason"),
        confidence_score=round(final_state.get("max_rerank_score", 0.0), 4),
        citations=citations,
        sources=sources,
        interaction_alerts=final_state.get("interaction_alerts", []),
        cached=bool(final_state.get("cache_hit")),
    )


@router.post("/interactions", response_model=InteractionResponse)
async def handle_interaction_check(request: InteractionRequest) -> InteractionResponse:
    """Check a medication list for known drug-drug interactions."""
    from src.safety.interactions import check_interactions, resolve_drug_names

    matches = {d: resolve_drug_names([d]) for d in request.drugs}
    resolved = list(dict.fromkeys(m[0] for m in matches.values() if m))
    unresolved = [d for d, m in matches.items() if not m]
    return InteractionResponse(resolved_drugs=resolved, unresolved=unresolved, alerts=check_interactions(resolved))


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Health check for API, databases, and graph engine."""
    from src.infra.database import test_connection as test_db
    from src.infra.vector_store import verify_vector_store

    db_ok = False
    try:
        db_ok = test_db()
    except Exception:
        db_ok = False

    vector_store_ok = False
    indexed_chunks = 0
    try:
        info = verify_vector_store()
        vector_store_ok = info.get("pgvector_version") is not None
        indexed_chunks = int(info.get("active_chunks", 0))
    except Exception:
        vector_store_ok = False

    return {
        "status": "healthy" if (db_ok and vector_store_ok) else "degraded",
        "database_connected": db_ok,
        "vector_store_ready": vector_store_ok,
        "indexed_chunks": indexed_chunks,
        "langgraph_initialized": True,
    }
