"""
Clinical LangGraph State Machine — Phase 4 Task 4.12 / 4.14

Assembles the asynchronous StateGraph connecting:
  Input Guardrail -> Retrieval -> Generation -> Hallucination Audit -> [Output | DLQ | Reject]
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from langgraph.graph import END, StateGraph

from src.config import settings
from src.graph.nodes.dlq_node import dlq_node
from src.graph.nodes.generation_node import generation_node
from src.graph.nodes.hallucination_audit import hallucination_audit_node
from src.graph.nodes.input_guardrail import input_guardrail_node
from src.graph.nodes.reject_node import reject_node
from src.graph.nodes.retrieval_node import retrieval_node
from src.graph.state import ClinicalGraphState
from src.infra.query_cache import get_cached, put_cached
from src.llm.client import ClinicalLLMClient
from src.models.retrieval import RetrievalResult

logger = structlog.get_logger(__name__)


def route_after_input(state: ClinicalGraphState) -> str:
    """Route after input guardrail: proceed to retrieval if safe, else reject."""
    if state.get("is_safe", False):
        return "retrieval"
    return "reject"


def route_after_retrieval(state: ClinicalGraphState) -> str:
    """Route after retrieval: proceed to generation if confidence cutoff met, else DLQ."""
    if state.get("meets_confidence_threshold", False) and not state.get("refusal_triggered", False):
        return "generation"
    return "dlq"


def route_after_audit(state: ClinicalGraphState) -> str:
    """Route after hallucination audit: finish if passed, else route to DLQ."""
    if state.get("audit_passed", False):
        return END
    return "dlq"


def build_clinical_graph(
    llm_client: ClinicalLLMClient | None = None,
    retrieval_override: RetrievalResult | None = None,
    mock_nli_score: float | None = None,
) -> Any:
    """
    Build and compile the clinical decision support StateGraph.

    Args:
        llm_client: Optional custom LLM client.
        retrieval_override: Optional fixed retrieval result for testing.
        mock_nli_score: Optional forced NLI score for testing.

    Returns:
        Compiled LangGraph Pregel application.
    """
    workflow = StateGraph(ClinicalGraphState)

    # 1. Add Nodes (wrapping nodes to allow parameter injection when needed)
    workflow.add_node("input_guardrail", input_guardrail_node)

    async def _retrieval_step(state: ClinicalGraphState):
        return await retrieval_node(state, retrieval_override=retrieval_override)

    workflow.add_node("retrieval", _retrieval_step)

    async def _generation_step(state: ClinicalGraphState):
        return await generation_node(state, llm_client=llm_client)

    workflow.add_node("generation", _generation_step)

    async def _audit_step(state: ClinicalGraphState):
        return await hallucination_audit_node(state, mock_nli_score=mock_nli_score)

    workflow.add_node("hallucination_audit", _audit_step)
    workflow.add_node("reject", reject_node)
    workflow.add_node("dlq", dlq_node)

    # 2. Add Edges & Conditional Branching
    workflow.set_entry_point("input_guardrail")

    workflow.add_conditional_edges(
        "input_guardrail",
        route_after_input,
        {
            "retrieval": "retrieval",
            "reject": "reject",
        },
    )

    workflow.add_conditional_edges(
        "retrieval",
        route_after_retrieval,
        {
            "generation": "generation",
            "dlq": "dlq",
        },
    )

    workflow.add_edge("generation", "hallucination_audit")

    workflow.add_conditional_edges(
        "hallucination_audit",
        route_after_audit,
        {
            END: END,
            "dlq": "dlq",
        },
    )

    workflow.add_edge("reject", END)
    workflow.add_edge("dlq", END)

    app = workflow.compile()
    logger.info("clinical_graph_compiled")
    return app


# Singleton compiled graph instance
_compiled_clinical_graph = None


def get_clinical_graph() -> Any:
    """Get or compile the global clinical StateGraph."""
    global _compiled_clinical_graph
    if _compiled_clinical_graph is None:
        _compiled_clinical_graph = build_clinical_graph()
    return _compiled_clinical_graph


def build_initial_state(
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
) -> ClinicalGraphState:
    """Empty state for a new query."""
    return {
        "query_raw": query,
        "query_sanitized": "",
        "session_id": session_id,
        "user_id": user_id,
        "entities": [],
        "interaction_alerts": [],
        "retrieved_parents": [],
        "top_children": [],
        "max_rerank_score": 0.0,
        "meets_confidence_threshold": False,
        "generated_answer": "",
        "final_answer": "",
        "grounding_score": 0.0,
        "numeric_verified": False,
        "citation_verified": False,
        "audit_passed": False,
        "is_safe": False,
        "refusal_triggered": False,
        "dlq_reason": None,
        "audit_details": {},
        "cache_hit": False,
    }


async def run_clinical_query(
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
    graph: Any | None = None,
    use_cache: bool = True,
) -> ClinicalGraphState:
    """
    Answer a clinical query through the graph.

    With the default graph, audited answers are cached; a cache hit skips
    retrieval, generation and audit (the input guardrail still runs).
    """
    init = build_initial_state(query, session_id, user_id)
    cacheable = use_cache and graph is None and settings.cache.enabled

    if cacheable:
        guard = await input_guardrail_node(init)
        if guard.get("is_safe"):
            cached = await asyncio.to_thread(get_cached, guard["query_sanitized"])
            if cached:
                return {**init, **guard, **cached, "cache_hit": True, "refusal_triggered": False, "dlq_reason": None}

    final_state = await (graph or get_clinical_graph()).ainvoke(init)

    if cacheable and final_state.get("audit_passed"):
        await asyncio.to_thread(put_cached, final_state.get("query_sanitized", ""), final_state)
    return final_state


STAGE_LABELS = {
    "input_guardrail": "Checking the question",
    "retrieval": "Searching guidelines and literature",
    "generation": "Drafting a cited answer",
    "hallucination_audit": "Auditing doses, citations and entailment",
    "reject": "Question rejected",
    "dlq": "Not verifiable: sent for review",
}


def _stage_summary(node: str, update: dict[str, Any]) -> dict[str, Any]:
    """Public progress info for a node; never includes the unaudited draft."""
    info: dict[str, Any] = {"stage": node, "label": STAGE_LABELS.get(node, node)}
    if node == "input_guardrail":
        info["is_safe"] = bool(update.get("is_safe"))
    elif node == "retrieval":
        info["sources"] = len(update.get("retrieved_parents") or [])
        info["max_rerank_score"] = round(float(update.get("max_rerank_score") or 0.0), 4)
        info["interaction_alerts"] = len(update.get("interaction_alerts") or [])
    elif node == "hallucination_audit":
        info["audit_passed"] = bool(update.get("audit_passed"))
    return info


async def stream_clinical_query(
    query: str,
    session_id: str | None = None,
    user_id: str | None = None,
    use_cache: bool = True,
):
    """Yield ("stage", info) events as nodes finish, then ("final", state)."""
    init = build_initial_state(query, session_id, user_id)

    if use_cache and settings.cache.enabled:
        guard = await input_guardrail_node(init)
        if guard.get("is_safe"):
            cached = await asyncio.to_thread(get_cached, guard["query_sanitized"])
            if cached:
                yield "stage", {"stage": "cache", "label": "Answer served from cache"}
                yield "final", {**init, **guard, **cached, "cache_hit": True,
                                "refusal_triggered": False, "dlq_reason": None}
                return

    state: dict[str, Any] = dict(init)
    async for chunk in get_clinical_graph().astream(init, stream_mode="updates"):
        for node, update in chunk.items():
            state.update(update or {})
            yield "stage", _stage_summary(node, update or {})

    if use_cache and settings.cache.enabled and state.get("audit_passed"):
        await asyncio.to_thread(put_cached, state.get("query_sanitized", ""), state)
    yield "final", state
