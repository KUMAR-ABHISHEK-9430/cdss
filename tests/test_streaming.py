"""Tests for the server-sent-events endpoint and stage streaming."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.graph import clinical_graph
from src.graph.clinical_graph import _stage_summary, build_clinical_graph, stream_clinical_query
from src.llm.client import ClinicalLLMClient
from src.models.ingestion import EvidenceTier
from src.models.retrieval import RetrievalResult, RetrievedParent

DRAFT = "Metformin 500mg BD after meals. [SOURCE_ID: STW_doc_stw_diab | Management | Page 3]"


def _graph(nli: float):
    parent = RetrievedParent(
        parent_id="p", document_id="doc_stw_diab", token_count=10, page_numbers=[3],
        content="Metformin initial dose is 500mg BD after meals for type 2 diabetes.",
        section_title="Management", evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        citation_tag="[SOURCE_ID: STW_doc_stw_diab | Management | Page 3]",
    )
    retrieval = RetrievalResult(query="q", parents=[parent], max_rerank_score=0.9, meets_confidence_threshold=True)
    llm = ClinicalLLMClient(mock_generator=lambda prompt, system: DRAFT)
    return build_clinical_graph(llm_client=llm, retrieval_override=retrieval, mock_nli_score=nli)


async def _collect(graph, monkeypatch):
    monkeypatch.setattr(clinical_graph, "get_clinical_graph", lambda: graph)
    return [e async for e in stream_clinical_query("What is the metformin dose in diabetes?", use_cache=False)]


@pytest.mark.asyncio
async def test_stream_emits_stages_in_order_then_final(monkeypatch):
    events = await _collect(_graph(0.99), monkeypatch)
    stages = [p["stage"] for kind, p in events if kind == "stage"]
    assert stages == ["input_guardrail", "retrieval", "generation", "hallucination_audit"]
    kind, final = events[-1]
    assert kind == "final" and final["audit_passed"] is True and DRAFT in final["final_answer"]


@pytest.mark.asyncio
async def test_unaudited_draft_never_appears_in_stage_events(monkeypatch):
    events = await _collect(_graph(0.10), monkeypatch)  # audit fails -> DLQ
    stage_text = json.dumps([p for kind, p in events if kind == "stage"])
    assert "Metformin" not in stage_text
    final = events[-1][1]
    assert final["audit_passed"] is False and "Metformin" not in final["final_answer"]


def test_stage_summary_only_exposes_public_fields():
    info = _stage_summary("generation", {"generated_answer": "secret draft"})
    assert "secret" not in json.dumps(info)


def test_stream_endpoint_formats_sse():
    async def fake_stream(query, session_id=None, user_id=None):
        yield "stage", {"stage": "retrieval", "label": "Searching", "sources": 2}
        yield "final", {"final_answer": "- answer [SOURCE_ID: X]", "is_safe": True, "audit_passed": True}

    with patch("src.api.routes.stream_clinical_query", fake_stream):
        resp = TestClient(app).post("/api/v1/query/stream", json={"query": "dengue fluids?"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    blocks = [b for b in resp.text.strip().split("\n\n") if b]
    assert blocks[0].startswith("event: stage")
    assert blocks[-1].startswith("event: result")
    result = json.loads(blocks[-1].split("data: ", 1)[1])
    assert result["answer"] == "- answer [SOURCE_ID: X]" and result["citations"] == ["X"]
