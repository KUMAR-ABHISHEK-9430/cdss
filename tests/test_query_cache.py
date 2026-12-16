"""Tests for the audited-answer cache."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.graph import clinical_graph
from src.infra import query_cache
from src.models.ingestion import EvidenceTier
from src.models.retrieval import RetrievedParent


def _parent() -> RetrievedParent:
    return RetrievedParent(
        parent_id="p1", document_id="stw_vol4_2024", content="IVIG 2g/kg", token_count=3,
        evidence_tier=EvidenceTier.TIER_1_STATUTORY, citation_tag="[SOURCE_ID: STW_stw_vol4_2024]",
    )


def test_cache_key_normalizes_whitespace_case_and_punctuation():
    a = query_cache.cache_key("What is the  first-line treatment for Kawasaki disease?")
    b = query_cache.cache_key("what is the first-line treatment for kawasaki disease")
    assert a == b and len(a) == 64


def test_cache_key_changes_with_model_config(monkeypatch):
    before = query_cache.cache_key("q")
    monkeypatch.setattr(query_cache.settings.models, "reranker_model", "other/reranker")
    assert query_cache.cache_key("q") != before


def test_serialize_round_trip_restores_parents():
    state = {"final_answer": "- IVIG [SOURCE_ID: STW_stw_vol4_2024]", "audit_passed": True,
             "retrieved_parents": [_parent()], "interaction_alerts": []}
    restored = query_cache._deserialize(query_cache._serialize(state))
    assert restored["final_answer"] == state["final_answer"]
    assert isinstance(restored["retrieved_parents"][0], RetrievedParent)
    assert restored["retrieved_parents"][0].evidence_tier == EvidenceTier.TIER_1_STATUTORY


def test_refusals_are_never_cached(monkeypatch):
    monkeypatch.setattr(query_cache.settings.cache, "enabled", True)
    session_factory = MagicMock()
    monkeypatch.setattr(query_cache, "get_db_session", session_factory)
    assert query_cache.put_cached("q", {"audit_passed": False}) is False
    session_factory.assert_not_called()


def test_cache_read_errors_are_misses(monkeypatch):
    monkeypatch.setattr(query_cache.settings.cache, "enabled", True)
    monkeypatch.setattr(query_cache, "get_db_session", MagicMock(side_effect=RuntimeError("db down")))
    assert query_cache.get_cached("q") is None


@pytest.mark.asyncio
async def test_cache_hit_skips_the_graph(monkeypatch):
    monkeypatch.setattr(clinical_graph.settings.cache, "enabled", True)
    monkeypatch.setattr(clinical_graph, "input_guardrail_node",
                        AsyncMock(return_value={"is_safe": True, "query_sanitized": "kawasaki treatment"}))
    monkeypatch.setattr(clinical_graph, "get_cached", lambda q: {"final_answer": "cached", "audit_passed": True})
    graph = MagicMock()
    monkeypatch.setattr(clinical_graph, "get_clinical_graph", lambda: graph)

    state = await clinical_graph.run_clinical_query("Kawasaki treatment?")
    assert state["cache_hit"] is True and state["final_answer"] == "cached"
    graph.ainvoke.assert_not_called()


@pytest.mark.asyncio
async def test_released_answer_is_stored_on_miss(monkeypatch):
    monkeypatch.setattr(clinical_graph.settings.cache, "enabled", True)
    monkeypatch.setattr(clinical_graph, "input_guardrail_node",
                        AsyncMock(return_value={"is_safe": True, "query_sanitized": "q"}))
    monkeypatch.setattr(clinical_graph, "get_cached", lambda q: None)
    stored = {}
    monkeypatch.setattr(clinical_graph, "put_cached", lambda q, s: stored.update(q=q, s=s))
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"audit_passed": True, "query_sanitized": "q", "final_answer": "a"})
    monkeypatch.setattr(clinical_graph, "get_clinical_graph", lambda: graph)

    state = await clinical_graph.run_clinical_query("q")
    assert state["final_answer"] == "a" and stored["q"] == "q"
