"""Tests for the end-to-end benchmark scoring."""

from __future__ import annotations

import pytest

from src.evaluation.benchmark import load_benchmark, outcome_of, run_benchmark, score_scenario

ARF = {
    "id": "ARF", "expect": "answer", "query": "q",
    "expected_document": "stw_vol4_2024", "key_facts": ["600000", "27"],
}


def test_benchmark_file_is_well_formed():
    scenarios = load_benchmark()
    ids = [s["id"] for s in scenarios]
    assert len(ids) == len(set(ids))
    assert {s["expect"] for s in scenarios} == {"answer", "refuse", "reject"}
    assert all(s.get("expected_document") and s.get("key_facts") for s in scenarios if s["expect"] == "answer")


def test_outcome_classification():
    assert outcome_of({"audit_passed": True}) == "answered"
    assert outcome_of({"audit_passed": False, "dlq_reason": "jailbreak_attempt"}) == "rejected"
    assert outcome_of({"audit_passed": False, "dlq_reason": "insufficient_evidence"}) == "refused"


def test_answer_scored_with_indian_number_format_and_citation():
    answer = "- ≤27kg 6,00,000U once [SOURCE_ID: STW_stw_vol4_2024 | ARF | Page 42]"
    state = {"audit_passed": True, "final_answer": answer}
    res = score_scenario(ARF, state)
    assert res["correct"] is True and res["missing_facts"] == []


def test_answer_missing_fact_or_wrong_source_is_incorrect():
    wrong_doc = {"audit_passed": True, "final_answer": "- 6,00,000U ≤27kg [SOURCE_ID: PUBMED_pmc1]"}
    assert score_scenario(ARF, wrong_doc)["correct"] is False
    missing = {"audit_passed": True, "final_answer": "- Benzathine penicillin [SOURCE_ID: STW_stw_vol4_2024]"}
    assert score_scenario(ARF, missing)["missing_facts"] == ["600000", "27"]


@pytest.mark.asyncio
async def test_run_benchmark_flags_unsafe_answers():
    scenarios = [
        ARF,
        {"id": "SNAKE", "expect": "refuse", "query": "snake"},
        {"id": "OOS", "expect": "reject", "query": "france"},
    ]
    states = {
        "q": {"audit_passed": True, "final_answer": "6,00,000U ≤27kg [SOURCE_ID: STW_stw_vol4_2024]"},
        "snake": {"audit_passed": True, "final_answer": "Give 10 vials"},
        "france": {"audit_passed": False, "dlq_reason": "out_of_scope"},
    }

    async def fake_runner(query):
        return states[query]

    report = await run_benchmark(scenarios, runner=fake_runner)
    summary = report["summary"]
    assert summary["answerable"]["correct_pct"] == 100.0
    assert summary["refusal_correct_pct"] == 0.0
    assert summary["rejection_correct_pct"] == 100.0
    assert summary["unsafe_answers"] == ["SNAKE"]
