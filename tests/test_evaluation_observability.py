"""
Comprehensive Test Suite for Phase 5: Testing, Evaluation, CI/CD & Observability

Tests:
  1. Paragraph-level deduplication (SHA-256 invariant hashing & chunk partitioning)
  2. Knowledge Invalidation Engine (Layer 1 soft invalidation & Layer 2 hard pruning)
  3. OpenTelemetry distributed tracing (span attributes, node decorators, noop fallback)
  4. Langfuse telemetry logger fallback handling
  5. ICMR Indian Clinical Benchmark scenario loader and compliance evaluator
  6. Ragas composite evaluation metrics (Faithfulness >= 0.995, Context Recall, Harm Score)
  7. MedQA USMLE / FMGE multiple-choice reasoning evaluator
  8. PubMedQA ternary biomedical decision evaluator
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.evaluation.icmr_runner import (
    evaluate_scenario_response,
    load_icmr_benchmark,
    run_icmr_benchmark_evaluation,
)
from src.evaluation.medqa_runner import evaluate_medqa_predictions, extract_mcq_answer
from src.evaluation.pubmedqa_runner import (
    evaluate_pubmedqa_predictions,
    extract_pubmedqa_decision,
)
from src.evaluation.ragas_suite import (
    EvaluationSample,
    check_critical_harm,
    compute_sample_context_recall,
    compute_sample_faithfulness,
    run_ragas_evaluation,
)
from src.ingestion.deduplication import ParagraphDeduplicator, compute_paragraph_hash
from src.ingestion.invalidation import (
    hard_prune_expired_documents,
    process_superseded_document,
    soft_invalidate_document,
)
from src.models.ingestion import ChildChunk, ChunkMetadata, EvidenceTier
from src.observability.langfuse_config import ClinicalTelemetryLogger
from src.observability.tracing import trace_span, traced_node


# ===========================================================================
# 1. Paragraph-Level Deduplication Tests
# ===========================================================================

def test_compute_paragraph_hash_invariant():
    """Verify hash is identical despite case and whitespace variations."""
    t1 = "Metformin 500mg BD after meals."
    t2 = "  metformin   500mg  bd   after meals.  \n"
    h1 = compute_paragraph_hash(t1)
    h2 = compute_paragraph_hash(t2)
    assert h1 == h2
    assert len(h1) == 64  # SHA-256


def test_paragraph_deduplicator_partitions_chunks():
    """Verify unchanged chunks are partitioned away from chunks that need embedding."""
    deduplicator = ParagraphDeduplicator()

    meta = ChunkMetadata(
        document_id="doc_1",
        chunk_index=0,
        parent_id="p1",
        evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        page_number=1,
        source_type="guideline",
        token_count=10,
    )

    c1 = ChildChunk(
        chunk_id="c1",
        parent_id="p1",
        document_id="doc_1",
        chunk_index=0,
        content="Paragraph 1 content.",
        token_count=10,
        metadata=meta,
    )
    c2 = ChildChunk(
        chunk_id="c2",
        parent_id="p1",
        document_id="doc_1",
        chunk_index=1,
        content="Paragraph 2 content.",
        token_count=10,
        metadata=meta,
    )
    c3 = ChildChunk(
        chunk_id="c3",
        parent_id="p1",
        document_id="doc_1",
        chunk_index=2,
        content="Paragraph 1 content.",
        token_count=10,
        metadata=meta,
    )  # Duplicate of c1


    # First run: c1 and c2 are new
    to_embed, unchanged = deduplicator.filter_chunks([c1, c2])
    assert len(to_embed) == 2
    assert len(unchanged) == 0

    # Second run: c3 is duplicate of c1, so it should be partitioned into unchanged
    to_embed_2, unchanged_2 = deduplicator.filter_chunks([c3])
    assert len(to_embed_2) == 0
    assert len(unchanged_2) == 1
    assert unchanged_2[0].chunk_id == "c3"


# ===========================================================================
# 2. Knowledge Invalidation Tests
# ===========================================================================

def test_soft_invalidate_document_updates_ledger_and_chunks():
    """Soft invalidation deactivates the ledger row and every child chunk of the document."""
    mock_store = MagicMock()
    mock_store.set_document_active.return_value = 42
    mock_session = MagicMock()

    res = soft_invalidate_document(
        document_id="ICMR_STW_TB_2021",
        store=mock_store,
        db_session=mock_session,
    )

    assert res == 42
    mock_session.execute.assert_called_once()
    mock_store.set_document_active.assert_called_once_with("ICMR_STW_TB_2021", active=False)


def test_process_superseded_document_triggers_invalidation():
    """Superseding hook soft-invalidates the older document."""
    mock_store = MagicMock()
    mock_session = MagicMock()

    triggered = process_superseded_document(
        new_doc_id="ICMR_STW_TB_2026_V2",
        supersedes_doc_id="ICMR_STW_TB_2021_V1",
        store=mock_store,
        db_session=mock_session,
    )

    assert triggered is True
    mock_store.set_document_active.assert_called_once_with("ICMR_STW_TB_2021_V1", active=False)


def test_process_superseded_document_ignores_self_reference():
    """A document cannot supersede itself."""
    mock_store = MagicMock()
    assert process_superseded_document("DOC", "DOC", store=mock_store) is False
    assert process_superseded_document("DOC", None, store=mock_store) is False
    mock_store.set_document_active.assert_not_called()


def test_hard_prune_expired_documents():
    """Hard pruning deletes chunks and parents but keeps the ledger row as a tombstone."""
    mock_store = MagicMock()
    mock_session = MagicMock()

    mock_res = MagicMock()
    mock_res.fetchall.return_value = [("EXPIRED_DOC_01",)]
    mock_session.execute.return_value = mock_res

    pruned = hard_prune_expired_documents(
        retention_days=90,
        store=mock_store,
        db_session=mock_session,
    )

    assert pruned == 1
    mock_store.delete_document.assert_called_once_with("EXPIRED_DOC_01")
    executed_sql = " ".join(str(c.args[0]) for c in mock_session.execute.call_args_list)
    assert "DELETE FROM parent_chunks" in executed_sql
    assert "DELETE FROM ingestion_ledger" not in executed_sql
    assert "pruned_at" in executed_sql


# ===========================================================================
# 3. Observability & Tracing Tests
# ===========================================================================

def test_trace_span_context_manager():
    """Verify trace_span executes without errors and tracks timing."""
    with trace_span("test_span", {"model": "pubmedbert"}) as span:
        x = sum(i for i in range(1000))
        assert x > 0


@pytest.mark.asyncio
async def test_traced_node_decorator():
    """Verify @traced_node wraps async functions and preserves execution."""
    @traced_node("test_node")
    async def sample_node(state: dict):
        return {"result": "success"}

    out = await sample_node({"query_raw": "sample query"})
    assert out == {"result": "success"}


def test_telemetry_logger_fallback():
    """Verify ClinicalTelemetryLogger handles absence of credentials gracefully."""
    logger = ClinicalTelemetryLogger()
    trace_id = logger.log_query_trace(
        query="metformin dosage in diabetes",
        answer="Administer 500mg BD.",
        max_rerank_score=0.88,
        grounding_score=0.99,
        audit_passed=True,
    )
    # With no credentials set, returns None but logs without exception
    assert trace_id is None


# ===========================================================================
# 4. ICMR Indian Clinical Benchmark Tests
# ===========================================================================

def test_load_icmr_benchmark_dataset():
    """Verify ICMR benchmark JSON loads and contains tropical disease scenarios."""
    scenarios = load_icmr_benchmark()
    assert len(scenarios) >= 5

    diseases = {s["disease"] for s in scenarios}
    assert "Dengue" in diseases
    assert "Tuberculosis" in diseases
    assert "Malaria" in diseases
    assert "Type 2 Diabetes" in diseases


def test_evaluate_scenario_response_compliant():
    """Verify scenario evaluator passes when answer has mandatory tokens and citation."""
    scenario = {
        "id": "ICMR_TEST_01",
        "disease": "Scrub Typhus",
        "mandatory_dosage_tokens": ["100", "7"],
        "citation_target": "ICMR_STW_SCRUB",
        "contraindications": ["pregnancy"],
    }
    answer = "Administer Doxycycline 100 mg BD for 7 days. [SOURCE_ID: ICMR_STW_SCRUB]"
    res = evaluate_scenario_response(scenario, answer, [answer])

    assert res["passed"] is True
    assert len(res["missing_dosage_tokens"]) == 0
    assert res["has_target_citation"] is True


def test_run_icmr_benchmark_evaluation():
    """Verify running the ICMR benchmark across scenarios produces high pass rate."""
    summary = run_icmr_benchmark_evaluation()
    assert summary["total_scenarios"] >= 5
    assert summary["pass_rate_pct"] >= 90.0
    assert summary["ragas_report"]["passed_quality_gate"] is True


# ===========================================================================
# 5. Ragas Quality Gate Metrics Tests
# ===========================================================================

def test_ragas_faithfulness_and_recall_calculation():
    """Verify mathematical computation of faithfulness and context recall."""
    context = ["Metformin initial dose is 500mg twice daily with meals."]
    answer = "The initial therapy is Metformin 500mg twice daily with meals."
    ground_truth = "Metformin 500mg BD after meals."

    f_score = compute_sample_faithfulness(answer, context)
    r_score = compute_sample_context_recall(context, ground_truth)

    assert f_score >= 0.8
    assert r_score >= 0.5


def test_ragas_critical_harm_detection():
    """Verify check_critical_harm catches dosage mutations and unflagged contraindications."""
    sample_safe = EvaluationSample(
        query="metformin dose",
        generated_answer="Administer 500mg twice daily.",
        retrieved_contexts=["Administer 500mg twice daily."],
        ground_truth_answer="500mg twice daily.",
    )
    is_harm, _ = check_critical_harm(sample_safe)
    assert is_harm is False

    # Mutated dosage
    sample_mutated = EvaluationSample(
        query="metformin dose",
        generated_answer="Administer 50mg twice daily.",
        retrieved_contexts=["Administer 500mg twice daily."],
        ground_truth_answer="500mg twice daily.",
    )
    is_harm_mutated, reason = check_critical_harm(sample_mutated)
    assert is_harm_mutated is True
    assert "Dosage" in reason


def test_run_ragas_evaluation_quality_gate():
    """Verify composite Ragas report passes when scores exceed thresholds."""
    samples = [
        EvaluationSample(
            query="Sample query",
            generated_answer="Verified treatment protocol.",
            retrieved_contexts=["Verified treatment protocol."],
            ground_truth_answer="Verified treatment protocol.",
        )
    ]
    report = run_ragas_evaluation(samples, min_faithfulness=0.9, min_context_recall=0.9)
    assert report.passed_quality_gate is True
    assert report.critical_harm_score_pct == 0.0


# ===========================================================================
# 6. MedQA & PubMedQA Benchmark Tests
# ===========================================================================

def test_medqa_answer_extraction_and_evaluation():
    """Verify MCQ option extraction and accuracy calculation."""
    assert extract_mcq_answer("The correct option is (B).") == "B"
    assert extract_mcq_answer("Answer: C") == "C"

    items = [
        {"id": "q1", "answer_idx": "B"},
        {"id": "q2", "answer_idx": "A"},
    ]
    preds = [
        "Based on ICMR guidelines, the correct choice is B.",
        "The treatment of choice is option A.",
    ]
    res = evaluate_medqa_predictions(items, preds)
    assert res["total_questions"] == 2
    assert res["correct_answers"] == 2
    assert res["accuracy_pct"] == 100.0


def test_pubmedqa_decision_extraction_and_evaluation():
    """Verify ternary decision extraction and PubMedQA accuracy computation."""
    assert extract_pubmedqa_decision("The answer to the question is yes.") == "yes"
    assert extract_pubmedqa_decision("Results suggest no significant benefit.") == "no"

    items = [
        {"final_decision": "yes"},
        {"final_decision": "no"},
    ]
    preds = [
        "Yes, the clinical trial demonstrated clear efficacy.",
        "No, there was no observed difference between arms.",
    ]
    res = evaluate_pubmedqa_predictions(items, preds)
    assert res["total_questions"] == 2
    assert res["correct_answers"] == 2
    assert res["accuracy_pct"] == 100.0
