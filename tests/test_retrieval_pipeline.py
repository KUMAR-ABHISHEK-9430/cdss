"""
Comprehensive Test Suite for Hybrid Search & Reranking Engine — Phase 3

Tests:
  - Dense vector retrieval against a mocked pgvector store
  - Sparse full-text (tsquery) retrieval and lexical query construction
  - Reciprocal Rank Fusion (RRF k=60) arithmetic and deduplication
  - Cross-Encoder Reranker with sigmoid calibration and memory lifecycle
  - Evidence hierarchy weighting (Tier 1 statutory preference) and threshold cutoff
  - Parent chunk expansion and citation tag formatting
  - Knowledge graph brand-to-generic query augmentation
  - End-to-end RetrievalPipeline orchestrator
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config import settings
from src.infra.vector_store import ChunkRow, build_lexical_query, to_pgvector_literal
from src.models.ingestion import EvidenceTier, ParentChunk
from src.models.retrieval import RetrievalResult, RetrievedParent, ScoredChunk
from src.retrieval.dense_search import dense_search
from src.retrieval.evidence_scoring import (
    EVIDENCE_TIER_WEIGHTS,
    get_tier_weight,
    score_evidence_tiers,
)
from src.retrieval.kg_expander import _extract_candidate_terms, expand_query
from src.retrieval.parent_fetcher import (
    fetch_and_assemble_parents,
    format_citation_tag,
)
from src.retrieval.pipeline import RetrievalPipeline, retrieve
from src.retrieval.reranker import (
    CrossEncoderRerankerService,
    _sigmoid,
    rerank_candidates,
)
from src.retrieval.rrf_fusion import fuse_dense_and_sparse
from src.retrieval.sparse_search import sparse_search


# ===========================================================================
# 1. Dense Search Tests
# ===========================================================================

def test_dense_search_empty_query():
    """Empty queries should return an empty list immediately without hitting Qdrant."""
    result = dense_search("")
    assert result == []
    result_spaces = dense_search("   ")
    assert result_spaces == []


def _row(chunk_id, parent_id, document_id, content, tier=1, source="stw", page=None, section=None, disease=None, score=0.5):
    return ChunkRow(
        chunk_id=chunk_id, parent_id=parent_id, document_id=document_id, content=content,
        evidence_tier=tier, source_type=source, page_number=page, section=section,
        disease=disease, score=score,
    )


def test_dense_search_with_mock_store():
    """dense_search embeds the query, asks the store for neighbours and maps rows to ScoredChunks."""
    mock_store = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.embed_texts.return_value = [[0.1] * 768]
    mock_embedder.is_loaded = True
    mock_store.dense_search.return_value = [
        _row("chunk_001", "parent_001", "doc_stw_01",
             "ICMR Standard Treatment Workflow for Type 2 Diabetes Mellitus.",
             tier=1, page=2, section="Management", disease="Diabetes", score=0.88)
    ]

    results = dense_search(
        query="metformin dosage in type 2 diabetes",
        top_k=10,
        store=mock_store,
        embedder=mock_embedder,
    )

    assert len(results) == 1
    chunk = results[0]
    assert chunk.chunk_id == "chunk_001"
    assert chunk.parent_id == "parent_001"
    assert chunk.dense_score == 0.88
    assert chunk.dense_rank == 1
    assert chunk.evidence_tier == EvidenceTier.TIER_1_STATUTORY
    assert chunk.source_type == "stw"
    mock_store.dense_search.assert_called_once_with([0.1] * 768, top_k=10, filters=None)


def test_pgvector_literal_format():
    """Vectors are serialized in pgvector's '[x,y,...]' text format."""
    literal = to_pgvector_literal([0.5, -1, 0.25])
    assert literal.startswith("[") and literal.endswith("]")
    assert [float(x) for x in literal[1:-1].split(",")] == [0.5, -1.0, 0.25]


# ===========================================================================
# 2. Sparse Search Tests
# ===========================================================================

def test_build_lexical_query_ors_informative_terms():
    """Stopwords are dropped, terms are OR-ed and hyphenated words become phrases."""
    q = build_lexical_query("What is the first-line dose of metformin for diabetes?")
    assert "(first <-> line)" in q
    assert "metformin" in q and "diabetes" in q
    assert " | " in q
    for stop in ("what", "the", "for"):
        assert stop not in q.split(" | ")


def test_build_lexical_query_rejects_special_characters():
    """Only safe tsquery tokens survive (no operators injected from user text)."""
    q = build_lexical_query("dengue & !shock | (NS1) <script>")
    assert "&" not in q and "!" not in q and "<script>" not in q
    assert "dengue" in q and "ns1" in q


def test_sparse_search_empty_query():
    """Empty or stopword-only queries return an empty list without touching the store."""
    mock_store = MagicMock()
    assert sparse_search("", store=mock_store) == []
    assert sparse_search("what is the", store=mock_store) == []
    mock_store.sparse_search.assert_not_called()


def test_sparse_search_with_mock_store():
    """sparse_search maps full-text rows to ScoredChunks with sparse rank and score."""
    mock_store = MagicMock()
    mock_store.sparse_search.return_value = [
        _row("chunk_002", "parent_002", "doc_cdsco_01", "Paracetamol 500mg - 1000mg every 4-6 hours.",
             tier=1, source="cdsco", page=5, section="Dosage", score=3.45)
    ]

    results = sparse_search(query="paracetamol dosage", top_k=5, store=mock_store)

    assert len(results) == 1
    chunk = results[0]
    assert chunk.chunk_id == "chunk_002"
    assert chunk.sparse_score == 3.45
    assert chunk.sparse_rank == 1
    assert chunk.evidence_tier == EvidenceTier.TIER_1_STATUTORY
    mock_store.sparse_search.assert_called_once_with("paracetamol dosage", top_k=5, filters=None)


# ===========================================================================
# 3. Reciprocal Rank Fusion (RRF) Tests
# ===========================================================================

def test_rrf_fusion_calculation_and_deduplication():
    """
    Verify RRF formula: RRF(d) = sum(1 / (k + rank_m(d))).
    A document appearing at rank 1 in both dense and sparse must outrank
    a document appearing at rank 1 in only one list.
    """
    chunk_a = ScoredChunk(
        chunk_id="chunk_A",
        parent_id="pA",
        document_id="doc1",
        content="Passage A",
        dense_score=0.9,
    )
    chunk_b = ScoredChunk(
        chunk_id="chunk_B",
        parent_id="pB",
        document_id="doc2",
        content="Passage B",
        dense_score=0.8,
    )
    chunk_c = ScoredChunk(
        chunk_id="chunk_C",
        parent_id="pC",
        document_id="doc3",
        content="Passage C",
        sparse_score=4.0,
    )

    # Dense ranking: [A, B] -> A rank 1, B rank 2
    dense_list = [chunk_a, chunk_b]
    # Sparse ranking: [A, C] -> A rank 1, C rank 2
    sparse_list = [
        ScoredChunk(chunk_id="chunk_A", parent_id="pA", document_id="doc1", content="Passage A", sparse_score=5.0),
        chunk_c,
    ]

    fused = fuse_dense_and_sparse(dense_list, sparse_list, k=60, top_n=10)

    # chunk_A appeared in both dense (rank 1) and sparse (rank 1)
    # RRF(A) = 1/(60+1) + 1/(60+1) = 2/61 ≈ 0.032787
    # RRF(B) = 1/(60+2) = 1/62 ≈ 0.016129
    # RRF(C) = 1/(60+2) = 1/62 ≈ 0.016129
    assert len(fused) == 3
    assert fused[0].chunk_id == "chunk_A"
    assert pytest.approx(fused[0].rrf_score, rel=1e-4) == (1.0 / 61.0 + 1.0 / 61.0)
    assert fused[0].dense_rank == 1
    assert fused[0].sparse_rank == 1
    assert fused[0].dense_score == 0.9
    assert fused[0].sparse_score == 5.0

    # Ensure deduplication: only 3 unique items
    ids = [c.chunk_id for c in fused]
    assert len(set(ids)) == 3


def test_rrf_truncation():
    """Verify top_n truncates candidate list properly."""
    dense = [
        ScoredChunk(chunk_id=f"c_{i}", parent_id=f"p_{i}", document_id="d", content=f"Text {i}")
        for i in range(20)
    ]
    fused = fuse_dense_and_sparse(dense, [], top_n=5)
    assert len(fused) == 5


# ===========================================================================
# 4. Cross-Encoder Reranker Tests
# ===========================================================================

def test_sigmoid_calibration():
    """Verify sigmoid handles 0, positive, negative, and extreme logits properly."""
    assert pytest.approx(_sigmoid(0.0), abs=1e-5) == 0.5
    assert _sigmoid(10.0) > 0.999
    assert _sigmoid(-10.0) < 0.001
    assert _sigmoid(1000.0) == 1.0
    assert _sigmoid(-1000.0) == 0.0


def test_cross_encoder_rerank_with_mock():
    """Verify reranker scores query-passage pairs, sorts candidates, and calibrates logits."""
    service = CrossEncoderRerankerService(model_name="test-model")
    mock_model = MagicMock()
    # Return raw logits [-1.5, 2.5]
    mock_model.predict.return_value = [-1.5, 2.5]
    service._model = mock_model

    c1 = ScoredChunk(chunk_id="c1", parent_id="p1", document_id="d1", content="Text 1", rrf_score=0.03)
    c2 = ScoredChunk(chunk_id="c2", parent_id="p2", document_id="d2", content="Text 2", rrf_score=0.02)

    reranked = service.rerank("treatment protocol", [c1, c2])

    assert len(reranked) == 2
    # c2 had logit 2.5 -> sigmoid(2.5) ≈ 0.924, should be first
    assert reranked[0].chunk_id == "c2"
    assert pytest.approx(reranked[0].reranker_score, abs=1e-3) == _sigmoid(2.5)
    # c1 had logit -1.5 -> sigmoid(-1.5) ≈ 0.182, should be second
    assert reranked[1].chunk_id == "c1"
    assert pytest.approx(reranked[1].reranker_score, abs=1e-3) == _sigmoid(-1.5)


def test_reranker_lifecycle_and_unload():
    """Verify model can be unloaded and memory cleaned up."""
    service = CrossEncoderRerankerService(model_name="test-model")
    service._model = MagicMock()
    assert service.is_loaded is True

    service.unload()
    assert service.is_loaded is False
    assert service._model is None


# ===========================================================================
# 5. Evidence Tier Scoring & Clinical Hierarchy Tests
# ===========================================================================

def test_evidence_tier_multipliers():
    """Verify tier weights strictly match statutory hierarchy."""
    assert EVIDENCE_TIER_WEIGHTS[EvidenceTier.TIER_1_STATUTORY] == 1.5
    assert EVIDENCE_TIER_WEIGHTS[EvidenceTier.TIER_2_CONSENSUS] == 1.2
    assert EVIDENCE_TIER_WEIGHTS[EvidenceTier.TIER_3_RCT] == 1.0
    assert EVIDENCE_TIER_WEIGHTS[EvidenceTier.TIER_4_OBSERVATIONAL] == 0.8


def test_evidence_hierarchy_boosts_tier_1_over_tier_4():
    """
    CRITICAL CLINICAL REQUIREMENT:
    An ICMR Tier 1 guideline chunk with slightly lower raw reranker score (0.70)
    MUST outrank an observational Tier 4 study with higher raw reranker score (0.85).

    Calculation:
      Tier 1: 0.70 * 1.5 = 1.05
      Tier 4: 0.85 * 0.8 = 0.68
    """
    icmr_chunk = ScoredChunk(
        chunk_id="icmr_chunk",
        parent_id="p1",
        document_id="icmr_stw_01",
        content="Official ICMR recommendation.",
        evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        reranker_score=0.70,
    )
    obs_chunk = ScoredChunk(
        chunk_id="obs_chunk",
        parent_id="p2",
        document_id="pubmed_obs_01",
        content="Regional observational cohort report.",
        evidence_tier=EvidenceTier.TIER_4_OBSERVATIONAL,
        reranker_score=0.85,
    )

    top_chunks, meets_thresh, max_score = score_evidence_tiers(
        candidates=[obs_chunk, icmr_chunk],
        top_k=2,
        threshold=0.65,
    )

    assert len(top_chunks) == 2
    # ICMR chunk should be #1 despite lower raw rerank score
    assert top_chunks[0].chunk_id == "icmr_chunk"
    assert pytest.approx(top_chunks[0].final_score, abs=1e-4) == 0.70 * 1.5  # 1.05
    assert top_chunks[1].chunk_id == "obs_chunk"
    assert pytest.approx(top_chunks[1].final_score, abs=1e-4) == 0.85 * 0.8  # 0.68

    assert meets_thresh is True
    assert max_score == 0.85


def test_clinical_confidence_threshold_evaluation():
    """Verify that if all candidates have rerank scores below 0.65, meets_threshold is False."""
    low_chunk = ScoredChunk(
        chunk_id="low_chunk",
        parent_id="p1",
        document_id="d1",
        content="Irrelevant text.",
        evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        reranker_score=0.45,
    )

    top_chunks, meets_thresh, max_score = score_evidence_tiers(
        candidates=[low_chunk],
        top_k=5,
        threshold=0.65,
    )

    assert meets_thresh is False
    assert max_score == 0.45


# ===========================================================================
# 6. Parent Chunk Fetcher & Citation Assembly Tests
# ===========================================================================

def test_format_citation_tag():
    """Verify citation formatting produces compliant provenance tags."""
    # Single page
    tag1 = format_citation_tag(
        source_type="stw",
        document_id="doc_12345678_abcdef",
        section_title="First Line Management",
        page_numbers=[3],
    )
    assert tag1 == "[SOURCE_ID: STW_doc_12345678_abcdef | First Line Management | Page 3]"

    # Multi page
    tag2 = format_citation_tag(
        source_type="pubmed",
        document_id="pmid_99887766",
        section_title="Methods and Dosage",
        page_numbers=[12, 13, 14],
    )
    assert tag2 == "[SOURCE_ID: PUBMED_pmid_99887766 | Methods and Dosage | Pages 12-14]"


def test_format_citation_tag_distinguishes_documents_with_shared_prefix():
    """Documents sharing an 8-character prefix must still get distinct citation IDs."""
    a = format_citation_tag(source_type="pubmed", document_id="pmc12040049")
    b = format_citation_tag(source_type="pubmed", document_id="pmc12054470")
    assert a != b


def test_fetch_and_assemble_parents_deduplication():
    """
    Verify multiple child chunks pointing to the same parent are grouped
    under a single RetrievedParent, preventing LLM context duplication.
    """
    child_1 = ScoredChunk(
        chunk_id="c1",
        parent_id="p_diabetes",
        document_id="doc_stw_diab",
        content="Metformin initial 500mg.",
        evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        final_score=1.2,
        source_type="stw",
    )
    child_2 = ScoredChunk(
        chunk_id="c2",
        parent_id="p_diabetes",
        document_id="doc_stw_diab",
        content="Titrate to 1000mg BD after 2 weeks.",
        evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        final_score=1.4,
        source_type="stw",
    )
    child_3 = ScoredChunk(
        chunk_id="c3",
        parent_id="p_hypertension",
        document_id="doc_stw_htn",
        content="Amlodipine 5mg once daily.",
        evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        final_score=0.9,
        source_type="stw",
    )

    parent_map = {
        "p_diabetes": ParentChunk(
            parent_id="p_diabetes",
            document_id="doc_stw_diab",
            chunk_index=0,
            content="Complete STW Chapter on Type 2 Diabetes Management...",
            token_count=450,
            page_numbers=[2, 3],
            section_title="Pharmacotherapy",
            evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        ),
        "p_hypertension": ParentChunk(
            parent_id="p_hypertension",
            document_id="doc_stw_htn",
            chunk_index=0,
            content="Complete STW Chapter on Hypertension...",
            token_count=380,
            page_numbers=[1],
            section_title="First Line Drugs",
            evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        ),
    }

    parents = fetch_and_assemble_parents(
        top_children=[child_2, child_1, child_3],
        parent_map_override=parent_map,
    )

    # 3 children must collapse into 2 distinct parents
    assert len(parents) == 2

    # Top parent is p_diabetes with max child final_score = 1.4
    diab_parent = parents[0]
    assert diab_parent.parent_id == "p_diabetes"
    assert diab_parent.final_score == 1.4
    assert len(diab_parent.matched_children) == 2
    assert "Complete STW Chapter on Type 2 Diabetes" in diab_parent.content
    assert "STW" in diab_parent.citation_tag
    assert "Page" in diab_parent.citation_tag


# ===========================================================================
# 7. Knowledge Graph Query Expansion Tests
# ===========================================================================

def test_extract_candidate_terms():
    """Verify clinical term extraction filters stopwords and extracts 1, 2, 3-grams."""
    terms = _extract_candidate_terms("what is the dosage of dolo 650 for adult fever")
    assert "dolo" in terms
    assert "650" in terms
    assert "fever" in terms
    assert "dolo 650" in terms
    assert "what" not in terms


def test_expand_query_with_mock_db():
    """
    Verify KG expander queries drug_registry and conditions,
    resolving brand 'dolo' to generic 'Paracetamol'.
    """
    mock_session = MagicMock()

    # First execute call: drug_registry query
    # Second execute call: conditions query
    mock_drug_row = {
        "id": "uuid-1",
        "generic_name": "Paracetamol",
        "brand_names": ["Dolo 650", "Calpol"],
        "molecule": "Acetaminophen",
        "therapeutic_class": "Analgesic",
    }
    mock_cond_row = {
        "id": "uuid-2",
        "name": "Pyrexia",
        "synonyms": ["Fever", "High temperature"],
        "icd10_code": "R50.9",
    }

    def mock_execute_side_effect(statement, params):
        res = MagicMock()
        term = params.get("term", "")
        if "drug_registry" in str(statement):
            if "dolo" in term or "650" in term:
                res.mappings().fetchall.return_value = [mock_drug_row]
            else:
                res.mappings().fetchall.return_value = []
        elif "conditions" in str(statement):
            if "fever" in term:
                res.mappings().fetchall.return_value = [mock_cond_row]
            else:
                res.mappings().fetchall.return_value = []
        else:
            res.mappings().fetchall.return_value = []
        return res

    mock_session.execute.side_effect = mock_execute_side_effect

    augmented, entities = expand_query("dolo 650 in fever", db_session=mock_session)

    assert "Paracetamol" in augmented
    assert len(entities) >= 1
    drug_entities = [e for e in entities if e["entity_type"] == "drug"]
    assert len(drug_entities) >= 1
    assert drug_entities[0]["generic_name"] == "Paracetamol"


def test_expand_query_graceful_on_db_error():
    """If DB query fails, expand_query should gracefully return original query."""
    mock_session = MagicMock()
    mock_session.execute.side_effect = RuntimeError("Postgres connection failure")

    augmented, entities = expand_query("aspirin in stroke", db_session=mock_session)
    assert augmented == "aspirin in stroke"
    assert entities == []


# ===========================================================================
# 8. End-to-End Retrieval Pipeline Tests
# ===========================================================================

def test_retrieval_pipeline_end_to_end():
    """Verify complete end-to-end pipeline execution with mocks."""
    mock_store = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.embed_texts.return_value = [[0.1] * 768]
    mock_embedder.is_loaded = False

    row = _row("chunk_diab_1", "parent_diab_1", "doc_stw_diab",
               "Metformin 500mg BD after meals is standard first line.",
               tier=1, page=4, section="Management", disease="Diabetes", score=0.85)
    mock_store.dense_search.return_value = [row]
    mock_store.sparse_search.return_value = [row]

    # Reranker mock
    mock_reranker = MagicMock()
    mock_reranker.is_loaded = False
    mock_reranker.rerank.return_value = [
        ScoredChunk(
            chunk_id="chunk_diab_1",
            parent_id="parent_diab_1",
            document_id="doc_stw_diab",
            content="Metformin 500mg BD after meals is standard first line.",
            evidence_tier=EvidenceTier.TIER_1_STATUTORY,
            source_type="stw",
            page_number=4,
            section="Management",
            disease="Diabetes",
            reranker_score=0.82,
            final_score=0.82 * 1.5,
        )
    ]

    parent_map = {
        "parent_diab_1": ParentChunk(
            parent_id="parent_diab_1",
            document_id="doc_stw_diab",
            chunk_index=0,
            content="Full ICMR Standard Treatment Workflow for Type 2 Diabetes Mellitus...",
            token_count=520,
            page_numbers=[4],
            section_title="Pharmacotherapy",
            evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        )
    }

    pipeline = RetrievalPipeline(
        store=mock_store,
        embedder=mock_embedder,
        reranker=mock_reranker,
    )

    result = pipeline.run(
        query="metformin first line dose in diabetes",
        top_k=5,
        expand_kg=False,  # Bypass KG for fast unit test
        parent_map_override=parent_map,
    )

    assert isinstance(result, RetrievalResult)
    assert result.query == "metformin first line dose in diabetes"
    assert len(result.parents) == 1
    assert result.parents[0].parent_id == "parent_diab_1"
    assert result.parents[0].evidence_tier == EvidenceTier.TIER_1_STATUTORY
    assert result.meets_confidence_threshold is True
    assert result.max_rerank_score >= 0.65
    assert result.latency_ms >= 0.0


def test_retrieval_models_serialization():
    """Verify Pydantic models serialize and deserialize without loss."""
    chunk = ScoredChunk(
        chunk_id="c_01",
        parent_id="p_01",
        document_id="doc_01",
        content="Test content",
        evidence_tier=EvidenceTier.TIER_1_STATUTORY,
        dense_score=0.9,
        dense_rank=1,
        final_score=1.35,
    )
    data = chunk.model_dump()
    reconstructed = ScoredChunk.model_validate(data)
    assert reconstructed.chunk_id == "c_01"
    assert reconstructed.evidence_tier == EvidenceTier.TIER_1_STATUTORY
    assert reconstructed.final_score == 1.35
