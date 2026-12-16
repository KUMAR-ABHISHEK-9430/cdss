"""
Phase 2 — Ingestion Pipeline Tests

Tests for:
  - Document converter (PubMed XML parsing)
  - PHI scrubber (Indian patterns + eponym protection)
  - Cryptographic signing
  - Chunking engine (PubMed + STW strategies)
  - Embedding service (mock-based, no real model download)
  - Pipeline integration

Note: Tests that require heavy models (Docling, PubMedBERT) use mocks
to avoid downloading GBs of model weights in CI.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.ingestion.document_converter import ProcessedDocument
from src.models.ingestion import EvidenceTier

# ============================================================================
# Document Converter Tests (PubMed XML — no heavy models)
# ============================================================================

class TestPubmedXmlParser:
    """Test PubMed JATS XML parsing."""

    def _create_sample_xml(self, tmp_path) -> str:
        xml_content = """<?xml version="1.0" encoding="UTF-8"?>
        <article>
            <front>
                <article-meta>
                    <article-title>Metformin in Type 2 Diabetes Management</article-title>
                    <abstract>
                        <p>This study evaluates metformin efficacy in Indian T2DM patients.</p>
                    </abstract>
                </article-meta>
            </front>
            <body>
                <sec>
                    <title>Introduction</title>
                    <p>Type 2 diabetes mellitus is a major health burden in India.</p>
                    <p>Metformin remains the first-line therapy per ICMR guidelines.</p>
                </sec>
                <sec>
                    <title>Methods</title>
                    <p>We conducted a retrospective study of 500 patients across 3 centers.</p>
                </sec>
                <sec>
                    <title>Results</title>
                    <p>HbA1c reduction was 1.2% over 6 months (p&lt;0.001).</p>
                </sec>
            </body>
        </article>"""

        xml_file = tmp_path / "test_pubmed.xml"
        xml_file.write_text(xml_content, encoding="utf-8")
        return str(xml_file)

    def test_parse_pubmed_xml(self, tmp_path):
        from src.ingestion.document_converter import convert_pubmed_xml

        xml_path = self._create_sample_xml(tmp_path)
        doc = convert_pubmed_xml(xml_path)

        assert doc.format_type == "xml"
        assert "Metformin" in doc.full_text
        assert "Introduction" in doc.full_text
        assert "Methods" in doc.full_text
        assert "Results" in doc.full_text
        assert doc.metadata["title"] == "Metformin in Type 2 Diabetes Management"

    def test_parse_pubmed_xml_sections(self, tmp_path):
        from src.ingestion.document_converter import convert_pubmed_xml

        xml_path = self._create_sample_xml(tmp_path)
        doc = convert_pubmed_xml(xml_path)

        # Should contain markdown headers for sections
        assert "## Introduction" in doc.full_text
        assert "## Methods" in doc.full_text
        assert "## Results" in doc.full_text

    def test_parse_pubmed_xml_file_not_found(self):
        from src.ingestion.document_converter import convert_pubmed_xml

        with pytest.raises(FileNotFoundError):
            convert_pubmed_xml("/nonexistent/file.xml")


class TestStwConverter:
    """Test STW (Standard Treatment Workflow) JSON and Markdown parsing."""

    def test_parse_stw_json(self, tmp_path):
        import json

        from src.ingestion.document_converter import convert_stw_json

        sample_data = [
            {
                "page_number": 1,
                "metadata": {
                    "title": "STW Hypertension",
                    "disease": ["Hypertension"],
                    "section": "Diagnosis",
                },
                "content": {
                    "text": "Blood pressure >= 140/90 mmHg confirms diagnosis.",
                    "workflow_description": "Initial screening at Primary Health Centre.",
                    "has_table": False,
                },
            },
            {
                "page_number": 2,
                "metadata": {
                    "title": "STW Hypertension",
                    "disease": ["Hypertension"],
                    "section": "Treatment",
                },
                "content": {
                    "text": "Amlodipine 5mg OD is first line.",
                    "has_table": True,
                },
            },
        ]

        json_file = tmp_path / "test_stw.json"
        json_file.write_text(json.dumps(sample_data), encoding="utf-8")

        doc = convert_stw_json(json_file)
        assert doc.format_type == "stw_json"
        assert doc.total_pages == 2
        assert len(doc.pages) == 2
        assert "Hypertension" in doc.full_text
        assert "Amlodipine" in doc.pages[1].text
        assert "Workflow Description" in doc.pages[0].text
        assert len(doc.tables) == 1

    def test_parse_stw_json_file_not_found(self):
        from src.ingestion.document_converter import convert_stw_json

        with pytest.raises(FileNotFoundError):
            convert_stw_json("/nonexistent/file.json")

    def test_parse_stw_markdown(self, tmp_path):
        from src.ingestion.document_converter import convert_stw_markdown

        md_content = "# STW Page 1\n\nClinical guidelines for asthma.\n\n# STW Page 2\n\nSalbutamol inhaler."
        md_file = tmp_path / "test_stw.md"
        md_file.write_text(md_content, encoding="utf-8")

        doc = convert_stw_markdown(md_file)
        assert doc.format_type == "stw_md"
        assert doc.total_pages == 2
        assert len(doc.pages) == 2
        assert "asthma" in doc.pages[0].text
        assert "Salbutamol" in doc.pages[1].text


# ============================================================================
# PHI Scrubber Tests
# ============================================================================

@pytest.fixture(scope="module")
def phi_engines():
    """Load Presidio once per module (spaCy model load is slow)."""
    from src.safety.phi_scrubber import initialize_indian_clinical_anonymizer

    return initialize_indian_clinical_anonymizer()


class TestPhiScrubber:
    """Test Indian PHI detection and anonymization."""

    @pytest.fixture
    def scrubber(self, phi_engines):
        return phi_engines

    def test_aadhaar_detection(self, scrubber):
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        text = "Patient Aadhaar number is 2345 6789 0123."
        scrubbed, detections = scrub_phi_safely(text, analyzer, anonymizer)

        assert "2345 6789 0123" not in scrubbed
        aadhaar_detections = [d for d in detections if d["entity_type"] == "IN_AADHAAR"]
        assert len(aadhaar_detections) >= 1

    def test_pan_detection(self, scrubber):
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        text = "Patient PAN card: ABCDE1234F"
        scrubbed, detections = scrub_phi_safely(text, analyzer, anonymizer)

        assert "ABCDE1234F" not in scrubbed
        pan_detections = [d for d in detections if d["entity_type"] == "IN_PAN"]
        assert len(pan_detections) >= 1

    def test_abha_detection(self, scrubber):
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        text = "ABHA health id: 91-1234-5678-9012"
        scrubbed, detections = scrub_phi_safely(text, analyzer, anonymizer)

        assert "91-1234-5678-9012" not in scrubbed

    def test_medical_eponym_preserved(self, scrubber):
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        text = "Patient diagnosed with Parkinson's disease and Alzheimer's dementia."
        scrubbed, detections = scrub_phi_safely(text, analyzer, anonymizer)

        # Medical eponyms should NOT be scrubbed
        assert "Parkinson" in scrubbed
        assert "Alzheimer" in scrubbed

    def test_uhid_detection(self, scrubber):
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        text = "Hospital UHID-MH2024001234 for patient record."
        scrubbed, detections = scrub_phi_safely(text, analyzer, anonymizer)

        uhid_detections = [d for d in detections if d["entity_type"] == "IN_UHID"]
        assert len(uhid_detections) >= 1

    def test_empty_text(self, scrubber):
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        scrubbed, detections = scrub_phi_safely("", analyzer, anonymizer)
        assert scrubbed == ""
        assert detections == []

    def test_clean_clinical_text(self, scrubber):
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        text = "Metformin 500mg BD is recommended for Type 2 Diabetes as per ICMR guidelines."
        scrubbed, detections = scrub_phi_safely(text, analyzer, anonymizer)

        # Clean clinical text should pass through unchanged
        assert "Metformin" in scrubbed
        assert "ICMR" in scrubbed

    def test_published_profile_preserves_literature_text(self, scrubber):
        """Published sources keep disease names, databases and durations; identifiers still go."""
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        text = (
            "Coronavirus disease 2019 (COVID-19) affected surgery. Embase and Web of Science were searched "
            "until March 2023. Give doxycycline 100 mg twice daily for 7 days. Contact 9876543210."
        )
        scrubbed, _ = scrub_phi_safely(text, analyzer, anonymizer, profile="published")

        assert "Coronavirus disease 2019" in scrubbed
        assert "Web of Science" in scrubbed
        assert "for 7 days" in scrubbed
        assert "March 2023" in scrubbed
        assert "9876543210" not in scrubbed

    def test_query_profile_keeps_age_and_duration(self, scrubber):
        """Clinician queries keep ages/durations (clinically meaningful) but lose names."""
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber

        text = "Rahul Sharma, a 5 year old boy with fever for 3 days: what is the paracetamol dose?"
        scrubbed, _ = scrub_phi_safely(text, analyzer, anonymizer, profile="query")

        assert "Rahul Sharma" not in scrubbed
        assert "5 year old" in scrubbed
        assert "3 days" in scrubbed

    def test_unknown_profile_rejected(self, scrubber):
        from src.safety.phi_scrubber import scrub_phi_safely
        analyzer, anonymizer = scrubber
        with pytest.raises(ValueError):
            scrub_phi_safely("text", analyzer, anonymizer, profile="nope")


# ============================================================================
# Crypto Signing Tests
# ============================================================================

class TestCryptoSigning:
    """Test cryptographic signing functions."""

    def test_sha256_deterministic(self):
        from src.ingestion.crypto_signing import compute_sha256

        content = "Test clinical document content"
        hash1 = compute_sha256(content)
        hash2 = compute_sha256(content)

        assert hash1 == hash2
        assert len(hash1) == 64
        assert all(c in "0123456789abcdef" for c in hash1)

    def test_sha256_different_content(self):
        from src.ingestion.crypto_signing import compute_sha256

        hash1 = compute_sha256("content A")
        hash2 = compute_sha256("content B")
        assert hash1 != hash2

    def test_hmac_signature(self):
        from src.ingestion.crypto_signing import compute_hmac_signature

        content = "Test document"
        sig = compute_hmac_signature(content, secret_key="test_key")

        assert len(sig) == 64
        assert all(c in "0123456789abcdef" for c in sig)

    def test_hmac_verification(self):
        from src.ingestion.crypto_signing import (
            compute_hmac_signature,
            verify_hmac_signature,
        )

        content = "Test document"
        key = "test_key"
        sig = compute_hmac_signature(content, secret_key=key)

        assert verify_hmac_signature(content, sig, secret_key=key) is True
        assert verify_hmac_signature("tampered", sig, secret_key=key) is False
        assert verify_hmac_signature(content, sig, secret_key="wrong_key") is False

    def test_sign_document(self):
        from src.ingestion.crypto_signing import sign_document

        result = sign_document("Test content", secret_key="key")
        assert "sha256_hash" in result
        assert "hmac_signature" in result
        assert len(result["sha256_hash"]) == 64
        assert len(result["hmac_signature"]) == 64


# ============================================================================
# Chunking Tests
# ============================================================================

class TestChunker:
    """Test hierarchical chunking strategies."""

    def _make_processed_doc(self, full_text: str, pages=None) -> ProcessedDocument:
        from src.ingestion.document_converter import PageContent, ProcessedDocument

        if pages is None:
            pages = [PageContent(page_number=1, text=full_text)]

        return ProcessedDocument(
            source_path="/test/doc.pdf",
            full_text=full_text,
            pages=pages,
            tables=[],
            total_pages=len(pages),
            format_type="xml",
        )

    def test_pubmed_chunking_sections(self):
        from src.ingestion.chunker import chunk_pubmed

        text = """# Metformin Study
## Abstract
This is the abstract of the study about metformin efficacy.

## Methods
We conducted a retrospective cohort study across multiple centers
in India with 500 patients over 12 months of follow-up period.

## Results
The primary endpoint showed significant improvement in HbA1c levels
with a mean reduction of 1.2 percentage points from baseline values.
"""
        doc = self._make_processed_doc(text)
        parents, children = chunk_pubmed(
            doc, "test-doc-001", EvidenceTier.TIER_3_RCT
        )

        assert len(parents) >= 2  # At least Abstract + Methods/Results
        assert len(children) >= len(parents)  # At least one child per parent

        # Check parent-child linkage
        for child in children:
            parent_ids = [p.parent_id for p in parents]
            assert child.parent_id in parent_ids

    def test_stw_chunking_pages(self):
        from src.ingestion.chunker import chunk_stw
        from src.ingestion.document_converter import PageContent

        pages = [
            PageContent(page_number=1, text="Page 1: Treatment guidelines for diabetes."),
            PageContent(page_number=2, text="Page 2: Dosage recommendations for metformin."),
            PageContent(page_number=3, text="Page 3: Monitoring parameters and follow-up."),
        ]
        doc = self._make_processed_doc("full text", pages=pages)

        parents, children = chunk_stw(
            doc, "stw-001", EvidenceTier.TIER_1_STATUTORY
        )

        assert len(parents) == 3  # One per page
        assert len(children) == 3  # Page = chunk for small pages

    def test_stw_empty_pages_skipped(self):
        from src.ingestion.chunker import chunk_stw
        from src.ingestion.document_converter import PageContent

        pages = [
            PageContent(page_number=1, text="Content"),
            PageContent(page_number=2, text=""),  # Empty page
            PageContent(page_number=3, text="More content"),
        ]
        doc = self._make_processed_doc("full text", pages=pages)

        parents, children = chunk_stw(
            doc, "stw-002", EvidenceTier.TIER_1_STATUTORY
        )

        assert len(parents) == 2  # Empty page skipped

    def test_chunk_document_auto_select(self):
        from src.ingestion.chunker import chunk_document

        doc = self._make_processed_doc("## Section\nContent here.")

        # PubMed source type should use pubmed strategy
        parents, children = chunk_document(
            doc, "doc-001", EvidenceTier.TIER_3_RCT, source_type="pubmed"
        )
        assert len(parents) >= 1

    def test_sliding_window_split(self):
        from src.ingestion.chunker import _sliding_window_split

        # Create text with 100 words
        text = " ".join([f"word{i}" for i in range(100)])
        chunks = _sliding_window_split(text, chunk_size=30, overlap=10)

        assert len(chunks) >= 3
        # Each chunk should have at most 30 words
        for chunk in chunks:
            assert len(chunk.split()) <= 30

    def test_child_chunk_metadata(self):
        from src.ingestion.chunker import chunk_pubmed

        text = "## Methods\n" + " ".join(["word"] * 50)
        doc = self._make_processed_doc(text)

        parents, children = chunk_pubmed(
            doc, "doc-meta", EvidenceTier.TIER_2_CONSENSUS,
            source_type="pubmed", disease="diabetes",
        )

        assert len(children) >= 1
        meta = children[0].metadata
        assert meta.document_id == "doc-meta"
        assert meta.evidence_tier == EvidenceTier.TIER_2_CONSENSUS
        assert meta.source_type == "pubmed"
        assert meta.disease == "diabetes"


# ============================================================================
# Memory Utils Tests
# ============================================================================

class TestMemoryUtils:
    """Test memory management utilities."""

    def test_free_memory_no_crash(self):
        from src.ingestion.memory_utils import free_memory
        # Should not raise even without GPU
        free_memory()

    def test_model_scope_lifecycle(self):
        from src.ingestion.memory_utils import model_scope

        load_called = False

        def mock_load():
            nonlocal load_called
            load_called = True
            return {"model": "fake"}

        with model_scope(mock_load) as model:
            assert model == {"model": "fake"}
            assert load_called

        # After exiting, model reference should be cleaned up


# ============================================================================
# Embedding Service Tests (Mocked — no real model download)
# ============================================================================

class TestEmbeddingService:
    """Test embedding service with mocked model."""

    def test_embed_chunks_builds_store_rows(self):
        """embed_chunks pairs each chunk with its vector and flattens metadata for the store."""
        from src.ingestion.embedder import EmbeddingService
        from src.models.ingestion import ChildChunk, ChunkMetadata, EvidenceTier

        service = EmbeddingService()
        service._model = MagicMock()
        service._model.encode.return_value = MagicMock(tolist=lambda: [[0.1] * 768, [0.2] * 768])

        chunks = [
            ChildChunk(
                chunk_id=f"c{i}", parent_id="p0", document_id="doc", content=f"text {i}",
                token_count=2, chunk_index=i,
                metadata=ChunkMetadata(
                    document_id="doc", parent_id="p0", chunk_index=i,
                    evidence_tier=EvidenceTier.TIER_1_STATUTORY, source_type="stw", token_count=2,
                ),
            )
            for i in range(2)
        ]
        rows = service.embed_chunks(chunks)

        assert [r["chunk_id"] for r in rows] == ["c0", "c1"]
        assert len(rows[0]["dense_vector"]) == 768
        assert rows[0]["metadata"]["evidence_tier"] == 1
        assert rows[1]["metadata"]["parent_id"] == "p0"

    def test_upsert_chunks_delegates_to_store(self):
        """upsert_chunks hands rows to the vector store and returns its count."""
        from src.ingestion.embedder import upsert_chunks

        store = MagicMock()
        store.upsert_chunks.return_value = 3
        assert upsert_chunks([{"chunk_id": "a"}] * 3, store=store) == 3
        store.upsert_chunks.assert_called_once()


# ============================================================================
# Integration test (mocked external services)
# ============================================================================

class TestIngestionConfig:
    """Test that config changes are correctly applied."""

    def test_pubmedbert_embedding_model(self):
        from src.config import settings

        assert "pubmedbert" in settings.models.embedding_model.lower()

    def test_vector_dim_768(self):
        from src.config import settings

        assert settings.vectors.dense_vector_dim == 768

    def test_ingestion_settings_defaults(self):
        from src.config import settings

        assert settings.ingestion.ocr_enabled is True
        assert settings.ingestion.sequential_model_loading is True
        assert settings.ingestion.embedding_batch_size == 32
