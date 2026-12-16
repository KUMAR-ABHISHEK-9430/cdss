"""
Tests for Pydantic data contracts — validates that the ingestion models
enforce all invariants correctly.
"""

from __future__ import annotations

import hashlib
from datetime import date

import pytest

from src.models.ingestion import (
    ChunkMetadata,
    ChildChunk,
    DLQEntry,
    DrugRecord,
    EvidenceTier,
    IngestionPayload,
    ParentChunk,
    compute_hmac,
    compute_sha256,
)


class TestEvidenceTier:
    """Test the EvidenceTier enum and its properties."""

    def test_tier_values(self):
        assert EvidenceTier.TIER_1_STATUTORY == 1
        assert EvidenceTier.TIER_2_CONSENSUS == 2
        assert EvidenceTier.TIER_3_RCT == 3
        assert EvidenceTier.TIER_4_OBSERVATIONAL == 4

    def test_tier_weights(self):
        assert EvidenceTier.TIER_1_STATUTORY.weight == 1.5
        assert EvidenceTier.TIER_2_CONSENSUS.weight == 1.2
        assert EvidenceTier.TIER_3_RCT.weight == 1.0
        assert EvidenceTier.TIER_4_OBSERVATIONAL.weight == 0.8

    def test_tier_labels(self):
        assert "Statutory" in EvidenceTier.TIER_1_STATUTORY.label
        assert "Consensus" in EvidenceTier.TIER_2_CONSENSUS.label


class TestIngestionPayload:
    """Test the IngestionPayload validator."""

    def _make_payload(self, content: str = "This is test clinical content for validation purposes.") -> dict:
        sha = compute_sha256(content)
        hmac_sig = compute_hmac(content, "test_secret")
        return {
            "document_id": "ICMR-STW-TB-001",
            "title": "Standard Treatment Workflow — Tuberculosis",
            "publisher": "ICMR",
            "publication_date": "2019-01-01",
            "version": 1.0,
            "evidence_tier": 1,
            "content_raw": content,
            "sha256_hash": sha,
            "hmac_signature": hmac_sig,
        }

    def test_valid_payload(self):
        data = self._make_payload()
        payload = IngestionPayload(**data)
        assert payload.document_id == "ICMR-STW-TB-001"
        assert payload.evidence_tier == EvidenceTier.TIER_1_STATUTORY
        assert payload.is_active is True
        assert payload.jurisdiction == "IN"

    def test_hash_mismatch_raises(self):
        data = self._make_payload()
        data["sha256_hash"] = "a" * 64  # Wrong hash
        with pytest.raises(ValueError, match="SHA-256 hash mismatch"):
            IngestionPayload(**data)

    def test_invalid_document_id(self):
        data = self._make_payload()
        data["document_id"] = "has spaces!"
        with pytest.raises(ValueError):
            IngestionPayload(**data)

    def test_invalid_evidence_tier(self):
        data = self._make_payload()
        data["evidence_tier"] = 5  # Invalid
        with pytest.raises(ValueError):
            IngestionPayload(**data)


class TestDLQEntry:
    """Test DLQ entry validation."""

    def test_valid_dlq_entry(self):
        entry = DLQEntry(
            query_text="What is the first-line treatment for MDR-TB?",
            query_hash=compute_sha256("What is the first-line treatment for MDR-TB?"),
            failure_reason="low_rerank_score",
            max_rerank_score=0.42,
        )
        assert entry.failure_reason == "low_rerank_score"

    def test_invalid_failure_reason(self):
        with pytest.raises(ValueError, match="Invalid failure_reason"):
            DLQEntry(
                query_text="test",
                query_hash="abc",
                failure_reason="made_up_reason",
            )


class TestDrugRecord:
    """Test drug record validation."""

    def test_valid_drug(self):
        drug = DrugRecord(
            generic_name="Isoniazid",
            atc_code="J04AC01",
            is_essential=True,
            nlem_category="Anti-tuberculosis",
            cdsco_status="approved",
            indications=["Tuberculosis"],
        )
        assert drug.is_essential is True

    def test_invalid_cdsco_status(self):
        with pytest.raises(ValueError, match="Invalid CDSCO status"):
            DrugRecord(
                generic_name="TestDrug",
                cdsco_status="not_a_real_status",
            )


class TestCryptoFunctions:
    """Test SHA-256 and HMAC computation."""

    def test_sha256_deterministic(self):
        content = "test content"
        h1 = compute_sha256(content)
        h2 = compute_sha256(content)
        assert h1 == h2
        assert len(h1) == 64

    def test_hmac_deterministic(self):
        content = "test content"
        h1 = compute_hmac(content, "secret")
        h2 = compute_hmac(content, "secret")
        assert h1 == h2

    def test_hmac_different_keys(self):
        content = "test content"
        h1 = compute_hmac(content, "key1")
        h2 = compute_hmac(content, "key2")
        assert h1 != h2
