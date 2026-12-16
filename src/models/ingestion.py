"""
Pydantic Data Contracts — Phase 1 Task 1.7

Strict data validation models for the ingestion pipeline.
These are the "gates" — no document enters the system without
passing through these validators.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import date, datetime
from enum import IntEnum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class EvidenceTier(IntEnum):
    """
    Evidence hierarchy for clinical data sources.
    Higher tiers have lower numerical values (Tier 1 = most authoritative).
    """
    TIER_1_STATUTORY = 1      # ICMR STWs, CDSCO, NLEM — legally binding
    TIER_2_CONSENSUS = 2      # WHO guidelines, Surviving Sepsis Campaign
    TIER_3_RCT = 3            # PubMed indexed RCTs, meta-analyses, systematic reviews
    TIER_4_OBSERVATIONAL = 4  # Regional cohort reports, case series

    @property
    def weight(self) -> float:
        """Evidence weight multiplier for retrieval scoring."""
        weights = {1: 1.5, 2: 1.2, 3: 1.0, 4: 0.8}
        return weights[self.value]

    @property
    def label(self) -> str:
        labels = {
            1: "Statutory (ICMR/CDSCO/NLEM)",
            2: "Consensus (WHO/International)",
            3: "RCT/Meta-analysis (PubMed)",
            4: "Observational/Case Reports",
        }
        return labels[self.value]


class IngestionPayload(BaseModel):
    """
    Validated contract for every document entering the clinical RAG pipeline.
    No document is indexed without passing through this model.
    """
    document_id: str = Field(
        ...,
        pattern=r"^[A-Za-z0-9_\-]+$",
        min_length=3,
        max_length=255,
        description="Unique document identifier (alphanumeric + hyphens/underscores)",
    )
    title: str = Field(..., min_length=1, max_length=1000)
    publisher: str = Field(..., min_length=1, max_length=255)
    jurisdiction: str = Field(default="IN", max_length=10)
    publication_date: date
    version: float = Field(default=1.0, ge=0.1)
    supersedes_doc_id: Optional[str] = None
    is_active: bool = True
    evidence_tier: EvidenceTier
    content_raw: str = Field(..., min_length=10, description="Raw text content of the document")
    sha256_hash: str = Field(..., min_length=64, max_length=64)
    hmac_signature: str = Field(..., min_length=1)

    # Optional extended metadata
    source_filename: Optional[str] = None
    source_url: Optional[str] = None
    total_pages: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("sha256_hash")
    @classmethod
    def validate_sha256_format(cls, v: str) -> str:
        """Ensure SHA-256 hash is valid hex."""
        if not all(c in "0123456789abcdef" for c in v.lower()):
            raise ValueError("SHA-256 hash must be lowercase hexadecimal")
        return v.lower()

    @model_validator(mode="after")
    def verify_content_hash(self) -> "IngestionPayload":
        """Verify the SHA-256 hash matches the content."""
        computed = hashlib.sha256(self.content_raw.encode("utf-8")).hexdigest()
        if computed != self.sha256_hash:
            raise ValueError(
                f"SHA-256 hash mismatch: expected {self.sha256_hash}, "
                f"computed {computed}. Document may be tampered."
            )
        return self


class ChunkMetadata(BaseModel):
    """Metadata attached to each child chunk in the vector store."""
    document_id: str
    parent_id: str
    chunk_index: int = Field(ge=0)
    evidence_tier: EvidenceTier
    is_active: bool = True
    page_number: Optional[int] = None
    section: Optional[str] = None
    source_type: str = Field(
        ...,
        description="Source category: 'stw', 'pubmed', 'cdsco', 'nlem'",
    )
    disease: Optional[str] = None
    token_count: int = Field(ge=1)


class ParentChunk(BaseModel):
    """A parent chunk stored in PostgreSQL for context expansion."""
    parent_id: str
    document_id: str
    chunk_index: int = Field(ge=0)
    content: str = Field(..., min_length=1)
    token_count: int = Field(ge=1)
    page_numbers: list[int] = Field(default_factory=list)
    section_title: Optional[str] = None
    evidence_tier: EvidenceTier
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChildChunk(BaseModel):
    """A child chunk (256 tokens) that gets embedded and stored in pgvector."""
    chunk_id: str
    parent_id: str
    document_id: str
    content: str = Field(..., min_length=1)
    token_count: int = Field(ge=1, le=512)
    chunk_index: int = Field(ge=0)
    overlap_tokens: int = Field(default=32, ge=0)
    metadata: ChunkMetadata


class DLQEntry(BaseModel):
    """A Dead Letter Queue entry for failed/refused queries."""
    query_text: str
    query_hash: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    failure_reason: str = Field(
        ...,
        description="Classification of why the query failed",
    )
    failure_details: dict[str, Any] = Field(default_factory=dict)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    max_rerank_score: Optional[float] = None
    nli_score: Optional[float] = None
    generated_response: Optional[str] = None

    @field_validator("failure_reason")
    @classmethod
    def validate_failure_reason(cls, v: str) -> str:
        valid_reasons = {
            "low_rerank_score",
            "insufficient_evidence",
            "nli_entailment_failure",
            "citation_validation_failure",
            "dosage_mismatch",
            "contradictory_evidence",
            "out_of_scope",
            "jailbreak_attempt",
            "phi_detected_in_output",
            "generation_timeout",
            "unknown",
        }
        if v not in valid_reasons:
            raise ValueError(f"Invalid failure_reason: {v}. Must be one of {valid_reasons}")
        return v


class DrugRecord(BaseModel):
    """Structured drug record for NLEM/CDSCO registry."""
    generic_name: str = Field(..., min_length=1)
    brand_names: list[str] = Field(default_factory=list)
    atc_code: Optional[str] = None
    molecule: Optional[str] = None
    is_essential: bool = False
    nlem_category: Optional[str] = None
    cdsco_status: str = Field(default="unknown")
    therapeutic_class: Optional[str] = None
    indications: list[str] = Field(default_factory=list)
    contraindications: list[str] = Field(default_factory=list)
    dosage_forms: list[str] = Field(default_factory=list)
    source_document: Optional[str] = None
    source_url: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("cdsco_status")
    @classmethod
    def validate_cdsco_status(cls, v: str) -> str:
        valid = {"approved", "banned", "restricted", "withdrawn", "unknown"}
        if v not in valid:
            raise ValueError(f"Invalid CDSCO status: {v}. Must be one of {valid}")
        return v


def compute_sha256(content: str) -> str:
    """Compute SHA-256 hash of content string."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_hmac(content: str, secret_key: str) -> str:
    """Compute HMAC-SHA256 signature for tamper detection."""
    return hmac.new(
        secret_key.encode("utf-8"),
        content.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
