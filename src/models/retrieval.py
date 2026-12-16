"""
Retrieval Data Contracts — Phase 3

Structured data models for candidate retrieval, hybrid fusion,
cross-encoder reranking, and parent context assembly.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field

from src.models.ingestion import EvidenceTier


class ScoredChunk(BaseModel):
    """A child chunk retrieved from the pgvector store with associated similarity scores."""
    chunk_id: str
    parent_id: str
    document_id: str
    content: str
    evidence_tier: EvidenceTier = EvidenceTier.TIER_3_RCT
    source_type: str = "guideline"
    page_number: Optional[int] = None
    section: Optional[str] = None
    disease: Optional[str] = None

    # Ranking & scoring signals
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_score: Optional[float] = None
    sparse_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    reranker_score: Optional[float] = None
    final_score: float = 0.0  # Weighted by evidence tier


class RetrievedParent(BaseModel):
    """An expanded parent chunk fetched from PostgreSQL for generation context."""
    parent_id: str
    document_id: str
    content: str
    token_count: int
    page_numbers: list[int] = Field(default_factory=list)
    section_title: Optional[str] = None
    evidence_tier: EvidenceTier
    citation_tag: str
    source_filename: Optional[str] = None
    sha256_hash: Optional[str] = None
    matched_children: list[ScoredChunk] = Field(default_factory=list)
    final_score: float = 0.0


class RetrievalResult(BaseModel):
    """Complete structured output from the hybrid retrieval pipeline."""
    query: str
    augmented_query: Optional[str] = None
    expanded_entities: list[dict[str, Any]] = Field(default_factory=list)
    parents: list[RetrievedParent] = Field(default_factory=list)
    top_children: list[ScoredChunk] = Field(default_factory=list)
    max_rerank_score: float = 0.0
    meets_confidence_threshold: bool = False
    latency_ms: float = 0.0
