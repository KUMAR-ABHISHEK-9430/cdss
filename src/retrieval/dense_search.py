"""
Dense Retrieval Module — Phase 3 Task 3.2

Encodes clinical queries using PubMedBERT (768-dim) and retrieves
top candidates from the 'clinical_chunks' Qdrant collection using
cosine vector similarity search on the named "dense" vector.
"""

from __future__ import annotations

from typing import Optional

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

from src.config import settings
from src.infra.qdrant_setup import COLLECTION_NAME, get_qdrant_client
from src.ingestion.embedder import EmbeddingService
from src.models.ingestion import EvidenceTier
from src.models.retrieval import ScoredChunk

logger = structlog.get_logger(__name__)


def dense_search(
    query: str,
    top_k: int = 50,
    client: Optional[QdrantClient] = None,
    embedder: Optional[EmbeddingService] = None,
    query_filter: Optional[rest.Filter] = None,
) -> list[ScoredChunk]:
    """
    Perform dense vector search against Qdrant collection 'clinical_chunks'.

    Args:
        query: Clinical query text.
        top_k: Number of candidates to retrieve.
        client: Optional QdrantClient instance (defaults to get_qdrant_client()).
        embedder: Optional EmbeddingService instance.
        query_filter: Optional Qdrant payload filter.

    Returns:
        List of ScoredChunk objects ranked by dense similarity score.
    """
    if not query.strip():
        return []

    if client is None:
        client = get_qdrant_client()

    # Encode query using PubMedBERT
    should_unload_embedder = False
    if embedder is None:
        embedder = EmbeddingService()
        should_unload_embedder = settings.ingestion.sequential_model_loading

    try:
        query_vectors = embedder.embed_texts([query])
        query_vector = query_vectors[0]
    finally:
        if should_unload_embedder and embedder.is_loaded:
            embedder.unload()

    # Query Qdrant collection on named 'dense' vector
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        using="dense",
        limit=top_k,
        query_filter=query_filter,
    )

    scored_chunks: list[ScoredChunk] = []
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        evidence_tier_raw = payload.get("evidence_tier", 3)
        try:
            tier = EvidenceTier(int(evidence_tier_raw))
        except (ValueError, TypeError):
            tier = EvidenceTier.TIER_3_RCT

        scored_chunks.append(
            ScoredChunk(
                chunk_id=str(point.id),
                parent_id=payload.get("parent_id", ""),
                document_id=payload.get("document_id", ""),
                content=payload.get("content", ""),
                evidence_tier=tier,
                source_type=payload.get("source_type", "guideline"),
                page_number=payload.get("page_number"),
                section=payload.get("section"),
                disease=payload.get("disease"),
                dense_score=float(point.score),
                dense_rank=rank,
            )
        )

    logger.info(
        "dense_search_completed",
        query=query[:60],
        retrieved=len(scored_chunks),
        top_score=scored_chunks[0].dense_score if scored_chunks else 0.0,
    )

    return scored_chunks
