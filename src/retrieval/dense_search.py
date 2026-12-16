"""Dense retrieval: PubMedBERT query embedding + pgvector HNSW search."""

from __future__ import annotations

from typing import Any, Optional

import structlog

from src.config import settings
from src.infra.vector_store import ChunkRow, PgVectorStore, get_vector_store
from src.ingestion.embedder import EmbeddingService, get_embedding_service
from src.models.ingestion import EvidenceTier
from src.models.retrieval import ScoredChunk

logger = structlog.get_logger(__name__)


def chunk_row_to_scored(row: ChunkRow) -> ScoredChunk:
    """Convert a store row to a ScoredChunk."""
    try:
        tier = EvidenceTier(int(row.evidence_tier))
    except (ValueError, TypeError):
        tier = EvidenceTier.TIER_3_RCT
    return ScoredChunk(
        chunk_id=row.chunk_id,
        parent_id=row.parent_id,
        document_id=row.document_id,
        content=row.content,
        evidence_tier=tier,
        source_type=row.source_type or "guideline",
        page_number=row.page_number,
        section=row.section,
        disease=row.disease,
    )


def dense_search(
    query: str,
    top_k: int = 50,
    store: Optional[PgVectorStore] = None,
    embedder: Optional[EmbeddingService] = None,
    filters: Optional[dict[str, Any]] = None,
) -> list[ScoredChunk]:
    """Return child chunks ranked by cosine similarity to the query."""
    if not query.strip():
        return []

    store = store or get_vector_store()

    should_unload = False
    if embedder is None:
        embedder = get_embedding_service()
        should_unload = settings.ingestion.sequential_model_loading

    try:
        query_vector = embedder.embed_texts([query])[0]
    finally:
        if should_unload and embedder.is_loaded:
            embedder.unload()

    rows = store.dense_search(query_vector, top_k=top_k, filters=filters)

    scored: list[ScoredChunk] = []
    for rank, row in enumerate(rows, start=1):
        chunk = chunk_row_to_scored(row)
        chunk.dense_score = row.score
        chunk.dense_rank = rank
        scored.append(chunk)

    logger.info(
        "dense_search_completed",
        query=query[:60],
        retrieved=len(scored),
        top_score=scored[0].dense_score if scored else 0.0,
    )
    return scored
