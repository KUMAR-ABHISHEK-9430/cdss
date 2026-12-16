"""Sparse retrieval: PostgreSQL full-text search (exact drug names, doses, acronyms)."""

from __future__ import annotations

from typing import Any, Optional

import structlog

from src.infra.vector_store import PgVectorStore, build_lexical_query, get_vector_store
from src.models.retrieval import ScoredChunk
from src.retrieval.dense_search import chunk_row_to_scored

logger = structlog.get_logger(__name__)

__all__ = ["build_lexical_query", "sparse_search"]


def sparse_search(
    query: str,
    top_k: int = 50,
    store: Optional[PgVectorStore] = None,
    filters: Optional[dict[str, Any]] = None,
) -> list[ScoredChunk]:
    """Return child chunks ranked by full-text relevance."""
    if not query.strip() or not build_lexical_query(query):
        logger.debug("sparse_query_empty", query=query)
        return []

    store = store or get_vector_store()
    rows = store.sparse_search(query, top_k=top_k, filters=filters)

    scored: list[ScoredChunk] = []
    for rank, row in enumerate(rows, start=1):
        chunk = chunk_row_to_scored(row)
        chunk.sparse_score = row.score
        chunk.sparse_rank = rank
        scored.append(chunk)

    logger.info(
        "sparse_search_completed",
        query=query[:60],
        retrieved=len(scored),
        top_score=scored[0].sparse_score if scored else 0.0,
    )
    return scored
