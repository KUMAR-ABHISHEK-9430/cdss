"""
Reciprocal Rank Fusion (RRF) — Phase 3 Task 3.4

Fuses dense and sparse retrieval candidate lists into a single deduplicated,
re-ranked candidate set without requiring score normalization.

Formula:
    RRF(d) = sum(1 / (k + rank_m(d))) for m in {dense, sparse}
"""

from __future__ import annotations

from typing import Optional

import structlog

from src.config import settings
from src.models.retrieval import ScoredChunk

logger = structlog.get_logger(__name__)


def fuse_dense_and_sparse(
    dense_candidates: list[ScoredChunk],
    sparse_candidates: list[ScoredChunk],
    k: Optional[int] = None,
    top_n: Optional[int] = None,
) -> list[ScoredChunk]:
    """
    Fuse dense and sparse candidate rankings using Reciprocal Rank Fusion.

    Args:
        dense_candidates: Ranked list from dense vector search.
        sparse_candidates: Ranked list from sparse vector search.
        k: Smoothing constant (default from settings.retrieval.rrf_k, typically 60).
        top_n: Number of candidates to retain after fusion (default settings.retrieval.rerank_top_n).

    Returns:
        List of ScoredChunk objects sorted descending by rrf_score, truncated to top_n.
    """
    rrf_k = k if k is not None else settings.retrieval.rrf_k
    limit = top_n if top_n is not None else settings.retrieval.rerank_top_n

    # Map chunk_id -> ScoredChunk accumulator
    chunk_map: dict[str, ScoredChunk] = {}
    rrf_scores: dict[str, float] = {}

    # Process dense candidates
    for rank, chunk in enumerate(dense_candidates, start=1):
        cid = chunk.chunk_id
        chunk.dense_rank = rank
        chunk_map[cid] = chunk
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    # Process sparse candidates
    for rank, chunk in enumerate(sparse_candidates, start=1):
        cid = chunk.chunk_id
        if cid in chunk_map:
            # Merge sparse signals into existing dense chunk
            existing = chunk_map[cid]
            existing.sparse_score = chunk.sparse_score
            existing.sparse_rank = rank
        else:
            chunk.sparse_rank = rank
            chunk_map[cid] = chunk

        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    # Attach computed RRF scores
    for cid, score in rrf_scores.items():
        chunk_map[cid].rrf_score = score

    # Sort descending by rrf_score; tie-break by dense_score (if present) then chunk_id
    sorted_chunks = sorted(
        chunk_map.values(),
        key=lambda c: (
            c.rrf_score or 0.0,
            c.dense_score or 0.0,
            c.chunk_id,
        ),
        reverse=True,
    )

    fused = sorted_chunks[:limit]

    logger.info(
        "rrf_fusion_completed",
        dense_in=len(dense_candidates),
        sparse_in=len(sparse_candidates),
        total_unique=len(chunk_map),
        selected_top_n=len(fused),
        top_rrf_score=fused[0].rrf_score if fused else 0.0,
    )

    return fused
