"""
Sparse Retrieval Module — Phase 3 Task 3.3

Computes BM25/term-frequency sparse vectors for clinical queries
and retrieves candidates from the 'clinical_chunks' Qdrant collection
using exact token matching on the named "sparse" vector.
"""

from __future__ import annotations

from typing import Optional

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

from src.config import settings
from src.infra.qdrant_setup import COLLECTION_NAME, get_qdrant_client
from src.ingestion.embedder import _compute_sparse_vector
from src.models.ingestion import EvidenceTier
from src.models.retrieval import ScoredChunk

logger = structlog.get_logger(__name__)

# Cached tokenizer vocabulary to avoid reloading on every query
_CACHED_VOCAB: Optional[dict[str, int]] = None


def get_tokenizer_vocab() -> dict[str, int]:
    """Get or lazily load the tokenizer vocabulary for sparse indexing."""
    global _CACHED_VOCAB
    if _CACHED_VOCAB is not None:
        return _CACHED_VOCAB

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(settings.models.embedding_model)
        _CACHED_VOCAB = tokenizer.get_vocab()
        logger.info("tokenizer_vocab_loaded", vocab_size=len(_CACHED_VOCAB))
    except Exception as e:
        logger.warning("tokenizer_vocab_load_failed", error=str(e))
        _CACHED_VOCAB = {}

    return _CACHED_VOCAB


def build_query_sparse_vector(
    query: str,
    vocab: Optional[dict[str, int]] = None,
) -> tuple[list[int], list[float]]:
    """
    Compute sparse vector indices and values for a query string.

    Args:
        query: Query string.
        vocab: Optional vocabulary dictionary mapping token string to int ID.

    Returns:
        (indices, values) tuple for Qdrant SparseVector.
    """
    if vocab is None:
        vocab = get_tokenizer_vocab()

    sparse_dict = _compute_sparse_vector(query)
    if not sparse_dict or not vocab:
        return [], []

    indices: list[int] = []
    values: list[float] = []

    for token, weight in sparse_dict.items():
        if token in vocab:
            indices.append(vocab[token])
            values.append(float(weight))

    return indices, values


def sparse_search(
    query: str,
    top_k: int = 50,
    client: Optional[QdrantClient] = None,
    vocab: Optional[dict[str, int]] = None,
    query_filter: Optional[rest.Filter] = None,
) -> list[ScoredChunk]:
    """
    Perform sparse vector search against Qdrant collection 'clinical_chunks'.

    Args:
        query: Clinical query text.
        top_k: Number of candidates to retrieve.
        client: Optional QdrantClient instance (defaults to get_qdrant_client()).
        vocab: Optional tokenizer vocabulary mapping.
        query_filter: Optional Qdrant payload filter.

    Returns:
        List of ScoredChunk objects ranked by sparse matching score.
    """
    if not query.strip():
        return []

    indices, values = build_query_sparse_vector(query, vocab)
    if not indices:
        logger.debug("sparse_query_empty_or_no_vocab_match", query=query)
        return []

    if client is None:
        client = get_qdrant_client()

    sparse_vector = rest.SparseVector(indices=indices, values=values)

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=sparse_vector,
        using="sparse",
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
                sparse_score=float(point.score),
                sparse_rank=rank,
            )
        )

    logger.info(
        "sparse_search_completed",
        query=query[:60],
        retrieved=len(scored_chunks),
        top_score=scored_chunks[0].sparse_score if scored_chunks else 0.0,
    )

    return scored_chunks
