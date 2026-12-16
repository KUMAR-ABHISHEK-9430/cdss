"""
Cross-Encoder Reranker — Phase 3 Task 3.5

Jointly encodes query-passage pairs using a cross-encoder model
(BAAI/bge-reranker-large or configurable) to compute deep attention-based
relevance scores.

Memory Strategy:
  - Lazy model initialization on first rerank call
  - Explicit unload() to free VRAM/RAM between pipeline steps
  - Batching to prevent OOM
"""

from __future__ import annotations

import math
from typing import Optional

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory, resolve_device
from src.models.retrieval import ScoredChunk

logger = structlog.get_logger(__name__)


def _sigmoid(val: float) -> float:
    """Logistic sigmoid to map logits to calibrated probabilities in [0, 1]."""
    try:
        return 1.0 / (1.0 + math.exp(-val))
    except OverflowError:
        return 0.0 if val < 0 else 1.0


class CrossEncoderRerankerService:
    """
    Manages the lifecycle of the CrossEncoder reranking model.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.models.reranker_model
        self._model = None

    def _load_model(self) -> None:
        """Lazy-load the CrossEncoder model."""
        from sentence_transformers import CrossEncoder

        logger.info("loading_reranker_model", model=self.model_name)
        device = resolve_device(settings.models.model_device)
        self._model = CrossEncoder(self.model_name, device=device, max_length=512)
        logger.info("reranker_model_loaded", model=self.model_name)

    def unload(self) -> None:
        """Explicitly release model from memory and trigger garbage collection."""
        if self._model is not None:
            logger.info("unloading_reranker_model", model=self.model_name)
            del self._model
            self._model = None
            free_memory()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        batch_size: int = 16,
    ) -> list[ScoredChunk]:
        """
        Score and rank candidate chunks using cross-encoder deep attention.

        Args:
            query: The clinical query string.
            candidates: List of ScoredChunk candidates from RRF fusion.
            batch_size: Batch size for cross-encoder inference.

        Returns:
            List of ScoredChunk objects with reranker_score populated,
            sorted descending by reranker_score.
        """
        if not candidates or not query.strip():
            return candidates

        if self._model is None:
            self._load_model()

        # Build query-passage pairs
        pairs = [[query, chunk.content] for chunk in candidates]

        logger.info(
            "reranking_candidates",
            count=len(pairs),
            batch_size=batch_size,
            model=self.model_name,
        )

        raw_scores = self._model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

        # Check if raw scores are logits or probabilities
        raw_list = [float(s) for s in raw_scores]
        has_logits = any(s < 0.0 or s > 1.0 for s in raw_list)

        for chunk, raw_score in zip(candidates, raw_list):
            chunk.reranker_score = _sigmoid(raw_score) if has_logits else raw_score

        # Sort descending by reranker_score
        reranked = sorted(
            candidates,
            key=lambda c: (c.reranker_score or 0.0, c.rrf_score or 0.0),
            reverse=True,
        )

        logger.info(
            "reranking_completed",
            candidates=len(reranked),
            top_score=reranked[0].reranker_score if reranked else 0.0,
        )

        return reranked


# Global instance
_reranker_service: Optional[CrossEncoderRerankerService] = None


def get_reranker_service() -> CrossEncoderRerankerService:
    """Get or create singleton reranker service."""
    global _reranker_service
    if _reranker_service is None:
        _reranker_service = CrossEncoderRerankerService()
    return _reranker_service


def rerank_candidates(
    query: str,
    candidates: list[ScoredChunk],
    service: Optional[CrossEncoderRerankerService] = None,
    auto_unload: bool = False,
) -> list[ScoredChunk]:
    """
    Convenience function to rerank candidates with optional auto-unloading.

    Args:
        query: Clinical query string.
        candidates: List of candidates from RRF.
        service: Optional reranker service instance.
        auto_unload: If True, immediately unloads the model after inference.

    Returns:
        Sorted list of ScoredChunk objects.
    """
    srv = service or get_reranker_service()
    try:
        return srv.rerank(query, candidates)
    finally:
        if auto_unload:
            srv.unload()
