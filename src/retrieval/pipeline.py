"""
Unified Retrieval Pipeline — Phase 3 Task 3.8

Orchestrates the complete hybrid retrieval flow:
  1. Knowledge Graph Query Expansion (brand-to-generic & synonyms)
  2. Parallel/Sequential Dense Search (PubMedBERT) + Sparse Search (Term Frequency)
  3. Reciprocal Rank Fusion (RRF k=60)
  4. Cross-Encoder Reranking (deep attention relevance)
  5. Evidence Hierarchy Tier Weighting (1.5x ICMR, 1.2x WHO, 1.0x RCT, 0.8x Obs)
  6. Clinical Confidence Threshold Evaluation (cutoff = 0.65)
  7. Parent Chunk Fetching & Citation Assembly ("Child retrieves, Parent answers")
"""

from __future__ import annotations

import time
from typing import Any, Optional

import structlog
from src.config import settings
from src.infra.vector_store import PgVectorStore
from src.ingestion.embedder import EmbeddingService
from src.models.retrieval import RetrievalResult, RetrievedParent, ScoredChunk
from src.retrieval.dense_search import dense_search
from src.retrieval.evidence_scoring import score_evidence_tiers
from src.retrieval.kg_expander import expand_query
from src.retrieval.parent_fetcher import fetch_and_assemble_parents
from src.retrieval.reranker import CrossEncoderRerankerService, rerank_candidates
from src.retrieval.rrf_fusion import fuse_dense_and_sparse
from src.retrieval.sparse_search import sparse_search

logger = structlog.get_logger(__name__)


class RetrievalPipeline:
    """
    Stateful or configurable Hybrid Retrieval Pipeline.
    Supports dependency injection for testing and memory-conscious sequential execution.
    """

    def __init__(
        self,
        store: Optional[PgVectorStore] = None,
        embedder: Optional[EmbeddingService] = None,
        reranker: Optional[CrossEncoderRerankerService] = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        expand_kg: bool = True,
        auto_unload: bool = True,
        filters: Optional[dict[str, Any]] = None,
        parent_map_override: Optional[dict] = None,
    ) -> RetrievalResult:
        """
        Execute the end-to-end hybrid retrieval workflow.

        Args:
            query: The user's clinical query.
            top_k: Number of final parent chunks to return (default settings.retrieval.final_top_k).
            expand_kg: Whether to perform KG entity expansion.
            auto_unload: Whether to unload models after inference to save memory.
            filters: Optional equality filters on child chunk columns.
            parent_map_override: Optional mock parent store dictionary for tests.

        Returns:
            RetrievalResult containing parents, top children, confidence scores, and metrics.
        """
        t0 = time.perf_counter()
        k = top_k if top_k is not None else settings.retrieval.final_top_k

        if not query.strip():
            return RetrievalResult(
                query=query,
                latency_ms=0.0,
            )

        logger.info("retrieval_pipeline_started", query=query[:80])

        # Step 1: Knowledge Graph Query Expansion
        expanded_entities: list[dict[str, Any]] = []
        augmented_query = query
        if expand_kg and settings.retrieval.enable_kg_expansion:
            try:
                augmented_query, expanded_entities = expand_query(query)
            except Exception as e:
                logger.warning("kg_expansion_step_failed", error=str(e))
                augmented_query = query

        # Step 2: Dense and Sparse Search
        # Dense uses augmented query for semantic recall
        dense_results: list[ScoredChunk] = []
        try:
            dense_results = dense_search(
                query=augmented_query,
                top_k=settings.retrieval.dense_top_k,
                store=self.store,
                embedder=self.embedder,
                filters=filters,
            )
        except Exception as e:
            logger.error("dense_search_failed", error=str(e))

        # Sparse uses augmented query for lexical recall
        sparse_results: list[ScoredChunk] = []
        try:
            sparse_results = sparse_search(
                query=augmented_query,
                top_k=settings.retrieval.sparse_top_k,
                store=self.store,
                filters=filters,
            )
        except Exception as e:
            logger.error("sparse_search_failed", error=str(e))

        # Step 3: Reciprocal Rank Fusion
        fused_candidates = fuse_dense_and_sparse(
            dense_candidates=dense_results,
            sparse_candidates=sparse_results,
            k=settings.retrieval.rrf_k,
            top_n=settings.retrieval.rerank_top_n,
        )

        # Step 4: Cross-Encoder Reranking
        # Note: We rerank against original query to measure direct user relevance
        reranked_candidates = rerank_candidates(
            query=query,
            candidates=fused_candidates,
            service=self.reranker,
            auto_unload=auto_unload and settings.ingestion.sequential_model_loading,
        )

        # Step 5: Evidence Tier Weighting & Threshold Evaluation
        top_children, meets_threshold, max_rerank_score = score_evidence_tiers(
            candidates=reranked_candidates,
            top_k=k,
            threshold=settings.thresholds.rerank_score_threshold,
        )

        floor = settings.retrieval.min_context_score
        strong = [c for c in top_children if c.reranker_score is None or c.reranker_score >= floor]
        top_children = strong or top_children[:1]

        # Step 6: Parent Chunk Fetching & Provenance Assembly
        parents: list[RetrievedParent] = []
        if top_children:
            parents = fetch_and_assemble_parents(
                top_children=top_children,
                parent_map_override=parent_map_override,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        result = RetrievalResult(
            query=query,
            augmented_query=augmented_query if augmented_query != query else None,
            expanded_entities=expanded_entities,
            parents=parents,
            top_children=top_children,
            max_rerank_score=round(max_rerank_score, 4),
            meets_confidence_threshold=meets_threshold,
            latency_ms=round(latency_ms, 2),
        )

        logger.info(
            "retrieval_pipeline_completed",
            query=query[:60],
            parents_found=len(parents),
            top_score=max_rerank_score,
            meets_threshold=meets_threshold,
            latency_ms=result.latency_ms,
        )

        return result


# Global default pipeline instance
_default_pipeline: Optional[RetrievalPipeline] = None


def get_retrieval_pipeline() -> RetrievalPipeline:
    """Get or create singleton RetrievalPipeline."""
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = RetrievalPipeline()
    return _default_pipeline


def retrieve(
    query: str,
    top_k: Optional[int] = None,
    expand_kg: bool = True,
    store: Optional[PgVectorStore] = None,
    embedder: Optional[EmbeddingService] = None,
    reranker: Optional[CrossEncoderRerankerService] = None,
    auto_unload: bool = True,
    filters: Optional[dict[str, Any]] = None,
    parent_map_override: Optional[dict] = None,
) -> RetrievalResult:
    """
    Main entry point for clinical hybrid retrieval.

    Args:
        query: Clinical query string.
        top_k: Number of final parent chunks to return.
        expand_kg: Enable KG entity expansion.
        store: Optional PgVectorStore.
        embedder: Optional embedding service.
        reranker: Optional reranker service.
        auto_unload: Unload models between steps.
        filters: Optional equality filters on child chunk columns.
        parent_map_override: Optional mock parent chunks dict.

    Returns:
        Complete RetrievalResult.
    """
    pipeline = RetrievalPipeline(store=store, embedder=embedder, reranker=reranker)
    return pipeline.run(
        query=query,
        top_k=top_k,
        expand_kg=expand_kg,
        auto_unload=auto_unload,
        filters=filters,
        parent_map_override=parent_map_override,
    )
