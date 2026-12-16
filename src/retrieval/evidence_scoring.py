"""
Evidence Tier Scoring — Phase 3 Task 3.6

Applies evidence hierarchy weighting to reranked candidate chunks:
  - Tier 1 (ICMR STWs, CDSCO, NLEM):  1.5x multiplier
  - Tier 2 (WHO, Global Consensus):    1.2x multiplier
  - Tier 3 (PubMed RCTs, Trials):      1.0x multiplier
  - Tier 4 (Observational Studies):    0.8x multiplier

Evaluates candidates against the clinical safety cutoff (rerank_score_threshold = 0.65).
"""

from __future__ import annotations

from typing import Optional

import structlog

from src.config import settings
from src.models.ingestion import EvidenceTier
from src.models.retrieval import ScoredChunk

logger = structlog.get_logger(__name__)

# Evidence hierarchy weights according to Indian clinical safety standards
EVIDENCE_TIER_WEIGHTS: dict[EvidenceTier, float] = {
    EvidenceTier.TIER_1_STATUTORY: 1.5,
    EvidenceTier.TIER_2_CONSENSUS: 1.2,
    EvidenceTier.TIER_3_RCT: 1.0,
    EvidenceTier.TIER_4_OBSERVATIONAL: 0.8,
}


def get_tier_weight(tier: EvidenceTier) -> float:
    """Get the clinical multiplier for an evidence tier."""
    return EVIDENCE_TIER_WEIGHTS.get(tier, 1.0)


def score_evidence_tiers(
    candidates: list[ScoredChunk],
    top_k: Optional[int] = None,
    threshold: Optional[float] = None,
) -> tuple[list[ScoredChunk], bool, float]:
    """
    Apply evidence hierarchy multipliers, sort by final clinical score,
    and evaluate the clinical confidence threshold.

    Args:
        candidates: List of ScoredChunk candidates from the reranker.
        top_k: Number of winning child chunks to return (default settings.retrieval.final_top_k).
        threshold: Confidence threshold (default settings.thresholds.rerank_score_threshold).

    Returns:
        (top_chunks, meets_threshold, max_rerank_score)
    """
    if not candidates:
        return [], False, 0.0

    k = top_k if top_k is not None else settings.retrieval.final_top_k
    cutoff = threshold if threshold is not None else settings.thresholds.rerank_score_threshold

    max_rerank = 0.0

    for chunk in candidates:
        # Determine base relevance score
        base_score = chunk.reranker_score
        if base_score is None:
            base_score = chunk.dense_score if chunk.dense_score is not None else (chunk.rrf_score or 0.0)

        if base_score > max_rerank:
            max_rerank = base_score

        multiplier = get_tier_weight(chunk.evidence_tier)
        chunk.final_score = base_score * multiplier

    # Sort descending by final_score
    sorted_chunks = sorted(
        candidates,
        key=lambda c: (c.final_score, c.reranker_score or 0.0, c.rrf_score or 0.0),
        reverse=True,
    )

    top_chunks = sorted_chunks[:k]
    meets_threshold = max_rerank >= cutoff

    logger.info(
        "evidence_scoring_completed",
        candidate_count=len(candidates),
        selected_count=len(top_chunks),
        max_rerank_score=max_rerank,
        cutoff=cutoff,
        meets_threshold=meets_threshold,
        top_tier=top_chunks[0].evidence_tier.name if top_chunks else None,
        top_final_score=top_chunks[0].final_score if top_chunks else 0.0,
    )

    return top_chunks, meets_threshold, max_rerank
