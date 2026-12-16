"""
Retrieval Module — Phase 3

Provides hybrid dense+sparse vector search, RRF fusion,
cross-encoder reranking, evidence tier scoring, and parent chunk expansion.
"""

from src.models.retrieval import RetrievalResult, RetrievedParent, ScoredChunk
from src.retrieval.dense_search import dense_search
from src.retrieval.evidence_scoring import EVIDENCE_TIER_WEIGHTS, score_evidence_tiers
from src.retrieval.kg_expander import expand_query
from src.retrieval.parent_fetcher import fetch_and_assemble_parents, format_citation_tag
from src.retrieval.pipeline import RetrievalPipeline, get_retrieval_pipeline, retrieve
from src.retrieval.reranker import CrossEncoderRerankerService, rerank_candidates
from src.retrieval.rrf_fusion import fuse_dense_and_sparse
from src.retrieval.sparse_search import build_query_sparse_vector, sparse_search

__all__ = [
    "ScoredChunk",
    "RetrievedParent",
    "RetrievalResult",
    "dense_search",
    "sparse_search",
    "build_query_sparse_vector",
    "fuse_dense_and_sparse",
    "CrossEncoderRerankerService",
    "rerank_candidates",
    "score_evidence_tiers",
    "EVIDENCE_TIER_WEIGHTS",
    "fetch_and_assemble_parents",
    "format_citation_tag",
    "expand_query",
    "RetrievalPipeline",
    "get_retrieval_pipeline",
    "retrieve",
]
