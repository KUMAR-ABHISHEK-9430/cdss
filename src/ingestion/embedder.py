"""
Embedding Pipeline — Phase 2 Task 2.10

Batch-encodes child chunks using PubMedBERT (NeuML/pubmedbert-base-embeddings)
and generates sparse vectors for hybrid search.

Memory Strategy:
  - PubMedBERT is loaded only when embed() is called
  - After embedding, the model can be explicitly unloaded via unload()
  - Batch size is configurable to control peak memory

Dense Vectors:  PubMedBERT → 768-dim cosine embeddings
Sparse Vectors: Simple term frequency (IDF computed later with corpus stats)
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Optional

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory
from src.models.ingestion import ChildChunk

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Sparse Vector Generation (BM25-style term frequencies)
# ---------------------------------------------------------------------------

# Simple tokenizer for sparse vectors — strip punctuation, lowercase
_SPARSE_TOKEN_RE = re.compile(r"\b[a-zA-Z]{2,}\b")


def _compute_sparse_vector(text: str) -> dict[str, float]:
    """
    Compute a sparse term-frequency vector for hybrid search.

    Returns dict of {token_str: tf_weight} which gets converted to
    Qdrant sparse vector format (indices + values) at upsert time.
    """
    tokens = _SPARSE_TOKEN_RE.findall(text.lower())
    if not tokens:
        return {}

    counts = Counter(tokens)
    # Log-normalized TF: 1 + log(count)
    import math
    return {
        token: 1.0 + math.log(count)
        for token, count in counts.items()
    }


# ---------------------------------------------------------------------------
# Embedding Service
# ---------------------------------------------------------------------------

class EmbeddingService:
    """
    Manages the PubMedBERT embedding model lifecycle.

    Memory-conscious: model is loaded on first use and can be
    explicitly unloaded between pipeline stages.
    """

    def __init__(self) -> None:
        self._model = None
        self._tokenizer_vocab: dict[str, int] | None = None

    def _load_model(self) -> None:
        """Lazy-load the PubMedBERT sentence-transformer."""
        from sentence_transformers import SentenceTransformer

        model_name = settings.models.embedding_model
        logger.info("loading_embedding_model", model=model_name)

        self._model = SentenceTransformer(model_name)

        # Build a token-to-index mapping for sparse vectors
        # Using the model's underlying tokenizer vocabulary
        try:
            tokenizer = self._model.tokenizer
            self._tokenizer_vocab = tokenizer.get_vocab()
        except Exception:
            self._tokenizer_vocab = {}

        logger.info(
            "embedding_model_loaded",
            model=model_name,
            dim=self._model.get_sentence_embedding_dimension(),
        )

    def unload(self) -> None:
        """Explicitly unload the model and free memory."""
        if self._model is not None:
            logger.info("unloading_embedding_model")
            del self._model
            self._model = None
            self._tokenizer_vocab = None
            free_memory()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> list[list[float]]:
        """
        Encode a list of texts into dense vectors.

        Args:
            texts: List of text strings to encode.
            batch_size: Override batch size (default from settings).
            show_progress: Show progress bar.

        Returns:
            List of 768-dim float vectors.
        """
        if self._model is None:
            self._load_model()

        bs = batch_size or settings.ingestion.embedding_batch_size

        logger.info("embedding_texts", count=len(texts), batch_size=bs)

        embeddings = self._model.encode(
            texts,
            batch_size=bs,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # Unit vectors for cosine similarity
        )

        return embeddings.tolist()

    def embed_chunks(
        self,
        chunks: list[ChildChunk],
        batch_size: int | None = None,
    ) -> list[dict]:
        """
        Embed child chunks and return prepared Qdrant point data.

        Each result dict contains:
          - chunk_id, content, dense_vector, sparse_vector, metadata

        Args:
            chunks: List of ChildChunk objects.
            batch_size: Override batch size.

        Returns:
            List of dicts ready for Qdrant upsert.
        """
        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]
        dense_vectors = self.embed_texts(texts, batch_size)

        results = []
        for chunk, dense_vec in zip(chunks, dense_vectors):
            # Compute sparse vector
            sparse = _compute_sparse_vector(chunk.content)

            # Convert sparse dict to index/value arrays for Qdrant
            sparse_indices = []
            sparse_values = []
            if self._tokenizer_vocab and sparse:
                for token, weight in sparse.items():
                    if token in self._tokenizer_vocab:
                        sparse_indices.append(self._tokenizer_vocab[token])
                        sparse_values.append(weight)

            results.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "dense_vector": dense_vec,
                "sparse_indices": sparse_indices,
                "sparse_values": sparse_values,
                "metadata": chunk.metadata.model_dump(),
            })

        logger.info(
            "chunks_embedded",
            count=len(results),
            dense_dim=len(dense_vectors[0]) if dense_vectors else 0,
        )

        return results


def upsert_to_qdrant(
    embedded_chunks: list[dict],
    batch_size: int = 100,
) -> int:
    """
    Upsert embedded chunks to Qdrant.

    Args:
        embedded_chunks: Output from EmbeddingService.embed_chunks().
        batch_size: Qdrant upsert batch size.

    Returns:
        Number of points upserted.
    """
    from qdrant_client.http import models as rest

    from src.infra.qdrant_setup import COLLECTION_NAME, get_qdrant_client

    client = get_qdrant_client()
    total = 0

    for i in range(0, len(embedded_chunks), batch_size):
        batch = embedded_chunks[i:i + batch_size]

        points = []
        for item in batch:
            # Build named vectors
            vectors = {
                "dense": item["dense_vector"],
            }

            # Add sparse vector if available
            named_sparse = {}
            if item["sparse_indices"]:
                named_sparse["sparse"] = rest.SparseVector(
                    indices=item["sparse_indices"],
                    values=item["sparse_values"],
                )

            point = rest.PointStruct(
                id=item["chunk_id"],
                vector=vectors,
                payload={
                    **item["metadata"],
                    "content": item["content"],
                },
            )
            # Attach sparse vectors if present
            if named_sparse:
                point.vector.update(named_sparse)

            points.append(point)

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
        )
        total += len(points)

        logger.debug("qdrant_batch_upserted", batch_size=len(points), total=total)

    logger.info("qdrant_upsert_complete", total_points=total)
    return total
