"""Embedding pipeline: PubMedBERT (768-dim, normalized) vectors stored in pgvector."""

from __future__ import annotations

from typing import Optional

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory, resolve_device
from src.models.ingestion import ChildChunk

logger = structlog.get_logger(__name__)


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

    def _load_model(self) -> None:
        """Lazy-load the PubMedBERT sentence-transformer."""
        from sentence_transformers import SentenceTransformer

        model_name = settings.models.embedding_model
        logger.info("loading_embedding_model", model=model_name)

        device = resolve_device(settings.models.model_device)
        self._model = SentenceTransformer(model_name, device=device)
        self._model.max_seq_length = min(self._model.max_seq_length or 512, 512)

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
        """Embed chunks into rows for upsert_chunks."""
        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]
        dense_vectors = self.embed_texts(texts, batch_size)

        results = []
        for chunk, dense_vec in zip(chunks, dense_vectors):
            metadata = chunk.metadata.model_dump()
            metadata["evidence_tier"] = int(chunk.metadata.evidence_tier)
            results.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "dense_vector": dense_vec,
                "metadata": metadata,
            })

        logger.info(
            "chunks_embedded",
            count=len(results),
            dense_dim=len(dense_vectors[0]) if dense_vectors else 0,
        )

        return results


def upsert_chunks(embedded_chunks: list[dict], batch_size: int = 200, store=None) -> int:
    """Store embedded chunks in pgvector. Returns rows written."""
    from src.infra.vector_store import get_vector_store

    store = store or get_vector_store()
    return store.upsert_chunks(embedded_chunks, batch_size=batch_size)


_default_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Process-wide embedding service."""
    global _default_service
    if _default_service is None:
        _default_service = EmbeddingService()
    return _default_service
