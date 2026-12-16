"""
Qdrant Collection Setup — Phase 1 Task 1.2

Creates the 'clinical_chunks' collection with:
- Named dense vectors (768-dim, cosine) for PubMedBERT embeddings
- Named sparse vectors for BM25/SPLADE hybrid search
- HNSW parameters tuned for clinical retrieval (m=16, ef_construct=128)
- Payload schema for metadata filtering (evidence_tier, is_active, doc_id, etc.)
"""

from __future__ import annotations

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

from src.config import settings

logger = structlog.get_logger(__name__)

# Collection name constant
COLLECTION_NAME = "clinical_chunks"


def get_qdrant_client() -> QdrantClient:
    """Create and return a Qdrant client using settings."""
    return QdrantClient(
        host=settings.qdrant.host,
        port=settings.qdrant.port,
        api_key=settings.qdrant.api_key,
        prefer_grpc=True,
        check_compatibility=False,
    )


def create_clinical_collection(client: QdrantClient | None = None) -> None:
    """
    Create the 'clinical_chunks' collection with hybrid dense+sparse vectors.

    If the collection already exists with the correct dimensions, this is a no-op.
    If dimensions mismatch (e.g. model change), the collection is recreated.
    """
    if client is None:
        client = get_qdrant_client()

    expected_dim = settings.vectors.dense_vector_dim

    # Check if collection already exists
    collections = client.get_collections().collections
    existing_names = [c.name for c in collections]

    if COLLECTION_NAME in existing_names:
        # Verify dimensions match the configured embedding model
        info = client.get_collection(COLLECTION_NAME)
        existing_config = info.config.params.vectors

        # Extract current dense vector dimension
        current_dim = None
        if isinstance(existing_config, dict) and "dense" in existing_config:
            current_dim = existing_config["dense"].size
        elif hasattr(existing_config, "size"):
            current_dim = existing_config.size

        if current_dim and current_dim != expected_dim:
            logger.warning(
                "qdrant_dimension_mismatch",
                collection=COLLECTION_NAME,
                current_dim=current_dim,
                expected_dim=expected_dim,
                action="recreating",
            )
            # Delete and recreate with correct dimensions
            client.delete_collection(COLLECTION_NAME)
        else:
            logger.info("qdrant_collection_exists", collection=COLLECTION_NAME)
            return

    logger.info(
        "creating_qdrant_collection",
        collection=COLLECTION_NAME,
        dense_dim=expected_dim,
    )

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            # Dense vectors from PubMedBERT (768-dim)
            "dense": rest.VectorParams(
                size=expected_dim,
                distance=rest.Distance.COSINE,
                hnsw_config=rest.HnswConfigDiff(
                    m=settings.vectors.hnsw_m,
                    ef_construct=settings.vectors.hnsw_ef_construct,
                ),
                on_disk=False,  # Keep in memory for clinical latency requirements
            ),
        },
        sparse_vectors_config={
            # Sparse vectors for BM25/SPLADE hybrid search
            "sparse": rest.SparseVectorParams(
                index=rest.SparseIndexParams(on_disk=False),
            ),
        },
        # Optimized for reads (clinical queries) over writes (ingestion is batch)
        optimizers_config=rest.OptimizersConfigDiff(
            indexing_threshold=20000,
            memmap_threshold=50000,
        ),
    )

    # Create payload indexes for common filter patterns
    _create_payload_indexes(client)

    logger.info("qdrant_collection_created", collection=COLLECTION_NAME)


def _create_payload_indexes(client: QdrantClient) -> None:
    """Create payload field indexes for efficient filtering."""

    payload_indexes = [
        ("document_id", rest.PayloadSchemaType.KEYWORD),
        ("evidence_tier", rest.PayloadSchemaType.INTEGER),
        ("is_active", rest.PayloadSchemaType.BOOL),
        ("parent_id", rest.PayloadSchemaType.KEYWORD),
        ("source_type", rest.PayloadSchemaType.KEYWORD),   # 'stw', 'pubmed', 'cdsco', 'nlem'
        ("disease", rest.PayloadSchemaType.KEYWORD),
        ("section", rest.PayloadSchemaType.KEYWORD),
    ]

    for field_name, schema_type in payload_indexes:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name=field_name,
            field_schema=schema_type,
        )
        logger.debug("payload_index_created", field=field_name, type=schema_type)


def verify_collection(client: QdrantClient | None = None) -> dict:
    """Verify the collection exists and return its info."""
    if client is None:
        client = get_qdrant_client()

    info = client.get_collection(COLLECTION_NAME)
    return {
        "name": COLLECTION_NAME,
        "indexed_vectors_count": getattr(info, "indexed_vectors_count", 0),
        "points_count": info.points_count,
        "status": info.status.value,
        "dense_dim": settings.vectors.dense_vector_dim,
    }


if __name__ == "__main__":
    client = get_qdrant_client()
    create_clinical_collection(client)
    info = verify_collection(client)
    print(f"✓ Collection ready: {info}")
