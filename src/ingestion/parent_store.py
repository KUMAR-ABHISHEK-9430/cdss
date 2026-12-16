"""
Parent Chunk Store — Phase 2 Task 2.11

Stores parent chunks in PostgreSQL (parent_chunks table).
Parent chunks provide expanded context at retrieval time:
  - Child chunk is retrieved via vector search
  - Parent chunk (linked by parent_id) supplies the broader context
  - This "child retrieves, parent answers" pattern improves generation quality

Uses PostgreSQL instead of Redis because:
  - Fewer moving parts (already have PostgreSQL)
  - Durability guarantees
  - No additional infrastructure to manage
"""

from __future__ import annotations

import json
from typing import Optional

import structlog
from sqlalchemy import text

from src.infra.database import get_db_session
from src.models.ingestion import ParentChunk

logger = structlog.get_logger(__name__)


def store_parent_chunks(chunks: list[ParentChunk]) -> int:
    """
    Persist parent chunks to the PostgreSQL parent_chunks table.

    Uses upsert (ON CONFLICT UPDATE) for idempotent re-ingestion.

    Args:
        chunks: List of ParentChunk objects to store.

    Returns:
        Number of chunks stored.
    """
    if not chunks:
        return 0

    with get_db_session() as session:
        for chunk in chunks:
            session.execute(
                text("""
                    INSERT INTO parent_chunks (
                        parent_id, document_id, chunk_index,
                        content, token_count, page_numbers,
                        section_title, evidence_tier, metadata
                    ) VALUES (
                        :parent_id, :document_id, :chunk_index,
                        :content, :token_count, :page_numbers,
                        :section_title, :evidence_tier, CAST(:metadata AS jsonb)
                    )
                    ON CONFLICT (parent_id) DO UPDATE SET
                        content = EXCLUDED.content,
                        token_count = EXCLUDED.token_count,
                        page_numbers = EXCLUDED.page_numbers,
                        section_title = EXCLUDED.section_title,
                        metadata = EXCLUDED.metadata
                """),
                {
                    "parent_id": chunk.parent_id,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "token_count": chunk.token_count,
                    "page_numbers": chunk.page_numbers,
                    "section_title": chunk.section_title,
                    "evidence_tier": chunk.evidence_tier.value,
                    "metadata": json.dumps(chunk.metadata or {}, default=str),
                },
            )

    logger.info(
        "parent_chunks_stored",
        count=len(chunks),
        document_id=chunks[0].document_id if chunks else None,
    )
    return len(chunks)


def fetch_parent_chunk(parent_id: str) -> Optional[ParentChunk]:
    """
    Retrieve a single parent chunk by its ID.

    Used during retrieval to expand child chunk context.

    Args:
        parent_id: The parent chunk identifier.

    Returns:
        ParentChunk if found, None otherwise.
    """
    with get_db_session() as session:
        result = session.execute(
            text("""
                SELECT parent_id, document_id, chunk_index,
                       content, token_count, page_numbers,
                       section_title, evidence_tier, metadata
                FROM parent_chunks
                WHERE parent_id = :parent_id
            """),
            {"parent_id": parent_id},
        )
        row = result.mappings().fetchone()

    if row is None:
        return None

    from src.models.ingestion import EvidenceTier

    return ParentChunk(
        parent_id=row["parent_id"],
        document_id=row["document_id"],
        chunk_index=row["chunk_index"],
        content=row["content"],
        token_count=row["token_count"],
        page_numbers=row["page_numbers"] or [],
        section_title=row["section_title"],
        evidence_tier=EvidenceTier(row["evidence_tier"]),
        metadata=row["metadata"] if row["metadata"] else {},
    )


def fetch_parent_chunks_batch(parent_ids: list[str]) -> dict[str, ParentChunk]:
    """
    Retrieve multiple parent chunks by their IDs.

    Optimized for the retrieval pipeline where we need to fetch
    parent context for the top-K child chunks.

    Args:
        parent_ids: List of parent chunk identifiers.

    Returns:
        Dict mapping parent_id → ParentChunk.
    """
    if not parent_ids:
        return {}

    from src.models.ingestion import EvidenceTier

    with get_db_session() as session:
        # Use ANY() for efficient batch lookup
        result = session.execute(
            text("""
                SELECT parent_id, document_id, chunk_index,
                       content, token_count, page_numbers,
                       section_title, evidence_tier, metadata
                FROM parent_chunks
                WHERE parent_id = ANY(:ids)
            """),
            {"ids": parent_ids},
        )
        rows = result.mappings().fetchall()

    chunks = {}
    for row in rows:
        chunk = ParentChunk(
            parent_id=row["parent_id"],
            document_id=row["document_id"],
            chunk_index=row["chunk_index"],
            content=row["content"],
            token_count=row["token_count"],
            page_numbers=row["page_numbers"] or [],
            section_title=row["section_title"],
            evidence_tier=EvidenceTier(row["evidence_tier"]),
            metadata=row["metadata"] if row["metadata"] else {},
        )
        chunks[chunk.parent_id] = chunk

    logger.info(
        "parent_chunks_fetched",
        requested=len(parent_ids),
        found=len(chunks),
    )
    return chunks


def delete_document_chunks(document_id: str) -> int:
    """
    Delete all parent chunks for a document (used during re-ingestion).

    Returns:
        Number of chunks deleted.
    """
    with get_db_session() as session:
        result = session.execute(
            text("DELETE FROM parent_chunks WHERE document_id = :doc_id"),
            {"doc_id": document_id},
        )
        count = result.rowcount

    logger.info("parent_chunks_deleted", document_id=document_id, count=count)
    return count
