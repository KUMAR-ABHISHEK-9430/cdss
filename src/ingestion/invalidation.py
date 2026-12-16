"""
Knowledge Invalidation & Deprecation Engine — Phase 5 Task 5.2 / 5.8

Implements the two-layer knowledge deprecation protocol:
  Layer 1 (Soft Invalidation, <100ms): Sets `is_active: false` on old vectors in Qdrant
           and PostgreSQL ingestion ledger, instantly removing obsolete protocols from retrieval.
  Layer 2 (Hard Pruning): Permanently deletes superseded document vectors and chunks
           after a 90-day grace period for regulatory audit compliance.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from sqlalchemy import text

from src.infra.database import get_db_session
from src.infra.qdrant_setup import COLLECTION_NAME, get_qdrant_client

logger = structlog.get_logger(__name__)


def soft_invalidate_document(
    document_id: str,
    qdrant_client: Optional[QdrantClient] = None,
    db_session=None,
) -> int:
    """
    Soft-invalidate an obsolete document across Qdrant and PostgreSQL.

    Sets is_active=False on all Qdrant chunk payloads and marks
    the ingestion_ledger record as inactive.

    Args:
        document_id: The document ID being superseded.
        qdrant_client: Optional Qdrant client.
        db_session: Optional SQLAlchemy session.

    Returns:
        Number of Qdrant points updated.
    """
    if not document_id:
        return 0

    logger.info("soft_invalidating_document", document_id=document_id)

    # 1. Update PostgreSQL Ingestion Ledger
    def _update_ledger(session):
        session.execute(
            text("""
                UPDATE ingestion_ledger
                SET is_active = FALSE, updated_at = NOW()
                WHERE document_id = :doc_id
            """),
            {"doc_id": document_id},
        )

    try:
        if db_session is not None:
            _update_ledger(db_session)
        else:
            with get_db_session() as session:
                _update_ledger(session)
    except Exception as e:
        logger.error("failed_updating_ledger_invalidation", error=str(e), doc_id=document_id)

    # 2. Update Qdrant vectors payload: is_active = false
    client = qdrant_client or get_qdrant_client()
    try:
        filter_doc = rest.Filter(
            must=[
                rest.FieldCondition(
                    key="document_id",
                    match=rest.MatchValue(value=document_id),
                )
            ]
        )
        client.set_payload(
            collection_name=COLLECTION_NAME,
            payload={"is_active": False},
            points=filter_doc,
        )
        logger.info("qdrant_vectors_soft_invalidated", document_id=document_id)
        return 1
    except Exception as e:
        logger.error("qdrant_soft_invalidation_failed", error=str(e), doc_id=document_id)
        return 0


def hard_prune_expired_documents(
    retention_days: int = 90,
    qdrant_client: Optional[QdrantClient] = None,
    db_session=None,
) -> int:
    """
    Permanently delete vectors and parent chunks for inactive documents
    that were superseded more than retention_days ago.

    Args:
        retention_days: Grace period in days (default 90).
        qdrant_client: Optional Qdrant client.
        db_session: Optional SQLAlchemy session.

    Returns:
        Number of documents pruned.
    """
    cutoff_date = datetime.now(timezone.utc) - timedelta(days=retention_days)
    logger.info("running_hard_pruning", retention_days=retention_days, cutoff_date=cutoff_date.isoformat())

    expired_doc_ids: list[str] = []

    def _find_expired(session):
        rows = session.execute(
            text("""
                SELECT document_id FROM ingestion_ledger
                WHERE is_active = FALSE AND updated_at < :cutoff
            """),
            {"cutoff": cutoff_date},
        ).fetchall()
        return [r[0] for r in rows]

    try:
        if db_session is not None:
            expired_doc_ids = _find_expired(db_session)
        else:
            with get_db_session() as session:
                expired_doc_ids = _find_expired(session)
    except Exception as e:
        logger.error("failed_querying_expired_docs", error=str(e))
        return 0

    if not expired_doc_ids:
        logger.info("no_expired_documents_to_prune")
        return 0

    client = qdrant_client or get_qdrant_client()

    pruned_count = 0
    for doc_id in expired_doc_ids:
        # Delete from Qdrant
        try:
            filter_doc = rest.Filter(
                must=[
                    rest.FieldCondition(
                        key="document_id",
                        match=rest.MatchValue(value=doc_id),
                    )
                ]
            )
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=filter_doc,
            )
        except Exception as e:
            logger.error("failed_deleting_qdrant_points", doc_id=doc_id, error=str(e))

        # Delete from PostgreSQL parent_chunks and ledger
        try:
            def _delete_records(session):
                session.execute(
                    text("DELETE FROM parent_chunks WHERE document_id = :doc_id"),
                    {"doc_id": doc_id},
                )
                session.execute(
                    text("DELETE FROM ingestion_ledger WHERE document_id = :doc_id"),
                    {"doc_id": doc_id},
                )

            if db_session is not None:
                _delete_records(db_session)
            else:
                with get_db_session() as session:
                    _delete_records(session)

            pruned_count += 1
            logger.info("document_hard_pruned", document_id=doc_id)
        except Exception as e:
            logger.error("failed_deleting_postgres_records", doc_id=doc_id, error=str(e))

    return pruned_count


def process_superseded_document(
    new_doc_id: str,
    supersedes_doc_id: Optional[str],
    qdrant_client: Optional[QdrantClient] = None,
    db_session=None,
) -> bool:
    """
    Hook called during ingestion when a document supersedes an older one.
    Triggers Layer 1 soft invalidation on the superseded document.
    """
    if not supersedes_doc_id or supersedes_doc_id == new_doc_id:
        return False

    logger.info("detected_superseded_document", new_doc=new_doc_id, superseded_doc=supersedes_doc_id)
    soft_invalidate_document(
        document_id=supersedes_doc_id,
        qdrant_client=qdrant_client,
        db_session=db_session,
    )
    return True
