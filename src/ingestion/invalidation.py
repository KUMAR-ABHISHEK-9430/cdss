"""Knowledge invalidation: soft (is_active=false) and hard pruning after a grace period."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog
from sqlalchemy import text

from src.infra.database import get_db_session
from src.infra.vector_store import PgVectorStore, get_vector_store

logger = structlog.get_logger(__name__)


def _run(db_session, fn):
    """Run fn on the given session or a new one."""
    if db_session is not None:
        return fn(db_session)
    with get_db_session() as session:
        return fn(session)


def soft_invalidate_document(
    document_id: str,
    store: Optional[PgVectorStore] = None,
    db_session=None,
) -> int:
    """Deactivate a document's ledger row and chunks. Returns chunks deactivated."""
    if not document_id:
        return 0

    logger.info("soft_invalidating_document", document_id=document_id)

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
        _run(db_session, _update_ledger)
    except Exception as e:
        logger.error("failed_updating_ledger_invalidation", error=str(e), doc_id=document_id)

    vs = store or get_vector_store()
    try:
        touched = vs.set_document_active(document_id, active=False)
        logger.info("chunks_soft_invalidated", document_id=document_id, chunks=touched)
        return touched
    except Exception as e:
        logger.error("chunk_soft_invalidation_failed", error=str(e), doc_id=document_id)
        return 0


def hard_prune_expired_documents(
    retention_days: int = 90,
    store: Optional[PgVectorStore] = None,
    db_session=None,
) -> int:
    """Delete chunks/parents of documents inactive for retention_days.

    The ledger row is kept as an audit record (marked pruned_at).
    """
    cutoff_date = datetime.now(timezone.utc) - timedelta(days=retention_days)
    logger.info("running_hard_pruning", retention_days=retention_days, cutoff_date=cutoff_date.isoformat())

    def _find_expired(session):
        rows = session.execute(
            text("""
                SELECT document_id FROM ingestion_ledger
                WHERE is_active = FALSE AND updated_at < :cutoff
                  AND NOT (metadata ? 'pruned_at')
            """),
            {"cutoff": cutoff_date},
        ).fetchall()
        return [r[0] for r in rows]

    try:
        expired_doc_ids: list[str] = _run(db_session, _find_expired)
    except Exception as e:
        logger.error("failed_querying_expired_docs", error=str(e))
        return 0

    if not expired_doc_ids:
        logger.info("no_expired_documents_to_prune")
        return 0

    vs = store or get_vector_store()
    pruned_count = 0
    for doc_id in expired_doc_ids:
        try:
            vs.delete_document(doc_id)
        except Exception as e:
            logger.error("failed_deleting_child_chunks", doc_id=doc_id, error=str(e))

        def _delete_records(session, doc_id=doc_id):
            session.execute(text("DELETE FROM parent_chunks WHERE document_id = :doc_id"), {"doc_id": doc_id})
            session.execute(
                text("""
                    UPDATE ingestion_ledger
                    SET metadata = metadata || jsonb_build_object('pruned_at', NOW()), total_chunks = 0
                    WHERE document_id = :doc_id
                """),
                {"doc_id": doc_id},
            )

        try:
            _run(db_session, _delete_records)
            pruned_count += 1
            logger.info("document_hard_pruned", document_id=doc_id)
        except Exception as e:
            logger.error("failed_deleting_postgres_records", doc_id=doc_id, error=str(e))

    return pruned_count


def process_superseded_document(
    new_doc_id: str,
    supersedes_doc_id: Optional[str],
    store: Optional[PgVectorStore] = None,
    db_session=None,
) -> bool:
    """Soft-invalidate the document that new_doc_id supersedes."""
    if not supersedes_doc_id or supersedes_doc_id == new_doc_id:
        return False

    logger.info("detected_superseded_document", new_doc=new_doc_id, superseded_doc=supersedes_doc_id)
    soft_invalidate_document(document_id=supersedes_doc_id, store=store, db_session=db_session)
    return True
