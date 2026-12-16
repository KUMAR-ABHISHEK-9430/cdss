"""
Cryptographic Signing & Ledger Registration — Phase 2 Task 2.8

Every document ingested into the clinical RAG system is:
  1. SHA-256 hashed for content integrity verification
  2. HMAC-SHA256 signed for tamper detection
  3. Registered in the PostgreSQL ingestion_ledger table

This ensures an immutable audit trail — critical for clinical data governance.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import date
from typing import Any, Optional

import structlog
from sqlalchemy import text

from src.config import settings
from src.infra.database import get_db_session
from src.models.ingestion import EvidenceTier, IngestionPayload

logger = structlog.get_logger(__name__)


def compute_sha256(content: str) -> str:
    """Compute SHA-256 hash of content string."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_hmac_signature(content: str, secret_key: str | None = None) -> str:
    """
    Compute HMAC-SHA256 signature for tamper detection.

    Args:
        content: The document content to sign.
        secret_key: Override key; defaults to settings.hmac_secret_key.

    Returns:
        Hex-encoded HMAC-SHA256 signature.
    """
    key = (secret_key or settings.hmac_secret_key).encode("utf-8")
    return hmac.new(key, content.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_hmac_signature(
    content: str,
    signature: str,
    secret_key: str | None = None,
) -> bool:
    """Verify that content has not been tampered with."""
    expected = compute_hmac_signature(content, secret_key)
    return hmac.compare_digest(expected, signature)


def sign_document(content: str, secret_key: str | None = None) -> dict[str, str]:
    """
    Sign document content and return both hash and signature.

    Returns:
        {"sha256_hash": "...", "hmac_signature": "..."}
    """
    sha256_hash = compute_sha256(content)
    hmac_sig = compute_hmac_signature(content, secret_key)

    logger.debug(
        "document_signed",
        sha256_prefix=sha256_hash[:16],
        hmac_prefix=hmac_sig[:16],
    )

    return {
        "sha256_hash": sha256_hash,
        "hmac_signature": hmac_sig,
    }


def register_in_ledger(
    document_id: str,
    title: str,
    publisher: str,
    publication_date: date,
    evidence_tier: EvidenceTier,
    content: str,
    source_filename: str | None = None,
    source_url: str | None = None,
    total_chunks: int = 0,
    total_pages: int = 0,
    jurisdiction: str = "IN",
    version: float = 1.0,
    supersedes_doc_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> IngestionPayload:
    """
    Sign a document and register it in the PostgreSQL ingestion_ledger.

    This is the single entry point for recording a new document in the system.
    The document passes through the IngestionPayload validator before being persisted.

    Args:
        document_id: Unique document identifier.
        title: Document title.
        publisher: Publishing organization (e.g., "ICMR", "WHO").
        publication_date: Date of publication.
        evidence_tier: Clinical evidence tier (1=statutory, 4=observational).
        content: Full text content of the document.
        source_filename: Original filename.
        source_url: Source URL if applicable.
        total_chunks: Number of chunks generated.
        total_pages: Number of pages in original document.
        jurisdiction: Jurisdiction code (default "IN" for India).
        version: Document version.
        supersedes_doc_id: Document ID this supersedes (for versioning).
        metadata: Additional JSON metadata.

    Returns:
        Validated IngestionPayload object.

    Raises:
        ValueError: If the document fails validation.
        sqlalchemy.exc.IntegrityError: If document_id already exists.
    """
    # Sign the document
    signing = sign_document(content)

    # Validate through the Pydantic contract
    payload = IngestionPayload(
        document_id=document_id,
        title=title,
        publisher=publisher,
        jurisdiction=jurisdiction,
        publication_date=publication_date,
        version=version,
        supersedes_doc_id=supersedes_doc_id,
        is_active=True,
        evidence_tier=evidence_tier,
        content_raw=content,
        sha256_hash=signing["sha256_hash"],
        hmac_signature=signing["hmac_signature"],
        source_filename=source_filename,
        source_url=source_url,
        total_pages=total_pages,
        metadata=metadata or {},
    )

    # Persist to PostgreSQL
    with get_db_session() as session:
        session.execute(
            text("""
                INSERT INTO ingestion_ledger (
                    document_id, title, publisher, jurisdiction,
                    publication_date, version, supersedes_doc_id,
                    is_active, evidence_tier,
                    sha256_hash, hmac_signature,
                    source_filename, source_url,
                    total_chunks, total_pages, metadata
                ) VALUES (
                    :document_id, :title, :publisher, :jurisdiction,
                    :publication_date, :version, :supersedes_doc_id,
                    :is_active, :evidence_tier,
                    :sha256_hash, :hmac_signature,
                    :source_filename, :source_url,
                    :total_chunks, :total_pages, CAST(:metadata AS jsonb)
                )
                ON CONFLICT (document_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    publication_date = EXCLUDED.publication_date,
                    source_filename = EXCLUDED.source_filename,
                    source_url = EXCLUDED.source_url,
                    total_pages = EXCLUDED.total_pages,
                    sha256_hash = EXCLUDED.sha256_hash,
                    hmac_signature = EXCLUDED.hmac_signature,
                    total_chunks = EXCLUDED.total_chunks,
                    is_active = EXCLUDED.is_active
            """),
            {
                "document_id": payload.document_id,
                "title": payload.title,
                "publisher": payload.publisher,
                "jurisdiction": payload.jurisdiction,
                "publication_date": payload.publication_date,
                "version": payload.version,
                "supersedes_doc_id": payload.supersedes_doc_id,
                "is_active": payload.is_active,
                "evidence_tier": payload.evidence_tier.value,
                "sha256_hash": payload.sha256_hash,
                "hmac_signature": payload.hmac_signature,
                "source_filename": payload.source_filename,
                "source_url": payload.source_url,
                "total_chunks": total_chunks,
                "total_pages": payload.total_pages,
                "metadata": "{}",
            },
        )

    logger.info(
        "document_registered",
        document_id=document_id,
        evidence_tier=evidence_tier.label,
        sha256_prefix=signing["sha256_hash"][:16],
    )

    return payload
