"""
Ingestion Pipeline Orchestrator — Phase 2

End-to-end document ingestion with sequential model loading:

  Stage 1: CONVERT  — Load Docling → extract text/tables → UNLOAD Docling
  Stage 2: SCRUB    — Load Presidio (lightweight) → remove PHI → keep loaded
  Stage 3: SIGN     — SHA-256 + HMAC (no model needed)
  Stage 4: CHUNK    — Split into parent/child chunks (no model needed)
  Stage 5: EMBED    — Load PubMedBERT → encode chunks → UNLOAD PubMedBERT
  Stage 6: PERSIST  — Store parents, then upsert embedded children (pgvector)

With sequential loading, models are unloaded between stages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory, log_memory_usage
from src.models.ingestion import ChildChunk, EvidenceTier, ParentChunk

logger = structlog.get_logger(__name__)

PUBLISHED_SOURCE_TYPES = {"stw", "pubmed", "nlem", "cdsco", "who"}


@dataclass
class IngestionRequest:
    """Configuration for ingesting a single document."""
    file_path: str
    document_id: str
    title: str
    publisher: str
    publication_date: date
    evidence_tier: EvidenceTier
    source_type: str  # 'stw', 'pubmed', 'cdsco', 'nlem'
    disease: str | None = None
    source_url: str | None = None
    jurisdiction: str = "IN"
    version: float = 1.0
    supersedes_doc_id: str | None = None
    skip_phi_scrub: bool = False
    phi_profile: str | None = None
    skip_embedding: bool = False
    dry_run: bool = False
    use_document_metadata: bool = False


@dataclass
class IngestionResult:
    """Result of ingesting a document."""
    document_id: str
    success: bool
    parent_chunks: int = 0
    child_chunks: int = 0
    vectors_stored: int = 0
    phi_detections: int = 0
    total_pages: int = 0
    text_length: int = 0
    error: str | None = None


def ingest_document(request: IngestionRequest) -> IngestionResult:
    """
    Ingest a single document through the full pipeline.

    This is the primary entry point for document ingestion.
    Models are loaded sequentially to minimize peak memory usage.

    Args:
        request: IngestionRequest with document metadata and file path.

    Returns:
        IngestionResult with counts and status.
    """
    logger.info(
        "ingestion_started",
        document_id=request.document_id,
        source_type=request.source_type,
        file=request.file_path,
    )

    try:
        # ===============================================================
        # Stage 1: CONVERT — Extract text from document
        # ===============================================================
        logger.info("stage_1_convert", document_id=request.document_id)

        file_path = Path(request.file_path)
        suffix = file_path.suffix.lower()

        if suffix == ".xml" or request.source_type == "pubmed":
            # PubMed XML — lightweight parsing
            from src.ingestion.document_converter import convert_pubmed_xml
            processed_doc = convert_pubmed_xml(file_path)
        elif suffix == ".json" or (request.source_type == "stw" and suffix == ".json"):
            # Pre-extracted STW JSON — page-structured OCR
            from src.ingestion.document_converter import convert_stw_json
            processed_doc = convert_stw_json(file_path)
        elif suffix == ".md":
            # Markdown file
            from src.ingestion.document_converter import convert_stw_markdown
            processed_doc = convert_stw_markdown(file_path)
        else:
            # PDF or images — use Docling with EasyOCR (loads heavy models)
            from src.ingestion.document_converter import DocumentConverterService

            converter = DocumentConverterService()
            try:
                processed_doc = converter.convert_pdf(file_path)
            finally:
                # UNLOAD Docling to free RAM for next stage
                converter.unload()
                logger.info("stage_1_models_unloaded")

        full_text = processed_doc.full_text

        if request.use_document_metadata:
            doc_meta = processed_doc.metadata or {}
            if doc_meta.get("title") and doc_meta["title"] != "Untitled":
                request.title = str(doc_meta["title"])[:1000]
            year = doc_meta.get("publication_year")
            if isinstance(year, int) and 1900 < year <= date.today().year + 1:
                request.publication_date = date(year, 1, 1)

        # ===============================================================
        # Stage 2: SCRUB — Remove PHI
        # ===============================================================
        phi_detections = []
        if not request.skip_phi_scrub:
            logger.info("stage_2_phi_scrub", document_id=request.document_id)

            from src.safety.phi_scrubber import (
                get_phi_scrubber,
                initialize_indian_clinical_anonymizer,
                scrub_phi_safely,
            )

            sequential = settings.ingestion.sequential_model_loading

            profile = request.phi_profile or (
                "published" if request.source_type in PUBLISHED_SOURCE_TYPES else "clinical_note"
            )
            analyzer, anonymizer = (
                initialize_indian_clinical_anonymizer() if sequential else get_phi_scrubber()
            )
            try:
                if len(processed_doc.pages) > 1:
                    all_detections = []
                    for page in processed_doc.pages:
                        if page.text.strip():
                            page.text, page_dets = scrub_phi_safely(
                                page.text, analyzer, anonymizer, profile=profile
                            )
                            all_detections.extend(page_dets)
                    phi_detections = all_detections
                    # Reconstruct full_text from scrubbed pages to maintain consistency
                    full_text = "\n\n".join(f"## Page {p.page_number}\n{p.text}" for p in processed_doc.pages)
                    processed_doc.full_text = full_text
                else:
                    full_text, phi_detections = scrub_phi_safely(
                        full_text, analyzer, anonymizer, profile=profile,
                    )
                    if processed_doc.pages:
                        processed_doc.pages[0].text = full_text
                    processed_doc.full_text = full_text

                if phi_detections:
                    logger.warning(
                        "phi_detected_and_scrubbed",
                        document_id=request.document_id,
                        count=len(phi_detections),
                    )
            finally:
                if sequential:
                    # UNLOAD Presidio / spaCy to free RAM before embedding
                    del analyzer
                    del anonymizer
                    free_memory()
                    logger.info("stage_2_models_unloaded")

        # ===============================================================
        # Stage 3: SIGN — Cryptographic signing & ledger registration
        # ===============================================================
        logger.info("stage_3_sign", document_id=request.document_id)

        from src.ingestion.crypto_signing import register_in_ledger

        if not request.dry_run:
            register_in_ledger(
                document_id=request.document_id,
                title=request.title,
                publisher=request.publisher,
                publication_date=request.publication_date,
                evidence_tier=request.evidence_tier,
                content=full_text,
                source_filename=file_path.name,
                source_url=request.source_url,
                total_pages=processed_doc.total_pages,
                jurisdiction=request.jurisdiction,
                version=request.version,
                supersedes_doc_id=request.supersedes_doc_id,
            )

        # ===============================================================
        # Stage 4: CHUNK — Split into parent/child chunks
        # ===============================================================
        logger.info("stage_4_chunk", document_id=request.document_id)

        from src.ingestion.chunker import chunk_document

        parent_chunks, child_chunks = chunk_document(
            doc=processed_doc,
            document_id=request.document_id,
            evidence_tier=request.evidence_tier,
            source_type=request.source_type,
            disease=request.disease,
        )

        # ===============================================================
        # Stage 5 + 6: store parents (FK target), embed and store children
        # ===============================================================
        from src.ingestion.parent_store import store_parent_chunks

        for parent in parent_chunks:
            parent.metadata.setdefault("source_filename", file_path.name)
            parent.metadata.setdefault("document_title", request.title)
            if request.source_url:
                parent.metadata.setdefault("source_url", request.source_url)

        if not request.dry_run:
            store_parent_chunks(parent_chunks)

        vectors_stored = 0
        if not request.skip_embedding and not request.dry_run and child_chunks:
            logger.info(
                "stage_5_embed",
                document_id=request.document_id,
                chunks=len(child_chunks),
            )

            from src.infra.vector_store import get_vector_store
            from src.ingestion.embedder import get_embedding_service, upsert_chunks

            embedding_service = get_embedding_service()
            try:
                embedded = embedding_service.embed_chunks(child_chunks)
                logger.info("stage_6_persist", document_id=request.document_id)
                get_vector_store().delete_document(request.document_id)
                vectors_stored = upsert_chunks(embedded)
            finally:
                if settings.ingestion.sequential_model_loading:
                    embedding_service.unload()
                    logger.info("stage_5_models_unloaded")

        # Update chunk count and retire any superseded version
        if not request.dry_run:
            _update_chunk_count(request.document_id, len(child_chunks))
            if request.supersedes_doc_id:
                from src.ingestion.invalidation import process_superseded_document

                process_superseded_document(request.document_id, request.supersedes_doc_id)

        result = IngestionResult(
            document_id=request.document_id,
            success=True,
            parent_chunks=len(parent_chunks),
            child_chunks=len(child_chunks),
            vectors_stored=vectors_stored,
            phi_detections=len(phi_detections),
            total_pages=processed_doc.total_pages,
            text_length=len(full_text),
        )

        logger.info(
            "ingestion_complete",
            **{k: v for k, v in result.__dict__.items() if v is not None},
        )
        return result

    except Exception as e:
        logger.error(
            "ingestion_failed",
            document_id=request.document_id,
            error=str(e),
            exc_info=True,
        )
        return IngestionResult(
            document_id=request.document_id,
            success=False,
            error=str(e),
        )


def ingest_batch(requests: list[IngestionRequest]) -> list[IngestionResult]:
    """
    Ingest a batch of documents sequentially.

    Each document goes through the full pipeline independently,
    with model memory freed between documents.

    Args:
        requests: List of IngestionRequest objects.

    Returns:
        List of IngestionResult objects (one per document).
    """
    results = []
    total = len(requests)

    for i, request in enumerate(requests, 1):
        logger.info(
            "batch_progress",
            current=i,
            total=total,
            document_id=request.document_id,
        )
        result = ingest_document(request)
        results.append(result)

        # Force cleanup between documents
        free_memory()

    succeeded = sum(1 for r in results if r.success)
    failed = sum(1 for r in results if not r.success)

    logger.info(
        "batch_ingestion_complete",
        total=total,
        succeeded=succeeded,
        failed=failed,
    )

    return results


def _update_chunk_count(document_id: str, chunk_count: int) -> None:
    """Update the total_chunks count in the ingestion ledger."""
    try:
        from sqlalchemy import text as sql_text
        from src.infra.database import get_db_session

        with get_db_session() as session:
            session.execute(
                sql_text(
                    "UPDATE ingestion_ledger SET total_chunks = :count "
                    "WHERE document_id = :doc_id"
                ),
                {"count": chunk_count, "doc_id": document_id},
            )
    except Exception as e:
        logger.warning("chunk_count_update_failed", document_id=document_id, error=str(e))
