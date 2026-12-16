"""
Parent Chunk Fetcher & Provenance Assembly — Phase 3 Task 3.7

Implements the "Child retrieves, Parent answers" pattern:
  - Fetches the expanded parent chunk (300-1200 tokens) from PostgreSQL
    for each winning child chunk
  - Deduplicates parents so multiple child hits from the same section
    don't duplicate context in LLM prompt
  - Assembles structured citation tags and clinical provenance metadata
"""

from __future__ import annotations

from typing import Optional

import structlog

from src.ingestion.parent_store import fetch_parent_chunks_batch
from src.models.ingestion import EvidenceTier, ParentChunk
from src.models.retrieval import RetrievedParent, ScoredChunk

logger = structlog.get_logger(__name__)


def format_citation_tag(
    source_type: str,
    document_id: str,
    section_title: Optional[str] = None,
    page_numbers: Optional[list[int]] = None,
) -> str:
    """
    Format standard citation string:
    [SOURCE_ID: SOURCE_TYPE_DOCID | SECTION | Page X-Y]
    """
    short_doc = document_id[:8] if len(document_id) >= 8 else document_id
    src_label = source_type.upper()

    parts = [f"SOURCE_ID: {src_label}_{short_doc}"]

    if section_title and section_title.strip():
        # Limit section title length for clean citations
        sec = section_title.strip()
        if len(sec) > 40:
            sec = sec[:37] + "..."
        parts.append(sec)

    if page_numbers:
        if len(page_numbers) == 1:
            parts.append(f"Page {page_numbers[0]}")
        else:
            sorted_pages = sorted(page_numbers)
            parts.append(f"Pages {sorted_pages[0]}-{sorted_pages[-1]}")

    return f"[{' | '.join(parts)}]"


def fetch_and_assemble_parents(
    top_children: list[ScoredChunk],
    parent_map_override: Optional[dict[str, ParentChunk]] = None,
) -> list[RetrievedParent]:
    """
    Fetch parent chunks for winning child chunks and construct RetrievedParent models.

    Args:
        top_children: Ranked list of winning child chunks.
        parent_map_override: Optional in-memory mapping for unit tests/mocks.

    Returns:
        Deduplicated list of RetrievedParent objects sorted by relevance.
    """
    if not top_children:
        return []

    # Collect unique parent_ids maintaining order of first appearance
    parent_id_order: list[str] = []
    children_by_parent: dict[str, list[ScoredChunk]] = {}

    for child in top_children:
        pid = child.parent_id
        if pid not in children_by_parent:
            children_by_parent[pid] = []
            parent_id_order.append(pid)
        children_by_parent[pid].append(child)

    # Fetch parent chunks from PostgreSQL or use override
    if parent_map_override is not None:
        parent_records = parent_map_override
    else:
        parent_records = fetch_parent_chunks_batch(parent_id_order)

    retrieved_parents: list[RetrievedParent] = []

    for pid in parent_id_order:
        matched_kids = children_by_parent[pid]
        best_child = matched_kids[0]

        parent_record = parent_records.get(pid)
        if parent_record is not None:
            content = parent_record.content
            token_count = parent_record.token_count
            pages = parent_record.page_numbers
            section = parent_record.section_title
            tier = parent_record.evidence_tier
            doc_id = parent_record.document_id
            meta = parent_record.metadata or {}
        else:
            # Fallback if parent chunk was missing from DB (e.g. partial ingestion)
            logger.warning("parent_chunk_missing_from_db", parent_id=pid)
            content = best_child.content
            token_count = len(best_child.content.split())
            pages = [best_child.page_number] if best_child.page_number is not None else []
            section = best_child.section
            tier = best_child.evidence_tier
            doc_id = best_child.document_id
            meta = {}

        source_type = best_child.source_type
        citation = format_citation_tag(
            source_type=source_type,
            document_id=doc_id,
            section_title=section,
            page_numbers=pages,
        )

        max_child_score = max(c.final_score for c in matched_kids)

        retrieved_parents.append(
            RetrievedParent(
                parent_id=pid,
                document_id=doc_id,
                content=content,
                token_count=token_count,
                page_numbers=pages,
                section_title=section,
                evidence_tier=tier,
                citation_tag=citation,
                source_filename=meta.get("source_filename"),
                sha256_hash=meta.get("sha256_hash"),
                matched_children=matched_kids,
                final_score=max_child_score,
            )
        )

    # Sort parents descending by highest matched child score
    retrieved_parents.sort(key=lambda p: p.final_score, reverse=True)

    logger.info(
        "parents_assembled",
        total_children=len(top_children),
        unique_parents=len(retrieved_parents),
        top_parent_id=retrieved_parents[0].parent_id if retrieved_parents else None,
    )

    return retrieved_parents
