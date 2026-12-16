"""
Hierarchical Chunking Engine — Phase 2 Task 2.9

Two strategies based on document source:

  PubMed Strategy (XML articles):
    - Parent chunks = section-level (Abstract, Methods, Results, etc.)
    - Child chunks = sliding window (256 tokens, 50-token overlap)
    - Section heading prepended to each child for context

  STW Strategy (ICMR guideline PDFs):
    - Parent chunks = one page per chunk (STW docs are compact)
    - Child chunks = same as parent (page IS the chunk)
    - For very long pages, fall back to sliding window

All chunks link via parent_id for context expansion at retrieval time.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Optional

import structlog

from src.ingestion.chunking_config import (
    CHILD_OVERLAP,
    CHILD_SIZE,
    MAX_PARENT_TOKENS,
    MIN_PARENT_TOKENS,
)
from src.ingestion.document_converter import PageContent, ProcessedDocument
from src.models.ingestion import (
    ChildChunk,
    ChunkMetadata,
    EvidenceTier,
    ParentChunk,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Token counting (approximate — using whitespace split for speed;
# the embedding model's tokenizer can refine counts later)
# ---------------------------------------------------------------------------

def _count_tokens(text: str) -> int:
    """Approximate token count using whitespace splitting."""
    return len(text.split())


def _generate_chunk_id(document_id: str, chunk_index: int) -> str:
    """Generate a deterministic chunk ID."""
    raw = f"{document_id}:child:{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _generate_parent_id(document_id: str, parent_index: int) -> str:
    """Generate a deterministic parent chunk ID."""
    raw = f"{document_id}:parent:{parent_index}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Sliding Window Splitter
# ---------------------------------------------------------------------------

def _sliding_window_split(
    text: str,
    chunk_size: int = CHILD_SIZE,
    overlap: int = CHILD_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks of approximately chunk_size tokens.

    Args:
        text: Input text.
        chunk_size: Target tokens per chunk.
        overlap: Overlap tokens between consecutive chunks.

    Returns:
        List of chunk strings.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text] if words else []

    stride = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), stride):
        chunk_words = words[i:i + chunk_size]
        if chunk_words:
            chunks.append(" ".join(chunk_words))
        # Stop if we've captured everything
        if i + chunk_size >= len(words):
            break

    return chunks


# ---------------------------------------------------------------------------
# PubMed Chunking Strategy (Header-based sections)
# ---------------------------------------------------------------------------

def _extract_sections_from_markdown(text: str) -> list[tuple[str, str]]:
    """
    Extract sections from markdown text based on ## headers.

    Returns:
        List of (section_title, section_content) tuples.
    """
    sections = []
    current_title = ""
    current_lines: list[str] = []

    for line in text.split("\n"):
        # Check for markdown headers (## or #)
        header_match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if header_match:
            # Save previous section
            if current_lines:
                content = "\n".join(current_lines).strip()
                if content:
                    sections.append((current_title, content))
            current_title = header_match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    # Don't forget the last section
    if current_lines:
        content = "\n".join(current_lines).strip()
        if content:
            sections.append((current_title, content))

    return sections


def chunk_pubmed(
    doc: ProcessedDocument,
    document_id: str,
    evidence_tier: EvidenceTier,
    source_type: str = "pubmed",
    disease: str | None = None,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """
    Chunk a PubMed document using header-based section splitting.

    Strategy:
      - Each section (Abstract, Methods, etc.) becomes a parent chunk
      - Sections exceeding MAX_PARENT_TOKENS are sub-divided
      - Child chunks = sliding window within each parent
      - Section title is prepended to children for context

    Returns:
        (parent_chunks, child_chunks)
    """
    sections = _extract_sections_from_markdown(doc.full_text)
    if not sections:
        # Fallback: treat entire text as one section
        sections = [("Full Document", doc.full_text)]

    parent_chunks: list[ParentChunk] = []
    child_chunks: list[ChildChunk] = []
    parent_idx = 0
    child_idx = 0

    for section_title, section_text in sections:
        tokens = _count_tokens(section_text)

        if tokens < MIN_PARENT_TOKENS:
            # Small section: parent == child (single chunk)
            parent_id = _generate_parent_id(document_id, parent_idx)
            context_text = f"Topic: {section_title}\n{section_text}" if section_title else section_text

            parent = ParentChunk(
                parent_id=parent_id,
                document_id=document_id,
                chunk_index=parent_idx,
                content=context_text,
                token_count=_count_tokens(context_text),
                section_title=section_title or None,
                evidence_tier=evidence_tier,
            )
            parent_chunks.append(parent)

            child = ChildChunk(
                chunk_id=_generate_chunk_id(document_id, child_idx),
                parent_id=parent_id,
                document_id=document_id,
                content=context_text,
                token_count=_count_tokens(context_text),
                chunk_index=child_idx,
                overlap_tokens=0,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    parent_id=parent_id,
                    chunk_index=child_idx,
                    evidence_tier=evidence_tier,
                    source_type=source_type,
                    section=section_title or None,
                    disease=disease,
                    token_count=_count_tokens(context_text),
                ),
            )
            child_chunks.append(child)
            parent_idx += 1
            child_idx += 1

        elif tokens > MAX_PARENT_TOKENS:
            # Large section: sub-divide into parent blocks, then child-split each
            sub_texts = _sliding_window_split(section_text, MAX_PARENT_TOKENS, overlap=100)
            for sub_i, sub_text in enumerate(sub_texts):
                parent_id = _generate_parent_id(document_id, parent_idx)
                part_label = f"{section_title} (Part {sub_i + 1})" if section_title else f"Part {sub_i + 1}"
                context_text = f"Topic: {part_label}\n{sub_text}"

                parent = ParentChunk(
                    parent_id=parent_id,
                    document_id=document_id,
                    chunk_index=parent_idx,
                    content=context_text,
                    token_count=_count_tokens(context_text),
                    section_title=part_label,
                    evidence_tier=evidence_tier,
                )
                parent_chunks.append(parent)

                # Child-split this parent
                child_texts = _sliding_window_split(context_text, CHILD_SIZE, CHILD_OVERLAP)
                for child_text in child_texts:
                    child = ChildChunk(
                        chunk_id=_generate_chunk_id(document_id, child_idx),
                        parent_id=parent_id,
                        document_id=document_id,
                        content=child_text,
                        token_count=_count_tokens(child_text),
                        chunk_index=child_idx,
                        overlap_tokens=CHILD_OVERLAP,
                        metadata=ChunkMetadata(
                            document_id=document_id,
                            parent_id=parent_id,
                            chunk_index=child_idx,
                            evidence_tier=evidence_tier,
                            source_type=source_type,
                            section=part_label,
                            disease=disease,
                            token_count=_count_tokens(child_text),
                        ),
                    )
                    child_chunks.append(child)
                    child_idx += 1
                parent_idx += 1

        else:
            # Normal section: one parent, sliding-window children
            parent_id = _generate_parent_id(document_id, parent_idx)
            context_text = f"Topic: {section_title}\n{section_text}" if section_title else section_text

            parent = ParentChunk(
                parent_id=parent_id,
                document_id=document_id,
                chunk_index=parent_idx,
                content=context_text,
                token_count=_count_tokens(context_text),
                section_title=section_title or None,
                evidence_tier=evidence_tier,
            )
            parent_chunks.append(parent)

            child_texts = _sliding_window_split(context_text, CHILD_SIZE, CHILD_OVERLAP)
            for child_text in child_texts:
                child = ChildChunk(
                    chunk_id=_generate_chunk_id(document_id, child_idx),
                    parent_id=parent_id,
                    document_id=document_id,
                    content=child_text,
                    token_count=_count_tokens(child_text),
                    chunk_index=child_idx,
                    overlap_tokens=CHILD_OVERLAP,
                    metadata=ChunkMetadata(
                        document_id=document_id,
                        parent_id=parent_id,
                        chunk_index=child_idx,
                        evidence_tier=evidence_tier,
                        source_type=source_type,
                        section=section_title or None,
                        disease=disease,
                        token_count=_count_tokens(child_text),
                    ),
                )
                child_chunks.append(child)
                child_idx += 1
            parent_idx += 1

    logger.info(
        "pubmed_chunked",
        document_id=document_id,
        sections=len(sections),
        parent_chunks=len(parent_chunks),
        child_chunks=len(child_chunks),
    )

    return parent_chunks, child_chunks


# ---------------------------------------------------------------------------
# STW Chunking Strategy (Page-based — one page = one chunk)
# ---------------------------------------------------------------------------

def chunk_stw(
    doc: ProcessedDocument,
    document_id: str,
    evidence_tier: EvidenceTier,
    source_type: str = "stw",
    disease: str | None = None,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """
    Chunk an STW (Standard Treatment Workflow) document using page-based strategy.

    Strategy:
      - Each page becomes one parent chunk (STW pages are compact)
      - For pages within token limits: parent == child
      - For unusually long pages: sliding window split into children

    Returns:
        (parent_chunks, child_chunks)
    """
    parent_chunks: list[ParentChunk] = []
    child_chunks: list[ChildChunk] = []
    parent_idx = 0
    child_idx = 0

    pages = doc.pages
    if not pages:
        # Fallback: use full text as single chunk
        pages = [PageContent(page_number=1, text=doc.full_text)]

    for page in pages:
        page_text = page.text.strip()
        if not page_text:
            continue

        parent_id = _generate_parent_id(document_id, parent_idx)
        tokens = _count_tokens(page_text)

        parent = ParentChunk(
            parent_id=parent_id,
            document_id=document_id,
            chunk_index=parent_idx,
            content=page_text,
            token_count=tokens,
            page_numbers=[page.page_number],
            section_title=f"Page {page.page_number}",
            evidence_tier=evidence_tier,
        )
        parent_chunks.append(parent)

        # A child chunk must not exceed 512 tokens (PubMedBERT / embedding model limit)
        if tokens <= 512:
            # Page fits in a single child chunk: parent == child
            child = ChildChunk(
                chunk_id=_generate_chunk_id(document_id, child_idx),
                parent_id=parent_id,
                document_id=document_id,
                content=page_text,
                token_count=tokens,
                chunk_index=child_idx,
                overlap_tokens=0,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    parent_id=parent_id,
                    chunk_index=child_idx,
                    evidence_tier=evidence_tier,
                    source_type=source_type,
                    section=f"Page {page.page_number}",
                    disease=disease,
                    page_number=page.page_number,
                    token_count=tokens,
                ),
            )
            child_chunks.append(child)
            child_idx += 1
        else:
            # Long page: sliding window split
            child_texts = _sliding_window_split(page_text, CHILD_SIZE, CHILD_OVERLAP)
            for child_text in child_texts:
                child = ChildChunk(
                    chunk_id=_generate_chunk_id(document_id, child_idx),
                    parent_id=parent_id,
                    document_id=document_id,
                    content=child_text,
                    token_count=_count_tokens(child_text),
                    chunk_index=child_idx,
                    overlap_tokens=CHILD_OVERLAP,
                    metadata=ChunkMetadata(
                        document_id=document_id,
                        parent_id=parent_id,
                        chunk_index=child_idx,
                        evidence_tier=evidence_tier,
                        source_type=source_type,
                        section=f"Page {page.page_number}",
                        disease=disease,
                        page_number=page.page_number,
                        token_count=_count_tokens(child_text),
                    ),
                )
                child_chunks.append(child)
                child_idx += 1

        parent_idx += 1

    logger.info(
        "stw_chunked",
        document_id=document_id,
        pages=len(pages),
        parent_chunks=len(parent_chunks),
        child_chunks=len(child_chunks),
    )

    return parent_chunks, child_chunks


# ---------------------------------------------------------------------------
# Public API — Auto-select strategy
# ---------------------------------------------------------------------------

def chunk_document(
    doc: ProcessedDocument,
    document_id: str,
    evidence_tier: EvidenceTier,
    source_type: str,
    disease: str | None = None,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """
    Chunk a document using the appropriate strategy.

    Automatically selects:
      - PubMed strategy for XML/pubmed source_type
      - STW strategy for PDF/stw/cdsco/nlem source_type

    Returns:
        (parent_chunks, child_chunks)
    """
    if source_type == "pubmed" or doc.format_type == "xml":
        return chunk_pubmed(doc, document_id, evidence_tier, source_type, disease)
    else:
        return chunk_stw(doc, document_id, evidence_tier, source_type, disease)
