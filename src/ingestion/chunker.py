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

STW_MAX_CHILD_WORDS = 140
STW_CHILD_SIZE = 120
STW_CHILD_OVERLAP = 30


def stw_context_header(topic: str | None, diseases: list[str]) -> str:
    """Topic header prepended to STW chunks."""
    parts = []
    if topic:
        parts.append(f"ICMR STW: {topic}")
    extra = [d for d in diseases if not topic or d.lower() not in topic.lower()]
    if extra:
        parts.append("Conditions: " + ", ".join(extra[:6]))
    return " | ".join(parts)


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

    skipped_front_matter = 0
    current_topic: str | None = None
    current_diseases: list[str] = []

    for page in pages:
        page_text = page.text.strip()
        if not page_text:
            continue
        if page.is_front_matter:
            skipped_front_matter += 1
            continue

        # Continuation pages inherit the previous topic
        if page.title:
            current_topic = page.title
            current_diseases = list(page.diseases)
        elif page.diseases:
            current_diseases = list(page.diseases)
        topic = page.title or current_topic
        diseases = page.diseases or current_diseases
        page_disease = "; ".join(diseases) if diseases else disease

        section_title = f"{topic} (p. {page.page_number})" if topic else f"Page {page.page_number}"
        header = stw_context_header(topic, diseases)
        parent_text = f"{header}\n\n{page_text}" if header else page_text

        parent_id = _generate_parent_id(document_id, parent_idx)
        tokens = _count_tokens(page_text)

        parent = ParentChunk(
            parent_id=parent_id,
            document_id=document_id,
            chunk_index=parent_idx,
            content=parent_text,
            token_count=_count_tokens(parent_text),
            page_numbers=[page.page_number],
            section_title=section_title,
            evidence_tier=evidence_tier,
            metadata={"topic": topic, "diseases": diseases},
        )
        parent_chunks.append(parent)

        if tokens <= STW_MAX_CHILD_WORDS:
            child_texts = [page_text]
            overlap = 0
        else:
            child_texts = _sliding_window_split(page_text, STW_CHILD_SIZE, STW_CHILD_OVERLAP)
            overlap = STW_CHILD_OVERLAP

        for child_text in child_texts:
            content = f"{header}\n{child_text}" if header else child_text
            n_tokens = _count_tokens(content)
            child = ChildChunk(
                chunk_id=_generate_chunk_id(document_id, child_idx),
                parent_id=parent_id,
                document_id=document_id,
                content=content,
                token_count=min(n_tokens, 512),
                chunk_index=child_idx,
                overlap_tokens=overlap,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    parent_id=parent_id,
                    chunk_index=child_idx,
                    evidence_tier=evidence_tier,
                    source_type=source_type,
                    section=section_title,
                    disease=page_disease,
                    page_number=page.page_number,
                    token_count=min(n_tokens, 512),
                ),
            )
            child_chunks.append(child)
            child_idx += 1

        parent_idx += 1

    logger.info(
        "stw_chunked",
        document_id=document_id,
        pages=len(pages),
        skipped_front_matter=skipped_front_matter,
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
