"""
Paragraph-Level Deduplication Engine — Phase 5 Task 5.1 / 5.9

Computes cryptographic SHA-256 hashes of text paragraphs/chunks during ingestion.
Filters out unchanged paragraphs when re-ingesting amended clinical documents,
saving embedding computation and preventing vector database index fragmentation.
"""

from __future__ import annotations

import hashlib
import re
from typing import Optional

import structlog

from src.models.ingestion import ChildChunk

logger = structlog.get_logger(__name__)


def compute_paragraph_hash(text: str) -> str:
    """
    Compute normalized SHA-256 hash for a text paragraph.
    Normalizes whitespace and converts to lower case for content-invariant hashing.
    """
    if not text:
        return ""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class ParagraphDeduplicator:
    """
    Tracks and filters paragraph-level content hashes across document ingestions.
    """

    def __init__(self, known_hashes: Optional[set[str]] = None) -> None:
        self.known_hashes: set[str] = set(known_hashes) if known_hashes else set()

    def add_hash(self, phash: str) -> None:
        """Register a known paragraph hash."""
        if phash:
            self.known_hashes.add(phash)

    def is_duplicate(self, text: str) -> bool:
        """Check if a paragraph's content hash is already registered."""
        phash = compute_paragraph_hash(text)
        return phash in self.known_hashes

    def filter_chunks(
        self,
        chunks: list[ChildChunk],
    ) -> tuple[list[ChildChunk], list[ChildChunk]]:
        """
        Partition chunks into new/modified chunks (to embed) and unchanged chunks (to reuse).

        Args:
            chunks: List of child chunks to evaluate.

        Returns:
            (to_embed, unchanged)
        """
        to_embed: list[ChildChunk] = []
        unchanged: list[ChildChunk] = []

        for chunk in chunks:
            phash = compute_paragraph_hash(chunk.content)
            if phash in self.known_hashes:
                unchanged.append(chunk)
            else:
                to_embed.append(chunk)
                self.known_hashes.add(phash)

        logger.info(
            "deduplication_filtering_completed",
            total_chunks=len(chunks),
            to_embed_count=len(to_embed),
            unchanged_count=len(unchanged),
            dedup_savings_pct=round((len(unchanged) / max(len(chunks), 1)) * 100, 1),
        )

        return to_embed, unchanged
