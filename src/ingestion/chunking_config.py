"""
Chunking Constants & Strategy Configuration

These constants define the parent-child hierarchical chunking strategy
used throughout the ingestion pipeline.

Strategy:
  - PubMed data: Paragraph-level (header-based) chunking for parents,
    sliding window chunking for children.
  - STW data: Section-level chunking for parents, sliding window for children.

Parent chunks are stored in PostgreSQL (parent_chunks table).
Child chunks are embedded and stored in Qdrant (clinical_chunks collection).
"""

from __future__ import annotations

# =============================================================================
# Parent Chunk Configuration
# =============================================================================

# Minimum tokens for a section to become its own parent chunk.
# Sections below this threshold are merged with adjacent sections
# or treated as parent == child (single chunk).
MIN_PARENT_TOKENS: int = 300

# Maximum tokens for a parent chunk.
# Sections exceeding this are sub-divided into logical blocks
# (e.g., Parent_Part_1, Parent_Part_2) with heading prepended.
MAX_PARENT_TOKENS: int = 1200


# =============================================================================
# Child Chunk Configuration
# =============================================================================

# Size of each child chunk in tokens.
# These get embedded by bge-large-en-v1.5 and stored in Qdrant.
CHILD_SIZE: int = 256

# Overlap between consecutive child chunks in tokens.
# Ensures context continuity across chunk boundaries.
CHILD_OVERLAP: int = 50


# =============================================================================
# Derived Constants
# =============================================================================

# Effective stride (non-overlapping portion of each child chunk)
CHILD_STRIDE: int = CHILD_SIZE - CHILD_OVERLAP  # 206 tokens


# =============================================================================
# Chunking Strategy Documentation
# =============================================================================
"""
Chunking Strategy:

    def chunk_section(section_heading: str, section_text: str):
        tokens = count_tokens(section_text)
        
        # 1. Under-sized Section: Merge or treat parent == child
        if tokens < MIN_PARENT_TOKENS:
            return create_single_chunk(section_heading, section_text)
            
        # 2. Over-sized Section: Sub-divide parent into logical blocks
        elif tokens > MAX_PARENT_TOKENS:
            # Split parent into Parent_Part_1, Parent_Part_2 (~1000 tokens each)
            # Prepend the section heading to every sub-parent to preserve context
            parent_blocks = split_into_subparents(
                section_heading, section_text, max_size=MAX_PARENT_TOKENS
            )
        else:
            parent_blocks = [(section_heading, section_text)]
            
        # 3. Recursive Child Splitting bounded within each Parent block
        for p_id, (heading, p_text) in enumerate(parent_blocks):
            children = recursive_token_split(
                text=f"Topic: {heading}\\n{p_text}",
                chunk_size=CHILD_SIZE,
                chunk_overlap=CHILD_OVERLAP
            )
            save_to_qdrant_and_postgres(parent_text=p_text, child_vectors=children)

Notes:
  - PubMed XML: paragraph-level (header-based) chunking for parent,
    sliding window for child.
  - STW JSON/MD: section-level chunking for parent, sliding window for child.
  - Section headings are ALWAYS prepended to child chunks for context.
"""
