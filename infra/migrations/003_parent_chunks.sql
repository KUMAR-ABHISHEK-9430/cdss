-- =============================================================================
-- Migration 003: Parent Chunk Store (PostgreSQL instead of Redis)
-- Stores parent chunks (1024-2048 tokens) linked to child chunks (child_chunks table, migration 006).
-- PostgreSQL handles this instead of Redis since we need persistence and
-- the access pattern is simple key-value lookup by parent_id.
-- =============================================================================

CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id           VARCHAR(255) PRIMARY KEY,
    document_id         VARCHAR(255) NOT NULL REFERENCES ingestion_ledger(document_id),
    chunk_index         INTEGER NOT NULL,
    content             TEXT NOT NULL,
    token_count         INTEGER NOT NULL,

    -- Metadata for traceability
    page_numbers        INTEGER[] DEFAULT '{}',
    section_title       TEXT,
    evidence_tier       SMALLINT NOT NULL CHECK (evidence_tier BETWEEN 1 AND 4),

    -- Metadata JSON for extensibility
    metadata            JSONB DEFAULT '{}'::jsonb,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(document_id, chunk_index)
);

-- Primary lookup pattern: fetch parent by ID (already covered by PK)

-- Secondary: fetch all parents for a document
CREATE INDEX IF NOT EXISTS idx_parent_chunks_document_id
    ON parent_chunks(document_id);

-- Lookup by evidence tier (for evidence-weighted retrieval)
CREATE INDEX IF NOT EXISTS idx_parent_chunks_evidence_tier
    ON parent_chunks(evidence_tier);

COMMENT ON TABLE parent_chunks IS
    'Stores parent chunks (1024-2048 tokens) for the parent-child retrieval strategy. '
    'Child chunks reference parent_id to fetch broader context for generation. '
    'Using PostgreSQL instead of Redis for persistence and simpler ops.';
