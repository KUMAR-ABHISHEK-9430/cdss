-- Migration 006: child chunks with pgvector (dense) and tsvector (sparse) indexes

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS child_chunks (
    chunk_id            VARCHAR(64) PRIMARY KEY,
    parent_id           VARCHAR(255) NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
    document_id         VARCHAR(255) NOT NULL REFERENCES ingestion_ledger(document_id) ON DELETE CASCADE,
    chunk_index         INTEGER NOT NULL,
    content             TEXT NOT NULL,
    token_count         INTEGER NOT NULL,

    evidence_tier       SMALLINT NOT NULL CHECK (evidence_tier BETWEEN 1 AND 4),
    source_type         VARCHAR(32) NOT NULL,
    page_number         INTEGER,
    section             TEXT,
    disease             TEXT,
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,

    embedding           vector(768) NOT NULL,
    content_tsv         tsvector GENERATED ALWAYS AS (
                            to_tsvector('english', coalesce(section, '') || ' ' || content)
                        ) STORED,

    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_child_chunks_embedding_hnsw
    ON child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

CREATE INDEX IF NOT EXISTS idx_child_chunks_tsv
    ON child_chunks USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS idx_child_chunks_document_id ON child_chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_parent_id ON child_chunks(parent_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_active ON child_chunks(is_active) WHERE is_active = FALSE;
