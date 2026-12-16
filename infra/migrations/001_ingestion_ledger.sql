-- =============================================================================
-- Migration 001: Ingestion Ledger
-- Tracks every document ingested into the system with cryptographic signing.
-- PostgreSQL is the single source of truth for ingestion audit.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE IF NOT EXISTS ingestion_ledger (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id         VARCHAR(255) NOT NULL UNIQUE,
    title               TEXT NOT NULL,
    publisher           VARCHAR(255) NOT NULL,
    jurisdiction        VARCHAR(10) NOT NULL DEFAULT 'IN',
    publication_date    DATE NOT NULL,
    version             FLOAT NOT NULL DEFAULT 1.0,
    supersedes_doc_id   VARCHAR(255) REFERENCES ingestion_ledger(document_id),
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,
    evidence_tier       SMALLINT NOT NULL CHECK (evidence_tier BETWEEN 1 AND 4),
    sha256_hash         VARCHAR(64) NOT NULL,
    hmac_signature      VARCHAR(128) NOT NULL,
    source_filename     TEXT,
    source_url          TEXT,
    total_chunks        INTEGER DEFAULT 0,
    total_pages         INTEGER DEFAULT 0,
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Metadata JSON for extensibility (ICD-10 codes, clinical topics, etc.)
    metadata            JSONB DEFAULT '{}'::jsonb
);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_ingestion_ledger_evidence_tier
    ON ingestion_ledger(evidence_tier);

CREATE INDEX IF NOT EXISTS idx_ingestion_ledger_is_active
    ON ingestion_ledger(is_active);

CREATE INDEX IF NOT EXISTS idx_ingestion_ledger_publication_date
    ON ingestion_ledger(publication_date DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_ledger_supersedes
    ON ingestion_ledger(supersedes_doc_id)
    WHERE supersedes_doc_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_ingestion_ledger_metadata
    ON ingestion_ledger USING gin(metadata);

-- Auto-update the updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

DROP TRIGGER IF EXISTS ingestion_ledger_updated_at ON ingestion_ledger;
CREATE TRIGGER ingestion_ledger_updated_at
    BEFORE UPDATE ON ingestion_ledger
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

COMMENT ON TABLE ingestion_ledger IS
    'Immutable audit trail of every document ingested into the clinical RAG system. '
    'Each row carries a SHA-256 hash and HMAC-SHA256 signature for tamper detection.';
