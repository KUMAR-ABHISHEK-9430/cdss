-- =============================================================================
-- Migration 002: Dead Letter Queue (DLQ) Table
-- Every query that fails safety guardrails, hallucinates, or has low confidence
-- is routed here for clinical specialist review.
-- =============================================================================

CREATE TABLE IF NOT EXISTS clinical_rag_dlq (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),

    -- Original query details
    query_text          TEXT NOT NULL,
    query_hash          VARCHAR(64) NOT NULL,  -- SHA-256 of the sanitized query
    session_id          VARCHAR(255),
    user_id             VARCHAR(255),

    -- Failure classification
    failure_reason      VARCHAR(100) NOT NULL CHECK (failure_reason IN (
        'low_rerank_score',
        'nli_entailment_failure',
        'citation_validation_failure',
        'dosage_mismatch',
        'contradictory_evidence',
        'out_of_scope',
        'jailbreak_attempt',
        'phi_detected_in_output',
        'generation_timeout',
        'unknown'
    )),
    failure_details     JSONB DEFAULT '{}'::jsonb,

    -- Retrieval context at time of failure (for retrospective analysis)
    retrieved_chunks    JSONB DEFAULT '[]'::jsonb,
    max_rerank_score    FLOAT,
    nli_score           FLOAT,

    -- Generated response (if any, before rejection)
    generated_response  TEXT,

    -- Resolution tracking
    status              VARCHAR(20) NOT NULL DEFAULT 'pending' CHECK (status IN (
        'pending',
        'under_review',
        'resolved_valid',       -- Query was valid, knowledge base expanded
        'resolved_invalid',     -- Query was genuinely out of scope
        'escalated'
    )),
    reviewed_by         VARCHAR(255),
    review_notes        TEXT,
    resolved_at         TIMESTAMPTZ,

    -- Timestamps
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes for the HITL dashboard queries
CREATE INDEX IF NOT EXISTS idx_dlq_status
    ON clinical_rag_dlq(status);

CREATE INDEX IF NOT EXISTS idx_dlq_failure_reason
    ON clinical_rag_dlq(failure_reason);

CREATE INDEX IF NOT EXISTS idx_dlq_created_at
    ON clinical_rag_dlq(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_dlq_max_rerank_score
    ON clinical_rag_dlq(max_rerank_score)
    WHERE max_rerank_score IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_dlq_query_hash
    ON clinical_rag_dlq(query_hash);

-- Auto-update the updated_at timestamp
DROP TRIGGER IF EXISTS dlq_updated_at ON clinical_rag_dlq;
CREATE TRIGGER dlq_updated_at
    BEFORE UPDATE ON clinical_rag_dlq
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

COMMENT ON TABLE clinical_rag_dlq IS
    'Dead Letter Queue for clinical RAG queries that failed safety guardrails. '
    'Every refusal, low-confidence result, and hallucination is logged here for '
    'retrospective medical specialist review and knowledge base gap identification.';
