-- Migration 008: cache of audited answers (keyed by scrubbed query + config, tied to KB version)

CREATE TABLE IF NOT EXISTS query_cache (
    cache_key           VARCHAR(64) PRIMARY KEY,
    kb_version          VARCHAR(32) NOT NULL,
    response            JSONB NOT NULL,
    hit_count           INTEGER NOT NULL DEFAULT 0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at          TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_query_cache_expires_at ON query_cache(expires_at);
