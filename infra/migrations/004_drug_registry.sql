-- =============================================================================
-- Migration 004: Drug Registry
-- Structured storage for NLEM 2022, CDSCO approved drugs, and banned FDCs.
-- Primary store for NLEM 2022, CDSCO approved drugs, and banned FDCs.
-- =============================================================================

CREATE TABLE IF NOT EXISTS drug_registry (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    generic_name        TEXT NOT NULL,
    brand_names         TEXT[] DEFAULT '{}',
    atc_code            VARCHAR(10),
    molecule            TEXT,

    -- NLEM 2022 classification
    is_essential        BOOLEAN DEFAULT FALSE,
    nlem_category       VARCHAR(100),

    -- CDSCO status
    cdsco_status        VARCHAR(50) CHECK (cdsco_status IN (
        'approved', 'banned', 'restricted', 'withdrawn', 'unknown'
    )) DEFAULT 'unknown',
    ban_notification    TEXT,
    ban_date            DATE,

    -- Clinical metadata
    therapeutic_class   TEXT,
    indications         TEXT[] DEFAULT '{}',
    contraindications   TEXT[] DEFAULT '{}',
    dosage_forms        TEXT[] DEFAULT '{}',

    -- Source tracking
    source_document     VARCHAR(255),
    source_url          TEXT,

    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_drug_registry_generic_name
    ON drug_registry(generic_name);

CREATE INDEX IF NOT EXISTS idx_drug_registry_atc_code
    ON drug_registry(atc_code)
    WHERE atc_code IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_drug_registry_is_essential
    ON drug_registry(is_essential);

CREATE INDEX IF NOT EXISTS idx_drug_registry_cdsco_status
    ON drug_registry(cdsco_status);

CREATE INDEX IF NOT EXISTS idx_drug_registry_brand_names
    ON drug_registry USING gin(brand_names);

-- Auto-update
DROP TRIGGER IF EXISTS drug_registry_updated_at ON drug_registry;
CREATE TRIGGER drug_registry_updated_at
    BEFORE UPDATE ON drug_registry
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

COMMENT ON TABLE drug_registry IS
    'Primary store for NLEM 2022 essential medicines and CDSCO drug approval status. '
    'Provides drug lookup, interaction queries, and generic substitution checks.';
