-- =============================================================================
-- Migration 005: Knowledge Graph Tables (PostgreSQL replaces Neo4j)
-- Implements drug-condition-symptom relationships using relational tables,
-- ltree for hierarchical ontologies (SNOMED CT), and JSONB for flexible edges.
-- Uses recursive CTEs for graph traversal instead of Cypher queries.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS "ltree";

-- ---------------------------------------------------------------------------
-- Medical Conditions / Diseases
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS conditions (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name                TEXT NOT NULL UNIQUE,
    synonyms            TEXT[] DEFAULT '{}',
    icd10_code          VARCHAR(10),
    snomed_concept_id   VARCHAR(20),
    snomed_path         LTREE,           -- Hierarchical path e.g. 'disease.infectious.bacterial.tuberculosis'
    description         TEXT,
    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_conditions_name ON conditions(name);
CREATE INDEX IF NOT EXISTS idx_conditions_icd10 ON conditions(icd10_code) WHERE icd10_code IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_conditions_snomed ON conditions(snomed_concept_id) WHERE snomed_concept_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_conditions_snomed_path ON conditions USING gist(snomed_path) WHERE snomed_path IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_conditions_synonyms ON conditions USING gin(synonyms);

-- ---------------------------------------------------------------------------
-- Symptoms
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS symptoms (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name                TEXT NOT NULL UNIQUE,
    synonyms            TEXT[] DEFAULT '{}',
    snomed_concept_id   VARCHAR(20),
    body_system         VARCHAR(100),
    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_symptoms_name ON symptoms(name);
CREATE INDEX IF NOT EXISTS idx_symptoms_snomed ON symptoms(snomed_concept_id) WHERE snomed_concept_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- Molecules (Active Pharmaceutical Ingredients)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS molecules (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name                TEXT NOT NULL UNIQUE,
    cas_number          VARCHAR(20),
    atc_code            VARCHAR(10),
    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_molecules_name ON molecules(name);

-- ---------------------------------------------------------------------------
-- Relationships: Drug <-> Condition (TREATS / CONTRAINDICATED)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS drug_condition_relations (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    drug_id             UUID NOT NULL REFERENCES drug_registry(id) ON DELETE CASCADE,
    condition_id        UUID NOT NULL REFERENCES conditions(id) ON DELETE CASCADE,
    relation_type       VARCHAR(30) NOT NULL CHECK (relation_type IN (
        'treats', 'contraindicated', 'off_label', 'adjunct'
    )),
    evidence_tier       SMALLINT CHECK (evidence_tier BETWEEN 1 AND 4),
    dosage_info         TEXT,
    source_guideline    VARCHAR(255),
    severity            VARCHAR(20),        -- For contraindications: minor/moderate/major/absolute
    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(drug_id, condition_id, relation_type)
);

CREATE INDEX IF NOT EXISTS idx_dcr_drug ON drug_condition_relations(drug_id);
CREATE INDEX IF NOT EXISTS idx_dcr_condition ON drug_condition_relations(condition_id);
CREATE INDEX IF NOT EXISTS idx_dcr_type ON drug_condition_relations(relation_type);

-- ---------------------------------------------------------------------------
-- Relationships: Drug <-> Drug (INTERACTIONS)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS drug_drug_interactions (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    drug_a_id           UUID NOT NULL REFERENCES drug_registry(id) ON DELETE CASCADE,
    drug_b_id           UUID NOT NULL REFERENCES drug_registry(id) ON DELETE CASCADE,
    severity            VARCHAR(20) NOT NULL CHECK (severity IN (
        'minor', 'moderate', 'major', 'contraindicated'
    )),
    mechanism           TEXT,
    clinical_significance TEXT,
    source              VARCHAR(255),
    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Ensure no duplicate pairs (regardless of order)
    UNIQUE(drug_a_id, drug_b_id),
    CHECK (drug_a_id < drug_b_id)  -- Canonical ordering
);

CREATE INDEX IF NOT EXISTS idx_ddi_drug_a ON drug_drug_interactions(drug_a_id);
CREATE INDEX IF NOT EXISTS idx_ddi_drug_b ON drug_drug_interactions(drug_b_id);
CREATE INDEX IF NOT EXISTS idx_ddi_severity ON drug_drug_interactions(severity);

-- ---------------------------------------------------------------------------
-- Relationships: Drug <-> Molecule (CONTAINS)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS drug_molecule_relations (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    drug_id             UUID NOT NULL REFERENCES drug_registry(id) ON DELETE CASCADE,
    molecule_id         UUID NOT NULL REFERENCES molecules(id) ON DELETE CASCADE,
    strength            VARCHAR(50),
    unit                VARCHAR(20),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(drug_id, molecule_id)
);

-- ---------------------------------------------------------------------------
-- Relationships: Condition <-> Symptom (HAS_SYMPTOM)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS condition_symptom_relations (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    condition_id        UUID NOT NULL REFERENCES conditions(id) ON DELETE CASCADE,
    symptom_id          UUID NOT NULL REFERENCES symptoms(id) ON DELETE CASCADE,
    frequency           VARCHAR(20) CHECK (frequency IN ('common', 'uncommon', 'rare')),
    specificity         VARCHAR(20) CHECK (specificity IN ('high', 'moderate', 'low')),
    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(condition_id, symptom_id)
);

CREATE INDEX IF NOT EXISTS idx_csr_condition ON condition_symptom_relations(condition_id);
CREATE INDEX IF NOT EXISTS idx_csr_symptom ON condition_symptom_relations(symptom_id);

-- ---------------------------------------------------------------------------
-- SNOMED CT Hierarchy (for IS_A traversal via recursive CTEs)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS snomed_hierarchy (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    child_concept_id    VARCHAR(20) NOT NULL,
    parent_concept_id   VARCHAR(20) NOT NULL,
    relationship_type   VARCHAR(50) NOT NULL DEFAULT 'IS_A',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(child_concept_id, parent_concept_id, relationship_type)
);

CREATE INDEX IF NOT EXISTS idx_snomed_child ON snomed_hierarchy(child_concept_id);
CREATE INDEX IF NOT EXISTS idx_snomed_parent ON snomed_hierarchy(parent_concept_id);

-- ---------------------------------------------------------------------------
-- Guidelines (ICMR STW, WHO, etc.)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS guidelines (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id         VARCHAR(255) NOT NULL UNIQUE REFERENCES ingestion_ledger(document_id),
    title               TEXT NOT NULL,
    publisher           VARCHAR(255),
    evidence_tier       SMALLINT CHECK (evidence_tier BETWEEN 1 AND 4),
    conditions_covered  TEXT[] DEFAULT '{}',     -- Quick lookup without joins
    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_guidelines_conditions ON guidelines USING gin(conditions_covered);
CREATE INDEX IF NOT EXISTS idx_guidelines_tier ON guidelines(evidence_tier);

-- ---------------------------------------------------------------------------
-- Guideline <-> Drug recommendations
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS guideline_drug_recommendations (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    guideline_id        UUID NOT NULL REFERENCES guidelines(id) ON DELETE CASCADE,
    drug_id             UUID NOT NULL REFERENCES drug_registry(id) ON DELETE CASCADE,
    condition_id        UUID REFERENCES conditions(id),
    indication          TEXT,
    dosage              TEXT,
    route               VARCHAR(50),
    frequency           VARCHAR(100),
    duration            VARCHAR(100),
    evidence_tier       SMALLINT CHECK (evidence_tier BETWEEN 1 AND 4),
    section_reference   TEXT,
    metadata            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_gdr_guideline ON guideline_drug_recommendations(guideline_id);
CREATE INDEX IF NOT EXISTS idx_gdr_drug ON guideline_drug_recommendations(drug_id);

-- ---------------------------------------------------------------------------
-- Full-text search indexes for clinical term lookup
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_conditions_fts
    ON conditions USING gin(to_tsvector('english', name || ' ' || COALESCE(description, '')));

CREATE INDEX IF NOT EXISTS idx_symptoms_fts
    ON symptoms USING gin(to_tsvector('english', name));

CREATE INDEX IF NOT EXISTS idx_drug_registry_fts
    ON drug_registry USING gin(to_tsvector('english', generic_name || ' ' || COALESCE(therapeutic_class, '')));

COMMENT ON TABLE conditions IS
    'Medical conditions/diseases with ICD-10 and SNOMED CT mappings. '
    'Uses ltree for hierarchical ontology traversal (replaces Neo4j IS_A edges).';

COMMENT ON TABLE drug_drug_interactions IS
    'Drug-drug interaction pairs with severity scoring. '
    'Canonical ordering (drug_a_id < drug_b_id) prevents duplicate pairs.';

COMMENT ON TABLE snomed_hierarchy IS
    'SNOMED CT IS_A hierarchy stored as edge list. '
    'Use recursive CTEs for ancestor/descendant traversal (replaces Neo4j Cypher).';
