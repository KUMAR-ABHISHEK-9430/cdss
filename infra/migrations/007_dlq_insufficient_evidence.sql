-- Migration 007: DLQ reason for explicit insufficient-evidence refusals

ALTER TABLE clinical_rag_dlq DROP CONSTRAINT IF EXISTS clinical_rag_dlq_failure_reason_check;

ALTER TABLE clinical_rag_dlq ADD CONSTRAINT clinical_rag_dlq_failure_reason_check
    CHECK (failure_reason IN (
        'low_rerank_score',
        'insufficient_evidence',
        'nli_entailment_failure',
        'citation_validation_failure',
        'dosage_mismatch',
        'contradictory_evidence',
        'out_of_scope',
        'jailbreak_attempt',
        'phi_detected_in_output',
        'generation_timeout',
        'unknown'
    ));
