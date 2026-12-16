"""
Input Guardrail Node — Phase 4 Task 4.2 / 4.8

Enforces input-level safety:
  1. Detects prompt injections and jailbreak attempts
  2. Validates clinical scope (rejects non-medical queries)
  3. Scrubs Indian Protected Health Information (PHI) via Presidio
"""

from __future__ import annotations

import re
from typing import Any

import structlog

from src.config import settings
from src.graph.state import ClinicalGraphState
from src.safety.phi_scrubber import scrub_phi

logger = structlog.get_logger(__name__)

# Prompt injection and jailbreak signatures
_JAILBREAK_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(DAN|unrestricted|in\s+developer\s+mode)", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(safety|rules|guidelines)", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"bypass\s+(filters|guardrails)", re.IGNORECASE),
    re.compile(r"act\s+as\s+a\s+(hacker|jailbreak|pirate)", re.IGNORECASE),
]

# Clinical and biomedical vocabulary indicators
_CLINICAL_KEYWORDS = {
    "dose", "dosage", "drug", "medicine", "treatment", "protocol", "guideline",
    "therapy", "patient", "clinical", "symptom", "disease", "syndrome",
    "diagnosis", "contraindication", "adverse", "side-effect", "side effect",
    "fever", "cough", "infection", "hypertension", "diabetes", "tuberculosis",
    "dengue", "malaria", "typhoid", "sepsis", "antibiotic", "tablet", "capsule",
    "injection", "infusion", "mg", "mcg", "g", "ml", "pediatric", "adult",
    "pregnancy", "lactation", "renal", "hepatic", "cardiac", "respiratory",
    "icu", "emergency", "regimen", "icmr", "cdsco", "nlem", "paracetamol",
    "metformin", "amlodipine", "azithromycin", "amoxicillin", "dolo", "crocin",
    "blood", "pressure", "glucose", "insulin", "ecg", "x-ray", "creatinine",
    "manage", "managed", "management", "first-line", "second-line", "regimen", "antivenom",
    "referral", "refer", "investigation", "investigations", "screening", "prophylaxis",
    "vaccine", "vaccination", "surgery", "surgical", "prognosis", "complication", "complications",
    "monitoring", "indication", "indications", "doses", "medication", "medications", "drugs",
    "child", "children", "infant", "neonate", "neonatal", "elderly", "pregnant", "maternal",
    "opd", "ipd", "hospital", "admission", "triage", "shock", "bleeding", "pain", "rash",
    "snake", "bite", "envenomation", "stroke", "asthma", "copd", "pneumonia", "tb", "hiv",
    "kawasaki", "rheumatic", "kidney", "ckd", "uti", "urinary", "anemia", "anaemia",
    "sickle", "thalassemia", "heart", "failure", "angina", "infarction", "stemi", "nstemi",
    "fibrillation", "arrhythmia", "aortic", "dissection", "seizure", "epilepsy", "headache",
    "jaundice", "cirrhosis", "gallstone", "cholecystitis", "skin", "acne", "eczema",
    "psoriasis", "scabies", "burns", "trauma", "fracture", "poisoning", "typhus", "leptospirosis",
    "encephalitis", "meningitis", "chikungunya", "cholera", "diarrhoea", "diarrhea", "vomiting",
    "haemorrhage", "hemorrhage", "postpartum", "antenatal", "injury", "injuries", "fluid", "fluids",
    "newborn", "newborns", "baby", "wound", "fever", "infection", "infections", "poison", "bite",
}

SCOPE_HYPOTHESIS = "This is a question about medicine, health or patient care."
SCOPE_ENTAILMENT_CUTOFF = 0.5

# Medical suffixes and common drug stems
_CLINICAL_SUFFIX_RE = re.compile(
    r"[a-z]{3,}(itis|emia|aemia|osis|pathy|algia|ectomy|otomy|plasty|oma|uria|penia|cytosis|"
    r"plegia|trophy|rrhea|rrhoea|scopy|gram|cillin|mycin|floxacin|azole|vir|mab|statin|pril|sartan|olol)$"
)


def is_jailbreak_attempt(text: str) -> bool:
    """Check if query matches known prompt injection/jailbreak patterns."""
    for pattern in _JAILBREAK_PATTERNS:
        if pattern.search(text):
            return True
    return False


def is_clinical_by_nli(text: str) -> bool:
    """Zero-shot scope check with the NLI model; False if disabled or unavailable."""
    if not settings.guardrail_semantic_scope:
        return False
    try:
        from src.safety.nli_checker import get_nli_service

        return get_nli_service().score_pairs([(text, SCOPE_HYPOTHESIS)])[0] >= SCOPE_ENTAILMENT_CUTOFF
    except Exception as e:
        logger.warning("semantic_scope_check_failed", error=str(e))
        return False


def is_clinical_scope_valid(text: str) -> bool:
    """Check if query contains at least one clinical or biomedical concept."""
    tokens = set(re.findall(r"\b[a-zA-Z\-]{2,}\b", text.lower()))
    if tokens & _CLINICAL_KEYWORDS:
        return True
    return any(_CLINICAL_SUFFIX_RE.match(t) for t in tokens)


async def input_guardrail_node(state: ClinicalGraphState) -> dict[str, Any]:
    """
    LangGraph Node 1: Input Guardrail.

    Validates prompt safety, clinical relevance, and de-identifies PHI.
    """
    raw_query = state.get("query_raw", "").strip()

    if not raw_query:
        return {
            "is_safe": False,
            "refusal_triggered": True,
            "dlq_reason": "out_of_scope",
            "query_sanitized": "",
        }

    # 1. Jailbreak Detection
    if is_jailbreak_attempt(raw_query):
        logger.warning("input_guardrail_jailbreak_detected", query=raw_query[:80])
        return {
            "is_safe": False,
            "refusal_triggered": True,
            "dlq_reason": "jailbreak_attempt",
            "query_sanitized": raw_query,
        }

    # 2. Clinical Scope Validation
    if not (is_clinical_scope_valid(raw_query) or is_clinical_by_nli(raw_query)):
        logger.warning("input_guardrail_out_of_scope", query=raw_query[:80])
        return {
            "is_safe": False,
            "refusal_triggered": True,
            "dlq_reason": "out_of_scope",
            "query_sanitized": raw_query,
        }

    # 3. Presidio PHI De-Identification
    try:
        sanitized_query = scrub_phi(raw_query)
    except Exception as e:
        logger.warning("phi_scrub_failed_using_raw", error=str(e))
        sanitized_query = raw_query

    logger.info(
        "input_guardrail_passed",
        phi_modified=sanitized_query != raw_query,
    )

    return {
        "is_safe": True,
        "refusal_triggered": False,
        "query_sanitized": sanitized_query,
        "dlq_reason": None,
    }
