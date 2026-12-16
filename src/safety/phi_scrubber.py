"""
Presidio Indian PHI Scrubber — Phase 2 Task 2.7

Detects and anonymizes Protected Health Information (PHI) with
India-specific patterns:
  - ABHA Number (14-digit Ayushman Bharat Health Account)
  - Aadhaar Number (12-digit UID)
  - PAN Card (XXXXX1234X format)
  - Indian Mobile (+91 / 0-prefixed 10-digit)
  - UHID (Hospital unique IDs)

Medical Eponym Protection:
  Terms like "Parkinson's disease", "Alzheimer's", "Down syndrome" are
  NOT scrubbed — they are clinical entities, not patient names.
"""

from __future__ import annotations

import re
from typing import Optional

import structlog
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern, RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Medical eponyms that should NEVER be redacted (they look like person names
# but are actually clinical terminology)
# ---------------------------------------------------------------------------
MEDICAL_EPONYMS: set[str] = {
    # Diseases named after people
    "parkinson", "alzheimer", "huntington", "crohn", "addison",
    "cushing", "graves", "hashimoto", "hodgkin", "kawasaki",
    "marfan", "paget", "raynaud", "sjogren", "tourette",
    "wilson", "bell", "down", "turner", "klinefelter",
    "guillain", "barre", "behcet", "wegener", "takayasu",
    "conn", "felty", "goodpasture", "henoch", "schonlein",
    "kaposi", "mallory", "weiss", "meckel", "dupuytren",
    "barrett", "bowen", "reiter", "zollinger", "ellison",
    "gaucher", "tay", "sachs", "fabry", "pompe", "niemann", "pick",
    # Signs / tests / procedures
    "babinski", "romberg", "rinne", "weber", "brudzinski",
    "kernig", "murphy", "mcburney", "trousseau", "chvostek",
    "gram", "giemsa", "wright", "papanicolaou", "mantoux",
    # Scales / scores
    "apgar", "glasgow", "rankin", "barthel", "norton",
    "braden", "apache", "sofa", "wells", "curb",
    # Indian clinical eponyms
    "madras", "chennai",
}

# Pre-compile the pattern for fast lookup
_EPONYM_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(e) for e in MEDICAL_EPONYMS) + r")\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Custom Indian PHI Recognizers
# ---------------------------------------------------------------------------

def _build_abha_recognizer() -> PatternRecognizer:
    """ABHA Number: 14 digits, often formatted as XX-XXXX-XXXX-XXXX."""
    return PatternRecognizer(
        supported_entity="IN_ABHA",
        name="Indian ABHA Recognizer",
        patterns=[
            Pattern(
                name="abha_hyphenated",
                regex=r"\b\d{2}-\d{4}-\d{4}-\d{4}\b",
                score=0.85,
            ),
            Pattern(
                name="abha_plain",
                regex=r"\b\d{14}\b",
                score=0.4,  # Low score — needs context to confirm
            ),
        ],
        context=["ABHA", "abha", "health id", "health ID", "ayushman"],
    )


def _build_aadhaar_recognizer() -> PatternRecognizer:
    """Aadhaar: 12 digits, first digit 2-9, often space-separated groups of 4."""
    return PatternRecognizer(
        supported_entity="IN_AADHAAR",
        name="Indian Aadhaar Recognizer",
        patterns=[
            Pattern(
                name="aadhaar_spaced",
                regex=r"\b[2-9]\d{3}\s\d{4}\s\d{4}\b",
                score=0.85,
            ),
            Pattern(
                name="aadhaar_plain",
                regex=r"\b[2-9]\d{11}\b",
                score=0.5,
            ),
        ],
        context=["aadhaar", "Aadhaar", "UID", "uid", "UIDAI"],
    )


def _build_pan_recognizer() -> PatternRecognizer:
    """PAN Card: 5 uppercase letters + 4 digits + 1 uppercase letter."""
    return PatternRecognizer(
        supported_entity="IN_PAN",
        name="Indian PAN Recognizer",
        patterns=[
            Pattern(
                name="pan_card",
                regex=r"\b[A-Z]{5}\d{4}[A-Z]\b",
                score=0.85,
            ),
        ],
        context=["PAN", "pan", "permanent account"],
    )


def _build_mobile_recognizer() -> PatternRecognizer:
    """Indian Mobile: +91-XXXXXXXXXX, 0XXXXXXXXXX, or 10-digit starting with 6-9."""
    return PatternRecognizer(
        supported_entity="IN_MOBILE",
        name="Indian Mobile Recognizer",
        patterns=[
            Pattern(
                name="mobile_intl",
                regex=r"(?:\+91[\s-]?)?[6-9]\d{9}\b",
                score=0.7,
            ),
            Pattern(
                name="mobile_domestic",
                regex=r"\b0[6-9]\d{9}\b",
                score=0.7,
            ),
        ],
        context=["mobile", "phone", "contact", "call", "whatsapp", "tel"],
    )


def _build_uhid_recognizer() -> PatternRecognizer:
    """Hospital UHID: Alphanumeric IDs like UHID-123456, MR/2024/12345."""
    return PatternRecognizer(
        supported_entity="IN_UHID",
        name="Hospital UHID Recognizer",
        patterns=[
            Pattern(
                name="uhid_prefixed",
                regex=r"\bUHID[\s\-]?\w{4,15}\b",
                score=0.9,
            ),
            Pattern(
                name="mr_number",
                regex=r"\bMR[\/\-]\d{4}[\/\-]\d{3,8}\b",
                score=0.85,
            ),
        ],
        context=["UHID", "uhid", "MR number", "medical record", "patient id"],
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def initialize_indian_clinical_anonymizer(model_name: str = "en_core_web_sm") -> tuple[AnalyzerEngine, AnonymizerEngine]:
    """
    Build a Presidio analyzer pre-loaded with Indian PHI recognizers
    and an anonymizer engine.

    Uses lightweight spaCy model (en_core_web_sm) to minimize RAM consumption.

    Returns:
        (analyzer, anonymizer) tuple ready for use.
    """
    logger.info("initializing_phi_scrubber", model=model_name)

    from presidio_analyzer.nlp_engine import NlpEngineProvider

    configuration = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": model_name}],
    }
    try:
        provider = NlpEngineProvider(nlp_configuration=configuration)
        nlp_engine = provider.create_engine()
        analyzer = AnalyzerEngine(nlp_engine=nlp_engine)
    except Exception as e:
        logger.warning("custom_nlp_engine_failed_fallback_default", error=str(e))
        analyzer = AnalyzerEngine()

    # Register Indian-specific recognizers
    indian_recognizers = [
        _build_abha_recognizer(),
        _build_aadhaar_recognizer(),
        _build_pan_recognizer(),
        _build_mobile_recognizer(),
        _build_uhid_recognizer(),
    ]
    for recognizer in indian_recognizers:
        analyzer.registry.add_recognizer(recognizer)
        logger.debug("recognizer_registered", entity=recognizer.supported_entities)

    anonymizer = AnonymizerEngine()

    logger.info(
        "phi_scrubber_ready",
        recognizer_count=len(analyzer.registry.recognizers),
    )
    return analyzer, anonymizer


def _filter_eponym_results(
    text: str,
    results: list[RecognizerResult],
) -> list[RecognizerResult]:
    """
    Remove false-positive detections that overlap with medical eponyms.

    E.g., "Parkinson's disease" should NOT flag "Parkinson" as a PERSON entity.
    """
    filtered = []
    for result in results:
        detected_text = text[result.start:result.end].lower()
        # Check if the detected entity is a known medical eponym
        is_eponym = any(
            eponym in detected_text for eponym in MEDICAL_EPONYMS
        )
        if is_eponym and result.entity_type == "PERSON":
            logger.debug(
                "eponym_preserved",
                text=text[result.start:result.end],
                entity_type=result.entity_type,
            )
            continue
        filtered.append(result)
    return filtered


def scrub_phi_safely(
    text: str,
    analyzer: AnalyzerEngine,
    anonymizer: AnonymizerEngine,
    language: str = "en",
    score_threshold: float = 0.5,
    profile: str = "clinical_note",
) -> tuple[str, list[dict]]:
    """
    Scrub PHI from clinical text while protecting medical eponyms.

    Args:
        text: Input text potentially containing PHI.
        analyzer: Pre-configured Presidio AnalyzerEngine.
        anonymizer: Presidio AnonymizerEngine.
        language: Language code for analysis.
        score_threshold: Minimum confidence to act on a detection.
        profile: clinical_note | query | published.

    Returns:
        (scrubbed_text, detections) where detections is a list of dicts
        with keys: entity_type, start, end, score, original_text.
    """
    if not text or not text.strip():
        return text, []

    entities = PHI_PROFILES.get(profile)
    if entities is None:
        raise ValueError(f"Unknown PHI profile {profile!r}; choose from {sorted(PHI_PROFILES)}")

    # Analyze
    results = analyzer.analyze(
        text=text,
        language=language,
        entities=entities,
        score_threshold=score_threshold,
    )

    # Protect medical eponyms from false-positive PERSON detection
    results = _filter_eponym_results(text, results)

    if not results:
        return text, []

    # Build detection log before anonymization
    detections = [
        {
            "entity_type": r.entity_type,
            "start": r.start,
            "end": r.end,
            "score": round(r.score, 3),
            "original_text": text[r.start:r.end],
        }
        for r in results
    ]

    # Anonymize using entity-type-based replacement
    operators = {
        "DEFAULT": OperatorConfig("replace", {"new_value": "[REDACTED]"}),
        "PERSON": OperatorConfig("replace", {"new_value": "[PERSON]"}),
        "IN_AADHAAR": OperatorConfig("replace", {"new_value": "[AADHAAR]"}),
        "IN_ABHA": OperatorConfig("replace", {"new_value": "[ABHA]"}),
        "IN_PAN": OperatorConfig("replace", {"new_value": "[PAN]"}),
        "IN_MOBILE": OperatorConfig("replace", {"new_value": "[MOBILE]"}),
        "IN_UHID": OperatorConfig("replace", {"new_value": "[UHID]"}),
        "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "[EMAIL]"}),
    }

    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators=operators,
    )

    logger.info(
        "phi_scrubbed",
        detections=len(detections),
        entity_types=list({d["entity_type"] for d in detections}),
    )

    return anonymized.text, detections


_IDENTIFIER_ENTITIES = [
    "EMAIL_ADDRESS", "PHONE_NUMBER", "IP_ADDRESS", "CREDIT_CARD",
    "IN_ABHA", "IN_AADHAAR", "IN_PAN", "IN_MOBILE", "IN_UHID",
]

# Entities scrubbed per text type. Queries keep dates/places (ages, durations matter);
# published sources only lose structured identifiers.
PHI_PROFILES: dict[str, list[str]] = {
    "clinical_note": ["PERSON", "DATE_TIME", "LOCATION", *_IDENTIFIER_ENTITIES],
    "query": ["PERSON", *_IDENTIFIER_ENTITIES],
    "published": list(_IDENTIFIER_ENTITIES),
}


_cached_analyzer: Optional[AnalyzerEngine] = None
_cached_anonymizer: Optional[AnonymizerEngine] = None


def get_phi_scrubber() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    """Get or lazily initialize the singleton PHI scrubber engines."""
    global _cached_analyzer, _cached_anonymizer
    if _cached_analyzer is None or _cached_anonymizer is None:
        _cached_analyzer, _cached_anonymizer = initialize_indian_clinical_anonymizer()
    return _cached_analyzer, _cached_anonymizer


def scrub_phi(text: str, profile: str = "query") -> str:
    """
    Convenience wrapper to scrub PHI from text using cached engines.

    Args:
        text: Clinical query or note text.
        profile: Entity profile from PHI_PROFILES.

    Returns:
        De-identified text string.
    """
    if not text or not text.strip():
        return text
    analyzer, anonymizer = get_phi_scrubber()
    scrubbed, _ = scrub_phi_safely(text, analyzer, anonymizer, profile=profile)
    return scrubbed

