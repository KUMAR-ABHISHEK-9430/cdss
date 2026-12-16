"""
Verbatim Numerical & Dosage Verifier — Phase 4 Task 4.2 / 4.7

Extracts numerical expressions, drug dosages, medical units, and lab values
from the generated response and validates that EVERY value exists verbatim
within the retrieved context text. Zero tolerance for dosage drift.
"""

from __future__ import annotations

import re
from typing import Any, Union

import structlog

logger = structlog.get_logger(__name__)

# Regular expression matching citation tags to strip them before dosage checking
_CITATION_TAG_PATTERN = re.compile(r"\[SOURCE_ID:[^\]]+\]", re.IGNORECASE)

# Markdown list items at line starts like "1. ", "2. "
_LIST_MARKER_PATTERN = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)

# Pattern for dosages and medical numerical quantities
# Matches numbers with optional decimals and clinical units
_DOSAGE_QUANTITY_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg/dl|g/dl|meq/l|mmhg|mg|mcg|µg|g|kg|ml|l|mmol|iu|units|unit|u|od|bd|bid|tid|qid|q8h|q12h|q24h|%)(?![a-z])",
    re.IGNORECASE,
)

_UNIT_ALIASES = {"units": "u", "unit": "u", "µg": "mcg", "bid": "bd"}
_UNIT_SUFFIX_RE = re.compile(r"^([\d.]+)(.*)$")


def _canonical_dose(token: str) -> str:
    m = _UNIT_SUFFIX_RE.match(token)
    if not m:
        return token
    return m.group(1) + _UNIT_ALIASES.get(m.group(2), m.group(2))


# Standalone numbers, including ones glued to units ("27kg", "600000U")
_NUMERIC_TOKEN_PATTERN = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")

# Grouped numbers: 600,000 / 1,200,000 (Western) and 6,00,000 / 12,00,000 (Indian)
_GROUPED_NUMBER_RE = re.compile(r"(?<![\d,])(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?![\d,])")


def normalize_digit_groups(text: str) -> str:
    """Remove thousands separators so 6,00,000 and 600,000 both become 600000."""
    return _GROUPED_NUMBER_RE.sub(lambda m: m.group(0).replace(",", ""), text)


def extract_numerical_tokens(text: str) -> set[str]:
    """
    Extract all numerical and dosage tokens from text,
    ignoring citation anchors and markdown list bullets.
    """
    if not text:
        return set()

    # 1. Strip citation anchors and digit-group separators
    cleaned = normalize_digit_groups(_CITATION_TAG_PATTERN.sub(" ", text))

    # 2. Strip leading list numbers like "1. ", "2. " to avoid treating bullets as dosages
    cleaned = _LIST_MARKER_PATTERN.sub(" ", cleaned)

    tokens: set[str] = set()

    # Extract quantity with units (e.g., "500mg", "140/90", "5 ml")
    dosages = _DOSAGE_QUANTITY_PATTERN.findall(cleaned.lower())
    for d in dosages:
        tokens.add(_canonical_dose(re.sub(r"\s+", "", d)))

    # Extract standalone numbers
    numbers = _NUMERIC_TOKEN_PATTERN.findall(cleaned.lower())
    for n in numbers:
        # Ignore common non-clinical single digits if they are just formatting (optional, but keep all for strictness)
        tokens.add(n)

    return tokens


def verify_numerical_and_dosage_exactness(
    claim: str,
    premises: list[Union[dict[str, Any], Any]],
) -> bool:
    """
    Verify that all numerical and dosage tokens in the claim exist
    verbatim in the concatenated premises text.

    Args:
        claim: Generated response string.
        premises: List of retrieved parent objects (dicts or RetrievedParent models) with .content.

    Returns:
        True if all numerical values exist in premise text, False otherwise.
    """
    is_valid, _ = audit_numerical_exactness(claim, premises)
    return is_valid


def audit_numerical_exactness(
    claim: str,
    premises: list[Union[dict[str, Any], Any]],
) -> tuple[bool, list[str]]:
    """
    Audit claim against premises and return detailed list of unverified tokens.

    Args:
        claim: Generated response string.
        premises: List of parent chunk dictionaries or objects with 'content'.

    Returns:
        (passed: bool, unverified_tokens: list[str])
    """
    if not claim.strip():
        return True, []

    claim_tokens = extract_numerical_tokens(claim)
    if not claim_tokens:
        return True, []

    # Extract all authorized numerical tokens from premise context
    premise_tokens: set[str] = set()
    for p in premises:
        if isinstance(p, dict):
            c = p.get("content", "")
        elif hasattr(p, "content"):
            c = getattr(p, "content", "")
        else:
            c = str(p)
        premise_tokens.update(extract_numerical_tokens(c))

    unverified: list[str] = []
    for token in claim_tokens:
        tok_lower = token.lower()
        # Direct normalized token set membership
        if tok_lower in premise_tokens:
            continue

        # If token has no unit (e.g. standalone number "500"), verify it exists as a standalone number in premise
        # and not merely as a substring of a decimal like "0.25"
        unverified.append(token)

    passed = len(unverified) == 0

    if not passed:
        logger.warning(
            "dosage_audit_failed",
            unverified_tokens=unverified,
            claim_sample=claim[:100],
        )

    return passed, unverified

