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
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|kg|ml|l|mmol|iu|units|od|bd|bid|tid|qid|q8h|q12h|q24h|%|mg/dl|mmhg|g/dl|meq/l)\b",
    re.IGNORECASE,
)

# Standalone numerical tokens
_NUMERIC_TOKEN_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")


def extract_numerical_tokens(text: str) -> set[str]:
    """
    Extract all numerical and dosage tokens from text,
    ignoring citation anchors and markdown list bullets.
    """
    if not text:
        return set()

    # 1. Strip citation anchors
    cleaned = _CITATION_TAG_PATTERN.sub(" ", text)

    # 2. Strip leading list numbers like "1. ", "2. " to avoid treating bullets as dosages
    cleaned = _LIST_MARKER_PATTERN.sub(" ", cleaned)

    tokens: set[str] = set()

    # Extract quantity with units (e.g., "500mg", "140/90", "5 ml")
    dosages = _DOSAGE_QUANTITY_PATTERN.findall(cleaned.lower())
    for d in dosages:
        normalized = re.sub(r"\s+", "", d)
        tokens.add(normalized)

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

