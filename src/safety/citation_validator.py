"""
Citation Anchor Validator — Phase 4 Task 4.3 / 4.9

Verifies that every generated factual statement or paragraph contains
mandatory citation anchors [SOURCE_ID: ...] that resolve to retrieved
parent documents.
"""

from __future__ import annotations

import re
from typing import Any, Union

import structlog

logger = structlog.get_logger(__name__)

# Matches [SOURCE_ID: ...] tags
_CITATION_TAG_RE = re.compile(
    r"\[SOURCE_ID:\s*([^|\]]+?)(?:\s*\|[^\]]+)?\]",
    re.IGNORECASE,
)


def extract_citation_ids(text: str) -> list[str]:
    """Extract list of source IDs referenced in citation tags."""
    if not text:
        return []
    matches = _CITATION_TAG_RE.findall(text)
    return [m.strip() for m in matches]


def get_authorized_source_ids(valid_parents: list[Union[dict[str, Any], Any]]) -> set[str]:
    """Extract set of valid source identifiers from retrieved parents."""
    authorized: set[str] = set()

    for p in valid_parents:
        if isinstance(p, dict):
            doc_id = p.get("document_id", "")
            parent_id = p.get("parent_id", "")
            tag = p.get("citation_tag", "")
        else:
            doc_id = getattr(p, "document_id", "")
            parent_id = getattr(p, "parent_id", "")
            tag = getattr(p, "citation_tag", "")

        if doc_id:
            authorized.add(doc_id.lower())
        if parent_id:
            authorized.add(parent_id.lower())

        # Also parse tag itself if present
        if tag:
            extracted = extract_citation_ids(tag)
            for eid in extracted:
                authorized.add(eid.lower())

    return authorized


def _authorized_document_ids(valid_parents: list[Union[dict[str, Any], Any]]) -> set[str]:
    ids: set[str] = set()
    for p in valid_parents:
        doc_id = p.get("document_id", "") if isinstance(p, dict) else getattr(p, "document_id", "")
        if doc_id:
            ids.add(doc_id.lower())
    return ids


def audit_citations(
    claim: str,
    valid_parents: list[Union[dict[str, Any], Any]],
) -> tuple[bool, dict[str, Any]]:
    """
    Audit citations in the generated claim.

    Checks:
      1. Has at least one valid citation tag
      2. Every referenced source_id exists in retrieved parents
      3. Substantive paragraphs each contain a citation anchor

    Returns:
        (passed: bool, details: dict)
    """
    if not claim.strip():
        return False, {"error": "empty_claim"}

    cited_ids = extract_citation_ids(claim)
    if not cited_ids:
        logger.warning("citation_audit_failed_no_citations", claim_sample=claim[:80])
        return False, {
            "error": "missing_citations",
            "cited_count": 0,
        }

    authorized_ids = get_authorized_source_ids(valid_parents)

    # Exact match on a tag/document/parent ID, or a source-prefixed document ID
    doc_ids = _authorized_document_ids(valid_parents)
    unverified_citations = []
    for cid in cited_ids:
        cid_lower = cid.lower().strip()
        is_matched = cid_lower in authorized_ids or any(
            cid_lower.endswith("_" + d) or cid_lower.endswith("-" + d) for d in doc_ids
        )
        if not is_matched:
            unverified_citations.append(cid)

    # Check paragraph coverage
    paragraphs = [p.strip() for p in claim.split("\n\n") if len(p.strip()) > 30]
    uncited_paragraphs = 0
    for p in paragraphs:
        if not _CITATION_TAG_RE.search(p):
            uncited_paragraphs += 1

    passed = (len(unverified_citations) == 0) and (uncited_paragraphs == 0)

    details = {
        "total_citations": len(cited_ids),
        "unverified_citations": unverified_citations,
        "total_paragraphs": len(paragraphs),
        "uncited_paragraphs": uncited_paragraphs,
        "passed": passed,
    }

    if not passed:
        logger.warning("citation_audit_failed", details=details)

    return passed, details


def verify_source_citations(
    claim: str,
    valid_parents: list[Union[dict[str, Any], Any]],
) -> bool:
    """Convenience boolean check for citation validity."""
    passed, _ = audit_citations(claim, valid_parents)
    return passed
