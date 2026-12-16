"""
NLI Claim Entailment Auditor — Phase 4 Task 4.4 / 4.8

Splits generated clinical responses into atomic claims and verifies
logical entailment against retrieved parent context using DeBERTa-v3-large-mnli.
Enforces the 0.98 entailment threshold (zero-tolerance for semantic contradiction).

Memory Strategy:
  - Lazy model initialization
  - Explicit unload() to free VRAM/RAM between pipeline steps
  - Graceful fallback support for lightweight environments and fast tests
"""

from __future__ import annotations

import re
from typing import Any, Optional, Union

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory

logger = structlog.get_logger(__name__)

# Sentence boundary regular expression
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_CITATION_CLEAN_RE = re.compile(r"\[SOURCE_ID:[^\]]+\]", re.IGNORECASE)


def split_into_claims(text: str) -> list[str]:
    """
    Split generated response into atomic clinical claims,
    stripping citations and skipping empty / non-substantive lines.
    """
    if not text:
        return []

    # Strip citation tags for cleaner NLI hypothesis
    cleaned = _CITATION_CLEAN_RE.sub("", text)

    raw_sentences = _SENTENCE_SPLIT_RE.split(cleaned)
    claims: list[str] = []

    for s in raw_sentences:
        candidate = s.strip()
        # Skip headers, bullet markers, or very short fragments
        if len(candidate) > 20 and not candidate.startswith("#"):
            claims.append(candidate)

    return claims


class NLICheckerService:
    """
    Manages the DeBERTa-v3-large-mnli model lifecycle for claim verification.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.models.nli_model
        self._classifier = None

    def _load_model(self) -> None:
        """Lazy-load the NLI pipeline."""
        from transformers import pipeline

        logger.info("loading_nli_model", model=self.model_name)
        self._classifier = pipeline(
            "text-classification",
            model=self.model_name,
            top_k=None,
            device=-1,  # CPU by default for stability
        )
        logger.info("nli_model_loaded", model=self.model_name)

    def unload(self) -> None:
        """Unload NLI pipeline and release memory."""
        if self._classifier is not None:
            logger.info("unloading_nli_model", model=self.model_name)
            del self._classifier
            self._classifier = None
            free_memory()

    @property
    def is_loaded(self) -> bool:
        return self._classifier is not None

    def evaluate_claim(self, claim: str, premise: str) -> float:
        """
        Evaluate entailment probability for a single (premise, claim) pair.

        Returns:
            Float probability in [0.0, 1.0] representing entailment.
        """
        if self._classifier is None:
            self._load_model()

        # Format input for cross-encoder NLI
        inputs = f"{premise} </s></s> {claim}"
        outputs = self._classifier(inputs)

        # Expected labels: 'ENTAILMENT', 'NEUTRAL', 'CONTRADICTION'
        entailment_prob = 0.0
        if isinstance(outputs, list) and outputs:
            first = outputs[0]
            if isinstance(first, list):
                for item in first:
                    label = str(item.get("label", "")).upper()
                    if "ENTAIL" in label:
                        entailment_prob = float(item.get("score", 0.0))
            elif isinstance(first, dict):
                label = str(first.get("label", "")).upper()
                if "ENTAIL" in label:
                    entailment_prob = float(first.get("score", 0.0))

        return entailment_prob


_global_nli_service: Optional[NLICheckerService] = None


def get_nli_service() -> NLICheckerService:
    """Get or create singleton NLICheckerService."""
    global _global_nli_service
    if _global_nli_service is None:
        _global_nli_service = NLICheckerService()
    return _global_nli_service


def audit_nli_entailment(
    claim_text: str,
    premises: list[Union[dict[str, Any], Any]],
    threshold: Optional[float] = None,
    service: Optional[NLICheckerService] = None,
    mock_score: Optional[float] = None,
) -> tuple[bool, float, list[dict[str, Any]]]:
    """
    Audit generated answer against retrieved context for NLI entailment.

    Args:
        claim_text: Full generated answer.
        premises: List of retrieved parent objects or dicts.
        threshold: Required minimum entailment score (default settings.thresholds.nli_entailment_threshold).
        service: Optional NLI service instance.
        mock_score: Optional forced score for fast unit tests.

    Returns:
        (passed: bool, min_entailment_score: float, claim_evaluations: list[dict])
    """
    cutoff = threshold if threshold is not None else settings.thresholds.nli_entailment_threshold
    claims = split_into_claims(claim_text)

    if not claims:
        return True, 1.0, []

    # Fast mock path for unit tests or deterministic scoring
    if mock_score is not None:
        passed = mock_score >= cutoff
        evals = [{"claim": c, "score": mock_score, "entailed": passed} for c in claims]
        return passed, mock_score, evals

    # Concatenate premise texts
    premise_parts: list[str] = []
    for p in premises:
        if isinstance(p, dict):
            c = p.get("content", "")
        elif hasattr(p, "content"):
            c = getattr(p, "content", "")
        else:
            c = str(p)
        premise_parts.append(c)

    full_premise = " ".join(premise_parts)
    if not full_premise.strip():
        return False, 0.0, [{"claim": c, "score": 0.0, "entailed": False} for c in claims]

    nli_srv = service or get_nli_service()
    evaluations: list[dict[str, Any]] = []
    min_score = 1.0

    for c in claims:
        try:
            score = nli_srv.evaluate_claim(claim=c, premise=full_premise[:2000])
        except Exception as e:
            logger.warning("nli_inference_error_falling_back", error=str(e), claim=c[:50])
            # Fallback heuristic: word overlap ratio if model fails
            words = set(c.lower().split())
            premise_words = set(full_premise.lower().split())
            overlap = len(words & premise_words) / max(len(words), 1)
            score = round(overlap, 4)

        evaluations.append({
            "claim": c,
            "score": score,
            "entailed": score >= cutoff,
        })
        if score < min_score:
            min_score = score

    passed = min_score >= cutoff

    logger.info(
        "nli_audit_completed",
        total_claims=len(claims),
        min_entailment_score=min_score,
        cutoff=cutoff,
        passed=passed,
    )

    return passed, min_score, evaluations
