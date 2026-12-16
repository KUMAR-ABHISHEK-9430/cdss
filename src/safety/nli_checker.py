"""NLI entailment audit: every answer claim must be entailed by a window of the retrieved evidence."""

from __future__ import annotations

import re
from typing import Any, Optional, Union

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory, resolve_device

logger = structlog.get_logger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
_CITATION_CLEAN_RE = re.compile(r"\[SOURCE_ID:[^\]]+\]", re.IGNORECASE)
_MARKDOWN_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_MARKDOWN_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|`)")

# ~200 words fits DeBERTa's 512 tokens with room for the claim
WINDOW_WORDS = 200
WINDOW_OVERLAP = 60


def split_into_claims(text: str) -> list[str]:
    """Split an answer into sentence-level claims (citations, markdown and headings removed)."""
    if not text:
        return []

    cleaned = _CITATION_CLEAN_RE.sub("", text)
    claims: list[str] = []
    for line in cleaned.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = _MARKDOWN_EMPHASIS_RE.sub("", _MARKDOWN_PREFIX_RE.sub("", line)).strip()
        if line.endswith(":"):
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(line):
            candidate = sentence.strip()
            if len(candidate) > 20:
                claims.append(candidate)
    return claims


def window_premise(text: str, size: int = WINDOW_WORDS, overlap: int = WINDOW_OVERLAP) -> list[str]:
    """Split text into overlapping word windows."""
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    stride = max(size - overlap, 1)
    windows = []
    for start in range(0, len(words), stride):
        windows.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return windows


def _premise_text(p: Union[dict[str, Any], Any]) -> str:
    if isinstance(p, dict):
        return p.get("content", "") or ""
    if hasattr(p, "content"):
        return getattr(p, "content", "") or ""
    return str(p)


class NLICheckerService:
    """Lazy-loaded NLI cross-encoder."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.models.nli_model
        self._model = None
        self._tokenizer = None
        self._entail_idx: int = 1
        self._device = "cpu"

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._device = resolve_device(settings.models.model_device)
        logger.info("loading_nli_model", model=self.model_name, device=self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        if self._device.startswith("cuda"):
            model = model.to(self._device, dtype=torch.float16)
        self._model = model.eval()

        labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        matches = [i for i, name in labels.items() if "entail" in name]
        self._entail_idx = matches[0] if matches else 1
        logger.info("nli_model_loaded", model=self.model_name, entailment_index=self._entail_idx)

    def unload(self) -> None:
        if self._model is not None:
            logger.info("unloading_nli_model", model=self.model_name)
            self._model = None
            self._tokenizer = None
            free_memory()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
        """Entailment probability per (premise, hypothesis) pair."""
        if not pairs:
            return []
        if self._model is None:
            self._load_model()
        import torch

        scores: list[float] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            enc = self._tokenizer(
                [p for p, _ in batch],
                [h for _, h in batch],
                truncation="only_first",
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self._model.device)
            with torch.inference_mode():
                logits = self._model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1)[:, self._entail_idx]
            scores.extend(probs.tolist())
        return scores

    def evaluate_claim(self, claim: str, premise: str) -> float:
        """Best entailment score of claim over premise windows."""
        windows = window_premise(premise) or [premise]
        return max(self.score_pairs([(w, claim) for w in windows]))


_global_nli_service: Optional[NLICheckerService] = None


def get_nli_service() -> NLICheckerService:
    """Process-wide NLI service."""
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
    """Return (passed, min claim score, per-claim evaluations)."""
    cutoff = threshold if threshold is not None else settings.thresholds.nli_entailment_threshold
    claims = split_into_claims(claim_text)

    if not claims:
        return True, 1.0, []

    if mock_score is not None:
        passed = mock_score >= cutoff
        return passed, mock_score, [{"claim": c, "score": mock_score, "entailed": passed} for c in claims]

    windows: list[str] = []
    for p in premises:
        windows.extend(window_premise(_premise_text(p)))
    if not windows:
        return False, 0.0, [{"claim": c, "score": 0.0, "entailed": False} for c in claims]

    nli_srv = service or get_nli_service()
    pairs = [(w, c) for c in claims for w in windows]
    try:
        flat = nli_srv.score_pairs(pairs)
    except Exception as e:
        # Fail closed
        logger.error("nli_inference_failed", error=str(e))
        return False, 0.0, [{"claim": c, "score": 0.0, "entailed": False, "error": str(e)} for c in claims]

    evaluations: list[dict[str, Any]] = []
    n = len(windows)
    for i, c in enumerate(claims):
        claim_scores = flat[i * n:(i + 1) * n]
        best = max(claim_scores)
        best_idx = claim_scores.index(best)
        evaluations.append({
            "claim": c,
            "score": round(best, 4),
            "entailed": best >= cutoff,
            "best_evidence": windows[best_idx][:240],
        })

    min_score = min(e["score"] for e in evaluations)
    passed = min_score >= cutoff

    logger.info(
        "nli_audit_completed",
        total_claims=len(claims),
        windows=n,
        min_entailment_score=min_score,
        cutoff=cutoff,
        passed=passed,
    )
    return passed, min_score, evaluations
