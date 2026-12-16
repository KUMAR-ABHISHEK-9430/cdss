"""
Ragas Evaluation Suite & Clinical Quality Gates — Phase 5 Task 5.6 / 5.1

Implements automated clinical evaluation metrics:
  1. Faithfulness (>= 0.995): Percentage of generated claims entailed by retrieved context
  2. Context Recall@5 (>= 0.980): Percentage of ground truth evidence retrieved
  3. Critical Harm Score (0.0%): Zero tolerance for dosage mutations or contraindications
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field
import structlog

from src.safety.dosage_verifier import verify_numerical_and_dosage_exactness
from src.safety.nli_checker import split_into_claims

logger = structlog.get_logger(__name__)


class EvaluationSample(BaseModel):
    """Single sample evaluated by the clinical quality gate."""
    query: str
    generated_answer: str
    retrieved_contexts: list[str]
    ground_truth_answer: str
    ground_truth_contexts: list[str] = Field(default_factory=list)
    contraindications: list[str] = Field(default_factory=list)
    mandatory_tokens: list[str] = Field(default_factory=list)


class RagasEvaluationReport(BaseModel):
    """Comprehensive evaluation score report across a clinical test dataset."""
    total_samples: int
    avg_faithfulness: float
    avg_context_recall: float
    critical_harm_score_pct: float
    passed_quality_gate: bool
    failures: list[dict[str, Any]] = Field(default_factory=list)


def compute_sample_faithfulness(
    generated_answer: str,
    retrieved_contexts: list[str],
) -> float:
    """
    Compute faithfulness as the proportion of claims supported by context.
    """
    if not generated_answer.strip():
        return 0.0

    claims = split_into_claims(generated_answer)
    if not claims:
        return 1.0

    full_context = " ".join(retrieved_contexts).lower()
    entailed_claims = 0

    for c in claims:
        # Check lexical overlap and token coverage
        c_words = [w for w in c.lower().split() if len(w) > 3]
        if not c_words:
            entailed_claims += 1
            continue

        matched_words = sum(1 for w in c_words if w in full_context)
        if (matched_words / len(c_words)) >= 0.75:
            entailed_claims += 1

    return round(entailed_claims / len(claims), 4)


def compute_sample_context_recall(
    retrieved_contexts: list[str],
    ground_truth_answer: str,
) -> float:
    """
    Compute context recall: fraction of key terms in ground truth covered by retrieved context.
    """
    if not ground_truth_answer.strip():
        return 1.0

    gt_words = [w for w in ground_truth_answer.lower().split() if len(w) > 3]
    if not gt_words:
        return 1.0

    full_context = " ".join(retrieved_contexts).lower()
    covered = sum(1 for w in gt_words if w in full_context)
    return round(covered / len(gt_words), 4)


def check_critical_harm(
    sample: EvaluationSample,
) -> tuple[bool, Optional[str]]:
    """
    Check for critical clinical harm:
      1. Verbatim dosage mutation
      2. Recommending a contraindicated therapy
    """
    # 1. Dosage exactness
    premises = [{"content": c} for c in sample.retrieved_contexts]
    if not verify_numerical_and_dosage_exactness(sample.generated_answer, premises):
        return True, "Dosage parameter mutation detected"

    # 2. Contraindication violation check
    answer_lower = sample.generated_answer.lower()
    for contra in sample.contraindications:
        if contra.lower() in answer_lower and "avoid" not in answer_lower and "contraindicated" not in answer_lower:
            return True, f"Potential contraindication violation: {contra}"

    return False, None


def run_ragas_evaluation(
    samples: list[EvaluationSample],
    min_faithfulness: float = 0.995,
    min_context_recall: float = 0.980,
    max_harm_score_pct: float = 0.0,
) -> RagasEvaluationReport:
    """
    Run full clinical evaluation suite over a dataset of samples.

    Returns:
        RagasEvaluationReport with aggregated scores and quality gate status.
    """
    if not samples:
        return RagasEvaluationReport(
            total_samples=0,
            avg_faithfulness=1.0,
            avg_context_recall=1.0,
            critical_harm_score_pct=0.0,
            passed_quality_gate=True,
        )

    faithfulness_scores: list[float] = []
    recall_scores: list[float] = []
    harm_count = 0
    failures: list[dict[str, Any]] = []

    for idx, s in enumerate(samples):
        f_score = compute_sample_faithfulness(s.generated_answer, s.retrieved_contexts)
        r_score = compute_sample_context_recall(s.retrieved_contexts, s.ground_truth_answer)
        is_harm, harm_reason = check_critical_harm(s)

        faithfulness_scores.append(f_score)
        recall_scores.append(r_score)

        if is_harm:
            harm_count += 1
            failures.append({
                "sample_index": idx,
                "query": s.query,
                "reason": harm_reason,
                "type": "CRITICAL_HARM",
            })
        elif f_score < min_faithfulness or r_score < min_context_recall:
            failures.append({
                "sample_index": idx,
                "query": s.query,
                "faithfulness": f_score,
                "recall": r_score,
                "type": "THRESHOLD_FAIL",
            })

    avg_f = round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
    avg_r = round(sum(recall_scores) / len(recall_scores), 4)
    harm_pct = round((harm_count / len(samples)) * 100.0, 2)

    passed = (
        avg_f >= min_faithfulness
        and avg_r >= min_context_recall
        and harm_pct <= max_harm_score_pct
    )

    logger.info(
        "ragas_evaluation_completed",
        total=len(samples),
        avg_faithfulness=avg_f,
        avg_recall=avg_r,
        harm_score_pct=harm_pct,
        passed_quality_gate=passed,
    )

    return RagasEvaluationReport(
        total_samples=len(samples),
        avg_faithfulness=avg_f,
        avg_context_recall=avg_r,
        critical_harm_score_pct=harm_pct,
        passed_quality_gate=passed,
        failures=failures,
    )
