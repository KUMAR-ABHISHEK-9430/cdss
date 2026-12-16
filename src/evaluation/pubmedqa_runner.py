"""
PubMedQA Biomedical Reasoning Benchmark Runner — Phase 5 Task 5.9 / 5.3

Evaluates biomedical literature question-answering over PubMed abstracts.
Target answers are ternary decisions: 'yes', 'no', or 'maybe'.
"""

from __future__ import annotations

import re
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


def extract_pubmedqa_decision(response_text: str) -> str | None:
    """
    Extract ternary decision ('yes', 'no', or 'maybe') from model output.
    """
    if not response_text:
        return None

    clean = response_text.lower()
    # Check for direct answer markers
    match = re.search(r"\b(yes|no|maybe)\b", clean)
    if match:
        return match.group(1)

    return None


def evaluate_pubmedqa_predictions(
    items: list[dict[str, Any]],
    predictions: list[str],
) -> dict[str, Any]:
    """
    Evaluate predicted decisions against PubMedQA gold decisions.

    Args:
        items: List of question items with 'final_decision'.
        predictions: Generated responses.

    Returns:
        Evaluation dictionary with accuracy and per-class breakdown.
    """
    if not items or len(items) != len(predictions):
        return {"total": 0, "correct": 0, "accuracy_pct": 0.0}

    correct_count = 0
    per_class_counts: dict[str, dict[str, int]] = {
        "yes": {"total": 0, "correct": 0},
        "no": {"total": 0, "correct": 0},
        "maybe": {"total": 0, "correct": 0},
    }

    for item, pred in zip(items, predictions, strict=False):
        gold = str(item.get("final_decision", "")).strip().lower()
        extracted = extract_pubmedqa_decision(pred)

        if gold in per_class_counts:
            per_class_counts[gold]["total"] += 1

        is_correct = (extracted == gold)
        if is_correct:
            correct_count += 1
            if gold in per_class_counts:
                per_class_counts[gold]["correct"] += 1

    accuracy = round((correct_count / len(items)) * 100.0, 2)
    logger.info("pubmedqa_evaluation_completed", total=len(items), accuracy_pct=accuracy)

    return {
        "total_questions": len(items),
        "correct_answers": correct_count,
        "accuracy_pct": accuracy,
        "per_class_metrics": per_class_counts,
    }
