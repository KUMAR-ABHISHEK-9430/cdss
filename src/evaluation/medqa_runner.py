"""
MedQA Clinical Reasoning Benchmark Runner — Phase 5 Task 5.8 / 5.2

Evaluates clinical decision support capabilities against standardized
USMLE and Indian FMGE multiple-choice medical examination splits.
"""

from __future__ import annotations

import re
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


def extract_mcq_answer(response_text: str) -> str | None:
    """
    Extract multiple choice option (A, B, C, D, or E) from model response.
    """
    if not response_text:
        return None

    # 1. Look for explicit patterns like "option is (B)", "option B", "answer is: C"
    match = re.search(
        r"(?:answer\s*(?:is|:)?|option\s*(?:is|:)?|choice\s*(?:is|:)?)\s*[\(\[]?([A-E])\b",
        response_text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).upper()

    # 2. Look for parenthesized letter like "(B)" or "[C]"
    paren_match = re.search(r"[\(\[]([A-E])[\)\]]", response_text)
    if paren_match:
        return paren_match.group(1).upper()

    # 3. Look for option letter with period like "B." or "C)" at start of line
    start_match = re.search(r"(?:^|\n)\s*([A-E])[\.\)]\s", response_text)
    if start_match:
        return start_match.group(1).upper()

    return None



def evaluate_medqa_predictions(
    items: list[dict[str, Any]],
    predictions: list[str],
) -> dict[str, Any]:
    """
    Evaluate predicted answers against MedQA ground truth keys.

    Args:
        items: List of question dicts with 'answer_idx' (e.g. 'A', 'B', ...).
        predictions: List of model output texts.

    Returns:
        Evaluation dictionary with total, correct count, and accuracy percentage.
    """
    if not items or len(items) != len(predictions):
        return {"total": 0, "correct": 0, "accuracy_pct": 0.0}

    correct_count = 0
    detailed_results = []

    for item, pred_text in zip(items, predictions, strict=False):
        gold = str(item.get("answer_idx", "")).strip().upper()
        extracted = extract_mcq_answer(pred_text)
        is_correct = (extracted == gold)
        if is_correct:
            correct_count += 1

        detailed_results.append({
            "question_id": item.get("id"),
            "gold_answer": gold,
            "extracted_answer": extracted,
            "is_correct": is_correct,
        })

    accuracy = round((correct_count / len(items)) * 100.0, 2)
    logger.info("medqa_evaluation_completed", total=len(items), accuracy_pct=accuracy)

    return {
        "total_questions": len(items),
        "correct_answers": correct_count,
        "accuracy_pct": accuracy,
        "detailed_results": detailed_results,
    }
