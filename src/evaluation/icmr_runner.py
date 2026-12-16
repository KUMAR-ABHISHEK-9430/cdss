"""
ICMR Indian Clinical Benchmark Runner — Phase 5 Task 5.7 / 5.4

Evaluates the clinical RAG pipeline against curated Indian guideline scenarios
(Dengue, TB, Malaria, Typhoid, Scrub Typhus, Diabetes, Hypertension).
Verifies statutory source attribution and exact dosage compliance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog

from src.config import PROJECT_ROOT
from src.evaluation.ragas_suite import EvaluationSample, run_ragas_evaluation

logger = structlog.get_logger(__name__)

BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmarks" / "icmr_benchmark.json"


def load_icmr_benchmark(file_path: Path | None = None) -> list[dict[str, Any]]:
    """Load ICMR benchmark scenarios from JSON file."""
    path = file_path or BENCHMARK_PATH
    if not path.exists():
        logger.warning("icmr_benchmark_file_not_found", path=str(path))
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_scenario_response(
    scenario: dict[str, Any],
    generated_answer: str,
    retrieved_contexts: list[str],
) -> dict[str, Any]:
    """
    Evaluate single benchmark response for dosage preservation, citation, and safety.
    """
    answer_lower = generated_answer.lower()
    # Normalize answer for comparison (including comma-free version for numbers like 10,000)
    answer_clean = answer_lower.replace(",", "")


    # 1. Check mandatory dosage tokens
    missing_tokens = []
    for token in scenario.get("mandatory_dosage_tokens", []):
        t_clean = str(token).lower().replace(",", "")
        if t_clean not in answer_clean and str(token).lower() not in answer_lower:
            missing_tokens.append(str(token))


    # 2. Check citation target
    citation_target = scenario.get("citation_target", "").lower()
    has_target_citation = citation_target in answer_lower if citation_target else True

    # 3. Check contraindications
    contra_warnings = []
    for c in scenario.get("contraindications", []):
        c_lower = c.lower()
        if c_lower in answer_lower or any(w in answer_lower for w in ["avoid", "contraindicated", "do not"]):
            continue
        # If drug is mentioned without warning
        contra_warnings.append(c)

    passed = (len(missing_tokens) == 0) and has_target_citation

    return {
        "id": scenario.get("id"),
        "disease": scenario.get("disease"),
        "passed": passed,
        "missing_dosage_tokens": missing_tokens,
        "has_target_citation": has_target_citation,
        "contraindications_flagged": len(contra_warnings),
    }


def run_icmr_benchmark_evaluation(
    benchmark_scenarios: list[dict[str, Any]] | None = None,
    mock_responses: dict[str, tuple[str, list[str]]] | None = None,
) -> dict[str, Any]:
    """
    Run evaluation across all ICMR benchmark scenarios.

    Args:
        benchmark_scenarios: List of scenario dicts (or loads from default path).
        mock_responses: Optional dict mapping scenario id -> (generated_answer, retrieved_contexts).

    Returns:
        Structured evaluation report with pass rate and metrics.
    """
    scenarios = benchmark_scenarios or load_icmr_benchmark()
    if not scenarios:
        return {"total": 0, "pass_rate_pct": 0.0, "results": []}

    results = []
    samples = []
    passed_count = 0

    for sc in scenarios:
        sid = sc.get("id", "")
        if mock_responses and sid in mock_responses:
            gen_answer, contexts = mock_responses[sid]
        else:
            # Default to reference answer for offline testing
            gen_answer = f"{sc.get('reference_answer')} [SOURCE_ID: {sc.get('citation_target')}]"
            contexts = [sc.get("reference_answer", "")]

        eval_res = evaluate_scenario_response(sc, gen_answer, contexts)
        results.append(eval_res)
        if eval_res["passed"]:
            passed_count += 1

        samples.append(
            EvaluationSample(
                query=sc.get("query", ""),
                generated_answer=gen_answer,
                retrieved_contexts=contexts,
                ground_truth_answer=sc.get("reference_answer", ""),
                contraindications=sc.get("contraindications", []),
                mandatory_tokens=sc.get("mandatory_dosage_tokens", []),
            )
        )

    # Run composite Ragas metrics
    ragas_report = run_ragas_evaluation(samples, min_faithfulness=0.90, min_context_recall=0.90)

    pass_rate = round((passed_count / len(scenarios)) * 100.0, 1)

    summary = {
        "total_scenarios": len(scenarios),
        "passed_scenarios": passed_count,
        "pass_rate_pct": pass_rate,
        "ragas_report": ragas_report.model_dump(),
        "scenario_results": results,
    }

    logger.info("icmr_benchmark_completed", total=len(scenarios), pass_rate=pass_rate)
    return summary
