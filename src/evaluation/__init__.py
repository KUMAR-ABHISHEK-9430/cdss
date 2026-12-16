"""
Evaluation Module — Phase 5
"""

from src.evaluation.icmr_runner import evaluate_scenario_response, load_icmr_benchmark, run_icmr_benchmark_evaluation
from src.evaluation.medqa_runner import evaluate_medqa_predictions, extract_mcq_answer
from src.evaluation.pubmedqa_runner import evaluate_pubmedqa_predictions, extract_pubmedqa_decision
from src.evaluation.ragas_suite import (
    EvaluationSample,
    RagasEvaluationReport,
    check_critical_harm,
    compute_sample_context_recall,
    compute_sample_faithfulness,
    run_ragas_evaluation,
)

__all__ = [
    "EvaluationSample",
    "RagasEvaluationReport",
    "run_ragas_evaluation",
    "compute_sample_faithfulness",
    "compute_sample_context_recall",
    "check_critical_harm",
    "load_icmr_benchmark",
    "evaluate_scenario_response",
    "run_icmr_benchmark_evaluation",
    "extract_mcq_answer",
    "evaluate_medqa_predictions",
    "extract_pubmedqa_decision",
    "evaluate_pubmedqa_predictions",
]
