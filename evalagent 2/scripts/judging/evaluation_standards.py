"""
Dataset-specific evaluation standards used by EvalAgent judging.

The helpers in this module keep metric selection centralized and
backwards-compatible with existing judge outputs.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


DATASET_EVALUATION_STANDARDS: dict[str, dict[str, Any]] = {
    "ScienceQA": {
        "evaluation_standard": "scienceqa_multiple_choice_accuracy",
        "metric_name": "multiple_choice_exact_match",
        "metric_source": "public_benchmark_common_metric",
        "numeric_tolerance": None,
        "diagnostic_dimensions": [
            "scientific_reasoning",
            "visual_question_answering",
        ],
        "fallback": "llm_judge",
        "notes": (
            "Use normalized multiple-choice answer matching when choices are "
            "available."
        ),
    },
    "ChartQA": {
        "evaluation_standard": "chartqa_relaxed_accuracy",
        "metric_name": "relaxed_numeric_or_text_accuracy",
        "metric_source": "public_benchmark_common_metric",
        "numeric_tolerance": 0.05,
        "diagnostic_dimensions": [
            "chart_understanding",
            "data_extraction",
            "numerical_reasoning",
        ],
        "fallback": "llm_judge",
        "notes": (
            "Use relative numeric tolerance for numeric chart answers and "
            "normalized text matching otherwise."
        ),
    },
    "PlotQA": {
        "evaluation_standard": "plotqa_numeric_or_text_accuracy",
        "metric_name": "numeric_tolerance_or_text_match",
        "metric_source": "public_benchmark_common_metric",
        "numeric_tolerance": 0.05,
        "diagnostic_dimensions": [
            "plot_understanding",
            "trend_analysis",
            "data_extraction",
        ],
        "fallback": "llm_judge",
        "notes": (
            "Use numeric tolerance for quantitative plot answers and "
            "normalized matching for textual answers."
        ),
    },
    "MathVista": {
        "evaluation_standard": "mathvista_answer_extraction_accuracy",
        "metric_name": "answer_extraction_normalized_accuracy",
        "metric_source": "public_benchmark_common_metric",
        "numeric_tolerance": 0.05,
        "diagnostic_dimensions": [
            "mathematical_reasoning",
            "visual_reasoning",
        ],
        "fallback": "llm_judge",
        "notes": "Extract final answer first, then compare by answer type.",
    },
    "QCalEval": {
        "evaluation_standard": "qcaleval_custom_scientific_rubric",
        "metric_name": "custom_scientific_plot_rubric",
        "metric_source": "custom_evalagent_rubric",
        "numeric_tolerance": 0.05,
        "diagnostic_dimensions": [
            "trend_analysis",
            "parameter_extraction",
            "experiment_status",
            "fit_assessment",
            "scientific_reasoning",
            "plot_understanding",
        ],
        "fallback": "llm_judge",
        "notes": (
            "Use custom scientific plot understanding rubric when automatic "
            "matching is insufficient."
        ),
    },
}

FALLBACK_EVALUATION_STANDARD: dict[str, Any] = {
    "evaluation_standard": "generic_normalized_accuracy",
    "metric_name": "generic_exact_numeric_or_llm_judge",
    "metric_source": "evalagent_fallback",
    "numeric_tolerance": 0.05,
    "diagnostic_dimensions": [],
    "fallback": "llm_judge",
    "notes": "Use EvalAgent generic exact, numeric, or LLM judge fallback.",
}

_ALIASES = {
    "scienceqa": "ScienceQA",
    "science_qa": "ScienceQA",
    "science qa": "ScienceQA",
    "chartqa": "ChartQA",
    "chart_qa": "ChartQA",
    "chart qa": "ChartQA",
    "plotqa": "PlotQA",
    "plot_qa": "PlotQA",
    "plot qa": "PlotQA",
    "mathvista": "MathVista",
    "math_vista": "MathVista",
    "math vista": "MathVista",
    "qcaleval": "QCalEval",
    "qcal_eval": "QCalEval",
    "qcal eval": "QCalEval",
}


def normalize_dataset_name(dataset_name: Any) -> str:
    """Normalize common dataset aliases to EvalAgent's canonical names."""
    if dataset_name is None:
        return "unknown"

    text = str(dataset_name).strip()
    if not text:
        return "unknown"

    lowered = text.lower().replace("-", "_")
    compact = lowered.replace("_", "").replace(" ", "")

    if lowered in _ALIASES:
        return _ALIASES[lowered]

    if compact in _ALIASES:
        return _ALIASES[compact]

    for canonical in DATASET_EVALUATION_STANDARDS:
        if text.lower() == canonical.lower():
            return canonical

    return text


def get_evaluation_standard(dataset_name: Any) -> dict[str, Any]:
    """Return a copy of the standard config for a dataset."""
    normalized = normalize_dataset_name(dataset_name)
    config = DATASET_EVALUATION_STANDARDS.get(
        normalized,
        FALLBACK_EVALUATION_STANDARD,
    )
    return deepcopy(config)


def get_numeric_tolerance(dataset_name: Any, default: float = 0.05) -> float:
    config = get_evaluation_standard(dataset_name)
    tolerance = config.get("numeric_tolerance")
    if tolerance is None:
        return default
    try:
        return float(tolerance)
    except (TypeError, ValueError):
        return default


def get_metric_name(dataset_name: Any) -> str:
    return str(
        get_evaluation_standard(dataset_name).get(
            "metric_name",
            FALLBACK_EVALUATION_STANDARD["metric_name"],
        )
    )


def get_diagnostic_dimensions(dataset_name: Any) -> list[str]:
    dimensions = get_evaluation_standard(dataset_name).get(
        "diagnostic_dimensions",
        [],
    )
    if not isinstance(dimensions, list):
        return []
    return [str(item) for item in dimensions]


def get_standard_metadata(row: dict[str, Any]) -> dict[str, Any]:
    dataset_name = (
        row.get("dataset_name")
        or row.get("dataset")
        or row.get("source_dataset")
    )
    config = get_evaluation_standard(dataset_name)
    return {
        "evaluation_standard": config["evaluation_standard"],
        "metric_name": config["metric_name"],
        "metric_source": config["metric_source"],
        "numeric_tolerance": config.get("numeric_tolerance"),
        "diagnostic_dimensions": config.get("diagnostic_dimensions", []),
    }
