#!/usr/bin/env python3
"""
Build a capability diagnostic report from benchmark evaluation results.

Inputs:
    1. Summary JSON produced by:
       scripts/benchmark_evaluation/01_summarize_results.py

    2. Error cases JSONL produced by the same script

Outputs:
    1. Machine-readable JSON diagnostic report
    2. Human-readable Markdown diagnostic report

The report includes:
    - overall performance
    - capability strengths
    - capability weaknesses
    - task diagnostics
    - difficulty diagnostics
    - dataset diagnostics
    - representative errors
    - improvement recommendations
    - manual-review status
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SUMMARY_FILE = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/results/"
    "qwen_vl_plus_summary.json"
)

DEFAULT_ERROR_FILE = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/results/"
    "qwen_vl_plus_error_cases.jsonl"
)

DEFAULT_JSON_OUTPUT = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/reports/"
    "qwen_vl_plus_diagnostic_report.json"
)

DEFAULT_MARKDOWN_OUTPUT = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/reports/"
    "qwen_vl_plus_diagnostic_report.md"
)

DEFAULT_KAG_DIR = PROJECT_ROOT / "data" / "kag"

DEFAULT_MIN_SAMPLES = 3
DEFAULT_STRONG_THRESHOLD = 0.75
DEFAULT_MODERATE_THRESHOLD = 0.50
DEFAULT_MAX_ERROR_CASES = 5


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"JSON file does not exist: {path}"
        )

    value = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(value, dict):
        raise ValueError(
            f"Expected a JSON object in: {path}"
        )

    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"JSONL file does not exist: {path}"
        )

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, "
                    f"line {line_number}: {error}"
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} in {path} "
                    "is not a JSON object."
                )

            rows.append(row)

    return rows


def write_json(
    path: Path,
    value: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def write_text(
    path: Path,
    text: str,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        text.rstrip() + "\n",
        encoding="utf-8",
    )


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(
    value: Any,
    default: int = 0,
) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def percentage(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value * 100:.1f}%"


def classify_level(
    accuracy: float | None,
    total: int,
    min_samples: int,
    strong_threshold: float,
    moderate_threshold: float,
) -> str:
    if total < min_samples:
        return "insufficient_samples"

    if accuracy is None:
        return "unknown"

    if accuracy >= strong_threshold:
        return "strong"

    if accuracy >= moderate_threshold:
        return "moderate"

    return "weak"


def level_label(level: str) -> str:
    labels = {
        "strong": "强",
        "moderate": "中等",
        "weak": "薄弱",
        "insufficient_samples": "样本不足",
        "unknown": "未知",
    }

    return labels.get(level, level)


def overall_level(
    accuracy: float | None,
) -> str:
    if accuracy is None:
        return "unknown"

    if accuracy >= 0.75:
        return "strong"

    if accuracy >= 0.50:
        return "moderate"

    return "weak"


def build_dimension_diagnostics(
    metrics: dict[str, Any],
    min_samples: int,
    strong_threshold: float,
    moderate_threshold: float,
    exclude_unknown: bool = False,
) -> dict[str, dict[str, Any]]:
    diagnostics: dict[
        str,
        dict[str, Any],
    ] = {}

    for name, raw_metric in metrics.items():
        if not isinstance(raw_metric, dict):
            continue

        normalized_name = str(name).strip()

        if (
            exclude_unknown
            and normalized_name.lower() == "unknown"
        ):
            continue

        total = safe_int(
            raw_metric.get("total")
        )

        valid = safe_int(
            raw_metric.get("valid")
        )

        correct = safe_int(
            raw_metric.get("correct")
        )

        incorrect = safe_int(
            raw_metric.get("incorrect")
        )

        accuracy_value = raw_metric.get(
            "accuracy"
        )

        accuracy = (
            safe_float(accuracy_value)
            if accuracy_value is not None
            else None
        )

        level = classify_level(
            accuracy=accuracy,
            total=total,
            min_samples=min_samples,
            strong_threshold=strong_threshold,
            moderate_threshold=moderate_threshold,
        )

        diagnostics[normalized_name] = {
            "total": total,
            "valid": valid,
            "correct": correct,
            "incorrect": incorrect,
            "accuracy": accuracy,
            "level": level,
            "level_label": level_label(level),
            "sample_sufficient": (
                total >= min_samples
            ),
        }

    return dict(
        sorted(
            diagnostics.items(),
            key=lambda item: (
                -item[1]["total"],
                item[0],
            ),
        )
    )


def select_strengths(
    diagnostics: dict[str, dict[str, Any]],
    max_items: int = 5,
) -> list[dict[str, Any]]:
    candidates = [
        {
            "name": name,
            **metric,
        }
        for name, metric in diagnostics.items()
        if metric.get("level") == "strong"
    ]

    candidates.sort(
        key=lambda item: (
            -safe_float(item.get("accuracy")),
            -safe_int(item.get("total")),
            item.get("name", ""),
        )
    )

    return candidates[:max_items]


def select_weaknesses(
    diagnostics: dict[str, dict[str, Any]],
    max_items: int = 5,
) -> list[dict[str, Any]]:
    candidates = [
        {
            "name": name,
            **metric,
        }
        for name, metric in diagnostics.items()
        if metric.get("level") == "weak"
    ]

    candidates.sort(
        key=lambda item: (
            safe_float(item.get("accuracy")),
            -safe_int(item.get("total")),
            item.get("name", ""),
        )
    )

    return candidates[:max_items]


def select_insufficient_sample_items(
    diagnostics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    items = [
        {
            "name": name,
            **metric,
        }
        for name, metric in diagnostics.items()
        if metric.get("level")
        == "insufficient_samples"
    ]

    items.sort(
        key=lambda item: (
            -safe_int(item.get("total")),
            item.get("name", ""),
        )
    )

    return items


def error_priority(
    row: dict[str, Any],
    weak_abilities: set[str],
    weak_tasks: set[str],
) -> tuple[int, float]:
    score = 0

    task_type = str(
        row.get("task_type") or ""
    ).strip()

    if task_type in weak_tasks:
        score += 3

    abilities = row.get("ability")

    if isinstance(abilities, list):
        ability_values = {
            str(item).strip()
            for item in abilities
            if str(item).strip()
        }
    elif abilities:
        ability_values = {
            str(abilities).strip()
        }
    else:
        ability_values = set()

    if ability_values & weak_abilities:
        score += 3

    confidence = safe_float(
        row.get("judge_confidence"),
        default=0.0,
    )

    if confidence >= 0.9:
        score += 1

    return score, confidence


def build_representative_errors(
    error_rows: list[dict[str, Any]],
    weak_abilities: set[str],
    weak_tasks: set[str],
    max_cases: int,
) -> list[dict[str, Any]]:
    sorted_rows = sorted(
        error_rows,
        key=lambda row: error_priority(
            row,
            weak_abilities=weak_abilities,
            weak_tasks=weak_tasks,
        ),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    seen_samples: set[str] = set()

    for row in sorted_rows:
        sample_id = str(
            row.get("sample_id")
            or row.get("pilot_id")
            or ""
        ).strip()

        if sample_id in seen_samples:
            continue

        seen_samples.add(sample_id)

        selected.append(
            {
                "pilot_id": row.get("pilot_id"),
                "sample_id": row.get("sample_id"),
                "dataset_name": row.get(
                    "dataset_name"
                ),
                "task_type": row.get(
                    "task_type"
                ),
                "domain": row.get("domain"),
                "difficulty": row.get(
                    "difficulty"
                ),
                "ability": row.get("ability"),
                "question": row.get(
                    "question"
                ),
                "reference_answer": (
                    row.get(
                        "reference_answer"
                    )
                ),
                "prediction": row.get(
                    "prediction"
                ),
                "judge_method": row.get(
                    "judge_method"
                ),
                "judge_confidence": (
                    row.get(
                        "judge_confidence"
                    )
                ),
                "judge_reason": row.get(
                    "judge_reason"
                ),
            }
        )

        if len(selected) >= max_cases:
            break

    return selected


def recommendation_for_ability(
    ability: str,
) -> str:
    rules = {
        "experiment_diagnosis": (
            "增加实验异常诊断、故障定位和校准失败分析数据，"
            "并强化从图像现象到实验原因及调整方案的推理训练。"
        ),
        "status_classification": (
            "增加成功、失败、无信号、过拟合和欠拟合等实验状态"
            "分类样本，并统一状态标签定义。"
        ),
        "data_extraction": (
            "加强坐标、数值、图例、峰值、拐点和表格字段抽取训练，"
            "同时增加结构化输出约束。"
        ),
        "parameter_extraction": (
            "增加从科研图表中读取参数、单位和不确定度的样本，"
            "并引入数值容差判分。"
        ),
        "numerical_reasoning": (
            "加强多步数值计算、单位转换、比例比较和估算能力，"
            "并要求模型显式检查计算结果。"
        ),
        "chart_understanding": (
            "增加多系列图表、图例对应、坐标轴语义和跨系列比较任务。"
        ),
        "scientific_reasoning": (
            "增加带实验背景、因果解释和证据链的科学推理样本，"
            "避免只进行表面图像描述。"
        ),
        "visual_question_answering": (
            "增加问题导向的视觉证据定位训练，使回答直接覆盖问题要求。"
        ),
        "fit_assessment": (
            "增加拟合优劣、残差、噪声、异常点和模型适配性判断任务。"
        ),
        "plot_understanding": (
            "增加复杂科研图、散点图、拟合曲线及多子图联合理解样本。"
        ),
        "trend_analysis": (
            "继续加强趋势方向、周期性、单调性和局部变化识别能力。"
        ),
    }

    return rules.get(
        ability,
        (
            f"针对能力“{ability}”补充更多高质量训练与评测样本，"
            "并分析该能力下的典型失败模式。"
        ),
    )


def recommendation_for_task(
    task_type: str,
) -> str:
    rules = {
        "experiment_status": (
            "强化实验状态判断，并要求模型基于图中证据给出"
            "具体状态和改进建议。"
        ),
        "chart_comparison": (
            "增加跨系列、跨子图和跨时间点比较任务，"
            "避免遗漏关键差异。"
        ),
        "parameter_extraction": (
            "加强科研图中参数、坐标和单位提取训练。"
        ),
        "scientific_reasoning": (
            "增加带实验语境的因果推理和解释型问答。"
        ),
        "plot_data_extraction": (
            "增加结构化数据点和边界框提取任务，"
            "明确输出格式要求。"
        ),
    }

    return rules.get(
        task_type,
        (
            f"为任务“{task_type}”增加专项数据和错误驱动训练。"
        ),
    )


def build_recommendations(
    ability_weaknesses: list[dict[str, Any]],
    task_weaknesses: list[dict[str, Any]],
    difficulty_diagnostics: dict[
        str,
        dict[str, Any],
    ],
    review_status: dict[str, Any],
) -> list[str]:
    recommendations: list[str] = []

    for item in ability_weaknesses[:4]:
        recommendations.append(
            recommendation_for_ability(
                str(item["name"])
            )
        )

    for item in task_weaknesses[:3]:
        recommendation = recommendation_for_task(
            str(item["name"])
        )

        if recommendation not in recommendations:
            recommendations.append(
                recommendation
            )

    hard_metric = difficulty_diagnostics.get(
        "hard"
    )

    if (
        isinstance(hard_metric, dict)
        and hard_metric.get("sample_sufficient")
        and safe_float(
            hard_metric.get("accuracy")
        )
        < 0.5
    ):
        recommendations.append(
            "困难样本准确率偏低，建议增加高难度、多步骤、"
            "干扰信息较多的科研视觉推理样本。"
        )

    if review_status.get(
        "needs_manual_review"
    ):
        recommendations.append(
            "本次评测存在无效、未解决、待判或低置信度样本，"
            "建议在发布正式结论前进行人工复核。"
        )

    if not recommendations:
        recommendations.append(
            "当前未检测到明显短板，建议扩大评测规模并增加"
            "更高难度样本，以验证结果稳定性。"
        )

    return recommendations


def build_overall_conclusion(
    model_key: str,
    total: int,
    valid: int,
    correct: int,
    incorrect: int,
    accuracy: float | None,
    level: str,
    needs_manual_review: bool,
) -> str:
    level_text = level_label(level)

    conclusion = (
        f"模型 {model_key} 在本次 {total} 条定制评测样本中，"
        f"有效完成 {valid} 条，答对 {correct} 条，"
        f"答错 {incorrect} 条，总体准确率为 "
        f"{percentage(accuracy)}，整体表现等级为“{level_text}”。"
    )

    if needs_manual_review:
        conclusion += (
            " 本次评测检测到需要人工复核的异常项，"
            "正式结论应在复核后发布。"
        )
    else:
        conclusion += (
            " 本次评测未检测到需要人工复核的异常项，"
            "结果可以直接用于后续诊断报告。"
        )

    return conclusion


def metric_table_markdown(
    title: str,
    diagnostics: dict[str, dict[str, Any]],
    max_rows: int | None = None,
) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| 类别 | 样本数 | 正确 | 错误 | 准确率 | 等级 |",
        "|---|---:|---:|---:|---:|---|",
    ]

    items = list(
        diagnostics.items()
    )

    if max_rows is not None:
        items = items[:max_rows]

    for name, metric in items:
        lines.append(
            "| "
            f"{name} | "
            f"{metric.get('total', 0)} | "
            f"{metric.get('correct', 0)} | "
            f"{metric.get('incorrect', 0)} | "
            f"{percentage(metric.get('accuracy'))} | "
            f"{metric.get('level_label', '未知')} |"
        )

    lines.append("")

    return lines


def evaluation_standards_markdown(
    report: dict[str, Any],
) -> list[str]:
    standard_distribution = report.get(
        "evaluation_standard_distribution",
        {},
    )

    if not standard_distribution:
        return []

    metric_distribution = report.get(
        "metric_name_distribution",
        {},
    )

    source_distribution = report.get(
        "metric_source_distribution",
        {},
    )

    lines = [
        "## Evaluation Standards",
        "",
        (
            "EvalAgent uses dataset-specific metrics where available, "
            "and falls back to LLM judge for open-ended or unresolved cases."
        ),
        "",
        "| Evaluation Standard | Count |",
        "|---|---:|",
    ]

    for name, count in standard_distribution.items():
        lines.append(
            f"| {name} | {count} |"
        )

    if metric_distribution:
        lines.extend(
            [
                "",
                "| Metric Name | Count |",
                "|---|---:|",
            ]
        )
        for name, count in metric_distribution.items():
            lines.append(
                f"| {name} | {count} |"
            )

    if source_distribution:
        lines.extend(
            [
                "",
                "| Metric Source | Count |",
                "|---|---:|",
            ]
        )
        for name, count in source_distribution.items():
            lines.append(
                f"| {name} | {count} |"
            )

    lines.append("")
    return lines


def truncate_text(
    value: Any,
    max_length: int = 500,
) -> str:
    text = str(value or "").strip()

    if len(text) <= max_length:
        return text

    return text[: max_length - 3] + "..."



def summarize_recommendation_trace(
    trace_path: Path | None,
    max_examples: int = 5,
) -> dict[str, Any] | None:
    if trace_path is None:
        return None
    resolved = trace_path.resolve()
    if not resolved.exists():
        return None

    rows = read_jsonl(resolved)
    if not rows:
        return {
            "source_file": str(resolved),
            "selected_count": 0,
            "examples": [],
        }

    def nested_score(row: dict[str, Any], key: str) -> float | None:
        scores = row.get("scores")
        if not isinstance(scores, dict):
            return None
        value = scores.get(key)
        if value is None:
            return None
        return safe_float(value)

    def count_nested(field: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            value = row.get(field)
            key = str(value if value not in [None, ""] else "unknown")
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    score_summary: dict[str, Any] = {}
    for key in ["R_i", "V_i", "F_i", "K_i"]:
        values = [nested_score(row, key) for row in rows]
        clean_values = [value for value in values if value is not None]
        score_summary[f"mean_{key}"] = (
            sum(clean_values) / len(clean_values)
            if clean_values
            else None
        )

    examples: list[dict[str, Any]] = []
    for row in rows[:max_examples]:
        selection = row.get("selection", {})
        ranks = row.get("ranks", {})
        scores = row.get("scores", {})
        examples.append(
            {
                "sample_id": row.get("sample_id"),
                "dataset_name": row.get("dataset_name"),
                "task_type": row.get("task_type"),
                "ability": row.get("ability"),
                "difficulty": row.get("difficulty"),
                "selection_rank": ranks.get("selection_rank"),
                "R_i": scores.get("R_i"),
                "V_i": scores.get("V_i"),
                "F_i": scores.get("F_i"),
                "K_i": scores.get("K_i"),
                "F_i_without_K": scores.get("F_i_without_K"),
                "selection_reason": selection.get("selection_reason"),
            }
        )

    return {
        "source_file": str(resolved),
        "trace_version": rows[0].get("trace_version"),
        "selected_count": len(rows),
        "selection_mode": rows[0].get("selection", {}).get("selection_mode"),
        "score_summary": score_summary,
        "by_dataset": count_nested("dataset_name"),
        "by_task_type": count_nested("task_type"),
        "by_difficulty": count_nested("difficulty"),
        "examples": examples,
    }


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def load_jsonl_index(
    path: Path,
    key: str,
) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}

    index: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        row_key = row.get(key)
        if row_key is None:
            continue
        index[str(row_key)] = row
    return index


def load_model_profile(
    path: Path,
    model_key: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None

    for row in read_jsonl(path):
        if str(row.get("model_key")) == model_key:
            return row

    return None


def load_error_patterns(
    path: Path,
    model_key: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []

    return [
        row
        for row in read_jsonl(path)
        if str(row.get("model_key")) == model_key
    ]


def selected_trace_rows(
    trace_path: Path | None,
) -> list[dict[str, Any]]:
    if trace_path is None:
        return []
    resolved = trace_path.resolve()
    if not resolved.is_file():
        return []
    return read_jsonl(resolved)


def build_kag_evidence_path(
    trace_path: Path | None,
    kag_dir: Path | None,
    model_key: str,
    max_examples: int = 8,
) -> dict[str, Any] | None:
    rows = selected_trace_rows(trace_path)
    if not rows:
        return None

    resolved_kag_dir = (
        kag_dir.resolve()
        if kag_dir is not None
        else DEFAULT_KAG_DIR.resolve()
    )

    sample_profiles = load_jsonl_index(
        resolved_kag_dir / "sample_profiles.jsonl",
        "sample_id",
    )
    model_profile = load_model_profile(
        resolved_kag_dir / "model_profiles.jsonl",
        model_key,
    )
    error_patterns = load_error_patterns(
        resolved_kag_dir / "error_patterns.jsonl",
        model_key,
    )
    kag_summary_path = resolved_kag_dir / "kag_summary.json"
    kag_summary = (
        read_json(kag_summary_path)
        if kag_summary_path.is_file()
        else None
    )

    if not sample_profiles and model_profile is None and not error_patterns:
        return None

    selected_ids = [
        str(row.get("sample_id"))
        for row in rows
        if row.get("sample_id") is not None
    ]
    selected_id_set = set(selected_ids)

    def score(row: dict[str, Any], key: str) -> float | None:
        scores = row.get("scores")
        if not isinstance(scores, dict):
            return None
        value = scores.get(key)
        if value is None:
            return None
        return safe_float(value)

    k_values = [
        score(row, "K_i")
        for row in rows
    ]
    clean_k_values = [
        value
        for value in k_values
        if value is not None
    ]

    profile_rows = [
        sample_profiles[sample_id]
        for sample_id in selected_ids
        if sample_id in sample_profiles
    ]

    def profile_rate(profile: dict[str, Any]) -> float | None:
        value = profile.get(
            "dedup_historical_correct_rate",
            profile.get("historical_correct_rate"),
        )
        if value is None:
            return None
        return safe_float(value)

    historical_rates = [
        profile_rate(profile)
        for profile in profile_rows
    ]
    historical_rates = [
        value
        for value in historical_rates
        if value is not None
    ]

    target_model_error_hits = 0
    known_error_model_hits = 0
    historical_low_accuracy_hits = 0
    for profile in profile_rows:
        known_error_models = {
            str(item)
            for item in as_list(profile.get("known_error_models"))
        }
        if model_key in known_error_models:
            known_error_model_hits += 1

        model_results = profile.get("model_results", {})
        if isinstance(model_results, dict):
            model_result = model_results.get(model_key)
            if isinstance(model_result, dict) and safe_int(model_result.get("is_correct")) == 0:
                target_model_error_hits += 1

        rate = profile_rate(profile)
        if rate is not None and rate < 0.5:
            historical_low_accuracy_hits += 1

    weak_abilities: list[dict[str, Any]] = []
    if isinstance(model_profile, dict):
        by_ability = model_profile.get("by_ability", {})
        if isinstance(by_ability, dict):
            for ability, metrics in by_ability.items():
                if not isinstance(metrics, dict):
                    continue
                valid = safe_int(metrics.get("valid"))
                accuracy = metrics.get("accuracy")
                if valid <= 0 or accuracy is None:
                    continue
                weak_abilities.append(
                    {
                        "ability": str(ability),
                        "accuracy": safe_float(accuracy),
                        "valid": valid,
                        "incorrect": safe_int(metrics.get("incorrect")),
                    }
                )
    weak_abilities.sort(
        key=lambda item: (
            item["accuracy"],
            -item["valid"],
            item["ability"],
        )
    )
    weak_ability_names = {
        item["ability"]
        for item in weak_abilities[:10]
    }

    selected_abilities: set[str] = set()
    selected_datasets: set[str] = set()
    selected_tasks: set[str] = set()
    for row in rows:
        selected_datasets.add(
            str(row.get("dataset_name") or "unknown")
        )
        selected_tasks.add(
            str(row.get("task_type") or "unknown")
        )
        for ability in as_list(row.get("ability")):
            selected_abilities.add(str(ability))

    covered_weak_abilities = sorted(
        selected_abilities & weak_ability_names
    )

    covered_error_patterns: list[dict[str, Any]] = []
    seen_pattern_keys: set[tuple[str, str, str]] = set()
    for pattern in error_patterns:
        dataset = str(pattern.get("dataset_name") or "unknown")
        task = str(pattern.get("task_type") or "unknown")
        ability = str(pattern.get("ability") or "unknown")
        sample_examples = {
            str(item)
            for item in as_list(pattern.get("example_sample_ids"))
        }
        if (
            dataset in selected_datasets
            and task in selected_tasks
            and ability in selected_abilities
        ) or sample_examples.intersection(selected_id_set):
            key = (dataset, task, ability)
            if key in seen_pattern_keys:
                continue
            seen_pattern_keys.add(key)
            covered_error_patterns.append(
                {
                    "dataset_name": dataset,
                    "task_type": task,
                    "ability": ability,
                    "incorrect_count": safe_int(pattern.get("incorrect_count")),
                    "example_sample_ids": list(sample_examples.intersection(selected_id_set))[:5],
                }
            )
    covered_error_patterns.sort(
        key=lambda item: (
            -item["incorrect_count"],
            item["dataset_name"],
            item["task_type"],
            item["ability"],
        )
    )

    trace_by_id = {
        str(row.get("sample_id")): row
        for row in rows
        if row.get("sample_id") is not None
    }

    def example_sort_key(sample_id: str) -> tuple[float, int, float, int]:
        row = trace_by_id.get(sample_id, {})
        profile = sample_profiles.get(sample_id, {})
        k_value = score(row, "K_i")
        model_result = {}
        if isinstance(profile.get("model_results"), dict):
            model_result = profile["model_results"].get(model_key, {})
        target_error = (
            1
            if isinstance(model_result, dict)
            and safe_int(model_result.get("is_correct")) == 0
            else 0
        )
        rate = profile_rate(profile)
        return (
            -(k_value if k_value is not None else -1.0),
            -target_error,
            rate if rate is not None else 1.0,
            safe_int(row.get("ranks", {}).get("selection_rank"), 999999),
        )

    examples: list[dict[str, Any]] = []
    for sample_id in sorted(selected_ids, key=example_sort_key)[:max_examples]:
        row = trace_by_id.get(sample_id, {})
        profile = sample_profiles.get(sample_id, {})
        selection = row.get("selection", {})
        ranks = row.get("ranks", {})
        scores = row.get("scores", {})
        model_result = {}
        if isinstance(profile.get("model_results"), dict):
            result = profile["model_results"].get(model_key)
            if isinstance(result, dict):
                model_result = result
        examples.append(
            {
                "sample_id": sample_id,
                "selection_rank": ranks.get("selection_rank"),
                "dataset_name": row.get("dataset_name"),
                "task_type": row.get("task_type"),
                "ability": row.get("ability"),
                "R_i": scores.get("R_i"),
                "V_i": scores.get("V_i"),
                "K_i": scores.get("K_i"),
                "F_i": scores.get("F_i"),
                "kag_reason": selection.get("kag_reason"),
                "kag_subscores": selection.get("kag_subscores"),
                "known_error_models": profile.get("known_error_models", []),
                "historical_eval_count": profile.get(
                    "dedup_historical_eval_count",
                    profile.get("historical_eval_count"),
                ),
                "historical_correct_rate": profile_rate(profile),
                "target_model_result": {
                    "is_correct": model_result.get("is_correct"),
                    "judge_method": model_result.get("judge_method"),
                    "judge_confidence": model_result.get("judge_confidence"),
                    "run_id": model_result.get("run_id"),
                }
                if model_result
                else None,
                "selection_reason": selection.get("selection_reason"),
            }
        )

    selected_count = len(selected_ids)
    return {
        "source_files": {
            "trace": str(trace_path.resolve()) if trace_path else None,
            "kag_dir": str(resolved_kag_dir),
            "sample_profiles": str(resolved_kag_dir / "sample_profiles.jsonl"),
            "model_profiles": str(resolved_kag_dir / "model_profiles.jsonl"),
            "error_patterns": str(resolved_kag_dir / "error_patterns.jsonl"),
            "kag_summary": str(kag_summary_path) if kag_summary_path.is_file() else None,
        },
        "kag_enabled_in_ranking": bool(clean_k_values),
        "selected_count": selected_count,
        "mean_K_i": (
            sum(clean_k_values) / len(clean_k_values)
            if clean_k_values
            else None
        ),
        "mean_historical_correct_rate": (
            sum(historical_rates) / len(historical_rates)
            if historical_rates
            else None
        ),
        "known_error_model_hit_count": known_error_model_hits,
        "known_error_model_hit_rate": (
            known_error_model_hits / selected_count
            if selected_count
            else None
        ),
        "target_model_error_hit_count": target_model_error_hits,
        "target_model_error_hit_rate": (
            target_model_error_hits / selected_count
            if selected_count
            else None
        ),
        "historical_low_accuracy_hit_count": historical_low_accuracy_hits,
        "historical_low_accuracy_hit_rate": (
            historical_low_accuracy_hits / selected_count
            if selected_count
            else None
        ),
        "covered_weak_abilities": covered_weak_abilities,
        "top_model_weak_abilities": weak_abilities[:8],
        "covered_error_pattern_count": len(covered_error_patterns),
        "covered_error_patterns": covered_error_patterns[:8],
        "kag_summary_counts": (
            kag_summary.get("counts")
            if isinstance(kag_summary, dict)
            else None
        ),
        "examples": examples,
    }


def kag_evidence_path_markdown(
    report: dict[str, Any],
) -> list[str]:
    evidence = report.get("kag_evidence_path")
    if not evidence:
        return []

    enabled_text = (
        "是"
        if evidence.get("kag_enabled_in_ranking")
        else "否。本节仍使用全局 KAG profile 解释这些样本的历史诊断证据。"
    )

    lines = [
        "## KAG Evidence Path",
        "",
        (
            "本节把本次入选样本与全局 KAG 评测记忆连接起来，"
            "用于说明这些样本是否命中过历史弱点、错误模式和模型画像。"
        ),
        "",
        f"- 本次排序是否启用 KAG：{enabled_text}",
        f"- KAG profile 目录：`{evidence.get('source_files', {}).get('kag_dir')}`",
        f"- 入选样本数：{evidence.get('selected_count')}",
        f"- 平均 K_i：{safe_float(evidence.get('mean_K_i')):.3f}" if evidence.get("mean_K_i") is not None else "- 平均 K_i：N/A",
        f"- 入选样本历史平均正确率：{percentage(evidence.get('mean_historical_correct_rate'))}",
        f"- 命中 `{report.get('model_key')}` 历史错误样本：{evidence.get('target_model_error_hit_count')} / {evidence.get('selected_count')} ({percentage(evidence.get('target_model_error_hit_rate'))})",
        f"- 命中 known-error model 样本：{evidence.get('known_error_model_hit_count')} / {evidence.get('selected_count')} ({percentage(evidence.get('known_error_model_hit_rate'))})",
        f"- 命中历史低正确率样本：{evidence.get('historical_low_accuracy_hit_count')} / {evidence.get('selected_count')} ({percentage(evidence.get('historical_low_accuracy_hit_rate'))})",
        f"- 覆盖历史错误模式数：{evidence.get('covered_error_pattern_count')}",
        "",
    ]

    counts = evidence.get("kag_summary_counts")
    if isinstance(counts, dict):
        lines.extend(
            [
                "### KAG Memory Scale",
                "",
                "| Item | Count |",
                "|---|---:|",
            ]
        )
        for key in [
            "run_dirs_seen",
            "sample_profiles",
            "model_profiles",
            "error_patterns",
            "dedup_judged_rows",
        ]:
            if key in counts:
                lines.append(f"| {key} | {counts.get(key)} |")
        lines.append("")

    weak_abilities = evidence.get("covered_weak_abilities", [])
    if weak_abilities:
        lines.extend(
            [
                "### Covered Model Weaknesses",
                "",
                "本次 benchmark 覆盖了目标模型历史画像中的以下薄弱能力：",
                "",
            ]
        )
        for ability in weak_abilities:
            lines.append(f"- `{ability}`")
        lines.append("")

    error_patterns = evidence.get("covered_error_patterns", [])
    if error_patterns:
        lines.extend(
            [
                "### Covered Historical Error Patterns",
                "",
                "| Dataset | Task | Ability | Historical Incorrect Count | Selected Examples |",
                "|---|---|---|---:|---|",
            ]
        )
        for item in error_patterns:
            examples = ", ".join(
                f"`{sample_id}`"
                for sample_id in item.get("example_sample_ids", [])
            )
            lines.append(
                "| {dataset} | {task} | {ability} | {count} | {examples} |".format(
                    dataset=item.get("dataset_name"),
                    task=item.get("task_type"),
                    ability=item.get("ability"),
                    count=item.get("incorrect_count"),
                    examples=examples or "N/A",
                )
            )
        lines.append("")

    examples = evidence.get("examples", [])
    if examples:
        lines.extend(
            [
                "### Per-sample Evidence",
                "",
                "| Rank | Sample | Scores | Historical Evidence | KAG Reason |",
                "|---:|---|---|---|---|",
            ]
        )
        for item in examples:
            score_text = (
                f"R_i={item.get('R_i')}; "
                f"V_i={item.get('V_i')}; "
                f"K_i={item.get('K_i')}; "
                f"F_i={item.get('F_i')}"
            )
            target_result = item.get("target_model_result")
            target_text = "target model history: N/A"
            if isinstance(target_result, dict):
                target_text = (
                    "target model history: "
                    f"correct={target_result.get('is_correct')}, "
                    f"method={target_result.get('judge_method')}, "
                    f"run={target_result.get('run_id')}"
                )
            known_error_models = ", ".join(
                str(model)
                for model in as_list(item.get("known_error_models"))
            )
            history_text = (
                f"eval_count={item.get('historical_eval_count')}; "
                f"historical_correct_rate={percentage(item.get('historical_correct_rate'))}; "
                f"known_error_models={known_error_models or 'N/A'}; "
                f"{target_text}"
            )
            reason = (
                item.get("kag_reason")
                or item.get("selection_reason")
                or "N/A"
            )
            lines.append(
                "| {rank} | `{sample}` | {scores} | {history} | {reason} |".format(
                    rank=item.get("selection_rank"),
                    sample=item.get("sample_id"),
                    scores=truncate_text(score_text, max_length=180),
                    history=truncate_text(history_text, max_length=260),
                    reason=truncate_text(reason, max_length=260),
                )
            )
        lines.append("")

    return lines


def load_prediction_stability_report(
    stability_path: Path | None,
) -> dict[str, Any] | None:
    if stability_path is None:
        return None
    resolved = stability_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Prediction stability report does not exist: {resolved}"
        )
    report = read_json(resolved)
    report["source_file"] = str(resolved)
    return report


def prediction_stability_markdown(
    report: dict[str, Any],
) -> list[str]:
    stability_report = report.get("prediction_stability")
    if not stability_report:
        return []

    stability = stability_report.get(
        "stability",
        stability_report,
    )
    unstable_samples = stability.get(
        "unstable_samples",
        [],
    )

    def rate(key: str) -> str:
        return percentage(stability.get(key))

    lines = [
        "## Prediction Stability",
        "",
        (
            "本节说明同一模型在相同或高度可比 benchmark 上多次预测时的稳定性。"
            "它用于区分“模型能力不足”和“模型输出不稳定”。"
        ),
        "",
        f"- Stability 文件：`{stability_report.get('source_file')}`",
        f"- 对比 run 数：{stability.get('run_count')}",
        f"- 共同样本数：{stability.get('common_sample_count')}",
        f"- Prediction flip rate：{rate('prediction_flip_rate')}",
        f"- Correctness flip rate：{rate('correctness_flip_rate')}",
        f"- 同一 prediction 被改判比例：{rate('same_prediction_but_correctness_flip_rate')}",
        f"- 多数投票准确率：{rate('majority_vote_accuracy')}",
        f"- Best-case accuracy：{rate('best_case_accuracy')}",
        f"- Worst-case accuracy：{rate('worst_case_accuracy')}",
        f"- Pairwise prediction agreement：{rate('pairwise_prediction_agreement')}",
        "",
    ]

    runs = stability_report.get("runs", [])
    if runs:
        lines.extend(
            [
                "### Compared Runs",
                "",
                "| Run | Accuracy | Correct | Incorrect |",
                "|---|---:|---:|---:|",
            ]
        )
        for run in runs:
            summary = run.get("summary", {})
            overall = (
                summary.get("overall", summary)
                if isinstance(summary, dict)
                else {}
            )
            lines.append(
                "| {run_id} | {accuracy} | {correct} | {incorrect} |".format(
                    run_id=run.get("run_id"),
                    accuracy=percentage(overall.get("accuracy")),
                    correct=overall.get("correct"),
                    incorrect=overall.get("incorrect"),
                )
            )
        lines.append("")

    if unstable_samples:
        lines.extend(
            [
                "### Unstable Sample Examples",
                "",
                "| Sample | Prediction Variants | Correctness Variants | Run Outcomes |",
                "|---|---:|---:|---|",
            ]
        )
        for item in unstable_samples[:10]:
            outcomes = []
            for run in item.get("runs", []):
                outcomes.append(
                    f"{run.get('run_id')}: correct={run.get('correct')}, method={run.get('judge_method')}"
                )
            lines.append(
                "| `{sample}` | {preds} | {correctness} | {outcomes} |".format(
                    sample=item.get("sample_id"),
                    preds=item.get("prediction_variants"),
                    correctness=item.get("correctness_variants"),
                    outcomes="<br>".join(outcomes),
                )
            )
        lines.append("")

    return lines


def build_markdown_report(
    report: dict[str, Any],
) -> str:
    overall = report["overall"]
    review_status = report[
        "review_status"
    ]

    lines: list[str] = [
        "# 多模态模型能力诊断报告",
        "",
        f"- 模型：`{report['model_key']}`",
        f"- 总样本数：{overall['total']}",
        f"- 有效样本数：{overall['valid']}",
        f"- 正确数：{overall['correct']}",
        f"- 错误数：{overall['incorrect']}",
        f"- 总体准确率：{percentage(overall['accuracy'])}",
        f"- 整体等级：{overall['level_label']}",
        (
            "- 是否需要人工复核："
            f"{'是' if review_status.get('needs_manual_review') else '否'}"
        ),
        "",
        "## 总体结论",
        "",
        report["overall_conclusion"],
        "",
        "## 优势能力",
        "",
    ]

    strengths = report[
        "strengths"
    ]

    if strengths:
        for item in strengths:
            lines.append(
                "- "
                f"`{item['name']}`："
                f"{item['correct']}/{item['total']}，"
                f"准确率 {percentage(item['accuracy'])}"
            )
    else:
        lines.append(
            "- 当前没有达到强项阈值且样本量充足的能力。"
        )

    lines.extend(
        [
            "",
            "## 薄弱能力",
            "",
        ]
    )

    weaknesses = report[
        "weaknesses"
    ]

    if weaknesses:
        for item in weaknesses:
            lines.append(
                "- "
                f"`{item['name']}`："
                f"{item['correct']}/{item['total']}，"
                f"准确率 {percentage(item['accuracy'])}"
            )
    else:
        lines.append(
            "- 当前没有检测到样本量充足的明显薄弱能力。"
        )

    lines.append("")

    lines.extend(
        metric_table_markdown(
            "能力表现",
            report[
                "ability_diagnostics"
            ],
        )
    )

    lines.extend(
        metric_table_markdown(
            "任务表现",
            report[
                "task_diagnostics"
            ],
        )
    )

    lines.extend(
        metric_table_markdown(
            "难度表现",
            report[
                "difficulty_diagnostics"
            ],
        )
    )

    lines.extend(
        metric_table_markdown(
            "数据集表现",
            report[
                "dataset_diagnostics"
            ],
        )
    )

    lines.extend(
        metric_table_markdown(
            "领域表现",
            report[
                "domain_diagnostics"
            ],
        )
    )

    lines.extend(
        evaluation_standards_markdown(
            report
        )
    )


    recommendation_trace = report.get("benchmark_recommendation_trace")
    if recommendation_trace:
        lines.extend(
            [
                "## Benchmark Recommendation Trace",
                "",
                (
                    "本节说明本次 benchmark 的样本选择依据，"
                    "用于追踪需求、候选召回、R_i/V_i/F_i 分数和最终入选原因。"
                ),
                "",
                f"- Trace 文件：`{recommendation_trace.get('source_file')}`",
                f"- 选择模式：`{recommendation_trace.get('selection_mode')}`",
                f"- 入选样本数：{recommendation_trace.get('selected_count')}",
                "",
                "| 指标 | 均值 |",
                "|---|---:|",
            ]
        )
        score_summary = recommendation_trace.get("score_summary", {})
        for key in ["mean_R_i", "mean_V_i", "mean_K_i", "mean_F_i"]:
            value = score_summary.get(key)
            display_value = "N/A" if value is None else f"{safe_float(value):.3f}"
            lines.append(f"| {key} | {display_value} |")
        lines.extend(["", "### Top Selected Samples", ""])
        for item in recommendation_trace.get("examples", []):
            lines.extend(
                [
                    f"#### Rank {item.get('selection_rank')} - `{item.get('sample_id')}`",
                    "",
                    f"- 数据集：{item.get('dataset_name')}",
                    f"- 任务：{item.get('task_type')}",
                    f"- 难度：{item.get('difficulty')}",
                    f"- R_i / V_i / K_i / F_i：{item.get('R_i')} / {item.get('V_i')} / {item.get('K_i')} / {item.get('F_i')}",
                    f"- 入选原因：{truncate_text(item.get('selection_reason'), max_length=300)}",
                    "",
                ]
            )

    lines.extend(
        kag_evidence_path_markdown(report)
    )

    lines.extend(
        prediction_stability_markdown(report)
    )

    insufficient = report[
        "insufficient_sample_categories"
    ]

    lines.extend(
        [
            "## 样本不足的能力类别",
            "",
        ]
    )

    if insufficient:
        for item in insufficient:
            lines.append(
                "- "
                f"`{item['name']}`："
                f"{item['total']} 条，"
                f"当前准确率 {percentage(item['accuracy'])}，"
                "样本量不足，不建议据此下强结论。"
            )
    else:
        lines.append(
            "- 没有样本不足的能力类别。"
        )

    lines.extend(
        [
            "",
            "## 典型错误案例",
            "",
        ]
    )

    representative_errors = report[
        "representative_errors"
    ]

    if representative_errors:
        for index, item in enumerate(
            representative_errors,
            start=1,
        ):
            lines.extend(
                [
                    f"### 错误案例 {index}",
                    "",
                    (
                        f"- 样本：`{item.get('sample_id')}`"
                    ),
                    (
                        f"- 数据集：{item.get('dataset_name')}"
                    ),
                    (
                        f"- 任务：{item.get('task_type')}"
                    ),
                    (
                        f"- 难度：{item.get('difficulty')}"
                    ),
                    (
                        "- 能力："
                        f"{json.dumps(item.get('ability'), ensure_ascii=False)}"
                    ),
                    "",
                    "**问题**",
                    "",
                    truncate_text(
                        item.get("question")
                    ),
                    "",
                    "**标准答案**",
                    "",
                    truncate_text(
                        item.get(
                            "reference_answer"
                        )
                    ),
                    "",
                    "**模型回答**",
                    "",
                    truncate_text(
                        item.get("prediction")
                    ),
                    "",
                    "**判分说明**",
                    "",
                    truncate_text(
                        item.get("judge_reason")
                    ),
                    "",
                ]
            )
    else:
        lines.append(
            "- 没有错误案例。"
        )
        lines.append("")

    lines.extend(
        [
            "## 改进建议",
            "",
        ]
    )

    for index, recommendation in enumerate(
        report["recommendations"],
        start=1,
    ):
        lines.append(
            f"{index}. {recommendation}"
        )

    lines.extend(
        [
            "",
            "## 质量控制状态",
            "",
            (
                f"- 无效样本："
                f"{review_status.get('invalid_count', 0)}"
            ),
            (
                f"- 未解决样本："
                f"{review_status.get('unresolved_count', 0)}"
            ),
            (
                f"- 待判样本："
                f"{review_status.get('pending_count', 0)}"
            ),
            (
                f"- 低置信度样本："
                f"{review_status.get('low_confidence_count', 0)}"
            ),
            (
                "- 是否需要人工复核："
                f"{'是' if review_status.get('needs_manual_review') else '否'}"
            ),
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a capability diagnostic report "
            "from benchmark evaluation results."
        )
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_FILE,
        help="Benchmark evaluation summary JSON.",
    )

    parser.add_argument(
        "--errors",
        type=Path,
        default=DEFAULT_ERROR_FILE,
        help="Benchmark error cases JSONL.",
    )

    parser.add_argument(
        "--json-output",
        type=Path,
        default=DEFAULT_JSON_OUTPUT,
        help="Diagnostic report JSON output.",
    )

    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_MARKDOWN_OUTPUT,
        help="Diagnostic report Markdown output.",
    )

    parser.add_argument(
        "--min-samples",
        type=int,
        default=DEFAULT_MIN_SAMPLES,
        help=(
            "Minimum sample count required before "
            "assigning strong/moderate/weak labels."
        ),
    )

    parser.add_argument(
        "--strong-threshold",
        type=float,
        default=DEFAULT_STRONG_THRESHOLD,
        help="Accuracy threshold for strong performance.",
    )

    parser.add_argument(
        "--moderate-threshold",
        type=float,
        default=DEFAULT_MODERATE_THRESHOLD,
        help="Accuracy threshold for moderate performance.",
    )

    parser.add_argument(
        "--max-error-cases",
        type=int,
        default=DEFAULT_MAX_ERROR_CASES,
        help="Maximum representative errors in the report.",
    )

    parser.add_argument(
        "--recommendation-trace",
        type=Path,
        default=None,
        help="Optional KAG-lite recommendation trace JSONL.",
    )

    parser.add_argument(
        "--stability-report",
        type=Path,
        default=None,
        help="Optional prediction stability report JSON.",
    )

    parser.add_argument(
        "--kag-dir",
        type=Path,
        default=DEFAULT_KAG_DIR,
        help="Directory containing global KAG profile JSONL files.",
    )

    args = parser.parse_args()

    if args.min_samples <= 0:
        raise ValueError(
            "--min-samples must be greater than 0."
        )

    if not (
        0.0
        <= args.moderate_threshold
        <= args.strong_threshold
        <= 1.0
    ):
        raise ValueError(
            "Thresholds must satisfy: "
            "0 <= moderate <= strong <= 1."
        )

    if args.max_error_cases < 0:
        raise ValueError(
            "--max-error-cases must be non-negative."
        )

    summary = read_json(
        args.summary.resolve()
    )

    error_rows = read_jsonl(
        args.errors.resolve()
    )

    overall = summary.get(
        "overall",
        {},
    )

    review_status = summary.get(
        "review_status",
        {},
    )

    model_keys = summary.get(
        "model_keys",
        [],
    )

    if isinstance(model_keys, list) and model_keys:
        model_key = str(
            model_keys[0]
        )
    else:
        model_key = "unknown_model"

    total = safe_int(
        overall.get("total")
    )

    valid = safe_int(
        overall.get("valid")
    )

    correct = safe_int(
        overall.get("correct")
    )

    incorrect = safe_int(
        overall.get("incorrect")
    )

    accuracy_value = overall.get(
        "accuracy"
    )

    accuracy = (
        safe_float(accuracy_value)
        if accuracy_value is not None
        else None
    )

    model_level = overall_level(
        accuracy
    )

    ability_diagnostics = (
        build_dimension_diagnostics(
            metrics=summary.get(
                "by_ability",
                {},
            ),
            min_samples=args.min_samples,
            strong_threshold=(
                args.strong_threshold
            ),
            moderate_threshold=(
                args.moderate_threshold
            ),
            exclude_unknown=True,
        )
    )

    task_diagnostics = (
        build_dimension_diagnostics(
            metrics=summary.get(
                "by_task_type",
                {},
            ),
            min_samples=args.min_samples,
            strong_threshold=(
                args.strong_threshold
            ),
            moderate_threshold=(
                args.moderate_threshold
            ),
            exclude_unknown=True,
        )
    )

    difficulty_diagnostics = (
        build_dimension_diagnostics(
            metrics=summary.get(
                "by_difficulty",
                {},
            ),
            min_samples=args.min_samples,
            strong_threshold=(
                args.strong_threshold
            ),
            moderate_threshold=(
                args.moderate_threshold
            ),
            exclude_unknown=True,
        )
    )

    dataset_diagnostics = (
        build_dimension_diagnostics(
            metrics=summary.get(
                "by_dataset",
                {},
            ),
            min_samples=args.min_samples,
            strong_threshold=(
                args.strong_threshold
            ),
            moderate_threshold=(
                args.moderate_threshold
            ),
            exclude_unknown=True,
        )
    )

    domain_diagnostics = (
        build_dimension_diagnostics(
            metrics=summary.get(
                "by_domain",
                {},
            ),
            min_samples=args.min_samples,
            strong_threshold=(
                args.strong_threshold
            ),
            moderate_threshold=(
                args.moderate_threshold
            ),
            exclude_unknown=True,
        )
    )

    strengths = select_strengths(
        ability_diagnostics
    )

    weaknesses = select_weaknesses(
        ability_diagnostics
    )

    task_weaknesses = select_weaknesses(
        task_diagnostics
    )

    insufficient_sample_categories = (
        select_insufficient_sample_items(
            ability_diagnostics
        )
    )

    weak_ability_names = {
        str(item["name"])
        for item in weaknesses
    }

    weak_task_names = {
        str(item["name"])
        for item in task_weaknesses
    }

    representative_errors = (
        build_representative_errors(
            error_rows=error_rows,
            weak_abilities=(
                weak_ability_names
            ),
            weak_tasks=weak_task_names,
            max_cases=args.max_error_cases,
        )
    )

    recommendations = (
        build_recommendations(
            ability_weaknesses=weaknesses,
            task_weaknesses=task_weaknesses,
            difficulty_diagnostics=(
                difficulty_diagnostics
            ),
            review_status=review_status,
        )
    )

    needs_manual_review = bool(
        review_status.get(
            "needs_manual_review",
            False,
        )
    )

    overall_conclusion = (
        build_overall_conclusion(
            model_key=model_key,
            total=total,
            valid=valid,
            correct=correct,
            incorrect=incorrect,
            accuracy=accuracy,
            level=model_level,
            needs_manual_review=(
                needs_manual_review
            ),
        )
    )

    benchmark_recommendation_trace = summarize_recommendation_trace(
        args.recommendation_trace,
    )

    kag_evidence_path = build_kag_evidence_path(
        trace_path=args.recommendation_trace,
        kag_dir=args.kag_dir,
        model_key=model_key,
    )

    prediction_stability = load_prediction_stability_report(
        args.stability_report,
    )

    report = {
        "report_version": (
            "diagnostic_report_v1"
        ),
        "source_files": {
            "summary": str(
                args.summary.resolve()
            ),
            "errors": str(
                args.errors.resolve()
            ),
            "recommendation_trace": str(args.recommendation_trace.resolve()) if args.recommendation_trace else None,
            "prediction_stability": str(args.stability_report.resolve()) if args.stability_report else None,
            "kag_dir": str(args.kag_dir.resolve()) if args.kag_dir else None,
        },
        "model_key": model_key,
        "model_ids": summary.get(
            "model_ids",
            [],
        ),
        "overall": {
            "total": total,
            "valid": valid,
            "invalid": safe_int(
                overall.get("invalid")
            ),
            "correct": correct,
            "incorrect": incorrect,
            "unresolved": safe_int(
                overall.get("unresolved")
            ),
            "accuracy": accuracy,
            "level": model_level,
            "level_label": (
                level_label(model_level)
            ),
        },
        "review_status": review_status,
        "overall_conclusion": (
            overall_conclusion
        ),
        "strengths": strengths,
        "weaknesses": weaknesses,
        "ability_diagnostics": (
            ability_diagnostics
        ),
        "task_diagnostics": (
            task_diagnostics
        ),
        "difficulty_diagnostics": (
            difficulty_diagnostics
        ),
        "dataset_diagnostics": (
            dataset_diagnostics
        ),
        "domain_diagnostics": (
            domain_diagnostics
        ),
        "insufficient_sample_categories": (
            insufficient_sample_categories
        ),
        "representative_errors": (
            representative_errors
        ),
        "recommendations": recommendations,
        "benchmark_recommendation_trace": benchmark_recommendation_trace,
        "kag_evidence_path": kag_evidence_path,
        "prediction_stability": prediction_stability,
        "judge_method_distribution": (
            summary.get(
                "judge_method_distribution",
                {},
            )
        ),
        "evaluation_standard_distribution": (
            summary.get(
                "evaluation_standard_distribution",
                {},
            )
        ),
        "metric_name_distribution": (
            summary.get(
                "metric_name_distribution",
                {},
            )
        ),
        "metric_source_distribution": (
            summary.get(
                "metric_source_distribution",
                {},
            )
        ),
        "unknown_metadata_counts": {
            "domain_unknown": safe_int(
                summary.get(
                    "by_domain",
                    {},
                )
                .get(
                    "unknown",
                    {},
                )
                .get(
                    "total",
                    0,
                )
            ),
            "ability_unknown": safe_int(
                summary.get(
                    "by_ability",
                    {},
                )
                .get(
                    "unknown",
                    {},
                )
                .get(
                    "total",
                    0,
                )
            ),
            "task_type_unknown": safe_int(
                summary.get(
                    "by_task_type",
                    {},
                )
                .get(
                    "unknown",
                    {},
                )
                .get(
                    "total",
                    0,
                )
            ),
            "difficulty_unknown": safe_int(
                summary.get(
                    "by_difficulty",
                    {},
                )
                .get(
                    "unknown",
                    {},
                )
                .get(
                    "total",
                    0,
                )
            ),
        },
        "output_files": {
            "json": str(
                args.json_output.resolve()
            ),
            "markdown": str(
                args.markdown_output.resolve()
            ),
        },
    }

    markdown_report = (
        build_markdown_report(report)
    )

    write_json(
        args.json_output.resolve(),
        report,
    )

    write_text(
        args.markdown_output.resolve(),
        markdown_report,
    )

    print("=" * 72)
    print("Capability diagnostic report completed")
    print("=" * 72)
    print("Model:", model_key)
    print("Total:", total)
    print("Correct:", correct)
    print("Incorrect:", incorrect)
    print("Accuracy:", percentage(accuracy))
    print(
        "Performance level:",
        level_label(model_level),
    )
    print(
        "Strengths:",
        len(strengths),
    )
    print(
        "Weaknesses:",
        len(weaknesses),
    )
    print(
        "Representative errors:",
        len(representative_errors),
    )
    print(
        "Needs manual review:",
        needs_manual_review,
    )
    print(
        "JSON report:",
        args.json_output.resolve(),
    )
    print(
        "Markdown report:",
        args.markdown_output.resolve(),
    )


if __name__ == "__main__":
    main()
