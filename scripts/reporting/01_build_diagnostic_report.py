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


def truncate_text(
    value: Any,
    max_length: int = 500,
) -> str:
    text = str(value or "").strip()

    if len(text) <= max_length:
        return text

    return text[: max_length - 3] + "..."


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
        "judge_method_distribution": (
            summary.get(
                "judge_method_distribution",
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