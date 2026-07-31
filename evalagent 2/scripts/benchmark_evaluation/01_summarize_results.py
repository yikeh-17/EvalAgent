#!/usr/bin/env python3
"""
Summarize benchmark evaluation results.

Input:
    A final judged JSONL file, for example:
    data/benchmark_evaluation/judging/
    qwen_vl_plus_llm_judged.jsonl

Outputs:
    1. JSON summary
    2. Error cases JSONL
    3. Invalid cases JSONL

The summary includes:
    - overall accuracy
    - valid / invalid counts
    - correct / incorrect counts
    - accuracy by dataset
    - accuracy by task type
    - accuracy by difficulty
    - accuracy by ability
    - judge method distribution
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/judging/"
    "qwen_vl_plus_llm_judged.jsonl"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/results/"
    "qwen_vl_plus_summary.json"
)

DEFAULT_ERROR_FILE = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/results/"
    "qwen_vl_plus_error_cases.jsonl"
)

DEFAULT_INVALID_FILE = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/results/"
    "qwen_vl_plus_invalid_cases.jsonl"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {error}"
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} in {path} is not a JSON object."
                )

            rows.append(row)

    return rows


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(value: Any, default: str = "unknown") -> str:
    if value is None:
        return default

    text = str(value).strip()

    return text if text else default


def parse_abilities(value: Any) -> list[str]:
    if value is None:
        return ["unknown"]

    if isinstance(value, list):
        abilities = [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

        return abilities or ["unknown"]

    if isinstance(value, str):
        text = value.strip()

        if not text:
            return ["unknown"]

        try:
            parsed = json.loads(text)

            if isinstance(parsed, list):
                abilities = [
                    str(item).strip()
                    for item in parsed
                    if str(item).strip()
                ]

                return abilities or ["unknown"]

        except json.JSONDecodeError:
            pass

        if "," in text:
            abilities = [
                item.strip()
                for item in text.split(",")
                if item.strip()
            ]

            return abilities or ["unknown"]

        return [text]

    return [str(value).strip() or "unknown"]


def get_reference_answer(row: dict[str, Any]) -> Any:
    return (
        row.get("reference_answer")
        or row.get("answer")
        or row.get("ground_truth")
    )


def get_is_valid(row: dict[str, Any]) -> bool:
    value = row.get("is_valid")

    if value in (1, True, "1", "true", "True"):
        return True

    if value in (0, False, "0", "false", "False"):
        return False

    status = normalize_text(
        row.get("status")
        or row.get("prediction_status"),
        default="",
    ).lower()

    if status in {"failed", "error", "invalid", "missing"}:
        return False

    prediction = row.get("prediction")

    return prediction not in (None, "")


def get_is_correct(row: dict[str, Any]) -> bool | None:
    value = row.get("is_correct")

    if value in (1, True, "1", "true", "True"):
        return True

    if value in (0, False, "0", "false", "False"):
        return False

    return None


def compute_group_metrics(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        key = normalize_text(row.get(field))
        grouped[key].append(row)

    output: dict[str, dict[str, Any]] = {}

    for key, group_rows in grouped.items():
        valid_rows = [
            row
            for row in group_rows
            if get_is_valid(row)
        ]

        correct_rows = [
            row
            for row in valid_rows
            if get_is_correct(row) is True
        ]

        incorrect_rows = [
            row
            for row in valid_rows
            if get_is_correct(row) is False
        ]

        unresolved_rows = [
            row
            for row in valid_rows
            if get_is_correct(row) is None
        ]

        valid_count = len(valid_rows)
        correct_count = len(correct_rows)

        accuracy = (
            correct_count / valid_count
            if valid_count > 0
            else None
        )

        output[key] = {
            "total": len(group_rows),
            "valid": valid_count,
            "invalid": len(group_rows) - valid_count,
            "correct": correct_count,
            "incorrect": len(incorrect_rows),
            "unresolved": len(unresolved_rows),
            "accuracy": (
                round(accuracy, 6)
                if accuracy is not None
                else None
            ),
        }

    return dict(
        sorted(
            output.items(),
            key=lambda item: (
                -item[1]["total"],
                item[0],
            ),
        )
    )


def compute_ability_metrics(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    ability_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        for ability in parse_abilities(row.get("ability")):
            ability_rows[ability].append(row)

    output: dict[str, dict[str, Any]] = {}

    for ability, group_rows in ability_rows.items():
        valid_rows = [
            row
            for row in group_rows
            if get_is_valid(row)
        ]

        correct_rows = [
            row
            for row in valid_rows
            if get_is_correct(row) is True
        ]

        incorrect_rows = [
            row
            for row in valid_rows
            if get_is_correct(row) is False
        ]

        unresolved_rows = [
            row
            for row in valid_rows
            if get_is_correct(row) is None
        ]

        valid_count = len(valid_rows)
        correct_count = len(correct_rows)

        accuracy = (
            correct_count / valid_count
            if valid_count > 0
            else None
        )

        output[ability] = {
            "total": len(group_rows),
            "valid": valid_count,
            "invalid": len(group_rows) - valid_count,
            "correct": correct_count,
            "incorrect": len(incorrect_rows),
            "unresolved": len(unresolved_rows),
            "accuracy": (
                round(accuracy, 6)
                if accuracy is not None
                else None
            ),
        }

    return dict(
        sorted(
            output.items(),
            key=lambda item: (
                -item[1]["total"],
                item[0],
            ),
        )
    )


def build_case_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "pilot_id": row.get("pilot_id"),
        "sample_id": row.get("sample_id") or row.get("id"),
        "dataset_name": row.get("dataset_name"),
        "task_type": row.get("task_type"),
        "domain": row.get("domain"),
        "difficulty": row.get("difficulty"),
        "ability": row.get("ability"),
        "question": row.get("question"),
        "reference_answer": get_reference_answer(row),
        "prediction": row.get("prediction"),
        "model_key": row.get("model_key"),
        "model_id": row.get("model_id"),
        "provider": row.get("provider"),
        "is_valid": row.get("is_valid"),
        "is_correct": row.get("is_correct"),
        "judge_method": row.get("judge_method"),
        "judge_confidence": row.get("judge_confidence"),
        "judge_reason": (
            row.get("judge_reason")
            or row.get("reason")
            or row.get("llm_judge_reason")
        ),
        "evaluation_standard": row.get("evaluation_standard"),
        "metric_name": row.get("metric_name"),
        "metric_source": row.get("metric_source"),
        "numeric_tolerance": row.get("numeric_tolerance"),
        "diagnostic_dimensions": row.get("diagnostic_dimensions"),
        "status": row.get("status"),
        "error": row.get("error"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize benchmark model evaluation results."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="Final judged JSONL file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Summary JSON output file.",
    )

    parser.add_argument(
        "--error-output",
        type=Path,
        default=DEFAULT_ERROR_FILE,
        help="Incorrect cases JSONL output file.",
    )

    parser.add_argument(
        "--invalid-output",
        type=Path,
        default=DEFAULT_INVALID_FILE,
        help="Invalid cases JSONL output file.",
    )

    args = parser.parse_args()

    rows = read_jsonl(args.input.resolve())

    valid_rows = [
        row
        for row in rows
        if get_is_valid(row)
    ]

    invalid_rows = [
        row
        for row in rows
        if not get_is_valid(row)
    ]

    correct_rows = [
        row
        for row in valid_rows
        if get_is_correct(row) is True
    ]

    incorrect_rows = [
        row
        for row in valid_rows
        if get_is_correct(row) is False
    ]

    unresolved_rows = [
        row
        for row in valid_rows
        if get_is_correct(row) is None
    ]

    valid_count = len(valid_rows)
    correct_count = len(correct_rows)

    overall_accuracy = (
        correct_count / valid_count
        if valid_count > 0
        else None
    )

    pending_count = sum(
    row.get("needs_llm_judge") is True
    or row.get("judge_status") == "pending"
    for row in rows
)

    low_confidence_count = sum(
        isinstance(row.get("judge_confidence"), (int, float))
        and row.get("judge_confidence") < 0.8
        for row in rows
    )

    invalid_count = len(invalid_rows)
    unresolved_count = len(unresolved_rows)

    needs_manual_review = (
        invalid_count > 0
        or unresolved_count > 0
        or pending_count > 0
        or low_confidence_count > 0
    )

    model_keys = sorted(
        {
            normalize_text(row.get("model_key"))
            for row in rows
        }
    )

    model_ids = sorted(
        {
            normalize_text(row.get("model_id"))
            for row in rows
            if row.get("model_id")
        }
    )

    judge_methods = Counter(
        normalize_text(row.get("judge_method"))
        for row in rows
    )

    evaluation_standards = Counter(
        normalize_text(row.get("evaluation_standard"))
        for row in rows
    )

    metric_names = Counter(
        normalize_text(row.get("metric_name"))
        for row in rows
    )

    metric_sources = Counter(
        normalize_text(row.get("metric_source"))
        for row in rows
    )

    summary = {
        "input_file": str(args.input.resolve()),
        "model_keys": model_keys,
        "model_ids": model_ids,
        "overall": {
            "total": len(rows),
            "valid": valid_count,
            "invalid": len(invalid_rows),
            "correct": correct_count,
            "incorrect": len(incorrect_rows),
            "unresolved": len(unresolved_rows),
            "accuracy": (
                round(overall_accuracy, 6)
                if overall_accuracy is not None
                else None
            ),
        },
        "review_status": {
        "needs_manual_review": needs_manual_review,
        "invalid_count": invalid_count,
        "unresolved_count": unresolved_count,
        "pending_count": pending_count,
        "low_confidence_count": low_confidence_count,
        "confidence_threshold": 0.8,
        },
    
        "judge_method_distribution": dict(
            judge_methods.most_common()
        ),
        "evaluation_standard_distribution": dict(
            evaluation_standards.most_common()
        ),
        "metric_name_distribution": dict(
            metric_names.most_common()
        ),
        "metric_source_distribution": dict(
            metric_sources.most_common()
        ),
        "by_dataset": compute_group_metrics(
            rows,
            "dataset_name",
        ),
        "by_task_type": compute_group_metrics(
            rows,
            "task_type",
        ),
        "by_domain": compute_group_metrics(
            rows,
            "domain",
        ),
        "by_difficulty": compute_group_metrics(
            rows,
            "difficulty",
        ),
        "by_ability": compute_ability_metrics(rows),
        "output_files": {
            "summary": str(args.output.resolve()),
            "error_cases": str(args.error_output.resolve()),
            "invalid_cases": str(args.invalid_output.resolve()),
        },
    }

    error_cases = [
        build_case_record(row)
        for row in incorrect_rows
    ]

    invalid_cases = [
        build_case_record(row)
        for row in invalid_rows
    ]

    write_json(
        args.output.resolve(),
        summary,
    )

    write_jsonl(
        args.error_output.resolve(),
        error_cases,
    )

    write_jsonl(
        args.invalid_output.resolve(),
        invalid_cases,
    )

    print("=" * 72)
    print("Benchmark evaluation summary completed")
    print("=" * 72)
    print("Input rows:", len(rows))
    print("Valid:", valid_count)
    print("Invalid:", len(invalid_rows))
    print("Correct:", correct_count)
    print("Incorrect:", len(incorrect_rows))
    print("Unresolved:", len(unresolved_rows))
    print("Needs manual review:", needs_manual_review)
    print("Pending:", pending_count)
    print("Low confidence:", low_confidence_count)

    if overall_accuracy is None:
        print("Accuracy: N/A")
    else:
        print(f"Accuracy: {overall_accuracy:.4f}")

    print("Summary:", args.output.resolve())
    print("Error cases:", args.error_output.resolve())
    print("Invalid cases:", args.invalid_output.resolve())


if __name__ == "__main__":
    main()
