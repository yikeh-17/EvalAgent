#!/usr/bin/env python3
"""
Run the reporting pipeline for benchmark evaluation results.

Pipeline:
    1. Read benchmark evaluation summary and error cases.
    2. Build JSON and Markdown diagnostic reports.
    3. Validate the generated report files.
    4. Print a concise final report summary.

Example:
    python scripts/reporting/02_run_reporting_pipeline.py \
        --summary data/benchmark_evaluation/results/qwen_vl_plus_summary.json \
        --errors data/benchmark_evaluation/results/qwen_vl_plus_error_cases.jsonl \
        --model-key qwen_vl_plus \
        --overwrite
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_BUILDER = (
    PROJECT_ROOT
    / "scripts/reporting/01_build_diagnostic_report.py"
)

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

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/reports"
)


def validate_file(
    path: Path,
    description: str,
) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{description} does not exist: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"{description} is not a file: {path}"
        )


def read_json(path: Path) -> dict[str, Any]:
    validate_file(path, "JSON file")

    value = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(value, dict):
        raise ValueError(
            f"Expected a JSON object in: {path}"
        )

    return value


def count_jsonl_rows(path: Path) -> int:
    validate_file(path, "JSONL file")

    with path.open("r", encoding="utf-8") as file:
        return sum(
            1
            for line in file
            if line.strip()
        )


def run_command(
    command: list[str],
    step_name: str,
) -> None:
    print()
    print("=" * 80)
    print(step_name)
    print("=" * 80)
    print("Command:")
    print(" ".join(command))
    print()

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{step_name} failed with exit code "
            f"{result.returncode}."
        )


def infer_model_key(
    summary: dict[str, Any],
    fallback: str | None,
) -> str:
    if fallback:
        return fallback.strip()

    model_keys = summary.get("model_keys")

    if isinstance(model_keys, list) and model_keys:
        model_key = str(model_keys[0]).strip()

        if model_key:
            return model_key

    return "unknown_model"


def build_output_paths(
    output_dir: Path,
    model_key: str,
) -> tuple[Path, Path]:
    json_output = (
        output_dir
        / f"{model_key}_diagnostic_report.json"
    )

    markdown_output = (
        output_dir
        / f"{model_key}_diagnostic_report.md"
    )

    return json_output, markdown_output


def print_final_summary(
    report_path: Path,
    markdown_path: Path,
    error_count: int,
) -> None:
    report = read_json(report_path)

    overall = report.get("overall", {})
    review_status = report.get(
        "review_status",
        {},
    )

    strengths = report.get(
        "strengths",
        [],
    )

    weaknesses = report.get(
        "weaknesses",
        [],
    )

    recommendations = report.get(
        "recommendations",
        [],
    )

    print()
    print("=" * 80)
    print("Reporting pipeline completed")
    print("=" * 80)
    print(
        "Model:",
        report.get("model_key"),
    )
    print(
        "Total:",
        overall.get("total"),
    )
    print(
        "Correct:",
        overall.get("correct"),
    )
    print(
        "Incorrect:",
        overall.get("incorrect"),
    )
    print(
        "Accuracy:",
        overall.get("accuracy"),
    )
    print(
        "Performance level:",
        overall.get("level_label"),
    )
    print(
        "Strength count:",
        len(strengths),
    )
    print(
        "Weakness count:",
        len(weaknesses),
    )
    print(
        "Error case count:",
        error_count,
    )
    print(
        "Recommendation count:",
        len(recommendations),
    )
    print(
        "Needs manual review:",
        bool(
            review_status.get(
                "needs_manual_review",
                False,
            )
        ),
    )
    print()
    print(
        "JSON report:",
        report_path,
    )
    print(
        "Markdown report:",
        markdown_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run capability diagnostic report generation."
        )
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_FILE,
        help="Evaluation summary JSON file.",
    )

    parser.add_argument(
        "--errors",
        type=Path,
        default=DEFAULT_ERROR_FILE,
        help="Evaluation error cases JSONL file.",
    )

    parser.add_argument(
        "--model-key",
        default=None,
        help=(
            "Model key used in output filenames. "
            "If omitted, infer it from summary.json."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated reports.",
    )

    parser.add_argument(
        "--min-samples",
        type=int,
        default=3,
        help=(
            "Minimum sample count required before "
            "assigning strong/moderate/weak labels."
        ),
    )

    parser.add_argument(
        "--strong-threshold",
        type=float,
        default=0.75,
        help="Accuracy threshold for strong performance.",
    )

    parser.add_argument(
        "--moderate-threshold",
        type=float,
        default=0.50,
        help="Accuracy threshold for moderate performance.",
    )

    parser.add_argument(
        "--max-error-cases",
        type=int,
        default=5,
        help="Maximum representative error cases.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing report files.",
    )

    args = parser.parse_args()

    summary_path = args.summary.resolve()
    error_path = args.errors.resolve()
    output_dir = args.output_dir.resolve()

    validate_file(
        REPORT_BUILDER,
        "Report builder script",
    )
    validate_file(
        summary_path,
        "Evaluation summary",
    )
    validate_file(
        error_path,
        "Error cases file",
    )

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

    summary = read_json(summary_path)

    model_key = infer_model_key(
        summary=summary,
        fallback=args.model_key,
    )

    json_output, markdown_output = (
        build_output_paths(
            output_dir=output_dir,
            model_key=model_key,
        )
    )

    if not args.overwrite:
        existing_files = [
            path
            for path in [
                json_output,
                markdown_output,
            ]
            if path.exists()
        ]

        if existing_files:
            existing_text = "\n".join(
                str(path)
                for path in existing_files
            )

            raise FileExistsError(
                "Report output already exists. "
                "Use --overwrite to replace it:\n"
                f"{existing_text}"
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        sys.executable,
        str(REPORT_BUILDER),
        "--summary",
        str(summary_path),
        "--errors",
        str(error_path),
        "--json-output",
        str(json_output),
        "--markdown-output",
        str(markdown_output),
        "--min-samples",
        str(args.min_samples),
        "--strong-threshold",
        str(args.strong_threshold),
        "--moderate-threshold",
        str(args.moderate_threshold),
        "--max-error-cases",
        str(args.max_error_cases),
    ]

    run_command(
        command,
        "Step 1/2: Building diagnostic report",
    )

    validate_file(
        json_output,
        "Generated JSON report",
    )
    validate_file(
        markdown_output,
        "Generated Markdown report",
    )

    error_count = count_jsonl_rows(
        error_path
    )

    print()
    print("=" * 80)
    print("Step 2/2: Validating generated reports")
    print("=" * 80)
    print(
        "JSON report exists:",
        json_output.exists(),
    )
    print(
        "Markdown report exists:",
        markdown_output.exists(),
    )
    print(
        "Error cases:",
        error_count,
    )

    print_final_summary(
        report_path=json_output,
        markdown_path=markdown_output,
        error_count=error_count,
    )


if __name__ == "__main__":
    main()