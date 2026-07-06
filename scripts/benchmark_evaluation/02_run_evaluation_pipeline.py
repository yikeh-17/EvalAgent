#!/usr/bin/env python3
"""
Run the complete benchmark model-evaluation pipeline.

Pipeline:
    1. Run the target model on a customized benchmark.
    2. Merge benchmark references with model predictions.
    3. Apply automatic judging.
    4. Apply LLM judging to unresolved samples.
    5. Summarize evaluation results.
    6. Report whether manual review is required.

Example:
    python scripts/benchmark_evaluation/02_run_evaluation_pipeline.py \
        --benchmark data/benchmark/benchmark_n50.jsonl \
        --config configs/model_evaluation/qwen_models.json \
        --common-config configs/model_evaluation/common.json \
        --model-key qwen_vl_plus \
        --overwrite

Smoke test:
    python scripts/benchmark_evaluation/02_run_evaluation_pipeline.py \
        --benchmark data/benchmark/benchmark_n50.jsonl \
        --config configs/model_evaluation/qwen_models.json \
        --common-config configs/model_evaluation/common.json \
        --model-key qwen_vl_plus \
        --limit 5 \
        --overwrite
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_RUNNER = (
    PROJECT_ROOT
    / "scripts/model_evaluation/run_pilot_model.py"
)

BUILD_JUDGING_INPUT_SCRIPT = (
    PROJECT_ROOT
    / "scripts/judging/01_build_judging_input.py"
)

AUTO_JUDGE_SCRIPT = (
    PROJECT_ROOT
    / "scripts/judging/02_auto_judge.py"
)

LLM_JUDGE_SCRIPT = (
    PROJECT_ROOT
    / "scripts/judging/03_llm_judge.py"
)

SUMMARIZE_SCRIPT = (
    PROJECT_ROOT
    / "scripts/benchmark_evaluation/01_summarize_results.py"
)

DEFAULT_BENCHMARK = (
    PROJECT_ROOT
    / "data/benchmark/benchmark_n50.jsonl"
)

DEFAULT_COMMON_CONFIG = (
    PROJECT_ROOT
    / "configs/model_evaluation/common.json"
)

DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data/benchmark_evaluation/runs"
)


def run_command(
    command: list[str],
    step_name: str,
) -> None:
    """Run one pipeline command and stop immediately if it fails."""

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


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    value = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise ValueError(
            f"Expected a JSON object in: {path}"
        )

    return value


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0

    with path.open("r", encoding="utf-8") as file:
        return sum(
            1
            for line in file
            if line.strip()
        )


def validate_required_file(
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


def build_output_paths(
    output_root: Path,
    model_key: str,
) -> dict[str, Path]:
    """
    Keep every model run in its own directory.

    This prevents 01_build_judging_input.py from reading prediction
    files belonging to other models.
    """

    run_dir = output_root / model_key

    prediction_dir = run_dir / "predictions"
    judging_dir = run_dir / "judging"
    results_dir = run_dir / "results"

    return {
        "run_dir": run_dir,
        "prediction_dir": prediction_dir,
        "judging_dir": judging_dir,
        "results_dir": results_dir,
        "prediction": (
            prediction_dir
            / f"{model_key}_predictions.jsonl"
        ),
        "judging_input": (
            judging_dir
            / f"{model_key}_judging_input.jsonl"
        ),
        "auto_judged": (
            judging_dir
            / f"{model_key}_auto_judged.jsonl"
        ),
        "llm_judged": (
            judging_dir
            / f"{model_key}_llm_judged.jsonl"
        ),
        "summary": (
            results_dir
            / f"{model_key}_summary.json"
        ),
        "error_cases": (
            results_dir
            / f"{model_key}_error_cases.jsonl"
        ),
        "invalid_cases": (
            results_dir
            / f"{model_key}_invalid_cases.jsonl"
        ),
    }


def prepare_directories(
    paths: dict[str, Path],
) -> None:
    for key in [
        "prediction_dir",
        "judging_dir",
        "results_dir",
    ]:
        paths[key].mkdir(
            parents=True,
            exist_ok=True,
        )


def remove_old_prediction_files(
    prediction_dir: Path,
    keep_path: Path,
) -> None:
    """
    The judging-input builder reads every prediction JSONL file in
    the supplied directory. Remove stale files to avoid accidental
    multi-model merging.
    """

    for path in prediction_dir.glob("*.jsonl"):
        if path.resolve() == keep_path.resolve():
            continue

        path.unlink()


def print_final_result(
    summary_path: Path,
    paths: dict[str, Path],
) -> None:
    summary = read_json(summary_path)

    overall = summary.get("overall", {})
    review_status = summary.get(
        "review_status",
        {},
    )

    needs_manual_review = bool(
        review_status.get(
            "needs_manual_review",
            False,
        )
    )

    print()
    print("=" * 80)
    print("Benchmark evaluation pipeline completed")
    print("=" * 80)
    print("Total:", overall.get("total"))
    print("Valid:", overall.get("valid"))
    print("Invalid:", overall.get("invalid"))
    print("Correct:", overall.get("correct"))
    print("Incorrect:", overall.get("incorrect"))
    print("Unresolved:", overall.get("unresolved"))
    print("Accuracy:", overall.get("accuracy"))
    print(
        "Needs manual review:",
        needs_manual_review,
    )
    print()
    print("Prediction:", paths["prediction"])
    print("Final judged:", paths["llm_judged"])
    print("Summary:", paths["summary"])
    print("Error cases:", paths["error_cases"])
    print(
        "Invalid cases:",
        paths["invalid_cases"],
    )

    if needs_manual_review:
        print()
        print(
            "Warning: this run contains cases that require "
            "manual review."
        )
        print(
            "Review status:",
            json.dumps(
                review_status,
                ensure_ascii=False,
            ),
        )
    else:
        print()
        print(
            "No judging exception was detected. "
            "The result can proceed to report generation."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run model inference, automatic judging, "
            "LLM judging, and result summarization."
        )
    )

    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK,
        help="Customized benchmark JSONL file.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Model configuration JSON file.",
    )

    parser.add_argument(
        "--common-config",
        type=Path,
        default=DEFAULT_COMMON_CONFIG,
        help="Common model-evaluation configuration.",
    )

    parser.add_argument(
        "--model-key",
        required=True,
        help="Target model key defined in the config file.",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Root directory for model-specific evaluation runs."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Only evaluate the first N samples. "
            "Use this for smoke testing."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite previous prediction and judging outputs.",
    )

    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Reuse an existing prediction file.",
    )

    parser.add_argument(
        "--skip-llm-judge",
        action="store_true",
        help=(
            "Skip LLM judging and summarize the automatic "
            "judging result instead."
        ),
    )

    args = parser.parse_args()

    benchmark = args.benchmark.resolve()
    model_config = args.config.resolve()
    common_config = args.common_config.resolve()
    output_root = args.output_root.resolve()

    validate_required_file(
        benchmark,
        "Benchmark file",
    )
    validate_required_file(
        model_config,
        "Model config file",
    )
    validate_required_file(
        common_config,
        "Common config file",
    )

    for script_path, description in [
        (MODEL_RUNNER, "Model runner"),
        (
            BUILD_JUDGING_INPUT_SCRIPT,
            "Judging-input builder",
        ),
        (AUTO_JUDGE_SCRIPT, "Automatic judge"),
        (LLM_JUDGE_SCRIPT, "LLM judge"),
        (SUMMARIZE_SCRIPT, "Summary script"),
    ]:
        validate_required_file(
            script_path,
            description,
        )

    if args.limit is not None and args.limit <= 0:
        raise ValueError(
            "--limit must be greater than 0."
        )

    if (
        not args.skip_llm_judge
        and not os.getenv("DASHSCOPE_API_KEY")
    ):
        raise RuntimeError(
            "DASHSCOPE_API_KEY is not set. "
            "It is required for LLM judging."
        )

    paths = build_output_paths(
        output_root=output_root,
        model_key=args.model_key,
    )

    prepare_directories(paths)

    if args.overwrite:
        remove_old_prediction_files(
            prediction_dir=paths["prediction_dir"],
            keep_path=paths["prediction"],
        )

    python_executable = sys.executable

    # Step 1: target model inference
    if not args.skip_inference:
        model_command = [
            python_executable,
            str(MODEL_RUNNER),
            "--config",
            str(model_config),
            "--common-config",
            str(common_config),
            "--model-key",
            args.model_key,
            "--input",
            str(benchmark),
            "--output",
            str(paths["prediction"]),
        ]

        if args.limit is not None:
            model_command.extend(
                [
                    "--limit",
                    str(args.limit),
                ]
            )

        if args.overwrite:
            model_command.append("--overwrite")

        run_command(
            model_command,
            "Step 1/5: Running target model",
        )
    else:
        validate_required_file(
            paths["prediction"],
            "Existing prediction file",
        )

        print()
        print(
            "Skipping model inference and reusing:",
            paths["prediction"],
        )

    prediction_count = count_jsonl_rows(
        paths["prediction"]
    )

    if prediction_count == 0:
        raise RuntimeError(
            "The prediction file contains no records: "
            f"{paths['prediction']}"
        )

    # Step 2: build judging input
    run_command(
        [
            python_executable,
            str(BUILD_JUDGING_INPUT_SCRIPT),
            "--pilot-file",
            str(benchmark),
            "--prediction-dir",
            str(paths["prediction_dir"]),
            "--output",
            str(paths["judging_input"]),
        ],
        "Step 2/5: Building judging input",
    )

    # Step 3: automatic judging
    run_command(
        [
            python_executable,
            str(AUTO_JUDGE_SCRIPT),
            "--input",
            str(paths["judging_input"]),
            "--output",
            str(paths["auto_judged"]),
        ],
        "Step 3/5: Running automatic judge",
    )

    # Step 4: LLM judging
    if args.skip_llm_judge:
        summary_input = paths["auto_judged"]

        print()
        print(
            "Skipping LLM judging. Summary will use:",
            summary_input,
        )
    else:
        llm_command = [
            python_executable,
            str(LLM_JUDGE_SCRIPT),
            "--input",
            str(paths["auto_judged"]),
            "--output",
            str(paths["llm_judged"]),
        ]

        if args.overwrite:
            llm_command.append("--overwrite")

        run_command(
            llm_command,
            "Step 4/5: Running LLM judge",
        )

        summary_input = paths["llm_judged"]

    # Step 5: result summary
    run_command(
        [
            python_executable,
            str(SUMMARIZE_SCRIPT),
            "--input",
            str(summary_input),
            "--output",
            str(paths["summary"]),
            "--error-output",
            str(paths["error_cases"]),
            "--invalid-output",
            str(paths["invalid_cases"]),
        ],
        "Step 5/5: Summarizing evaluation results",
    )

    print_final_result(
        summary_path=paths["summary"],
        paths=paths,
    )


if __name__ == "__main__":
    main()