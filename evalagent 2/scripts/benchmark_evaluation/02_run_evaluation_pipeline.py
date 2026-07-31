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
import subprocess
import sys
import time
from datetime import datetime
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

DEFAULT_RUNTIME_METRICS_FILE = (
    "runtime_metrics.json"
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
        "auto_judge_audit": (
            judging_dir
            / f"{model_key}_auto_judge_audit.json"
        ),
        "llm_judged": (
            judging_dir
            / f"{model_key}_llm_judged.jsonl"
        ),
        "llm_judge_cache_stats": (
            judging_dir
            / f"{model_key}_llm_judge_cache_stats.json"
        ),
        "prediction_cache_stats": (
            prediction_dir
            / f"{model_key}_prediction_cache_stats.json"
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


def build_limited_benchmark(
    benchmark: Path,
    limit: int | None,
    run_dir: Path,
) -> Path:
    if limit is None:
        return benchmark
    limited_path = run_dir / f"benchmark_eval_n{limit}.jsonl"
    selected_lines: list[str] = []
    with benchmark.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                selected_lines.append(line)
            if len(selected_lines) >= limit:
                break
    if len(selected_lines) < limit:
        raise ValueError(
            f"Requested --limit {limit}, but benchmark only has "
            f"{len(selected_lines)} non-empty rows: {benchmark}"
        )
    limited_path.write_text("".join(selected_lines), encoding="utf-8")
    return limited_path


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


def write_runtime_metrics(
    path: Path,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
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
        "--prediction-workers",
        type=int,
        default=1,
        help=(
            "Number of concurrent workers for model prediction. "
            "Use 1 for the legacy serial behavior."
        ),
    )

    parser.add_argument(
        "--judge-workers",
        type=int,
        default=1,
        help=(
            "Number of concurrent workers for LLM judging "
            "cache-miss rows. Use 1 for the legacy serial behavior."
        ),
    )

    parser.add_argument(
        "--prediction-cache-dir",
        type=Path,
        default=None,
        help=(
            "Directory for cross-run prediction cache. "
            "Defaults to common_config.prediction_cache_dir."
        ),
    )

    parser.add_argument(
        "--disable-prediction-cache",
        action="store_true",
        help=(
            "Disable cross-run prediction cache. Use this for "
            "fresh repeated stability tests."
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

    if args.prediction_workers <= 0:
        raise ValueError(
            "--prediction-workers must be greater than 0."
        )

    if args.judge_workers <= 0:
        raise ValueError(
            "--judge-workers must be greater than 0."
        )

    paths = build_output_paths(
        output_root=output_root,
        model_key=args.model_key,
    )

    prepare_directories(paths)

    runtime_metrics_path = (
        output_root
        / args.model_key
        / DEFAULT_RUNTIME_METRICS_FILE
    )
    runtime_metrics: dict[str, Any] = {
        "run_type": "model_evaluation_pipeline",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_key": args.model_key,
        "benchmark": str(benchmark),
        "output_root": str(output_root),
        "prediction_workers": args.prediction_workers,
        "judge_workers": args.judge_workers,
        "steps": {},
        "counters": {},
    }
    pipeline_start = time.perf_counter()

    if args.overwrite:
        remove_old_prediction_files(
            prediction_dir=paths["prediction_dir"],
            keep_path=paths["prediction"],
        )

    evaluation_benchmark = build_limited_benchmark(
        benchmark=benchmark,
        limit=args.limit,
        run_dir=paths["run_dir"],
    )
    runtime_metrics["evaluation_benchmark"] = str(evaluation_benchmark)

    python_executable = sys.executable

    # Step 1: target model inference
    step_start = time.perf_counter()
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
            str(evaluation_benchmark),
            "--output",
            str(paths["prediction"]),
            "--workers",
            str(args.prediction_workers),
            "--cache-stats-output",
            str(paths["prediction_cache_stats"]),
        ]

        if args.prediction_cache_dir is not None:
            model_command.extend(
                [
                    "--prediction-cache-dir",
                    str(args.prediction_cache_dir.resolve()),
                ]
            )

        if args.disable_prediction_cache:
            model_command.append("--disable-prediction-cache")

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
    runtime_metrics["steps"]["model_prediction_seconds"] = round(
        time.perf_counter() - step_start,
        3,
    )

    prediction_count = count_jsonl_rows(
        paths["prediction"]
    )
    runtime_metrics["counters"]["prediction_count"] = prediction_count
    if paths["prediction_cache_stats"].exists():
        try:
            prediction_cache_stats = read_json(
                paths["prediction_cache_stats"]
            )
            runtime_metrics["counters"].update(
                {
                    "prediction_cache_enabled": prediction_cache_stats.get(
                        "cache_enabled"
                    ),
                    "prediction_cache_hits": prediction_cache_stats.get(
                        "cache_hits"
                    ),
                    "prediction_cache_misses": prediction_cache_stats.get(
                        "cache_misses"
                    ),
                    "prediction_cache_hit_rate": prediction_cache_stats.get(
                        "cache_hit_rate"
                    ),
                    "prediction_cache_writes": prediction_cache_stats.get(
                        "cache_writes"
                    ),
                }
            )
        except Exception:
            pass

    if prediction_count == 0:
        raise RuntimeError(
            "The prediction file contains no records: "
            f"{paths['prediction']}"
        )

    # Step 2: build judging input
    step_start = time.perf_counter()
    run_command(
        [
            python_executable,
            str(BUILD_JUDGING_INPUT_SCRIPT),
            "--pilot-file",
            str(evaluation_benchmark),
            "--prediction-dir",
            str(paths["prediction_dir"]),
            "--output",
            str(paths["judging_input"]),
        ],
        "Step 2/5: Building judging input",
    )
    runtime_metrics["steps"]["build_judging_input_seconds"] = round(
        time.perf_counter() - step_start,
        3,
    )

    # Step 3: automatic judging
    step_start = time.perf_counter()
    run_command(
        [
            python_executable,
            str(AUTO_JUDGE_SCRIPT),
            "--input",
            str(paths["judging_input"]),
            "--output",
            str(paths["auto_judged"]),
            "--audit-output",
            str(paths["auto_judge_audit"]),
        ],
        "Step 3/5: Running automatic judge",
    )
    runtime_metrics["steps"]["auto_judge_seconds"] = round(
        time.perf_counter() - step_start,
        3,
    )
    if paths["auto_judge_audit"].exists():
        try:
            auto_audit = read_json(
                paths["auto_judge_audit"]
            )
            runtime_metrics["counters"].update(
                {
                    "auto_judge_resolved_rows": auto_audit.get(
                        "auto_resolved_rows"
                    ),
                    "auto_judge_pending_rows": auto_audit.get(
                        "pending_llm_judge_rows"
                    ),
                    "auto_judge_method_counts": auto_audit.get(
                        "judge_method_counts"
                    ),
                    "auto_judge_pending_by_dataset": auto_audit.get(
                        "pending_by_dataset"
                    ),
                    "auto_judge_pending_by_task_type": auto_audit.get(
                        "pending_by_task_type"
                    ),
                }
            )
        except Exception:
            pass

    # Step 4: LLM judging
    step_start = time.perf_counter()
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
            "--cache-stats-output",
            str(paths["llm_judge_cache_stats"]),
            "--workers",
            str(args.judge_workers),
        ]

        if args.overwrite:
            llm_command.append("--overwrite")

        run_command(
            llm_command,
            "Step 4/5: Running LLM judge",
        )

        summary_input = paths["llm_judged"]
    runtime_metrics["steps"]["llm_judge_seconds"] = round(
        time.perf_counter() - step_start,
        3,
    )
    runtime_metrics["counters"]["judged_count"] = count_jsonl_rows(
        summary_input
    )
    if paths["llm_judge_cache_stats"].exists():
        try:
            cache_stats = read_json(
                paths["llm_judge_cache_stats"]
            )
            runtime_metrics["counters"].update(
                {
                    "llm_judge_cache_enabled": cache_stats.get(
                        "cache_enabled"
                    ),
                    "llm_judge_cache_hits": cache_stats.get(
                        "cache_hits"
                    ),
                    "llm_judge_cache_misses": cache_stats.get(
                        "cache_misses"
                    ),
                    "llm_judge_cache_hit_rate": cache_stats.get(
                        "cache_hit_rate"
                    ),
                    "llm_judge_fresh_calls": cache_stats.get(
                        "fresh_judge_calls"
                    ),
                }
            )
        except Exception:
            pass

    # Step 5: result summary
    step_start = time.perf_counter()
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
    runtime_metrics["steps"]["summarize_seconds"] = round(
        time.perf_counter() - step_start,
        3,
    )

    print_final_result(
        summary_path=paths["summary"],
        paths=paths,
    )

    runtime_metrics["steps"]["total_seconds"] = round(
        time.perf_counter() - pipeline_start,
        3,
    )
    runtime_metrics["finished_at"] = datetime.now().isoformat(timespec="seconds")
    try:
        summary = read_json(paths["summary"])
        overall = summary.get("overall", {})
        review_status = summary.get("review_status", {})
        runtime_metrics["counters"].update(
            {
                "summary_total": overall.get("total"),
                "summary_valid": overall.get("valid"),
                "summary_correct": overall.get("correct"),
                "summary_incorrect": overall.get("incorrect"),
                "summary_unresolved": overall.get("unresolved"),
                "review_pending_count": review_status.get("pending_count"),
            }
        )
    except Exception:
        pass

    write_runtime_metrics(runtime_metrics_path, runtime_metrics)
    print("Runtime metrics:", runtime_metrics_path)


if __name__ == "__main__":
    main()
