#!/usr/bin/env python3
"""
Unified EvalAgent pipeline entrypoint.

Current version:
- parse command-line arguments
- create an isolated run directory
- create standard subdirectories
- write manifest.json
- write config_snapshot.json
- run requirement parsing
- build retrieval query
- build custom benchmark
- normalize benchmark metadata labels
- optionally run model evaluation
- support prediction-only evaluation
- generate diagnostic reports after model evaluation
- write quality_status.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "evaluation_runs"
DEFAULT_RERANKED_INPUT = PROJECT_ROOT / "data" / "reranking" / "diversity_reranked.jsonl"
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "configs" / "model_evaluation" / "qwen_models.json"
DEFAULT_COMMON_CONFIG = PROJECT_ROOT / "configs" / "model_evaluation" / "common.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the EvalAgent end-to-end evaluation pipeline.")
    parser.add_argument("--run-id", required=True, help="Unique ID for this pipeline run.")
    parser.add_argument("--requirement", required=True, help="Natural-language evaluation requirement.")
    parser.add_argument("--model-key", default="qwen_vl_plus", help="Model key defined in the model evaluation config.")
    parser.add_argument("--benchmark-size", type=int, default=20, help="Number of benchmark samples for this run.")
    parser.add_argument("--reranked-input", default=str(DEFAULT_RERANKED_INPUT), help="Diversity-reranked candidate JSONL used to build the benchmark.")
    parser.add_argument("--model-config", default=str(DEFAULT_MODEL_CONFIG), help="Model evaluation config JSON.")
    parser.add_argument("--common-config", default=str(DEFAULT_COMMON_CONFIG), help="Common model evaluation config JSON.")
    parser.add_argument("--run-model-evaluation", action="store_true", help="Run target model inference, judging, and result summarization.")
    parser.add_argument("--eval-limit", type=int, default=None, help="Limit model evaluation to the first N benchmark samples for smoke testing.")
    parser.add_argument("--skip-inference", action="store_true", help="Pass through to benchmark evaluation: reuse an existing prediction file.")
    parser.add_argument("--skip-llm-judge", action="store_true", help="Pass through to benchmark evaluation: summarize auto-judged output only.")
    parser.add_argument("--prediction-file", default=None, help="Existing prediction JSONL file for prediction-only evaluation mode.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Root directory for pipeline runs.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing run directory.")
    return parser.parse_args()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def create_run_directory(output_root: Path, run_id: str, overwrite: bool) -> Path:
    run_dir = output_root / run_id
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Run directory already exists: {run_dir}\nUse --overwrite if you want to replace it.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ["requirement", "benchmark", "predictions", "judging", "results", "reports", "logs", "model_evaluation"]:
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    return run_dir


def build_manifest(run_id: str, requirement: str, model_key: str, benchmark_size: int, run_dir: Path) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "run_dir": str(run_dir),
        "requirement": requirement,
        "model_key": model_key,
        "benchmark_size": benchmark_size,
        "status": "initialized",
        "steps": [],
    }


def update_manifest_step(
    manifest_path: Path,
    step_name: str,
    status: str,
    output: Path | None = None,
    log: Path | None = None,
    error: str | None = None,
) -> None:
    manifest = read_json(manifest_path)
    step: dict[str, Any] = {"name": step_name, "status": status, "finished_at": datetime.now().isoformat(timespec="seconds")}
    if output is not None:
        step["output"] = str(output)
    if log is not None:
        step["log"] = str(log)
    if error is not None:
        step["error"] = error
    manifest["steps"].append(step)
    if status == "success":
        manifest["status"] = step_name
    elif status == "skipped":
        manifest["status"] = f"{step_name}_skipped"
    else:
        manifest["status"] = "failed"
    write_json(manifest_path, manifest)


def run_command(command: list[str], step_name: str, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    log_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"{step_name} failed with exit code {result.returncode}. See log: {log_path}")


def sha256_file(path: Path) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(args: list[str]) -> str | None:
    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def write_config_snapshot(
    args: argparse.Namespace,
    run_dir: Path,
    reranked_input: Path,
    model_config: Path,
    common_config: Path,
    prediction_file: Path | None,
    manifest_path: Path,
) -> Path:
    snapshot_path = run_dir / "config_snapshot.json"
    input_files = {
        "reranked_input": str(reranked_input),
        "model_config": str(model_config),
        "common_config": str(common_config),
    }
    if prediction_file is not None:
        input_files["prediction_file"] = str(prediction_file)

    snapshot = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python_executable": sys.executable,
        "project_root": str(PROJECT_ROOT),
        "args": vars(args),
        "git": {
            "commit": git_output(["rev-parse", "HEAD"]),
            "branch": git_output(["rev-parse", "--abbrev-ref", "HEAD"]),
            "status_short": git_output(["status", "--short"]),
        },
        "input_files": input_files,
        "input_sha256": {
            key: sha256_file(Path(value))
            for key, value in input_files.items()
        },
    }
    write_json(snapshot_path, snapshot)
    update_manifest_step(manifest_path, "write_config_snapshot", "success", output=snapshot_path)
    return snapshot_path


def run_parse_requirement(requirement: str, run_dir: Path, manifest_path: Path) -> Path:
    step_name = "parse_requirement"
    output_path = run_dir / "requirement" / "parsed_requirement.json"
    log_path = run_dir / "logs" / "01_parse_requirement.log"
    try:
        run_command([sys.executable, str(PROJECT_ROOT / "scripts/evalagent/01_parse_requirement.py"), "--requirement", requirement, "--output", str(output_path)], step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=output_path, log=log_path)
    return output_path


def run_build_retrieval_query(parsed_requirement_path: Path, run_dir: Path, manifest_path: Path) -> Path:
    step_name = "build_retrieval_query"
    output_path = run_dir / "requirement" / "retrieval_query.json"
    log_path = run_dir / "logs" / "02_build_retrieval_query.log"
    try:
        run_command([sys.executable, str(PROJECT_ROOT / "scripts/evalagent/02_build_retrieval_query.py"), "--input", str(parsed_requirement_path), "--output", str(output_path)], step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=output_path, log=log_path)
    return output_path


def run_build_custom_benchmark(retrieval_query_path: Path, benchmark_size: int, reranked_input: Path, run_dir: Path, manifest_path: Path) -> Path:
    step_name = "build_custom_benchmark"
    output_path = run_dir / "benchmark" / f"benchmark_n{benchmark_size}.jsonl"
    log_path = run_dir / "logs" / "03_build_custom_benchmark.log"
    try:
        run_command([
            sys.executable,
            str(PROJECT_ROOT / "scripts/reranking/08_build_custom_benchmark.py"),
            "--input", str(reranked_input),
            "--query-file", str(retrieval_query_path),
            "--budget", str(benchmark_size),
            "--output", str(output_path),
        ], step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=output_path, log=log_path)
    return output_path


LABEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "QCalEval": {
        "domain": "quantum_physics",
        "task_type": "scientific_reasoning",
        "difficulty": "medium",
        "ability": ["scientific_reasoning", "plot_understanding", "experiment_diagnosis"],
    },
    "MathVista": {
        "domain": "mathematics",
        "task_type": "visual_math_reasoning",
        "difficulty": "medium",
        "ability": ["visual_reasoning", "mathematical_reasoning", "diagram_understanding"],
    },
    "ChartQA": {
        "domain": "chart_reasoning",
        "task_type": "chart_question_answering",
        "difficulty": "medium",
        "ability": ["chart_understanding", "visual_question_answering", "data_extraction"],
    },
    "PlotQA": {
        "domain": "chart_reasoning",
        "task_type": "plot_question_answering",
        "difficulty": "medium",
        "ability": ["plot_understanding", "data_extraction", "numerical_reasoning"],
    },
    "ScienceQA": {
        "domain": "science_education",
        "task_type": "science_visual_qa",
        "difficulty": "medium",
        "ability": ["science_knowledge", "visual_reasoning", "question_answering"],
    },
}


def is_unknown_scalar(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip().lower()
    return text in {"", "unknown", "none", "null", "nan"}


def is_unknown_ability(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, list):
        clean = [str(item).strip().lower() for item in value if str(item).strip()]
        return not clean or clean == ["unknown"]
    return is_unknown_scalar(value)


def count_unknown_metadata(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "domain_unknown": sum(1 for row in rows if is_unknown_scalar(row.get("domain"))),
        "task_type_unknown": sum(1 for row in rows if is_unknown_scalar(row.get("task_type"))),
        "difficulty_unknown": sum(1 for row in rows if is_unknown_scalar(row.get("difficulty"))),
        "ability_unknown": sum(1 for row in rows if is_unknown_ability(row.get("ability"))),
    }


def normalize_benchmark_metadata(benchmark_path: Path, run_dir: Path, manifest_path: Path) -> Path:
    step_name = "normalize_benchmark_metadata"
    audit_path = run_dir / "benchmark" / "metadata_audit.json"
    rows: list[dict[str, Any]] = []

    with benchmark_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                update_manifest_step(manifest_path, step_name, "failed", error=f"Invalid JSON at line {line_number}: {error}")
                raise

    before = count_unknown_metadata(rows)
    changed_rows = 0

    for row in rows:
        dataset_name = str(row.get("dataset_name", "")).strip()
        defaults = LABEL_DEFAULTS.get(dataset_name, {})
        changed = False

        for field in ["domain", "task_type", "difficulty"]:
            if is_unknown_scalar(row.get(field)) and field in defaults:
                row[field] = defaults[field]
                changed = True

        if is_unknown_ability(row.get("ability")) and "ability" in defaults:
            row["ability"] = list(defaults["ability"])
            changed = True

        if changed:
            row["metadata_normalized"] = True
            changed_rows += 1

    after = count_unknown_metadata(rows)

    with benchmark_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    audit = {
        "benchmark": str(benchmark_path),
        "total_rows": len(rows),
        "changed_rows": changed_rows,
        "unknown_before": before,
        "unknown_after": after,
    }
    write_json(audit_path, audit)
    update_manifest_step(manifest_path, step_name, "success", output=audit_path)
    return audit_path


def build_limited_benchmark(benchmark_path: Path, eval_limit: int | None, run_dir: Path) -> Path:
    if eval_limit is None:
        return benchmark_path
    limited_path = run_dir / "benchmark" / f"benchmark_eval_n{eval_limit}.jsonl"
    selected_lines: list[str] = []
    with benchmark_path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                selected_lines.append(line)
            if len(selected_lines) >= eval_limit:
                break
    if len(selected_lines) < eval_limit:
        raise ValueError(f"Requested --eval-limit {eval_limit}, but benchmark only has {len(selected_lines)} non-empty rows: {benchmark_path}")
    limited_path.write_text("".join(selected_lines), encoding="utf-8")
    return limited_path


def run_model_evaluation(
    benchmark_path: Path,
    model_key: str,
    model_config: Path,
    common_config: Path,
    eval_limit: int | None,
    skip_inference: bool,
    skip_llm_judge: bool,
    prediction_file: Path | None,
    run_dir: Path,
    manifest_path: Path,
    overwrite: bool,
) -> Path:
    step_name = "model_evaluation"
    output_root = run_dir / "model_evaluation"
    log_path = run_dir / "logs" / "04_model_evaluation.log"
    summary_path = output_root / model_key / "results" / f"{model_key}_summary.json"
    prediction_target = output_root / model_key / "predictions" / f"{model_key}_predictions.jsonl"
    evaluation_benchmark_path = build_limited_benchmark(benchmark_path, eval_limit, run_dir)

    if prediction_file is not None:
        prediction_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prediction_file, prediction_target)
        skip_inference = True
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/benchmark_evaluation/02_run_evaluation_pipeline.py"),
        "--benchmark", str(evaluation_benchmark_path),
        "--config", str(model_config),
        "--common-config", str(common_config),
        "--model-key", model_key,
        "--output-root", str(output_root),
    ]
    if skip_inference:
        command.append("--skip-inference")
    if skip_llm_judge:
        command.append("--skip-llm-judge")
    if overwrite:
        command.append("--overwrite")
    try:
        run_command(command, step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=summary_path, log=log_path)
    return summary_path


def run_reporting(summary_path: Path, error_cases_path: Path, model_key: str, run_dir: Path, manifest_path: Path, overwrite: bool) -> Path:
    step_name = "reporting"
    output_dir = run_dir / "reports"
    log_path = run_dir / "logs" / "05_reporting.log"
    markdown_path = output_dir / f"{model_key}_diagnostic_report.md"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/reporting/02_run_reporting_pipeline.py"),
        "--summary", str(summary_path),
        "--errors", str(error_cases_path),
        "--model-key", model_key,
        "--output-dir", str(output_dir),
    ]
    if overwrite:
        command.append("--overwrite")
    try:
        run_command(command, step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=markdown_path, log=log_path)
    return markdown_path


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def run_quality_gate(
    evaluation_benchmark_path: Path,
    prediction_path: Path,
    judged_path: Path,
    summary_path: Path,
    report_markdown_path: Path,
    model_key: str,
    run_dir: Path,
    manifest_path: Path,
) -> Path:
    step_name = "quality_gate"
    quality_path = run_dir / "quality_status.json"
    report_json_path = run_dir / "reports" / f"{model_key}_diagnostic_report.json"

    summary = read_json(summary_path)
    overall = summary.get("overall", {})
    review_status = summary.get("review_status", {})
    unknown_metadata_counts = summary.get("unknown_metadata_counts", {})

    expected_count = count_jsonl_rows(evaluation_benchmark_path)
    prediction_count = count_jsonl_rows(prediction_path)
    judged_count = count_jsonl_rows(judged_path)

    checks: dict[str, dict[str, Any]] = {}

    def add_check(name: str, passed: bool, message: str) -> None:
        checks[name] = {
            "status": "PASS" if passed else "FAIL",
            "message": message,
        }

    add_check(
        "prediction_count_match",
        prediction_count == expected_count,
        f"predictions={prediction_count}, expected={expected_count}",
    )
    add_check(
        "judged_count_match",
        judged_count == expected_count,
        f"judged={judged_count}, expected={expected_count}",
    )
    add_check(
        "summary_total_match",
        int(overall.get("total", -1)) == expected_count,
        f"summary.total={overall.get('total')}, expected={expected_count}",
    )
    add_check(
        "invalid_zero",
        int(review_status.get("invalid_count", 0)) == 0,
        f"invalid_count={review_status.get('invalid_count', 0)}",
    )
    add_check(
        "pending_zero",
        int(review_status.get("pending_count", 0)) == 0,
        f"pending_count={review_status.get('pending_count', 0)}",
    )
    add_check(
        "unresolved_zero",
        int(review_status.get("unresolved_count", 0)) == 0,
        f"unresolved_count={review_status.get('unresolved_count', 0)}",
    )
    add_check(
        "report_json_exists",
        report_json_path.is_file(),
        str(report_json_path),
    )
    add_check(
        "report_markdown_exists",
        report_markdown_path.is_file(),
        str(report_markdown_path),
    )

    hard_fail = any(check["status"] == "FAIL" for check in checks.values())
    warn_reasons: list[str] = []

    low_confidence_count = int(review_status.get("low_confidence_count", 0))
    if low_confidence_count > 0:
        warn_reasons.append(f"low_confidence_count={low_confidence_count}")

    unknown_total = 0
    if isinstance(unknown_metadata_counts, dict):
        unknown_total = sum(int(value or 0) for value in unknown_metadata_counts.values())
    if unknown_total > 0:
        warn_reasons.append(f"unknown_metadata_total={unknown_total}")

    if hard_fail:
        quality_status = "FAIL"
    elif warn_reasons:
        quality_status = "WARN"
    else:
        quality_status = "PASS"

    quality = {
        "quality_status": quality_status,
        "model_key": model_key,
        "evaluation_benchmark": str(evaluation_benchmark_path),
        "expected_count": expected_count,
        "prediction_count": prediction_count,
        "judged_count": judged_count,
        "summary_file": str(summary_path),
        "report_json": str(report_json_path),
        "report_markdown": str(report_markdown_path),
        "checks": checks,
        "warnings": warn_reasons,
    }

    write_json(quality_path, quality)
    update_manifest_step(manifest_path, step_name, "success", output=quality_path)
    return quality_path


def main() -> None:
    args = parse_args()
    run_id = args.run_id.strip()
    requirement = args.requirement.strip()
    if not run_id:
        raise ValueError("--run-id cannot be empty.")
    if not requirement:
        raise ValueError("--requirement cannot be empty.")
    if args.benchmark_size <= 0:
        raise ValueError("--benchmark-size must be greater than 0.")
    if args.eval_limit is not None and args.eval_limit <= 0:
        raise ValueError("--eval-limit must be greater than 0.")

    output_root = resolve_project_path(args.output_root)
    reranked_input = resolve_project_path(args.reranked_input)
    model_config = resolve_project_path(args.model_config)
    common_config = resolve_project_path(args.common_config)
    prediction_file = resolve_project_path(args.prediction_file) if args.prediction_file else None
    run_evaluation = args.run_model_evaluation or prediction_file is not None
    if not reranked_input.is_file():
        raise FileNotFoundError(f"Reranked input file does not exist: {reranked_input}")
    if run_evaluation:
        if not model_config.is_file():
            raise FileNotFoundError(f"Model config does not exist: {model_config}")
        if not common_config.is_file():
            raise FileNotFoundError(f"Common config does not exist: {common_config}")
        if prediction_file is not None and not prediction_file.is_file():
            raise FileNotFoundError(f"Prediction file does not exist: {prediction_file}")

    run_dir = create_run_directory(output_root, run_id, args.overwrite)
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, build_manifest(run_id, requirement, args.model_key, args.benchmark_size, run_dir))
    config_snapshot_path = write_config_snapshot(
        args=args,
        run_dir=run_dir,
        reranked_input=reranked_input,
        model_config=model_config,
        common_config=common_config,
        prediction_file=prediction_file,
        manifest_path=manifest_path,
    )
    parsed_requirement_path = run_parse_requirement(requirement, run_dir, manifest_path)
    retrieval_query_path = run_build_retrieval_query(parsed_requirement_path, run_dir, manifest_path)
    benchmark_path = run_build_custom_benchmark(retrieval_query_path, args.benchmark_size, reranked_input, run_dir, manifest_path)
    metadata_audit_path = normalize_benchmark_metadata(benchmark_path, run_dir, manifest_path)

    summary_path: Path | None = None
    report_path: Path | None = None
    quality_path: Path | None = None
    if run_evaluation:
        summary_path = run_model_evaluation(
            benchmark_path,
            args.model_key,
            model_config,
            common_config,
            args.eval_limit,
            args.skip_inference,
            args.skip_llm_judge,
            prediction_file,
            run_dir,
            manifest_path,
            args.overwrite,
        )
        model_eval_dir = run_dir / "model_evaluation" / args.model_key
        error_cases_path = model_eval_dir / "results" / f"{args.model_key}_error_cases.jsonl"
        report_path = run_reporting(summary_path, error_cases_path, args.model_key, run_dir, manifest_path, args.overwrite)
        evaluation_benchmark_path = (
            run_dir / "benchmark" / f"benchmark_eval_n{args.eval_limit}.jsonl"
            if args.eval_limit is not None
            else benchmark_path
        )
        judged_path = (
            model_eval_dir / "judging" / f"{args.model_key}_auto_judged.jsonl"
            if args.skip_llm_judge
            else model_eval_dir / "judging" / f"{args.model_key}_llm_judged.jsonl"
        )
        prediction_path = model_eval_dir / "predictions" / f"{args.model_key}_predictions.jsonl"
        quality_path = run_quality_gate(
            evaluation_benchmark_path=evaluation_benchmark_path,
            prediction_path=prediction_path,
            judged_path=judged_path,
            summary_path=summary_path,
            report_markdown_path=report_path,
            model_key=args.model_key,
            run_dir=run_dir,
            manifest_path=manifest_path,
        )
    else:
        update_manifest_step(manifest_path, "model_evaluation", "skipped")
        update_manifest_step(manifest_path, "reporting", "skipped")
        update_manifest_step(manifest_path, "quality_gate", "skipped")

    print("=" * 80)
    print("EvalAgent pipeline initialized")
    print("=" * 80)
    print(f"Run ID:             {run_id}")
    print(f"Run directory:      {run_dir}")
    print(f"Manifest:           {manifest_path}")
    print(f"Config snapshot:    {config_snapshot_path}")
    print(f"Parsed requirement: {parsed_requirement_path}")
    print(f"Retrieval query:    {retrieval_query_path}")
    print(f"Benchmark:          {benchmark_path}")
    print(f"Metadata audit:     {metadata_audit_path}")
    if summary_path is not None:
        print(f"Evaluation summary: {summary_path}")
    else:
        print("Model evaluation:   skipped")
    if report_path is not None:
        print(f"Diagnostic report:  {report_path}")
    else:
        print("Reporting:          skipped")
    if quality_path is not None:
        print(f"Quality status:     {quality_path}")
    else:
        print("Quality gate:       skipped")
    print("=" * 80)


if __name__ == "__main__":
    main()
