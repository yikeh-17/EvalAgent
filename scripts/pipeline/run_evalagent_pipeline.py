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
- dynamically retrieve Zvec candidates from the full Academic-5 index
- fuse dynamic R_i with full-2500 V_i
- diversity-rerank dynamic candidates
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
import time
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__:
    from .weight_policy import PRESETS, resolve_weights
else:
    from weight_policy import PRESETS, resolve_weights

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "evaluation_runs"
DEFAULT_RERANKED_INPUT = PROJECT_ROOT / "data" / "reranking" / "diversity_reranked.jsonl"
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "configs" / "model_evaluation" / "qwen_models.json"
DEFAULT_COMMON_CONFIG = PROJECT_ROOT / "configs" / "model_evaluation" / "common.json"
DEFAULT_VALUE_FILE = PROJECT_ROOT / "data" / "evaluation_value" / "full_2500_evaluation_value.jsonl"
DEFAULT_RUNTIME_METRICS_FILE = "runtime_metrics.json"
DEFAULT_KAG_OUTPUT_DIR = PROJECT_ROOT / "data" / "kag"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the EvalAgent end-to-end evaluation pipeline.")
    parser.add_argument("--run-id", required=True, help="Unique ID for this pipeline run.")
    parser.add_argument("--requirement", required=True, help="Natural-language evaluation requirement.")
    parser.add_argument("--model-key", default="qwen_vl_plus", help="Model key defined in the model evaluation config.")
    parser.add_argument("--benchmark-size", type=int, default=20, help="Number of benchmark samples for this run.")
    parser.add_argument("--candidate-source", choices=["precomputed", "zvec"], default="zvec", help="Candidate pool source. The demo/default path uses 'zvec' to dynamically retrieve candidates from the full Zvec index. Use 'precomputed' only for legacy debugging.")
    parser.add_argument("--candidate-k", type=int, default=None, help="Number of Zvec candidates to retrieve. Overrides --candidate-multiplier when set.")
    parser.add_argument("--candidate-multiplier", type=int, default=5, help="Default Zvec recall multiplier: candidate_k = max(benchmark_size * multiplier, candidate_k_min).")
    parser.add_argument("--candidate-k-min", type=int, default=50, help="Minimum number of Zvec candidates to retrieve when --candidate-k is not set.")
    parser.add_argument("--benchmark-selection-mode", choices=["ranked", "balanced"], default="balanced", help="Benchmark selection strategy after reranking. Use balanced for demos, ranked for strict top-N diagnosis.")
    parser.add_argument("--max-dataset-ratio", type=float, default=0.66, help="Balanced benchmark cap for one dataset's share.")
    parser.add_argument("--max-task-ratio", type=float, default=0.50, help="Balanced benchmark cap for one task type's share.")
    parser.add_argument("--reranked-input", default=str(DEFAULT_RERANKED_INPUT), help="Diversity-reranked candidate JSONL used to build the benchmark.")
    parser.add_argument("--value-file", default=str(DEFAULT_VALUE_FILE), help="Sample evaluation-value JSONL used to attach V_i to dynamic candidates.")
    parser.add_argument("--default-v-i", type=float, default=0.5, help="Default V_i for dynamic candidates that do not have a matched value row.")
    parser.add_argument("--use-kag-scoring", action="store_true", help="Use global KAG sample/model profiles to compute K_i and update candidate F_i before diversity reranking.")
    parser.add_argument("--weight-policy", choices=["auto", *PRESETS], default="fixed",
                        help="R/V/K preset. Non-fixed policies enable KAG. Auto uses the request text.")
    parser.add_argument("--kag-alpha", type=float, default=None, help="R_i weight when --use-kag-scoring is enabled.")
    parser.add_argument("--kag-beta", type=float, default=None, help="V_i weight when --use-kag-scoring is enabled.")
    parser.add_argument("--kag-gamma", type=float, default=None, help="K_i weight when --use-kag-scoring is enabled.")
    parser.add_argument("--model-config", default=str(DEFAULT_MODEL_CONFIG), help="Model evaluation config JSON.")
    parser.add_argument("--common-config", default=str(DEFAULT_COMMON_CONFIG), help="Common model evaluation config JSON.")
    parser.add_argument("--run-model-evaluation", action="store_true", help="Run target model inference, judging, and result summarization.")
    parser.add_argument("--eval-limit", type=int, default=None, help="Limit model evaluation to the first N benchmark samples for smoke testing.")
    parser.add_argument("--prediction-workers", type=int, default=1, help="Number of concurrent workers for model prediction. Use 1 for the legacy serial behavior.")
    parser.add_argument("--judge-workers", type=int, default=1, help="Number of concurrent workers for LLM judging cache-miss rows. Use 1 for the legacy serial behavior.")
    parser.add_argument("--prediction-cache-dir", default=None, help="Directory for cross-run prediction cache. Defaults to common_config.prediction_cache_dir.")
    parser.add_argument("--disable-prediction-cache", action="store_true", help="Disable cross-run prediction cache for fresh stability tests.")
    parser.add_argument("--stability-report", default=None, help="Optional prediction stability report JSON to include in the diagnostic report.")
    parser.add_argument("--skip-inference", action="store_true", help="Pass through to benchmark evaluation: reuse an existing prediction file.")
    parser.add_argument("--skip-llm-judge", action="store_true", help="Pass through to benchmark evaluation: summarize auto-judged output only.")
    parser.add_argument("--prediction-file", default=None, help="Existing prediction JSONL file for prediction-only evaluation mode.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Root directory for pipeline runs.")
    parser.add_argument("--update-global-kag-after-run", action="store_true", help="Rebuild data/kag global KAG tables after this pipeline run.")
    parser.add_argument("--kag-output-dir", default=str(DEFAULT_KAG_OUTPUT_DIR), help="Directory containing/writing global KAG tables for --use-kag-scoring and --update-global-kag-after-run.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing run directory.")
    return parser.parse_args()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_runtime_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def create_run_directory(output_root: Path, run_id: str, overwrite: bool) -> Path:
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError("Run ID must be a single directory name.")
    run_dir = output_root / run_id
    if run_dir.is_symlink():
        raise ValueError("Run directory cannot be a symbolic link.")
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Run directory already exists: {run_dir}\nUse --overwrite if you want to replace it.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ["requirement", "benchmark", "candidates", "predictions", "judging", "results", "reports", "logs", "model_evaluation"]:
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    return run_dir


def update_manifest_fields(manifest_path: Path, values: dict[str, Any]) -> None:
    manifest = read_json(manifest_path)
    manifest.update(values)
    write_json(manifest_path, manifest)


def build_manifest(
    run_id: str,
    requirement: str,
    model_key: str,
    benchmark_size: int,
    run_dir: Path,
    candidate_source: str,
    benchmark_selection_mode: str,
    value_file: Path,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "run_dir": str(run_dir),
        "requirement": requirement,
        "model_key": model_key,
        "benchmark_size": benchmark_size,
        "candidate_source": candidate_source,
        "benchmark_selection_mode": benchmark_selection_mode,
        "kag_scoring": {"enabled": False},
        "recommended_demo_flow": candidate_source == "zvec",
        "value_file": str(value_file),
        "judging_standard_support": "dataset_specific",
        "kag_lite": {
            "enabled": True,
            "trace_version": "kag_lite_recommendation_trace_v1",
            "graph_version": "kag_lite_run_graph_v1",
        },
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
    value_file: Path,
    model_config: Path,
    common_config: Path,
    prediction_file: Path | None,
    manifest_path: Path,
) -> Path:
    snapshot_path = run_dir / "config_snapshot.json"
    input_files = {
        "reranked_input": str(reranked_input),
        "value_file": str(value_file),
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


def resolve_candidate_k(args: argparse.Namespace) -> int:
    if args.candidate_k is not None:
        candidate_k = args.candidate_k
    else:
        candidate_k = max(args.benchmark_size * args.candidate_multiplier, args.candidate_k_min)
    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than 0.")
    return candidate_k


def run_retrieve_zvec_candidates(
    retrieval_query_path: Path,
    candidate_k: int,
    run_dir: Path,
    manifest_path: Path,
) -> Path:
    step_name = "retrieve_zvec_candidates"
    output_path = run_dir / "candidates" / f"zvec_candidates_k{candidate_k}.jsonl"
    summary_path = output_path.with_suffix(".summary.json")
    log_path = run_dir / "logs" / "03a_retrieve_zvec_candidates.log"
    try:
        run_command([
            sys.executable,
            str(PROJECT_ROOT / "scripts/reranking/04_retrieve_zvec_candidates.py"),
            "--query-file", str(retrieval_query_path),
            "--topk", str(candidate_k),
            "--output", str(output_path),
            "--summary", str(summary_path),
        ], step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=output_path, log=log_path)
    return output_path


def run_fuse_dynamic_candidates(
    relevance_path: Path,
    value_file: Path,
    default_v_i: float,
    run_dir: Path,
    manifest_path: Path,
) -> Path:
    step_name = "fuse_dynamic_candidates"
    output_path = run_dir / "candidates" / "fused_candidates.jsonl"
    summary_path = output_path.with_suffix(".summary.json")
    log_path = run_dir / "logs" / "03b_fuse_dynamic_candidates.log"
    try:
        run_command([
            sys.executable,
            str(PROJECT_ROOT / "scripts/reranking/06_fuse_relevance_value.py"),
            "--relevance-file", str(relevance_path),
            "--value-file", str(value_file),
            "--output", str(output_path),
            "--summary", str(summary_path),
            "--allow-missing-value",
            "--default-v-i", str(default_v_i),
        ], step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=output_path, log=log_path)
    return output_path


def run_score_candidates_with_kag(
    candidate_path: Path,
    retrieval_query_path: Path,
    model_key: str,
    kag_output_dir: Path,
    kag_alpha: float,
    kag_beta: float,
    kag_gamma: float,
    run_dir: Path,
    manifest_path: Path,
) -> Path:
    step_name = "score_candidates_with_kag"
    output_path = run_dir / "candidates" / "kag_scored_candidates.jsonl"
    summary_path = output_path.with_suffix(".summary.json")
    log_path = run_dir / "logs" / "03c_score_candidates_with_kag.log"
    try:
        run_command(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts/kag/02_score_candidates_with_kag.py"),
                "--input",
                str(candidate_path),
                "--output",
                str(output_path),
                "--summary",
                str(summary_path),
                "--kag-dir",
                str(kag_output_dir),
                "--query-file",
                str(retrieval_query_path),
                "--model-key",
                model_key,
                "--alpha",
                str(kag_alpha),
                "--beta",
                str(kag_beta),
                "--gamma",
                str(kag_gamma),
            ],
            step_name,
            log_path,
        )
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=output_path, log=log_path)
    update_manifest_fields(
        manifest_path,
        {
            "kag_scoring": {
                "enabled": True,
                "candidate_input": str(candidate_path),
                "output": str(output_path),
                "summary": str(summary_path),
                "model_key": model_key,
                "formula": f"F_i = {kag_alpha} * R_i + {kag_beta} * V_i + {kag_gamma} * K_i",
            }
        },
    )
    return output_path


def run_dynamic_diversity_rerank(
    fused_path: Path,
    run_dir: Path,
    manifest_path: Path,
) -> Path:
    step_name = "diversity_rerank_dynamic_candidates"
    output_path = run_dir / "candidates" / "diversity_reranked.jsonl"
    summary_path = output_path.with_suffix(".summary.json")
    log_path = run_dir / "logs" / "03c_diversity_rerank_dynamic_candidates.log"
    try:
        run_command([
            sys.executable,
            str(PROJECT_ROOT / "scripts/reranking/07_diversity_rerank.py"),
            "--input", str(fused_path),
            "--output", str(output_path),
            "--summary", str(summary_path),
        ], step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=output_path, log=log_path)
    return output_path


def run_build_custom_benchmark(
    retrieval_query_path: Path,
    requirement: str,
    benchmark_size: int,
    reranked_input: Path,
    selection_mode: str,
    max_dataset_ratio: float,
    max_task_ratio: float,
    run_dir: Path,
    manifest_path: Path,
) -> tuple[Path, Path, Path]:
    step_name = "build_custom_benchmark"
    output_path = run_dir / "benchmark" / f"benchmark_n{benchmark_size}.jsonl"
    recommendation_trace_path = run_dir / "recommendation_trace.jsonl"
    run_graph_path = run_dir / "run_graph.json"
    log_path = run_dir / "logs" / "03_build_custom_benchmark.log"
    try:
        run_command([
            sys.executable,
            str(PROJECT_ROOT / "scripts/reranking/08_build_custom_benchmark.py"),
            "--input", str(reranked_input),
            "--query-file", str(retrieval_query_path),
            "--budget", str(benchmark_size),
            "--output", str(output_path),
            "--selection-mode", selection_mode,
            "--max-dataset-ratio", str(max_dataset_ratio),
            "--max-task-ratio", str(max_task_ratio),
            "--run-id", run_dir.name,
            "--requirement", requirement,
            "--recommendation-trace", str(recommendation_trace_path),
            "--run-graph", str(run_graph_path),
        ], step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=output_path, log=log_path)
    update_manifest_fields(
        manifest_path,
        {
            "recommendation_trace": str(recommendation_trace_path),
            "run_graph": str(run_graph_path),
        },
    )
    return output_path, recommendation_trace_path, run_graph_path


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
    prediction_workers: int,
    judge_workers: int,
    prediction_cache_dir: Path | None,
    disable_prediction_cache: bool,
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
        "--prediction-workers", str(prediction_workers),
        "--judge-workers", str(judge_workers),
    ]
    if prediction_cache_dir is not None:
        command.extend(["--prediction-cache-dir", str(prediction_cache_dir)])
    if disable_prediction_cache:
        command.append("--disable-prediction-cache")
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


def run_reporting(summary_path: Path, error_cases_path: Path, model_key: str, recommendation_trace_path: Path | None, stability_report: Path | None, kag_dir: Path | None, run_dir: Path, manifest_path: Path, overwrite: bool) -> Path:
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
    if recommendation_trace_path is not None and recommendation_trace_path.is_file():
        command.extend(["--recommendation-trace", str(recommendation_trace_path)])
    if stability_report is not None and stability_report.is_file():
        command.extend(["--stability-report", str(stability_report)])
    if kag_dir is not None and kag_dir.is_dir():
        command.extend(["--kag-dir", str(kag_dir)])
    if overwrite:
        command.append("--overwrite")
    try:
        run_command(command, step_name, log_path)
    except Exception as error:
        update_manifest_step(manifest_path, step_name, "failed", log=log_path, error=str(error))
        raise
    update_manifest_step(manifest_path, step_name, "success", output=markdown_path, log=log_path)
    return markdown_path


def run_update_global_kag(
    output_dir: Path,
    manifest_path: Path,
) -> Path:
    step_name = "update_global_kag"
    summary_path = output_dir / "kag_summary.json"
    log_path = Path(read_json(manifest_path)["run_dir"]) / "logs" / "07_update_global_kag.log"
    try:
        run_command(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts/kag/01_build_kag_from_traces.py"),
                "--output-dir",
                str(output_dir),
            ],
            step_name,
            log_path,
        )
    except Exception as error:
        update_manifest_step(
            manifest_path,
            step_name,
            "failed",
            log=log_path,
            error=str(error),
        )
        raise
    update_manifest_step(
        manifest_path,
        step_name,
        "success",
        output=summary_path,
        log=log_path,
    )
    update_manifest_fields(
        manifest_path,
        {
            "global_kag": {
                "enabled": True,
                "output_dir": str(output_dir),
                "summary": str(summary_path),
            }
        },
    )
    return summary_path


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
    report_docx_path = run_dir / "reports" / f"{model_key}_diagnostic_report.docx"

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
    add_check(
        "report_docx_exists",
        report_docx_path.is_file(),
        str(report_docx_path),
    )

    evaluation_standard_distribution = summary.get(
        "evaluation_standard_distribution",
        {},
    )
    metric_name_distribution = summary.get(
        "metric_name_distribution",
        {},
    )
    metric_source_distribution = summary.get(
        "metric_source_distribution",
        {},
    )
    add_check(
        "evaluation_standard_distribution_exists",
        isinstance(evaluation_standard_distribution, dict)
        and bool(evaluation_standard_distribution),
        (
            "evaluation_standard_distribution="
            f"{evaluation_standard_distribution}"
        ),
    )
    add_check(
        "metric_name_distribution_exists",
        isinstance(metric_name_distribution, dict)
        and bool(metric_name_distribution),
        f"metric_name_distribution={metric_name_distribution}",
    )
    add_check(
        "metric_source_distribution_exists",
        isinstance(metric_source_distribution, dict)
        and bool(metric_source_distribution),
        f"metric_source_distribution={metric_source_distribution}",
    )

    try:
        report_markdown = report_markdown_path.read_text(
            encoding="utf-8",
        )
    except FileNotFoundError:
        report_markdown = ""
    add_check(
        "report_includes_evaluation_standards",
        "## Evaluation Standards" in report_markdown,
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
        "report_docx": str(report_docx_path),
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
    if args.candidate_multiplier <= 0:
        raise ValueError("--candidate-multiplier must be greater than 0.")
    if args.candidate_k_min <= 0:
        raise ValueError("--candidate-k-min must be greater than 0.")
    if args.candidate_k is not None and args.candidate_k <= 0:
        raise ValueError("--candidate-k must be greater than 0.")
    if not (0 < args.max_dataset_ratio <= 1):
        raise ValueError("--max-dataset-ratio must be in (0, 1].")
    if not (0 < args.max_task_ratio <= 1):
        raise ValueError("--max-task-ratio must be in (0, 1].")
    if args.default_v_i < 0 or args.default_v_i > 1:
        raise ValueError("--default-v-i must be between 0 and 1.")
    if args.weight_policy != "fixed":
        args.use_kag_scoring = True
    args.resolved_weight_policy, weights = resolve_weights(
        args.weight_policy, requirement, (args.kag_alpha, args.kag_beta, args.kag_gamma)
    )
    args.kag_alpha, args.kag_beta, args.kag_gamma = weights
    if args.eval_limit is not None and args.eval_limit <= 0:
        raise ValueError("--eval-limit must be greater than 0.")
    if args.prediction_workers <= 0:
        raise ValueError("--prediction-workers must be greater than 0.")
    if args.judge_workers <= 0:
        raise ValueError("--judge-workers must be greater than 0.")

    output_root = resolve_project_path(args.output_root)
    reranked_input = resolve_project_path(args.reranked_input)
    value_file = resolve_project_path(args.value_file)
    model_config = resolve_project_path(args.model_config)
    common_config = resolve_project_path(args.common_config)
    prediction_cache_dir = resolve_project_path(args.prediction_cache_dir) if args.prediction_cache_dir else None
    stability_report = resolve_project_path(args.stability_report) if args.stability_report else None
    prediction_file = resolve_project_path(args.prediction_file) if args.prediction_file else None
    kag_output_dir = resolve_project_path(args.kag_output_dir)
    run_evaluation = args.run_model_evaluation or prediction_file is not None
    if args.candidate_source == "precomputed" and not reranked_input.is_file():
        raise FileNotFoundError(f"Reranked input file does not exist: {reranked_input}")
    if args.candidate_source == "zvec" and not value_file.is_file():
        raise FileNotFoundError(f"Value file does not exist: {value_file}")
    if run_evaluation:
        if not model_config.is_file():
            raise FileNotFoundError(f"Model config does not exist: {model_config}")
        if not common_config.is_file():
            raise FileNotFoundError(f"Common config does not exist: {common_config}")
        if prediction_file is not None and not prediction_file.is_file():
            raise FileNotFoundError(f"Prediction file does not exist: {prediction_file}")
        if stability_report is not None and not stability_report.is_file():
            raise FileNotFoundError(f"Prediction stability report does not exist: {stability_report}")

    run_dir = create_run_directory(output_root, run_id, args.overwrite)
    manifest_path = run_dir / "manifest.json"
    runtime_metrics_path = run_dir / DEFAULT_RUNTIME_METRICS_FILE
    pipeline_start = time.perf_counter()
    runtime_metrics: dict[str, Any] = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_key": args.model_key,
        "requirement": requirement,
        "benchmark_size": args.benchmark_size,
        "candidate_source": args.candidate_source,
        "benchmark_selection_mode": args.benchmark_selection_mode,
        "prediction_workers": args.prediction_workers,
        "judge_workers": args.judge_workers,
        "prediction_cache_enabled": not args.disable_prediction_cache,
        "prediction_cache_dir": str(prediction_cache_dir) if prediction_cache_dir is not None else None,
        "prediction_stability_report": str(stability_report) if stability_report is not None else None,
        "update_global_kag_after_run": args.update_global_kag_after_run,
        "use_kag_scoring": args.use_kag_scoring,
        "paths": {
            "run_dir": str(run_dir),
            "manifest": str(manifest_path),
            "runtime_metrics": str(runtime_metrics_path),
            "recommendation_trace": str(run_dir / "recommendation_trace.jsonl"),
            "prediction_stability_report": str(stability_report) if stability_report is not None else None,
            "run_graph": str(run_dir / "run_graph.json"),
            "global_kag_summary": str(kag_output_dir / "kag_summary.json"),
        },
        "steps": {},
        "counters": {},
    }
    write_json(
        manifest_path,
        build_manifest(
            run_id,
            requirement,
            args.model_key,
            args.benchmark_size,
            run_dir,
            args.candidate_source,
            args.benchmark_selection_mode,
            value_file,
        ),
    )
    update_manifest_fields(manifest_path, {"weight_policy": {
        "requested": args.weight_policy,
        "resolved": args.resolved_weight_policy if args.use_kag_scoring else "disabled",
        "weights_r_v_k": weights if args.use_kag_scoring else None,
    }})
    step_start = time.perf_counter()
    config_snapshot_path = write_config_snapshot(
        args=args,
        run_dir=run_dir,
        reranked_input=reranked_input,
        value_file=value_file,
        model_config=model_config,
        common_config=common_config,
        prediction_file=prediction_file,
        manifest_path=manifest_path,
    )
    runtime_metrics["steps"]["write_config_snapshot_seconds"] = round(
        time.perf_counter() - step_start,
        3,
    )
    runtime_metrics["steps"]["parse_requirement_seconds"] = 0.0
    runtime_metrics["steps"]["build_retrieval_query_seconds"] = 0.0
    runtime_metrics["steps"]["retrieve_zvec_candidates_seconds"] = 0.0
    runtime_metrics["steps"]["fuse_dynamic_candidates_seconds"] = 0.0
    runtime_metrics["steps"]["score_candidates_with_kag_seconds"] = 0.0
    runtime_metrics["steps"]["diversity_rerank_dynamic_candidates_seconds"] = 0.0
    runtime_metrics["steps"]["build_custom_benchmark_seconds"] = 0.0
    runtime_metrics["steps"]["normalize_benchmark_metadata_seconds"] = 0.0
    runtime_metrics["steps"]["model_evaluation_seconds"] = 0.0
    runtime_metrics["steps"]["reporting_seconds"] = 0.0
    runtime_metrics["steps"]["quality_gate_seconds"] = 0.0
    runtime_metrics["steps"]["update_global_kag_seconds"] = 0.0
    recommendation_trace_path: Path | None = None
    run_graph_path: Path | None = None

    step_start = time.perf_counter()
    parsed_requirement_path = run_parse_requirement(requirement, run_dir, manifest_path)
    runtime_metrics["steps"]["parse_requirement_seconds"] = round(time.perf_counter() - step_start, 3)

    step_start = time.perf_counter()
    retrieval_query_path = run_build_retrieval_query(parsed_requirement_path, run_dir, manifest_path)
    runtime_metrics["steps"]["build_retrieval_query_seconds"] = round(time.perf_counter() - step_start, 3)
    candidate_input = reranked_input
    if args.candidate_source == "zvec":
        step_start = time.perf_counter()
        candidate_k = resolve_candidate_k(args)
        zvec_candidates_path = run_retrieve_zvec_candidates(retrieval_query_path, candidate_k, run_dir, manifest_path)
        runtime_metrics["steps"]["retrieve_zvec_candidates_seconds"] = round(time.perf_counter() - step_start, 3)

        step_start = time.perf_counter()
        candidate_input = run_fuse_dynamic_candidates(
            zvec_candidates_path,
            value_file,
            args.default_v_i,
            run_dir,
            manifest_path,
        )
        runtime_metrics["steps"]["fuse_dynamic_candidates_seconds"] = round(time.perf_counter() - step_start, 3)

    if args.use_kag_scoring:
        required_kag_files = [
            kag_output_dir / "sample_profiles.jsonl",
            kag_output_dir / "model_profiles.jsonl",
        ]
        missing_kag_files = [str(path) for path in required_kag_files if not path.is_file()]
        if missing_kag_files:
            raise FileNotFoundError(
                "KAG scoring requires global KAG profiles. Run "
                "scripts/kag/01_build_kag_from_traces.py first. Missing: "
                + ", ".join(missing_kag_files)
            )
        step_start = time.perf_counter()
        candidate_input = run_score_candidates_with_kag(
            candidate_input,
            retrieval_query_path,
            args.model_key,
            kag_output_dir,
            args.kag_alpha,
            args.kag_beta,
            args.kag_gamma,
            run_dir,
            manifest_path,
        )
        runtime_metrics["steps"]["score_candidates_with_kag_seconds"] = round(time.perf_counter() - step_start, 3)

    if args.candidate_source == "zvec" or args.use_kag_scoring:
        step_start = time.perf_counter()
        candidate_input = run_dynamic_diversity_rerank(candidate_input, run_dir, manifest_path)
        runtime_metrics["steps"]["diversity_rerank_dynamic_candidates_seconds"] = round(time.perf_counter() - step_start, 3)

    step_start = time.perf_counter()
    benchmark_path, recommendation_trace_path, run_graph_path = run_build_custom_benchmark(
        retrieval_query_path,
        requirement,
        args.benchmark_size,
        candidate_input,
        args.benchmark_selection_mode,
        args.max_dataset_ratio,
        args.max_task_ratio,
        run_dir,
        manifest_path,
    )
    runtime_metrics["steps"]["build_custom_benchmark_seconds"] = round(time.perf_counter() - step_start, 3)

    step_start = time.perf_counter()
    metadata_audit_path = normalize_benchmark_metadata(benchmark_path, run_dir, manifest_path)
    runtime_metrics["steps"]["normalize_benchmark_metadata_seconds"] = round(time.perf_counter() - step_start, 3)

    summary_path: Path | None = None
    report_path: Path | None = None
    quality_path: Path | None = None
    if run_evaluation:
        step_start = time.perf_counter()
        summary_path = run_model_evaluation(
            benchmark_path,
            args.model_key,
            model_config,
            common_config,
            args.eval_limit,
            args.skip_inference,
            args.skip_llm_judge,
            args.prediction_workers,
            args.judge_workers,
            prediction_cache_dir,
            args.disable_prediction_cache,
            prediction_file,
            run_dir,
            manifest_path,
            args.overwrite,
        )
        runtime_metrics["steps"]["model_evaluation_seconds"] = round(time.perf_counter() - step_start, 3)
        model_eval_dir = run_dir / "model_evaluation" / args.model_key
        error_cases_path = model_eval_dir / "results" / f"{args.model_key}_error_cases.jsonl"
        step_start = time.perf_counter()
        report_path = run_reporting(summary_path, error_cases_path, args.model_key, recommendation_trace_path, stability_report, kag_output_dir, run_dir, manifest_path, args.overwrite)
        runtime_metrics["steps"]["reporting_seconds"] = round(time.perf_counter() - step_start, 3)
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
        step_start = time.perf_counter()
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
        runtime_metrics["steps"]["quality_gate_seconds"] = round(time.perf_counter() - step_start, 3)
    else:
        update_manifest_step(manifest_path, "model_evaluation", "skipped")
        update_manifest_step(manifest_path, "reporting", "skipped")
        update_manifest_step(manifest_path, "quality_gate", "skipped")

    kag_summary_path: Path | None = None
    if args.update_global_kag_after_run:
        step_start = time.perf_counter()
        kag_summary_path = run_update_global_kag(kag_output_dir, manifest_path)
        runtime_metrics["steps"]["update_global_kag_seconds"] = round(time.perf_counter() - step_start, 3)
    else:
        update_manifest_step(manifest_path, "update_global_kag", "skipped")

    print("=" * 80)
    print("EvalAgent pipeline initialized")
    print("=" * 80)
    print(f"Run ID:             {run_id}")
    print(f"Run directory:      {run_dir}")
    print(f"Manifest:           {manifest_path}")
    print(f"Config snapshot:    {config_snapshot_path}")
    print(f"Parsed requirement: {parsed_requirement_path}")
    print(f"Retrieval query:    {retrieval_query_path}")
    print(f"Candidate source:   {args.candidate_source}")
    print(f"Candidate input:    {candidate_input}")
    print(f"Selection mode:     {args.benchmark_selection_mode}")
    print(f"KAG scoring:        {'enabled' if args.use_kag_scoring else 'disabled'}")
    print(f"Benchmark:          {benchmark_path}")
    print(f"Metadata audit:     {metadata_audit_path}")
    if recommendation_trace_path is not None:
        print(f"Recommendation trace: {recommendation_trace_path}")
    if run_graph_path is not None:
        print(f"Run graph:          {run_graph_path}")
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
    if kag_summary_path is not None:
        print(f"Global KAG summary: {kag_summary_path}")
    else:
        print("Global KAG update:  skipped")
    print("=" * 80)

    runtime_metrics["counters"] = {
        "benchmark_rows": count_jsonl_rows(benchmark_path),
        "candidate_rows": count_jsonl_rows(candidate_input),
        "recommendation_trace_rows": count_jsonl_rows(recommendation_trace_path) if recommendation_trace_path is not None else None,
        "prediction_rows": count_jsonl_rows(
            run_dir / "model_evaluation" / args.model_key / "predictions" / f"{args.model_key}_predictions.jsonl"
        ) if run_evaluation else None,
    }
    runtime_metrics["steps"]["total_seconds"] = round(time.perf_counter() - pipeline_start, 3)
    runtime_metrics["finished_at"] = datetime.now().isoformat(timespec="seconds")
    if summary_path is not None:
        try:
            summary = read_json(summary_path)
            overall = summary.get("overall", {})
            runtime_metrics["counters"].update(
                {
                    "summary_total": overall.get("total"),
                    "summary_valid": overall.get("valid"),
                    "summary_correct": overall.get("correct"),
                    "summary_incorrect": overall.get("incorrect"),
                    "summary_unresolved": overall.get("unresolved"),
                }
            )
        except Exception:
            pass

    write_runtime_metrics(runtime_metrics_path, runtime_metrics)
    print(f"Runtime metrics:    {runtime_metrics_path}")


if __name__ == "__main__":
    main()
