#!/usr/bin/env python3
"""
Minimal HTTP API wrapper for the EvalAgent pipeline.

This service is intended for Dify/Coze workflow integration. It exposes a
small, typed JSON interface and delegates all real work to
scripts/pipeline/run_evalagent_pipeline.py.

Endpoints:
    GET  /health
    GET  /runs/<run_id>
    POST /run_evalagent

The service uses only the Python standard library so it can run in the
existing EvalAgent environment without installing extra packages.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_SCRIPT = PROJECT_ROOT / "scripts/pipeline/run_evalagent_pipeline.py"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data/evaluation_runs"
DEFAULT_VALUE_FILE = PROJECT_ROOT / "data/evaluation_value/full_2500_evaluation_value.jsonl"
DEFAULT_KAG_DIR = PROJECT_ROOT / "data/kag"
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "configs/model_evaluation/qwen_models.json"
DEFAULT_COMMON_CONFIG = PROJECT_ROOT / "configs/model_evaluation/common.json"
JOBS_DIR = PROJECT_ROOT / "data/api_jobs"

MODEL_KEY_ENV = {
    "qwen_vl_flash": "DASHSCOPE_API_KEY",
    "qwen_vl_plus": "DASHSCOPE_API_KEY",
    "kimi_vision": "MOONSHOT_API_KEY",
    "glm_vision": "ZHIPU_API_KEY",
}

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
MODEL_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def read_json_file(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def bool_value(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def int_value(
    value: Any,
    default: int,
    minimum: int,
    maximum: int,
    name: str,
) -> int:
    try:
        parsed = int(value)
    except Exception:
        parsed = default
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}].")
    return parsed


def str_value(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def new_run_id(prefix: str = "dify") -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    return f"{prefix}_{timestamp}_{suffix}"


def validate_run_id(run_id: str) -> str:
    if run_id in {".", ".."} or not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "run_id may only contain letters, numbers, underscore, dot, and hyphen."
        )
    return run_id


def get_run_paths(run_id: str, model_key: str, benchmark_size: int) -> dict[str, str]:
    run_dir = DEFAULT_OUTPUT_ROOT / run_id
    reports_dir = run_dir / "reports"
    model_eval_dir = run_dir / "model_evaluation" / model_key
    return {
        "run_dir": str(run_dir),
        "manifest": str(run_dir / "manifest.json"),
        "runtime_metrics": str(run_dir / "runtime_metrics.json"),
        "quality_status": str(run_dir / "quality_status.json"),
        "recommendation_trace": str(run_dir / "recommendation_trace.jsonl"),
        "benchmark": str(run_dir / "benchmark" / f"benchmark_n{benchmark_size}.jsonl"),
        "predictions": str(
            model_eval_dir / "predictions" / f"{model_key}_predictions.jsonl"
        ),
        "summary": str(model_eval_dir / "results" / f"{model_key}_summary.json"),
        "error_cases": str(
            model_eval_dir / "results" / f"{model_key}_error_cases.jsonl"
        ),
        "report_md": str(reports_dir / f"{model_key}_diagnostic_report.md"),
        "report_json": str(reports_dir / f"{model_key}_diagnostic_report.json"),
        "report_docx": str(reports_dir / f"{model_key}_diagnostic_report.docx"),
    }


def health_payload() -> dict[str, Any]:
    checks = {
        "pipeline_script": PIPELINE_SCRIPT.is_file(),
        "value_file": DEFAULT_VALUE_FILE.is_file(),
        "kag_dir": DEFAULT_KAG_DIR.is_dir(),
        "processed_dir": (PROJECT_ROOT / "data/processed").is_dir(),
        "zvec_dir": (PROJECT_ROOT / "data/zvec").is_dir()
        or (PROJECT_ROOT / "data/vector_db/academic_5_zvec").is_dir(),
        "venv_python": (PROJECT_ROOT / ".venv/bin/python").is_file(),
    }
    return {
        "status": "ok" if all(checks.values()) else "degraded",
        "project_root": str(PROJECT_ROOT),
        "checks": checks,
        "supported_model_keys": sorted(MODEL_KEY_ENV),
        "default_mode": "benchmark_only",
    }


def require_auth(headers: Any, api_token: str | None) -> None:
    if not api_token:
        return
    auth_header = str(headers.get("Authorization", ""))
    x_token = str(headers.get("X-API-Token", ""))
    bearer = f"Bearer {api_token}"
    if auth_header == bearer or x_token == api_token:
        return
    raise PermissionError("Missing or invalid API token.")


def build_pipeline_command(payload: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    requirement = str_value(payload.get("requirement"))
    if not requirement:
        raise ValueError("requirement is required.")

    benchmark_size = int_value(
        payload.get("benchmark_size"),
        default=20,
        minimum=1,
        maximum=200,
        name="benchmark_size",
    )
    model_key = str_value(payload.get("model_key"), "qwen_vl_plus")
    if not MODEL_KEY_PATTERN.fullmatch(model_key):
        raise ValueError("Invalid model_key.")

    run_model_evaluation = bool_value(payload.get("run_model_evaluation"), False)
    use_kag_scoring = bool_value(payload.get("use_kag_scoring"), True)
    overwrite = bool_value(payload.get("overwrite"), True)

    run_id = str_value(payload.get("run_id")) or new_run_id()
    run_id = validate_run_id(run_id)

    candidate_source = str_value(payload.get("candidate_source"), "zvec")
    if candidate_source not in {"zvec", "precomputed"}:
        raise ValueError("candidate_source must be 'zvec' or 'precomputed'.")

    benchmark_selection_mode = str_value(
        payload.get("benchmark_selection_mode"),
        "ranked",
    )
    if benchmark_selection_mode not in {"ranked", "balanced"}:
        raise ValueError("benchmark_selection_mode must be 'ranked' or 'balanced'.")

    candidate_multiplier = int_value(
        payload.get("candidate_multiplier"),
        default=5,
        minimum=1,
        maximum=50,
        name="candidate_multiplier",
    )
    candidate_k_min = int_value(
        payload.get("candidate_k_min"),
        default=max(50, benchmark_size * 2),
        minimum=1,
        maximum=1000,
        name="candidate_k_min",
    )
    prediction_workers = int_value(
        payload.get("prediction_workers"),
        default=2,
        minimum=1,
        maximum=16,
        name="prediction_workers",
    )
    judge_workers = int_value(
        payload.get("judge_workers"),
        default=2,
        minimum=1,
        maximum=16,
        name="judge_workers",
    )

    eval_limit_value = payload.get("eval_limit")
    eval_limit = None
    if eval_limit_value is not None:
        eval_limit = int_value(
            eval_limit_value,
            default=benchmark_size,
            minimum=1,
            maximum=benchmark_size,
            name="eval_limit",
        )

    if run_model_evaluation:
        api_key_env = MODEL_KEY_ENV.get(model_key)
        if api_key_env and not os.getenv(api_key_env):
            raise ValueError(
                f"{api_key_env} is required for model_key={model_key}, "
                "but it is not set in the service environment."
            )

    python_executable = PROJECT_ROOT / ".venv/bin/python"
    if not python_executable.is_file():
        python_executable = Path(sys.executable)

    command = [
        str(python_executable),
        str(PIPELINE_SCRIPT),
        "--run-id",
        run_id,
        "--requirement",
        requirement,
        "--benchmark-size",
        str(benchmark_size),
        "--candidate-source",
        candidate_source,
        "--candidate-multiplier",
        str(candidate_multiplier),
        "--candidate-k-min",
        str(candidate_k_min),
        "--value-file",
        str(DEFAULT_VALUE_FILE),
        "--benchmark-selection-mode",
        benchmark_selection_mode,
    ]

    if use_kag_scoring:
        command.extend(["--use-kag-scoring", "--kag-output-dir", str(DEFAULT_KAG_DIR)])
    if run_model_evaluation:
        command.extend(
            [
                "--run-model-evaluation",
                "--model-key",
                model_key,
                "--prediction-workers",
                str(prediction_workers),
                "--judge-workers",
                str(judge_workers),
            ]
        )
        if eval_limit is not None:
            command.extend(["--eval-limit", str(eval_limit)])
    if overwrite:
        command.append("--overwrite")

    metadata = {
        "run_id": run_id,
        "requirement": requirement,
        "benchmark_size": benchmark_size,
        "model_key": model_key,
        "run_model_evaluation": run_model_evaluation,
        "use_kag_scoring": use_kag_scoring,
        "wait": bool_value(payload.get("wait"), True),
        "timeout_seconds": int_value(
            payload.get("timeout_seconds"),
            default=900,
            minimum=1,
            maximum=7200,
            name="timeout_seconds",
        ),
        "paths": get_run_paths(run_id, model_key, benchmark_size),
    }
    return command, metadata


def read_run_status(run_id: str) -> dict[str, Any]:
    run_id = validate_run_id(run_id)
    job_path = JOBS_DIR / f"{run_id}.json"
    job = read_json_file(job_path) or {"run_id": run_id}

    run_dir = DEFAULT_OUTPUT_ROOT / run_id
    manifest = read_json_file(run_dir / "manifest.json")
    quality = read_json_file(run_dir / "quality_status.json")
    runtime = read_json_file(run_dir / "runtime_metrics.json")

    if quality:
        job["status"] = "success" if quality.get("quality_status") != "FAIL" else "failed"
        job["quality_status"] = quality.get("quality_status")
    elif manifest:
        job["status"] = job.get("status", "running")
    else:
        job["status"] = job.get("status", "unknown")

    if manifest:
        job["manifest_status"] = manifest.get("status")
    if runtime:
        job["runtime_metrics"] = str(run_dir / "runtime_metrics.json")
    return job


def run_pipeline_sync(
    command: list[str],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    started_at = datetime.now().isoformat(timespec="seconds")
    run_id = metadata["run_id"]
    log_path = JOBS_DIR / f"{run_id}.log"
    job_path = JOBS_DIR / f"{run_id}.json"
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

    job = {
        **metadata,
        "status": "running",
        "started_at": started_at,
        "log": str(log_path),
    }
    write_json(job_path, job)

    with log_path.open("w", encoding="utf-8") as log_file:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            timeout=metadata["timeout_seconds"],
            check=False,
        )

    finished_at = datetime.now().isoformat(timespec="seconds")
    status = "success" if result.returncode == 0 else "failed"
    response = {
        **metadata,
        "status": status,
        "returncode": result.returncode,
        "started_at": started_at,
        "finished_at": finished_at,
        "log": str(log_path),
    }

    quality_path = Path(metadata["paths"]["quality_status"])
    quality = read_json_file(quality_path)
    if quality:
        response["quality_status"] = quality.get("quality_status")
        response["quality_file"] = str(quality_path)
    write_json(job_path, response)
    return response


def run_pipeline_async(
    command: list[str],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    run_id = metadata["run_id"]
    log_path = JOBS_DIR / f"{run_id}.log"
    job_path = JOBS_DIR / f"{run_id}.json"
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

    job = {
        **metadata,
        "status": "running",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "log": str(log_path),
    }
    write_json(job_path, job)

    def worker() -> None:
        with log_path.open("w", encoding="utf-8") as log_file:
            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                text=True,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        latest = read_json_file(job_path) or job
        latest["status"] = "success" if result.returncode == 0 else "failed"
        latest["returncode"] = result.returncode
        latest["finished_at"] = datetime.now().isoformat(timespec="seconds")
        quality_path = Path(metadata["paths"]["quality_status"])
        quality = read_json_file(quality_path)
        if quality:
            latest["quality_status"] = quality.get("quality_status")
            latest["quality_file"] = str(quality_path)
        write_json(job_path, latest)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return {
        **job,
        "status_url": f"/runs/{run_id}",
    }


class EvalAgentHandler(BaseHTTPRequestHandler):
    server_version = "EvalAgentHTTP/1.0"

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            return {}
        raw = self.rfile.read(content_length).decode("utf-8")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("JSON request body must be an object.")
        return value

    def _authorize(self) -> None:
        api_token = getattr(self.server, "api_token", None)
        require_auth(self.headers, api_token)

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._authorize()
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(200, health_payload())
                return
            if path.startswith("/runs/"):
                run_id = unquote(path.split("/", 2)[2])
                self._send_json(200, read_run_status(run_id))
                return
            self._send_json(404, {"status": "error", "error": "Not found."})
        except PermissionError as error:
            self._send_json(401, {"status": "error", "error": str(error)})
        except Exception as error:
            self._send_json(400, {"status": "error", "error": str(error)})

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._authorize()
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path != "/run_evalagent":
                self._send_json(404, {"status": "error", "error": "Not found."})
                return

            payload = self._read_json_body()
            command, metadata = build_pipeline_command(payload)
            wait = metadata["wait"]
            if wait:
                response = run_pipeline_sync(command, metadata)
            else:
                response = run_pipeline_async(command, metadata)
            self._send_json(200 if response["status"] != "failed" else 500, response)
        except subprocess.TimeoutExpired as error:
            self._send_json(
                504,
                {
                    "status": "timeout",
                    "error": f"Pipeline timed out after {error.timeout} seconds.",
                },
            )
        except PermissionError as error:
            self._send_json(401, {"status": "error", "error": str(error)})
        except Exception as error:
            self._send_json(400, {"status": "error", "error": str(error)})

    def log_message(self, format: str, *args: Any) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stderr.write(
            f"[{timestamp}] {self.address_string()} {format % args}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve EvalAgent over HTTP.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=18080, help="Bind port.")
    parser.add_argument(
        "--api-token-env",
        default="EVALAGENT_API_TOKEN",
        help="Environment variable containing the optional API token.",
    )
    args = parser.parse_args()

    api_token = os.getenv(args.api_token_env)
    server = ThreadingHTTPServer((args.host, args.port), EvalAgentHandler)
    server.api_token = api_token  # type: ignore[attr-defined]

    print(
        json.dumps(
            {
                "status": "serving",
                "host": args.host,
                "port": args.port,
                "auth_enabled": bool(api_token),
                "project_root": str(PROJECT_ROOT),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
