#!/usr/bin/env python3
"""
Unified pilot-model runner.

Supports:
- model configuration loading
- provider selection
- smoke and full pilot runs
- retries
- incremental JSONL writing
- resume from successful samples
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

from common import (
    PROJECT_ROOT,
    append_jsonl,
    build_prompt,
    find_model_config,
    get_image_path,
    load_completed_pilot_ids,
    load_json,
    load_jsonl,
    resolve_path,
)


PROVIDER_MODULES = {
    "dashscope": (
        "providers.dashscope_provider"
    ),
    "zhipu": (
        "providers.zhipu_provider"
    ),
    "kimi": (
        "providers.kimi_provider"
    ),
    "custom_api": (
        "providers.custom_api_provider"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one multimodal model on the "
            "evaluation-value pilot set."
        )
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Model configuration JSON file.",
    )

    parser.add_argument(
        "--model-key",
        required=True,
        help="Model key defined in the configuration file.",
    )

    parser.add_argument(
        "--input",
        default="data/value_pilot/pilot_smoke_5.jsonl",
        help="Input pilot JSONL file.",
    )

    parser.add_argument(
        "--common-config",
        default="configs/model_evaluation/common.json",
        help="Shared evaluation configuration.",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output prediction JSONL file.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of samples.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing output before running.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Number of concurrent prediction workers. "
            "Defaults to common_config.prediction_workers or 1."
        ),
    )

    parser.add_argument(
        "--prediction-cache-dir",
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
        "--cache-stats-output",
        default=None,
        help="Optional JSON file for prediction cache statistics.",
    )

    return parser.parse_args()


def load_provider(
    provider_name: str,
) -> Any:
    """Import the selected provider module."""
    module_name = PROVIDER_MODULES.get(
        provider_name
    )

    if module_name is None:
        raise ValueError(
            f"Unsupported provider: {provider_name}"
        )

    return importlib.import_module(
        module_name
    )


def build_output_path(
    model_key: str,
    input_path: str,
    output_value: str | None,
    common_config: dict[str, Any],
) -> Path:
    """Determine the prediction output path."""
    if output_value:
        return resolve_path(output_value)

    output_dir = resolve_path(
        common_config.get(
            "output_dir",
            "data/evaluation_runs/pilot_predictions",
        )
    )

    input_stem = Path(input_path).stem

    return (
        output_dir
        / f"{model_key}_{input_stem}_predictions.jsonl"
    )


def build_failed_record(
    sample: dict[str, Any],
    model_key: str,
    model_config: dict[str, Any],
    provider_name: str,
    error: Exception,
    latency_seconds: float = 0.0,
) -> dict[str, Any]:
    """Build a standard failed prediction record."""
    return {
        "pilot_id": str(sample.get("pilot_id", "")).strip(),
        "sample_id": str(sample.get("id", "")).strip(),
        "dataset_name": sample.get("dataset_name"),
        "model_key": model_key,
        "model_id": model_config.get("model_id"),
        "provider": provider_name,
        "prediction": "",
        "status": "failed",
        "error": f"{type(error).__name__}: {error}",
        "latency_seconds": latency_seconds,
        "input_tokens": None,
        "output_tokens": None,
    }


def stable_hash(value: Any, length: int = 40) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def public_model_config(model_config: dict[str, Any]) -> dict[str, Any]:
    """Drop secret-like fields before hashing/storing model config metadata."""
    blocked_tokens = ("key", "secret", "token", "password")
    output: dict[str, Any] = {}
    for key, value in model_config.items():
        lower_key = str(key).lower()
        if any(token in lower_key for token in blocked_tokens):
            continue
        output[key] = value
    return output


def build_prediction_cache_key(
    sample: dict[str, Any],
    model_key: str,
    model_config: dict[str, Any],
    provider_name: str,
    prompt: str,
    image_path: Path,
) -> str:
    payload = {
        "cache_version": "prediction_cache_v1",
        "model_key": model_key,
        "model_config": public_model_config(model_config),
        "provider": provider_name,
        "sample_id": sample.get("id") or sample.get("sample_id"),
        "pilot_id": sample.get("pilot_id"),
        "dataset_name": sample.get("dataset_name") or sample.get("dataset"),
        "question": sample.get("question"),
        "choices": sample.get("choices"),
        "prompt_hash": stable_hash(prompt),
        "image_hash": file_hash(image_path),
    }
    return stable_hash(payload)


def read_prediction_cache(cache_path: Path) -> dict[str, Any] | None:
    if not cache_path.is_file():
        return None
    try:
        value = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def write_prediction_cache(
    cache_path: Path,
    cache_key: str,
    output_record: dict[str, Any],
    sample: dict[str, Any],
    prompt: str,
    image_path: Path,
    model_config: dict[str, Any],
    provider_name: str,
) -> None:
    if output_record.get("status") != "success":
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_record = {
        "cache_version": "prediction_cache_v1",
        "cache_key": cache_key,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_key": output_record.get("model_key"),
        "model_id": output_record.get("model_id"),
        "provider": provider_name,
        "public_model_config": public_model_config(model_config),
        "sample_id": output_record.get("sample_id"),
        "pilot_id": output_record.get("pilot_id"),
        "dataset_name": output_record.get("dataset_name"),
        "question_hash": stable_hash(sample.get("question")),
        "prompt_hash": stable_hash(prompt),
        "image_hash": file_hash(image_path),
        "prediction_hash": stable_hash(output_record.get("prediction")),
        "prediction_record": output_record,
    }
    cache_path.write_text(
        json.dumps(cache_record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run_one_sample(
    index: int,
    sample: dict[str, Any],
    model_key: str,
    model_config: dict[str, Any],
    provider_name: str,
    provider_module: Any,
    common_prompt: str,
    max_retries: int,
    retry_wait_seconds: int,
    cache_dir: Path | None,
    cache_write_lock: Lock | None,
) -> tuple[int, str, dict[str, Any]]:
    """Run one sample prediction and return the JSONL output record."""
    pilot_id = str(sample.get("pilot_id", "")).strip()
    sample_id = str(sample.get("id", "")).strip()
    cache_key: str | None = None
    cache_path: Path | None = None

    try:
        image_path = get_image_path(sample)
        prompt = build_prompt(
            sample=sample,
            common_prompt=common_prompt,
        )
        if cache_dir is not None:
            cache_key = build_prediction_cache_key(
                sample=sample,
                model_key=model_key,
                model_config=model_config,
                provider_name=provider_name,
                prompt=prompt,
                image_path=image_path,
            )
            cache_path = cache_dir / model_key / f"{cache_key}.json"
            cached = read_prediction_cache(cache_path)
            if cached and isinstance(cached.get("prediction_record"), dict):
                cached_record = dict(cached["prediction_record"])
                cached_record.update(
                    {
                        "pilot_id": pilot_id,
                        "sample_id": sample_id,
                        "dataset_name": sample.get("dataset_name"),
                        "task_type": sample.get("task_type"),
                        "domain": sample.get("domain"),
                        "difficulty": sample.get("difficulty"),
                        "model_key": model_key,
                        "model_id": model_config.get("model_id"),
                        "provider": provider_name,
                        "latency_seconds": 0.0,
                        "cache_source_latency_seconds": cached_record.get("latency_seconds"),
                        "cache_hit": True,
                        "cache_source": "prediction_cache",
                        "prediction_cache_key": cache_key,
                        "prediction_cache_path": str(cache_path),
                    }
                )
                return index, pilot_id, cached_record

    except Exception as error:
        return (
            index,
            pilot_id,
            build_failed_record(
                sample=sample,
                model_key=model_key,
                model_config=model_config,
                provider_name=provider_name,
                error=error,
            ),
        )

    provider_result: dict[str, Any] | None = None

    for attempt in range(1, max_retries + 1):
        try:
            provider_result = provider_module.generate_response(
                model_config=model_config,
                image_path=str(image_path),
                prompt=prompt,
            )
        except Exception as error:
            provider_result = {
                "prediction": "",
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "latency_seconds": 0.0,
                "input_tokens": None,
                "output_tokens": None,
            }

        if provider_result.get("status") == "success":
            break

        if attempt < max_retries:
            wait_time = retry_wait_seconds * attempt
            print(
                f"[{index}] {pilot_id}: attempt "
                f"{attempt} failed, retrying in {wait_time}s"
            )
            time.sleep(wait_time)

    if provider_result is None:
        provider_result = {
            "prediction": "",
            "status": "failed",
            "error": "Provider returned no result.",
            "latency_seconds": 0.0,
            "input_tokens": None,
            "output_tokens": None,
        }

    output_record = {
        "pilot_id": pilot_id,
        "sample_id": sample_id,
        "dataset_name": sample.get("dataset_name"),
        "task_type": sample.get("task_type"),
        "domain": sample.get("domain"),
        "difficulty": sample.get("difficulty"),
        "model_key": model_key,
        "model_id": model_config.get("model_id"),
        "provider": provider_name,
        "prediction": provider_result.get("prediction", ""),
        "status": provider_result.get("status", "failed"),
        "error": provider_result.get("error"),
        "latency_seconds": provider_result.get("latency_seconds"),
        "input_tokens": provider_result.get("input_tokens"),
        "output_tokens": provider_result.get("output_tokens"),
        "cache_hit": False,
        "cache_source": "live_prediction",
        "prediction_cache_key": cache_key,
        "prediction_cache_path": str(cache_path) if cache_path else None,
    }

    if cache_path is not None and cache_write_lock is not None:
        with cache_write_lock:
            write_prediction_cache(
                cache_path=cache_path,
                cache_key=str(cache_key),
                output_record=output_record,
                sample=sample,
                prompt=prompt,
                image_path=image_path,
                model_config=model_config,
                provider_name=provider_name,
            )

    return index, pilot_id, output_record


def main() -> None:
    args = parse_args()

    model_config_data = load_json(args.config)
    common_config = load_json(
        args.common_config
    )

    model_config = find_model_config(
        model_config_data,
        args.model_key,
    )

    if not model_config.get("enabled", True):
        raise RuntimeError(
            f"Model {args.model_key} is disabled."
        )

    provider_name = str(
        model_config.get("provider", "")
    ).strip()

    provider_module = load_provider(
        provider_name
    )

    samples = load_jsonl(args.input)

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError(
                "--limit must be greater than 0."
            )

        samples = samples[:args.limit]

    output_path = build_output_path(
        model_key=args.model_key,
        input_path=args.input,
        output_value=args.output,
        common_config=common_config,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.overwrite and output_path.exists():
        output_path.unlink()

    completed_ids = load_completed_pilot_ids(
        output_path
    )

    common_prompt = str(
        common_config.get("prompt", "")
    ).strip()

    max_retries = int(
        common_config.get(
            "max_retries",
            3,
        )
    )

    retry_wait_seconds = int(
        common_config.get(
            "retry_wait_seconds",
            5,
        )
    )

    workers = (
        args.workers
        if args.workers is not None
        else int(common_config.get("prediction_workers", 1))
    )

    if workers <= 0:
        raise ValueError("--workers must be greater than 0.")

    cache_enabled = (
        not args.disable_prediction_cache
        and bool(common_config.get("prediction_cache_enabled", True))
    )
    cache_dir = None
    if cache_enabled:
        cache_dir = resolve_path(
            args.prediction_cache_dir
            or common_config.get(
                "prediction_cache_dir",
                "data/model_prediction_cache",
            )
        )
        cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Pilot model evaluation")
    print("=" * 78)
    print(f"Model key: {args.model_key}")
    print(
        f"Model ID: "
        f"{model_config.get('model_id')}"
    )
    print(f"Provider: {provider_name}")
    print(f"Input samples: {len(samples)}")
    print(f"Already completed: {len(completed_ids)}")
    print(f"Prediction workers: {workers}")
    print(f"Prediction cache: {'enabled' if cache_enabled else 'disabled'}")
    if cache_dir is not None:
        print(f"Prediction cache dir: {cache_dir}")
    print(f"Output: {output_path}")

    success_count = 0
    failed_count = 0
    skipped_count = 0
    cache_hit_count = 0
    cache_miss_count = 0
    cache_write_count = 0
    pending_items: list[tuple[int, dict[str, Any]]] = []

    for index, sample in enumerate(
        samples,
        start=1,
    ):
        pilot_id = str(
            sample.get("pilot_id", "")
        ).strip()

        sample_id = str(
            sample.get("id", "")
        ).strip()

        if not pilot_id:
            raise ValueError(
                f"Missing pilot_id at input row {index}."
            )

        if pilot_id in completed_ids:
            skipped_count += 1
            print(
                f"[{index}/{len(samples)}] "
                f"{pilot_id}: skipped"
            )
            continue

        pending_items.append((index, sample))

    write_lock = Lock()
    cache_write_lock = Lock()

    def handle_result(
        index: int,
        pilot_id: str,
        output_record: dict[str, Any],
    ) -> None:
        nonlocal success_count, failed_count, cache_hit_count, cache_miss_count, cache_write_count

        with write_lock:
            append_jsonl(
                output_path,
                output_record,
            )

        if output_record["status"] == "success":
            success_count += 1
        else:
            failed_count += 1

        if cache_enabled:
            if output_record.get("cache_hit"):
                cache_hit_count += 1
            else:
                cache_miss_count += 1
                if output_record.get("status") == "success":
                    cache_write_count += 1

        print(
            f"[{index}/{len(samples)}] "
            f"{pilot_id}: "
            f"{output_record['status']}"
            + (" cache_hit" if output_record.get("cache_hit") else "")
        )

    if workers == 1:
        for index, sample in pending_items:
            handle_result(
                *run_one_sample(
                    index=index,
                    sample=sample,
                    model_key=args.model_key,
                    model_config=model_config,
                    provider_name=provider_name,
                    provider_module=provider_module,
                    common_prompt=common_prompt,
                    max_retries=max_retries,
                    retry_wait_seconds=retry_wait_seconds,
                    cache_dir=cache_dir,
                    cache_write_lock=cache_write_lock,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    run_one_sample,
                    index,
                    sample,
                    args.model_key,
                    model_config,
                    provider_name,
                    provider_module,
                    common_prompt,
                    max_retries,
                    retry_wait_seconds,
                    cache_dir,
                    cache_write_lock,
                )
                for index, sample in pending_items
            ]

            for future in as_completed(futures):
                handle_result(*future.result())

    print("\n" + "=" * 78)
    print("Pilot run completed")
    print("=" * 78)
    print(f"Success: {success_count}")
    print(f"Failed: {failed_count}")
    print(f"Skipped: {skipped_count}")
    print(f"Prediction cache hits: {cache_hit_count}")
    print(f"Prediction cache misses: {cache_miss_count}")
    print(f"Output: {output_path}")

    cache_stats = {
        "cache_enabled": cache_enabled,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "input_samples": len(samples),
        "already_completed": len(completed_ids),
        "pending_samples": len(pending_items),
        "success": success_count,
        "failed": failed_count,
        "skipped": skipped_count,
        "cache_hits": cache_hit_count,
        "cache_misses": cache_miss_count,
        "cache_writes": cache_write_count,
        "cache_hit_rate": round(cache_hit_count / len(pending_items), 6) if pending_items else None,
    }
    stats_path = resolve_path(args.cache_stats_output) if args.cache_stats_output else output_path.with_suffix(".cache_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(cache_stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Prediction cache stats: {stats_path}")


if __name__ == "__main__":
    main()
