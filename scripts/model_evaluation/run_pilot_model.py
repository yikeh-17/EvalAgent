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
import importlib
import json
import time
from pathlib import Path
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
    print(f"Output: {output_path}")

    success_count = 0
    failed_count = 0
    skipped_count = 0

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

        try:
            image_path = get_image_path(sample)
            prompt = build_prompt(
                sample=sample,
                common_prompt=common_prompt,
            )

        except Exception as error:
            result = {
                "pilot_id": pilot_id,
                "sample_id": sample_id,
                "dataset_name": sample.get(
                    "dataset_name"
                ),
                "model_key": args.model_key,
                "model_id": model_config.get(
                    "model_id"
                ),
                "provider": provider_name,
                "prediction": "",
                "status": "failed",
                "error": (
                    f"{type(error).__name__}: "
                    f"{error}"
                ),
                "latency_seconds": 0.0,
                "input_tokens": None,
                "output_tokens": None,
            }

            append_jsonl(
                output_path,
                result,
            )

            failed_count += 1
            print(
                f"[{index}/{len(samples)}] "
                f"{pilot_id}: failed before API call"
            )
            continue

        provider_result: dict[str, Any] | None = None

        for attempt in range(
            1,
            max_retries + 1,
        ):
            provider_result = (
                provider_module.generate_response(
                    model_config=model_config,
                    image_path=str(image_path),
                    prompt=prompt,
                )
            )

            if (
                provider_result.get("status")
                == "success"
            ):
                break

            if attempt < max_retries:
                wait_time = (
                    retry_wait_seconds * attempt
                )

                print(
                    f"[{index}/{len(samples)}] "
                    f"{pilot_id}: attempt "
                    f"{attempt} failed, retrying "
                    f"in {wait_time}s"
                )

                time.sleep(wait_time)

        if provider_result is None:
            raise RuntimeError(
                "Provider returned no result."
            )

        output_record = {
            "pilot_id": pilot_id,
            "sample_id": sample_id,
            "dataset_name": sample.get(
                "dataset_name"
            ),
            "task_type": sample.get(
                "task_type"
            ),
            "domain": sample.get("domain"),
            "difficulty": sample.get(
                "difficulty"
            ),
            "model_key": args.model_key,
            "model_id": model_config.get(
                "model_id"
            ),
            "provider": provider_name,
            "prediction": provider_result.get(
                "prediction",
                "",
            ),
            "status": provider_result.get(
                "status",
                "failed",
            ),
            "error": provider_result.get(
                "error"
            ),
            "latency_seconds": (
                provider_result.get(
                    "latency_seconds"
                )
            ),
            "input_tokens": (
                provider_result.get(
                    "input_tokens"
                )
            ),
            "output_tokens": (
                provider_result.get(
                    "output_tokens"
                )
            ),
        }

        append_jsonl(
            output_path,
            output_record,
        )

        if output_record["status"] == "success":
            success_count += 1
        else:
            failed_count += 1

        print(
            f"[{index}/{len(samples)}] "
            f"{pilot_id}: "
            f"{output_record['status']}"
        )

    print("\n" + "=" * 78)
    print("Pilot run completed")
    print("=" * 78)
    print(f"Success: {success_count}")
    print(f"Failed: {failed_count}")
    print(f"Skipped: {skipped_count}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
