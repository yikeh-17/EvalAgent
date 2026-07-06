#!/usr/bin/env python3
"""
Merge benchmark references with model prediction files.

The script can be used for both:
1. Pilot evaluation-value judging.
2. Customized benchmark model evaluation.

Inputs:
    --pilot-file
        Reference benchmark JSONL file.

    --prediction-dir
        Directory containing model prediction JSONL files.

Output:
    A judging-input JSONL file containing:
        - original benchmark fields
        - reference answer
        - model prediction
        - model metadata
        - prediction status and runtime metadata

Important:
    All fields from the benchmark row are preserved so that downstream
    capability diagnosis can use domain, ability, difficulty, task_type,
    R_i, V_i, F_i, and other metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PILOT_FILE = (
    PROJECT_ROOT
    / "data/value_pilot/pilot_250.jsonl"
)

DEFAULT_PREDICTION_DIR = (
    PROJECT_ROOT
    / "data/evaluation_runs/pilot_predictions"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/judging/pilot_250_judging_input.jsonl"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Input file does not exist: {path}"
        )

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


def write_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def first_present(
    row: dict[str, Any],
    keys: list[str],
    default: Any = None,
) -> Any:
    for key in keys:
        value = row.get(key)

        if value is not None and value != "":
            return value

    return default


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def extract_reference_answer(
    row: dict[str, Any],
) -> str:
    value = first_present(
        row,
        [
            "reference_answer",
            "answer",
            "gold_answer",
            "ground_truth",
            "target",
            "label",
            "chosen",
        ],
        "",
    )

    if isinstance(value, list):
        return " | ".join(
            str(item)
            for item in value
        )

    if isinstance(value, dict):
        return json.dumps(
            value,
            ensure_ascii=False,
        )

    return str(value).strip()


def extract_question(
    row: dict[str, Any],
) -> str:
    value = first_present(
        row,
        [
            "question",
            "prompt",
            "query",
            "instruction",
        ],
        "",
    )

    return str(value).strip()


def extract_choices(
    row: dict[str, Any],
) -> list[Any]:
    value = first_present(
        row,
        [
            "choices",
            "options",
            "answer_choices",
        ],
        [],
    )

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        return [
            {
                "label": key,
                "text": item,
            }
            for key, item in value.items()
        ]

    return [value]


def is_successful_prediction(
    row: dict[str, Any],
) -> bool:
    status = str(
        row.get(
            "status",
            row.get(
                "prediction_status",
                "",
            ),
        )
    ).strip().lower()

    prediction = str(
        row.get("prediction", "")
    ).strip()

    return (
        status == "success"
        and bool(prediction)
    )


def choose_better_prediction(
    current: dict[str, Any] | None,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """
    Prefer:
    1. successful prediction
    2. later row in the file
    """

    if current is None:
        return candidate

    current_success = is_successful_prediction(
        current
    )
    candidate_success = is_successful_prediction(
        candidate
    )

    if candidate_success:
        return candidate

    if not current_success:
        return candidate

    return current


def build_prediction_maps(
    rows: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    """
    Build two prediction lookup maps.

    Main lookup:
        pilot_id

    Backup lookup:
        sample_id / id / source_id / original_id
    """

    by_pilot_id: dict[
        str,
        dict[str, Any],
    ] = {}

    by_sample_id: dict[
        str,
        dict[str, Any],
    ] = {}

    for row in rows:
        pilot_id = normalize_id(
            row.get("pilot_id")
        )

        if pilot_id:
            by_pilot_id[pilot_id] = (
                choose_better_prediction(
                    by_pilot_id.get(pilot_id),
                    row,
                )
            )

        for key in [
            "sample_id",
            "id",
            "source_id",
            "original_id",
        ]:
            sample_id = normalize_id(
                row.get(key)
            )

            if not sample_id:
                continue

            by_sample_id[sample_id] = (
                choose_better_prediction(
                    by_sample_id.get(sample_id),
                    row,
                )
            )

    return by_pilot_id, by_sample_id


def find_prediction_row(
    benchmark_row: dict[str, Any],
    by_pilot_id: dict[
        str,
        dict[str, Any],
    ],
    by_sample_id: dict[
        str,
        dict[str, Any],
    ],
) -> tuple[dict[str, Any] | None, str]:
    pilot_id = normalize_id(
        benchmark_row.get("pilot_id")
    )

    if (
        pilot_id
        and pilot_id in by_pilot_id
    ):
        return (
            by_pilot_id[pilot_id],
            "pilot_id",
        )

    for key in [
        "sample_id",
        "id",
        "source_id",
        "original_id",
    ]:
        sample_id = normalize_id(
            benchmark_row.get(key)
        )

        if (
            sample_id
            and sample_id in by_sample_id
        ):
            return (
                by_sample_id[sample_id],
                key,
            )

    return None, "unmatched"


def infer_model_key(
    path: Path,
    rows: list[dict[str, Any]],
) -> str:
    for row in rows:
        model_key = normalize_id(
            row.get("model_key")
        )

        if model_key:
            return model_key

    known_suffixes = [
        "_pilot_250_predictions",
        "_predictions",
        "_prediction",
    ]

    stem = path.stem

    for suffix in known_suffixes:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]

    return stem


def build_merged_row(
    benchmark_row: dict[str, Any],
    prediction_row: dict[str, Any] | None,
    model_key: str,
    prediction_file: Path,
    match_method: str,
) -> dict[str, Any]:
    """
    Preserve every benchmark field and append prediction metadata.
    """

    merged_row = dict(benchmark_row)

    pilot_id = normalize_id(
        benchmark_row.get("pilot_id")
    )

    sample_id = normalize_id(
        first_present(
            benchmark_row,
            [
                "sample_id",
                "id",
                "source_id",
                "original_id",
            ],
            pilot_id,
        )
    )

    reference_answer = (
        extract_reference_answer(
            benchmark_row
        )
    )

    choices = extract_choices(
        benchmark_row
    )

    if prediction_row is None:
        prediction_row = {}

    status = str(
        first_present(
            prediction_row,
            [
                "status",
                "prediction_status",
            ],
            "missing",
        )
    ).strip().lower()

    prediction = str(
        prediction_row.get(
            "prediction",
            "",
        )
    ).strip()

    if status == "success" and not prediction:
        status = "failed"

    merged_row.update(
        {
            # Stable identifiers
            "pilot_id": pilot_id,
            "sample_id": sample_id,

            # Normalize important benchmark fields
            "dataset_name": first_present(
                benchmark_row,
                [
                    "dataset_name",
                    "dataset",
                    "source_dataset",
                ],
                "unknown",
            ),
            "question": extract_question(
                benchmark_row
            ),
            "choices": choices,
            "answer": first_present(
                benchmark_row,
                [
                    "answer",
                    "reference_answer",
                    "gold_answer",
                    "ground_truth",
                ],
                reference_answer,
            ),
            "reference_answer": (
                reference_answer
            ),
            "task_type": first_present(
                benchmark_row,
                ["task_type"],
                "unknown",
            ),
            "domain": first_present(
                benchmark_row,
                ["domain"],
                "unknown",
            ),
            "ability": first_present(
                benchmark_row,
                ["ability", "abilities"],
                [],
            ),
            "difficulty": first_present(
                benchmark_row,
                ["difficulty"],
                "unknown",
            ),
            "image_type": first_present(
                benchmark_row,
                ["image_type"],
                None,
            ),
            "answer_type": first_present(
                benchmark_row,
                ["answer_type"],
                None,
            ),

            # Target model information
            "model_key": first_present(
                prediction_row,
                ["model_key"],
                model_key,
            ),
            "model_id": prediction_row.get(
                "model_id"
            ),
            "provider": prediction_row.get(
                "provider"
            ),

            # Prediction result
            "prediction": prediction,
            "status": status,
            "prediction_status": status,
            "error": first_present(
                prediction_row,
                [
                    "error",
                    "prediction_error",
                ],
                None,
            ),
            "prediction_error": (
                first_present(
                    prediction_row,
                    [
                        "error",
                        "prediction_error",
                    ],
                    None,
                )
            ),

            # Runtime information
            "latency_seconds": (
                prediction_row.get(
                    "latency_seconds"
                )
            ),
            "input_tokens": (
                prediction_row.get(
                    "input_tokens"
                )
            ),
            "output_tokens": (
                prediction_row.get(
                    "output_tokens"
                )
            ),

            # Traceability
            "prediction_match_method": (
                match_method
            ),
            "prediction_file": (
                prediction_file.name
            ),
        }
    )

    return merged_row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge benchmark references with "
            "model prediction files."
        )
    )

    parser.add_argument(
        "--pilot-file",
        type=Path,
        default=DEFAULT_PILOT_FILE,
        help=(
            "Reference benchmark JSONL file. "
            "The name is kept for backward compatibility."
        ),
    )

    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=DEFAULT_PREDICTION_DIR,
        help=(
            "Directory containing model prediction JSONL files."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Merged judging-input JSONL file.",
    )

    args = parser.parse_args()

    benchmark_path = (
        args.pilot_file.resolve()
    )
    prediction_dir = (
        args.prediction_dir.resolve()
    )
    output_path = args.output.resolve()

    benchmark_rows = read_jsonl(
        benchmark_path
    )

    if not benchmark_rows:
        raise ValueError(
            f"Benchmark file is empty: "
            f"{benchmark_path}"
        )

    benchmark_pilot_ids: set[str] = set()

    for row in benchmark_rows:
        pilot_id = normalize_id(
            row.get("pilot_id")
        )

        if pilot_id:
            if pilot_id in benchmark_pilot_ids:
                raise ValueError(
                    "Duplicate pilot_id in benchmark: "
                    f"{pilot_id}"
                )

            benchmark_pilot_ids.add(
                pilot_id
            )

    if not prediction_dir.exists():
        raise FileNotFoundError(
            "Prediction directory does not exist: "
            f"{prediction_dir}"
        )

    prediction_files = sorted(
        path
        for path in prediction_dir.glob(
            "*.jsonl"
        )
        if "prediction" in path.name.lower()
    )

    if not prediction_files:
        raise FileNotFoundError(
            "No prediction files found in: "
            f"{prediction_dir}"
        )

    merged_rows: list[
        dict[str, Any]
    ] = []

    print("=" * 72)
    print("Building judging input")
    print("=" * 72)
    print(
        "Benchmark samples:",
        len(benchmark_rows),
    )
    print(
        "Prediction files:",
        len(prediction_files),
    )

    for prediction_file in prediction_files:
        prediction_rows = read_jsonl(
            prediction_file
        )

        model_key = infer_model_key(
            prediction_file,
            prediction_rows,
        )

        (
            prediction_by_pilot_id,
            prediction_by_sample_id,
        ) = build_prediction_maps(
            prediction_rows
        )

        success_count = 0
        failed_count = 0
        unmatched_count = 0

        for benchmark_row in benchmark_rows:
            (
                prediction_row,
                match_method,
            ) = find_prediction_row(
                benchmark_row=benchmark_row,
                by_pilot_id=(
                    prediction_by_pilot_id
                ),
                by_sample_id=(
                    prediction_by_sample_id
                ),
            )

            merged_row = build_merged_row(
                benchmark_row=benchmark_row,
                prediction_row=prediction_row,
                model_key=model_key,
                prediction_file=prediction_file,
                match_method=match_method,
            )

            if prediction_row is None:
                unmatched_count += 1

            if (
                merged_row.get("status")
                == "success"
                and merged_row.get(
                    "prediction"
                )
            ):
                success_count += 1
            else:
                failed_count += 1

            merged_rows.append(
                merged_row
            )

        print()
        print("Model:", model_key)
        print(
            "  Prediction rows:",
            len(prediction_rows),
        )
        print(
            "  Success:",
            success_count,
        )
        print(
            "  Missing or failed:",
            failed_count,
        )
        print(
            "  Unmatched:",
            unmatched_count,
        )

    write_jsonl(
        output_path,
        merged_rows,
    )

    print()
    print("=" * 72)
    print("Done")
    print("=" * 72)
    print(
        "Output rows:",
        len(merged_rows),
    )
    print(
        "Output:",
        output_path,
    )


if __name__ == "__main__":
    main()