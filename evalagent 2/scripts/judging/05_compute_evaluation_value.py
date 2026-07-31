#!/usr/bin/env python3
"""
Compute sample-level evaluation value from model correctness labels.

For each pilot sample:

    p_i = number of correct model predictions
          / number of valid model predictions

    V_i = 4 * p_i * (1 - p_i)

Interpretation:
- V_i = 0 when every valid model is correct.
- V_i = 0 when every valid model is incorrect.
- V_i = 1 when half of the valid models are correct.

Default input:
    data/judging/pilot_250_final_judged.jsonl

Outputs:
    data/evaluation_value/pilot_250_evaluation_value.jsonl
    data/evaluation_value/pilot_250_evaluation_value_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data/judging/pilot_250_final_judged.jsonl"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/evaluation_value/"
    "pilot_250_evaluation_value.jsonl"
)

DEFAULT_SUMMARY_FILE = (
    PROJECT_ROOT
    / "data/evaluation_value/"
    "pilot_250_evaluation_value_summary.json"
)


def read_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    """Read a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Input file does not exist: {path}"
        )

    rows: list[dict[str, Any]] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                value = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, "
                    f"line {line_number}: {error}"
                ) from error

            if not isinstance(value, dict):
                raise ValueError(
                    f"Line {line_number} is not "
                    "a JSON object."
                )

            rows.append(value)

    return rows


def write_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write rows to JSONL."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_json(
    path: Path,
    value: dict[str, Any],
) -> None:
    """Write a formatted JSON file."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def safe_mean(
    values: list[float],
) -> float | None:
    if not values:
        return None

    return float(mean(values))


def safe_median(
    values: list[float],
) -> float | None:
    if not values:
        return None

    return float(median(values))


def rounded(
    value: float | None,
    digits: int = 6,
) -> float | None:
    if value is None:
        return None

    return round(
        float(value),
        digits,
    )


def get_dataset_name(
    row: dict[str, Any],
) -> str:
    """Read the dataset name from common field variants."""
    for key in (
        "dataset_name",
        "dataset",
        "source_dataset",
    ):
        value = row.get(key)

        if value is not None:
            text = str(value).strip()

            if text:
                return text

    return "unknown"


def validate_rows(
    rows: list[dict[str, Any]],
) -> None:
    """Validate final judged rows."""
    seen: set[
        tuple[str, str]
    ] = set()

    pending_rows: list[
        tuple[str, str]
    ] = []

    invalid_labels: list[
        tuple[str, str, Any]
    ] = []

    for row in rows:
        pilot_id = str(
            row.get(
                "pilot_id",
                "",
            )
        ).strip()

        model_key = str(
            row.get(
                "model_key",
                "",
            )
        ).strip()

        if not pilot_id:
            raise ValueError(
                "A row is missing pilot_id."
            )

        if not model_key:
            raise ValueError(
                f"{pilot_id} is missing model_key."
            )

        key = (
            pilot_id,
            model_key,
        )

        if key in seen:
            raise ValueError(
                "Duplicate judged row for "
                f"{pilot_id} / {model_key}."
            )

        seen.add(key)

        if row.get(
            "needs_llm_judge"
        ):
            pending_rows.append(key)

        if row.get(
            "is_valid"
        ) == 1:
            label = row.get(
                "is_correct"
            )

            if label not in {
                0,
                1,
            }:
                invalid_labels.append(
                    (
                        pilot_id,
                        model_key,
                        label,
                    )
                )

    if pending_rows:
        preview = ", ".join(
            f"{pilot_id}/{model_key}"
            for pilot_id, model_key
            in pending_rows[:10]
        )

        raise ValueError(
            "Some rows still require LLM judging: "
            f"{preview}"
        )

    if invalid_labels:
        preview = ", ".join(
            f"{pilot_id}/{model_key}={label}"
            for pilot_id, model_key, label
            in invalid_labels[:10]
        )

        raise ValueError(
            "Valid rows must have is_correct equal "
            f"to 0 or 1: {preview}"
        )


def build_sample_value(
    pilot_id: str,
    pilot_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute p_i and V_i for one pilot sample."""
    first_row = pilot_rows[0]

    valid_rows = [
        row
        for row in pilot_rows
        if (
            row.get("is_valid") == 1
            and row.get("is_correct")
            in {
                0,
                1,
            }
        )
    ]

    excluded_rows = [
        row
        for row in pilot_rows
        if row not in valid_rows
    ]

    valid_model_count = len(
        valid_rows
    )

    correct_model_count = sum(
        int(
            row["is_correct"]
        )
        for row in valid_rows
    )

    incorrect_model_count = (
        valid_model_count
        - correct_model_count
    )

    if valid_model_count > 0:
        pass_rate = (
            correct_model_count
            / valid_model_count
        )

        evaluation_value = (
            4.0
            * pass_rate
            * (
                1.0
                - pass_rate
            )
        )

    else:
        pass_rate = None
        evaluation_value = None

    model_results = {
        str(
            row.get("model_key")
        ): {
            "is_valid": row.get(
                "is_valid"
            ),
            "is_correct": row.get(
                "is_correct"
            ),
            "judge_method": row.get(
                "judge_method"
            ),
            "judge_confidence": row.get(
                "judge_confidence"
            ),
        }
        for row in pilot_rows
    }

    sample = {
        "pilot_id": pilot_id,
        "source_id": first_row.get(
            "source_id",
            first_row.get("id"),
        ),
        "dataset_name": get_dataset_name(
            first_row
        ),
        "question": first_row.get(
            "question"
        ),
        "reference_answer": first_row.get(
            "reference_answer"
        ),
        "task_type": first_row.get(
            "task_type"
        ),
        "image_type": first_row.get(
            "image_type"
        ),
        "domain": first_row.get(
            "domain"
        ),
        "difficulty": first_row.get(
            "difficulty"
        ),
        "total_model_count": len(
            pilot_rows
        ),
        "valid_model_count": (
            valid_model_count
        ),
        "excluded_model_count": len(
            excluded_rows
        ),
        "correct_model_count": (
            correct_model_count
        ),
        "incorrect_model_count": (
            incorrect_model_count
        ),
        "pass_rate": rounded(
            pass_rate
        ),
        "p_i": rounded(
            pass_rate
        ),
        "evaluation_value": rounded(
            evaluation_value
        ),
        "V_i": rounded(
            evaluation_value
        ),
        "model_results": model_results,
    }

    return sample


def build_group_summary(
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build statistics for one sample group."""
    valid_samples = [
        sample
        for sample in samples
        if (
            sample.get(
                "evaluation_value"
            )
            is not None
        )
    ]

    values = [
        float(
            sample[
                "evaluation_value"
            ]
        )
        for sample in valid_samples
    ]

    pass_rates = [
        float(
            sample[
                "pass_rate"
            ]
        )
        for sample in valid_samples
        if sample.get(
            "pass_rate"
        )
        is not None
    ]

    value_distribution = Counter(
        str(
            sample.get(
                "evaluation_value"
            )
        )
        for sample in valid_samples
    )

    valid_model_distribution = Counter(
        int(
            sample.get(
                "valid_model_count",
                0,
            )
        )
        for sample in samples
    )

    return {
        "sample_count": len(samples),
        "valid_value_sample_count": len(
            valid_samples
        ),
        "excluded_sample_count": (
            len(samples)
            - len(valid_samples)
        ),
        "mean_pass_rate": rounded(
            safe_mean(pass_rates)
        ),
        "median_pass_rate": rounded(
            safe_median(pass_rates)
        ),
        "mean_evaluation_value": rounded(
            safe_mean(values)
        ),
        "median_evaluation_value": rounded(
            safe_median(values)
        ),
        "min_evaluation_value": rounded(
            min(values)
            if values
            else None
        ),
        "max_evaluation_value": rounded(
            max(values)
            if values
            else None
        ),
        "high_value_sample_count": sum(
            value >= 0.75
            for value in values
        ),
        "zero_value_sample_count": sum(
            math.isclose(
                value,
                0.0,
                abs_tol=1e-9,
            )
            for value in values
        ),
        "evaluation_value_distribution": dict(
            sorted(
                value_distribution.items()
            )
        ),
        "valid_model_count_distribution": {
            str(key): value
            for key, value in sorted(
                valid_model_distribution.items()
            )
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()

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
        help="Sample-level value JSONL.",
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_FILE,
        help="Summary JSON output.",
    )

    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    summary_path = args.summary.resolve()

    rows = read_jsonl(
        input_path
    )

    validate_rows(rows)

    rows_by_pilot: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for row in rows:
        pilot_id = str(
            row["pilot_id"]
        ).strip()

        rows_by_pilot[
            pilot_id
        ].append(row)

    sample_values = [
        build_sample_value(
            pilot_id,
            pilot_rows,
        )
        for pilot_id, pilot_rows
        in sorted(
            rows_by_pilot.items()
        )
    ]

    write_jsonl(
        output_path,
        sample_values,
    )

    samples_by_dataset: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for sample in sample_values:
        samples_by_dataset[
            str(
                sample.get(
                    "dataset_name",
                    "unknown",
                )
            )
        ].append(sample)

    summary = {
        "input_file": str(
            input_path
        ),
        "output_file": str(
            output_path
        ),
        "formula": (
            "p_i = correct_model_count / "
            "valid_model_count; "
            "V_i = 4 * p_i * (1 - p_i)"
        ),
        "overall": build_group_summary(
            sample_values
        ),
        "by_dataset": {
            dataset_name: (
                build_group_summary(
                    dataset_samples
                )
            )
            for dataset_name, dataset_samples
            in sorted(
                samples_by_dataset.items()
            )
        },
        "top_evaluation_value_samples": [
            {
                "pilot_id": sample.get(
                    "pilot_id"
                ),
                "dataset_name": sample.get(
                    "dataset_name"
                ),
                "pass_rate": sample.get(
                    "pass_rate"
                ),
                "evaluation_value": sample.get(
                    "evaluation_value"
                ),
                "correct_model_count": sample.get(
                    "correct_model_count"
                ),
                "valid_model_count": sample.get(
                    "valid_model_count"
                ),
            }
            for sample in sorted(
                (
                    sample
                    for sample in sample_values
                    if sample.get(
                        "evaluation_value"
                    )
                    is not None
                ),
                key=lambda sample: (
                    -float(
                        sample[
                            "evaluation_value"
                        ]
                    ),
                    str(
                        sample[
                            "pilot_id"
                        ]
                    ),
                ),
            )[:20]
        ],
    }

    write_json(
        summary_path,
        summary,
    )

    overall = summary[
        "overall"
    ]

    print("=" * 72)
    print("Evaluation value computation completed")
    print("=" * 72)
    print(
        "Judged rows:",
        len(rows),
    )
    print(
        "Pilot samples:",
        len(sample_values),
    )
    print(
        "Samples with valid V_i:",
        overall[
            "valid_value_sample_count"
        ],
    )
    print(
        "Excluded samples:",
        overall[
            "excluded_sample_count"
        ],
    )
    print(
        "Mean pass rate:",
        overall[
            "mean_pass_rate"
        ],
    )
    print(
        "Mean evaluation value:",
        overall[
            "mean_evaluation_value"
        ],
    )
    print(
        "High-value samples (V_i >= 0.75):",
        overall[
            "high_value_sample_count"
        ],
    )
    print(
        "Value output:",
        output_path,
    )
    print(
        "Summary output:",
        summary_path,
    )


if __name__ == "__main__":
    main()
