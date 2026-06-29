#!/usr/bin/env python3
"""
Build a fixed 250-sample pilot set for evaluation-value estimation.

Pilot composition:
- QCalEval: 50
- ScienceQA: 50
- ChartQA: 50
- PlotQA: 50
- MathVista: 50

The script attempts to preserve task-type and difficulty diversity
within each dataset using deterministic round-robin sampling.

Outputs:
- data/value_pilot/pilot_250.jsonl
- data/value_pilot/pilot_250_summary.json
- data/value_pilot/pilot_250_ids.txt
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "academic_5_merged.jsonl"
)

OUTPUT_JSONL_PATH = (
    PROJECT_ROOT
    / "data"
    / "value_pilot"
    / "pilot_250.jsonl"
)

OUTPUT_SUMMARY_PATH = (
    PROJECT_ROOT
    / "data"
    / "value_pilot"
    / "pilot_250_summary.json"
)

OUTPUT_IDS_PATH = (
    PROJECT_ROOT
    / "data"
    / "value_pilot"
    / "pilot_250_ids.txt"
)

DATASET_QUOTAS = {
    "QCalEval": 50,
    "ScienceQA": 50,
    "ChartQA": 50,
    "PlotQA": 50,
    "MathVista": 50,
}

RANDOM_SEED = 42


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL records."""
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                ) from error

            records.append(item)

    return records


def normalize_scalar(
    value: Any,
    fallback: str = "unknown",
) -> str:
    """Normalize a metadata value."""
    if value is None:
        return fallback

    text = str(value).strip()

    return text if text else fallback


def normalize_ability(value: Any) -> list[str]:
    """Normalize ability into a list of strings."""
    if value is None:
        return []

    if isinstance(value, list):
        return [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

    text = str(value).strip()

    if not text:
        return []

    return [text]


def build_group_key(
    item: dict[str, Any],
) -> tuple[str, str]:
    """
    Group by task type and difficulty.

    This helps the pilot include multiple task and difficulty groups
    instead of selecting only the most common category.
    """
    task_type = normalize_scalar(
        item.get("task_type")
    )

    difficulty = normalize_scalar(
        item.get("difficulty")
    )

    return task_type, difficulty


def deterministic_shuffle(
    records: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    """Return a deterministically shuffled copy."""
    copied = list(records)
    random.Random(seed).shuffle(copied)
    return copied


def round_robin_sample(
    records: list[dict[str, Any]],
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """
    Select samples across task/difficulty groups using round robin.

    The method:
    1. Groups records by (task_type, difficulty).
    2. Shuffles every group deterministically.
    3. Takes one record from each group repeatedly.
    4. Fills any remaining quota from unused records.
    """
    if len(records) < sample_size:
        raise ValueError(
            f"Requested {sample_size} samples, "
            f"but only {len(records)} records are available."
        )

    grouped: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)

    for item in records:
        grouped[build_group_key(item)].append(item)

    group_keys = sorted(grouped.keys())

    for group_index, key in enumerate(group_keys):
        grouped[key] = deterministic_shuffle(
            grouped[key],
            seed + group_index,
        )

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    group_positions = {
        key: 0
        for key in group_keys
    }

    while len(selected) < sample_size:
        added_in_round = False

        for key in group_keys:
            position = group_positions[key]
            group_records = grouped[key]

            if position >= len(group_records):
                continue

            item = group_records[position]
            group_positions[key] += 1

            sample_id = normalize_scalar(
                item.get("id"),
                fallback="",
            )

            if sample_id and sample_id in selected_ids:
                continue

            selected.append(item)

            if sample_id:
                selected_ids.add(sample_id)

            added_in_round = True

            if len(selected) >= sample_size:
                break

        if not added_in_round:
            break

    if len(selected) < sample_size:
        remaining = deterministic_shuffle(
            records,
            seed + 10_000,
        )

        for item in remaining:
            sample_id = normalize_scalar(
                item.get("id"),
                fallback="",
            )

            if sample_id and sample_id in selected_ids:
                continue

            selected.append(item)

            if sample_id:
                selected_ids.add(sample_id)

            if len(selected) >= sample_size:
                break

    if len(selected) != sample_size:
        raise RuntimeError(
            f"Sampling failed: expected {sample_size}, "
            f"got {len(selected)}."
        )

    return selected


def add_pilot_metadata(
    item: dict[str, Any],
    pilot_index: int,
) -> dict[str, Any]:
    """Add stable pilot metadata without removing original fields."""
    output = dict(item)

    output["pilot_id"] = f"pilot_{pilot_index:04d}"
    output["pilot_split"] = "value_estimation_pilot"
    output["pilot_version"] = "v1"
    output["evaluation_value"] = None
    output["pilot_accuracy"] = None
    output["correct_model_count"] = None
    output["valid_model_count"] = None

    return output


def validate_selected_records(
    records: list[dict[str, Any]],
) -> None:
    """Validate critical fields for later model evaluation."""
    duplicate_ids: list[str] = []
    seen_ids: set[str] = set()

    missing_question = 0
    missing_answer = 0
    missing_image = 0

    for item in records:
        sample_id = normalize_scalar(
            item.get("id"),
            fallback="",
        )

        if sample_id:
            if sample_id in seen_ids:
                duplicate_ids.append(sample_id)

            seen_ids.add(sample_id)

        if not normalize_scalar(
            item.get("question"),
            fallback="",
        ):
            missing_question += 1

        if not normalize_scalar(
            item.get("answer"),
            fallback="",
        ):
            missing_answer += 1

        if not normalize_scalar(
            item.get("image"),
            fallback="",
        ):
            missing_image += 1

    if duplicate_ids:
        raise ValueError(
            f"Duplicate sample IDs detected: "
            f"{duplicate_ids[:10]}"
        )

    print("\nPilot validation:")
    print(f"Duplicate IDs: {len(duplicate_ids)}")
    print(f"Missing questions: {missing_question}")
    print(f"Missing answers: {missing_answer}")
    print(f"Missing image paths: {missing_image}")


def build_summary(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build summary statistics for the pilot set."""
    dataset_counter: Counter[str] = Counter()
    domain_counter: Counter[str] = Counter()
    task_counter: Counter[str] = Counter()
    difficulty_counter: Counter[str] = Counter()
    image_type_counter: Counter[str] = Counter()
    ability_counter: Counter[str] = Counter()

    for item in records:
        dataset_counter[
            normalize_scalar(item.get("dataset_name"))
        ] += 1

        domain_counter[
            normalize_scalar(item.get("domain"))
        ] += 1

        task_counter[
            normalize_scalar(item.get("task_type"))
        ] += 1

        difficulty_counter[
            normalize_scalar(item.get("difficulty"))
        ] += 1

        image_type_counter[
            normalize_scalar(item.get("image_type"))
        ] += 1

        ability_counter.update(
            normalize_ability(item.get("ability"))
        )

    return {
        "pilot_version": "v1",
        "random_seed": RANDOM_SEED,
        "total_samples": len(records),
        "dataset_distribution": dict(
            dataset_counter.most_common()
        ),
        "domain_distribution": dict(
            domain_counter.most_common()
        ),
        "task_distribution": dict(
            task_counter.most_common()
        ),
        "difficulty_distribution": dict(
            difficulty_counter.most_common()
        ),
        "image_type_distribution": dict(
            image_type_counter.most_common()
        ),
        "ability_distribution": dict(
            ability_counter.most_common()
        ),
    }


def main() -> None:
    records = load_jsonl(INPUT_PATH)

    print("=" * 72)
    print("Building EvalAgent value-estimation pilot")
    print("=" * 72)
    print(f"Source records: {len(records)}")
    print(f"Random seed: {RANDOM_SEED}")

    records_by_dataset: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for item in records:
        dataset_name = normalize_scalar(
            item.get("dataset_name")
        )

        records_by_dataset[dataset_name].append(item)

    selected_records: list[dict[str, Any]] = []

    for dataset_index, (
        dataset_name,
        quota,
    ) in enumerate(DATASET_QUOTAS.items()):
        dataset_records = records_by_dataset.get(
            dataset_name,
            [],
        )

        print(
            f"\n[{dataset_name}] "
            f"available={len(dataset_records)}, quota={quota}"
        )

        if len(dataset_records) < quota:
            raise ValueError(
                f"{dataset_name} has only "
                f"{len(dataset_records)} records, "
                f"fewer than quota {quota}."
            )

        dataset_sample = round_robin_sample(
            records=dataset_records,
            sample_size=quota,
            seed=RANDOM_SEED + dataset_index * 100,
        )

        selected_records.extend(dataset_sample)

    final_records = [
        add_pilot_metadata(
            item=item,
            pilot_index=index,
        )
        for index, item in enumerate(
            selected_records,
            start=1,
        )
    ]

    validate_selected_records(final_records)

    summary = build_summary(final_records)

    OUTPUT_JSONL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSONL_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        for item in final_records:
            file.write(
                json.dumps(
                    item,
                    ensure_ascii=False,
                )
                + "\n"
            )

    OUTPUT_SUMMARY_PATH.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    OUTPUT_IDS_PATH.write_text(
        "\n".join(
            normalize_scalar(item.get("id"))
            for item in final_records
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("Pilot construction completed")
    print("=" * 72)
    print(f"Total selected: {len(final_records)}")
    print(f"Pilot file: {OUTPUT_JSONL_PATH}")
    print(f"Summary file: {OUTPUT_SUMMARY_PATH}")
    print(f"ID file: {OUTPUT_IDS_PATH}")

    print("\nDataset distribution:")

    for dataset_name, count in summary[
        "dataset_distribution"
    ].items():
        print(f"- {dataset_name}: {count}")


if __name__ == "__main__":
    main()