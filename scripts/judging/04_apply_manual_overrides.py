#!/usr/bin/env python3
"""
Apply manually reviewed label overrides to LLM-judged results.

Default input:
    data/judging/pilot_250_judged.jsonl

Manual overrides:
    data/judging/manual_overrides.jsonl

Default output:
    data/judging/pilot_250_final_judged.jsonl

Override format:

Correct or incorrect:
{
  "pilot_id": "pilot_0005",
  "model_key": "glm_vision",
  "is_correct": 1,
  "reason": "Manual review reason."
}

Exclude an individual model result:
{
  "pilot_id": "pilot_0007",
  "model_key": "glm_vision",
  "is_correct": null,
  "is_valid": 0,
  "reason": "Reference answer is ambiguous."
}

Exclude an entire pilot sample:
{
  "pilot_id": "pilot_0007",
  "model_key": "*",
  "is_correct": null,
  "is_valid": 0,
  "reason": "Reference answer is ambiguous for this sample."
}
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data/judging/pilot_250_judged.jsonl"
)

DEFAULT_OVERRIDES_FILE = (
    PROJECT_ROOT
    / "data/judging/manual_overrides.jsonl"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/judging/pilot_250_final_judged.jsonl"
)


def read_jsonl(
    path: Path,
    allow_missing: bool = False,
) -> list[dict[str, Any]]:
    """Read a JSONL file."""
    if not path.exists():
        if allow_missing:
            return []

        raise FileNotFoundError(
            f"File does not exist: {path}"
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
                    f"Each line must be a JSON object: "
                    f"{path}, line {line_number}"
                )

            rows.append(value)

    return rows


def write_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write rows to a JSONL file."""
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


def parse_override_label(
    value: Any,
) -> int | None:
    """Normalize override labels to 1, 0, or None."""
    if value is None:
        return None

    if isinstance(value, bool):
        return int(value)

    if value in {
        0,
        1,
        "0",
        "1",
    }:
        return int(value)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized == "true":
            return 1

        if normalized == "false":
            return 0

        if normalized in {
            "null",
            "none",
            "exclude",
            "ambiguous",
        }:
            return None

    raise ValueError(
        "Override is_correct must be 1, 0, true, "
        "false, null, or omitted."
    )


def validate_overrides(
    overrides: list[dict[str, Any]],
) -> None:
    """Validate manual override records."""
    seen_keys: set[tuple[str, str]] = set()

    for index, override in enumerate(
        overrides,
        start=1,
    ):
        pilot_id = str(
            override.get(
                "pilot_id",
                "",
            )
        ).strip()

        model_key = str(
            override.get(
                "model_key",
                "",
            )
        ).strip()

        if not pilot_id:
            raise ValueError(
                f"Override {index} is missing pilot_id."
            )

        if not model_key:
            raise ValueError(
                f"Override {index} is missing model_key."
            )

        key = (
            pilot_id,
            model_key,
        )

        if key in seen_keys:
            raise ValueError(
                "Duplicate override for "
                f"{pilot_id} / {model_key}."
            )

        seen_keys.add(key)

        if "is_correct" in override:
            parse_override_label(
                override.get("is_correct")
            )


def apply_override(
    row: dict[str, Any],
    override: dict[str, Any],
) -> dict[str, Any]:
    """Apply one override to one judged row."""
    output = dict(row)

    new_label = parse_override_label(
        override.get("is_correct")
    )

    new_is_valid = override.get(
        "is_valid"
    )

    if new_is_valid is None:
        new_is_valid = (
            0
            if new_label is None
            else 1
        )

    new_is_valid = int(
        bool(new_is_valid)
    )

    output.update(
        {
            "pre_override_is_correct": row.get(
                "is_correct"
            ),
            "pre_override_is_valid": row.get(
                "is_valid"
            ),
            "pre_override_judge_method": row.get(
                "judge_method"
            ),
            "pre_override_judge_reason": row.get(
                "judge_reason"
            ),
            "is_correct": new_label,
            "is_valid": new_is_valid,
            "judge_method": "manual_override",
            "judge_confidence": 1.0,
            "judge_reason": str(
                override.get(
                    "reason",
                    "Manually reviewed override.",
                )
            ).strip(),
            "needs_llm_judge": False,
            "manual_override": True,
        }
    )

    if override.get("reviewer") is not None:
        output["manual_reviewer"] = (
            override.get("reviewer")
        )

    if override.get("reviewed_at") is not None:
        output["manual_reviewed_at"] = (
            override.get("reviewed_at")
        )

    return output


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="LLM-judged JSONL file.",
    )

    parser.add_argument(
        "--overrides",
        type=Path,
        default=DEFAULT_OVERRIDES_FILE,
        help="Manual overrides JSONL file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Final judged JSONL output.",
    )

    args = parser.parse_args()

    input_path = args.input.resolve()
    overrides_path = args.overrides.resolve()
    output_path = args.output.resolve()

    rows = read_jsonl(input_path)

    overrides = read_jsonl(
        overrides_path,
        allow_missing=True,
    )

    validate_overrides(overrides)

    exact_overrides: dict[
        tuple[str, str],
        dict[str, Any],
    ] = {}

    pilot_overrides: dict[
        str,
        dict[str, Any],
    ] = {}

    for override in overrides:
        pilot_id = str(
            override["pilot_id"]
        ).strip()

        model_key = str(
            override["model_key"]
        ).strip()

        if model_key == "*":
            pilot_overrides[
                pilot_id
            ] = override

        else:
            exact_overrides[
                (
                    pilot_id,
                    model_key,
                )
            ] = override

    output_rows: list[
        dict[str, Any]
    ] = []

    matched_exact: set[
        tuple[str, str]
    ] = set()

    matched_pilot: set[str] = set()

    override_count = 0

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

        exact_key = (
            pilot_id,
            model_key,
        )

        override: dict[
            str,
            Any,
        ] | None = None

        if exact_key in exact_overrides:
            override = exact_overrides[
                exact_key
            ]

            matched_exact.add(
                exact_key
            )

        elif pilot_id in pilot_overrides:
            override = pilot_overrides[
                pilot_id
            ]

            matched_pilot.add(
                pilot_id
            )

        if override is not None:
            output_row = apply_override(
                row,
                override,
            )

            override_count += 1

        else:
            output_row = dict(row)

            output_row.setdefault(
                "manual_override",
                False,
            )

        output_rows.append(
            output_row
        )

    unmatched_exact = sorted(
        set(exact_overrides)
        - matched_exact
    )

    unmatched_pilot = sorted(
        set(pilot_overrides)
        - matched_pilot
    )

    if unmatched_exact:
        formatted = ", ".join(
            f"{pilot_id}/{model_key}"
            for pilot_id, model_key
            in unmatched_exact
        )

        raise ValueError(
            "The following exact overrides did not "
            f"match any input row: {formatted}"
        )

    if unmatched_pilot:
        formatted = ", ".join(
            unmatched_pilot
        )

        raise ValueError(
            "The following pilot-level overrides did "
            f"not match any input row: {formatted}"
        )

    write_jsonl(
        output_path,
        output_rows,
    )

    label_counts = Counter(
        row.get("is_correct")
        for row in output_rows
        if row.get("is_valid") == 1
    )

    invalid_count = sum(
        row.get("is_valid") != 1
        for row in output_rows
    )

    pending_count = sum(
        bool(
            row.get(
                "needs_llm_judge"
            )
        )
        for row in output_rows
    )

    print("=" * 72)
    print("Manual overrides applied")
    print("=" * 72)
    print(
        "Input rows:",
        len(rows),
    )
    print(
        "Override definitions:",
        len(overrides),
    )
    print(
        "Rows overridden:",
        override_count,
    )
    print(
        "Final correct:",
        label_counts.get(1, 0),
    )
    print(
        "Final incorrect:",
        label_counts.get(0, 0),
    )
    print(
        "Invalid or excluded:",
        invalid_count,
    )
    print(
        "Still pending:",
        pending_count,
    )
    print(
        "Output:",
        output_path,
    )


if __name__ == "__main__":
    main()