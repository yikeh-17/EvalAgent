#!/usr/bin/env python3
"""
Shared utilities for pilot model evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Resolve a project-relative or absolute path."""
    file_path = Path(path).expanduser()

    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path

    return file_path.resolve()


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file."""
    file_path = resolve_path(path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"JSON file not found: {file_path}"
        )

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def load_jsonl(
    path: str | Path,
) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    file_path = resolve_path(path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"JSONL file not found: {file_path}"
        )

    records: list[dict[str, Any]] = []

    with file_path.open(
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
                records.append(
                    json.loads(line)
                )
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line "
                    f"{line_number}: {error}"
                ) from error

    return records


def append_jsonl(
    path: str | Path,
    record: dict[str, Any],
) -> None:
    """Append one JSON record to a JSONL file."""
    file_path = resolve_path(path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with file_path.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
            )
            + "\n"
        )


def load_completed_pilot_ids(
    path: str | Path,
) -> set[str]:
    """Load successfully completed pilot IDs for resume support."""
    file_path = resolve_path(path)

    if not file_path.exists():
        return set()

    completed: set[str] = set()

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            if item.get("status") == "success":
                pilot_id = str(
                    item.get("pilot_id", "")
                ).strip()

                if pilot_id:
                    completed.add(pilot_id)

    return completed


def find_model_config(
    config_data: dict[str, Any],
    model_key: str,
) -> dict[str, Any]:
    """Find one model configuration by model_key."""
    models = config_data.get("models", [])

    for model in models:
        if model.get("model_key") == model_key:
            return model

    raise KeyError(
        f"Model key not found: {model_key}"
    )


def get_image_path(
    sample: dict[str, Any],
) -> Path:
    """Get the local image path from one pilot sample."""
    image_value = (
        sample.get("image")
        or sample.get("image_path")
    )

    if not image_value:
        raise ValueError(
            f"Sample {sample.get('pilot_id')} "
            f"does not contain an image path."
        )

    image_path = Path(
        str(image_value)
    ).expanduser()

    if not image_path.is_absolute():
        image_path = (
            PROJECT_ROOT / image_path
        )

    image_path = image_path.resolve()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    return image_path


def build_prompt(
    sample: dict[str, Any],
    common_prompt: str,
) -> str:
    """Build the unified model prompt."""
    question = str(
        sample.get("question", "")
    ).strip()

    if not question:
        raise ValueError(
            f"Sample {sample.get('pilot_id')} "
            f"has an empty question."
        )

    choices = sample.get("choices", [])

    prompt_parts = [
        common_prompt.strip(),
        "",
        f"Question: {question}",
    ]

    if isinstance(choices, list) and choices:
        prompt_parts.append("")
        prompt_parts.append("Choices:")

        for index, choice in enumerate(
            choices,
            start=1,
        ):
            prompt_parts.append(
                f"{index}. {choice}"
            )

    return "\n".join(prompt_parts).strip()
