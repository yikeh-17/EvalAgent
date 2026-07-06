"""
Use an LLM judge for ambiguous prediction-reference pairs.

Input:
    data/judging/pilot_250_auto_judged.jsonl

Output:
    data/judging/pilot_250_judged.jsonl

Behavior:
1. Keep automatically judged rows unchanged.
2. Send rows marked needs_llm_judge=true to an LLM judge.
3. Apply general semantic-equivalence rules.
4. Apply dataset-specific rules for PlotQA.
5. Support incremental saving and resume.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data/judging/pilot_250_auto_judged.jsonl"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/judging/pilot_250_judged.jsonl"
)

DEFAULT_BASE_URL = (
    "https://dashscope.aliyuncs.com/"
    "compatible-mode/v1"
)

DEFAULT_MODEL_ID = "qwen-plus"


def read_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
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
                rows.append(
                    json.loads(line)
                )

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, "
                    f"line {line_number}: {error}"
                ) from error

    return rows


def write_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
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


def stringify_choices(
    choices: list[Any],
) -> str:
    if not choices:
        return "None"

    lines: list[str] = []

    for index, choice in enumerate(
        choices
    ):
        default_label = chr(
            ord("A")
            + index
        )

        if isinstance(choice, dict):
            choice_label = str(
                choice.get(
                    "label",
                    choice.get(
                        "key",
                        default_label,
                    ),
                )
            ).strip()

            choice_text = str(
                choice.get(
                    "text",
                    choice.get(
                        "value",
                        choice.get(
                            "content",
                            choice,
                        ),
                    ),
                )
            ).strip()

            lines.append(
                f"{choice_label}. "
                f"{choice_text}"
            )

        else:
            lines.append(
                f"{default_label}. "
                f"{choice}"
            )

    return "\n".join(lines)


def build_dataset_specific_rules(
    row: dict[str, Any],
) -> str:
    dataset_name = str(
        row.get(
            "dataset_name",
            "",
        )
    ).strip().lower()

    question = str(
        row.get(
            "question",
            "",
        )
    ).strip().lower()

    rules: list[str] = []

    if dataset_name == "plotqa":
        if (
            "bounding box"
            in question
            or "bounding boxes"
            in question
            or "extract the underlying data"
            in question
        ):
            rules.append(
                """
PlotQA structured extraction rule:
- This task explicitly requests data series, values, and bounding boxes.
- The prediction must provide all three required components:
  1. data-series or category identities,
  2. corresponding numerical values,
  3. bounding boxes or point/bar coordinates.
- A response that only provides data values but omits bounding boxes must
  be judged incorrect.
- A response that provides generic chart-level coordinates instead of
  per-element bounding boxes must be judged incorrect.
- A response with materially incorrect value-to-series mapping, truncated
  structured output, or substantially wrong coordinates must be judged
  incorrect.
- Harmless numerical rounding is acceptable only when the series mapping
  and bounding boxes are otherwise complete and substantially correct.
""".strip()
            )

    return "\n\n".join(
        rules
    )


def build_judge_prompt(
    row: dict[str, Any],
) -> str:
    question = str(
        row.get(
            "question",
            "",
        )
    ).strip()

    choices = stringify_choices(
        row.get("choices") or []
    )

    reference = str(
        row.get(
            "reference_answer",
            "",
        )
    ).strip()

    prediction = str(
        row.get(
            "prediction",
            "",
        )
    ).strip()

    dataset_name = str(
        row.get(
            "dataset_name",
            "unknown",
        )
    ).strip()

    dataset_specific_rules = (
        build_dataset_specific_rules(
            row
        )
    )

    if not dataset_specific_rules:
        dataset_specific_rules = (
            "No additional dataset-specific rules."
        )

    return f"""
You are an impartial evaluator for a multimodal question-answering benchmark.

Determine whether the model prediction is substantively correct according to
the reference answer, original question, answer choices, and dataset-specific
requirements.

General evaluation rules:
1. Accept semantically equivalent wording.
2. Accept harmless differences in formatting, units, rounding, verbosity,
   and approximate values read from a figure.
3. For numerical or coordinate answers, accept small reasonable visual
   estimation differences unless they change the conclusion or fail an
   explicit structured-extraction requirement.
4. Additional information must not make an answer incorrect unless it
   contradicts the reference answer or changes the requested conclusion.
5. The prediction does not need to mention every reference detail unless
   the question explicitly requests multiple required components.
6. For ordinary open-ended recommendation questions, accept an answer if it
   includes the main relevant actions, even if it omits a secondary detail.
7. Reject answers when they contain a wrong central conclusion, wrong choice,
   materially wrong quantity, wrong direction, wrong entity, wrong mapping,
   or a substantive contradiction.
8. Judge correctness rather than writing quality.
9. Use the original question to decide which parts of the reference are
   essential.
10. For multiple-choice questions, numeric answers map to option positions:
    1=A, 2=B, 3=C, 4=D, 5=E, and so on.
11. A numeric option-position answer is valid only when choices are present.
12. When uncertain between correct and incorrect, prefer correct only when
    the prediction captures the main meaning without contradiction and does
    not omit an explicitly required output component.
13. Return only one JSON object. Do not use Markdown.

Dataset:
{dataset_name}

Dataset-specific rules:
{dataset_specific_rules}

Question:
{question}

Choices:
{choices}

Reference answer:
{reference}

Model prediction:
{prediction}

Return exactly one of the following JSON formats.

For a correct answer:
{{
  "is_correct": true,
  "confidence": 0.95,
  "reason": "brief explanation"
}}

For an incorrect answer:
{{
  "is_correct": false,
  "confidence": 0.95,
  "reason": "brief explanation"
}}
""".strip()


def extract_json_object(
    text: str,
) -> dict[str, Any]:
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )

        text = re.sub(
            r"\s*```$",
            "",
            text,
        )

    try:
        value = json.loads(
            text
        )

        if isinstance(
            value,
            dict,
        ):
            return value

    except json.JSONDecodeError:
        pass

    match = re.search(
        r"\{.*\}",
        text,
        flags=re.DOTALL,
    )

    if not match:
        raise ValueError(
            "No JSON object found in "
            "judge response: "
            f"{text[:300]}"
        )

    value = json.loads(
        match.group(0)
    )

    if not isinstance(
        value,
        dict,
    ):
        raise ValueError(
            "Judge response JSON is "
            "not an object."
        )

    return value


def parse_is_correct(
    raw_value: Any,
) -> int:
    if isinstance(
        raw_value,
        bool,
    ):
        return int(
            raw_value
        )

    if raw_value in {
        0,
        1,
        "0",
        "1",
    }:
        return int(
            raw_value
        )

    if isinstance(
        raw_value,
        str,
    ):
        normalized = (
            raw_value
            .strip()
            .lower()
        )

        if normalized == "true":
            return 1

        if normalized == "false":
            return 0

    raise ValueError(
        "is_correct must be "
        "true or false."
    )


def parse_confidence(
    raw_value: Any,
) -> float:
    try:
        confidence = float(
            raw_value
            if raw_value is not None
            else 0.8
        )

    except (
        TypeError,
        ValueError,
    ):
        confidence = 0.8

    return max(
        0.0,
        min(
            1.0,
            confidence,
        ),
    )


def judge_one(
    client: OpenAI,
    model_id: str,
    row: dict[str, Any],
    max_retries: int,
) -> dict[str, Any]:
    prompt = build_judge_prompt(
        row
    )

    last_error: Exception | None = None

    for attempt in range(
        1,
        max_retries + 1,
    ):
        try:
            response = (
                client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    temperature=0,
                    max_tokens=256,
                )
            )

            content = (
                response.choices[0]
                .message.content
                or ""
            )

            result = extract_json_object(
                content
            )

            is_correct = parse_is_correct(
                result.get(
                    "is_correct"
                )
            )

            confidence = parse_confidence(
                result.get(
                    "confidence"
                )
            )

            reason = str(
                result.get(
                    "reason",
                    "",
                )
            ).strip()

            output = dict(
                row
            )

            output.update(
                {
                    "is_valid": 1,
                    "is_correct": is_correct,
                    "judge_method": (
                        "llm_judge"
                    ),
                    "judge_confidence": (
                        confidence
                    ),
                    "judge_reason": reason,
                    "needs_llm_judge": False,
                    "judge_model": model_id,
                    "judge_error": None,
                }
            )

            return output

        except Exception as error:
            last_error = error

            if attempt < max_retries:
                wait_seconds = (
                    3
                    * attempt
                )

                time.sleep(
                    wait_seconds
                )

    output = dict(
        row
    )

    output.update(
        {
            "is_valid": 0,
            "is_correct": None,
            "judge_method": (
                "llm_judge_failed"
            ),
            "judge_confidence": 0.0,
            "judge_reason": (
                "LLM judge failed "
                "after retries."
            ),
            "needs_llm_judge": True,
            "judge_model": model_id,
            "judge_error": (
                f"{type(last_error).__name__}: "
                f"{last_error}"
            ),
        }
    )

    return output


def load_resume_rows(
    input_rows: list[dict[str, Any]],
    output_path: Path,
) -> list[dict[str, Any]]:
    if not output_path.exists():
        return input_rows

    existing_rows = read_jsonl(
        output_path
    )

    if len(
        existing_rows
    ) != len(
        input_rows
    ):
        print(
            "Existing output row count "
            "does not match input. "
            "Starting from input file."
        )

        return input_rows

    merged_rows: list[
        dict[str, Any]
    ] = []

    for input_row, existing_row in zip(
        input_rows,
        existing_rows,
    ):
        same_item = (
            input_row.get(
                "pilot_id"
            )
            == existing_row.get(
                "pilot_id"
            )
            and input_row.get(
                "model_key"
            )
            == existing_row.get(
                "model_key"
            )
        )

        if not same_item:
            print(
                "Existing output order "
                "does not match input. "
                "Starting from input file."
            )

            return input_rows

        existing_resolved = (
            existing_row.get(
                "judge_method"
            )
            == "llm_judge"
            and existing_row.get(
                "needs_llm_judge"
            )
            is False
            and existing_row.get(
                "is_correct"
            )
            in {
                0,
                1,
            }
        )

        if existing_resolved:
            merged_rows.append(
                existing_row
            )

        else:
            merged_rows.append(
                input_row
            )

    return merged_rows


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
    )

    parser.add_argument(
        "--model-id",
        default=os.getenv(
            "JUDGE_MODEL_ID",
            DEFAULT_MODEL_ID,
        ),
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Ignore an existing output "
            "file and judge from the "
            "original auto-judged input."
        ),
    )

    args = parser.parse_args()

    api_key = os.getenv(
        "DASHSCOPE_API_KEY"
    )

    if not api_key:
        raise RuntimeError(
            "DASHSCOPE_API_KEY "
            "is not set."
        )

    base_url = os.getenv(
        "DASHSCOPE_BASE_URL",
        DEFAULT_BASE_URL,
    )

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=120.0,
        max_retries=0,
    )

    input_path = (
        args.input.resolve()
    )

    output_path = (
        args.output.resolve()
    )

    input_rows = read_jsonl(
        input_path
    )

    if args.overwrite:
        rows = input_rows

    else:
        rows = load_resume_rows(
            input_rows,
            output_path,
        )

    pending_indices = [
        index
        for index, row in enumerate(
            rows
        )
        if row.get(
            "needs_llm_judge"
        )
    ]

    if args.limit is not None:
        pending_indices = (
            pending_indices[
                : args.limit
            ]
        )

    print("=" * 72)
    print("LLM judging")
    print("=" * 72)
    print(
        "Judge model:",
        args.model_id,
    )
    print(
        "Total input rows:",
        len(rows),
    )
    print(
        "Pending rows:",
        len(pending_indices),
    )

    for position, row_index in enumerate(
        pending_indices,
        start=1,
    ):
        row = rows[
            row_index
        ]

        pilot_id = row.get(
            "pilot_id"
        )

        model_key = row.get(
            "model_key"
        )

        judged_row = judge_one(
            client=client,
            model_id=args.model_id,
            row=row,
            max_retries=args.max_retries,
        )

        rows[
            row_index
        ] = judged_row

        print(
            f"[{position}/"
            f"{len(pending_indices)}] "
            f"{pilot_id} / {model_key}: "
            f"{judged_row.get('is_correct')} "
            f"({judged_row.get('judge_method')})"
        )

        write_jsonl(
            output_path,
            rows,
        )

    if not pending_indices:
        write_jsonl(
            output_path,
            rows,
        )

    correct_count = sum(
        row.get(
            "is_correct"
        )
        == 1
        for row in rows
    )

    incorrect_count = sum(
        row.get(
            "is_correct"
        )
        == 0
        for row in rows
    )

    unresolved_count = sum(
        row.get(
            "is_correct"
        )
        is None
        for row in rows
    )

    pending_count = sum(
        bool(
            row.get(
                "needs_llm_judge"
            )
        )
        for row in rows
    )

    print()
    print("=" * 72)
    print("LLM judging completed")
    print("=" * 72)
    print(
        "Correct:",
        correct_count,
    )
    print(
        "Incorrect:",
        incorrect_count,
    )
    print(
        "Unresolved:",
        unresolved_count,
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