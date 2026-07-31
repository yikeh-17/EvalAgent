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
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from evaluation_standards import (
    get_evaluation_standard,
    get_standard_metadata,
    normalize_dataset_name,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(
    PROJECT_ROOT / ".env",
    override=False,
)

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
JUDGE_PROMPT_VERSION = "dataset_specific_v1"
DEFAULT_JUDGE_CACHE_FILE = (
    PROJECT_ROOT
    / "data/judging/judge_cache/llm_judge_cache.jsonl"
)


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


def write_json(
    path: Path,
    value: dict[str, Any],
) -> None:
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


def append_jsonl(
    path: Path,
    row: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                row,
                ensure_ascii=False,
            )
            + "\n"
        )


def stable_hash(
    value: Any,
) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def text_hash(
    value: Any,
) -> str:
    return hashlib.sha256(
        str(value or "").encode("utf-8")
    ).hexdigest()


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
    dataset_name = normalize_dataset_name(
        row.get("dataset_name")
        or row.get("dataset")
    )

    standard = get_evaluation_standard(
        dataset_name
    )

    question = str(
        row.get(
            "question",
            "",
        )
    ).strip().lower()

    rules: list[str] = []

    rules.append(
        "\n".join(
            [
                "Dataset evaluation standard:",
                f"- evaluation_standard: {standard.get('evaluation_standard')}",
                f"- metric_name: {standard.get('metric_name')}",
                f"- metric_source: {standard.get('metric_source')}",
                f"- numeric_tolerance: {standard.get('numeric_tolerance')}",
                f"- notes: {standard.get('notes')}",
            ]
        )
    )

    if dataset_name == "ScienceQA":
        rules.append(
            """
ScienceQA rule:
- Focus on whether the final selected option matches the reference answer.
- Ignore explanation wording when the selected option is clearly correct.
""".strip()
        )

    elif dataset_name == "ChartQA":
        rules.append(
            """
ChartQA rule:
- Be tolerant of approximate numeric answers within the configured relative tolerance.
- Mark clearly wrong values, directions, categories, or chart readings incorrect.
- For text answers, use normalized semantic equivalence.
""".strip()
        )

    elif dataset_name == "PlotQA":
        rules.append(
            """
PlotQA rule:
- Focus on plot readings, trends, comparisons, and value-to-series mapping.
- Accept harmless rounding only when it does not change the requested conclusion.
""".strip()
        )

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

    elif dataset_name == "MathVista":
        rules.append(
            """
MathVista rule:
- Judge the final answer, not whether the reasoning text matches verbatim.
- For numerical answers, accept only small tolerance differences.
- For multiple-choice answers, compare the selected option or option content.
""".strip()
        )

    elif dataset_name == "QCalEval":
        rules.append(
            """
QCalEval scientific plot rubric:
- Check trend analysis, parameter extraction, experiment status, fit quality,
  and scientific reasoning against the question's requested capability.
- Open-ended explanations may be correct when they reach the same scientific
  conclusion with compatible evidence.
- Mark answers incorrect when they miss the central experimental state,
  reverse a trend, extract materially wrong parameters, or provide an
  unsupported scientific conclusion.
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


def build_cache_key(
    row: dict[str, Any],
    model_id: str,
    base_url: str,
) -> str:
    standard_metadata = get_standard_metadata(
        row
    )

    key_payload = {
        "cache_schema_version": 1,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "judge_model": model_id,
        "judge_base_url": base_url,
        "pilot_id": row.get("pilot_id"),
        "sample_id": row.get("sample_id")
        or row.get("id"),
        "dataset_name": row.get("dataset_name")
        or row.get("dataset"),
        "model_key": row.get("model_key"),
        "prediction_model_id": row.get("model_id"),
        "question_hash": text_hash(row.get("question")),
        "choices_hash": stable_hash(row.get("choices") or []),
        "reference_answer_hash": text_hash(
            row.get("reference_answer")
        ),
        "prediction_hash": text_hash(
            row.get("prediction")
        ),
        "standard_metadata": standard_metadata,
        "judge_prompt_hash": text_hash(
            build_judge_prompt(row)
        ),
    }

    return stable_hash(
        key_payload
    )


def load_judge_cache(
    path: Path,
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}

    cache: dict[str, dict[str, Any]] = {}

    with path.open(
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

            cache_key = str(
                item.get("cache_key", "")
            ).strip()

            if (
                not cache_key
                or item.get("is_correct")
                not in {0, 1}
            ):
                continue

            cache[cache_key] = item

    return cache


def apply_cached_judge(
    row: dict[str, Any],
    cache_key: str,
    cache_entry: dict[str, Any],
) -> dict[str, Any]:
    output = dict(row)
    output.update(
        get_standard_metadata(row)
    )

    output.update(
        {
            "is_valid": cache_entry.get(
                "is_valid",
                1,
            ),
            "is_correct": cache_entry.get(
                "is_correct"
            ),
            "judge_method": "llm_judge_cache",
            "judge_confidence": cache_entry.get(
                "judge_confidence",
                0.0,
            ),
            "judge_reason": cache_entry.get(
                "judge_reason",
                "",
            ),
            "needs_llm_judge": False,
            "judge_model": cache_entry.get(
                "judge_model"
            ),
            "judge_error": None,
            "judge_cache_key": cache_key,
            "judge_cache_hit": True,
            "judge_cache_created_at": (
                cache_entry.get("created_at")
            ),
        }
    )

    return output


def build_cache_entry(
    cache_key: str,
    row: dict[str, Any],
    judged_row: dict[str, Any],
    model_id: str,
    base_url: str,
) -> dict[str, Any]:
    standard_metadata = get_standard_metadata(
        row
    )

    return {
        "cache_key": cache_key,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "cache_schema_version": 1,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "judge_model": model_id,
        "judge_base_url": base_url,
        "pilot_id": row.get("pilot_id"),
        "sample_id": row.get("sample_id")
        or row.get("id"),
        "dataset_name": row.get("dataset_name")
        or row.get("dataset"),
        "model_key": row.get("model_key"),
        "prediction_model_id": row.get("model_id"),
        "question_hash": text_hash(row.get("question")),
        "choices_hash": stable_hash(row.get("choices") or []),
        "reference_answer_hash": text_hash(
            row.get("reference_answer")
        ),
        "prediction_hash": text_hash(
            row.get("prediction")
        ),
        "standard_metadata": standard_metadata,
        "is_valid": judged_row.get("is_valid"),
        "is_correct": judged_row.get("is_correct"),
        "judge_confidence": judged_row.get(
            "judge_confidence"
        ),
        "judge_reason": judged_row.get(
            "judge_reason"
        ),
    }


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
                get_standard_metadata(row)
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
        get_standard_metadata(row)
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


def judge_one_with_new_client(
    api_key: str,
    base_url: str,
    model_id: str,
    row_index: int,
    row: dict[str, Any],
    max_retries: int,
) -> tuple[int, dict[str, Any]]:
    """Judge one row with a per-worker OpenAI client."""
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=120.0,
        max_retries=0,
    )

    return (
        row_index,
        judge_one(
            client=client,
            model_id=model_id,
            row=row,
            max_retries=max_retries,
        ),
    )


def ensure_standard_metadata(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []

    for row in rows:
        output = dict(row)
        output.update(
            get_standard_metadata(row)
        )
        output_rows.append(output)

    return output_rows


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
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of concurrent LLM judge workers for "
            "cache-miss rows. Use 1 for legacy serial behavior."
        ),
    )

    parser.add_argument(
        "--judge-cache",
        type=Path,
        default=DEFAULT_JUDGE_CACHE_FILE,
        help=(
            "Shared JSONL cache for resolved LLM judge results. "
            "The default cache is shared across runs."
        ),
    )

    parser.add_argument(
        "--disable-judge-cache",
        action="store_true",
        help="Disable lookup and writing of the shared judge cache.",
    )

    parser.add_argument(
        "--cache-stats-output",
        type=Path,
        default=None,
        help="Optional JSON output for judge cache hit/miss statistics.",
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

    if args.workers <= 0:
        raise ValueError(
            "--workers must be greater than 0."
        )

    base_url = (
        os.getenv("DASHSCOPE_BASE_URL")
        or DEFAULT_BASE_URL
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

    rows = ensure_standard_metadata(
        rows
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

    cache_path = args.judge_cache.resolve()
    cache_enabled = not args.disable_judge_cache
    judge_cache = (
        load_judge_cache(cache_path)
        if cache_enabled
        else {}
    )

    cache_hits = 0
    cache_misses = 0
    fresh_pending_indices: list[int] = []

    for row_index in pending_indices:
        row = rows[row_index]

        cache_key = build_cache_key(
            row=row,
            model_id=args.model_id,
            base_url=base_url,
        )

        cache_entry = judge_cache.get(
            cache_key
        )

        if cache_enabled and cache_entry:
            rows[row_index] = apply_cached_judge(
                row=row,
                cache_key=cache_key,
                cache_entry=cache_entry,
            )
            cache_hits += 1
        else:
            row["judge_cache_key"] = cache_key
            fresh_pending_indices.append(
                row_index
            )
            cache_misses += 1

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
    print(
        "Judge cache:",
        "enabled" if cache_enabled else "disabled",
    )
    if cache_enabled:
        print(
            "Judge cache file:",
            cache_path,
        )
    print(
        "Cache hits:",
        cache_hits,
    )
    print(
        "Cache misses:",
        cache_misses,
    )
    print(
        "Judge workers:",
        args.workers,
    )

    api_key: str | None = None

    if fresh_pending_indices:
        api_key = os.getenv(
            "DASHSCOPE_API_KEY"
        )

        if not api_key:
            raise RuntimeError(
                "DASHSCOPE_API_KEY is not set. "
                "It is required because some "
                "rows missed the judge cache."
            )

    completed_fresh = 0

    def handle_fresh_result(
        row_index: int,
        judged_row: dict[str, Any],
    ) -> None:
        nonlocal completed_fresh

        row = rows[
            row_index
        ]

        pilot_id = row.get(
            "pilot_id"
        )

        model_key = row.get(
            "model_key"
        )

        rows[
            row_index
        ] = judged_row

        cache_key = row.get(
            "judge_cache_key"
        )

        if (
            cache_enabled
            and cache_key
            and judged_row.get("judge_method")
            == "llm_judge"
            and judged_row.get("is_correct")
            in {0, 1}
        ):
            cache_entry = build_cache_entry(
                cache_key=str(cache_key),
                row=row,
                judged_row=judged_row,
                model_id=args.model_id,
                base_url=base_url,
            )
            append_jsonl(
                cache_path,
                cache_entry,
            )
            judge_cache[
                str(cache_key)
            ] = cache_entry

        completed_fresh += 1

        print(
            f"[{completed_fresh}/"
            f"{len(fresh_pending_indices)}] "
            f"{pilot_id} / {model_key}: "
            f"{judged_row.get('is_correct')} "
            f"({judged_row.get('judge_method')})"
        )

        write_jsonl(
            output_path,
            rows,
        )

    if fresh_pending_indices and args.workers == 1:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=120.0,
            max_retries=0,
        )

        for row_index in fresh_pending_indices:
            handle_fresh_result(
                row_index,
                judge_one(
                    client=client,
                    model_id=args.model_id,
                    row=rows[row_index],
                    max_retries=args.max_retries,
                ),
            )

    elif fresh_pending_indices:
        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            futures = [
                executor.submit(
                    judge_one_with_new_client,
                    api_key,
                    base_url,
                    args.model_id,
                    row_index,
                    rows[row_index],
                    args.max_retries,
                )
                for row_index in fresh_pending_indices
            ]

            for future in as_completed(
                futures
            ):
                row_index, judged_row = future.result()
                handle_fresh_result(
                    row_index,
                    judged_row,
                )

    if (
        not pending_indices
        or cache_hits
    ):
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
        "Cache hits:",
        cache_hits,
    )
    print(
        "Cache misses:",
        cache_misses,
    )
    print(
        "Output:",
        output_path,
    )

    if args.cache_stats_output is not None:
        total_cache_lookups = (
            cache_hits
            + cache_misses
        )
        write_json(
            args.cache_stats_output.resolve(),
            {
                "cache_enabled": cache_enabled,
                "cache_path": str(cache_path),
                "judge_prompt_version": JUDGE_PROMPT_VERSION,
                "judge_model": args.model_id,
                "judge_base_url": base_url,
                "judge_workers": args.workers,
                "total_pending_before_cache": len(
                    pending_indices
                ),
                "cache_hits": cache_hits,
                "cache_misses": cache_misses,
                "cache_hit_rate": (
                    cache_hits
                    / total_cache_lookups
                    if total_cache_lookups
                    else None
                ),
                "fresh_judge_calls": len(
                    fresh_pending_indices
                ),
            },
        )


if __name__ == "__main__":
    main()
