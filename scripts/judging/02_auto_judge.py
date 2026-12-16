"""
Automatic first-pass judging.

Supported cases:
1. Multiple-choice answers using letters: A / B / C / ...
2. Multiple-choice answers using numeric positions: 1 / 2 / 3 / ...
3. Exact and normalized text matching.
4. Numeric matching with tolerance.
5. Short-answer containment.
6. High token-overlap matching.
7. Ambiguous cases are deferred to the LLM judge.

Input:
    data/judging/pilot_250_judging_input.jsonl

Output:
    data/judging/pilot_250_auto_judged.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation_standards import (
    get_numeric_tolerance,
    get_standard_metadata,
    normalize_dataset_name,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data/judging/pilot_250_judging_input.jsonl"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/judging/pilot_250_auto_judged.jsonl"
)

CHOICE_LABELS = {
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
}


def read_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))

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

    with path.open("w", encoding="utf-8") as file:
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


def normalize_text(
    text: Any,
) -> str:
    text = unicodedata.normalize(
        "NFKC",
        str(text or ""),
    )

    text = text.lower().strip()

    text = text.replace("−", "-")
    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace("×", "x")
    text = text.replace("µ", "u")

    text = re.sub(
        r"[\n\r\t]+",
        " ",
        text,
    )

    text = re.sub(
        r"[^\w.%+\-=/ ]+",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


def remove_common_prefixes(
    text: str,
) -> str:
    prefixes = [
        "the answer is ",
        "answer is ",
        "the correct answer is ",
        "correct answer is ",
        "final answer ",
        "final answer is ",
        "therefore ",
        "thus ",
        "so ",
    ]

    changed = True

    while changed:
        changed = False

        for prefix in prefixes:
            if text.startswith(prefix):
                text = text[
                    len(prefix):
                ].strip()

                changed = True

    return text


def tokenize(
    text: str,
) -> list[str]:
    return re.findall(
        r"[a-z0-9]+(?:\.[0-9]+)?",
        normalize_text(text),
    )


def token_f1(
    prediction: str,
    reference: str,
) -> float:
    prediction_tokens = tokenize(
        prediction
    )

    reference_tokens = tokenize(
        reference
    )

    if (
        not prediction_tokens
        or not reference_tokens
    ):
        return 0.0

    prediction_counter = Counter(
        prediction_tokens
    )

    reference_counter = Counter(
        reference_tokens
    )

    overlap = sum(
        (
            prediction_counter
            & reference_counter
        ).values()
    )

    if overlap == 0:
        return 0.0

    precision = (
        overlap
        / len(prediction_tokens)
    )

    recall = (
        overlap
        / len(reference_tokens)
    )

    return (
        2
        * precision
        * recall
        / (
            precision
            + recall
        )
    )


def extract_numbers(
    text: str,
) -> list[float]:
    normalized = normalize_text(
        text
    )

    matches = re.findall(
        r"(?<![\w.])"
        r"[-+]?"
        r"(?:\d+(?:,\d{3})*|\d*)"
        r"(?:\.\d+)?"
        r"(?:[eE][-+]?\d+)?"
        r"\s*%?",
        normalized,
    )

    numbers: list[float] = []

    for match in matches:
        value = match.strip()

        if not value:
            continue

        is_percent = (
            value.endswith("%")
        )

        if is_percent:
            value = value[
                :-1
            ].strip()

        value = value.replace(
            ",",
            "",
        )

        if value in {
            "",
            "+",
            "-",
            ".",
        }:
            continue

        try:
            number = float(value)

            if is_percent:
                number = (
                    number
                    / 100.0
                )

            if math.isfinite(number):
                numbers.append(number)

        except ValueError:
            continue

    return numbers


def numeric_match(
    prediction: str,
    reference: str,
    relative_tolerance: float = 0.05,
    absolute_tolerance: float = 1e-3,
) -> tuple[bool, float | None]:
    prediction_numbers = extract_numbers(
        prediction
    )

    reference_numbers = extract_numbers(
        reference
    )

    if (
        not prediction_numbers
        or not reference_numbers
    ):
        return False, None

    if len(reference_numbers) > 3:
        return False, None

    best_relative_error: float | None = None

    for reference_number in reference_numbers:
        matched = False

        for prediction_number in prediction_numbers:
            absolute_error = abs(
                prediction_number
                - reference_number
            )

            denominator = max(
                abs(reference_number),
                absolute_tolerance,
            )

            relative_error = (
                absolute_error
                / denominator
            )

            if (
                best_relative_error is None
                or relative_error
                < best_relative_error
            ):
                best_relative_error = (
                    relative_error
                )

            if (
                absolute_error
                <= absolute_tolerance
                or relative_error
                <= relative_tolerance
            ):
                matched = True
                break

        if not matched:
            return (
                False,
                best_relative_error,
            )

    return (
        True,
        best_relative_error,
    )


def numeric_position_to_label(
    value: int,
) -> str | None:
    """
    Convert:
        1 -> a
        2 -> b
        3 -> c
        ...
    """
    if value < 1:
        return None

    label_index = (
        value - 1
    )

    if label_index >= len(
        CHOICE_LABELS
    ):
        return None

    return chr(
        ord("a")
        + label_index
    )


def extract_numeric_choice_label(
    text: str,
    number_of_choices: int,
) -> str | None:
    """
    Extract a pure numeric answer and convert it to a choice label.

    Examples:
        "1" -> a
        "2." -> b
        "answer: 3" -> c

    This mapping is only used when choices are present.
    """
    if number_of_choices <= 0:
        return None

    normalized = normalize_text(
        text
    )

    normalized = remove_common_prefixes(
        normalized
    )

    patterns = [
        r"^\(?([1-9])\)?$",
        r"^\(?([1-9])\)?[.:]?$",
        r"^(?:option|choice)\s+([1-9])$",
        r"^answer\s*(?:is|:)?\s*\(?([1-9])\)?$",
    ]

    for pattern in patterns:
        match = re.fullmatch(
            pattern,
            normalized,
            flags=re.IGNORECASE,
        )

        if not match:
            continue

        position = int(
            match.group(1)
        )

        if position > number_of_choices:
            return None

        return numeric_position_to_label(
            position
        )

    return None


def extract_letter_choice_label(
    text: str,
) -> str | None:
    normalized = normalize_text(
        text
    )

    normalized = remove_common_prefixes(
        normalized
    )

    patterns = [
        r"^\(?([a-h])\)?(?:[.:\s]|$)",
        r"\boption\s+([a-h])\b",
        r"\bchoice\s+([a-h])\b",
        r"\banswer\s*(?:is|:)?\s*\(?([a-h])\)?\b",
        (
            r"\bcorrect\s*"
            r"(?:answer|option|choice)"
            r"\s*(?:is|:)?\s*"
            r"\(?([a-h])\)?\b"
        ),
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            normalized,
            flags=re.IGNORECASE,
        )

        if match:
            label = (
                match.group(1)
                .lower()
            )

            if label in CHOICE_LABELS:
                return label

    if normalized in CHOICE_LABELS:
        return normalized

    return None


def extract_choice_label(
    text: str,
    number_of_choices: int,
) -> str | None:
    """
    Extract letter-based or numeric-position-based choice labels.
    """
    letter_label = (
        extract_letter_choice_label(
            text
        )
    )

    if letter_label is not None:
        return letter_label

    numeric_label = (
        extract_numeric_choice_label(
            text,
            number_of_choices,
        )
    )

    return numeric_label


def normalize_choice_entries(
    choices: list[Any],
) -> dict[str, str]:
    normalized: dict[str, str] = {}

    for index, choice in enumerate(
        choices
    ):
        default_label = chr(
            ord("a")
            + index
        )

        if isinstance(choice, dict):
            label = str(
                choice.get(
                    "label",
                    choice.get(
                        "key",
                        default_label,
                    ),
                )
            ).strip().lower()

            text = str(
                choice.get(
                    "text",
                    choice.get(
                        "value",
                        choice.get(
                            "content",
                            "",
                        ),
                    ),
                )
            ).strip()

        else:
            label = default_label
            text = str(
                choice
            ).strip()

        normalized[
            label
        ] = normalize_text(
            text
        )

    return normalized


def infer_reference_choice(
    reference: str,
    choices: list[Any],
) -> str | None:
    number_of_choices = len(
        choices
    )

    direct_label = extract_choice_label(
        reference,
        number_of_choices,
    )

    if direct_label is not None:
        return direct_label

    normalized_reference = normalize_text(
        reference
    )

    choice_map = normalize_choice_entries(
        choices
    )

    for label, choice_text in (
        choice_map.items()
    ):
        if (
            choice_text
            and normalized_reference
            == choice_text
        ):
            return label

    return None


def infer_prediction_choice(
    prediction: str,
    choices: list[Any],
) -> str | None:
    number_of_choices = len(
        choices
    )

    direct_label = extract_choice_label(
        prediction,
        number_of_choices,
    )

    if direct_label is not None:
        return direct_label

    normalized_prediction = normalize_text(
        prediction
    )

    choice_map = normalize_choice_entries(
        choices
    )

    exact_matches = [
        label
        for label, choice_text
        in choice_map.items()
        if (
            choice_text
            and normalized_prediction
            == choice_text
        )
    ]

    if len(exact_matches) == 1:
        return exact_matches[0]

    contained_matches = [
        label
        for label, choice_text
        in choice_map.items()
        if (
            choice_text
            and choice_text
            in normalized_prediction
        )
    ]

    if len(
        contained_matches
    ) == 1:
        return contained_matches[0]

    return None


def extract_final_answer(
    text: str,
) -> str:
    normalized = str(text or "").strip()

    patterns = [
        r"(?:final answer|the answer is|answer is|answer)\s*[:：]?\s*(.+)$",
        r"答案\s*[:：]?\s*(.+)$",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            normalized,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return candidate

    return normalized


def extract_yes_no_answer(
    text: str,
) -> str | None:
    normalized = remove_common_prefixes(
        normalize_text(text)
    )

    tokens = tokenize(
        normalized
    )

    if not tokens:
        return None

    first_token = tokens[0]

    if first_token in {
        "yes",
        "no",
    }:
        return first_token

    return None


def auto_judge(
    row: dict[str, Any],
) -> dict[str, Any]:
    dataset_name = normalize_dataset_name(
        row.get("dataset_name")
        or row.get("dataset")
    )

    numeric_tolerance = get_numeric_tolerance(
        dataset_name
    )

    prediction = str(
        row.get(
            "prediction",
            "",
        )
    ).strip()

    reference = str(
        row.get("reference_answer")
        or row.get("answer")
        or ""
    ).strip()

    choices = (
        row.get("choices")
        or []
    )

    output = dict(row)
    output.update(
        get_standard_metadata(row)
    )

    if (
        row.get("prediction_status")
        != "success"
    ):
        output.update(
            {
                "is_valid": 0,
                "is_correct": None,
                "judge_method": (
                    "invalid_prediction"
                ),
                "judge_confidence": 1.0,
                "judge_reason": (
                    "Prediction status is not success."
                ),
                "needs_llm_judge": False,
                "judge_error": row.get("judge_error"),
            }
        )

        return output

    if not prediction:
        output.update(
            {
                "is_valid": 0,
                "is_correct": None,
                "judge_method": (
                    "empty_prediction"
                ),
                "judge_confidence": 1.0,
                "judge_reason": (
                    "Prediction is empty."
                ),
                "needs_llm_judge": False,
                "judge_error": None,
            }
        )

        return output

    if not reference:
        output.update(
            {
                "is_valid": 0,
                "is_correct": None,
                "judge_method": (
                    "missing_reference"
                ),
                "judge_confidence": 1.0,
                "judge_reason": (
                    "Reference answer is missing."
                ),
                "needs_llm_judge": False,
                "judge_error": None,
            }
        )

        return output

    comparison_prediction = prediction
    if dataset_name == "MathVista":
        comparison_prediction = extract_final_answer(
            prediction
        )

    normalized_prediction = (
        remove_common_prefixes(
            normalize_text(
                comparison_prediction
            )
        )
    )

    normalized_reference = (
        remove_common_prefixes(
            normalize_text(
                reference
            )
        )
    )

    reference_choice = (
        infer_reference_choice(
            reference,
            choices,
        )
    )

    prediction_choice = (
        infer_prediction_choice(
            comparison_prediction,
            choices,
        )
    )

    if (
        reference_choice is not None
        and prediction_choice is not None
    ):
        is_correct = int(
            reference_choice
            == prediction_choice
        )

        output.update(
            {
                "is_valid": 1,
                "is_correct": is_correct,
                "judge_method": (
                    "multiple_choice_exact_match"
                    if dataset_name == "ScienceQA"
                    else "choice_match"
                ),
                "judge_confidence": 1.0,
                "judge_reason": (
                    "Reference choice="
                    f"{reference_choice.upper()}, "
                    "prediction choice="
                    f"{prediction_choice.upper()}."
                ),
                "needs_llm_judge": False,
            }
        )

        return output

    reference_yes_no = extract_yes_no_answer(
        reference
    )

    prediction_yes_no = extract_yes_no_answer(
        comparison_prediction
    )

    if (
        reference_yes_no is not None
        and prediction_yes_no is not None
    ):
        is_correct = int(
            reference_yes_no
            == prediction_yes_no
        )

        output.update(
            {
                "is_valid": 1,
                "is_correct": is_correct,
                "judge_method": (
                    "yes_no_polarity_match"
                ),
                "judge_confidence": 0.95,
                "judge_reason": (
                    "Reference yes/no polarity="
                    f"{reference_yes_no}, "
                    "prediction yes/no polarity="
                    f"{prediction_yes_no}."
                ),
                "needs_llm_judge": False,
            }
        )

        return output

    if (
        normalized_prediction
        == normalized_reference
    ):
        output.update(
            {
                "is_valid": 1,
                "is_correct": 1,
                "judge_method": (
                    "normalized_exact_match"
                ),
                "judge_confidence": 1.0,
                "judge_reason": (
                    "Normalized prediction exactly "
                    "matches reference."
                ),
                "needs_llm_judge": False,
            }
        )

        return output

    numeric_is_match, relative_error = (
        numeric_match(
            comparison_prediction,
            reference,
            relative_tolerance=(
                numeric_tolerance
            ),
        )
    )

    reference_numbers = extract_numbers(
        reference
    )

    if (
        numeric_is_match
        and reference_numbers
    ):
        output.update(
            {
                "is_valid": 1,
                "is_correct": 1,
                "judge_method": (
                    "numeric_match"
                ),
                "judge_confidence": 0.98,
                "judge_reason": (
                    "All reference numeric values "
                    "match within dataset-specific "
                    "tolerance."
                ),
                "numeric_relative_error": (
                    relative_error
                ),
                "needs_llm_judge": False,
            }
        )

        return output

    reference_token_count = len(
        tokenize(reference)
    )

    prediction_token_count = len(
        tokenize(prediction)
    )

    if (
        1
        <= reference_token_count
        <= 6
        and normalized_reference
        in normalized_prediction
    ):
        output.update(
            {
                "is_valid": 1,
                "is_correct": 1,
                "judge_method": (
                    "short_answer_containment"
                ),
                "judge_confidence": 0.92,
                "judge_reason": (
                    "Short normalized reference answer "
                    "appears in the prediction."
                ),
                "needs_llm_judge": False,
            }
        )

        return output

    f1_score = token_f1(
        comparison_prediction,
        reference,
    )

    if (
        reference_token_count >= 4
        and prediction_token_count >= 4
        and f1_score >= 0.88
    ):
        output.update(
            {
                "is_valid": 1,
                "is_correct": 1,
                "judge_method": (
                    "high_token_f1"
                ),
                "judge_confidence": 0.9,
                "judge_reason": (
                    f"Token F1={f1_score:.4f}."
                ),
                "token_f1": f1_score,
                "needs_llm_judge": False,
            }
        )

        return output

    output.update(
        {
            "is_valid": 1,
            "is_correct": None,
            "judge_method": (
                "pending_llm_judge"
            ),
            "judge_confidence": 0.0,
            "judge_reason": (
                "Automatic rules were not "
                "sufficiently confident."
            ),
            "token_f1": f1_score,
            "numeric_relative_error": (
                relative_error
            ),
            "needs_llm_judge": True,
        }
    )

    return output


def summarize_audit(
    output_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    pending_rows = [
        row
        for row in output_rows
        if row.get("needs_llm_judge")
    ]

    return {
        "total_rows": len(output_rows),
        "auto_resolved_rows": (
            len(output_rows)
            - len(pending_rows)
        ),
        "pending_llm_judge_rows": len(
            pending_rows
        ),
        "judge_method_counts": dict(
            Counter(
                str(row.get("judge_method"))
                for row in output_rows
            )
        ),
        "pending_by_dataset": dict(
            Counter(
                str(
                    row.get("dataset_name")
                    or row.get("dataset")
                    or "unknown"
                )
                for row in pending_rows
            )
        ),
        "pending_by_task_type": dict(
            Counter(
                str(
                    row.get("task_type")
                    or "unknown"
                )
                for row in pending_rows
            )
        ),
        "pending_by_domain": dict(
            Counter(
                str(
                    row.get("domain")
                    or "unknown"
                )
                for row in pending_rows
            )
        ),
        "pending_by_difficulty": dict(
            Counter(
                str(
                    row.get("difficulty")
                    or "unknown"
                )
                for row in pending_rows
            )
        ),
    }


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
        "--audit-output",
        type=Path,
        default=None,
        help=(
            "Optional JSON audit summary for auto-judge "
            "method counts and pending LLM judge distribution."
        ),
    )

    args = parser.parse_args()

    input_rows = read_jsonl(
        args.input.resolve()
    )

    output_rows = [
        auto_judge(row)
        for row in input_rows
    ]

    write_jsonl(
        args.output.resolve(),
        output_rows,
    )

    if args.audit_output is not None:
        write_json(
            args.audit_output.resolve(),
            summarize_audit(output_rows),
        )

    method_counts = Counter(
        row.get("judge_method")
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

    correct_count = sum(
        row.get("is_correct") == 1
        for row in output_rows
    )

    incorrect_count = sum(
        row.get("is_correct") == 0
        for row in output_rows
    )

    print("=" * 72)
    print("Automatic judging completed")
    print("=" * 72)
    print(
        "Total rows:",
        len(output_rows),
    )
    print(
        "Automatically correct:",
        correct_count,
    )
    print(
        "Automatically incorrect:",
        incorrect_count,
    )
    print(
        "Pending LLM judge:",
        pending_count,
    )
    print()
    print("Judge methods:")

    for method, count in (
        method_counts.most_common()
    ):
        print(
            f"  {method}: {count}"
        )

    print()
    print(
        "Output:",
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()
