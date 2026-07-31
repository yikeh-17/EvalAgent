#!/usr/bin/env python3
"""
Diversity-aware reranking for fused candidates.

Input:
    data/reranking/fused_candidates.jsonl

Output:
    data/reranking/diversity_reranked.jsonl
    data/reranking/diversity_reranked_summary.json

Goal:
    Select a final evaluation set from fused candidates.

Ranking signal:
    F_i = fused relevance-value score

Diversity constraints:
    - remove duplicate questions
    - improve dataset coverage
    - improve task_type coverage
    - improve ability coverage
    - improve difficulty coverage

Default:
    budget = 50
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT
    / "data/reranking/fused_candidates.jsonl"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/reranking/diversity_reranked.jsonl"
)

DEFAULT_SUMMARY_FILE = (
    PROJECT_ROOT
    / "data/reranking/diversity_reranked_summary.json"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")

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
                    f"Invalid JSON in {path}, line {line_number}: {error}"
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} in {path} is not a JSON object."
                )

            rows.append(row)

    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def rounded(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None

    return round(float(value), digits)


def normalize_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.%+\-/]", "", text)
    return text


def normalize_category(value: Any) -> str:
    if value is None:
        return "unknown"

    text = str(value).strip()

    if not text or text.lower() == "none":
        return "unknown"

    return text


def parse_abilities(value: Any) -> list[str]:
    if value is None:
        return ["unknown"]

    if isinstance(value, list):
        abilities = [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

        return abilities or ["unknown"]

    if isinstance(value, str):
        text = value.strip()

        if not text:
            return ["unknown"]

        try:
            parsed = json.loads(text)

            if isinstance(parsed, list):
                abilities = [
                    str(item).strip()
                    for item in parsed
                    if str(item).strip()
                ]

                return abilities or ["unknown"]

        except json.JSONDecodeError:
            pass

        if "," in text:
            abilities = [
                item.strip()
                for item in text.split(",")
                if item.strip()
            ]

            return abilities or ["unknown"]

        return [text]

    return [str(value).strip() or "unknown"]


def count_field(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, int]:
    counter = Counter(
        normalize_category(row.get(field))
        for row in rows
    )

    return dict(counter.most_common())


def count_abilities(
    rows: list[dict[str, Any]],
) -> dict[str, int]:
    counter: Counter[str] = Counter()

    for row in rows:
        counter.update(parse_abilities(row.get("ability")))

    return dict(counter.most_common())


def get_row_categories(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_name": normalize_category(row.get("dataset_name")),
        "task_type": normalize_category(row.get("task_type")),
        "difficulty": normalize_category(row.get("difficulty")),
        "abilities": parse_abilities(row.get("ability")),
    }


def diversity_bonus(
    row: dict[str, Any],
    selected_rows: list[dict[str, Any]],
    dataset_counts: Counter[str],
    task_counts: Counter[str],
    difficulty_counts: Counter[str],
    ability_counts: Counter[str],
) -> tuple[float, list[str]]:
    """
    Compute a small diversity bonus.

    The bonus should not replace F_i.
    It only breaks ties and slightly promotes coverage.
    """

    categories = get_row_categories(row)

    dataset_name = categories["dataset_name"]
    task_type = categories["task_type"]
    difficulty = categories["difficulty"]
    abilities = categories["abilities"]

    bonus = 0.0
    reasons: list[str] = []

    if dataset_counts[dataset_name] == 0:
        bonus += 0.08
        reasons.append("new_dataset")

    if task_counts[task_type] == 0:
        bonus += 0.06
        reasons.append("new_task_type")

    if difficulty_counts[difficulty] == 0:
        bonus += 0.04
        reasons.append("new_difficulty")

    new_abilities = [
        ability
        for ability in abilities
        if ability_counts[ability] == 0
    ]

    if new_abilities:
        ability_bonus = min(0.06, 0.02 * len(new_abilities))
        bonus += ability_bonus
        reasons.append("new_ability")

    # Mild dominance penalty.
    # This discourages selecting too many rows from the same dataset early.
    if selected_rows:
        dataset_share = dataset_counts[dataset_name] / len(selected_rows)

        if dataset_share >= 0.6:
            bonus -= 0.06
            reasons.append("dataset_dominance_penalty")

        task_share = task_counts[task_type] / len(selected_rows)

        if task_share >= 0.5:
            bonus -= 0.04
            reasons.append("task_dominance_penalty")

    return bonus, reasons


def select_diverse_rows(
    rows: list[dict[str, Any]],
    budget: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Greedy selection.

    At each step:
        adjusted_score = F_i + diversity_bonus

    Duplicate questions are removed.
    """

    sorted_rows = sorted(
        rows,
        key=lambda row: (
            to_float(row.get("F_i")),
            to_float(row.get("R_i")),
            to_float(row.get("V_i")),
        ),
        reverse=True,
    )

    candidate_pool = list(sorted_rows)
    selected_rows: list[dict[str, Any]] = []

    seen_questions: set[str] = set()

    dataset_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()
    ability_counts: Counter[str] = Counter()

    skipped_duplicate_questions = 0

    while candidate_pool and len(selected_rows) < budget:
        best_index: int | None = None
        best_row: dict[str, Any] | None = None
        best_adjusted_score: float | None = None
        best_bonus: float = 0.0
        best_reasons: list[str] = []

        for index, row in enumerate(candidate_pool):
            question_key = normalize_text(row.get("question"))

            if question_key and question_key in seen_questions:
                continue

            base_score = to_float(row.get("F_i"))

            bonus, reasons = diversity_bonus(
                row=row,
                selected_rows=selected_rows,
                dataset_counts=dataset_counts,
                task_counts=task_counts,
                difficulty_counts=difficulty_counts,
                ability_counts=ability_counts,
            )

            adjusted_score = base_score + bonus

            if (
                best_adjusted_score is None
                or adjusted_score > best_adjusted_score
            ):
                best_index = index
                best_row = row
                best_adjusted_score = adjusted_score
                best_bonus = bonus
                best_reasons = reasons

        if best_index is None or best_row is None:
            break

        candidate_pool.pop(best_index)

        question_key = normalize_text(best_row.get("question"))

        if question_key:
            seen_questions.add(question_key)

        categories = get_row_categories(best_row)

        output_row = dict(best_row)
        output_row.update(
            {
                "selected": True,
                "diversity_rank": len(selected_rows) + 1,
                "diversity_bonus": rounded(best_bonus),
                "diversity_adjusted_score": rounded(
                    best_adjusted_score
                ),
                "diversity_reasons": best_reasons,
                "normalized_dataset_name": categories["dataset_name"],
                "normalized_task_type": categories["task_type"],
                "normalized_difficulty": categories["difficulty"],
                "normalized_ability": categories["abilities"],
            }
        )

        selected_rows.append(output_row)

        dataset_counts[categories["dataset_name"]] += 1
        task_counts[categories["task_type"]] += 1
        difficulty_counts[categories["difficulty"]] += 1
        ability_counts.update(categories["abilities"])

    for row in candidate_pool:
        question_key = normalize_text(row.get("question"))

        if question_key and question_key in seen_questions:
            skipped_duplicate_questions += 1

    diagnostics = {
        "skipped_duplicate_questions": skipped_duplicate_questions,
        "remaining_candidate_count": len(candidate_pool),
    }

    return selected_rows, diagnostics


def build_summary(
    input_rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    budget: int,
    input_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    f_values = [
        to_float(row.get("F_i"))
        for row in selected_rows
    ]

    r_values = [
        to_float(row.get("R_i"))
        for row in selected_rows
    ]

    v_values = [
        to_float(row.get("V_i"))
        for row in selected_rows
    ]

    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "input_sample_count": len(input_rows),
        "requested_budget": budget,
        "selected_sample_count": len(selected_rows),
        "skipped_duplicate_questions": diagnostics.get(
            "skipped_duplicate_questions",
            0,
        ),
        "remaining_candidate_count": diagnostics.get(
            "remaining_candidate_count",
            0,
        ),
        "mean_selected_F_i": rounded(mean(f_values)) if f_values else None,
        "max_selected_F_i": rounded(max(f_values)) if f_values else None,
        "min_selected_F_i": rounded(min(f_values)) if f_values else None,
        "mean_selected_R_i": rounded(mean(r_values)) if r_values else None,
        "mean_selected_V_i": rounded(mean(v_values)) if v_values else None,
        "selected_by_dataset": count_field(
            selected_rows,
            "dataset_name",
        ),
        "selected_by_task_type": count_field(
            selected_rows,
            "task_type",
        ),
        "selected_by_difficulty": count_field(
            selected_rows,
            "difficulty",
        ),
        "selected_by_ability": count_abilities(selected_rows),
        "top_selected_samples": [
            {
                "diversity_rank": row.get("diversity_rank"),
                "fused_rank": row.get("fused_rank"),
                "relevance_rank": row.get("relevance_rank"),
                "pilot_id": row.get("pilot_id"),
                "sample_id": row.get("sample_id"),
                "dataset_name": row.get("dataset_name"),
                "task_type": row.get("task_type"),
                "difficulty": row.get("difficulty"),
                "R_i": row.get("R_i"),
                "V_i": row.get("V_i"),
                "F_i": row.get("F_i"),
                "diversity_bonus": row.get("diversity_bonus"),
                "diversity_adjusted_score": row.get(
                    "diversity_adjusted_score"
                ),
                "diversity_reasons": row.get("diversity_reasons"),
                "question": row.get("question"),
            }
            for row in selected_rows[:20]
        ],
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
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_FILE,
    )

    parser.add_argument(
    "--budget",
    type=int,
    default=None,
    help="Number of samples to select. "
         "If omitted, rerank all samples.",
    )

    args = parser.parse_args()

    input_rows = read_jsonl(args.input.resolve())
    
    if args.budget is None:
        args.budget = len(input_rows)

    elif args.budget <= 0:
        raise ValueError(
        "--budget must be greater than 0."
    )

    

    if args.budget > len(input_rows):
        raise ValueError(
            f"--budget {args.budget} is larger than input size "
            f"{len(input_rows)}."
        )

    selected_rows, diagnostics = select_diverse_rows(
        rows=input_rows,
        budget=args.budget,
    )

    write_jsonl(
        args.output.resolve(),
        selected_rows,
    )

    summary = build_summary(
        input_rows=input_rows,
        selected_rows=selected_rows,
        diagnostics=diagnostics,
        budget=args.budget,
        input_path=args.input.resolve(),
        output_path=args.output.resolve(),
    )

    write_json(
        args.summary.resolve(),
        summary,
    )

    print("=" * 72)
    print("Diversity-aware reranking completed")
    print("=" * 72)
    print("Input samples:", len(input_rows))
    print("Requested budget:", args.budget)
    print("Selected samples:", len(selected_rows))
    print("Output:", args.output.resolve())
    print("Summary:", args.summary.resolve())


if __name__ == "__main__":
    main()
