#!/usr/bin/env python3
"""
Fuse pilot relevance R_i with evaluation value V_i.

Correct pipeline:

Input 1:
    data/reranking/pilot_250_relevance.jsonl
    - 250 pilot samples
    - each row has R_i

Input 2:
    data/evaluation_value/pilot_250_evaluation_value.jsonl
    - 250 pilot samples
    - each row has V_i / evaluation_value

Output:
    data/reranking/fused_candidates.jsonl
    data/reranking/fused_candidates_summary.json

Formula:
    F_i = alpha * R_i + (1 - alpha) * V_i

Default:
    alpha = 0.8
    F_i = 0.8 * R_i + 0.2 * V_i
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RELEVANCE_FILE = (
    PROJECT_ROOT
    / "data/reranking/pilot_250_relevance.jsonl"
)

DEFAULT_VALUE_FILE = (
    PROJECT_ROOT
    / "data/evaluation_value/pilot_250_evaluation_value.jsonl"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/reranking/fused_candidates.jsonl"
)

DEFAULT_SUMMARY_FILE = (
    PROJECT_ROOT
    / "data/reranking/fused_candidates_summary.json"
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


def to_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def rounded(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None

    return round(float(value), digits)


def normalize_id(value: Any) -> str:
    return "" if value is None else str(value).strip()


def build_value_maps(
    value_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Build two lookup maps.

    Main key:
        pilot_id

    Backup key:
        id / sample_id / source_id

    The main stable key should be pilot_id.
    """

    by_pilot_id: dict[str, dict[str, Any]] = {}
    by_sample_id: dict[str, dict[str, Any]] = {}

    for row in value_rows:
        pilot_id = normalize_id(row.get("pilot_id"))

        if pilot_id:
            by_pilot_id[pilot_id] = row

        for key in ["id", "sample_id", "source_id"]:
            sample_id = normalize_id(row.get(key))

            if sample_id:
                by_sample_id[sample_id] = row

    return by_pilot_id, by_sample_id


def find_value_row(
    relevance_row: dict[str, Any],
    value_by_pilot_id: dict[str, dict[str, Any]],
    value_by_sample_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    pilot_id = normalize_id(relevance_row.get("pilot_id"))

    if pilot_id and pilot_id in value_by_pilot_id:
        return value_by_pilot_id[pilot_id], "pilot_id"

    for key in ["id", "sample_id", "source_id"]:
        sample_id = normalize_id(relevance_row.get(key))

        if sample_id and sample_id in value_by_sample_id:
            return value_by_sample_id[sample_id], key

    return None, "unmatched"


def extract_v_i(value_row: dict[str, Any]) -> float:
    """
    Accept several possible field names.

    The expected field from 05_compute_evaluation_value.py is usually:
        evaluation_value

    Some files may also use:
        V_i
    """

    value = to_float(
        value_row.get("V_i"),
        default=None,
    )

    if value is not None:
        return value

    value = to_float(
        value_row.get("evaluation_value"),
        default=None,
    )

    if value is not None:
        return value

    raise ValueError(
        "Value row does not contain V_i or evaluation_value: "
        f"{value_row}"
    )


def extract_r_i(relevance_row: dict[str, Any]) -> float:
    value = to_float(
        relevance_row.get("R_i"),
        default=None,
    )

    if value is not None:
        return value

    value = to_float(
        relevance_row.get("relevance_score"),
        default=None,
    )

    if value is not None:
        return value

    value = to_float(
        relevance_row.get("semantic_relevance"),
        default=None,
    )

    if value is not None:
        return value

    raise ValueError(
        "Relevance row does not contain R_i / relevance_score / "
        f"semantic_relevance: {relevance_row}"
    )


def count_field(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, int]:
    counter = Counter(
        str(row.get(field, "unknown"))
        for row in rows
    )

    return dict(counter.most_common())


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--relevance-file",
        type=Path,
        default=DEFAULT_RELEVANCE_FILE,
        help="JSONL file containing pilot_250 R_i scores.",
    )

    parser.add_argument(
        "--value-file",
        type=Path,
        default=DEFAULT_VALUE_FILE,
        help="JSONL file containing pilot_250 V_i scores.",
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
        "--alpha",
        type=float,
        default=0.8,
        help="Weight for R_i. V_i weight will be 1 - alpha.",
    )

    parser.add_argument(
        "--allow-missing-value",
        action="store_true",
        help="Keep relevance rows that do not have a matched V_i row.",
    )

    parser.add_argument(
        "--default-v-i",
        type=float,
        default=0.5,
        help="Default V_i used when --allow-missing-value is set.",
    )

    args = parser.parse_args()

    if args.alpha < 0 or args.alpha > 1:
        raise ValueError("--alpha must be between 0 and 1.")
    if args.default_v_i < 0 or args.default_v_i > 1:
        raise ValueError("--default-v-i must be between 0 and 1.")

    relevance_weight = args.alpha
    value_weight = 1.0 - args.alpha

    relevance_rows = read_jsonl(args.relevance_file.resolve())
    value_rows = read_jsonl(args.value_file.resolve())

    value_by_pilot_id, value_by_sample_id = build_value_maps(value_rows)

    fused_rows: list[dict[str, Any]] = []
    unmatched_rows: list[dict[str, Any]] = []

    for relevance_row in relevance_rows:
        value_row, match_method = find_value_row(
            relevance_row=relevance_row,
            value_by_pilot_id=value_by_pilot_id,
            value_by_sample_id=value_by_sample_id,
        )

        if value_row is None and not args.allow_missing_value:
            unmatched_rows.append(relevance_row)
            continue

        r_i = extract_r_i(relevance_row)
        if value_row is None:
            unmatched_rows.append(relevance_row)
            v_i = args.default_v_i
            match_method = "default_value"
        else:
            v_i = extract_v_i(value_row)

        f_i = relevance_weight * r_i + value_weight * v_i

        output_row = dict(relevance_row)

        output_row.update(
            {
                "R_i": rounded(r_i),
                "V_i": rounded(v_i),
                "evaluation_value": rounded(v_i),
                "F_i": rounded(f_i),
                "fused_score": rounded(f_i),
                "final_rerank_score": rounded(f_i),
                "fusion_formula": (
                    f"F_i = {relevance_weight} * R_i + "
                    f"{value_weight} * V_i"
                ),
                "value_match_method": match_method,
                "value_pilot_id": value_row.get("pilot_id") if value_row else None,
                "pass_rate": value_row.get("pass_rate") if value_row else None,
                "p_i": value_row.get("p_i", value_row.get("pass_rate")) if value_row else None,
                "correct_model_count": value_row.get("correct_model_count") if value_row else None,
                "valid_model_count": value_row.get("valid_model_count") if value_row else None,
                "model_results": value_row.get("model_results") if value_row else None,
            }
        )

        fused_rows.append(output_row)

    fused_rows.sort(
        key=lambda row: (
            float(row.get("F_i") or 0.0),
            float(row.get("R_i") or 0.0),
            float(row.get("V_i") or 0.0),
        ),
        reverse=True,
    )

    for rank, row in enumerate(fused_rows, start=1):
        row["fused_rank"] = rank

    write_jsonl(args.output.resolve(), fused_rows)

    r_values = [
        float(row["R_i"])
        for row in fused_rows
        if row.get("R_i") is not None
    ]

    v_values = [
        float(row["V_i"])
        for row in fused_rows
        if row.get("V_i") is not None
    ]

    f_values = [
        float(row["F_i"])
        for row in fused_rows
        if row.get("F_i") is not None
    ]

    summary = {
        "relevance_file": str(args.relevance_file.resolve()),
        "value_file": str(args.value_file.resolve()),
        "output_file": str(args.output.resolve()),
        "formula": (
            f"F_i = {relevance_weight} * R_i + "
            f"{value_weight} * V_i"
        ),
        "relevance_input_count": len(relevance_rows),
        "value_input_count": len(value_rows),
        "fused_sample_count": len(fused_rows),
        "unmatched_relevance_count": len(unmatched_rows),
        "allow_missing_value": args.allow_missing_value,
        "default_V_i": rounded(args.default_v_i),
        "unmatched_relevance_examples": [
            {
                "pilot_id": row.get("pilot_id"),
                "sample_id": row.get("sample_id"),
                "question": row.get("question"),
            }
            for row in unmatched_rows[:10]
        ],
        "mean_R_i": rounded(mean(r_values)) if r_values else None,
        "max_R_i": rounded(max(r_values)) if r_values else None,
        "min_R_i": rounded(min(r_values)) if r_values else None,
        "mean_V_i": rounded(mean(v_values)) if v_values else None,
        "max_V_i": rounded(max(v_values)) if v_values else None,
        "min_V_i": rounded(min(v_values)) if v_values else None,
        "mean_F_i": rounded(mean(f_values)) if f_values else None,
        "max_F_i": rounded(max(f_values)) if f_values else None,
        "min_F_i": rounded(min(f_values)) if f_values else None,
        "selected_by_dataset": count_field(fused_rows, "dataset_name"),
        "selected_by_task_type": count_field(fused_rows, "task_type"),
        "selected_by_difficulty": count_field(fused_rows, "difficulty"),
        "top_samples": [
            {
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
                "question": row.get("question"),
            }
            for row in fused_rows[:20]
        ],
    }

    write_json(args.summary.resolve(), summary)

    print("=" * 72)
    print("Fused pilot relevance R_i and evaluation value V_i")
    print("=" * 72)
    print("Relevance input:", len(relevance_rows))
    print("Value input:", len(value_rows))
    print("Fused samples:", len(fused_rows))
    print("Unmatched relevance rows:", len(unmatched_rows))
    print("Output:", args.output.resolve())
    print("Summary:", args.summary.resolve())


if __name__ == "__main__":
    main()
