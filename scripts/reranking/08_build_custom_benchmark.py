#!/usr/bin/env python3
"""
Generate final benchmark from diversity-reranked candidates.

Supports two modes:
1. Requirement-driven (default): reads constraints from retrieval_query.json
2. Manual override: CLI args take precedence over query file values

Output filename is auto-generated based on filter conditions
when --output is not explicitly specified.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = PROJECT_ROOT / "data/reranking/diversity_reranked.jsonl"
DEFAULT_QUERY_FILE = PROJECT_ROOT / "reports/retrieval_query.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/benchmark"


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_number}: {e}") from e
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def rounded(value: float | None, digits: int = 6) -> float | None:
    return round(float(value), digits) if value is not None else None


def count_field(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counter = Counter(str(row.get(field, "unknown")) for row in rows)
    return dict(counter.most_common())


# ---------------------------------------------------------------------------
# Query profile loading
# ---------------------------------------------------------------------------

def load_query_profile(query_file: Path) -> dict[str, Any] | None:
    """Load query profile from retrieval_query.json. Returns None if unavailable."""
    if not query_file.exists():
        print(
            f"⚠️  Query file not found: {query_file}. Falling back to CLI defaults.",
            file=sys.stderr,
        )
        return None
    try:
        data = json.loads(query_file.read_text(encoding="utf-8"))
        profile = data.get("query_profile")
        if profile is None:
            print(
                f"⚠️  'query_profile' key missing in {query_file}. Falling back to CLI defaults.",
                file=sys.stderr,
            )
            return None
        # Attach the full retrieval_query text for traceability
        profile["_retrieval_query_text"] = data.get("retrieval_query", "")
        return profile
    except (json.JSONDecodeError, KeyError) as e:
        print(
            f"⚠️  Failed to parse query file {query_file}: {e}. Falling back to CLI defaults.",
            file=sys.stderr,
        )
        return None


def resolve_params(
    args: argparse.Namespace,
    profile: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Merge CLI args with query profile. CLI args always take precedence.
    Returns a unified parameter dict used throughout the rest of the pipeline.
    """
    params: dict[str, Any] = {
        "budget": args.budget,
        "dataset": args.dataset,
        "difficulty": args.difficulty,
        "task_type": args.task_type,
        "target_tasks": [],
        "model_description": None,
        "retrieval_query_text": None,
        "params_source": "cli_only",
    }

    if profile is not None:
        params["params_source"] = "query_profile"

        # Budget: use query profile as default, CLI overrides
        if args.budget == 50 and profile.get("evaluation_budget"):
            params["budget"] = profile["evaluation_budget"]
        elif args.budget != 50:
            params["params_source"] = "cli_override"

        # Dataset / difficulty: prefer CLI, fall back to first preferred value
        if args.dataset is None and profile.get("preferred_datasets"):
            params["dataset"] = profile["preferred_datasets"][0]
        elif args.dataset is not None:
            params["params_source"] = "cli_override"

        if args.difficulty is None and profile.get("preferred_difficulties"):
            params["difficulty"] = profile["preferred_difficulties"][0]
        elif args.difficulty is not None:
            params["params_source"] = "cli_override"

        # Target tasks for coverage validation (not used as a single-filter)
        params["target_tasks"] = profile.get("target_tasks", [])
        params["model_description"] = profile.get("model_description")
        params["retrieval_query_text"] = profile.get("_retrieval_query_text")

    return params


# ---------------------------------------------------------------------------
# Filtering & validation
# ---------------------------------------------------------------------------

def apply_filters(
    rows: list[dict[str, Any]],
    dataset: str | None,
    difficulty: str | None,
    task_type: str | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply filters and return filtered rows + filter stats."""
    original_count = len(rows)
    filtered = rows

    filter_stats: dict[str, int] = {"before_filter": original_count}

    if dataset:
        before = len(filtered)
        filtered = [r for r in filtered if r.get("dataset_name") == dataset]
        filter_stats["removed_by_dataset"] = before - len(filtered)

    if difficulty:
        before = len(filtered)
        filtered = [r for r in filtered if r.get("difficulty") == difficulty]
        filter_stats["removed_by_difficulty"] = before - len(filtered)

    if task_type:
        before = len(filtered)
        filtered = [r for r in filtered if r.get("task_type") == task_type]
        filter_stats["removed_by_task_type"] = before - len(filtered)

    filter_stats["after_filter"] = len(filtered)
    return filtered, filter_stats


def validate_task_coverage(
    selected_rows: list[dict[str, Any]],
    target_tasks: list[str],
) -> list[str]:
    """Check whether all target task types are represented in selected rows."""
    if not target_tasks:
        return []
    covered = {str(r.get("task_type", "")) for r in selected_rows}
    missing = [t for t in target_tasks if t not in covered]
    if missing:
        print(
            f"\n⚠️  TASK COVERAGE WARNING: The following target tasks have NO samples "
            f"in the selected benchmark: {missing}\n",
            file=sys.stderr,
        )
    return missing


# ---------------------------------------------------------------------------
# Output path & summary
# ---------------------------------------------------------------------------

def build_output_path(
    explicit_output: Path | None,
    dataset: str | None,
    difficulty: str | None,
    task_type: str | None,
    budget: int,
) -> Path:
    """Auto-generate output path based on filter conditions."""
    if explicit_output is not None:
        return explicit_output

    parts = ["benchmark"]
    if dataset:
        parts.append(f"ds-{dataset}")
    if difficulty:
        parts.append(f"diff-{difficulty}")
    if task_type:
        parts.append(f"task-{task_type}")
    parts.append(f"n{budget}")

    filename = "_".join(parts) + ".jsonl"
    return DEFAULT_OUTPUT_DIR / filename


def build_summary(
    selected_rows: list[dict[str, Any]],
    filter_stats: dict[str, int],
    params: dict[str, Any],
    missing_tasks: list[str],
    input_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    f_values = [to_float(r.get("F_i")) for r in selected_rows]
    r_values = [to_float(r.get("R_i")) for r in selected_rows]
    v_values = [to_float(r.get("V_i")) for r in selected_rows]

    summary: dict[str, Any] = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "params_source": params["params_source"],
        "filters": {
            "dataset": params["dataset"],
            "difficulty": params["difficulty"],
            "task_type": params["task_type"],
            "budget": params["budget"],
        },
        "filter_stats": filter_stats,
        "actual_selected_count": len(selected_rows),
        "is_incomplete": len(selected_rows) < params["budget"],
        "mean_F_i": rounded(mean(f_values)) if f_values else None,
        "mean_R_i": rounded(mean(r_values)) if r_values else None,
        "mean_V_i": rounded(mean(v_values)) if v_values else None,
        "by_dataset": count_field(selected_rows, "dataset_name"),
        "by_difficulty": count_field(selected_rows, "difficulty"),
        "by_task_type": count_field(selected_rows, "task_type"),
    }

    # Requirement traceability (only present when driven by query profile)
    if params["model_description"] is not None:
        summary["source_requirement"] = params["model_description"]
    if params["retrieval_query_text"] is not None:
        summary["retrieval_query"] = params["retrieval_query_text"]
    if params["target_tasks"]:
        summary["target_tasks"] = params["target_tasks"]
        summary["task_coverage_warning"] = missing_tasks if missing_tasks else None

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate final benchmark from diversity-reranked candidates. "
            "By default reads constraints from retrieval_query.json; "
            "CLI args override query file values when explicitly provided."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--query-file", type=Path, default=DEFAULT_QUERY_FILE,
        help="Path to retrieval_query.json. Set to '' to disable requirement-driven mode.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Explicit output path. If omitted, auto-generated from filters.",
    )
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--difficulty", type=str, default=None)
    parser.add_argument("--task_type", type=str, default=None)

    args = parser.parse_args()

    # --- Load requirement profile ---
    query_file = args.query_file
    if query_file and str(query_file) == "":
        query_file = None  # Allow disabling via --query-file ""

    profile = load_query_profile(query_file) if query_file else None
    params = resolve_params(args, profile)

    print(f"📋 Params source: {params['params_source']}")
    if params["model_description"]:
        print(f"📝 Requirement: {params['model_description'][:120]}...")

    # --- Read & sort ---
    rows = read_jsonl(args.input.resolve())
    rows.sort(key=lambda x: to_float(x.get("diversity_rank"), default=float("inf")))

    # --- Filter ---
    filtered_rows, filter_stats = apply_filters(
        rows, params["dataset"], params["difficulty"], params["task_type"]
    )

    # ⚠️ Warning if insufficient
    if len(filtered_rows) < params["budget"]:
        print(
            f"\n⚠️  WARNING: Only {len(filtered_rows)} samples match the filters, "
            f"but budget={params['budget']}. Output will be INCOMPLETE.\n",
            file=sys.stderr,
        )

    final_rows = filtered_rows[: params["budget"]]

    # --- Task coverage validation ---
    missing_tasks = validate_task_coverage(final_rows, params["target_tasks"])

    # --- Resolve output path ---
    output_path = build_output_path(
        explicit_output=args.output,
        dataset=params["dataset"],
        difficulty=params["difficulty"],
        task_type=params["task_type"],
        budget=params["budget"],
    )

    # --- Write outputs ---
    write_jsonl(output_path, final_rows)

    summary = build_summary(
        selected_rows=final_rows,
        filter_stats=filter_stats,
        params=params,
        missing_tasks=missing_tasks,
        input_path=args.input.resolve(),
        output_path=output_path,
    )
    summary_path = output_path.with_suffix(".summary.json")
    write_json(summary_path, summary)

    # --- Console report ---
    print("=" * 60)
    print("Benchmark Generated")
    print("=" * 60)
    print(f"Filters: dataset={params['dataset']}, difficulty={params['difficulty']}, "
          f"task_type={params['task_type']}")
    print(f"Requested budget: {params['budget']}")
    print(f"Actual selected:   {len(final_rows)}")
    print(f"Output:  {output_path}")
    print(f"Summary: {summary_path}")
    if len(final_rows) < params["budget"]:
        print("⚠️  INCOMPLETE: See warning above.")
    if missing_tasks:
        print(f"⚠️  MISSING TASKS: {missing_tasks}")
    print("=" * 60)


if __name__ == "__main__":
    main()