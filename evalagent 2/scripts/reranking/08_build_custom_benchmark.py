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
import hashlib
import json
import sys
from collections import Counter
from math import ceil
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


def normalize_bucket(value: Any) -> str:
    if value is None:
        return "unknown"
    text = str(value).strip()
    return text if text else "unknown"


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
        "target_domains": [],
        "target_abilities": [],
        "preferred_datasets": [],
        "preferred_difficulties": [],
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
        params["target_domains"] = profile.get("target_domains", [])
        params["target_abilities"] = profile.get("target_abilities", [])
        params["preferred_datasets"] = profile.get("preferred_datasets", [])
        params["preferred_difficulties"] = profile.get("preferred_difficulties", [])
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


def select_ranked_rows(
    rows: list[dict[str, Any]],
    budget: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected_rows = rows[:budget]
    return selected_rows, {
        "selection_mode": "ranked",
        "requested_budget": budget,
        "selected_count": len(selected_rows),
    }


def select_balanced_rows(
    rows: list[dict[str, Any]],
    budget: int,
    max_dataset_ratio: float,
    max_task_ratio: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Select a balanced benchmark while preserving the incoming rank order.

    The first pass enforces both dataset and task caps. If the candidate pool
    cannot fill the requested budget under those caps, the second pass relaxes
    the task cap, and the final pass relaxes all caps. This keeps the benchmark
    complete without inventing samples or discarding relevance entirely.
    """
    dataset_cap = max(1, ceil(budget * max_dataset_ratio))
    task_cap = max(1, ceil(budget * max_task_ratio))

    selected_rows: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    dataset_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()

    def maybe_select(
        row_index: int,
        row: dict[str, Any],
        enforce_dataset_cap: bool,
        enforce_task_cap: bool,
    ) -> None:
        if len(selected_rows) >= budget or row_index in selected_ids:
            return

        dataset_name = normalize_bucket(
            row.get("dataset_name")
            or row.get("dataset")
        )
        task_type = normalize_bucket(
            row.get("task_type")
        )

        if enforce_dataset_cap and dataset_counts[dataset_name] >= dataset_cap:
            return
        if enforce_task_cap and task_counts[task_type] >= task_cap:
            return

        selected_rows.append(row)
        selected_ids.add(row_index)
        dataset_counts[dataset_name] += 1
        task_counts[task_type] += 1

    for index, row in enumerate(rows):
        maybe_select(
            index,
            row,
            enforce_dataset_cap=True,
            enforce_task_cap=True,
        )

    for index, row in enumerate(rows):
        maybe_select(
            index,
            row,
            enforce_dataset_cap=True,
            enforce_task_cap=False,
        )

    for index, row in enumerate(rows):
        maybe_select(
            index,
            row,
            enforce_dataset_cap=False,
            enforce_task_cap=False,
        )

    stats = {
        "selection_mode": "balanced",
        "requested_budget": budget,
        "selected_count": len(selected_rows),
        "max_dataset_ratio": max_dataset_ratio,
        "max_task_ratio": max_task_ratio,
        "dataset_cap": dataset_cap,
        "task_cap": task_cap,
        "cap_relaxed": len(selected_rows) > 0
        and (
            any(count > dataset_cap for count in dataset_counts.values())
            or any(count > task_cap for count in task_counts.values())
        ),
        "selected_by_dataset": dict(dataset_counts.most_common()),
        "selected_by_task_type": dict(task_counts.most_common()),
    }
    return selected_rows, stats



# ---------------------------------------------------------------------------
# KAG-lite recommendation trace
# ---------------------------------------------------------------------------

def stable_hash(value: Any, length: int = 16) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def normalize_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def sample_identifier(row: dict[str, Any]) -> str:
    for field in ["sample_id", "pilot_id", "id", "original_id", "zvec_id"]:
        value = str(row.get(field) or "").strip()
        if value:
            return value
    return stable_hash(row)


def build_matched_requirement_terms(row: dict[str, Any], params: dict[str, Any]) -> dict[str, list[str]]:
    row_domains = set(normalize_list(row.get("domain")))
    row_tasks = set(normalize_list(row.get("task_type")))
    row_abilities = set(normalize_list(row.get("ability")))
    row_datasets = set(normalize_list(row.get("dataset_name") or row.get("dataset")))
    row_difficulties = set(normalize_list(row.get("difficulty")))

    return {
        "domains": sorted(row_domains & set(normalize_list(params.get("target_domains")))),
        "tasks": sorted(row_tasks & set(normalize_list(params.get("target_tasks")))),
        "abilities": sorted(row_abilities & set(normalize_list(params.get("target_abilities")))),
        "datasets": sorted(row_datasets & set(normalize_list(params.get("preferred_datasets")))),
        "difficulties": sorted(row_difficulties & set(normalize_list(params.get("preferred_difficulties")))),
    }


def quality_flags(row: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    for field in ["R_i", "V_i", "F_i"]:
        if row.get(field) is None:
            flags.append(f"missing_{field}")
    for field in ["dataset_name", "task_type", "difficulty", "domain"]:
        if normalize_bucket(row.get(field)).lower() == "unknown":
            flags.append(f"unknown_{field}")
    if not normalize_list(row.get("ability")):
        flags.append("missing_ability")
    if not str(row.get("question") or "").strip():
        flags.append("missing_question")
    if not str(row.get("reference_answer") or row.get("answer") or "").strip():
        flags.append("missing_reference_answer")
    return flags


def build_selection_reason(
    row: dict[str, Any],
    params: dict[str, Any],
    selection_mode: str,
    matched_terms: dict[str, list[str]],
) -> str:
    reasons: list[str] = []
    r_i = to_float(row.get("R_i"), default=0.0)
    v_i = to_float(row.get("V_i"), default=0.0)
    f_i = to_float(row.get("F_i"), default=0.0)

    if any(matched_terms.values()):
        matched_text = []
        for label, values in matched_terms.items():
            if values:
                matched_text.append(f"{label}={','.join(values)}")
        reasons.append("matches requirement constraints: " + "; ".join(matched_text))
    elif r_i > 0:
        reasons.append("retrieved by semantic similarity to the generated retrieval query")

    if r_i >= 0.5:
        reasons.append(f"high semantic relevance R_i={r_i:.3f}")
    elif r_i > 0:
        reasons.append(f"semantic relevance R_i={r_i:.3f}")

    if v_i >= 0.75:
        reasons.append(f"high evaluation value V_i={v_i:.3f}")
    elif v_i > 0:
        reasons.append(f"evaluation value V_i={v_i:.3f}")

    if f_i > 0:
        reasons.append(f"fused rank score F_i={f_i:.3f}")
    k_i = to_float(row.get("K_i"), default=0.0)
    if k_i > 0:
        reasons.append(f"KAG memory score K_i={k_i:.3f}")
    kag_reason = str(row.get("kag_reason") or "").strip()
    if kag_reason:
        reasons.append("KAG reason: " + kag_reason)

    diversity_reasons = normalize_list(row.get("diversity_reasons"))
    if diversity_reasons:
        reasons.append("adds diversity: " + ", ".join(diversity_reasons))

    if selection_mode == "balanced":
        reasons.append("selected in balanced mode to preserve rank while limiting dataset/task concentration")
    else:
        reasons.append("selected in ranked mode by final rerank order")

    return "; ".join(reasons)


def build_recommendation_trace_rows(
    selected_rows: list[dict[str, Any]],
    params: dict[str, Any],
    selection_stats: dict[str, Any],
    input_path: Path,
    output_path: Path,
    run_id: str | None,
    requirement: str | None,
) -> list[dict[str, Any]]:
    trace_rows: list[dict[str, Any]] = []
    effective_run_id = run_id or output_path.parent.parent.name
    requirement_text = requirement or params.get("model_description") or ""
    requirement_id = "requirement:" + stable_hash(requirement_text or params)

    for selection_rank, row in enumerate(selected_rows, start=1):
        sid = sample_identifier(row)
        matched_terms = build_matched_requirement_terms(row, params)
        flags = quality_flags(row)
        trace_rows.append(
            {
                "trace_version": "kag_lite_recommendation_trace_v1",
                "run_id": effective_run_id,
                "requirement_id": requirement_id,
                "requirement": requirement_text,
                "node_id": f"selection:{effective_run_id}:{selection_rank}:{sid}",
                "node_type": "BenchmarkSelection",
                "sample_node_id": f"sample:{sid}",
                "sample_id": sid,
                "pilot_id": row.get("pilot_id"),
                "dataset_name": row.get("dataset_name") or row.get("dataset"),
                "question": row.get("question"),
                "domain": row.get("domain"),
                "task_type": row.get("task_type"),
                "ability": row.get("ability"),
                "difficulty": row.get("difficulty"),
                "scores": {
                    "R_i": rounded(to_float(row.get("R_i"))) if row.get("R_i") is not None else None,
                    "V_i": rounded(to_float(row.get("V_i"))) if row.get("V_i") is not None else None,
                    "F_i": rounded(to_float(row.get("F_i"))) if row.get("F_i") is not None else None,
                    "K_i": rounded(to_float(row.get("K_i"))) if row.get("K_i") is not None else None,
                    "F_i_without_K": rounded(to_float(row.get("F_i_without_K"))) if row.get("F_i_without_K") is not None else None,
                    "diversity_bonus": rounded(to_float(row.get("diversity_bonus"))) if row.get("diversity_bonus") is not None else None,
                    "diversity_adjusted_score": rounded(to_float(row.get("diversity_adjusted_score"))) if row.get("diversity_adjusted_score") is not None else None,
                },
                "ranks": {
                    "zvec_rank": row.get("zvec_rank"),
                    "relevance_rank": row.get("relevance_rank"),
                    "fused_rank": row.get("fused_rank"),
                    "kag_rank": row.get("kag_rank"),
                    "pre_kag_fused_rank": row.get("pre_kag_fused_rank"),
                    "diversity_rank": row.get("diversity_rank"),
                    "selection_rank": selection_rank,
                },
                "selection": {
                    "selection_mode": selection_stats.get("selection_mode"),
                    "requested_budget": selection_stats.get("requested_budget"),
                    "matched_requirement_terms": matched_terms,
                    "selection_reason": build_selection_reason(row, params, str(selection_stats.get("selection_mode")), matched_terms),
                    "diversity_reasons": normalize_list(row.get("diversity_reasons")),
                    "kag_reason": row.get("kag_reason"),
                    "kag_subscores": row.get("kag_subscores"),
                    "kag_known_error_model_hit": row.get("kag_known_error_model_hit"),
                    "quality_flags": flags,
                },
                "action": {
                    "type": "select_benchmark_sample",
                    "input_candidate_file": str(input_path),
                    "output_benchmark_file": str(output_path),
                },
                "observation": {
                    "selected": True,
                    "selection_rank": selection_rank,
                    "candidate_source": row.get("relevance_method") or row.get("source") or "unknown",
                    "value_match_method": row.get("value_match_method"),
                    "fusion_formula": row.get("fusion_formula"),
                },
                "verification": {
                    "status": "ok" if not flags else "warn",
                    "quality_flags": flags,
                },
            }
        )

    return trace_rows


def summarize_trace_rows(trace_rows: list[dict[str, Any]]) -> dict[str, Any]:
    score_keys = ["R_i", "V_i", "F_i", "K_i"]
    score_summary: dict[str, Any] = {}
    for key in score_keys:
        values = [row["scores"].get(key) for row in trace_rows if row.get("scores", {}).get(key) is not None]
        score_summary[f"mean_{key}"] = rounded(mean(values)) if values else None

    quality_counter: Counter[str] = Counter()
    for row in trace_rows:
        quality_counter.update(row.get("selection", {}).get("quality_flags", []))

    return {
        "trace_version": "kag_lite_recommendation_trace_v1",
        "selected_count": len(trace_rows),
        "by_dataset": count_field(trace_rows, "dataset_name"),
        "by_task_type": count_field(trace_rows, "task_type"),
        "by_difficulty": count_field(trace_rows, "difficulty"),
        "score_summary": score_summary,
        "quality_flag_counts": dict(quality_counter.most_common()),
    }


def build_run_graph(
    trace_rows: list[dict[str, Any]],
    params: dict[str, Any],
    selection_stats: dict[str, Any],
    input_path: Path,
    output_path: Path,
    trace_path: Path,
    run_id: str | None,
    requirement: str | None,
) -> dict[str, Any]:
    effective_run_id = run_id or output_path.parent.parent.name
    requirement_text = requirement or params.get("model_description") or ""
    requirement_node = "requirement:" + stable_hash(requirement_text or params)
    nodes = [
        {"node_id": f"run:{effective_run_id}", "node_type": "Run", "attrs": {"run_id": effective_run_id}},
        {"node_id": requirement_node, "node_type": "Requirement", "attrs": {"text": requirement_text}},
        {"node_id": f"action:{effective_run_id}:build_custom_benchmark", "node_type": "Action", "attrs": {"selection_mode": selection_stats.get("selection_mode")}},
        {"node_id": f"candidate_set:{stable_hash(str(input_path))}", "node_type": "CandidateSet", "attrs": {"path": str(input_path)}},
        {"node_id": f"benchmark:{stable_hash(str(output_path))}", "node_type": "Benchmark", "attrs": {"path": str(output_path), "selected_count": len(trace_rows)}},
        {"node_id": f"trace:{stable_hash(str(trace_path))}", "node_type": "TraceFile", "attrs": {"path": str(trace_path)}},
    ]
    edges = [
        {"src": f"run:{effective_run_id}", "rel": "has_requirement", "dst": requirement_node, "attrs": {}},
        {"src": requirement_node, "rel": "drives", "dst": f"action:{effective_run_id}:build_custom_benchmark", "attrs": {}},
        {"src": f"candidate_set:{stable_hash(str(input_path))}", "rel": "input_to", "dst": f"action:{effective_run_id}:build_custom_benchmark", "attrs": {}},
        {"src": f"action:{effective_run_id}:build_custom_benchmark", "rel": "produces", "dst": f"benchmark:{stable_hash(str(output_path))}", "attrs": {}},
        {"src": f"benchmark:{stable_hash(str(output_path))}", "rel": "explained_by", "dst": f"trace:{stable_hash(str(trace_path))}", "attrs": {}},
    ]
    for row in trace_rows[:200]:
        sample_node = row.get("sample_node_id")
        nodes.append({"node_id": sample_node, "node_type": "Sample", "attrs": {"dataset_name": row.get("dataset_name"), "task_type": row.get("task_type"), "ability": row.get("ability"), "difficulty": row.get("difficulty")}})
        edges.append({"src": f"benchmark:{stable_hash(str(output_path))}", "rel": "contains", "dst": sample_node, "attrs": {"selection_rank": row.get("ranks", {}).get("selection_rank")}})
    return {
        "graph_version": "kag_lite_run_graph_v1",
        "run_id": effective_run_id,
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "summary": summarize_trace_rows(trace_rows),
        "source_files": {
            "candidate_input": str(input_path),
            "benchmark": str(output_path),
            "recommendation_trace": str(trace_path),
        },
        "nodes": nodes,
        "edges": edges,
    }


def write_recommendation_trace(
    trace_path: Path | None,
    run_graph_path: Path | None,
    selected_rows: list[dict[str, Any]],
    params: dict[str, Any],
    selection_stats: dict[str, Any],
    input_path: Path,
    output_path: Path,
    run_id: str | None,
    requirement: str | None,
) -> tuple[Path | None, Path | None]:
    if trace_path is None and run_graph_path is None:
        return None, None

    trace_rows = build_recommendation_trace_rows(
        selected_rows=selected_rows,
        params=params,
        selection_stats=selection_stats,
        input_path=input_path,
        output_path=output_path,
        run_id=run_id,
        requirement=requirement,
    )

    if trace_path is not None:
        write_jsonl(trace_path, trace_rows)

    if run_graph_path is not None:
        graph_trace_path = trace_path or output_path.with_suffix(".recommendation_trace.jsonl")
        run_graph = build_run_graph(
            trace_rows=trace_rows,
            params=params,
            selection_stats=selection_stats,
            input_path=input_path,
            output_path=output_path,
            trace_path=graph_trace_path,
            run_id=run_id,
            requirement=requirement,
        )
        write_json(run_graph_path, run_graph)

    return trace_path, run_graph_path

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
    selection_stats: dict[str, Any],
    input_path: Path,
    output_path: Path,
    recommendation_trace_path: Path | None = None,
    run_graph_path: Path | None = None,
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
        "selection": selection_stats,
        "actual_selected_count": len(selected_rows),
        "is_incomplete": len(selected_rows) < params["budget"],
        "mean_F_i": rounded(mean(f_values)) if f_values else None,
        "mean_R_i": rounded(mean(r_values)) if r_values else None,
        "mean_V_i": rounded(mean(v_values)) if v_values else None,
        "by_dataset": count_field(selected_rows, "dataset_name"),
        "by_difficulty": count_field(selected_rows, "difficulty"),
        "by_task_type": count_field(selected_rows, "task_type"),
    }

    if recommendation_trace_path is not None:
        summary["recommendation_trace"] = str(recommendation_trace_path)
    if run_graph_path is not None:
        summary["run_graph"] = str(run_graph_path)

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
    parser.add_argument(
        "--selection-mode",
        choices=["ranked", "balanced"],
        default="ranked",
        help=(
            "ranked keeps the original top-N behavior. balanced preserves rank "
            "order but applies dataset/task caps before relaxing them if needed."
        ),
    )
    parser.add_argument(
        "--max-dataset-ratio",
        type=float,
        default=0.66,
        help="Balanced mode cap for one dataset's share of the benchmark.",
    )
    parser.add_argument(
        "--max-task-ratio",
        type=float,
        default=0.50,
        help="Balanced mode cap for one task type's share of the benchmark.",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Optional run id for KAG-lite trace records.")
    parser.add_argument("--requirement", type=str, default=None, help="Optional raw requirement text for KAG-lite trace records.")
    parser.add_argument("--recommendation-trace", type=Path, default=None, help="Optional KAG-lite selected-sample trace JSONL output.")
    parser.add_argument("--run-graph", type=Path, default=None, help="Optional KAG-lite run graph JSON output.")

    args = parser.parse_args()

    if not (0 < args.max_dataset_ratio <= 1):
        raise ValueError("--max-dataset-ratio must be in (0, 1].")
    if not (0 < args.max_task_ratio <= 1):
        raise ValueError("--max-task-ratio must be in (0, 1].")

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

    if args.selection_mode == "balanced":
        final_rows, selection_stats = select_balanced_rows(
            filtered_rows,
            params["budget"],
            max_dataset_ratio=args.max_dataset_ratio,
            max_task_ratio=args.max_task_ratio,
        )
    else:
        final_rows, selection_stats = select_ranked_rows(
            filtered_rows,
            params["budget"],
        )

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

    recommendation_trace_path, run_graph_path = write_recommendation_trace(
        trace_path=args.recommendation_trace,
        run_graph_path=args.run_graph,
        selected_rows=final_rows,
        params=params,
        selection_stats=selection_stats,
        input_path=args.input.resolve(),
        output_path=output_path,
        run_id=args.run_id,
        requirement=args.requirement,
    )

    summary = build_summary(
        selected_rows=final_rows,
        filter_stats=filter_stats,
        params=params,
        missing_tasks=missing_tasks,
        selection_stats=selection_stats,
        input_path=args.input.resolve(),
        output_path=output_path,
        recommendation_trace_path=recommendation_trace_path,
        run_graph_path=run_graph_path,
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
    print(f"Selection mode:   {args.selection_mode}")
    print(f"Actual selected:   {len(final_rows)}")
    print(f"Output:  {output_path}")
    print(f"Summary: {summary_path}")
    if recommendation_trace_path is not None:
        print(f"Recommendation trace: {recommendation_trace_path}")
    if run_graph_path is not None:
        print(f"Run graph: {run_graph_path}")
    if len(final_rows) < params["budget"]:
        print("⚠️  INCOMPLETE: See warning above.")
    if missing_tasks:
        print(f"⚠️  MISSING TASKS: {missing_tasks}")
    print("=" * 60)


if __name__ == "__main__":
    main()
