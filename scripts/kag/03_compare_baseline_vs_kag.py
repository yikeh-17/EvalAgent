#!/usr/bin/env python3
"""Compare baseline and KAG-enhanced EvalAgent benchmark recommendations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KAG_DIR = PROJECT_ROOT / "data" / "kag"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {error}") from error
            if isinstance(value, dict):
                rows.append(value)
    return rows


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def normalize_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    if "," in text:
        return [item.strip() for item in text.split(",") if item.strip()]
    return [text]


def sample_id(row: dict[str, Any]) -> str:
    for field in ["sample_id", "id", "source_id", "original_id", "pilot_id", "zvec_id"]:
        value = str(row.get(field) or "").strip()
        if value:
            return value
    return ""


def trace_sample_id(row: dict[str, Any]) -> str:
    return str(row.get("sample_id") or row.get("pilot_id") or "").strip()


def build_profile_map(kag_dir: Path) -> dict[str, dict[str, Any]]:
    profile_map: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(kag_dir / "sample_profiles.jsonl"):
        sid = str(row.get("sample_id") or "").strip()
        if sid:
            profile_map[sid] = row
        for field in ["pilot_id", "id", "source_id", "original_id"]:
            value = str(row.get(field) or "").strip()
            if value:
                profile_map[value] = row
    return profile_map


def find_profile(row: dict[str, Any], profile_map: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    for key in [sample_id(row), str(row.get("pilot_id") or "").strip(), str(row.get("id") or "").strip()]:
        if key and key in profile_map:
            return profile_map[key]
    return None


def query_targets(query_file: Path) -> dict[str, list[str]]:
    query = read_json(query_file)
    profile = query.get("query_profile", {}) if isinstance(query.get("query_profile"), dict) else {}
    return {
        "target_domains": normalize_list(profile.get("target_domains")),
        "target_tasks": normalize_list(profile.get("target_tasks")),
        "target_abilities": normalize_list(profile.get("target_abilities")),
        "preferred_datasets": normalize_list(profile.get("preferred_datasets")),
        "preferred_difficulties": normalize_list(profile.get("preferred_difficulties")),
    }


def target_hit(row: dict[str, Any], targets: dict[str, list[str]]) -> dict[str, bool]:
    domains = set(normalize_list(row.get("domain")))
    tasks = set(normalize_list(row.get("task_type")))
    abilities = set(normalize_list(row.get("ability")))
    datasets = set(normalize_list(row.get("dataset_name") or row.get("dataset")))
    difficulties = set(normalize_list(row.get("difficulty")))
    return {
        "domain": bool(domains & set(targets.get("target_domains", []))) if targets.get("target_domains") else False,
        "task": bool(tasks & set(targets.get("target_tasks", []))) if targets.get("target_tasks") else False,
        "ability": bool(abilities & set(targets.get("target_abilities", []))) if targets.get("target_abilities") else False,
        "dataset": bool(datasets & set(targets.get("preferred_datasets", []))) if targets.get("preferred_datasets") else False,
        "difficulty": bool(difficulties & set(targets.get("preferred_difficulties", []))) if targets.get("preferred_difficulties") else False,
    }


def unknown_metadata_count(row: dict[str, Any]) -> int:
    count = 0
    for field in ["dataset_name", "domain", "task_type", "difficulty"]:
        value = str(row.get(field) or "").strip().lower()
        if value in {"", "none", "unknown", "null", "nan"}:
            count += 1
    if not normalize_list(row.get("ability")):
        count += 1
    return count


def trace_score(trace_rows: list[dict[str, Any]], sid: str, key: str) -> float | None:
    for row in trace_rows:
        if trace_sample_id(row) == sid:
            scores = row.get("scores", {})
            if isinstance(scores, dict):
                return safe_float(scores.get(key))
    return None


def summarize_run(
    run_dir: Path,
    profile_map: dict[str, dict[str, Any]],
    targets: dict[str, list[str]],
    model_key: str,
    high_confidence_threshold: float,
) -> dict[str, Any]:
    benchmark_files = sorted((run_dir / "benchmark").glob("benchmark_n*.jsonl"))
    benchmark_files = [path for path in benchmark_files if "benchmark_eval_" not in path.name]
    if not benchmark_files:
        raise FileNotFoundError(f"No benchmark_n*.jsonl found under {run_dir / 'benchmark'}")
    benchmark_path = benchmark_files[-1]
    rows = read_jsonl(benchmark_path)
    trace_path = run_dir / "recommendation_trace.jsonl"
    trace_rows = read_jsonl(trace_path) if trace_path.exists() else []

    ids = [sample_id(row) for row in rows]
    target_hits = Counter()
    known_error_hits = 0
    high_conf_errors = 0
    profile_matches = 0
    judge_confidences: list[float] = []
    historical_correct_rates: list[float] = []
    diagnostic_scores: list[float] = []
    historical_eval_counts: list[int] = []
    unknown_total = 0
    k_values: list[float] = []
    r_values: list[float] = []
    v_values: list[float] = []
    f_values: list[float] = []
    profile_known_error_models: Counter[str] = Counter()

    for row in rows:
        sid = sample_id(row)
        hit_map = target_hit(row, targets)
        target_hits.update({key: int(value) for key, value in hit_map.items()})
        unknown_total += unknown_metadata_count(row)
        for score_key, values in [("R_i", r_values), ("V_i", v_values), ("F_i", f_values), ("K_i", k_values)]:
            value = safe_float(row.get(score_key))
            if value is None and trace_rows:
                value = trace_score(trace_rows, sid, score_key)
            if value is not None:
                values.append(value)

        profile = find_profile(row, profile_map)
        if not profile:
            continue
        profile_matches += 1
        eval_count = int(profile.get("dedup_historical_eval_count") or profile.get("historical_eval_count") or 0)
        historical_eval_counts.append(eval_count)
        correct_rate = safe_float(profile.get("dedup_historical_correct_rate"))
        if correct_rate is None:
            correct_rate = safe_float(profile.get("historical_correct_rate"))
        if correct_rate is not None:
            historical_correct_rates.append(correct_rate)
            diagnostic_scores.append(1.0 - min(abs(correct_rate - 0.5) * 2.0, 1.0))
        confidence = safe_float(profile.get("dedup_mean_judge_confidence"))
        if confidence is None:
            confidence = safe_float(profile.get("mean_judge_confidence"))
        if confidence is not None:
            judge_confidences.append(confidence)
        known_error_models = set(normalize_list(profile.get("known_error_models")))
        profile_known_error_models.update(known_error_models)
        if model_key in known_error_models:
            known_error_hits += 1
        model_results = profile.get("model_results", {})
        result = model_results.get(model_key) if isinstance(model_results, dict) else None
        if isinstance(result, dict):
            is_valid = int(result.get("is_valid") or 0)
            is_correct = int(result.get("is_correct") or 0)
            confidence = safe_float(result.get("judge_confidence"))
            if is_valid and not is_correct and confidence is not None and confidence >= high_confidence_threshold:
                high_conf_errors += 1

    count = len(rows)
    def avg(values: list[float] | list[int]) -> float | None:
        return round(mean(values), 6) if values else None

    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "benchmark_file": str(benchmark_path),
        "trace_file": str(trace_path) if trace_path.exists() else None,
        "selected_count": count,
        "sample_ids": ids,
        "profile_match_count": profile_matches,
        "profile_match_rate": round(profile_matches / count, 6) if count else None,
        "target_domain_hit_rate": round(target_hits["domain"] / count, 6) if count else None,
        "target_task_hit_rate": round(target_hits["task"] / count, 6) if count else None,
        "target_ability_hit_rate": round(target_hits["ability"] / count, 6) if count else None,
        "known_error_model_hit_count": known_error_hits,
        "known_error_model_hit_rate": round(known_error_hits / count, 6) if count else None,
        "high_confidence_error_count": high_conf_errors,
        "high_confidence_error_rate": round(high_conf_errors / count, 6) if count else None,
        "mean_judge_confidence": avg(judge_confidences),
        "mean_historical_correct_rate": avg(historical_correct_rates),
        "mean_model_discrimination_score": avg(diagnostic_scores),
        "mean_historical_eval_count": avg(historical_eval_counts),
        "unknown_metadata_total": unknown_total,
        "unknown_metadata_per_sample": round(unknown_total / count, 6) if count else None,
        "mean_R_i": avg(r_values),
        "mean_V_i": avg(v_values),
        "mean_K_i": avg(k_values),
        "mean_F_i": avg(f_values),
        "by_dataset": dict(Counter(str(row.get("dataset_name") or row.get("dataset") or "unknown") for row in rows).most_common()),
        "by_task_type": dict(Counter(str(row.get("task_type") or "unknown") for row in rows).most_common()),
        "known_error_models_distribution": dict(profile_known_error_models.most_common()),
    }


def comparison_summary(baseline: dict[str, Any], kag: dict[str, Any]) -> dict[str, Any]:
    baseline_ids = set(baseline["sample_ids"])
    kag_ids = set(kag["sample_ids"])
    overlap = baseline_ids & kag_ids
    base_count = baseline["selected_count"] or 1
    kag_count = kag["selected_count"] or 1
    metrics = [
        "known_error_model_hit_rate",
        "high_confidence_error_rate",
        "target_ability_hit_rate",
        "target_task_hit_rate",
        "mean_judge_confidence",
        "mean_model_discrimination_score",
        "unknown_metadata_per_sample",
        "mean_K_i",
        "mean_F_i",
    ]
    deltas = {}
    for metric in metrics:
        b = baseline.get(metric)
        k = kag.get(metric)
        deltas[metric] = None if b is None or k is None else round(k - b, 6)
    return {
        "overlap_count": len(overlap),
        "baseline_unique_count": len(baseline_ids - kag_ids),
        "kag_unique_count": len(kag_ids - baseline_ids),
        "overlap_rate_vs_baseline": round(len(overlap) / base_count, 6),
        "overlap_rate_vs_kag": round(len(overlap) / kag_count, 6),
        "deltas_kag_minus_baseline": deltas,
    }


def markdown_report(report: dict[str, Any]) -> str:
    baseline = report["baseline"]
    kag = report["kag"]
    comparison = report["comparison"]
    deltas = comparison["deltas_kag_minus_baseline"]
    lines = [
        "# KAG Validation Report",
        "",
        f"- Baseline run: `{baseline['run_id']}`",
        f"- KAG run: `{kag['run_id']}`",
        f"- Model key: `{report['model_key']}`",
        f"- Selected count: {baseline['selected_count']} vs {kag['selected_count']}",
        f"- Overlap: {comparison['overlap_count']} samples ({pct(comparison['overlap_rate_vs_baseline'])} of baseline)",
        "",
        "## Key Metrics",
        "",
        "| Metric | Baseline | KAG | Delta |",
        "|---|---:|---:|---:|",
    ]
    metric_labels = {
        "known_error_model_hit_rate": "Target model known-error hit rate",
        "high_confidence_error_rate": "High-confidence historical error rate",
        "target_ability_hit_rate": "Target ability hit rate",
        "target_task_hit_rate": "Target task hit rate",
        "mean_judge_confidence": "Mean judge confidence",
        "mean_model_discrimination_score": "Mean discrimination score",
        "unknown_metadata_per_sample": "Unknown metadata per sample",
        "mean_K_i": "Mean K_i",
        "mean_F_i": "Mean F_i",
    }
    for key, label in metric_labels.items():
        b = baseline.get(key)
        k = kag.get(key)
        d = deltas.get(key)
        def fmt(value: Any) -> str:
            if value is None:
                return "N/A"
            if "rate" in key or "confidence" in key or "score" in key or key.startswith("mean_"):
                return f"{float(value):.4f}"
            return str(value)
        lines.append(f"| {label} | {fmt(b)} | {fmt(k)} | {fmt(d)} |")

    lines.extend([
        "",
        "## Distribution",
        "",
        "### Baseline Dataset Distribution",
        "",
        "```json",
        json.dumps(baseline["by_dataset"], ensure_ascii=False, indent=2),
        "```",
        "",
        "### KAG Dataset Distribution",
        "",
        "```json",
        json.dumps(kag["by_dataset"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Interpretation",
        "",
    ])
    hit_delta = deltas.get("known_error_model_hit_rate")
    conf_delta = deltas.get("mean_judge_confidence")
    ability_delta = deltas.get("target_ability_hit_rate")
    if hit_delta is not None and hit_delta > 0:
        lines.append(f"- KAG increased target-model historical weakness coverage by {hit_delta:.4f}.")
    elif hit_delta is not None:
        lines.append(f"- KAG did not increase target-model historical weakness coverage in this offline run ({hit_delta:.4f}).")
    if ability_delta is not None and ability_delta < 0:
        lines.append(f"- Target ability coverage decreased by {ability_delta:.4f}; this may indicate KAG scoring is over-prioritizing history over requirement fit.")
    elif ability_delta is not None:
        lines.append(f"- Target ability coverage changed by {ability_delta:.4f}.")
    if conf_delta is not None:
        lines.append(f"- Mean judge confidence changed by {conf_delta:.4f}.")
    lines.append("- This validation compares recommendation quality only; it does not run model inference.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline vs KAG-enhanced benchmark recommendations.")
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--kag-run-dir", type=Path, required=True)
    parser.add_argument("--query-file", type=Path, required=True)
    parser.add_argument("--kag-dir", type=Path, default=DEFAULT_KAG_DIR)
    parser.add_argument("--model-key", default="qwen_vl_plus")
    parser.add_argument("--high-confidence-threshold", type=float, default=0.9)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    args = parser.parse_args()

    profile_map = build_profile_map(args.kag_dir.resolve())
    targets = query_targets(args.query_file.resolve())
    baseline = summarize_run(
        args.baseline_run_dir.resolve(),
        profile_map,
        targets,
        args.model_key,
        args.high_confidence_threshold,
    )
    kag = summarize_run(
        args.kag_run_dir.resolve(),
        profile_map,
        targets,
        args.model_key,
        args.high_confidence_threshold,
    )
    report = {
        "report_version": "kag_validation_v1",
        "model_key": args.model_key,
        "targets": targets,
        "baseline": baseline,
        "kag": kag,
        "comparison": comparison_summary(baseline, kag),
    }
    write_json(args.json_output.resolve(), report)
    write_text(args.markdown_output.resolve(), markdown_report(report))

    print("=" * 80)
    print("KAG validation comparison completed")
    print("=" * 80)
    print("Baseline:", baseline["run_id"])
    print("KAG:", kag["run_id"])
    print("Overlap:", report["comparison"]["overlap_count"])
    print("Known-error hit rate:", baseline["known_error_model_hit_rate"], "->", kag["known_error_model_hit_rate"])
    print("Mean judge confidence:", baseline["mean_judge_confidence"], "->", kag["mean_judge_confidence"])
    print("JSON:", args.json_output.resolve())
    print("Markdown:", args.markdown_output.resolve())


if __name__ == "__main__":
    main()
