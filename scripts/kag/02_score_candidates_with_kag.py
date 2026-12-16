#!/usr/bin/env python3
"""
Score EvalAgent candidate samples with the global KAG memory layer.

Input:
    candidates JSONL with R_i / V_i / F_i
    data/kag/sample_profiles.jsonl
    data/kag/model_profiles.jsonl

Output:
    candidates JSONL with K_i and updated F_i

Default formula:
    F_i = 0.65 * R_i + 0.20 * V_i + 0.15 * K_i

K_i is a memory score built from:
    historical value / model weakness / verifier reliability /
    requirement match / metadata quality
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "reranking" / "fused_candidates.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "reranking" / "kag_scored_candidates.jsonl"
DEFAULT_SUMMARY = PROJECT_ROOT / "data" / "reranking" / "kag_scored_candidates.summary.json"
DEFAULT_KAG_DIR = PROJECT_ROOT / "data" / "kag"
DEFAULT_QUERY_FILE = PROJECT_ROOT / "reports" / "retrieval_query.json"


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"JSON file does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def read_json_optional(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file does not exist: {path}")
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def rounded(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def normalize_token(value: Any) -> str:
    if value is None:
        return "unknown"
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan", "unknown"}:
        return "unknown"
    return text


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


def sample_keys(row: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for field in ["sample_id", "id", "source_id", "original_id", "pilot_id", "zvec_id"]:
        value = str(row.get(field) or "").strip()
        if value and value not in keys:
            keys.append(value)
    return keys


def build_sample_profile_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    profile_map: dict[str, dict[str, Any]] = {}
    for profile in rows:
        for key in sample_keys(profile):
            profile_map[key] = profile
        sid = str(profile.get("sample_id") or "").strip()
        if sid:
            profile_map[sid] = profile
    return profile_map


def load_model_profile(path: Path, model_key: str) -> dict[str, Any]:
    if not path.is_file():
        return {}
    for row in read_jsonl(path):
        if str(row.get("model_key")) == model_key:
            return row
    return {}


def query_profile(query_file: Path | None) -> dict[str, Any]:
    data = read_json_optional(query_file)
    profile = data.get("query_profile", {}) if isinstance(data, dict) else {}
    return profile if isinstance(profile, dict) else {}


def requirement_match_score(row: dict[str, Any], profile: dict[str, Any]) -> tuple[float, dict[str, list[str]]]:
    row_domains = set(normalize_list(row.get("domain")))
    row_tasks = set(normalize_list(row.get("task_type")))
    row_abilities = set(normalize_list(row.get("ability")))
    row_datasets = set(normalize_list(row.get("dataset_name") or row.get("dataset")))
    row_difficulties = set(normalize_list(row.get("difficulty")))

    target_domains = set(normalize_list(profile.get("target_domains")))
    target_tasks = set(normalize_list(profile.get("target_tasks")))
    target_abilities = set(normalize_list(profile.get("target_abilities")))
    preferred_datasets = set(normalize_list(profile.get("preferred_datasets")))
    preferred_difficulties = set(normalize_list(profile.get("preferred_difficulties")))

    matched = {
        "domains": sorted(row_domains & target_domains),
        "tasks": sorted(row_tasks & target_tasks),
        "abilities": sorted(row_abilities & target_abilities),
        "datasets": sorted(row_datasets & preferred_datasets),
        "difficulties": sorted(row_difficulties & preferred_difficulties),
    }

    weighted_total = 0.0
    weight_sum = 0.0
    for values, targets, weight in [
        (matched["domains"], target_domains, 0.25),
        (matched["tasks"], target_tasks, 0.30),
        (matched["abilities"], target_abilities, 0.35),
        (matched["datasets"], preferred_datasets, 0.05),
        (matched["difficulties"], preferred_difficulties, 0.05),
    ]:
        if targets:
            weight_sum += weight
            weighted_total += weight * (len(values) / max(1, len(targets)))

    if weight_sum == 0:
        return 0.5, matched
    return clamp01(weighted_total / weight_sum), matched


def metadata_quality_score(row: dict[str, Any]) -> tuple[float, list[str]]:
    fields = ["dataset_name", "domain", "task_type", "difficulty"]
    flags: list[str] = []
    for field in fields:
        if normalize_token(row.get(field)) == "unknown":
            flags.append(f"unknown_{field}")
    if not normalize_list(row.get("ability")):
        flags.append("missing_ability")
    checked = len(fields) + 1
    return clamp01(1.0 - len(flags) / checked), flags


def dimension_weakness(profile: dict[str, Any], dimension: str, name: str) -> float | None:
    values = profile.get(dimension, {}) if isinstance(profile, dict) else {}
    if not isinstance(values, dict):
        return None
    metric = values.get(name)
    if not isinstance(metric, dict):
        return None
    accuracy = metric.get("accuracy")
    if accuracy is None:
        return None
    return clamp01(1.0 - safe_float(accuracy, default=0.5))


def model_weakness_score(row: dict[str, Any], sample_profile: dict[str, Any] | None, model_profile: dict[str, Any], model_key: str) -> tuple[float, list[str]]:
    reasons: list[str] = []
    scores: list[float] = []

    if sample_profile:
        known_error_models = set(normalize_list(sample_profile.get("known_error_models")))
        if model_key and model_key in known_error_models:
            scores.append(1.0)
            reasons.append("target_model_known_error_sample")
        model_results = sample_profile.get("model_results", {})
        if isinstance(model_results, dict) and model_key in model_results:
            result = model_results.get(model_key, {})
            if isinstance(result, dict):
                is_valid = int(result.get("is_valid") or 0)
                is_correct = int(result.get("is_correct") or 0)
                if is_valid and not is_correct:
                    scores.append(1.0)
                    reasons.append("target_model_incorrect_history")
                elif is_valid and is_correct:
                    scores.append(0.2)
                    reasons.append("target_model_correct_history")

    dataset = normalize_token(row.get("dataset_name") or row.get("dataset"))
    task = normalize_token(row.get("task_type"))
    difficulty = normalize_token(row.get("difficulty"))
    abilities = normalize_list(row.get("ability"))
    for dimension, name, reason_name in [
        ("by_dataset", dataset, "weak_dataset"),
        ("by_task_type", task, "weak_task_type"),
        ("by_difficulty", difficulty, "weak_difficulty"),
    ]:
        score = dimension_weakness(model_profile, dimension, name)
        if score is not None:
            scores.append(score)
            if score >= 0.5:
                reasons.append(f"{reason_name}:{name}")
    for ability in abilities:
        score = dimension_weakness(model_profile, "by_ability", ability)
        if score is not None:
            scores.append(score)
            if score >= 0.5:
                reasons.append(f"weak_ability:{ability}")

    if not scores:
        return 0.5, ["no_model_weakness_history"]
    return clamp01(max(scores) * 0.7 + (sum(scores) / len(scores)) * 0.3), reasons[:8]


def candidate_value(row: dict[str, Any], default: float) -> float:
    # Zero is a real score for unanimous model judgments.
    value = row.get("V_i")
    return safe_float(row.get("evaluation_value") if value is None else value, default)


def historical_value_score(row: dict[str, Any], sample_profile: dict[str, Any] | None) -> tuple[float, list[str]]:
    reasons: list[str] = []
    values: list[float] = []

    current_v = candidate_value(row, default=-1.0)
    if current_v >= 0:
        values.append(current_v)
        reasons.append("current_V_i")

    if sample_profile:
        mean_v = sample_profile.get("mean_V_i")
        if mean_v is not None:
            values.append(safe_float(mean_v, default=0.5))
            reasons.append("historical_mean_V_i")
        correct_rate = sample_profile.get("dedup_historical_correct_rate")
        if correct_rate is None:
            correct_rate = sample_profile.get("historical_correct_rate")
        eval_count = int(sample_profile.get("dedup_historical_eval_count") or sample_profile.get("historical_eval_count") or 0)
        if correct_rate is not None and eval_count >= 2:
            rate = safe_float(correct_rate, default=0.5)
            discrimination = 1.0 - min(abs(rate - 0.5) * 2.0, 1.0)
            values.append(discrimination)
            reasons.append("dedup_historical_discrimination_from_correct_rate")

    if not values:
        return 0.5, ["no_historical_value"]
    return clamp01(sum(values) / len(values)), reasons


def verifier_reliability_score(sample_profile: dict[str, Any] | None) -> tuple[float, list[str]]:
    if not sample_profile:
        return 0.5, ["no_verifier_history"]
    confidence = sample_profile.get("dedup_mean_judge_confidence")
    if confidence is None:
        confidence = sample_profile.get("mean_judge_confidence")
    eval_count = int(sample_profile.get("dedup_historical_eval_count") or sample_profile.get("historical_eval_count") or 0)
    valid_count = int(sample_profile.get("dedup_historical_valid_count") or sample_profile.get("historical_valid_count") or 0)
    valid_rate = valid_count / eval_count if eval_count else 0.5
    confidence_score = safe_float(confidence, default=0.5) if confidence is not None else 0.5
    return clamp01(0.7 * confidence_score + 0.3 * valid_rate), ["dedup_mean_judge_confidence", "dedup_historical_valid_rate"]


def build_kag_reason(subscores: dict[str, float], reasons: dict[str, Any], matched_terms: dict[str, list[str]]) -> str:
    parts: list[str] = []
    if any(matched_terms.values()):
        matched_text = []
        for key, values in matched_terms.items():
            if values:
                matched_text.append(f"{key}={','.join(values)}")
        parts.append("matches KAG requirement terms: " + "; ".join(matched_text))
    if subscores.get("model_weakness", 0) >= 0.7:
        parts.append("targets historical model weakness")
    if subscores.get("historical_value", 0) >= 0.7:
        parts.append("has strong historical evaluation value")
    if subscores.get("verifier_reliability", 0) >= 0.8:
        parts.append("has reliable historical judging")
    if subscores.get("metadata_quality", 0) < 1.0:
        parts.append("metadata quality warning: " + ", ".join(reasons.get("metadata_quality_flags", [])))
    if not parts:
        parts.append("uses neutral KAG memory signal")
    return "; ".join(parts)


def count_field(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counter = Counter(normalize_token(row.get(field)) for row in rows)
    return dict(counter.most_common())


def score_candidates(
    candidates: list[dict[str, Any]],
    sample_profile_map: dict[str, dict[str, Any]],
    model_profile: dict[str, Any],
    profile: dict[str, Any],
    model_key: str,
    alpha: float = 0.65,
    beta: float = 0.20,
    gamma: float = 0.15,
) -> list[dict[str, Any]]:
    """Score a frozen candidate pool with normalized fusion weights."""
    scored_rows: list[dict[str, Any]] = []

    for row in candidates:
        matched_profile = None
        match_method = "unmatched"
        for key in sample_keys(row):
            if key in sample_profile_map:
                matched_profile = sample_profile_map[key]
                match_method = key
                break
        historical_value, historical_reasons = historical_value_score(row, matched_profile)
        model_weakness, weakness_reasons = model_weakness_score(row, matched_profile, model_profile, model_key)
        verifier_reliability, verifier_reasons = verifier_reliability_score(matched_profile)
        requirement_match, matched_terms = requirement_match_score(row, profile)
        metadata_quality, metadata_flags = metadata_quality_score(row)

        subscores = {
            "historical_value": rounded(historical_value),
            "model_weakness": rounded(model_weakness),
            "verifier_reliability": rounded(verifier_reliability),
            "requirement_match": rounded(requirement_match),
            "metadata_quality": rounded(metadata_quality),
        }
        raw_k_i = (
            0.25 * historical_value
            + 0.30 * model_weakness
            + 0.20 * verifier_reliability
            + 0.15 * requirement_match
            + 0.10 * metadata_quality
        )
        k_i = clamp01(raw_k_i)
        relevance = row.get("R_i")
        if relevance is None:
            relevance = row.get("relevance_score", row.get("semantic_relevance"))
        r_i = safe_float(relevance)
        v_i = candidate_value(row, default=0.5)
        previous_f_i = safe_float(row.get("F_i") or row.get("fused_score"), default=0.0)
        f_i = alpha * r_i + beta * v_i + gamma * k_i

        reasons = {
            "historical_value": historical_reasons,
            "model_weakness": weakness_reasons,
            "verifier_reliability": verifier_reasons,
            "metadata_quality_flags": metadata_flags,
        }

        output_row = dict(row)
        output_row.update(
            {
                "F_i_without_K": rounded(previous_f_i),
                "pre_kag_fused_rank": row.get("fused_rank"),
                "K_i": rounded(k_i),
                "kag_score": rounded(k_i),
                "kag_subscores": subscores,
                "kag_profile_match_method": match_method,
                "kag_known_error_model_hit": bool(matched_profile and model_key in set(normalize_list(matched_profile.get("known_error_models")))),
                "kag_historical_eval_count": matched_profile.get("dedup_historical_eval_count", matched_profile.get("historical_eval_count")) if matched_profile else None,
                "kag_historical_correct_rate": matched_profile.get("dedup_historical_correct_rate", matched_profile.get("historical_correct_rate")) if matched_profile else None,
                "kag_mean_judge_confidence": matched_profile.get("dedup_mean_judge_confidence", matched_profile.get("mean_judge_confidence")) if matched_profile else None,
                "kag_raw_historical_eval_count": matched_profile.get("raw_historical_eval_count") if matched_profile else None,
                "kag_raw_historical_correct_rate": matched_profile.get("raw_historical_correct_rate") if matched_profile else None,
                "kag_matched_requirement_terms": matched_terms,
                "kag_reason": build_kag_reason(subscores, reasons, matched_terms),
                "kag_reasons": reasons,
                "R_i": rounded(r_i),
                "V_i": rounded(v_i),
                "F_i": rounded(f_i),
                "fused_score": rounded(f_i),
                "final_rerank_score": rounded(f_i),
                "fusion_formula": f"F_i = {alpha} * R_i + {beta} * V_i + {gamma} * K_i",
            }
        )
        scored_rows.append(output_row)

    scored_rows.sort(
        key=lambda item: (
            safe_float(item.get("F_i")),
            safe_float(item.get("K_i")),
            safe_float(item.get("R_i")),
            safe_float(item.get("V_i")),
        ),
        reverse=True,
    )
    for rank, row in enumerate(scored_rows, start=1):
        row["kag_rank"] = rank
        row["fused_rank"] = rank

    return scored_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score candidates with EvalAgent global KAG memory.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--kag-dir", type=Path, default=DEFAULT_KAG_DIR)
    parser.add_argument("--query-file", type=Path, default=DEFAULT_QUERY_FILE)
    parser.add_argument("--model-key", default="qwen_vl_plus")
    parser.add_argument("--alpha", type=float, default=0.65, help="Weight for R_i in KAG-enhanced F_i.")
    parser.add_argument("--beta", type=float, default=0.20, help="Weight for V_i in KAG-enhanced F_i.")
    parser.add_argument("--gamma", type=float, default=0.15, help="Weight for K_i in KAG-enhanced F_i.")
    args = parser.parse_args()

    if min(args.alpha, args.beta, args.gamma) < 0:
        raise ValueError("--alpha/--beta/--gamma must be non-negative.")
    total_weight = args.alpha + args.beta + args.gamma
    if total_weight <= 0:
        raise ValueError("At least one of --alpha/--beta/--gamma must be positive.")

    alpha = args.alpha / total_weight
    beta = args.beta / total_weight
    gamma = args.gamma / total_weight

    candidates = read_jsonl(args.input.resolve())
    sample_profiles = read_jsonl((args.kag_dir / "sample_profiles.jsonl").resolve())
    sample_profile_map = build_sample_profile_map(sample_profiles)
    model_profile = load_model_profile((args.kag_dir / "model_profiles.jsonl").resolve(), args.model_key)
    profile = query_profile(args.query_file.resolve() if args.query_file else None)

    scored_rows = score_candidates(
        candidates, sample_profile_map, model_profile, profile, args.model_key, alpha, beta, gamma
    )
    matched_profile_count = sum(row["kag_profile_match_method"] != "unmatched" for row in scored_rows)
    known_error_hit_count = sum(row["kag_known_error_model_hit"] for row in scored_rows)
    write_jsonl(args.output.resolve(), scored_rows)

    k_values = [safe_float(row.get("K_i")) for row in scored_rows]
    f_values = [safe_float(row.get("F_i")) for row in scored_rows]
    summary = {
        "input_file": str(args.input.resolve()),
        "output_file": str(args.output.resolve()),
        "kag_dir": str(args.kag_dir.resolve()),
        "query_file": str(args.query_file.resolve()) if args.query_file else None,
        "model_key": args.model_key,
        "formula": f"F_i = {alpha} * R_i + {beta} * V_i + {gamma} * K_i",
        "candidate_count": len(candidates),
        "scored_count": len(scored_rows),
        "matched_sample_profile_count": matched_profile_count,
        "matched_sample_profile_rate": rounded(matched_profile_count / len(candidates)) if candidates else None,
        "known_error_model_hit_count": known_error_hit_count,
        "known_error_model_hit_rate": rounded(known_error_hit_count / len(candidates)) if candidates else None,
        "mean_K_i": rounded(mean(k_values)) if k_values else None,
        "mean_F_i": rounded(mean(f_values)) if f_values else None,
        "by_dataset": count_field(scored_rows, "dataset_name"),
        "by_task_type": count_field(scored_rows, "task_type"),
        "top_samples": [
            {
                "kag_rank": row.get("kag_rank"),
                "sample_id": row.get("sample_id") or row.get("id"),
                "dataset_name": row.get("dataset_name"),
                "task_type": row.get("task_type"),
                "R_i": row.get("R_i"),
                "V_i": row.get("V_i"),
                "K_i": row.get("K_i"),
                "F_i": row.get("F_i"),
                "kag_reason": row.get("kag_reason"),
            }
            for row in scored_rows[:20]
        ],
    }
    write_json(args.summary.resolve(), summary)

    print("=" * 80)
    print("KAG candidate scoring completed")
    print("=" * 80)
    print("Candidates:", len(candidates))
    print("Matched sample profiles:", matched_profile_count)
    print("Known-error hits:", known_error_hit_count)
    print("Output:", args.output.resolve())
    print("Summary:", args.summary.resolve())


if __name__ == "__main__":
    main()
