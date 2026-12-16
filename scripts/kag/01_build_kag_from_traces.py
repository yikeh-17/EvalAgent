#!/usr/bin/env python3
"""
Build a lightweight global KAG from EvalAgent run artifacts.

This script turns per-run KAG-lite traces and legacy evaluation artifacts into
persistent graph tables and reusable profiles. It intentionally uses JSONL/JSON
instead of a graph database so the project remains easy to run in demos.

Inputs, by priority:
1. data/evaluation_runs/<run_id>/recommendation_trace.jsonl
2. data/evaluation_runs/<run_id>/run_graph.json
3. Legacy benchmark JSONL files when trace is unavailable
4. Model evaluation summaries and judged JSONL files

Outputs:
- data/kag/nodes.jsonl
- data/kag/edges.jsonl
- data/kag/sample_profiles.jsonl
- data/kag/model_profiles.jsonl
- data/kag/error_patterns.jsonl
- data/kag/kag_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "data" / "evaluation_runs"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "kag"


def stable_hash(value: Any, length: int = 20) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def normalize_token(value: Any, fallback: str = "unknown") -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def normalize_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def first_present(row: dict[str, Any], fields: list[str]) -> Any:
    for field in fields:
        value = row.get(field)
        if value not in (None, ""):
            return value
    return None


def sample_id_from_row(row: dict[str, Any]) -> str:
    for field in ["sample_id", "pilot_id", "id", "original_id", "source_id", "zvec_id"]:
        value = normalize_token(row.get(field), fallback="")
        if value:
            return value
    return "row_" + stable_hash(row)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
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
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


class KagBuilder:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self.sample_profiles: dict[str, dict[str, Any]] = {}
        self.model_profiles: dict[str, dict[str, Any]] = {}
        self.error_patterns: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self.error_pattern_judgment_signatures: set[str] = set()
        self.stats: Counter[str] = Counter()

    def add_node(self, node_id: str, node_type: str, attrs: dict[str, Any] | None = None) -> None:
        attrs = attrs or {}
        node = self.nodes.setdefault(
            node_id,
            {
                "node_id": node_id,
                "node_type": node_type,
                "attrs": {},
            },
        )
        node["node_type"] = node_type
        node["attrs"].update({k: v for k, v in attrs.items() if v is not None})

    def add_edge(self, src: str, rel: str, dst: str, attrs: dict[str, Any] | None = None) -> None:
        attrs = attrs or {}
        edge_id = stable_hash({"src": src, "rel": rel, "dst": dst, "attrs": attrs})
        key = (src, rel, dst, edge_id)
        self.edges[key] = {
            "edge_id": edge_id,
            "src": src,
            "rel": rel,
            "dst": dst,
            "attrs": attrs,
        }

    def sample_profile(self, sample_id: str) -> dict[str, Any]:
        return self.sample_profiles.setdefault(
            sample_id,
            {
                "sample_id": sample_id,
                "dataset_name": None,
                "domain": None,
                "task_type": None,
                "ability": [],
                "difficulty": None,
                "question_hash": None,
                "selection_count": 0,
                "recommendation_runs": [],
                "score_values": {"R_i": [], "V_i": [], "F_i": []},
                "historical_eval_count": 0,
                "historical_valid_count": 0,
                "historical_correct_count": 0,
                "historical_incorrect_count": 0,
                "judge_confidences": [],
                "judge_methods": Counter(),
                "dedup_judgments": {},
                "model_results": {},
                "known_error_models": [],
            },
        )

    def model_profile(self, model_key: str) -> dict[str, Any]:
        return self.model_profiles.setdefault(
            model_key,
            {
                "model_key": model_key,
                "model_ids": [],
                "summary_runs": [],
                "judged_eval_count": 0,
                "judged_correct_count": 0,
                "judged_invalid_count": 0,
                "overall_by_run": [],
                "by_dataset": defaultdict(lambda: Counter(total=0, valid=0, correct=0, incorrect=0, invalid=0, unresolved=0)),
                "by_task_type": defaultdict(lambda: Counter(total=0, valid=0, correct=0, incorrect=0, invalid=0, unresolved=0)),
                "by_ability": defaultdict(lambda: Counter(total=0, valid=0, correct=0, incorrect=0, invalid=0, unresolved=0)),
                "by_difficulty": defaultdict(lambda: Counter(total=0, valid=0, correct=0, incorrect=0, invalid=0, unresolved=0)),
                "judge_methods": Counter(),
            },
        )

    def add_sample_metadata(self, row: dict[str, Any]) -> str:
        sid = sample_id_from_row(row)
        dataset_name = row.get("dataset_name") or row.get("dataset")
        domain = row.get("domain")
        task_type = row.get("task_type")
        difficulty = row.get("difficulty")
        abilities = normalize_list(row.get("ability"))
        question = row.get("question")

        sample_node = f"sample:{sid}"
        self.add_node(
            sample_node,
            "Sample",
            {
                "sample_id": sid,
                "pilot_id": row.get("pilot_id"),
                "dataset_name": dataset_name,
                "domain": domain,
                "task_type": task_type,
                "difficulty": difficulty,
                "question_hash": stable_hash(question) if question else None,
            },
        )
        profile = self.sample_profile(sid)
        for key, value in {
            "dataset_name": dataset_name,
            "domain": domain,
            "task_type": task_type,
            "difficulty": difficulty,
            "question_hash": stable_hash(question) if question else None,
        }.items():
            if value is not None:
                profile[key] = value
        if abilities:
            profile["ability"] = sorted(set(profile.get("ability", [])) | set(abilities))

        if dataset_name:
            dataset_node = f"dataset:{normalize_token(dataset_name)}"
            self.add_node(dataset_node, "Dataset", {"name": dataset_name})
            self.add_edge(sample_node, "from_dataset", dataset_node)
        if domain:
            domain_node = f"domain:{normalize_token(domain)}"
            self.add_node(domain_node, "Domain", {"name": domain})
            self.add_edge(sample_node, "has_domain", domain_node)
        if task_type:
            task_node = f"task_type:{normalize_token(task_type)}"
            self.add_node(task_node, "TaskType", {"name": task_type})
            self.add_edge(sample_node, "has_task_type", task_node)
        if difficulty:
            difficulty_node = f"difficulty:{normalize_token(difficulty)}"
            self.add_node(difficulty_node, "Difficulty", {"name": difficulty})
            self.add_edge(sample_node, "has_difficulty", difficulty_node)
        for ability in abilities:
            ability_node = f"ability:{normalize_token(ability)}"
            self.add_node(ability_node, "Ability", {"name": ability})
            self.add_edge(sample_node, "requires_ability", ability_node)
        return sid

    def add_trace_row(self, run_id: str, row: dict[str, Any]) -> None:
        sid = self.add_sample_metadata(row)
        selection = row.get("selection", {}) if isinstance(row.get("selection"), dict) else {}
        scores = row.get("scores", {}) if isinstance(row.get("scores"), dict) else {}
        ranks = row.get("ranks", {}) if isinstance(row.get("ranks"), dict) else {}
        selection_rank = ranks.get("selection_rank")
        selection_node = row.get("node_id") or f"selection:{run_id}:{selection_rank}:{sid}"
        run_node = f"run:{run_id}"
        sample_node = f"sample:{sid}"

        self.add_node(
            selection_node,
            "BenchmarkSelection",
            {
                "run_id": run_id,
                "sample_id": sid,
                "selection_rank": selection_rank,
                "selection_mode": selection.get("selection_mode"),
                "selection_reason": selection.get("selection_reason"),
                "R_i": scores.get("R_i"),
                "V_i": scores.get("V_i"),
                "F_i": scores.get("F_i"),
            },
        )
        self.add_edge(run_node, "selected", selection_node, {"rank": selection_rank})
        self.add_edge(selection_node, "selects_sample", sample_node)

        requirement_id = row.get("requirement_id")
        requirement_text = row.get("requirement")
        if requirement_id:
            self.add_node(requirement_id, "Requirement", {"text": requirement_text})
            self.add_edge(requirement_id, "drives_selection", selection_node)

        profile = self.sample_profile(sid)
        profile["selection_count"] += 1
        if run_id not in profile["recommendation_runs"]:
            profile["recommendation_runs"].append(run_id)
        for score_key in ["R_i", "V_i", "F_i"]:
            value = safe_float(scores.get(score_key))
            if value is not None:
                profile["score_values"][score_key].append(value)
        self.stats["trace_rows"] += 1

    def add_legacy_benchmark_row(self, run_id: str, benchmark_path: Path, row: dict[str, Any], rank: int) -> None:
        sid = self.add_sample_metadata(row)
        run_node = f"run:{run_id}"
        sample_node = f"sample:{sid}"
        self.add_edge(run_node, "selected_legacy_benchmark_sample", sample_node, {"rank": rank, "benchmark": str(benchmark_path)})
        profile = self.sample_profile(sid)
        if run_id not in profile["recommendation_runs"]:
            profile["recommendation_runs"].append(run_id)
        self.stats["legacy_benchmark_rows"] += 1

    def add_judged_row(self, run_id: str, model_key: str, row: dict[str, Any]) -> None:
        sid = self.add_sample_metadata(row)
        model_id = row.get("model_id")
        sample_node = f"sample:{sid}"
        model_node = f"model:{model_key}"
        judge_node = f"judge_result:{run_id}:{model_key}:{sid}:{stable_hash(row.get('prediction'))}"
        is_valid = safe_int(row.get("is_valid"), default=0)
        is_correct = safe_int(row.get("is_correct"), default=0)
        confidence = safe_float(row.get("judge_confidence"))
        judge_method = row.get("judge_method")

        self.add_node(model_node, "Model", {"model_key": model_key, "model_id": model_id, "provider": row.get("provider")})
        self.add_node(
            judge_node,
            "JudgeResult",
            {
                "run_id": run_id,
                "model_key": model_key,
                "sample_id": sid,
                "is_valid": is_valid,
                "is_correct": is_correct,
                "judge_method": judge_method,
                "judge_confidence": confidence,
                "judge_reason_hash": stable_hash(row.get("judge_reason")) if row.get("judge_reason") else None,
            },
        )
        self.add_edge(model_node, "answered_sample", sample_node, {"run_id": run_id})
        self.add_edge(sample_node, "has_judge_result", judge_node)
        self.add_edge(model_node, "has_judge_result", judge_node)

        profile = self.sample_profile(sid)
        profile["historical_eval_count"] += 1
        if is_valid:
            profile["historical_valid_count"] += 1
        if is_correct:
            profile["historical_correct_count"] += 1
        elif is_valid:
            profile["historical_incorrect_count"] += 1
        if confidence is not None:
            profile["judge_confidences"].append(confidence)
        if judge_method:
            profile["judge_methods"][str(judge_method)] += 1
        profile["model_results"][model_key] = {
            "run_id": run_id,
            "model_id": model_id,
            "is_valid": is_valid,
            "is_correct": is_correct,
            "judge_method": judge_method,
            "judge_confidence": confidence,
        }
        if is_valid and not is_correct and model_key not in profile["known_error_models"]:
            profile["known_error_models"].append(model_key)
        signature = self.judgment_signature(sid, model_key, row)
        record = {
            "signature": signature,
            "run_id": run_id,
            "model_id": model_id,
            "model_key": model_key,
            "is_valid": is_valid,
            "is_correct": is_correct,
            "judge_method": judge_method,
            "judge_confidence": confidence,
            "question_hash": stable_hash(first_present(row, ["question", "query", "prompt"])) if first_present(row, ["question", "query", "prompt"]) else None,
            "answer_hash": stable_hash(first_present(row, ["answer", "gold_answer", "ground_truth", "reference_answer", "label"])) if first_present(row, ["answer", "gold_answer", "ground_truth", "reference_answer", "label"]) else None,
            "prediction_hash": stable_hash(first_present(row, ["prediction", "model_answer", "response", "output"])) if first_present(row, ["prediction", "model_answer", "response", "output"]) else None,
        }
        existing = profile["dedup_judgments"].get(signature)
        if existing is None or self.judgment_record_rank(record) > self.judgment_record_rank(existing):
            profile["dedup_judgments"][signature] = record

        model_profile = self.model_profile(model_key)
        if model_id and model_id not in model_profile["model_ids"]:
            model_profile["model_ids"].append(model_id)
        model_profile["judged_eval_count"] += 1
        model_profile["judged_correct_count"] += is_correct
        model_profile["judged_invalid_count"] += 0 if is_valid else 1
        if judge_method:
            model_profile["judge_methods"][str(judge_method)] += 1

        if is_valid and not is_correct and signature not in self.error_pattern_judgment_signatures:
            self.error_pattern_judgment_signatures.add(signature)
            self.add_error_pattern(run_id, model_key, row)
        self.stats["judged_rows"] += 1

    def judgment_signature(self, sid: str, model_key: str, row: dict[str, Any]) -> str:
        payload = {
            "sample_id": sid,
            "model_key": model_key,
            "question": first_present(row, ["question", "query", "prompt"]),
            "answer": first_present(row, ["answer", "gold_answer", "ground_truth", "reference_answer", "label"]),
            "prediction": first_present(row, ["prediction", "model_answer", "response", "output"]),
            "judge_method": row.get("judge_method"),
            "judge_model": row.get("judge_model") or row.get("judge_model_key"),
        }
        return stable_hash(payload, length=32)

    def judgment_record_rank(self, record: dict[str, Any]) -> tuple[int, float, str]:
        confidence = safe_float(record.get("judge_confidence"), default=-1.0)
        return (safe_int(record.get("is_valid")), confidence if confidence is not None else -1.0, str(record.get("run_id") or ""))

    def add_error_pattern(self, run_id: str, model_key: str, row: dict[str, Any]) -> None:
        dataset = normalize_token(row.get("dataset_name") or row.get("dataset"))
        task = normalize_token(row.get("task_type"))
        abilities = normalize_list(row.get("ability")) or ["unknown"]
        reason = normalize_token(row.get("judge_reason"), fallback="")
        for ability in abilities:
            key = (model_key, dataset, task, ability)
            pattern = self.error_patterns.setdefault(
                key,
                {
                    "model_key": model_key,
                    "dataset_name": dataset,
                    "task_type": task,
                    "ability": ability,
                    "incorrect_count": 0,
                    "runs": Counter(),
                    "example_sample_ids": [],
                    "judge_reason_hashes": Counter(),
                },
            )
            pattern["incorrect_count"] += 1
            pattern["runs"][run_id] += 1
            sid = sample_id_from_row(row)
            if len(pattern["example_sample_ids"]) < 5 and sid not in pattern["example_sample_ids"]:
                pattern["example_sample_ids"].append(sid)
            if reason:
                pattern["judge_reason_hashes"][stable_hash(reason)] += 1

    def add_summary(self, run_id: str, summary_path: Path, summary: dict[str, Any]) -> None:
        model_keys = summary.get("model_keys")
        if isinstance(model_keys, list) and model_keys:
            model_key = str(model_keys[0])
        else:
            model_key = summary_path.name.replace("_summary.json", "")
        profile = self.model_profile(model_key)
        model_ids = summary.get("model_ids", [])
        if isinstance(model_ids, list):
            for model_id in model_ids:
                if model_id and model_id not in profile["model_ids"]:
                    profile["model_ids"].append(model_id)
        profile["summary_runs"].append({"run_id": run_id, "summary_path": str(summary_path)})
        overall = summary.get("overall", {}) if isinstance(summary.get("overall"), dict) else {}
        profile["overall_by_run"].append({"run_id": run_id, **overall})
        self.add_dimension_metrics(profile, "by_dataset", summary.get("by_dataset", {}))
        self.add_dimension_metrics(profile, "by_task_type", summary.get("by_task_type", {}))
        self.add_dimension_metrics(profile, "by_ability", summary.get("by_ability", {}))
        self.add_dimension_metrics(profile, "by_difficulty", summary.get("by_difficulty", {}))
        self.add_node(f"model:{model_key}", "Model", {"model_key": model_key, "model_ids": profile["model_ids"]})
        self.add_node(f"summary:{run_id}:{model_key}", "EvaluationSummary", {"path": str(summary_path), **overall})
        self.add_edge(f"model:{model_key}", "has_summary", f"summary:{run_id}:{model_key}")
        self.stats["summary_files"] += 1

    def add_dimension_metrics(self, profile: dict[str, Any], field: str, metrics: Any) -> None:
        if not isinstance(metrics, dict):
            return
        for name, values in metrics.items():
            if not isinstance(values, dict):
                continue
            counter = profile[field][str(name)]
            for metric in ["total", "valid", "correct", "incorrect", "invalid", "unresolved"]:
                counter[metric] += safe_int(values.get(metric), default=0)

    def finalize_sample_profiles(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for profile in self.sample_profiles.values():
            raw_eval = profile["historical_eval_count"]
            raw_valid = profile["historical_valid_count"]
            raw_correct = profile["historical_correct_count"]
            raw_incorrect = profile["historical_incorrect_count"]
            score_values = profile.pop("score_values")
            raw_judge_confidences = profile.pop("judge_confidences")
            raw_judge_methods = profile.pop("judge_methods")
            dedup_judgments = list(profile.pop("dedup_judgments").values())
            dedup_eval = len(dedup_judgments)
            dedup_valid = sum(safe_int(row.get("is_valid")) for row in dedup_judgments)
            dedup_correct = sum(safe_int(row.get("is_correct")) for row in dedup_judgments)
            dedup_incorrect = sum(1 for row in dedup_judgments if safe_int(row.get("is_valid")) and not safe_int(row.get("is_correct")))
            dedup_confidences = [safe_float(row.get("judge_confidence")) for row in dedup_judgments if safe_float(row.get("judge_confidence")) is not None]
            dedup_judge_methods = Counter(str(row.get("judge_method")) for row in dedup_judgments if row.get("judge_method"))
            dedup_model_results = self.latest_result_by_model(dedup_judgments)
            dedup_known_error_models = sorted(
                model_key
                for model_key, result in dedup_model_results.items()
                if safe_int(result.get("is_valid")) and not safe_int(result.get("is_correct"))
            )
            row = dict(profile)
            row["raw_historical_eval_count"] = raw_eval
            row["raw_historical_valid_count"] = raw_valid
            row["raw_historical_correct_count"] = raw_correct
            row["raw_historical_incorrect_count"] = raw_incorrect
            row["raw_historical_correct_rate"] = round(raw_correct / raw_valid, 6) if raw_valid else None
            row["raw_mean_judge_confidence"] = round(sum(raw_judge_confidences) / len(raw_judge_confidences), 6) if raw_judge_confidences else None
            row["raw_judge_method_counts"] = dict(raw_judge_methods.most_common())
            row["raw_known_error_models"] = sorted(profile.get("known_error_models", []))
            row["raw_model_results_last_seen"] = profile.get("model_results", {})
            row["dedup_historical_eval_count"] = dedup_eval
            row["dedup_historical_valid_count"] = dedup_valid
            row["dedup_historical_correct_count"] = dedup_correct
            row["dedup_historical_incorrect_count"] = dedup_incorrect
            row["dedup_historical_correct_rate"] = round(dedup_correct / dedup_valid, 6) if dedup_valid else None
            row["dedup_mean_judge_confidence"] = round(sum(dedup_confidences) / len(dedup_confidences), 6) if dedup_confidences else None
            row["dedup_judge_method_counts"] = dict(dedup_judge_methods.most_common())
            row["dedup_judgment_count"] = dedup_eval
            row["historical_eval_count"] = dedup_eval
            row["historical_valid_count"] = dedup_valid
            row["historical_correct_count"] = dedup_correct
            row["historical_incorrect_count"] = dedup_incorrect
            row["historical_correct_rate"] = row["dedup_historical_correct_rate"]
            row["mean_judge_confidence"] = row["dedup_mean_judge_confidence"]
            row["judge_method_counts"] = row["dedup_judge_method_counts"]
            row["model_results"] = dedup_model_results
            row["known_error_models"] = dedup_known_error_models
            row["mean_R_i"] = self.mean_or_none(score_values["R_i"])
            row["mean_V_i"] = self.mean_or_none(score_values["V_i"])
            row["mean_F_i"] = self.mean_or_none(score_values["F_i"])
            self.stats["dedup_judged_rows"] += dedup_eval
            self.stats["dedup_duplicate_judged_rows"] += max(0, raw_eval - dedup_eval)
            rows.append(row)
        return sorted(rows, key=lambda item: (-safe_int(item.get("historical_eval_count")), item.get("sample_id", "")))

    def latest_result_by_model(self, judgments: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for judgment in judgments:
            model_key = str(judgment.get("model_key") or "")
            if not model_key:
                continue
            current = results.get(model_key)
            if current is None or self.judgment_record_rank(judgment) > self.judgment_record_rank(current):
                results[model_key] = {
                    "run_id": judgment.get("run_id"),
                    "model_id": judgment.get("model_id"),
                    "is_valid": judgment.get("is_valid"),
                    "is_correct": judgment.get("is_correct"),
                    "judge_method": judgment.get("judge_method"),
                    "judge_confidence": judgment.get("judge_confidence"),
                    "question_hash": judgment.get("question_hash"),
                    "answer_hash": judgment.get("answer_hash"),
                    "prediction_hash": judgment.get("prediction_hash"),
                }
        return results

    def finalize_model_profiles(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for profile in self.model_profiles.values():
            row = dict(profile)
            row["by_dataset"] = self.finalize_dimension(row["by_dataset"])
            row["by_task_type"] = self.finalize_dimension(row["by_task_type"])
            row["by_ability"] = self.finalize_dimension(row["by_ability"])
            row["by_difficulty"] = self.finalize_dimension(row["by_difficulty"])
            row["judge_method_counts"] = dict(row.pop("judge_methods").most_common())
            judged = safe_int(row.get("judged_eval_count"))
            correct = safe_int(row.get("judged_correct_count"))
            invalid = safe_int(row.get("judged_invalid_count"))
            valid = judged - invalid
            row["judged_accuracy"] = round(correct / valid, 6) if valid > 0 else None
            rows.append(row)
        return sorted(rows, key=lambda item: item.get("model_key", ""))

    def finalize_dimension(self, values: dict[str, Counter[str]]) -> dict[str, dict[str, Any]]:
        output: dict[str, dict[str, Any]] = {}
        for name, counter in values.items():
            total = counter.get("total", 0)
            valid = counter.get("valid", 0)
            correct = counter.get("correct", 0)
            output[name] = dict(counter)
            output[name]["accuracy"] = round(correct / valid, 6) if valid else None
            output[name]["total"] = total
        return dict(sorted(output.items(), key=lambda item: (-item[1].get("total", 0), item[0])))

    def finalize_error_patterns(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for pattern in self.error_patterns.values():
            row = dict(pattern)
            row["runs"] = dict(pattern["runs"].most_common())
            row["judge_reason_hashes"] = dict(pattern["judge_reason_hashes"].most_common(10))
            rows.append(row)
        return sorted(rows, key=lambda item: (-item["incorrect_count"], item["model_key"], item["dataset_name"], item["task_type"], item["ability"]))

    def mean_or_none(self, values: list[float]) -> float | None:
        return round(sum(values) / len(values), 6) if values else None


def discover_run_dirs(runs_root: Path, run_glob: str) -> list[Path]:
    return sorted(path for path in runs_root.glob(run_glob) if path.is_dir())


def benchmark_files_for_run(run_dir: Path) -> list[Path]:
    benchmark_dir = run_dir / "benchmark"
    if not benchmark_dir.is_dir():
        return []
    return sorted(
        path
        for path in benchmark_dir.glob("benchmark_n*.jsonl")
        if "benchmark_eval_" not in path.name
    )


def judged_files_for_run(run_dir: Path) -> list[Path]:
    search_roots = []
    model_eval = run_dir / "model_evaluation"
    if model_eval.is_dir():
        search_roots.append(model_eval)
    # Some offline full-scale evaluation folders use
    # <run_id>/<model_key>/judging/*.jsonl directly.
    if any(path.is_dir() and (path / "judging").is_dir() for path in run_dir.iterdir()):
        search_roots.append(run_dir)

    files: list[Path] = []
    for root in search_roots:
        files.extend(root.glob("*/judging/*_llm_judged.jsonl"))
    if not files:
        for root in search_roots:
            files.extend(root.glob("*/judging/*_auto_judged.jsonl"))
    return sorted(set(files))


def summary_files_for_run(run_dir: Path) -> list[Path]:
    search_roots = []
    model_eval = run_dir / "model_evaluation"
    if model_eval.is_dir():
        search_roots.append(model_eval)
    if any(path.is_dir() and (path / "results").is_dir() for path in run_dir.iterdir()):
        search_roots.append(run_dir)

    files: list[Path] = []
    for root in search_roots:
        files.extend(root.glob("*/results/*_summary.json"))
    return sorted(set(files))


def model_key_from_judged_path(path: Path) -> str:
    try:
        return path.parents[1].name
    except IndexError:
        return path.name.split("_")[0]


def process_run(builder: KagBuilder, run_dir: Path, include_legacy_benchmarks: bool, include_judging: bool) -> None:
    run_id = run_dir.name
    manifest = read_json(run_dir / "manifest.json") or {}
    run_node = f"run:{run_id}"
    builder.add_node(
        run_node,
        "Run",
        {
            "run_id": run_id,
            "created_at": manifest.get("created_at"),
            "requirement": manifest.get("requirement"),
            "candidate_source": manifest.get("candidate_source"),
            "benchmark_selection_mode": manifest.get("benchmark_selection_mode"),
            "benchmark_size": manifest.get("benchmark_size"),
            "model_key": manifest.get("model_key"),
            "status": manifest.get("status"),
            "run_dir": str(run_dir),
        },
    )
    builder.stats["run_dirs_seen"] += 1

    requirement = manifest.get("requirement")
    if requirement:
        requirement_node = "requirement:" + stable_hash(requirement)
        builder.add_node(requirement_node, "Requirement", {"text": requirement})
        builder.add_edge(run_node, "has_requirement", requirement_node)

    trace_path = run_dir / "recommendation_trace.jsonl"
    trace_rows = read_jsonl(trace_path)
    if trace_rows:
        builder.add_node(f"trace:{run_id}", "TraceFile", {"path": str(trace_path), "row_count": len(trace_rows)})
        builder.add_edge(run_node, "has_trace", f"trace:{run_id}")
        for row in trace_rows:
            builder.add_trace_row(run_id, row)
        builder.stats["runs_with_trace"] += 1
    elif include_legacy_benchmarks:
        for benchmark_path in benchmark_files_for_run(run_dir):
            rows = read_jsonl(benchmark_path)
            if rows:
                builder.add_node(f"benchmark:{run_id}:{benchmark_path.name}", "Benchmark", {"path": str(benchmark_path), "row_count": len(rows)})
                builder.add_edge(run_node, "has_benchmark", f"benchmark:{run_id}:{benchmark_path.name}")
                for rank, row in enumerate(rows, start=1):
                    builder.add_legacy_benchmark_row(run_id, benchmark_path, row, rank)
        if benchmark_files_for_run(run_dir):
            builder.stats["runs_with_legacy_benchmark"] += 1

    for summary_path in summary_files_for_run(run_dir):
        summary = read_json(summary_path)
        if summary:
            builder.add_summary(run_id, summary_path, summary)

    if include_judging:
        for judged_path in judged_files_for_run(run_dir):
            model_key = model_key_from_judged_path(judged_path)
            rows = read_jsonl(judged_path)
            for row in rows:
                builder.add_judged_row(run_id, model_key, row)


def build_summary(
    builder: KagBuilder,
    run_count: int,
    output_dir: Path,
    sample_profiles: list[dict[str, Any]],
    model_profiles: list[dict[str, Any]],
    error_patterns: list[dict[str, Any]],
) -> dict[str, Any]:
    node_type_counts = Counter(node["node_type"] for node in builder.nodes.values())
    edge_type_counts = Counter(edge["rel"] for edge in builder.edges.values())
    return {
        "kag_version": "evalagent_kag_v1",
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "run_count": run_count,
        "output_dir": str(output_dir),
        "counts": {
            "nodes": len(builder.nodes),
            "edges": len(builder.edges),
            "sample_profiles": len(sample_profiles),
            "model_profiles": len(model_profiles),
            "error_patterns": len(error_patterns),
            **dict(builder.stats),
        },
        "node_type_counts": dict(node_type_counts.most_common()),
        "edge_type_counts": dict(edge_type_counts.most_common()),
        "top_error_patterns": error_patterns[:20],
        "output_files": {
            "nodes": str(output_dir / "nodes.jsonl"),
            "edges": str(output_dir / "edges.jsonl"),
            "sample_profiles": str(output_dir / "sample_profiles.jsonl"),
            "model_profiles": str(output_dir / "model_profiles.jsonl"),
            "error_patterns": str(output_dir / "error_patterns.jsonl"),
            "summary": str(output_dir / "kag_summary.json"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build global EvalAgent KAG JSONL tables from run artifacts.")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-glob", default="*", help="Glob pattern under --runs-root.")
    parser.add_argument("--no-legacy-benchmarks", action="store_true", help="Do not fall back to benchmark JSONL when a run has no trace.")
    parser.add_argument("--no-judging", action="store_true", help="Do not read judged JSONL files.")
    args = parser.parse_args()

    runs_root = args.runs_root.resolve()
    output_dir = args.output_dir.resolve()
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Runs root does not exist: {runs_root}")

    run_dirs = discover_run_dirs(runs_root, args.run_glob)
    builder = KagBuilder()
    for run_dir in run_dirs:
        process_run(
            builder=builder,
            run_dir=run_dir,
            include_legacy_benchmarks=not args.no_legacy_benchmarks,
            include_judging=not args.no_judging,
        )

    sample_profiles = builder.finalize_sample_profiles()
    model_profiles = builder.finalize_model_profiles()
    error_patterns = builder.finalize_error_patterns()
    summary = build_summary(
        builder=builder,
        run_count=len(run_dirs),
        output_dir=output_dir,
        sample_profiles=sample_profiles,
        model_profiles=model_profiles,
        error_patterns=error_patterns,
    )

    nodes = sorted(builder.nodes.values(), key=lambda row: (row["node_type"], row["node_id"]))
    edges = sorted(builder.edges.values(), key=lambda row: (row["rel"], row["src"], row["dst"]))
    write_jsonl(output_dir / "nodes.jsonl", nodes)
    write_jsonl(output_dir / "edges.jsonl", edges)
    write_jsonl(output_dir / "sample_profiles.jsonl", sample_profiles)
    write_jsonl(output_dir / "model_profiles.jsonl", model_profiles)
    write_jsonl(output_dir / "error_patterns.jsonl", error_patterns)
    write_json(output_dir / "kag_summary.json", summary)

    print("=" * 80)
    print("EvalAgent global KAG built")
    print("=" * 80)
    print("Runs scanned:", len(run_dirs))
    print("Nodes:", len(nodes))
    print("Edges:", len(edges))
    print("Sample profiles:", len(sample_profiles))
    print("Model profiles:", len(model_profiles))
    print("Error patterns:", len(error_patterns))
    print("Output dir:", output_dir)
    print("Summary:", output_dir / "kag_summary.json")


if __name__ == "__main__":
    main()
