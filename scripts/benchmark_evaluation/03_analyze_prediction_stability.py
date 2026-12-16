#!/usr/bin/env python3
"""Analyze prediction and judging stability across repeated EvalAgent runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


def stable_token(value: Any) -> str:
    return str(value or "").strip()


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def sample_id(row: dict[str, Any]) -> str:
    for field in ["sample_id", "id", "source_id", "original_id", "pilot_id", "zvec_id"]:
        value = stable_token(row.get(field))
        if value:
            return value
    return ""


def prediction_text(row: dict[str, Any]) -> str:
    for field in ["prediction", "model_answer", "response", "output"]:
        value = row.get(field)
        if value is not None:
            return str(value)
    return ""


def correctness_value(row: dict[str, Any]) -> int | None:
    value = row.get("is_correct")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def confidence_value(row: dict[str, Any]) -> float | None:
    value = row.get("judge_confidence")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_run(run_dir: Path, model_key: str) -> dict[str, Any]:
    summary_path = run_dir / "model_evaluation" / model_key / "results" / f"{model_key}_summary.json"
    judged_path = run_dir / "model_evaluation" / model_key / "judging" / f"{model_key}_llm_judged.jsonl"
    if not judged_path.is_file():
        judged_path = run_dir / "model_evaluation" / model_key / "judging" / f"{model_key}_auto_judged.jsonl"
    if not judged_path.is_file():
        raise FileNotFoundError(f"Could not find judged file for {run_dir}")
    summary = read_json(summary_path) if summary_path.is_file() else {}
    rows = read_jsonl(judged_path)
    by_sample = {sample_id(row): row for row in rows if sample_id(row)}
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "summary": summary,
        "judged_path": str(judged_path),
        "rows": rows,
        "by_sample": by_sample,
    }


def pairwise_agreement(samples: list[str], runs: list[dict[str, Any]]) -> dict[str, Any]:
    agreements: list[float] = []
    flip_examples: list[dict[str, Any]] = []
    for left_idx, right_idx in combinations(range(len(runs)), 2):
        left = runs[left_idx]
        right = runs[right_idx]
        matches = 0
        total = 0
        for sid in samples:
            lrow = left["by_sample"].get(sid)
            rrow = right["by_sample"].get(sid)
            if not lrow or not rrow:
                continue
            total += 1
            if prediction_text(lrow) == prediction_text(rrow):
                matches += 1
            elif len(flip_examples) < 20:
                flip_examples.append(
                    {
                        "sample_id": sid,
                        "run_a": left["run_id"],
                        "run_b": right["run_id"],
                        "correct_a": correctness_value(lrow),
                        "correct_b": correctness_value(rrow),
                        "same_prediction": False,
                        "pred_hash_a": text_hash(prediction_text(lrow)),
                        "pred_hash_b": text_hash(prediction_text(rrow)),
                    }
                )
        agreements.append(matches / total if total else 0.0)
    return {
        "pairwise_prediction_agreement": round(mean(agreements), 6) if agreements else None,
        "pairwise_prediction_agreements": [round(value, 6) for value in agreements],
        "flip_examples": flip_examples,
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    sample_sets = [set(run["by_sample"]) for run in runs]
    common_samples = sorted(set.intersection(*sample_sets)) if sample_sets else []
    prediction_flip_count = 0
    correctness_flip_count = 0
    same_prediction_but_correctness_flip = 0
    majority_correct = 0
    best_case_correct = 0
    worst_case_correct = 0
    unstable_samples: list[dict[str, Any]] = []
    confidence_values: list[float] = []

    for run in runs:
        summary = run.get("summary", {})
        overall = summary.get("overall", summary)
        if isinstance(overall, dict):
            conf = overall.get("mean_judge_confidence")
            if conf is not None:
                try:
                    confidence_values.append(float(conf))
                except (TypeError, ValueError):
                    pass

    for sid in common_samples:
        preds = [prediction_text(run["by_sample"][sid]) for run in runs]
        correctness = [correctness_value(run["by_sample"][sid]) for run in runs]
        unique_preds = len(set(preds))
        unique_correct = len(set(correctness))
        if unique_preds > 1:
            prediction_flip_count += 1
        if unique_correct > 1:
            correctness_flip_count += 1
            if unique_preds == 1:
                same_prediction_but_correctness_flip += 1
        vote = Counter(value for value in correctness if value is not None)
        if vote:
            if vote.get(1, 0) > vote.get(0, 0):
                majority_correct += 1
        if any(value == 1 for value in correctness):
            best_case_correct += 1
        if correctness and all(value == 1 for value in correctness if value is not None):
            worst_case_correct += 1
        if unique_preds > 1 or unique_correct > 1:
            unstable_samples.append(
                {
                    "sample_id": sid,
                    "prediction_variants": unique_preds,
                    "correctness_variants": unique_correct,
                    "runs": [
                        {
                            "run_id": run["run_id"],
                            "correct": correctness_value(run["by_sample"][sid]),
                            "judge_method": run["by_sample"][sid].get("judge_method"),
                            "judge_confidence": confidence_value(run["by_sample"][sid]),
                        }
                        for run in runs
                    ],
                }
            )

    stability = {
        "run_count": len(runs),
        "common_sample_count": len(common_samples),
        "prediction_flip_rate": round(prediction_flip_count / len(common_samples), 6) if common_samples else None,
        "correctness_flip_rate": round(correctness_flip_count / len(common_samples), 6) if common_samples else None,
        "same_prediction_but_correctness_flip_rate": round(same_prediction_but_correctness_flip / len(common_samples), 6) if common_samples else None,
        "majority_vote_accuracy": round(majority_correct / len(common_samples), 6) if common_samples else None,
        "best_case_accuracy": round(best_case_correct / len(common_samples), 6) if common_samples else None,
        "worst_case_accuracy": round(worst_case_correct / len(common_samples), 6) if common_samples else None,
        "mean_run_judge_confidence": round(mean(confidence_values), 6) if confidence_values else None,
        "unstable_samples": sorted(unstable_samples, key=lambda item: (-item["prediction_variants"], -item["correctness_variants"], item["sample_id"]))[:50],
    }
    pairwise = pairwise_agreement(common_samples, runs)
    stability.update(pairwise)
    return stability


def markdown_report(report: dict[str, Any]) -> str:
    stability = report["stability"]
    lines = [
        "# Prediction Stability Report",
        "",
        f"- Runs compared: {stability['run_count']}",
        f"- Common samples: {stability['common_sample_count']}",
        f"- Prediction flip rate: {stability['prediction_flip_rate']}",
        f"- Correctness flip rate: {stability['correctness_flip_rate']}",
        f"- Same-prediction correctness flip rate: {stability['same_prediction_but_correctness_flip_rate']}",
        f"- Majority vote accuracy: {stability['majority_vote_accuracy']}",
        f"- Best-case accuracy: {stability['best_case_accuracy']}",
        f"- Worst-case accuracy: {stability['worst_case_accuracy']}",
        f"- Mean run judge confidence: {stability['mean_run_judge_confidence']}",
        f"- Pairwise prediction agreement: {stability['pairwise_prediction_agreement']}",
        "",
        "## Per-Run Summary",
        "",
        "| Run | Accuracy | Correct | Incorrect | Judged File |",
        "|---|---:|---:|---:|---|",
    ]
    for run in report["runs"]:
        summary = run.get("summary", {})
        overall = summary.get("overall", summary)
        lines.append(
            "| {run_id} | {acc} | {correct} | {incorrect} | `{judged}` |".format(
                run_id=run["run_id"],
                acc=overall.get("accuracy"),
                correct=overall.get("correct"),
                incorrect=overall.get("incorrect"),
                judged=run["judged_path"],
            )
        )
    lines.extend(
        [
            "",
            "## Unstable Samples",
            "",
        ]
    )
    for item in report["stability"]["unstable_samples"][:20]:
        lines.append(
            f"- `{item['sample_id']}`: prediction_variants={item['prediction_variants']}, correctness_variants={item['correctness_variants']}"
        )
        for run in item["runs"]:
            lines.append(
                f"  - {run['run_id']}: correct={run['correct']}, judge_method={run['judge_method']}, judge_confidence={run['judge_confidence']}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze prediction stability across repeated EvalAgent runs.")
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True, help="Run directories to compare.")
    parser.add_argument("--model-key", required=True, help="Model key whose judged outputs should be compared.")
    parser.add_argument("--json-output", type=Path, required=True, help="Output JSON report.")
    parser.add_argument("--markdown-output", type=Path, required=True, help="Output Markdown report.")
    args = parser.parse_args()

    runs = [load_run(run_dir.resolve(), args.model_key) for run_dir in args.run_dirs]
    summary = summarize(runs)
    report = {
        "report_version": "prediction_stability_v1",
        "model_key": args.model_key,
        "runs": [
            {
                "run_id": run["run_id"],
                "run_dir": run["run_dir"],
                "judged_path": run["judged_path"],
                "summary": run["summary"],
            }
            for run in runs
        ],
        "stability": summary,
    }
    write_json(args.json_output.resolve(), report)
    write_text(args.markdown_output.resolve(), markdown_report(report))
    print("=" * 80)
    print("Prediction stability analysis completed")
    print("=" * 80)
    print("Runs compared:", len(runs))
    print("Common samples:", summary["common_sample_count"])
    print("Prediction flip rate:", summary["prediction_flip_rate"])
    print("Correctness flip rate:", summary["correctness_flip_rate"])
    print("JSON:", args.json_output.resolve())
    print("Markdown:", args.markdown_output.resolve())


if __name__ == "__main__":
    main()
