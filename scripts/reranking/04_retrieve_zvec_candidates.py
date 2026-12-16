#!/usr/bin/env python3
"""
Retrieve dynamic candidate samples from the Academic-5 Zvec collection.

This script is intended for the end-to-end pipeline dynamic-candidate mode.
It reads a retrieval_query.json file, embeds the query, searches the full
Academic-5 Zvec index, and writes a JSONL candidate pool with R_i scores.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean
from types import ModuleType
from typing import Any

import zvec


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEARCH_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "09_search_zvec.py"
DEFAULT_QUERY_FILE = PROJECT_ROOT / "reports" / "retrieval_query.json"
DEFAULT_METADATA_FILE = PROJECT_ROOT / "data" / "processed" / "academic_5_merged.jsonl"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "data" / "reranking" / "zvec_candidates.jsonl"
DEFAULT_SUMMARY_FILE = PROJECT_ROOT / "data" / "reranking" / "zvec_candidates_summary.json"


def load_search_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("academic_zvec_search", SEARCH_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load search module from {SEARCH_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {error}") from error
            if isinstance(row, dict):
                rows.append(row)
    return rows


def rounded(value: float | None, digits: int = 6) -> float | None:
    return round(float(value), digits) if value is not None else None


def normalize_scalar(value: Any, fallback: str = "") -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def normalize_ability(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [normalize_scalar(item) for item in value if normalize_scalar(item)]
    text = normalize_scalar(value)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        return [normalize_scalar(item) for item in parsed if normalize_scalar(item)]
    if "," in text:
        return [item.strip() for item in text.split(",") if item.strip()]
    return [text]


def build_metadata_map(metadata_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    metadata_map: dict[str, dict[str, Any]] = {}
    for row in metadata_rows:
        for key in ["id", "sample_id", "original_id"]:
            value = normalize_scalar(row.get(key))
            if value:
                metadata_map.setdefault(value, row)
    return metadata_map


def first_nonempty(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, list) and not value:
            continue
        return value
    return None


def get_retrieval_query(query_file: Path) -> tuple[str, dict[str, Any] | None]:
    query_obj = read_json(query_file)
    query = normalize_scalar(query_obj.get("retrieval_query"))
    if not query:
        raise ValueError(f"Missing retrieval_query in {query_file}")
    profile = query_obj.get("query_profile")
    return query, profile if isinstance(profile, dict) else None


def convert_result(
    rank: int,
    result: Any,
    query_text: str,
    search_module: ModuleType,
    metadata_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    fields = dict(result.fields or {})
    distance = float(result.score)
    r_i = float(search_module.safe_similarity(distance))

    sample_id = (
        normalize_scalar(fields.get("id"))
        or normalize_scalar(fields.get("sample_id"))
        or normalize_scalar(fields.get("original_id"))
        or normalize_scalar(result.id)
    )
    metadata_row = metadata_map.get(sample_id) or metadata_map.get(normalize_scalar(fields.get("original_id"))) or {}
    reference_answer = first_nonempty(
        fields.get("reference_answer"),
        fields.get("answer"),
        metadata_row.get("reference_answer"),
        metadata_row.get("answer"),
    )

    row: dict[str, Any] = {
        "pilot_id": first_nonempty(fields.get("pilot_id"), metadata_row.get("pilot_id"), f"zvec_{sample_id}"),
        "id": sample_id,
        "sample_id": sample_id,
        "zvec_id": normalize_scalar(result.id),
        "dataset_name": first_nonempty(fields.get("dataset_name"), metadata_row.get("dataset_name")),
        "question": first_nonempty(fields.get("question"), metadata_row.get("question")),
        "image": first_nonempty(fields.get("image"), fields.get("image_path"), metadata_row.get("image"), metadata_row.get("image_path")),
        "image_path": first_nonempty(fields.get("image_path"), fields.get("image"), metadata_row.get("image_path"), metadata_row.get("image")),
        "answer": reference_answer,
        "reference_answer": reference_answer,
        "choices": first_nonempty(fields.get("choices"), metadata_row.get("choices"), []),
        "reasoning": first_nonempty(fields.get("reasoning"), metadata_row.get("reasoning")),
        "answer_type": first_nonempty(fields.get("answer_type"), metadata_row.get("answer_type")),
        "task_type": first_nonempty(fields.get("task_type"), metadata_row.get("task_type")),
        "image_type": first_nonempty(fields.get("image_type"), metadata_row.get("image_type")),
        "domain": first_nonempty(fields.get("domain"), metadata_row.get("domain")),
        "ability": normalize_ability(first_nonempty(fields.get("ability"), metadata_row.get("ability"))),
        "difficulty": first_nonempty(fields.get("difficulty"), metadata_row.get("difficulty")),
        "modality": first_nonempty(fields.get("modality"), metadata_row.get("modality")),
        "original_id": first_nonempty(fields.get("original_id"), metadata_row.get("original_id")),
        "zvec_distance": rounded(distance),
        "R_i": rounded(r_i),
        "relevance_score": rounded(r_i),
        "semantic_relevance": rounded(r_i),
        "query_text": query_text,
        "relevance_method": "zvec_topk_similarity",
        "embedding_model": search_module.MODEL_NAME,
        "relevance_rank": rank,
    }

    for key, value in metadata_row.items():
        row.setdefault(key, value)
    for key, value in fields.items():
        if row.get(key) in (None, "", []):
            row[key] = value

    return row


def count_field(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counter = Counter(str(row.get(field, "unknown")) for row in rows)
    return dict(counter.most_common())


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve dynamic Zvec candidates for EvalAgent.")
    parser.add_argument("--query-file", type=Path, default=DEFAULT_QUERY_FILE)
    parser.add_argument("--metadata-file", type=Path, default=DEFAULT_METADATA_FILE)
    parser.add_argument("--topk", type=int, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_FILE)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--domain", type=str, default=None)
    parser.add_argument("--task-type", type=str, default=None)
    args = parser.parse_args()

    if args.topk <= 0:
        raise ValueError("--topk must be greater than 0.")

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not set.")

    query_text, profile = get_retrieval_query(args.query_file.resolve())
    metadata_rows = read_jsonl(args.metadata_file.resolve())
    metadata_map = build_metadata_map(metadata_rows)
    search_module = load_search_module()

    query_vector = search_module.call_query_embedding_api(api_key=api_key, text=query_text)
    collection_path = search_module.COLLECTION_PATH
    if not collection_path.exists():
        raise FileNotFoundError(f"Zvec collection not found: {collection_path}")

    filter_expr = search_module.build_filter(args.dataset, args.domain, args.task_type)
    query = zvec.Query(field_name="embedding", vector=query_vector.tolist())
    if filter_expr:
        query.filter = filter_expr

    collection = zvec.open(
        path=str(collection_path),
        option=zvec.CollectionOption(read_only=True, enable_mmap=True),
    )
    raw_results = collection.query(queries=query, topk=args.topk)

    rows = [
        convert_result(
            rank=rank,
            result=result,
            query_text=query_text,
            search_module=search_module,
            metadata_map=metadata_map,
        )
        for rank, result in enumerate(raw_results, start=1)
    ]
    write_jsonl(args.output.resolve(), rows)

    r_values = [float(row["R_i"]) for row in rows if row.get("R_i") is not None]
    summary = {
        "query_file": str(args.query_file.resolve()),
        "metadata_file": str(args.metadata_file.resolve()),
        "output_file": str(args.output.resolve()),
        "candidate_source": "zvec",
        "requested_topk": args.topk,
        "retrieved_count": len(rows),
        "metadata_row_count": len(metadata_rows),
        "filter": filter_expr,
        "retrieval_query": query_text,
        "query_profile": profile,
        "embedding_model": search_module.MODEL_NAME,
        "mean_R_i": rounded(mean(r_values)) if r_values else None,
        "max_R_i": rounded(max(r_values)) if r_values else None,
        "min_R_i": rounded(min(r_values)) if r_values else None,
        "by_dataset": count_field(rows, "dataset_name"),
        "by_task_type": count_field(rows, "task_type"),
        "by_difficulty": count_field(rows, "difficulty"),
        "top_samples": [
            {
                "relevance_rank": row.get("relevance_rank"),
                "sample_id": row.get("sample_id"),
                "dataset_name": row.get("dataset_name"),
                "task_type": row.get("task_type"),
                "difficulty": row.get("difficulty"),
                "R_i": row.get("R_i"),
                "question": row.get("question"),
            }
            for row in rows[:20]
        ],
    }
    write_json(args.summary.resolve(), summary)

    print("=" * 72)
    print("Zvec candidate retrieval completed")
    print("=" * 72)
    print("Requested topk:", args.topk)
    print("Retrieved:", len(rows))
    print("Output:", args.output.resolve())
    print("Summary:", args.summary.resolve())


if __name__ == "__main__":
    main()
