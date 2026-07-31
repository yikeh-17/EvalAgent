#!/usr/bin/env python3
"""
Compute R_i for all pilot_250 samples.

R_i means semantic relevance between the user's retrieval query
and each pilot sample.

Input:
    reports/retrieval_query.json
    data/value_pilot/pilot_250.jsonl
    data/vector_db/academic_5_embeddings_raw.jsonl

Output:
    data/reranking/pilot_250_relevance.jsonl
    data/reranking/pilot_250_relevance_summary.json

Method:
    1. Read retrieval_query from reports/retrieval_query.json
    2. Use DashScope qwen3-vl-embedding to embed the query text
    3. Find each pilot sample's embedding by id
    4. Compute cosine similarity:
        R_i = cosine_similarity(query_embedding, sample_embedding)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_QUERY_FILE = PROJECT_ROOT / "reports/retrieval_query.json"

DEFAULT_PILOT_FILE = (
    PROJECT_ROOT
    / "data/value_pilot/pilot_250.jsonl"
)

DEFAULT_EMBEDDING_RAW_FILE = (
    PROJECT_ROOT
    / "data/vector_db/academic_5_embeddings_raw.jsonl"
)

DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/reranking/pilot_250_relevance.jsonl"
)

DEFAULT_SUMMARY_FILE = (
    PROJECT_ROOT
    / "data/reranking/pilot_250_relevance_summary.json"
)

API_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/"
    "embeddings/multimodal-embedding/multimodal-embedding"
)

MODEL_NAME = "qwen3-vl-embedding"
EMBEDDING_DIMENSION = 1024

MAX_RETRIES = 5
RETRY_WAIT_SECONDS = 5
REQUEST_TIMEOUT = 180


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    value = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")

    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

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


def get_retrieval_query(query_file: Path) -> str:
    query_obj = read_json(query_file)

    query = str(query_obj.get("retrieval_query", "")).strip()

    if not query:
        raise ValueError(
            f"Missing non-empty retrieval_query in {query_file}"
        )

    return query


def call_query_embedding_api(
    api_key: str,
    text: str,
) -> np.ndarray:
    contents = [
        {
            "text": text,
        }
    ]

    payload = {
        "model": MODEL_NAME,
        "input": {
            "contents": contents,
        },
        "parameters": {
            "enable_fusion": True,
            "dimension": EMBEDDING_DIMENSION,
        },
    }

    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(
                API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )

            if response.status_code == 429:
                wait_time = RETRY_WAIT_SECONDS * attempt
                print(f"API rate limited. Waiting {wait_time}s...")
                time.sleep(wait_time)
                continue

            if not response.ok:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.text}"
                )

            try:
                result = response.json()
            except ValueError as error:
                raise RuntimeError(
                    f"API returned a non-JSON response: {response.text}"
                ) from error

            embeddings = (
                result
                .get("output", {})
                .get("embeddings", [])
            )

            if not embeddings:
                raise RuntimeError(
                    f"No embedding returned by API: {result}"
                )

            embedding = embeddings[0].get("embedding")

            if embedding is None:
                raise RuntimeError(
                    f"Unexpected API response format: {result}"
                )

            if not isinstance(embedding, list):
                raise RuntimeError(
                    f"Embedding is not a list: {type(embedding)}"
                )

            if len(embedding) != EMBEDDING_DIMENSION:
                raise RuntimeError(
                    f"Expected {EMBEDDING_DIMENSION} dimensions, "
                    f"got {len(embedding)}"
                )

            vector = np.asarray(embedding, dtype=np.float32)

            if not np.isfinite(vector).all():
                raise RuntimeError("Query embedding contains NaN or Inf.")

            if np.linalg.norm(vector) == 0:
                raise RuntimeError("Query embedding is an all-zero vector.")

            return vector

        except Exception as error:
            last_error = error

            if attempt == MAX_RETRIES:
                break

            wait_time = RETRY_WAIT_SECONDS * attempt
            print(f"Embedding attempt {attempt} failed: {error}")
            print(f"Retrying in {wait_time}s...")
            time.sleep(wait_time)

    raise RuntimeError(
        f"Embedding API failed after {MAX_RETRIES} attempts: {last_error}"
    )


def build_embedding_map(
    embedding_rows: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    embedding_map: dict[str, np.ndarray] = {}

    for row in embedding_rows:
        sample_id = str(row.get("id", "")).strip()

        if not sample_id:
            continue

        embedding = row.get("embedding")

        if not isinstance(embedding, list):
            continue

        if len(embedding) != EMBEDDING_DIMENSION:
            continue

        vector = np.asarray(embedding, dtype=np.float32)

        if not np.isfinite(vector).all():
            continue

        if np.linalg.norm(vector) == 0:
            continue

        embedding_map[sample_id] = vector

    return embedding_map


def cosine_similarity(
    vector_a: np.ndarray,
    vector_b: np.ndarray,
) -> float:
    denominator = float(
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return 0.0

    similarity = float(np.dot(vector_a, vector_b) / denominator)

    return max(-1.0, min(1.0, similarity))


def rounded(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None

    return round(float(value), digits)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query-file",
        type=Path,
        default=DEFAULT_QUERY_FILE,
    )

    parser.add_argument(
        "--pilot-file",
        type=Path,
        default=DEFAULT_PILOT_FILE,
    )

    parser.add_argument(
        "--embedding-raw-file",
        type=Path,
        default=DEFAULT_EMBEDDING_RAW_FILE,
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

    args = parser.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY")

    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not set.")

    query = get_retrieval_query(args.query_file.resolve())

    print("=" * 72)
    print("Computing pilot relevance R_i")
    print("=" * 72)
    print("Query file:", args.query_file.resolve())
    print("Pilot file:", args.pilot_file.resolve())
    print("Embedding raw file:", args.embedding_raw_file.resolve())
    print("Output:", args.output.resolve())
    print()
    print("Retrieval query:")
    print(query)
    print()

    print("Calling embedding API for query...")
    query_vector = call_query_embedding_api(
        api_key=api_key,
        text=query,
    )

    print("Loading pilot rows...")
    pilot_rows = read_jsonl(args.pilot_file.resolve())

    print("Loading raw embeddings...")
    embedding_rows = read_jsonl(args.embedding_raw_file.resolve())
    embedding_map = build_embedding_map(embedding_rows)

    output_rows: list[dict[str, Any]] = []
    missing_ids: list[str] = []

    for pilot_row in pilot_rows:
        sample_id = str(pilot_row.get("id", "")).strip()

        if not sample_id:
            missing_ids.append("")
            continue

        sample_vector = embedding_map.get(sample_id)

        if sample_vector is None:
            missing_ids.append(sample_id)
            continue

        r_i = cosine_similarity(query_vector, sample_vector)

        reference_answer = (
            pilot_row.get("reference_answer")
            or pilot_row.get("answer")
        )

        output_row = {
            "pilot_id": pilot_row.get("pilot_id"),
            "id": sample_id,
            "sample_id": sample_id,
            "dataset_name": pilot_row.get("dataset_name"),
            "question": pilot_row.get("question"),
            "image": pilot_row.get("image"),
            "image_path": (
                pilot_row.get("image_path")
                or pilot_row.get("image")
            ),

            # 保留后续模型评测与判分所需字段
            "answer": reference_answer,
            "reference_answer": reference_answer,
            "choices": pilot_row.get("choices") or [],
            "reasoning": pilot_row.get("reasoning"),
            "answer_type": pilot_row.get("answer_type"),

            # 样本元数据
            "task_type": pilot_row.get("task_type"),
            "image_type": pilot_row.get("image_type"),
            "domain": pilot_row.get("domain"),
            "ability": pilot_row.get("ability") or [],
            "difficulty": pilot_row.get("difficulty"),
            "modality": pilot_row.get("modality"),
            "original_id": pilot_row.get("original_id"),

            # 相关度字段
            "R_i": rounded(r_i),
            "relevance_score": rounded(r_i),
            "semantic_relevance": rounded(r_i),
            "query_text": query,
            "relevance_method": (
                "cosine_similarity_query_embedding_sample_embedding"
            ),
            "embedding_model": MODEL_NAME,
        }

        output_rows.append(output_row)

    output_rows.sort(
        key=lambda row: float(row.get("R_i") or 0.0),
        reverse=True,
    )

    for rank, row in enumerate(output_rows, start=1):
        row["relevance_rank"] = rank

    write_jsonl(args.output.resolve(), output_rows)

    relevance_values = [
        float(row["R_i"])
        for row in output_rows
        if row.get("R_i") is not None
    ]

    summary = {
        "query_file": str(args.query_file.resolve()),
        "pilot_file": str(args.pilot_file.resolve()),
        "embedding_raw_file": str(args.embedding_raw_file.resolve()),
        "output_file": str(args.output.resolve()),
        "embedding_model": MODEL_NAME,
        "pilot_sample_count": len(pilot_rows),
        "embedding_raw_count": len(embedding_rows),
        "computed_relevance_count": len(output_rows),
        "missing_embedding_count": len(missing_ids),
        "missing_embedding_examples": missing_ids[:20],
        "mean_R_i": rounded(mean(relevance_values)) if relevance_values else None,
        "max_R_i": rounded(max(relevance_values)) if relevance_values else None,
        "min_R_i": rounded(min(relevance_values)) if relevance_values else None,
        "top_samples": [
            {
                "relevance_rank": row.get("relevance_rank"),
                "pilot_id": row.get("pilot_id"),
                "sample_id": row.get("sample_id"),
                "dataset_name": row.get("dataset_name"),
                "task_type": row.get("task_type"),
                "difficulty": row.get("difficulty"),
                "R_i": row.get("R_i"),
                "question": row.get("question"),
            }
            for row in output_rows[:10]
        ],
    }

    write_json(args.summary.resolve(), summary)

    print("=" * 72)
    print("Pilot relevance completed")
    print("=" * 72)
    print("Pilot samples:", len(pilot_rows))
    print("Computed R_i:", len(output_rows))
    print("Missing embeddings:", len(missing_ids))
    print("Output:", args.output.resolve())
    print("Summary:", args.summary.resolve())


if __name__ == "__main__":
    main()