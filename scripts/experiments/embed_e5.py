"""Compute label-free text cosine scores for the competition query (optional)."""

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
QUERY = "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算100条。"


def encode(texts, directory):
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    # Sort by length to minimize padding, restoring the original order after pooling.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(order), 384), dtype=np.float32)
    for start in range(0, len(order), 16):
        indices = order[start:start + 16]
        batch = tokenizer.encode_batch([texts[i] for i in indices])
        ids = np.array([x.ids for x in batch], dtype=np.int64)
        mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
        hidden, = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})
        pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        vectors[indices] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        if start % 400 == 0:
            print(f"Encoded {start + len(batch)}/{len(order)}", flush=True)
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requirement", default=QUERY)
    args = parser.parse_args()
    profile = import_module("scripts.evalagent.01_parse_requirement").parse_requirement(args.requirement)
    query = import_module("scripts.evalagent.02_build_retrieval_query").build_retrieval_query(profile)
    corpus = ROOT / "data/processed/academic_5_merged.jsonl"
    rows = [json.loads(line) for line in corpus.read_text().splitlines() if line.strip()]
    vectors = encode(["query: " + query] + ["passage: " + r["text_for_embedding"] for r in rows], args.model_dir)
    scores = vectors[1:] @ vectors[0]
    result = {
        "embedding_model": MODEL, "revision": REVISION,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   [corpus, args.model_dir / "model.onnx", args.model_dir / "tokenizer.json"]},
        "query_profile": profile, "retrieval_query": query,
        "scores": {r["id"]: round(float(s), 6) for r, s in zip(rows, scores, strict=True)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
