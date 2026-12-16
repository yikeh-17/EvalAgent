"""Replay retrieval strategies against one frozen history and candidate pool."""

import argparse
import hashlib
import json
import random
from collections import Counter
from importlib import import_module
from pathlib import Path
from statistics import mean, stdev

kag = import_module("scripts.kag.02_score_candidates_with_kag")
diversity = import_module("scripts.reranking.07_diversity_rerank")
ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data/processed/academic_5_merged.jsonl"
REPORTS = ROOT / "reports/ablation"
MODEL = "qwen_vl_plus"
DIMENSIONS = ["by_dataset", "by_task_type", "by_difficulty", "by_ability"]
STATS = ["dedup_historical_eval_count", "dedup_historical_valid_count",
         "dedup_historical_correct_rate", "dedup_mean_judge_confidence", "mean_V_i"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(rows, key):
    result = {}
    for row in rows:
        sid = row[key]
        if not sid or sid in result:
            raise ValueError(f"Missing or duplicate {key}: {sid}")
        result[sid] = row
    return result


def freeze_history(data):
    """Retain just the numeric inputs needed for the target model, without answers."""
    samples = data / "kag/sample_profiles.jsonl"
    models = data / "kag/model_profiles.jsonl"
    values = data / "evaluation_value/full_2500_evaluation_value.jsonl"
    profiles = index(diversity.read_jsonl(samples), "sample_id")
    value_map = index(diversity.read_jsonl(values), "source_id")
    model = index(diversity.read_jsonl(models), "model_key")[MODEL]
    corpus = index(diversity.read_jsonl(CORPUS), "id")
    if profiles.keys() != value_map.keys() or profiles.keys() != corpus.keys():
        raise ValueError("Corpus, KAG and value IDs differ")
    rows = {}
    for sid, row in corpus.items():
        value, profile = value_map[sid], profiles[sid]
        target = profile["model_results"][MODEL]
        if target["is_valid"] != 1 or target["is_correct"] not in (0, 1):
            raise ValueError(f"Invalid target judgment for {sid}")
        error = MODEL in profile["known_error_models"]
        if error != (target["is_correct"] == 0) or row["question"] != value["question"]:
            raise ValueError(f"Inconsistent history for {sid}")
        rows[sid] = [value["V_i"], int(error), *[profile[k] for k in STATS]]
    return {
        "model_key": MODEL,
        "sha256": {p.name: digest(p) for p in [CORPUS, samples, models, values]},
        "model_profile": {dim: {k: {"accuracy": v["accuracy"]} for k, v in model[dim].items()}
                          for dim in DIMENSIONS},
        "columns": ["V_i", "known_error", *STATS],
        "rows": rows,
    }


def prepare(rows, history, query):
    if history["model_key"] != MODEL or history["columns"] != ["V_i", "known_error", *STATS]:
        raise ValueError("Unexpected model or history schema")
    pool = index(rows, "sample_id")
    if len({r["embedding_model"] for r in rows}) != 1:
        raise ValueError("Expected one embedding model")
    profiles, errors, candidates = {}, set(), []
    for sid, row in sorted(pool.items()):
        if row["query_text"] != query["retrieval_query"]:
            raise ValueError("Scores do not match the retrieval query")
        if sid not in history["rows"]:
            raise ValueError(f"Missing history for {sid}")
        value, error, *stats = history["rows"][sid]
        relevance = row["R_i"]
        if not -1 <= relevance <= 1 or not 0 <= value <= 1 or error not in (0, 1):
            raise ValueError(f"Invalid score or label for {sid}")
        if error:
            errors.add(sid)
        profiles[sid] = {
            **dict(zip(STATS, stats, strict=True)),
            "known_error_models": [MODEL] if error else [],
            "model_results": {MODEL: {"is_valid": 1, "is_correct": 1 - error}},
        }
        candidates.append({**row, "V_i": value, "F_i": round(0.8 * relevance + 0.2 * value, 6)})
    return candidates, profiles, errors


def compare(rows, history, query, k=100, seeds=100):
    candidates, profiles, errors = prepare(rows, history, query)
    if not 0 < k <= len(candidates) or seeds < 2:
        raise ValueError("Require 0 < k <= pool size and at least two seeds")
    targets = query["query_profile"]
    ids = [r["sample_id"] for r in candidates]
    hit_counts = [len(errors.intersection(random.Random(seed).sample(ids, k))) for seed in range(seeds)]
    rates = [x / k for x in hit_counts]

    def summarize(selected):
        chosen = [r["sample_id"] for r in selected]
        if len(chosen) != k or len(set(chosen)) != k or not set(chosen).issubset(ids):
            raise ValueError(f"Cannot select {k} unique samples after reranking")
        hits = len(errors.intersection(chosen))
        return {
            "hits": hits, "rate": hits / k,
            "mean_similarity": round(mean(r["R_i"] for r in selected), 6),
            "task_matches": sum(r.get("task_type") in targets["target_tasks"] for r in selected),
            "ability_matches": sum(bool(set(kag.normalize_list(r.get("ability"))) &
                                        set(targets["target_abilities"])) for r in selected),
            "datasets": dict(Counter(r["dataset_name"] for r in selected)),
            "errors_by_dataset": dict(Counter(r["dataset_name"] for r in selected if r["sample_id"] in errors)),
            "unique_questions": len({diversity.normalize_text(r["question"]) for r in selected}),
            "sample_ids": chosen,
        }

    # Candidates are ordered by ID, so ties in R_i never use a label or a fused score.
    dense = sorted(candidates, key=lambda r: -r["R_i"])[:k]
    scored = kag.score_candidates(candidates, profiles, history["model_profile"], targets, MODEL)
    if any(r["kag_profile_match_method"] != r["sample_id"] for r in scored):
        raise ValueError("KAG matched a noncanonical ID")
    # Control for repeated prompts and coverage bonuses without using any history.
    semantic_rows = [{**r, "F_i": r["R_i"], "V_i": 0.0} for r in candidates]
    diverse, _ = diversity.select_diverse_rows(semantic_rows, k)
    full, _ = diversity.select_diverse_rows(scored, k)
    no_kag, _ = diversity.select_diverse_rows(candidates, k)
    return {
        "metric": "Historical-Error Hit Rate", "model_key": MODEL, "top_k": k,
        "embedding_model": candidates[0]["embedding_model"], "query": query["retrieval_query"],
        "pool_size": len(ids), "pool_errors": len(errors),
        "pool_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "random": {"mean": mean(rates), "sample_std": stdev(rates), "seeds": list(range(seeds)),
                   "hit_counts": hit_counts},
        "embedding_only": summarize(dense), "embedding_diverse": summarize(diverse),
        "without_kag": summarize(no_kag), "full": summarize(full),
    }


def load_inputs(args):
    if args.zvec_run:
        files = list((args.zvec_run / "candidates").glob("zvec_candidates_k*.jsonl"))
        if len(files) != 1:
            raise ValueError("Expected exactly one raw Zvec candidate file")
        query_file = args.zvec_run / "requirement/retrieval_query.json"
        return diversity.read_jsonl(files[0]), kag.read_json(query_file), [*files, query_file]
    if args.pilot:
        path = ROOT / "data/reranking/pilot_250_relevance.jsonl"
        query_file = ROOT / "reports/retrieval_query.json"
        return diversity.read_jsonl(path), kag.read_json(query_file), [path, query_file]
    scores = kag.read_json(args.scores)
    corpus = index(diversity.read_jsonl(CORPUS), "id")
    selected = scores["scores"]
    overrides = scores.get("metadata_overrides", {})
    if (digest(CORPUS) != scores["sha256"][CORPUS.name]
            or len(selected) != scores.get("topk", len(corpus))
            or not selected.keys() <= corpus.keys() or not overrides.keys() <= selected.keys()):
        raise ValueError("Embedding scores and corpus differ")
    rows = [{**corpus[sid], **overrides.get(sid, {}), "sample_id": sid, "R_i": score,
             "embedding_model": scores["embedding_model"], "query_text": scores["retrieval_query"]}
            for sid, score in selected.items()]
    return rows, scores, [args.scores, CORPUS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Use the 250 cached Qwen-VL similarities")
    mode.add_argument("--zvec-run", type=Path, help="Replay one pipeline run's raw Zvec candidates")
    mode.add_argument("--scores", type=Path, default=REPORTS / "zvec_scores.json")
    parser.add_argument("--release-data", type=Path, help="Rebuild numeric history from extracted Release data/")
    parser.add_argument("--history", type=Path, default=REPORTS / "history.json")
    parser.add_argument("--output", type=Path, help="Save exact selections, seeds and counts")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=100)
    args = parser.parse_args()
    if args.release_data:
        snapshot = freeze_history(args.release_data)
        args.history.parent.mkdir(parents=True, exist_ok=True)
        args.history.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    history = kag.read_json(args.history)
    if digest(CORPUS) != history["sha256"][CORPUS.name]:
        raise ValueError("History and corpus differ")
    rows, query, files = load_inputs(args)
    result = compare(rows, history, query, args.top_k, args.seeds)
    result["inputs_sha256"] = {p.name: digest(p) for p in [args.history, *files]}
    if args.output:
        diversity.write_json(args.output, result)
    print(f"{MODEL} | {result['embedding_model']} | N={len(rows)} | Top-{args.top_k}")
    print(f"Random ({args.seeds} seeds): {result['random']['mean']:.2%} ± {result['random']['sample_std']:.2%}")
    for key in ["embedding_only", "embedding_diverse", "without_kag", "full"]:
        print(f"{key}: {result[key]['rate']:.2%} ({result[key]['hits']}/{args.top_k})")


if __name__ == "__main__":
    main()
