"""Run one grouped adaptive evaluation. Offline replay is the default."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.experiments.discovery_data import MODELS, split
from scripts.experiments.held_out import choose_policy, features, fit, frozen_pool, load, replay
from scripts.experiments.retrieval_ablation import CORPUS, MODEL, ROOT, digest, diversity, index
from scripts.pipeline.adaptive import run_agent
from scripts.pipeline.weight_policy import PRESETS, resolve_weights


def invoke(script, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                   cwd=ROOT, check=True)


def retrieve(requirement, directory):
    parsed = directory / "requirement.json"
    query = directory / "query.json"
    output = directory / "candidates.jsonl"
    invoke("evalagent/01_parse_requirement.py", "--requirement", requirement, "--output", parsed)
    invoke("evalagent/02_build_retrieval_query.py", "--input", parsed, "--output", query)
    invoke("reranking/04_retrieve_zvec_candidates.py", "--query-file", query, "--topk", 500,
           "--output", output, "--summary", directory / "retrieval.json")
    scores = {i: r["R_i"] for i, r in index(diversity.read_jsonl(output), "sample_id").items()}
    if len(scores) != 500:
        raise ValueError("Expected 500 distinct Zvec candidates")
    corpus = index(diversity.read_jsonl(CORPUS), "id")
    rows = {i: corpus[i] for i in sorted(scores)}
    images = {i: digest(ROOT / r["image_path"]) for i, r in rows.items()}
    return features(rows, {"scores": scores}, images)


def historical_labels(train_ids):
    values = ROOT / "data/evaluation_value/full_2500_evaluation_value.jsonl"
    wanted = set(train_ids)
    labels = {}
    for row in diversity.read_jsonl(values):
        sid = row["source_id"]
        if sid in wanted:
            results = [row["model_results"][k] for k in MODELS]
            if sid in labels or any(r["is_valid"] != 1 or r["is_correct"] not in (0, 1) for r in results):
                raise ValueError(f"Invalid training outcomes for {sid}")
            labels[sid] = [r["is_correct"] for r in results]
    if labels.keys() != wanted:
        raise ValueError("Missing training outcomes")
    return labels


def live_evaluator(directory, test_ids):
    corpus = index(diversity.read_jsonl(CORPUS), "id")
    remaining = set(test_ids)
    number = 0

    def evaluate(ids):
        nonlocal number
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= remaining:
            raise ValueError("Invalid batch IDs")
        remaining.difference_update(ids)
        number += 1
        batch = directory / f"round_{number:02d}"
        batch.mkdir()
        path = batch / "benchmark.jsonl"
        with path.open("w") as stream:
            for sid in ids:
                sample = dict(corpus[sid], image=corpus[sid]["image_path"], sample_id=sid, pilot_id=f"adaptive_{sid}")
                stream.write(json.dumps(sample) + "\n")
        invoke("benchmark_evaluation/02_run_evaluation_pipeline.py", "--benchmark", path,
               "--config", ROOT / "configs/model_evaluation/qwen_models.json", "--model-key", MODEL,
               "--output-root", batch, "--disable-prediction-cache")
        results = batch / MODEL / "judging" / f"{MODEL}_llm_judged.jsonl"
        judged = index(diversity.read_jsonl(results), "sample_id")
        if judged.keys() != set(ids) or any(
            r.get("model_key") != MODEL or r.get("is_valid") != 1 or r.get("is_correct") not in (0, 1)
            or r.get("judge_status") == "pending" or r.get("needs_llm_judge") for r in judged.values()
        ):
            raise ValueError(f"Incomplete or invalid judgments in {results}")
        return {sid: 1 - judged[sid]["is_correct"] for sid in ids}

    return evaluate


def report(run):
    lines = ["# Adaptive error discovery", "",
             f"Model `{MODEL}` · {run['mode']} · seed {run['seed']} · fold {run['fold']}",
             "", f"Policy `{run['policy']}` with R/V/K weights {run['weights']}.",
             "", f"Found **{run['errors']} errors in {run['tested']} questions**. "
                 f"Stop reason `{run['stop']}`.", "",
             "| Round | Tested so far | New errors | Total errors | Highest estimated task risks |",
             "|---:|---:|---:|---:|---|"]
    for i, r in enumerate(run["rounds"], 1):
        risks = ", ".join(f"{t['task']} ({t['risk']:.1%})" for t in r["weakest_tasks"])
        lines.append(f"| {i} | {r['tested']} | {r['errors']} | {r['cumulative_errors']} | {risks} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--live", action="store_true", help="Call the target and judge APIs. May incur charges.")
    parser.add_argument("--requirement", help="Retrieve a fresh shortlist with Zvec. Requires --live.")
    parser.add_argument("--weight-policy", choices=["auto", "validated", *PRESETS])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fold", type=int, choices=(0, 1), default=0)
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--first", type=int, default=20)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--patience", type=int, default=0, help="Stop after N consecutive error-free rounds")
    args = parser.parse_args(argv)
    if args.requirement is not None and (not args.live or not args.requirement.strip()):
        parser.error("A new requirement must be non-empty and requires --live")
    if args.live and not os.getenv("DASHSCOPE_API_KEY"):
        parser.error("Export DASHSCOPE_API_KEY for live evaluation")
    if min(args.first, args.step, args.budget) < 1 or args.patience < 0:
        parser.error("Invalid batch sizes, budget or patience")
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    if args.live:
        pool = retrieve(args.requirement, directory) if args.requirement else frozen_pool()[0]
    else:
        pool, labels, _ = load()
    halves = split({i: c.group for i, c in pool.items()}, args.seed)
    train_ids, test_ids = halves[1 - args.fold], halves[args.fold]
    training = [pool[i] for i in train_ids]
    if args.live:
        train_labels = historical_labels(train_ids)
        evaluate = live_evaluator(directory, test_ids)
    else:
        train_labels = {i: labels[i] for i in train_ids}
        evaluate = replay(labels, test_ids)
    policy = args.weight_policy or ("auto" if args.requirement else "diagnosis")
    validation = {}
    if policy == "validated":
        policy, validation = choose_policy(training, train_labels, args.seed)
    policy, weights = resolve_weights(policy, args.requirement or "")
    trace = run_agent([pool[i] for i in test_ids], fit(training, train_labels), weights, evaluate,
                      args.budget, args.first, args.step, args.patience)
    trace.update(model=MODEL, mode="live" if args.live else "offline replay", seed=args.seed,
                 fold=args.fold, policy=policy, weights=list(weights), validation=validation,
                 requirement=args.requirement or "Frozen quantum experiment query", budget=args.budget,
                 first=args.first, step=args.step, patience=args.patience)
    (directory / "trace.json").write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
    (directory / "report.md").write_text(report(trace))
    print(report(trace))


if __name__ == "__main__":
    main()
