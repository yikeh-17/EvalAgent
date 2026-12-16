"""Grouped held-out discovery. Offline replay, no API calls."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from scripts.experiments.discovery_data import MODELS, OUT, SCORES, digest, groups_for, read_pool, split
from scripts.pipeline.adaptive import Candidate, Memory, run_agent, select
from scripts.pipeline.weight_policy import PRESETS

BUDGETS = (20, 30, 40, 50, 100)


def frozen_pool():
    rows, frozen = read_pool()
    images = json.loads((OUT / "images.json").read_text())
    if rows.keys() != images.keys() or any(len(h) != 64 for h in images.values()):
        raise ValueError("Invalid image manifest")
    return features(rows, frozen, images), frozen["query_profile"]


def load():
    pool, profile = frozen_pool()
    data = json.loads((OUT / "outcomes.json").read_text())
    labels = data["correct"]
    if (list(MODELS) != data["models"] or pool.keys() != labels.keys()
            or any(len(v) != 4 or any(x not in (0, 1) for x in v) for v in labels.values())):
        raise ValueError("Invalid source coverage or judgment schema")
    return pool, labels, profile


def features(rows, frozen, images):
    if rows.keys() != frozen["scores"].keys() or any(not math.isfinite(r) for r in frozen["scores"].values()):
        raise ValueError("Invalid relevance scores")
    groups = groups_for(rows, images)
    candidates = {}
    for sid, r in rows.items():
        # Never expose text, filenames, reference answers, per-item V or KAG profiles to ranking.
        candidates[sid] = Candidate(sid, groups[sid], frozen["scores"][sid], r["dataset_name"],
                                    r.get("task_type") or "unknown", r.get("difficulty") or "unknown",
                                    r.get("experiment_family") or "unknown", tuple(r.get("ability") or []))
    return candidates


def fit(training, labels):
    return Memory(training, {c.sid: labels[c.sid] for c in training})


def choose_policy(training, labels, seed):
    """Tune on an inner grouped split using only the outer training set."""
    inner, valid = split({c.sid: c.group for c in training}, seed + 10000)
    train = {c.sid: c for c in training}
    memory = fit([train[i] for i in inner], labels)
    scores = {}
    for policy, weights in PRESETS.items():
        chosen = select([train[i] for i in valid], memory, weights, 50)
        scores[policy] = sum(1 - labels[c.sid][0] for c, _ in chosen)
    # Resolve ties by declaration order, starting with the original fixed weights.
    return max(scores, key=scores.get), scores


def replay(labels, allowed):
    remaining = set(allowed)

    def evaluate(ids):
        if len(ids) != len(set(ids)) or not set(ids) <= remaining:
            raise ValueError("Repeated or out-of-pool feedback request")
        remaining.difference_update(ids)
        return {sid: 1 - labels[sid][0] for sid in ids}

    return evaluate


def summarize(ids, labels, candidates, profile):
    rows = [candidates[i] for i in ids]
    if len(rows) != len({c.group for c in rows}):
        raise ValueError("Duplicate source within selection")
    return {
        "errors": sum(1 - labels[i][0] for i in ids),
        "task_matches": sum(c.task in profile["target_tasks"] for c in rows),
        "ability_matches": sum(bool(set(c.abilities).intersection(profile["target_abilities"])) for c in rows),
        "mean_similarity": round(mean(c.relevance for c in rows), 6),
    }


def one_fold(candidates, labels, profile, seed, fold, train_ids, test_ids):
    training = [candidates[i] for i in train_ids]
    test = [candidates[i] for i in test_ids]
    if {c.group for c in training} & {c.group for c in test}:
        raise ValueError("Train/test source overlap")
    train_labels = {i: labels[i] for i in train_ids}
    best, validation = choose_policy(training, train_labels, seed)
    memory = fit(training, train_labels)
    orders = {}
    for name, weights in {"embedding": (1, 0, 0), **PRESETS}.items():
        ordered = select(test, None if name == "embedding" else memory, weights, 100)
        orders[name] = [c.sid for c, _ in ordered]
    orders["validated"] = orders[best]

    # No test label has been read by the policy. Static rankings are now frozen.
    trace = run_agent(test, memory, PRESETS["diagnosis"], replay(labels, test_ids), budget=100)
    orders["adaptive"] = [r["id"] for b in trace["rounds"] for r in b["selections"]]
    if orders["adaptive"][:20] != orders["diagnosis"][:20]:
        raise AssertionError("First round differs from its no-feedback control")
    metrics = {name: {str(k): summarize(ids[:k], labels, candidates, profile)
                      for k in BUDGETS if k <= len(ids)} for name, ids in orders.items()}

    grouped = {}
    for c in test:
        grouped.setdefault(c.group, []).append(c.sid)
    draws = []
    for draw in range(100):
        rng = random.Random(draw)
        ids = [rng.choice(grouped[g]) for g in rng.sample(sorted(grouped), 100)]
        draws.append([sum(1 - labels[i][0] for i in ids[:k]) for k in BUDGETS])
    metrics["random"] = {str(k): {"errors": mean(d[j] for d in draws),
                                  "draw_sd": stdev(d[j] for d in draws)}
                         for j, k in enumerate(BUDGETS)}
    # A retrospective threshold, never fed into the policy or used to stop a run.
    target = metrics["fixed"]["100"]["errors"]
    crossover = next((r["tested"] for r in trace["rounds"] if r["cumulative_errors"] >= target), None)
    return {"first_batch_matching_fixed100": crossover, "seed": seed, "fold": fold, "train_size": len(training), "test_size": len(test),
            "test_groups": len(grouped), "test_errors": sum(1 - labels[i][0] for i in test_ids),
            "validation_errors_at_50": validation, "chosen_policy": best, "metrics": metrics,
            "adaptive_cumulative": [b["cumulative_errors"] for b in trace["rounds"]],
            **({"orders": orders, "trace": trace, "test_ids": test_ids} if seed == 0 and fold == 0 else {})}


def aggregate(folds):
    summary = {}
    for name, results in folds[0]["metrics"].items():
        summary[name] = {}
        for k, fields in results.items():
            scores = [r["metrics"][name][k] for r in folds]
            summary[name][k] = {
                **{field: round(mean(v[field] for v in scores), 6) for field in fields},
                "fold_sd": round(stdev(v["errors"] for v in scores), 6),
            }
    comparisons = {}
    for method, budget in [("fixed", 100), ("embedding", 100), ("fixed", 50), ("diagnosis", 50)]:
        delta = [f["metrics"]["adaptive"]["50"]["errors"] - f["metrics"][method][str(budget)]["errors"]
                 for f in folds]
        comparisons[f"adaptive50_minus_{method}{budget}"] = {
            "mean": round(mean(delta), 6), "wins": sum(d > 0 for d in delta),
            "ties": delta.count(0), "losses": sum(d < 0 for d in delta),
        }
    return summary, comparisons


def study(repeats=10):
    if repeats < 1:
        raise ValueError("At least one repeat required")
    candidates, labels, profile = load()
    groups = {i: c.group for i, c in candidates.items()}
    folds = []
    for seed in range(repeats):
        halves = split(groups, seed)
        for f in range(2):
            folds.append(one_fold(candidates, labels, profile, seed, f, halves[1-f], halves[f]))
    summary, comparisons = aggregate(folds)
    return {"model": MODELS[0], "weights": PRESETS, "repeats": repeats, "groups": len(set(groups.values())),
            "candidates": len(groups), "random_seeds_inclusive": [0, 99], "budgets": BUDGETS,
            "inputs_sha256": {p.name: digest(p) for p in [SCORES, OUT / "outcomes.json", OUT / "images.json"]},
            "matching_fixed100": dict(Counter(str(f["first_batch_matching_fixed100"] or "not_reached")
                                                  for f in folds)),
            "validated_choices": dict(Counter(f["chosen_policy"] for f in folds)),
            "summary": summary, "comparisons": comparisons, "folds": folds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = study(args.repeats)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Matching fixed 100 at a batch boundary:", result["matching_fixed100"])
    print("Method             Mean errors @50 / @100")
    for name, metrics in result["summary"].items():
        print(f"{name:18} {metrics['50']['errors']:6.2f} /",
              f"{metrics['100']['errors']:.2f}" if "100" in metrics else "—")
    print(json.dumps(result["comparisons"], indent=2))
