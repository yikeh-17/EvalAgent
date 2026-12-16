"""Budgeted selection with train-only priors and post-selection feedback."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from statistics import mean
from typing import Callable


@dataclass(frozen=True)
class Candidate:
    sid: str
    group: str
    relevance: float
    dataset: str
    task: str
    difficulty: str
    family: str
    abilities: tuple[str, ...]

    def tags(self):
        tags = [("dataset", self.dataset), ("task", self.task), ("difficulty", self.difficulty),
                ("family", self.family), ("task+difficulty", self.task + "/" + self.difficulty)]
        tags.extend(("ability", a) for a in self.abilities)
        return tuple(tags)


class Memory:
    """Shrink sparse tags toward the training mean. Online labels update risk only."""

    def __init__(self, training, outcomes):
        if not training or {c.sid for c in training} != outcomes.keys():
            raise ValueError("Memory accepts exactly the training outcomes")
        self.groups = {c.group for c in training}
        self.count, self.errors, self.value = Counter(), Counter(), Counter()
        self.observed, self.misses = Counter(), Counter()
        for c in training:
            labels = outcomes[c.sid]
            if len(labels) != 4 or any(x not in (0, 1) for x in labels):
                raise ValueError("Expected four valid training labels")
            p = mean(labels)
            for tag in (*c.tags(), None):
                self.count[tag] += 1
                self.errors[tag] += 1 - labels[0]
                self.value[tag] += 4 * p * (1 - p)

    def estimate(self, c):
        if c.group in self.groups:
            raise ValueError("Training group encountered during selection")
        values, risks = [], []
        for tag in c.tags():
            n = self.count[tag]
            for totals, result in [(self.value, values), (self.errors, risks)]:
                prior = totals[None] / self.count[None]
                result.append((totals[tag] + 8 * prior) / (n + 8))
            risks[-1] = (4 * risks[-1] + self.misses[tag]) / (4 + self.observed[tag])
        return mean(values), mean(risks)

    def observe(self, batch, errors):
        if set(errors) != {c.sid for c in batch} or any(v not in (0, 1) for v in errors.values()):
            raise ValueError("Feedback must contain one binary error flag per selected ID")
        for c in batch:
            for tag in c.tags():
                self.observed[tag] += 1
                self.misses[tag] += errors[c.sid]

    def weakest_tasks(self):
        # Use the same smoothed risk estimate as selection.
        result = []
        for tag, n in self.observed.items():
            if tag[0] == "task":
                base = (self.errors[tag] + 8 * self.errors[None] / self.count[None]) / (self.count[tag] + 8)
                risk = (4 * base + self.misses[tag]) / (4 + n)
                result.append({"task": tag[1], "tested": n, "errors": self.misses[tag],
                               "risk": round(risk, 6)})
        return sorted(result, key=lambda r: (-r["risk"], r["task"]))[:3]


def select(pool, memory, weights, budget):
    """Select at most one candidate from each source component."""
    alpha, beta, gamma = weights
    ranked = []
    for c in pool:
        value, risk = memory.estimate(c) if memory else (0, 0)
        score = alpha * c.relevance + beta * value + gamma * risk
        ranked.append((score, sha256(c.sid.encode()).hexdigest(), c, value, risk))
    seen, selected = set(), []
    for score, _, c, value, risk in sorted(ranked, key=lambda x: (-x[0], x[1])):
        if c.group in seen:
            continue
        selected.append((c, {"id": c.sid, "R": c.relevance, "V_hat": round(value, 6),
                             "K_hat": round(risk, 6), "score": round(score, 6)}))
        seen.add(c.group)
        if len(selected) == budget:
            return selected
    raise ValueError(f"Cannot fill {budget} slots from distinct sources")


def run_agent(pool, memory, weights, evaluate: Callable, budget=50, first=20, step=10, patience=0):
    """The evaluator sees only the current batch IDs, after the entire batch is locked."""
    if min(budget, first, step) <= 0 or patience < 0:
        raise ValueError("Invalid budget, batch size or patience")
    if len({c.sid for c in pool}) != len(pool) or len({c.group for c in pool}) < budget:
        raise ValueError("Duplicate IDs or insufficient sources")
    rounds, used = [], set()
    total = hits = empty = 0
    stop = "budget"
    while total < budget:
        size = min(step if rounds else first, budget - total)
        chosen = select([c for c in pool if c.group not in used], memory, weights, size)
        batch = [c for c, _ in chosen]
        errors = evaluate(tuple(c.sid for c in batch))
        memory.observe(batch, errors)
        used.update(c.group for c in batch)
        total += size
        hits += sum(errors.values())
        rounds.append({
            "tested": total, "errors": sum(errors.values()), "cumulative_errors": hits,
            "weakest_tasks": memory.weakest_tasks(),
            "selections": [{**scores, "error": errors[c.sid]} for c, scores in chosen],
        })
        empty = 0 if any(errors.values()) else empty + 1
        if patience and empty >= patience and total < budget:
            stop = "no_new_errors"
            break
    return {"stop": stop, "tested": total, "errors": hits, "rounds": rounds}
