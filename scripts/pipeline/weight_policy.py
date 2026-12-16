"""Resolve the R/V/K weights once, before seeing evaluation outcomes."""

import math
import re

PRESETS = {
    "fixed": (0.65, 0.20, 0.15),
    "general": (0.60, 0.30, 0.10),
    "diagnosis": (0.40, 0.20, 0.40),
    "exploration": (0.45, 0.45, 0.10),
}


def resolve_weights(policy, requirement, overrides=(None, None, None)):
    if policy == "auto":
        if re.search(r"explor|unseen|unknown|novel|未知|探索|未见", requirement, re.I):
            policy = "exploration"
        elif re.search(r"diagnos|weakness|regression|past errors|historical errors|诊断|弱点|回归|历史错", requirement, re.I):
            policy = "diagnosis"
        else:
            policy = "general"
    weights = PRESETS[policy]
    if any(x is not None for x in overrides):
        weights = tuple(w if x is None else x for w, x in zip(weights, overrides, strict=True))
        policy = "custom"
    total = sum(weights)
    if min(weights) < 0 or not math.isfinite(total) or total <= 0:
        raise ValueError("Fusion weights must be finite and nonnegative with positive sum")
    return policy, tuple(x / total for x in weights)
