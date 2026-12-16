"""Build a source manifest and a separate outcome file for the frozen shortlist."""

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

from scripts.experiments.retrieval_ablation import CORPUS, MODEL, REPORTS, digest, diversity, index

OUT = REPORTS.parent / "discovery"
SCORES = REPORTS / "zvec_scores.json"
ARCHIVE_SHA256 = "2c8432d5c7a2d1644f7e7c117ca793fb763a86800a2c9a7797b053dd072ef290"
MODELS = (MODEL, "qwen_vl_flash", "glm_vision", "kimi_vision")


def read_pool():
    frozen = json.loads(SCORES.read_text())
    if len(frozen["scores"]) != 500:
        raise ValueError("Invalid shortlist scores")
    if digest(CORPUS) != frozen["sha256"][CORPUS.name]:
        raise ValueError("Unexpected Academic-5 corpus")
    corpus = index(diversity.read_jsonl(CORPUS), "id")
    return {sid: corpus[sid] for sid in sorted(frozen["scores"])}, frozen


def groups_for(rows, images):
    """Connected components, so even indirect matches stay together."""
    parent = {sid: sid for sid in rows}

    def find(sid):
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    first = {}
    for sid, row in rows.items():
        keys = [("image", images[sid]), ("question", diversity.normalize_text(row["question"]))]
        if row.get("original_id") not in (None, ""):
            keys.append(("source", row["dataset_name"], row["original_id"]))
        for key in keys:
            if key[-1] in (None, ""):
                raise ValueError(f"Missing grouping key for {sid}")
            a, b = find(sid), find(first.setdefault(key, sid))
            parent[max(a, b)] = min(a, b)
    return {sid: find(sid) for sid in rows}


def split(groups, seed):
    """Balance source counts first, then sample counts. Never inspect outcomes."""
    members = defaultdict(list)
    for sid, group in groups.items():
        members[group].append(sid)
    ordered = sorted(members, key=lambda g: (-len(members[g]), hashlib.sha256(f"{seed}:{g}".encode()).digest()))
    halves = [[], []]
    for i in range(0, len(ordered), 2):
        pair = ordered[i:i + 2]
        if len(halves[0]) > len(halves[1]):
            pair.reverse()
        for half, group in zip(halves, pair):
            half.extend(members[group])
    return tuple(sorted(half) for half in halves)


def build(archive, output):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the v2026.07.31 release archive")
    rows, _ = read_pool()
    paths = {r["image_path"] for r in rows.values()}
    hashes, judgments = {}, {}
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if not item.isfile():
                continue
            if item.name in paths:
                hashes[item.name] = hashlib.sha256(tar.extractfile(item).read()).hexdigest()
            elif item.name == "data/evaluation_value/full_2500_evaluation_value.jsonl":
                for line in tar.extractfile(item):
                    row = json.loads(line)
                    sid = row["source_id"]
                    if sid not in rows:
                        continue
                    if sid in judgments or row["question"] != rows[sid]["question"]:
                        raise ValueError(f"Mismatched source {sid}")
                    answers = [row["model_results"][key] for key in MODELS]
                    if any(a["is_valid"] != 1 or a["is_correct"] not in (0, 1) for a in answers):
                        raise ValueError(f"Invalid judgment for {sid}")
                    judgments[sid] = [a["is_correct"] for a in answers]
    if judgments.keys() != rows.keys() or hashes.keys() != paths:
        raise ValueError("Incomplete image or judgment coverage")
    images = {sid: hashes[row["image_path"]] for sid, row in rows.items()}
    output.mkdir(parents=True, exist_ok=True)
    for name, obj in [("images", images), ("outcomes", {"models": MODELS, "correct": judgments})]:
        (output / f"{name}.json").write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    build(args.archive, args.output)
