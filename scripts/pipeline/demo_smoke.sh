#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:-demo_quantum_quality_smoke20}"
REQUIREMENT="${2:-Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 20 examples.}"
BENCHMARK_SIZE="${3:-20}"
EVAL_LIMIT="${4:-20}"

.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id "$RUN_ID" \
  --requirement "$REQUIREMENT" \
  --benchmark-size "$BENCHMARK_SIZE" \
  --candidate-source zvec \
  --candidate-multiplier 5 \
  --candidate-k-min 50 \
  --benchmark-selection-mode balanced \
  --max-dataset-ratio 0.66 \
  --max-task-ratio 0.50 \
  --value-file data/evaluation_value/full_2500_evaluation_value.jsonl \
  --run-model-evaluation \
  --eval-limit "$EVAL_LIMIT" \
  --overwrite

printf '
Quality status:
'
cat "data/evaluation_runs/${RUN_ID}/quality_status.json"

printf '
Benchmark summary:
'
cat "data/evaluation_runs/${RUN_ID}/benchmark/benchmark_n${BENCHMARK_SIZE}.summary.json"

printf '
Evaluation standard distribution:
'
.venv/bin/python - <<PY
import json
from pathlib import Path

run_id = "${RUN_ID}"
model_key = "qwen_vl_plus"
summary_path = Path("data/evaluation_runs") / run_id / "model_evaluation" / model_key / "results" / f"{model_key}_summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
print(json.dumps({
    "evaluation_standard_distribution": summary.get("evaluation_standard_distribution", {}),
    "metric_name_distribution": summary.get("metric_name_distribution", {}),
    "metric_source_distribution": summary.get("metric_source_distribution", {}),
}, ensure_ascii=False, indent=2))
PY

printf '
Diagnostic report:
'
ls "data/evaluation_runs/${RUN_ID}/reports/"
