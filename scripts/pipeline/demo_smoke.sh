#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:-demo_quantum_quality_smoke20}"
REQUIREMENT="${2:-我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。}"

.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py   --run-id "$RUN_ID"   --requirement "$REQUIREMENT"   --benchmark-size 20   --run-model-evaluation   --eval-limit 20   --overwrite

printf '
Quality status:
'
cat "data/evaluation_runs/${RUN_ID}/quality_status.json"

printf '
Diagnostic report:
'
ls "data/evaluation_runs/${RUN_ID}/reports/"
