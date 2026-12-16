---
name: evalagent
description: Use EvalAgent to generate user-requirement-driven multimodal academic benchmarks, run model evaluation, judge answers, and produce diagnostic reports with R_i/V_i/K_i ranking, KAG Evidence Path, dataset-specific judging, runtime metrics, quality gates, and prediction stability analysis. Use when asked to create or evaluate custom multimodal benchmarks, explain EvalAgent reports, compare model performance, or operate the EvalAgent pipeline.
---

# EvalAgent Skill

## Purpose

Use EvalAgent to turn a natural-language evaluation requirement into a traceable multimodal benchmark and model diagnostic report.

EvalAgent is designed for scientific plots, chart reasoning, scientific QA, experimental image understanding, and visual mathematical reasoning.

## Core Workflow

Run the unified pipeline unless the user asks for a lower-level script:

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py
```

The current end-to-end workflow is:

```text
requirement
-> parse requirement
-> build retrieval query
-> retrieve Zvec candidates from the full sample pool
-> fuse dynamic R_i with full-2500 V_i
-> optionally compute K_i with global KAG memory
-> diversity rerank
-> build custom benchmark
-> normalize metadata
-> run model prediction
-> auto judge and LLM judge
-> summarize results
-> build diagnostic report
-> run quality gate
```

## Standard Demo Command

Use this as the default demonstration command when API keys and data files are available:

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id demo_latest_100 \
  --requirement "Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 100 examples." \
  --benchmark-size 100 \
  --candidate-source zvec \
  --candidate-multiplier 5 \
  --candidate-k-min 50 \
  --value-file data/evaluation_value/full_2500_evaluation_value.jsonl \
  --benchmark-selection-mode ranked \
  --run-model-evaluation \
  --model-key qwen_vl_plus \
  --prediction-workers 4 \
  --judge-workers 4 \
  --use-kag-scoring \
  --kag-output-dir data/kag \
  --overwrite
```

For a quick smoke run, use:

```bash
bash scripts/pipeline/demo_smoke.sh
```

## Important Arguments

- `--run-id`: user-defined run directory name under `data/evaluation_runs/`.
- `--requirement`: natural-language evaluation need.
- `--benchmark-size`: number of benchmark samples to generate.
- `--candidate-source zvec`: dynamically retrieve candidates from the Zvec index.
- `--candidate-multiplier`: default recall multiplier; candidate count is `max(benchmark_size * multiplier, candidate_k_min)`.
- `--value-file`: full sample evaluation value file, usually `data/evaluation_value/full_2500_evaluation_value.jsonl`.
- `--use-kag-scoring`: include KAG memory score `K_i` in ranking.
- `--model-key`: target model key in `configs/model_evaluation/`.
- `--prediction-workers` and `--judge-workers`: concurrency controls.
- `--stability-report`: optional JSON file to include prediction stability in the diagnostic report.

Model prediction configs should keep deterministic generation parameters for formal evaluation:
`temperature=0`, `top_p=1`, fixed `max_output_tokens`, and thinking disabled where the provider supports it.

## Expected Outputs

For `run_id=<run_id>` and `model_key=<model_key>`, inspect:

```text
data/evaluation_runs/<run_id>/manifest.json
data/evaluation_runs/<run_id>/runtime_metrics.json
data/evaluation_runs/<run_id>/quality_status.json
data/evaluation_runs/<run_id>/recommendation_trace.jsonl
data/evaluation_runs/<run_id>/benchmark/benchmark_n*.jsonl
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/predictions/
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/judging/
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/results/
data/evaluation_runs/<run_id>/reports/<model_key>_diagnostic_report.md
data/evaluation_runs/<run_id>/reports/<model_key>_diagnostic_report.json
data/evaluation_runs/<run_id>/reports/<model_key>_diagnostic_report.docx
```

Use the Markdown report for quick reading and agent inspection, the JSON report for structured downstream processing, and the DOCX report for user-facing sharing or presentation review.

## Report Interpretation

The diagnostic report should include:

- Overall accuracy and validity counts.
- Ability, task, difficulty, dataset, and domain diagnostics.
- `Evaluation Standards` for dataset-specific judging.
- `Benchmark Recommendation Trace` explaining R_i, V_i, K_i, F_i, and selection reasons.
- `KAG Evidence Path` connecting selected samples to historical model weaknesses, known-error models, error patterns, and sample profiles.
- `Prediction Stability` when `--stability-report` is provided.
- Representative error cases and recommendations.

## KAG Guidance

Do not describe KAG as the only system core or as an accuracy-improvement module.

Use this wording:

```text
KAG is an evaluation-memory layer that improves benchmark interpretability and diagnostic targeting.
It helps explain whether selected samples match historical model weaknesses and error patterns.
```

KAG artifacts live under:

```text
data/kag/nodes.jsonl
data/kag/edges.jsonl
data/kag/sample_profiles.jsonl
data/kag/model_profiles.jsonl
data/kag/error_patterns.jsonl
data/kag/kag_summary.json
```

## Data Bundle Requirement

This skill package does not include large data, images, caches, or historical run outputs.

To run the full pipeline, the target environment must provide the EvalAgent data bundle, including:

```text
data/raw/
data/processed or equivalent unified sample pool
data/zvec or equivalent Zvec index files
data/evaluation_value/full_2500_evaluation_value.jsonl
data/kag/
```

If data is missing, explain that the skill is installed but the runtime data bundle is not available.

## API Key Safety

Never write API keys into source files, configs, docs, logs, or reports.

Only use environment variables, such as:

```text
DASHSCOPE_API_KEY
KIMI_API_KEY
ZHIPU_API_KEY
```

If a key is missing, invalid, out of quota, or blocked by network issues, fail clearly and explain which provider is affected.

## Validation Checklist

After running a demo, verify:

```text
manifest.json contains candidate_source=zvec
quality_status.json reports PASS
report contains ## Evaluation Standards
report contains ## Benchmark Recommendation Trace
report contains ## KAG Evidence Path
runtime_metrics.json exists
prediction rows match benchmark rows
judged rows match benchmark rows
```

For smoke tests, 1-20 samples prove the workflow works. Use 100+ samples only for more meaningful diagnostic conclusions.
