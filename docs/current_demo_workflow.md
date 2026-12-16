# EvalAgent Current Demo Workflow

This document records the current recommended demonstration workflow.

## One Command

Use the unified pipeline entrypoint:

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id demo_latest \
  --requirement "Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 20 examples." \
  --benchmark-size 20 \
  --candidate-source zvec \
  --candidate-multiplier 5 \
  --candidate-k-min 50 \
  --value-file data/evaluation_value/full_2500_evaluation_value.jsonl \
  --run-model-evaluation \
  --eval-limit 20 \
  --overwrite
```

Or run:

```bash
bash scripts/pipeline/demo_smoke.sh
```

## Required Signals For A Correct Demo Run

Check `data/evaluation_runs/<run_id>/manifest.json`:

- `candidate_source` should be `zvec`.
- `value_file` should point to `data/evaluation_value/full_2500_evaluation_value.jsonl`.
- Steps should include:
  - `retrieve_zvec_candidates`
  - `fuse_dynamic_candidates`
  - `diversity_rerank_dynamic_candidates`
  - `build_custom_benchmark`
  - `model_evaluation`
  - `reporting`
  - `quality_gate`

Check `data/evaluation_runs/<run_id>/config_snapshot.json`:

- `args.candidate_source` should be `zvec`.
- `args.candidate_multiplier` should normally be `5`.
- `args.value_file` should be the full-2500 `V_i` file.

Check `data/evaluation_runs/<run_id>/quality_status.json`:

- `prediction_count_match` should pass.
- `judged_count_match` should pass.
- `evaluation_standard_distribution_exists` should pass.
- `metric_name_distribution_exists` should pass.
- `metric_source_distribution_exists` should pass.
- `report_includes_evaluation_standards` should pass.

Check the model summary:

```text
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/results/<model_key>_summary.json
```

It should contain:

- `evaluation_standard_distribution`
- `metric_name_distribution`
- `metric_source_distribution`

Check the diagnostic report:

```text
data/evaluation_runs/<run_id>/reports/<model_key>_diagnostic_report.md
```

It should contain:

```text
## Evaluation Standards
```

## What This Proves

This verifies that the demo is using:

- current user requirement driven retrieval
- full-index Zvec candidate recall
- dynamic `R_i`
- full-2500 `V_i`
- fused and diversity-reranked candidates
- dataset-specific judging
- traceable summary and diagnostic reporting

## What This Does Not Prove

A 5-sample or 20-sample smoke demo proves that the system works end to end. It does not provide a statistically stable conclusion about model capability.
