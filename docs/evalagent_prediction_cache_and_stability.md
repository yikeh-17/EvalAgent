# Prediction caching and stability

On July 22, 2026, two evaluations of `qwen_vl_plus` on the same 100 examples yielded 81% and 72% accuracy. Prediction text changed for 99 examples and correctness changed for 19. Identical predictions never received conflicting correctness labels in this comparison.

For reproducible demos, reuse cached predictions. To measure variation, disable prediction caching and repeat the same benchmark three to five times. Keep the prompt, model configuration and judge settings fixed.

## Prediction cache

The cache stores successful model outputs. Reference answers and judgments are separate. The key incorporates the sample and pilot IDs, dataset, question, choices, image and prompt hashes, model key, model configuration and provider.

The defaults in `configs/model_evaluation/common.json` are:

```json
{
  "prediction_cache_enabled": true,
  "prediction_cache_dir": "data/model_prediction_cache"
}
```

Look for `model_evaluation/<model_key>/predictions/<model_key>_prediction_cache_stats.json` under the run directory. It contains the enabled flag, hits, misses, writes and hit rate. The pipeline also records cache use in `runtime_metrics.json`.

## Collect fresh predictions

Use a unique run ID for each repetition. This example calls external services. Confirm that the sample IDs match across runs before interpreting accuracy changes.

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id stability_fresh_run_1 \
  --requirement "Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 20 examples." \
  --benchmark-size 20 --candidate-source zvec \
  --benchmark-selection-mode ranked --run-model-evaluation \
  --prediction-workers 4 --judge-workers 4 --disable-prediction-cache
```

## Compare completed runs

Replace the archived directory names below with your own run IDs. The analysis reads judged outputs.

```bash
runs=data/evaluation_runs
out="$runs/prediction_stability_qwen_ranked_81_vs_72"
.venv/bin/python scripts/benchmark_evaluation/03_analyze_prediction_stability.py \
  --model-key qwen_vl_plus \
  --run-dirs "$runs/qwen_vl_plus_ranked_prompt_100" "$runs/kag_eval_baseline_dedup_100" \
  --json-output "$out/stability_report.json" \
  --markdown-output "$out/stability_report.md"
```

| Metric | Meaning | July comparison |
|---|---|---:|
| Common sample count | Samples shared by the runs | 100 |
| Prediction flip rate | Answer text differed across runs | 99% |
| Correctness flip rate | At least one correct and one incorrect result | 19% |
| Same prediction with different correctness | Identical answer text received conflicting labels | 0% |
| Majority vote accuracy | Correctness by majority vote | 67% |
| Best-case accuracy | At least one correct attempt | 86% |
| Worst-case accuracy | Every attempt correct | 67% |
| Pairwise prediction agreement | Fraction of matching prediction pairs | 1% |

Inspect `unstable_samples` alongside these rates. A wording change alone may leave the answer correct.

## Check cache reuse on one item

The first smoke run recorded one miss and one write. The second recorded one hit, zero misses and zero writes. The direct pipeline also respected `--limit 1`, producing one valid, correct prediction. Both prediction and judge cache hit rates were 100% on the repeated run.

```bash
runs=data/evaluation_runs
.venv/bin/python scripts/benchmark_evaluation/02_run_evaluation_pipeline.py \
  --benchmark "$runs/kag_eval_baseline_dedup_100/benchmark/benchmark_n100.jsonl" \
  --config configs/model_evaluation/qwen_models.json \
  --common-config configs/model_evaluation/common.json \
  --model-key qwen_vl_plus --limit 1 --prediction-workers 1 --judge-workers 1 \
  --output-root "$runs/prediction_cache_pipeline_smoke_fixed/model_evaluation"
```

## Add stability results to the diagnostic report

Pass `--stability-report` to the unified pipeline or use the reporting command below. Attaching an existing report adds the **Prediction Stability** section in Markdown and the `prediction_stability` field in JSON without making another API call.

```bash
runs=data/evaluation_runs
run="$runs/kag_eval_baseline_dedup_100"
results="$run/model_evaluation/qwen_vl_plus/results"
.venv/bin/python scripts/reporting/02_run_reporting_pipeline.py \
  --summary "$results/qwen_vl_plus_summary.json" \
  --errors "$results/qwen_vl_plus_error_cases.jsonl" \
  --model-key qwen_vl_plus --output-dir "$run/reports_with_stability" \
  --recommendation-trace "$run/recommendation_trace.jsonl" \
  --stability-report "$runs/prediction_stability_qwen_ranked_81_vs_72/stability_report.json"
```
