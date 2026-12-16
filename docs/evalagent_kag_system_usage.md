# Using historical evaluation memory

EvalAgent collects past runs into a set of JSONL files called KAG. These files connect requirements, benchmark selections, model predictions, judgments and recurring errors. The pipeline can use this history to rank candidates and explain the resulting benchmark.

## Read or build the profiles

Use the [released profiles](https://github.com/yikeh-17/EvalAgent/releases/tag/v2026.07.31) to reproduce published results. To build a separate snapshot from your own runs, use a different output directory. Rebuilding from an empty run directory cannot recover the competition history.

```bash
.venv/bin/python scripts/kag/01_build_kag_from_traces.py --output-dir data/kag_local
```

The default output directory is `data/kag`. The builder scans `data/evaluation_runs/<run_id>/` for `recommendation_trace.jsonl` and `run_graph.json`. For older runs, it can fall back to `benchmark/benchmark_n*.jsonl`. It also reads model summaries and judged outputs in these layouts under `data/evaluation_runs/`.

```text
<run_id>/model_evaluation/<model_key>/results/<model_key>_summary.json
<run_id>/model_evaluation/<model_key>/judging/*_judged.jsonl
full_2500_model_evaluation/<model_key>/results/*_summary.json
full_2500_model_evaluation/<model_key>/judging/*_judged.jsonl
```

Use `--no-legacy-benchmarks` to exclude legacy benchmarks or `--no-judging` to skip judgment files when building a recommendation graph.

| Output | Contents |
|---|---|
| `nodes.jsonl` | Runs, requirements, samples, metadata labels, benchmarks, selections, models, judgments, summaries and trace files |
| `edges.jsonl` | Links among runs, requirements, selections, sample metadata, models and judgments |
| `sample_profiles.jsonl` | Selection counts, recommendation runs, mean scores, per-model outcomes, judge confidence and known errors |
| `model_profiles.jsonl` | Model IDs, judged accuracy, results by run, dataset, task, ability and difficulty, and judgment method counts |
| `error_patterns.jsonl` | Error counts and examples grouped by model, dataset, task and ability |
| `kag_summary.json` | Run and row counts, node and edge distributions, profile counts and frequent error patterns |

### How judgments are counted

Sample profiles use `historical_*` and `dedup_*` for deduplicated statistics. The `raw_historical_*` fields retain cumulative counts for auditing. The deduplication key covers the sample ID, model key, question, reference answer, prediction, judgment method and judge model. Replaying the same judgment across runs does not give it extra weight.

Use `known_error_models` to identify models that missed a sample and `model_results` to inspect the underlying results. The profiles also store `mean_R_i`, `mean_V_i`, `mean_F_i`, historical accuracy, valid judgment counts and mean judge confidence.

## Score candidates

With `--use-kag-scoring`, the pipeline reads sample and model profiles before diversity reranking. The default score is `F_i = 0.65 R_i + 0.20 V_i + 0.15 K_i`. Adjust the three weights with `--kag-alpha`, `--kag-beta` and `--kag-gamma`. The scoring script normalizes them to sum to one.

| Memory component | Weight | Evidence |
|---|---:|---|
| Historical value | 25% | Evaluation value and past disagreement across models |
| Model weakness | 30% | Known errors and model accuracy by dataset, task, difficulty and ability |
| Verifier reliability | 20% | Judge confidence and share of valid judgments |
| Requirement match | 15% | Overlap with the requested tags |
| Metadata quality | 10% | Completeness of the sample metadata |

To score a completed retrieval run, point `run` to its directory.

```bash
run=data/evaluation_runs/quantum_ablation
.venv/bin/python scripts/kag/02_score_candidates_with_kag.py \
  --input "$run/candidates/fused_candidates.jsonl" \
  --query-file "$run/requirement/retrieval_query.json" \
  --kag-dir data/kag --model-key qwen_vl_plus \
  --output "$run/candidates/kag_scored_candidates.jsonl" \
  --summary "$run/candidates/kag_scored_candidates.summary.json"
```

Inspect `K_i`, `kag_subscores`, `kag_reason`, `kag_matched_requirement_terms`, `kag_known_error_model_hit`, historical counts, accuracy and confidence. Compare `F_i_without_K` and `pre_kag_fused_rank` with `F_i` and `kag_rank`. The trace and report expose the individual scores and mean memory score.

### Run the pipeline

This small example reuses precomputed candidates. The [live demo](evalagent_final_system_summary.md#run-the-pipeline) retrieves a new pool for each request.

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id kag_scoring_pipeline_smoke \
  --requirement "Evaluate numerical reasoning over charts, focusing on data extraction and comparison. Budget: 5 examples." \
  --benchmark-size 5 --candidate-source precomputed \
  --benchmark-selection-mode ranked --use-kag-scoring
```

To refresh memory after a run, add `--update-global-kag-after-run --kag-output-dir data/kag_local`. When scoring is enabled, the same directory must already contain the profiles. Check `manifest.json` for the update status and summary path. Check `runtime_metrics.json` for `update_global_kag_seconds` and `score_candidates_with_kag_seconds`. Keep the history fixed across runs in a controlled comparison.

## Compare two runs

Use the same query, target model, budget and history for both selections. The comparison script reads existing outputs and requires no inference.

```bash
runs=data/evaluation_runs
.venv/bin/python scripts/kag/03_compare_baseline_vs_kag.py \
  --baseline-run-dir "$runs/kag_eval_baseline_dedup_100" \
  --kag-run-dir "$runs/kag_eval_enhanced_dedup_100" \
  --query-file "$runs/kag_eval_baseline_dedup_100/requirement/retrieval_query.json" \
  --model-key qwen_vl_plus --kag-dir data/kag \
  --json-output "$runs/kag_eval_compare_dedup_100/comparison.json" \
  --markdown-output "$runs/kag_eval_compare_dedup_100/kag_eval_comparison_report.md"
```

The report covers overlap, known errors, high-confidence errors, task and ability matches, judge confidence, model discrimination, missing metadata and average scores. The named run directories are historical examples. Substitute your own directories or use the [offline replay](retrieval_ablation.md#reproduce-the-results-offline).

## Historical checks from July 21, 2026

An early build scanned 36 runs and produced 13,404 nodes, 51,138 edges, 2,500 sample profiles, four model profiles and 241 error patterns. These counts describe that build and can change as runs accumulate.

| Model | Judged rows | Judged accuracy |
|---|---:|---:|
| glm_vision | 2,500 | 0.6268 |
| kimi_vision | 2,500 | 0.6880 |
| qwen_vl_flash | 2,500 | 0.6204 |
| qwen_vl_plus | 3,233 | 0.631904 |

The automatic update took 2.136 seconds in `kag_global_update_smoke`. A separate scoring check matched all 50 candidates to profiles and found 28 known errors. The pipeline scoring step took 0.105 seconds and recorded `K_i` in the trace.

The early offline runs `kag_validation_baseline_100` and `kag_validation_enhanced_100` shared 93 items. Historical error coverage rose from 38% to 44%, high-confidence error coverage from 31% to 37% and ability coverage from 24% to 25%. Mean judge confidence changed from 0.9736 to 0.9729. Both selections had zero unknown metadata fields per item. These earlier figures belong to a different comparison from the [July 22 end-to-end validation](evalagent_kag_full_effect_validation.md).
