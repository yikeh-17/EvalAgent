# EvalAgent system overview

Competition snapshot from July 22, 2026

EvalAgent turns a natural-language evaluation request into a multimodal benchmark. It records why each example was selected, evaluates a target model, applies dataset-specific grading rules and produces a diagnostic report. The [retrieval study](retrieval_ablation.md) can be replayed offline. The live workflow below also calls external services.

## Run the pipeline

Install the dependencies and unpack the [runtime release](https://github.com/yikeh-17/EvalAgent/releases/tag/v2026.07.31) as described in the [README](../README.md). Set the provider credentials in your environment. The following English example illustrates the workflow. To reproduce the original request exactly, use the [study instructions](retrieval_ablation.md#retrieve-fresh-candidates-with-qwen3-vl-and-zvec).

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id demo_latest_100 \
  --requirement "Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 100 examples." \
  --benchmark-size 100 --candidate-source zvec \
  --candidate-multiplier 5 --candidate-k-min 50 \
  --value-file data/evaluation_value/full_2500_evaluation_value.jsonl \
  --benchmark-selection-mode ranked --run-model-evaluation \
  --model-key qwen_vl_plus --prediction-workers 4 --judge-workers 4 \
  --use-kag-scoring
```

Use `bash scripts/pipeline/demo_smoke.sh` for a smaller live run. See the [demo checklist](current_demo_workflow.md) for verification steps. To include an existing stability analysis, pass `--stability-report` with the path to its JSON file.

## How selection works

1. **Parse the request.** Extract domains, tasks, abilities, difficulty preferences, datasets and the requested budget. Build a retrieval query from these fields.
2. **Retrieve candidates.** Zvec searches the Academic-5 index. The default candidate count is `max(benchmark_size × 5, 50)`, so a budget of 100 retrieves 500 examples.
3. **Rank candidates.** Semantic relevance (`R_i`) measures similarity to the request. Evaluation value (`V_i`) rewards items that distinguish between models. The runtime release supplies these values for 2,500 examples. Optional historical memory (`K_i`) adds evidence about past weaknesses and judgment reliability.
4. **Build the benchmark.** The reranker rewards coverage across datasets, tasks, difficulty levels and abilities. It removes repeated question text. Ranked selection follows the final order. Balanced selection adds dataset and task caps.
5. **Evaluate and diagnose.** The pipeline runs predictions, reuses caches where available, grades answers with [dataset-specific standards](evaluation_standards.md) and sends unresolved items to an optional language model judge. It records errors, quality checks and timings.

[Historical memory](evalagent_kag_system_usage.md) stores nodes, edges, sample profiles, model profiles, error patterns and a summary under `data/kag/`. The recommendation trace connects selection scores and reasons to individual examples. The diagnostic report breaks performance down by ability, task, difficulty, dataset and domain, highlights small groups and includes representative errors and recommendations.

## Historical validation

The baseline run `kag_eval_baseline_dedup_100` used Zvec and ranked selection for a quantum experiment analysis request. It recorded 483 candidate rows after reranking and 100 trace rows. The benchmark contained 97 QCalEval examples and one each from ScienceQA, MathVista and ChartQA. The quality gate recorded the corresponding four grading standards.

All 100 answers were valid. The model answered 72 correctly and 28 incorrectly, with no unresolved items. The run passed its quality gate.

| Stage | Seconds |
|---|---:|
| Zvec retrieval | 0.667 |
| Fusion | 0.118 |
| Diversity reranking | 1.189 |
| Benchmark construction | 0.081 |
| Model evaluation | 228.978 |
| Reporting | 0.084 |
| Total, including orchestration | 231.217 |

Model evaluation accounted for almost all elapsed time. A [repeatability analysis](evalagent_prediction_cache_and_stability.md) compared this run with an earlier 81% result on the same 100 items. Answer text changed on 99 items and correctness changed on 19. The same prediction never received conflicting correctness labels.

### Historical memory comparison

The [competition A/B comparison](evalagent_kag_full_effect_validation.md) retained 87 examples across selections. With memory enabled, historical error coverage rose from 28% to 41%, mean discrimination rose from 0.5317 to 0.5940 and mean fused score rose from 0.4744 to 0.5259. The model scored 62% on the memory-enabled selection versus 72% on the baseline selection.

The enhanced report recorded a mean memory score of 0.732, 41 items previously missed by the target model, 23 items with low historical accuracy and 30 historical error patterns. Its evidence section links examples to the affected abilities, past accuracy and selection reasons.

## Reading the run artifacts

For each run, start with `manifest.json`, `runtime_metrics.json` and `quality_status.json` under `data/evaluation_runs/<run_id>/`. The original competition reports used these relative paths under `data/evaluation_runs/`.

```text
kag_eval_baseline_dedup_100/reports_with_stability/qwen_vl_plus_diagnostic_report.md
kag_eval_enhanced_dedup_100/reports_kag_evidence/qwen_vl_plus_diagnostic_report.md
```

These historical directories are separate from the runtime release.

## Limitations and next steps

The 2,500-item pool supports focused experiments. Broader conclusions require additional datasets and queries. Historical memory can help select regression cases, but the same historical outcomes inform selection and scoring. Evaluate unseen failures with held-out labels and separate related examples by source. Check open-ended scientific judgments against human reviews, test memory weights against requirement coverage, and report repeated-run accuracy alongside correctness changes and example errors.
