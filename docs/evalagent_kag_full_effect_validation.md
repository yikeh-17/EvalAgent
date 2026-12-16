# Historical memory in retrieval and model evaluation

Competition validation recorded on July 22, 2026

EvalAgent selected two 100-item benchmarks for `qwen_vl_plus` using the same request about interpreting quantum experiment plots, with an emphasis on trend analysis, parameter extraction and scientific reasoning. Both runs used dynamic Zvec retrieval, semantic relevance, evaluation value and diversity reranking. The second run also used historical memory (KAG).

## Selection results

The two benchmarks shared 87 of 100 examples.

| Metric | KAG disabled | KAG enabled |
|---|---:|---:|
| Historical-Error Hit Rate@100 | 28% | 41% |
| High-confidence historical error rate | 28% | 41% |
| Mean discrimination score | 0.5317 | 0.5940 |
| Mean fused score | 0.4744 | 0.5259 |

The memory-enabled ranking selected more previously missed items. The target ability match rate fell by one percentage point and the task match rate fell by three. The [retrieval ablation study](retrieval_ablation.md) repeats the selection comparison and adds random sampling and pure similarity baselines.

## Model evaluation results

| Metric | KAG disabled | KAG enabled |
|---|---:|---:|
| Valid answers | 100/100 | 100/100 |
| Correct | 72 | 62 |
| Incorrect | 28 | 38 |
| Accuracy | 72% | 62% |
| Quality gate | PASS | PASS |

The historical run recorded 41 known errors in the memory-enabled selection and 38 incorrect answers during inference. These counts answer different questions. A model can answer a previously missed item correctly on a new attempt. The two benchmarks also differ in composition, so the ten-point accuracy gap alone cannot establish a change in model ability.

A follow-up experiment could test weights of 0.70 for relevance, 0.20 for evaluation value and 0.10 for memory to study the trade-off between requirement matching and error coverage. The results above use the original settings.

## Archived run locations

The original run directories were external to the published runtime bundle. The following paths identify the reports under `data/evaluation_runs/`.

```text
kag_eval_baseline_dedup_100/reports/qwen_vl_plus_diagnostic_report.md
kag_eval_enhanced_dedup_100/reports/qwen_vl_plus_diagnostic_report.md
kag_eval_compare_dedup_100/kag_eval_comparison_report.md
```
