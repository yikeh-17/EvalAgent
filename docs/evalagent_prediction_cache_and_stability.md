# EvalAgent Prediction Cache 与稳定性评测说明

记录日期：2026-07-22

## 1. 为什么要做

同一批 benchmark 样本在两次 `qwen_vl_plus` 评测中出现：

```text
81% -> 72%
```

进一步检查发现：

```text
benchmark overlap: 100/100
prediction_changed_count: 99/100
correctness_flip_count: 19/100
same_prediction_but_judgment_changed: 0/100
```

这说明主要问题不是样本变化，而是模型重新预测时输出发生漂移。

## 2. Prediction Cache 的作用

Prediction cache 保存的是：

```text
同一模型在同一输入下生成过的 prediction
```

它不是标准答案，也不是判分结果。

缓存键包含：

```text
sample_id
pilot_id
dataset_name
question
choices
image_hash
prompt_hash
model_key
model_config
provider
```

缓存只保存成功预测，不保存失败预测。

## 3. 默认行为

`configs/model_evaluation/common.json` 默认启用：

```json
{
  "prediction_cache_enabled": true,
  "prediction_cache_dir": "data/model_prediction_cache"
}
```

正常跑 pipeline 时，会自动使用 prediction cache。

## 4. 关闭缓存

如果要做模型稳定性实验，需要强制重新调用模型：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id stability_fresh_run_1 \
  --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。" \
  --benchmark-size 20 \
  --candidate-source zvec \
  --benchmark-selection-mode ranked \
  --run-model-evaluation \
  --prediction-workers 4 \
  --judge-workers 4 \
  --disable-prediction-cache \
  --overwrite
```

## 5. Cache 统计文件

每次模型预测会输出：

```text
model_evaluation/<model_key>/predictions/<model_key>_prediction_cache_stats.json
```

其中包含：

```text
cache_enabled
cache_hits
cache_misses
cache_writes
cache_hit_rate
```

主 pipeline 的 `runtime_metrics.json` 也会记录 prediction cache 命中情况。

## 6. 稳定性分析脚本

新增脚本：

```text
scripts/benchmark_evaluation/03_analyze_prediction_stability.py
```

作用：

```text
比较多个已完成 run 的 judged 结果，计算模型回答稳定性。
```

示例：

```bash
.venv/bin/python scripts/benchmark_evaluation/03_analyze_prediction_stability.py \
  --model-key qwen_vl_plus \
  --run-dirs \
    data/evaluation_runs/qwen_vl_plus_ranked_prompt_100 \
    data/evaluation_runs/kag_eval_baseline_dedup_100 \
  --json-output data/evaluation_runs/prediction_stability_qwen_ranked_81_vs_72/stability_report.json \
  --markdown-output data/evaluation_runs/prediction_stability_qwen_ranked_81_vs_72/stability_report.md
```

## 7. 稳定性指标

报告包含：

```text
prediction_flip_rate
correctness_flip_rate
same_prediction_but_correctness_flip_rate
majority_vote_accuracy
best_case_accuracy
worst_case_accuracy
pairwise_prediction_agreement
unstable_samples
```

解释：

- `prediction_flip_rate`：同一样本多次预测文本发生变化的比例。
- `correctness_flip_rate`：同一样本多次评测出现有时对、有时错的比例。
- `same_prediction_but_correctness_flip_rate`：同一 prediction 被不同判分的比例。
- `best_case_accuracy`：只要某次答对就算对。
- `worst_case_accuracy`：所有重复都答对才算对。
- `majority_vote_accuracy`：多数投票后的准确率。

## 8. 使用建议

正式演示和报告：

```text
启用 prediction cache
```

稳定性研究：

```text
关闭 prediction cache，重复跑 3 次或 5 次
```

最终报告建议同时展示：

```text
accuracy
prediction stability
correctness flip rate
unstable sample cases
```

## 9. 本次验证结果

### 9.1 稳定性分析验证

对比：

```text
data/evaluation_runs/qwen_vl_plus_ranked_prompt_100
data/evaluation_runs/kag_eval_baseline_dedup_100
```

输出：

```text
data/evaluation_runs/prediction_stability_qwen_ranked_81_vs_72/stability_report.json
data/evaluation_runs/prediction_stability_qwen_ranked_81_vs_72/stability_report.md
```

结果：

```text
common_sample_count: 100
prediction_flip_rate: 0.99
correctness_flip_rate: 0.19
same_prediction_but_correctness_flip_rate: 0.0
majority_vote_accuracy: 0.67
best_case_accuracy: 0.86
worst_case_accuracy: 0.67
pairwise_prediction_agreement: 0.01
```

结论：

```text
81% -> 72% 的差异主要来自模型 prediction 重新生成后的漂移，
不是 benchmark 样本变化，也不是同一 prediction 被 judge 改判。
```

### 9.2 Prediction cache smoke

第一次运行 1 条样本：

```text
cache_hits: 0
cache_misses: 1
cache_writes: 1
```

第二次运行同一条样本：

```text
cache_hits: 1
cache_misses: 0
cache_writes: 0
```

说明 prediction cache 已经能够跨 run 命中。

### 9.3 直接评测 pipeline 的 limit 修复

修复后直接运行：

```bash
.venv/bin/python scripts/benchmark_evaluation/02_run_evaluation_pipeline.py \
  --benchmark data/evaluation_runs/kag_eval_baseline_dedup_100/benchmark/benchmark_n100.jsonl \
  --config configs/model_evaluation/qwen_models.json \
  --common-config configs/model_evaluation/common.json \
  --model-key qwen_vl_plus \
  --output-root data/evaluation_runs/prediction_cache_pipeline_smoke_fixed/model_evaluation \
  --limit 1 \
  --prediction-workers 1 \
  --judge-workers 1 \
  --overwrite
```

结果：

```text
Benchmark samples: 1
Prediction rows: 1
Valid: 1
Invalid: 0
Accuracy: 1.0
prediction_cache_hit_rate: 1.0
llm_judge_cache_hit_rate: 1.0
```

### 9.4 正式诊断报告集成

现在 stability report 可以进入正式诊断报告：

```bash
.venv/bin/python scripts/reporting/02_run_reporting_pipeline.py \
  --summary data/evaluation_runs/kag_eval_baseline_dedup_100/model_evaluation/qwen_vl_plus/results/qwen_vl_plus_summary.json \
  --errors data/evaluation_runs/kag_eval_baseline_dedup_100/model_evaluation/qwen_vl_plus/results/qwen_vl_plus_error_cases.jsonl \
  --model-key qwen_vl_plus \
  --output-dir data/evaluation_runs/kag_eval_baseline_dedup_100/reports_with_stability \
  --recommendation-trace data/evaluation_runs/kag_eval_baseline_dedup_100/recommendation_trace.jsonl \
  --stability-report data/evaluation_runs/prediction_stability_qwen_ranked_81_vs_72/stability_report.json \
  --overwrite
```

也可以在一键 pipeline 中传入：

```text
--stability-report data/evaluation_runs/prediction_stability_qwen_ranked_81_vs_72/stability_report.json
```

生成的 Markdown 报告会新增：

```text
## Prediction Stability
```

生成的 JSON 报告会新增：

```text
prediction_stability
```

说明：

```text
该步骤只合并已有 stability_report.json，不会重新调用模型，也不会额外消耗 API。
```
