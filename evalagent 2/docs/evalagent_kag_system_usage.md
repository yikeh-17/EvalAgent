# EvalAgent KAG 系统使用说明

记录日期：2026-07-21

## 1. 当前 KAG 系统是什么

当前实现的是 EvalAgent 的全局 KAG 数据层，用于把分散在各个 evaluation run 中的信息汇总成长期可复用的评测记忆。

它不是图数据库版本的重型 KAG，而是 JSONL 版本：

```text
run artifacts
-> scripts/kag/01_build_kag_from_traces.py
-> data/kag/*.jsonl
```

当前 KAG 会记录：

```text
用户需求
pipeline run
benchmark 样本
样本标签：dataset / domain / task / ability / difficulty
样本入选原因：R_i / V_i / F_i / diversity / selection reason
模型评测结果
judge 结果
模型画像
样本画像
错误模式
```

## 2. 新增脚本

```text
scripts/kag/01_build_kag_from_traces.py
```

作用：

```text
读取 data/evaluation_runs/ 下的历史运行结果，生成全局 KAG 表。
```

它会优先读取：

```text
data/evaluation_runs/<run_id>/recommendation_trace.jsonl
data/evaluation_runs/<run_id>/run_graph.json
```

如果旧 run 没有 trace，会回退读取：

```text
data/evaluation_runs/<run_id>/benchmark/benchmark_n*.jsonl
```

如果 run 有模型评测结果，还会读取：

```text
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/results/<model_key>_summary.json
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/judging/*_judged.jsonl
```

同时兼容 full_2500 离线评测目录：

```text
data/evaluation_runs/full_2500_model_evaluation/<model_key>/results/*_summary.json
data/evaluation_runs/full_2500_model_evaluation/<model_key>/judging/*_judged.jsonl
```

## 3. KAG 输出文件

运行后生成：

```text
data/kag/nodes.jsonl
data/kag/edges.jsonl
data/kag/sample_profiles.jsonl
data/kag/model_profiles.jsonl
data/kag/error_patterns.jsonl
data/kag/kag_summary.json
```

### 3.1 nodes.jsonl

图节点表。包含：

```text
Run
Requirement
Sample
Dataset
Domain
TaskType
Ability
Difficulty
Benchmark
BenchmarkSelection
Model
JudgeResult
EvaluationSummary
TraceFile
```

### 3.2 edges.jsonl

图边表。包含：

```text
run -> requirement
sample -> dataset
sample -> domain
sample -> task_type
sample -> ability
run -> selected sample
model -> answered sample
sample -> judge result
model -> summary
```

### 3.3 sample_profiles.jsonl

样本画像表。每条样本包含：

```text
sample_id
dataset_name
domain
task_type
ability
difficulty
selection_count
recommendation_runs
mean_R_i
mean_V_i
mean_F_i
historical_eval_count
historical_correct_rate
mean_judge_confidence
raw_historical_eval_count
raw_historical_correct_rate
dedup_historical_eval_count
dedup_historical_correct_rate
dedup_mean_judge_confidence
known_error_models
model_results
```

这个文件可以回答：

```text
这条样本历史上被选中过几次？
它的平均 R_i / V_i / F_i 是多少？
哪些模型在这条样本上答错？
judge 置信度是否稳定？
```

说明：

```text
historical_* 字段表示去重后的历史判分统计，用于 KAG 打分和 A/B 验证。
raw_historical_* 字段表示原始累计记录，用于排查历史运行量。
去重键包含 sample_id、model_key、原题、标准答案、模型回答、judge 方法和 judge 模型。
因此同一条样本、同一模型、同一回答在不同 run 中重复出现时，不会重复放大历史错误率。
```

### 3.4 model_profiles.jsonl

模型画像表。每个模型包含：

```text
model_key
model_ids
judged_eval_count
judged_accuracy
by_dataset
by_task_type
by_ability
by_difficulty
judge_method_counts
overall_by_run
```

这个文件可以回答：

```text
哪个模型整体历史准确率高？
哪个模型在哪些能力上弱？
不同模型在哪些数据集上表现差？
```

### 3.5 error_patterns.jsonl

错误模式表，按：

```text
model_key + dataset_name + task_type + ability
```

聚合错误次数和示例样本。

这个文件可以回答：

```text
qwen_vl_plus 常在哪些能力上错？
kimi_vision 常在哪些任务上错？
哪些错误模式最集中？
```

### 3.6 kag_summary.json

KAG 总览。包含：

```text
节点数
边数
样本画像数
模型画像数
错误模式数
扫描 run 数
读取 summary 数
读取 judged 行数
节点类型分布
边类型分布
top error patterns
```

## 4. 手动运行方式

```bash
.venv/bin/python scripts/kag/01_build_kag_from_traces.py
```

指定输出目录：

```bash
.venv/bin/python scripts/kag/01_build_kag_from_traces.py \
  --output-dir data/kag
```

只构建 trace，不读取旧 benchmark：

```bash
.venv/bin/python scripts/kag/01_build_kag_from_traces.py \
  --no-legacy-benchmarks
```

只构建推荐图，不读取 judging 大文件：

```bash
.venv/bin/python scripts/kag/01_build_kag_from_traces.py \
  --no-judging
```

## 5. 主 pipeline 自动更新 KAG

主入口新增参数：

```text
--update-global-kag-after-run
--kag-output-dir
```

示例：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id kag_global_update_smoke \
  --requirement "我想评测图表数值推理，重点关注数据提取和比较判断，预算3条。" \
  --benchmark-size 3 \
  --candidate-source precomputed \
  --benchmark-selection-mode ranked \
  --update-global-kag-after-run \
  --overwrite
```

运行后 `manifest.json` 会记录：

```text
update_global_kag: success
global_kag.summary: data/kag/kag_summary.json
```

`runtime_metrics.json` 会记录：

```text
update_global_kag_seconds
```

## 6. 当前验证结果

全量构建命令：

```bash
.venv/bin/python scripts/kag/01_build_kag_from_traces.py
```

验证结果：

```text
Runs scanned: 36
Nodes: 13404
Edges: 51138
Sample profiles: 2500
Model profiles: 4
Error patterns: 241
```

四个模型画像：

```text
glm_vision:      2500 judged rows, judged_accuracy=0.6268
kimi_vision:     2500 judged rows, judged_accuracy=0.688
qwen_vl_flash:   2500 judged rows, judged_accuracy=0.6204
qwen_vl_plus:    3233 judged rows, judged_accuracy=0.631904
```

主 pipeline 自动更新 smoke：

```text
run_id: kag_global_update_smoke
update_global_kag: success
update_global_kag_seconds: 2.136
```

## 7. 当前 KAG 系统已经能做什么

当前已经能支持：

```text
1. 汇总所有历史 run 的样本、需求、模型、judge 结果。
2. 为 2500 条样本生成长期 sample profile。
3. 为 4 个模型生成 model profile。
4. 聚合错误模式。
5. 从主 pipeline 自动刷新全局 KAG。
6. 为后续 K_i 评分提供数据基础。
```

## 8. 还没有做什么

当前还没有把 KAG 反过来接入推荐排序，也就是说：

```text
当前推荐仍然主要使用 R_i / V_i / F_i / diversity。
KAG 目前是记忆层和分析层，还不是排序决策层。
```

下一步可以继续做：

```text
scripts/kag/02_score_candidates_with_kag.py
```

目标是为候选样本计算：

```text
K_i = historical_value + model_weakness_match + verifier_reliability + coverage_gap
```

之后再把 K_i 接入：

```text
F_i_dynamic = alpha * R_i + beta * V_i + gamma * K_i
```

## 9. KAG 评分层：K_i

当前已经新增 KAG 评分脚本：

```text
scripts/kag/02_score_candidates_with_kag.py
```

它的作用是把全局 KAG 记忆反过来用于候选样本评分。

输入：

```text
候选样本 JSONL
retrieval_query.json
data/kag/sample_profiles.jsonl
data/kag/model_profiles.jsonl
```

输出：

```text
kag_scored_candidates.jsonl
kag_scored_candidates.summary.json
```

每条候选样本会新增：

```text
K_i
kag_score
kag_subscores
kag_reason
kag_known_error_model_hit
kag_historical_eval_count
kag_historical_correct_rate
kag_mean_judge_confidence
kag_matched_requirement_terms
F_i_without_K
pre_kag_fused_rank
kag_rank
```

默认公式：

```text
F_i = 0.65 * R_i + 0.20 * V_i + 0.15 * K_i
```

其中 `K_i` 由以下子分数组成：

```text
historical_value       历史评测价值和区分度
model_weakness         是否命中目标模型历史弱点
verifier_reliability   历史 judge 置信度和有效率
requirement_match      是否匹配当前用户需求结构
metadata_quality       metadata 是否完整
```

### 9.1 单独运行 KAG 评分

```bash
.venv/bin/python scripts/kag/02_score_candidates_with_kag.py \
  --input data/evaluation_runs/kag_lite_trace_smoke_zvec/candidates/fused_candidates.jsonl \
  --query-file data/evaluation_runs/kag_lite_trace_smoke_zvec/requirement/retrieval_query.json \
  --model-key qwen_vl_plus \
  --output data/evaluation_runs/kag_scoring_direct_smoke/kag_scored_candidates.jsonl \
  --summary data/evaluation_runs/kag_scoring_direct_smoke/kag_scored_candidates.summary.json
```

验证结果：

```text
Candidates: 50
Matched sample profiles: 50
Known-error hits: 28
```

### 9.2 在主 pipeline 中启用 KAG 评分

新增参数：

```text
--use-kag-scoring
--kag-alpha
--kag-beta
--kag-gamma
```

示例：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id kag_scoring_pipeline_smoke \
  --requirement "我想评测图表数值推理，重点关注数据提取和比较判断，预算5条。" \
  --benchmark-size 5 \
  --candidate-source precomputed \
  --benchmark-selection-mode ranked \
  --use-kag-scoring \
  --overwrite
```

验证结果：

```text
score_candidates_with_kag: success
KAG scoring: enabled
recommendation_trace.jsonl includes K_i
runtime_metrics.score_candidates_with_kag_seconds: 0.105
```

### 9.3 报告展示

如果报告读取带 K_i 的 `recommendation_trace.jsonl`，Markdown 会展示：

```text
mean_K_i
R_i / V_i / K_i / F_i
```

报告 smoke 结果：

```text
Markdown includes mean_K_i
Markdown includes R_i / V_i / K_i / F_i
```

## 10. 当前 KAG 系统完整链路

当前链路已经变成：

```text
1. 每次 run 生成 recommendation_trace.jsonl / run_graph.json
2. 全局 KAG 汇总历史 run，生成 sample_profiles / model_profiles / error_patterns
3. KAG 评分脚本读取全局 KAG，为候选样本计算 K_i
4. 主 pipeline 可用 --use-kag-scoring 把 K_i 接入 F_i
5. diversity rerank 和 benchmark 生成继续复用现有逻辑
6. 报告中可以展示 K_i 和 KAG reason
```

当前 KAG 已经不只是记忆层，也开始进入推荐决策层。

仍然建议默认演示时显式加参数启用 KAG：

```text
--use-kag-scoring
```

这样 baseline 和 KAG-enhanced 两种流程可以做 A/B 对比。

## 11. KAG 效果验证方法

当前已新增验证脚本：

```text
scripts/kag/03_compare_baseline_vs_kag.py
```

它用于比较：

```text
baseline benchmark
KAG-enhanced benchmark
```

比较指标包括：

```text
样本重叠率
目标模型历史错误命中率
高置信历史错误命中率
目标 ability/task 覆盖率
平均 judge confidence
平均模型区分度
unknown metadata 数量
mean_K_i
mean_F_i
```

第一轮离线验证：

```text
baseline run: kag_validation_baseline_100
KAG run: kag_validation_enhanced_100
compare run: kag_validation_compare_100
```

核心结果：

```text
Overlap: 93 / 100
Target model known-error hit rate: 0.3800 -> 0.4400
High-confidence historical error rate: 0.3100 -> 0.3700
Target ability hit rate: 0.2400 -> 0.2500
Mean judge confidence: 0.9736 -> 0.9729
Unknown metadata per sample: 0.0 -> 0.0
```

解释：

```text
KAG 默认权重较保守，因此不会大幅重排候选。
在保持 93% 样本重叠的情况下，KAG 提高了目标模型历史弱点覆盖和高置信历史错误覆盖。
```

当前验证仍属于离线推荐验证，不是模型评测验证。下一步如果要验证最终诊断价值，需要分别对 baseline benchmark 和 KAG-enhanced benchmark 跑同一个模型，并比较实际错误案例和诊断报告。
