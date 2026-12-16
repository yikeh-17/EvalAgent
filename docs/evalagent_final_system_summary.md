# EvalAgent 最终系统说明与展示口径

记录日期：2026-07-22

## 1. 一句话定位

EvalAgent 是一个用户需求驱动的多模态评测集自动生成与模型诊断系统。

它的核心目标不是单纯整理数据，也不是单纯跑模型准确率，而是把下面这条链路打通：

```text
用户自然语言需求
-> 动态召回候选样本
-> 样本相关性 / 评测价值 / 历史诊断记忆融合排序
-> 生成 custom benchmark
-> 调用目标模型预测
-> 自动判分 + LLM judge
-> 输出能力诊断报告
-> 记录推荐轨迹、耗时、质量门禁和稳定性分析
```

## 2. 当前系统主入口

推荐主入口：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py
```

推荐演示命令：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id demo_latest_100 \
  --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算100条。" \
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
  --stability-report data/evaluation_runs/prediction_stability_qwen_ranked_81_vs_72/stability_report.json \
  --overwrite
```

轻量 smoke demo 可以使用：

```bash
bash scripts/pipeline/demo_smoke.sh
```

## 3. 当前系统已经实现什么

### 3.1 用户需求驱动的动态候选召回

系统会先解析用户输入的自然语言需求，再生成 retrieval query，并从 full Academic-5 Zvec 索引中动态召回候选样本。

当前默认不是固定 193 条候选池，而是：

```text
candidate_k = max(benchmark_size * candidate_multiplier, candidate_k_min)
默认 candidate_multiplier = 5
默认 candidate_k_min = 50
```

例如 benchmark size 为 100 时，默认先召回 500 条候选。

### 3.2 R_i / V_i / F_i 样本选择机制

当前 benchmark 生成不是随机抽样，而是综合使用：

```text
R_i：样本与当前用户需求的相关性
V_i：样本的模型区分价值
F_i：融合后的综合排序分数
```

其中 V_i 当前已经使用 full 2500 样本的评测价值文件：

```text
data/evaluation_value/full_2500_evaluation_value.jsonl
```

### 3.3 KAG-inspired 评测记忆

当前 KAG 更准确的定位是：

```text
KAG-inspired evaluation memory
```

它不是系统主线，也不是一个重型图数据库系统。它的作用是把历史运行中的样本选择、模型表现、judge 结果和错误模式沉淀成长期可复用的评测记忆。

当前 KAG 主要输出：

```text
data/kag/nodes.jsonl
data/kag/edges.jsonl
data/kag/sample_profiles.jsonl
data/kag/model_profiles.jsonl
data/kag/error_patterns.jsonl
data/kag/kag_summary.json
```

KAG 在当前系统中的实际作用：

```text
1. 给候选样本增加 K_i 历史诊断记忆分数
2. 帮助系统优先选择更容易暴露模型弱点的样本
3. 在报告中解释为什么推荐这些 benchmark 样本
4. 支持模型画像、样本画像和错误模式分析
```

不建议把 KAG 讲成系统唯一核心。更准确的展示口径是：

```text
系统以用户需求驱动的动态 benchmark 生成为核心，
结合 R_i 相关性、V_i 评测价值和 KAG-inspired 历史评测记忆，
实现可解释、可复现、可诊断的多模态模型评测流程。
```

### 3.4 Dataset-specific judging standard

系统已经支持不同数据集使用不同判分标准，而不是所有题目共用一套判分规则。

在最近的 100 条验证 run 中，quality gate 检查到：

```text
evaluation_standard_distribution:
qcaleval_custom_scientific_rubric: 97
scienceqa_multiple_choice_accuracy: 1
mathvista_answer_extraction_accuracy: 1
chartqa_relaxed_accuracy: 1
```

这说明报告和质量门禁已经能识别并记录不同数据集的判分标准。

### 3.5 模型评测与诊断报告

系统已经支持：

```text
模型预测
prediction cache
自动判分
LLM judge
judge cache
结果汇总
错误案例收集
诊断报告生成
quality gate
runtime metrics
prediction stability
```

正式报告包括：

```text
总体准确率
优势能力
薄弱能力
能力 / 任务 / 难度 / 数据集 / 领域表现
Evaluation Standards
Benchmark Recommendation Trace
KAG Evidence Path
Prediction Stability
样本不足类别
代表性错误案例
改进建议
```

## 4. 当前可引用的验证结果

最近一次可作为系统现状证据的 run：

```text
data/evaluation_runs/kag_eval_baseline_dedup_100
```

用户需求：

```text
我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算100条。
```

基础信息：

```text
candidate_source: zvec
benchmark_selection_mode: ranked
benchmark_size: 100
candidate_rows: 483
recommendation_trace_rows: 100
model_key: qwen_vl_plus
```

模型结果：

```text
total: 100
valid: 100
invalid: 0
correct: 72
incorrect: 28
unresolved: 0
accuracy: 72%
level: 中等
quality_status: PASS
```

耗时结果：

```text
retrieve_zvec_candidates_seconds: 0.667
fuse_dynamic_candidates_seconds: 0.118
diversity_rerank_dynamic_candidates_seconds: 1.189
build_custom_benchmark_seconds: 0.081
model_evaluation_seconds: 228.978
reporting_seconds: 0.084
total_seconds: 231.217
```

结论：

```text
生成 benchmark 和报告本身很快。
主要耗时集中在模型预测和 judge 阶段。
```

稳定性指标：

```text
prediction_flip_rate: 99%
correctness_flip_rate: 19%
same_prediction_but_correctness_flip_rate: 0%
best_case_accuracy: 86%
worst_case_accuracy: 67%
pairwise_prediction_agreement: 1%
```

解释：

```text
81% 到 72% 的差异主要来自模型重新预测时输出漂移，
不是 benchmark 样本变化，也不是同一 prediction 被 judge 改判。
```

## 5. KAG 的验证结论

已有 KAG A/B 验证：

```text
baseline：动态 Zvec + R_i/V_i/F_i，不启用 KAG
KAG：动态 Zvec + R_i/V_i/K_i/F_i，启用 KAG
```

推荐阶段结果：

```text
overlap: 87/100
known-error hit rate: 0.28 -> 0.41
high-confidence historical error rate: 0.28 -> 0.41
mean discrimination score: 0.5317 -> 0.5940
mean F_i: 0.4744 -> 0.5259
```

最终评测结果：

```text
baseline accuracy: 72%
KAG accuracy: 62%
```

这不表示 KAG 让系统变差。KAG 的目标不是提高被测模型分数，而是让 benchmark 更有诊断价值。它会倾向于选择历史上更容易暴露模型弱点的样本，因此模型准确率下降是可以解释的。

当前对 KAG 的稳妥结论：

```text
KAG 对最终准确率不是稳定增益模块。
KAG 的价值主要体现在增强可解释性、历史评测记忆复用和弱点暴露能力。
```

当前正式报告已经新增：

```text
## KAG Evidence Path
```

该章节会把本次入选样本和全局 KAG 记忆连接起来，展示：

```text
本次排序是否启用 KAG
平均 K_i
命中目标模型历史错误样本比例
命中 known-error model 样本比例
覆盖历史错误模式数量
覆盖的目标模型历史薄弱能力
每个 top 样本的历史正确率、已知错误模型和 KAG reason
```

在 `kag_eval_enhanced_dedup_100` 的验证报告中，KAG Evidence Path 显示：

```text
平均 K_i: 0.732
命中 qwen_vl_plus 历史错误样本: 41 / 100
命中 known-error model 样本: 41 / 100
命中历史低正确率样本: 23 / 100
覆盖历史错误模式数: 30
```

## 6. 当前系统的主要创新点

### 6.1 用户需求驱动的动态 benchmark 生成

用户可以直接输入自然语言需求，系统自动完成需求解析、候选召回、排序和 benchmark 生成。

这是当前最核心、最容易讲清楚的创新点。

### 6.2 相关性与评测价值融合的样本选择

系统不是只按相似度选样本，也不是随机抽样，而是融合：

```text
当前需求相关性 R_i
样本历史区分价值 V_i
历史诊断记忆 K_i
多样性约束
```

这让生成的 benchmark 同时考虑“符合用户需求”和“能测出模型差异”。

### 6.3 推荐与评测的一体化闭环

系统从 benchmark 推荐一直走到模型评测和诊断报告，不停留在单点脚本。

这条闭环是：

```text
推荐什么数据
为什么推荐这些数据
模型在这些数据上表现如何
错在哪里
结果是否可复现
模型输出是否稳定
```

### 6.4 Dataset-specific judging

系统按数据集和题型使用不同判分标准，提高评测结果的可信度。

### 6.5 Prediction stability 作为评测指标

系统不只看单次 accuracy，还能分析同一模型多次运行的输出漂移和正确性变化。

这能帮助解释为什么同一模型、同一批题会出现分数波动。

## 7. 当前系统仍然存在的边界

### 7.1 数据池规模仍有限

当前 full pool 约 2500 条，适合做原型和特定场景评测，但还不足以支撑非常宽泛的通用评测平台表述。

### 7.2 KAG 目前是增强项，不是主线依赖

KAG 已经能增强解释和弱点覆盖，但它不是系统能否运行的必要条件，也不应被包装成唯一创新点。

### 7.3 LLM judge 仍需要抽样人工复核

自动判分和 LLM judge 能降低人工成本，但开放题、语义题和科学图理解题仍存在误判风险。

正式汇报中建议说明：

```text
系统支持自动评测，但关键结论建议结合人工抽样复核。
```

### 7.4 单次准确率不能作为唯一结论

qwen_vl_plus 的稳定性分析显示，同一批样本多次预测会出现明显输出漂移。因此正式结论最好同时展示：

```text
accuracy
prediction stability
correctness flip rate
error cases
```

### 7.5 报告内容偏技术

当前诊断报告适合研发分析。若用于领导展示，建议再生成一页或两页摘要版，只保留：

```text
系统流程
核心创新
本次结果
KAG 作用
当前不足
下一步计划
```

## 8. 建议展示话术

可以这样讲：

```text
EvalAgent 解决的是多模态模型评测中 benchmark 选择不够自动化、
不够针对用户需求、评测结果缺少诊断解释的问题。

系统允许用户用自然语言描述评测目标，自动从全量样本池中召回候选，
结合需求相关性、样本评测价值和历史评测记忆生成 custom benchmark，
然后完成模型预测、自动判分和诊断报告生成。

KAG 在系统中不是为了让模型分数更高，而是把历史评测经验组织起来，
帮助选择更有诊断价值的样本，并解释为什么这些样本能够暴露模型弱点。
```

不建议这样讲：

```text
系统核心就是 KAG。
KAG 一定能提高模型准确率。
当前系统已经是通用评测平台。
```

## 9. 下一步建议

当前不建议继续盲目加功能。更优先的是做系统收敛：

```text
1. 固定 1 条正式演示命令
2. 固定 1 个 100 条验收 run
3. 固定 1 份完整诊断报告
4. 准备 1 份领导展示摘要
5. 明确当前系统边界
6. 后续再扩充数据池和人工复核机制
```

如果继续做技术优化，优先级建议是：

```text
P1：扩大数据池规模和覆盖范围
P1：建立人工抽样复核集，评估 judge 准确性
P2：优化 KAG 权重，避免过度偏向历史错误样本
P2：增加多次重复评测，形成稳定性置信区间
P3：整理 README 和演示脚本，降低使用门槛
```

## 10. 关键文件路径

主入口：

```text
scripts/pipeline/run_evalagent_pipeline.py
```

当前演示流程：

```text
docs/current_demo_workflow.md
```

KAG 使用说明：

```text
docs/evalagent_kag_system_usage.md
```

KAG A/B 验证：

```text
docs/evalagent_kag_full_effect_validation.md
```

Prediction cache 与稳定性：

```text
docs/evalagent_prediction_cache_and_stability.md
```

100 条诊断报告：

```text
data/evaluation_runs/kag_eval_baseline_dedup_100/reports_with_stability/qwen_vl_plus_diagnostic_report.md
data/evaluation_runs/kag_eval_enhanced_dedup_100/reports_kag_evidence/qwen_vl_plus_diagnostic_report.md
```

运行记录：

```text
data/evaluation_runs/kag_eval_baseline_dedup_100/manifest.json
data/evaluation_runs/kag_eval_baseline_dedup_100/runtime_metrics.json
data/evaluation_runs/kag_eval_baseline_dedup_100/quality_status.json
```
