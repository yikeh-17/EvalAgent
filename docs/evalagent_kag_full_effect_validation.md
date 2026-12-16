# EvalAgent KAG 完整效果验证记录

记录日期：2026-07-22

## 1. 验证目标

验证 KAG 不只是在推荐阶段改变 benchmark 组成，还要看它是否会让最终模型评测更具诊断价值。

本次采用同一用户需求、同一模型、同一 benchmark size，对比：

```text
baseline：动态 Zvec + R_i/V_i/F_i，不启用 KAG
KAG：动态 Zvec + R_i/V_i/K_i/F_i，启用 KAG
```

用户需求：

```text
我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算100条。
```

模型：

```text
qwen_vl_plus
```

## 2. 运行目录

```text
data/evaluation_runs/kag_eval_baseline_dedup_100
data/evaluation_runs/kag_eval_enhanced_dedup_100
data/evaluation_runs/kag_eval_compare_dedup_100
```

## 3. 推荐阶段 A/B 结果

```text
overlap: 87/100
known-error hit rate: 0.28 -> 0.41
high-confidence historical error rate: 0.28 -> 0.41
mean discrimination score: 0.5317 -> 0.5940
mean F_i: 0.4744 -> 0.5259
```

说明：

KAG 确实把更多历史上能暴露 `qwen_vl_plus` 弱点的样本排到了前面。

## 4. 最终模型评测结果

### Baseline

```text
total: 100
valid: 100
correct: 72
incorrect: 28
accuracy: 0.72
quality_status: PASS
```

### KAG

```text
total: 100
valid: 100
correct: 62
incorrect: 38
accuracy: 0.62
quality_status: PASS
```

## 5. 如何理解准确率下降

KAG 后准确率从 `72%` 降到 `62%`，这不表示系统变差。

本次 KAG 的目标不是让模型得分更高，而是让 benchmark 更有诊断价值。KAG 增加了历史薄弱样本和高区分度样本，因此模型更容易暴露错误。

这说明 KAG 的实际效果是：

```text
更容易发现 qwen_vl_plus 的弱点
```

而不是：

```text
让 qwen_vl_plus 看起来更强
```

## 6. 当前结论

KAG 在本次完整链路中是有效的：

- 推荐阶段：提高了历史薄弱样本命中率。
- 评测阶段：让 qwen_vl_plus 暴露出更多错误。
- 报告阶段：两组 quality_status 均为 PASS，结果可用于诊断分析。

但也需要注意：

- KAG 让 `target ability hit rate` 轻微下降 `0.01`。
- KAG 让 `target task hit rate` 下降 `0.03`。

后续可以调小 KAG 权重，例如：

```text
R_i: 0.70
V_i: 0.20
K_i: 0.10
```

以减少对当前用户需求匹配度的影响。

## 7. 关键报告路径

```text
data/evaluation_runs/kag_eval_baseline_dedup_100/reports/qwen_vl_plus_diagnostic_report.md
data/evaluation_runs/kag_eval_enhanced_dedup_100/reports/qwen_vl_plus_diagnostic_report.md
data/evaluation_runs/kag_eval_compare_dedup_100/kag_eval_comparison_report.md
```
