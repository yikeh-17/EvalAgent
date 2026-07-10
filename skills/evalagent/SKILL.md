# EvalAgent Benchmark Skill

## 1. Skill 作用

EvalAgent Benchmark Skill 用于根据用户的自然语言评测需求，自动生成定制化多模态学术评测集，并对目标多模态模型进行推理、自动判分和能力诊断报告生成。

这个 skill 面向多模态学术模型评测场景，重点支持科研图表、科学问答、实验图理解、图表推理和数学视觉推理等任务。

## 2. 系统流程

当前 EvalAgent 实现了六个主要模块：

1. 科研评测需求解析
2. 多模态 benchmark 候选样本检索
3. 语义相关度 R_i 与评测价值 V_i 融合重排
4. 按用户预算生成定制评测集
5. 目标模型推理、自动判分与 LLM Judge
6. 能力诊断报告生成

## 3. 输入

主要输入包括：

- 用户自然语言评测需求
- Academic-5 多模态样本池
- 已预计算的样本评测价值 V_i
- 目标模型配置文件
- 通过环境变量提供的 API Key

当前项目中的关键输入文件包括：

- `data/processed/academic_5_merged.jsonl`
- `data/value_pilot/pilot_250.jsonl`
- `data/benchmark/benchmark_n50.jsonl`
- `configs/model_evaluation/common.json`
- `configs/model_evaluation/qwen_models.json`

## 4. 输出

主要输出包括：

- 定制 benchmark JSONL 文件
- 目标模型预测结果 JSONL 文件
- 自动判分 / LLM Judge 结果
- 模型评测 summary JSON
- 能力诊断报告 Markdown 和 JSON

典型输出文件包括：

- `data/benchmark/benchmark_n50.jsonl`
- `data/benchmark_evaluation/results/qwen_vl_plus_summary.json`
- `data/benchmark_evaluation/reports/qwen_vl_plus_diagnostic_report.md`
- `data/benchmark_evaluation/reports/qwen_vl_plus_diagnostic_report.json`

## 5. Demo 运行方式

运行已有 smoke demo：

```bash
bash scripts/pipeline/demo_smoke.sh