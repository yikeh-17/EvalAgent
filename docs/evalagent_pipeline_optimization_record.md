# EvalAgent 项目优化修改记录

记录日期：2026-07-06

## 1. 本轮优化目标

本轮优化目标来自项目中的《EvalAgent_15天比赛冲刺改进报告》：先把已有分散脚本收束成一个可复现、可演示、可追踪的一键流程。

当前阶段聚焦 P0 优先级中的第一项：统一一键端到端流程。

本轮没有改动核心数据处理、模型调用、判分逻辑本身，而是新增一个 pipeline 总入口，用来串联已有模块，并为后续继续接入模型评测、质量门禁和报告生成打基础。

## 2. 新增文件

新增文件：

```text
scripts/pipeline/run_evalagent_pipeline.py
```

该文件目前是 EvalAgent 的统一 pipeline 入口，负责：

1. 解析命令行参数。
2. 创建独立运行目录。
3. 创建标准子目录。
4. 生成 `manifest.json`。
5. 自动运行自然语言需求解析。
6. 自动生成检索 query。
7. 自动生成定制 benchmark。

## 3. 当前 pipeline 已支持的命令

推荐使用项目虚拟环境运行：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py   --run-id demo_quantum   --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。"   --benchmark-size 20   --overwrite
```

## 4. 当前输出目录结构

运行后会生成：

```text
data/evaluation_runs/<run_id>/
├── manifest.json
├── requirement/
│   ├── parsed_requirement.json
│   └── retrieval_query.json
├── benchmark/
│   ├── benchmark_n20.jsonl
│   └── benchmark_n20.summary.json
├── predictions/
├── judging/
├── results/
├── reports/
└── logs/
    ├── 01_parse_requirement.log
    ├── 02_build_retrieval_query.log
    └── 03_build_custom_benchmark.log
```

示例运行目录：

```text
data/evaluation_runs/demo_quantum/
```

## 5. 已完成的 pipeline 步骤

### 5.1 初始化运行目录

功能：

- 根据 `--run-id` 创建独立运行目录。
- 支持 `--overwrite` 覆盖已有运行目录。
- 创建 `requirement`、`benchmark`、`predictions`、`judging`、`results`、`reports`、`logs` 等标准子目录。

解决的问题：

- 避免旧文件污染新运行。
- 为后续运行追踪和质量门禁提供稳定目录结构。

### 5.2 写入 manifest.json

生成文件：

```text
data/evaluation_runs/<run_id>/manifest.json
```

记录内容包括：

- `run_id`
- `created_at`
- `project_root`
- `run_dir`
- `requirement`
- `model_key`
- `benchmark_size`
- `status`
- `steps`

每完成一个 pipeline 步骤，会向 `steps` 中追加该步骤的状态、输出文件和日志路径。

### 5.3 自动运行需求解析

调用脚本：

```text
scripts/evalagent/01_parse_requirement.py
```

输出文件：

```text
data/evaluation_runs/<run_id>/requirement/parsed_requirement.json
```

日志文件：

```text
data/evaluation_runs/<run_id>/logs/01_parse_requirement.log
```

当前验证结果：成功。

### 5.4 自动生成 retrieval_query

调用脚本：

```text
scripts/evalagent/02_build_retrieval_query.py
```

输出文件：

```text
data/evaluation_runs/<run_id>/requirement/retrieval_query.json
```

日志文件：

```text
data/evaluation_runs/<run_id>/logs/02_build_retrieval_query.log
```

当前验证结果：成功。

### 5.5 自动生成定制 benchmark

调用脚本：

```text
scripts/reranking/08_build_custom_benchmark.py
```

默认输入：

```text
data/reranking/diversity_reranked.jsonl
```

支持参数：

```text
--reranked-input
```

输出文件：

```text
data/evaluation_runs/<run_id>/benchmark/benchmark_n20.jsonl
```

同时生成 summary：

```text
data/evaluation_runs/<run_id>/benchmark/benchmark_n20.summary.json
```

日志文件：

```text
data/evaluation_runs/<run_id>/logs/03_build_custom_benchmark.log
```

当前验证结果：成功。

验证命令：

```bash
wc -l data/evaluation_runs/demo_quantum/benchmark/benchmark_n20.jsonl
```

验证结果：

```text
20 data/evaluation_runs/demo_quantum/benchmark/benchmark_n20.jsonl
```

## 6. 当前 manifest 示例状态

当前成功运行后，`manifest.json` 中的状态为：

```text
build_custom_benchmark
```

已记录三个成功步骤：

```text
parse_requirement: success
build_retrieval_query: success
build_custom_benchmark: success
```

## 7. 目前已解决的问题

本轮修改已经解决：

1. 多脚本运行顺序依赖人工记忆的问题。
2. 输出文件散落在多个默认目录的问题。
3. 旧运行结果容易污染新运行的问题。
4. 无统一 manifest 记录的问题。
5. 无法从自然语言需求直接推进到 benchmark 文件的问题。

## 8. 当前尚未完成的优化项

根据优化文件，后续还需要继续做：

1. 接入模型评测：从 `benchmark_n20.jsonl` 生成 predictions。
2. 接入自动判分与 LLM 判分。
3. 生成 evaluation summary。
4. 生成 diagnostic report。
5. 增加 `quality_status=PASS/WARN/FAIL` 质量门禁。
6. 支持 prediction-only 模式。
7. 支持 custom OpenAI-compatible API provider。
8. 增加可复现实验配置快照。
9. 增加 95% CI、样本量说明、标签覆盖率等报告可信度指标。
10. 增加 smoke test 和自动测试。

## 9. 下一步建议

下一步建议接入模型评测 pipeline。

目标流程：

```text
benchmark_n20.jsonl
→ predictions
→ judging input
→ auto judge
→ LLM judge
→ summary.json
```

建议优先对接已有脚本：

```text
scripts/benchmark_evaluation/02_run_evaluation_pipeline.py
```

接入后，统一 pipeline 应继续输出：

```text
data/evaluation_runs/<run_id>/predictions/
data/evaluation_runs/<run_id>/judging/
data/evaluation_runs/<run_id>/results/
```

同时在 `manifest.json` 中继续追加后续步骤状态。

## 10. 注意事项

1. 远程服务器运行时推荐使用 `.venv/bin/python`，不要直接使用 `python`，因为当前系统没有 `python` 命令别名。
2. 当前 pipeline 依赖已有文件：

```text
data/reranking/diversity_reranked.jsonl
```

3. 当前还没有接入真实模型推理与报告生成，现阶段完成的是从自然语言需求到定制 benchmark 的一键流程。
4. 不应将服务器密码、API Key 或其他敏感信息写入项目文档、日志或 manifest。

## 11. 2026-07-06 追加修改：可选接入模型评测

本次追加修改了：

```text
scripts/pipeline/run_evalagent_pipeline.py
```

新增能力：

1. 新增可选参数 `--run-model-evaluation`。
2. 新增 `--model-config`，默认使用：

```text
configs/model_evaluation/qwen_models.json
```

3. 新增 `--common-config`，默认使用：

```text
configs/model_evaluation/common.json
```

4. 新增 `--eval-limit`，用于 smoke test 时只评测前 N 条样本。
5. 新增 `--skip-inference`，透传给现有评测脚本，用于复用已有 prediction 文件。
6. 新增 `--skip-llm-judge`，透传给现有评测脚本，用于跳过 LLM Judge，仅汇总自动判分结果。
7. 新增 `model_evaluation/` 运行子目录。

默认运行时不会直接调用模型 API，而是将 `model_evaluation` 记录为 skipped：

```text
model_evaluation: skipped
```

原因：当前服务器环境没有设置 `DASHSCOPE_API_KEY`，直接运行模型评测会失败。等 API Key 配置好后，可以使用以下命令进行 1 条样本 smoke test：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py   --run-id demo_quantum_eval_smoke   --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。"   --benchmark-size 20   --run-model-evaluation   --eval-limit 1   --skip-llm-judge   --overwrite
```

如果不加 `--skip-llm-judge`，评测流程还会调用 LLM Judge，需要保证 `DASHSCOPE_API_KEY` 可用。

当前验证结果：

```text
.venv/bin/python -m py_compile scripts/pipeline/run_evalagent_pipeline.py
```

通过。

默认 pipeline 运行通过，并生成：

```text
parse_requirement: success
build_retrieval_query: success
build_custom_benchmark: success
model_evaluation: skipped
```

## 12. 2026-07-06 追加修改：修复 eval-limit 与 judging 数量不一致

在首次运行 1 条样本 smoke test 时发现：

```text
--eval-limit 1
```

只限制了模型预测数量为 1，但下游 judging 仍使用完整 20 条 benchmark，导致：

```text
predictions: 1
judging_input: 20
auto_judged: 20
summary.total: 20
invalid: 19
```

这说明技术流程虽然执行成功，但不符合 smoke test 的质量标准。

修复方式：

在 `scripts/pipeline/run_evalagent_pipeline.py` 中新增：

```text
build_limited_benchmark()
```

当传入 `--eval-limit N` 时，pipeline 会先从正式 benchmark 中截取前 N 条，生成：

```text
data/evaluation_runs/<run_id>/benchmark/benchmark_eval_n<N>.jsonl
```

然后把该限制版 benchmark 传给：

```text
scripts/benchmark_evaluation/02_run_evaluation_pipeline.py
```

这样可以保证：

```text
benchmark rows == predictions rows == judging_input rows == auto_judged rows
```

重新验证命令：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py   --run-id demo_quantum_eval_smoke   --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。"   --benchmark-size 20   --run-model-evaluation   --eval-limit 1   --skip-llm-judge   --overwrite
```

验证结果：

```text
benchmark_eval_n1.jsonl: 1
qwen_vl_plus_predictions.jsonl: 1
qwen_vl_plus_judging_input.jsonl: 1
qwen_vl_plus_auto_judged.jsonl: 1
summary.overall.total: 1
summary.overall.valid: 1
summary.overall.invalid: 0
```

当前 1 条 smoke test 达标。由于使用了 `--skip-llm-judge`，该样本仍可能处于：

```text
pending_llm_judge
```

这是预期行为；下一步需要取消 `--skip-llm-judge`，验证完整 LLM Judge 链路。

## 13. 2026-07-06 追加验证：完整 LLM Judge smoke test 通过

在修复 `--eval-limit` 后，继续运行 1 条样本完整 LLM Judge smoke test。

运行命令：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py   --run-id demo_quantum_llm_smoke   --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。"   --benchmark-size 20   --run-model-evaluation   --eval-limit 1   --overwrite
```

本次不使用 `--skip-llm-judge`，因此完整执行：

```text
模型预测 → judging input → auto judge → LLM judge → summary
```

生成关键文件：

```text
data/evaluation_runs/demo_quantum_llm_smoke/model_evaluation/qwen_vl_plus/judging/qwen_vl_plus_llm_judged.jsonl
data/evaluation_runs/demo_quantum_llm_smoke/model_evaluation/qwen_vl_plus/results/qwen_vl_plus_summary.json
```

验证结果：

```text
qwen_vl_plus_llm_judged.jsonl: 1
summary.overall.total: 1
summary.overall.valid: 1
summary.overall.invalid: 0
summary.overall.unresolved: 0
review_status.pending_count: 0
review_status.needs_manual_review: false
judge_method_distribution.llm_judge: 1
```

结论：

1 条样本的完整模型评测与 LLM Judge 链路已经跑通，达到 smoke test 标准。

下一步应接入 reporting：

```text
scripts/reporting/02_run_reporting_pipeline.py
```

目标是从 summary 和 error cases 继续生成：

```text
diagnostic_report.json
diagnostic_report.md
```

## 14. 2026-07-06 追加修改：接入 reporting 诊断报告生成

本次继续修改：

```text
scripts/pipeline/run_evalagent_pipeline.py
```

新增 pipeline 步骤：

```text
reporting
```

当 `--run-model-evaluation` 启用，并且模型评测成功生成 summary 后，pipeline 会自动调用：

```text
scripts/reporting/02_run_reporting_pipeline.py
```

输入文件：

```text
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/results/<model_key>_summary.json
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/results/<model_key>_error_cases.jsonl
```

输出目录：

```text
data/evaluation_runs/<run_id>/reports/
```

输出文件：

```text
<model_key>_diagnostic_report.json
<model_key>_diagnostic_report.md
```

验证命令：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py   --run-id demo_quantum_report_smoke   --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。"   --benchmark-size 20   --run-model-evaluation   --eval-limit 1   --overwrite
```

验证结果：

```text
parse_requirement: success
build_retrieval_query: success
build_custom_benchmark: success
model_evaluation: success
reporting: success
```

生成文件：

```text
data/evaluation_runs/demo_quantum_report_smoke/reports/qwen_vl_plus_diagnostic_report.json
data/evaluation_runs/demo_quantum_report_smoke/reports/qwen_vl_plus_diagnostic_report.md
```

报告内容已确认包含：

1. 总体样本数、有效样本数、正确数、错误数、准确率。
2. 总体结论。
3. 能力、任务、难度、数据集、领域维度表现表。
4. 样本不足提示。
5. 典型错误案例。
6. 改进建议。
7. 质量控制状态。

当前 1 条样本端到端 smoke test 已完整跑通：

```text
自然语言需求
→ parsed_requirement.json
→ retrieval_query.json
→ benchmark_n20.jsonl
→ benchmark_eval_n1.jsonl
→ predictions
→ auto judge
→ LLM judge
→ summary.json
→ diagnostic_report.json / diagnostic_report.md
```

下一步建议：增加 `quality_status.json`，将 PASS/WARN/FAIL 质量门禁显式写入 run 目录。

## 15. 2026-07-06 追加修改：接入 quality gate 质量门禁

本次继续修改：

```text
scripts/pipeline/run_evalagent_pipeline.py
```

新增 pipeline 步骤：

```text
quality_gate
```

当模型评测与 reporting 完成后，pipeline 会自动生成：

```text
data/evaluation_runs/<run_id>/quality_status.json
```

质量门禁当前检查项：

1. `prediction_count_match`：预测条数是否等于评测 benchmark 条数。
2. `judged_count_match`：判分条数是否等于评测 benchmark 条数。
3. `summary_total_match`：summary.total 是否等于评测 benchmark 条数。
4. `invalid_zero`：invalid_count 是否为 0。
5. `pending_zero`：pending_count 是否为 0。
6. `unresolved_zero`：unresolved_count 是否为 0。
7. `report_json_exists`：JSON 诊断报告是否存在。
8. `report_markdown_exists`：Markdown 诊断报告是否存在。

质量状态规则：

```text
PASS：所有硬性检查通过，且无 warning。
WARN：硬性检查通过，但存在 low confidence 或 unknown metadata 等 warning。
FAIL：任一硬性检查失败。
```

验证命令：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py   --run-id demo_quantum_quality_smoke   --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。"   --benchmark-size 20   --run-model-evaluation   --eval-limit 1   --overwrite
```

验证结果：

```text
quality_status: PASS
prediction_count_match: PASS
judged_count_match: PASS
summary_total_match: PASS
invalid_zero: PASS
pending_zero: PASS
unresolved_zero: PASS
report_json_exists: PASS
report_markdown_exists: PASS
warnings: []
```

manifest 中新增记录：

```text
quality_gate: success
```

当前端到端 smoke test 已达到自动质量门禁 PASS 标准。

## 16. 2026-07-06 追加验证：20 条 smoke test PASS

在 1 条端到端 smoke test 通过后，继续运行 20 条 smoke test。

运行命令：

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py   --run-id demo_quantum_quality_smoke20   --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算20条。"   --benchmark-size 20   --run-model-evaluation   --eval-limit 20   --overwrite
```

验证结果：

```text
quality_status: PASS
expected_count: 20
prediction_count: 20
judged_count: 20
summary.overall.total: 20
summary.overall.valid: 20
summary.overall.invalid: 0
summary.overall.unresolved: 0
review_status.pending_count: 0
review_status.low_confidence_count: 0
warnings: []
```

模型评测摘要：

```text
model_key: qwen_vl_plus
model_id: qwen3-vl-plus
total: 20
correct: 11
incorrect: 9
accuracy: 0.55
```

判分方法分布：

```text
llm_judge: 14
normalized_exact_match: 4
choice_match: 1
numeric_match: 1
```

关键输出文件：

```text
data/evaluation_runs/demo_quantum_quality_smoke20/quality_status.json
data/evaluation_runs/demo_quantum_quality_smoke20/model_evaluation/qwen_vl_plus/results/qwen_vl_plus_summary.json
data/evaluation_runs/demo_quantum_quality_smoke20/reports/qwen_vl_plus_diagnostic_report.json
data/evaluation_runs/demo_quantum_quality_smoke20/reports/qwen_vl_plus_diagnostic_report.md
```

结论：

20 条小规模演示集已经完成从自然语言需求到诊断报告与质量门禁的完整端到端运行，并达到 PASS 标准。

下一步建议：准备比赛版 100-150 条 benchmark 或先增加 prediction-only / custom API provider，以便支持“用户自己的模型”。

## 17. 2026-07-06 追加修改：用户模型接入、100 条 benchmark、README/架构图/演示脚本

本次继续补齐比赛前必须项。

### 用户目标模型接入

已新增 custom OpenAI-compatible provider：

```text
scripts/model_evaluation/providers/custom_api_provider.py
configs/model_evaluation/custom_api_example.json
```

已修改 runner provider 注册：

```text
scripts/model_evaluation/run_pilot_model.py
```

当前支持 provider：

```text
dashscope
zhipu
kimi
custom_api
```

### Prediction-only 模式

已在 pipeline 中新增：

```text
--prediction-file
```

用户提供已有预测 JSONL 时，pipeline 会：

1. 复制 prediction 文件到当前 run 的标准 predictions 目录。
2. 自动启用 skip inference。
3. 继续执行 judging、summary、reporting、quality gate。

验证 run：

```text
data/evaluation_runs/demo_quantum_prediction_only_smoke/
```

验证结果：

```text
quality_status: PASS
prediction_count: 20
judged_count: 20
warnings: []
```

### 100 条 benchmark 与标签覆盖

已在 pipeline 中新增 metadata normalization：

```text
normalize_benchmark_metadata
```

生成文件：

```text
data/evaluation_runs/<run_id>/benchmark/metadata_audit.json
```

验证 run：

```text
data/evaluation_runs/demo_quantum_metadata_smoke/
```

验证结果：

```text
benchmark_n100.jsonl: 100
changed_rows: 34
unknown_before.domain_unknown: 20
unknown_before.task_type_unknown: 20
unknown_before.difficulty_unknown: 34
unknown_before.ability_unknown: 20
unknown_after.domain_unknown: 0
unknown_after.task_type_unknown: 0
unknown_after.difficulty_unknown: 0
unknown_after.ability_unknown: 0
```

### 可复现运行记录

已新增：

```text
config_snapshot.json
```

记录内容包括：

1. 命令参数。
2. Python executable。
3. project root。
4. git commit。
5. git branch。
6. git status --short。
7. reranked input / model config / common config / prediction file 路径。
8. 关键输入文件 SHA256。

验证 run：

```text
data/evaluation_runs/demo_quantum_snapshot_smoke/config_snapshot.json
```

### README、架构图、演示脚本

已新增：

```text
README.md
docs/evalagent_architecture.md
scripts/pipeline/demo_smoke.sh
```

`docs/evalagent_architecture.md` 包含 Mermaid 架构图。

`scripts/pipeline/demo_smoke.sh` 可用于现场 20 条 smoke 演示。

## 18. 当前必须项完成状态

| 必须项 | 当前状态 |
|---|---|
| 一键端到端运行 | 已完成，20 条 smoke PASS |
| 用户目标模型接入 | 已完成，支持 prediction-only 与 custom_api provider |
| 100-150 条分层 benchmark | 已完成 100 条 benchmark 生成；已具备跨数据集/任务/能力覆盖 |
| 标签覆盖与质量门禁 | 已完成 metadata normalization 与 quality_status PASS/WARN/FAIL |
| 可复现运行记录 | 已完成 manifest + config_snapshot + hashes + git info |
| 稳定 JSON/Markdown 诊断报告 | 已完成并通过 20 条 smoke 验证 |
| 完整 README、架构图、演示脚本 | 已完成 README、架构文档、demo_smoke.sh |

