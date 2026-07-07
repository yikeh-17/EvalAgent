# EvalAgent 架构说明

## 总体流程

```mermaid
flowchart TD
    A[自然语言评测需求] --> B[Requirement Parser]
    B --> C[Retrieval Query Builder]
    C --> D[Diversity-reranked Candidates]
    D --> E[Custom Benchmark]
    E --> F[Metadata Normalization]
    F --> G{Run model evaluation?}
    G -- no --> H[Manifest / Benchmark only]
    G -- yes --> I[Target Model / Prediction-only]
    I --> J[Judging Input]
    J --> K[Auto Judge]
    K --> L[LLM Judge]
    L --> M[Summary JSON]
    M --> N[Diagnostic Report JSON/MD]
    N --> O[Quality Gate PASS/WARN/FAIL]
```

## 目录结构

```text
scripts/pipeline/run_evalagent_pipeline.py      # 统一入口
scripts/evalagent/                             # 需求解析与检索 query
scripts/reranking/                             # 候选重排与 benchmark 生成
scripts/model_evaluation/                      # 模型调用与 provider
scripts/judging/                               # 判分流程
scripts/benchmark_evaluation/                  # 模型评测总流程
scripts/reporting/                             # 诊断报告生成
data/evaluation_runs/<run_id>/                 # 每次运行的独立输出
```

## 当前已完成能力

- 一键端到端运行
- 独立 run_id 输出目录
- manifest 与 config_snapshot
- 20 条 smoke test PASS
- 100 条 benchmark 生成与 metadata normalization
- prediction-only 模式
- custom OpenAI-compatible provider
- JSON/Markdown 诊断报告
- quality_status PASS/WARN/FAIL

## 比赛演示建议

1. 先展示自然语言需求。
2. 运行 `scripts/pipeline/demo_smoke.sh`。
3. 展示 `quality_status.json` 的 PASS。
4. 展示 Markdown 诊断报告中的总体结论、能力表现和典型错误案例。
