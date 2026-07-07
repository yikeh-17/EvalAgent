# EvalAgent: End-to-End Multimodal Evaluation and Diagnostics

EvalAgent is a multimodal academic-model evaluation system that turns a natural-language evaluation request into a curated benchmark, runs target models, scores predictions, and produces capability-diagnosis reports.

The current repository implements a six-module workflow for this purpose:

1. Natural-language evaluation requirement parsing
2. Multimodal benchmark sample semantic retrieval
3. Relevance, value, fusion, and diversity reranking
4. Custom benchmark generation under budget constraints
5. Target-model inference, automatic scoring, LLM judging, and result summarization
6. Capability diagnosis, error analysis, and Markdown/JSON reporting

The workflow is designed for academic benchmark construction and diagnostic evaluation rather than as a polished production service.

---

## 1. Project Overview

A typical EvalAgent run takes a requirement such as:

```text
I want to evaluate a multimodal model for understanding quantum experiment plots,
with emphasis on trend analysis, parameter extraction, and scientific reasoning.
Prefer medium and hard samples, with a budget of 20 examples.
```

It then:

- parses the request into structured evaluation preferences,
- retrieves relevant benchmark samples from academic multimodal corpora,
- reranks them with relevance and value signals,
- assembles a custom benchmark,
- runs the target model on the selected samples,
- judges the outputs automatically or with an LLM judge,
- and generates diagnostic reports.

---

## 2. The Six Modules

### Module 1: Requirement parsing

The parser converts a natural-language requirement into a structured evaluation profile with target domains, tasks, abilities, difficulty preferences, and budget.

### Module 2: Multimodal semantic retrieval

The retrieval stage uses multimodal embeddings and vector search to locate candidate benchmark samples that match the requested evaluation intent.

### Module 3: Relevance, value, fusion, and diversity reranking

The reranking stage combines:

- semantic relevance $R_i$
- evaluation value $V_i$
- fused score $F_i$
- diversity-aware reranking

to produce a balanced and informative benchmark subset.

### Module 4: Custom benchmark generation

This module builds a budgeted benchmark JSONL file from the reranked candidates.

### Module 5: Model evaluation and judging

This module supports:

- target model inference
- automatic scoring
- LLM-based judging
- result summarization and error collection

### Module 6: Capability diagnosis and reporting

This module creates diagnostic report outputs including:

- capability-level summaries
- representative error cases
- Markdown reports
- JSON reports

---

## 3. Supported Model Calling Ways

The current repository already contains provider-based integrations for:

- DashScope (Qwen)
- GLM
- Kimi

The provider interface can also be extended to support:

- user-provided API models,
- local models,
- or prediction-result files via a unified config-driven entry point.

The provider configuration lives under configs/model_evaluation.

---

## 4. Installation

```bash
git clone https://github.com/yikeh-17/academic_benchmark_retrieval.git
cd academic_benchmark_retrieval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Typical runtime dependencies include:

- numpy
- requests
- tqdm
- zvec
- dashscope or other provider SDKs depending on the selected backend

---

## 5. Key Commands

### Generate a custom benchmark

```bash
python3 scripts/reranking/08_build_custom_benchmark.py \
  --input data/reranking/pilot_relevance.jsonl \
  --output data/benchmark/benchmark_n50.jsonl
```

### Run module 5 end-to-end evaluation

```bash
python3 scripts/benchmark_evaluation/02_run_evaluation_pipeline.py \
  --benchmark data/benchmark/benchmark_n50.jsonl \
  --config configs/model_evaluation/qwen_models.json \
  --common-config configs/model_evaluation/common.json \
  --model-key qwen_vl_plus \
  --overwrite
```

### Run module 6 reporting pipeline

```bash
python3 scripts/reporting/02_run_reporting_pipeline.py \
  --summary data/benchmark_evaluation/results/qwen_vl_plus_summary.json \
  --errors data/benchmark_evaluation/results/qwen_vl_plus_error_cases.jsonl \
  --model-key qwen_vl_plus \
  --overwrite
```

---

## 6. Output Files

The main workflow produces the following artifacts:

- benchmark JSONL
- prediction JSONL
- auto judged JSONL
- LLM judged JSONL
- summary JSON
- error cases JSONL
- diagnostic report JSON
- diagnostic report Markdown

The outputs are typically written under the data/benchmark, data/benchmark_evaluation, and reports directories.

---

## 7. Current Limitations

The current system is already useful for prototype evaluation and capability diagnosis, but it still has important limitations:

- the example benchmark is relatively small and intended for initial diagnosis
- some metadata remains unknown or incomplete
- open-ended questions mainly rely on LLM-based judging
- a more stable competition-oriented version is planned for 100 to 150 stratified benchmark items
- user-defined model integration still needs a more unified interface

The implementation should therefore be treated as an academic research workflow rather than a fully general-purpose evaluation platform.

---

## 8. Repository Layout

```text
configs/model_evaluation/     model provider configuration
scripts/evalagent/           module 1 workflow
scripts/reranking/           modules 2-4 workflow
scripts/judging/             module 5 judging logic
scripts/benchmark_evaluation/ module 5 pipeline
scripts/reporting/           module 6 reporting
data/benchmark/              benchmark outputs
data/benchmark_evaluation/   evaluation outputs
reports/                     diagnostic report outputs
```

---

## 9. License

This repository is intended for academic research and experimental development.

The original licenses and usage conditions of the underlying datasets, models, and software should be followed when using them.

参见 `docs/evalagent_architecture.md` 和 `scripts/pipeline/demo_smoke.sh`。
