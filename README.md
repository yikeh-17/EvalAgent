# EvalAgent: Requirement-Driven Multimodal Benchmark Evaluation

EvalAgent turns a natural-language evaluation request into a customized multimodal academic benchmark, runs target models, judges answers, and produces diagnostic reports.

## Held-out error discovery

With a budget of 50 questions, EvalAgent's diagnosis preset found **28.60 previously hidden errors** on average, compared with **22.65 for embedding similarity**. That amounts to an 11.9 percentage point gain in error rate across 20 held-out evaluations of `qwen_vl_plus`.

Could feedback cut the question budget in half? In this experiment, 50 adaptive questions found 28.30 errors, while 100 questions ranked with the original weights found 47.55. The fixed diagnosis preset performed best at 50.

| Selection method | Mean errors in 50 questions | Mean errors in 100 questions |
|---|---:|---:|
| Random sampling | 19.66 | 39.38 |
| Embedding similarity | 22.65 | 43.65 |
| Original weights | 25.05 | 47.55 |
| Diagnosis weights | **28.60** | 47.50 |
| Diagnosis weights with feedback | 28.30 | **48.35** |

We grouped 500 candidates by source, image content and question text, then built memory from training groups only. The agent chooses 20 questions first and sees judgments only after locking each batch. These results cover one query and one target model. Diagnosis weights improved error discovery at the cost of fewer exact task matches.

[Held-out study and limitations](docs/held_out_discovery.md) · [Results and example trace](reports/discovery/results.json)

Replay with Python 3.11+ and the standard library. The second command writes an English report and a JSON trace into a new directory.

```bash
python -m scripts.experiments.held_out
python -m scripts.pipeline.run_adaptive --output-dir data/evaluation_runs/discovery_demo
```

## Retrieval ablation

EvalAgent retrieved **41 known errors in 100 selections**, compared with 24 for embedding similarity alone. We embedded one quantum experiment analysis request with `qwen3-vl-embedding`, retrieved 500 candidates from the 2,500-item Academic-5 index with Zvec, then compared selection methods on those same 500 items. The target was `qwen_vl_plus`.

| Selection method | Historical-Error Hit Rate@100 |
|---|---:|
| Random sampling, 100 seeds (mean ± sample SD) | 33.02% ± 3.81% |
| Embedding similarity only | 24.0% |
| Embedding + diversity reranking | 24.0% |
| Relevance + evaluation value + reranking | 28.0% |
| Full EvalAgent with historical memory | **41.0%** |

The full method recovered 17 additional historical errors over similarity alone, with five fewer exact task tag matches. The historical labels also inform ranking. This measures rediscovery of known failures on one query. Two supplementary experiments show how results vary with the candidate pool and encoder.

[Study design and limitations](docs/retrieval_ablation.md) · [Qwen-VL + Zvec results](reports/ablation/zvec.json) · [Frozen scores](reports/ablation/zvec_scores.json)

Replay from a clean checkout with Python 3.11+ and the standard library. No API key, images or model downloads are required.

```bash
python -m scripts.experiments.retrieval_ablation
python -m unittest discover -s tests -v
```

## Skill Bundle vs Data Bundle

The root integrates the competition code with the original metadata, pilot artifacts and offline experiments. The [runtime release](https://github.com/yikeh-17/EvalAgent/releases/tag/v2026.07.31) supplies images, the Zvec index, full sample values and history profiles for live retrieval.

- Skill bundle: `SKILL.md`, scripts, configs, docs, and API/server helpers.
- Data bundle: `data/raw/`, `data/processed/`, `data/evaluation_value/`, `data/kag/`, `data/vector_db/academic_5_zvec/`.

To run the full pipeline, install the skill bundle and mount or extract the data bundle at the EvalAgent project root.

The recommended demo path now uses:

- dynamic Zvec retrieval from the full Academic-5 index
- full-2500 evaluation value `V_i`
- dynamic relevance `R_i` for the current user requirement
- fused score `F_i` with KAG-enabled weighting (default: `0.65 * R_i + 0.2 * V_i + 0.15 * K_i`)
- diversity reranking
- dataset-specific judging standards
- summary, quality gate, and diagnostic report outputs

Legacy precomputed candidate files are still supported for debugging, but they are not the recommended demo entrypoint.

---

## Recommended Demo Entrypoint

Install the live dependencies in a Python 3.11+ virtual environment with `.venv/bin/python -m pip install -r requirements.txt`. Extract the runtime release at the project root. The following demo calls external model APIs and may incur charges.

```bash
.venv/bin/python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id demo_quantum_latest \
  --requirement "Evaluate quantum experiment plots with a focus on trend analysis, parameter extraction and scientific reasoning. Budget: 20 examples." \
  --benchmark-size 20 \
  --candidate-source zvec \
  --candidate-multiplier 5 \
  --candidate-k-min 50 \
  --value-file data/evaluation_value/full_2500_evaluation_value.jsonl \
  --use-kag-scoring \
  --run-model-evaluation \
  --eval-limit 20 \
  --overwrite
```

For a quick scripted demo:

```bash
bash scripts/pipeline/demo_smoke.sh
```

The smoke script explicitly uses dynamic Zvec retrieval and the full-2500 `V_i` file.

Environment notes:

- Zvec query embedding requires `DASHSCOPE_API_KEY`.
- Model evaluation also requires the API key required by the selected model provider.
- API keys must be exported as environment variables. Do not write them into files.
- For a benchmark-only smoke test, keep `--run-model-evaluation` off.

---

## What The Pipeline Does

The default pipeline is:

1. Parse the natural-language requirement.
2. Build a retrieval query.
3. Retrieve candidates from the full Zvec index.
4. Compute current-run relevance `R_i` from Zvec similarity.
5. Attach full-2500 sample value `V_i`.
6. Fuse `R_i`, `V_i`, and optional KAG memory score `K_i` into `F_i`.
7. Diversity-rerank the candidate pool.
8. Build a custom benchmark of the requested size.
9. Normalize missing benchmark metadata where safe defaults exist.
10. Optionally run target model inference.
11. Build judging input.
12. Run auto judge with dataset-specific evaluation standards.
13. Run LLM Judge for unresolved samples unless skipped.
14. Summarize results and error cases.
15. Build Markdown/JSON diagnostic reports.
16. Write `quality_status.json`.

This means changing `--requirement` changes the retrieval query, Zvec candidates, `R_i`, fused ranking, and final benchmark.
When KAG is enabled, the selected samples are also influenced by historical weakness and error-pattern memory. Add `--weight-policy auto` to choose a preset from the request, or set `general`, `diagnosis` or `exploration` explicitly. These options enable KAG. The [adaptive runner](docs/held_out_discovery.md#run-the-agent) uses separate train-only memory for held-out evaluation.

---

## Output Directory

Each run writes to:

```text
data/evaluation_runs/<run_id>/
```

Important files:

```text
manifest.json
config_snapshot.json
requirement/parsed_requirement.json
requirement/retrieval_query.json
candidates/zvec_candidates_k*.jsonl
candidates/fused_candidates.jsonl
candidates/diversity_reranked.jsonl
benchmark/benchmark_n*.jsonl
benchmark/metadata_audit.json
model_evaluation/<model_key>/predictions/<model_key>_predictions.jsonl
model_evaluation/<model_key>/judging/<model_key>_auto_judged.jsonl
model_evaluation/<model_key>/judging/<model_key>_llm_judged.jsonl
model_evaluation/<model_key>/results/<model_key>_summary.json
model_evaluation/<model_key>/results/<model_key>_error_cases.jsonl
reports/<model_key>_diagnostic_report.md
reports/<model_key>_diagnostic_report.json
quality_status.json
logs/*.log
```

Note: the real prediction outputs are under `model_evaluation/<model_key>/predictions/`, not the top-level `predictions/` directory.

---

## How To Read Results

Start with:

```text
data/evaluation_runs/<run_id>/quality_status.json
```

Then read:

```text
data/evaluation_runs/<run_id>/model_evaluation/<model_key>/results/<model_key>_summary.json
data/evaluation_runs/<run_id>/reports/<model_key>_diagnostic_report.md
```

Important summary fields:

- `overall`: total, valid, correct, incorrect, unresolved, accuracy.
- `review_status`: invalid, pending, unresolved, low-confidence counts.
- `by_dataset`: performance by source dataset.
- `by_task_type`: performance by task.
- `by_ability`: performance by ability dimension.
- `judge_method_distribution`: auto judge and LLM judge method counts.
- `evaluation_standard_distribution`: which dataset-specific standards were used.
- `metric_name_distribution`: which metrics were used.
- `metric_source_distribution`: public/common metric versus custom EvalAgent rubric.

---

## Dataset-Specific Evaluation Standards

Academic-5 currently maps to:

| Dataset | Evaluation Standard | Metric Name | Source |
|---|---|---|---|
| ScienceQA | `scienceqa_multiple_choice_accuracy` | `multiple_choice_exact_match` | public benchmark common metric |
| ChartQA | `chartqa_relaxed_accuracy` | `relaxed_numeric_or_text_accuracy` | public benchmark common metric |
| PlotQA | `plotqa_numeric_or_text_accuracy` | `numeric_tolerance_or_text_match` | public benchmark common metric |
| MathVista | `mathvista_answer_extraction_accuracy` | `answer_extraction_normalized_accuracy` | public benchmark common metric |
| QCalEval | `qcaleval_custom_scientific_rubric` | `custom_scientific_plot_rubric` | custom EvalAgent rubric |

See `docs/evaluation_standards.md` for details.

---

## Legacy And Debug Entrypoints

The following lower-level commands are useful for development, but they are not the recommended demo path because they may bypass dynamic Zvec retrieval, full-2500 `V_i`, or the isolated run directory layout.

Generate a benchmark from an existing reranked file:

```bash
.venv/bin/python scripts/reranking/08_build_custom_benchmark.py \
  --input data/reranking/diversity_reranked.jsonl \
  --output data/benchmark/benchmark_n50.jsonl
```

Run only model evaluation on an existing benchmark:

```bash
.venv/bin/python scripts/benchmark_evaluation/02_run_evaluation_pipeline.py \
  --benchmark data/benchmark/benchmark_n50.jsonl \
  --config configs/model_evaluation/qwen_models.json \
  --common-config configs/model_evaluation/common.json \
  --model-key qwen_vl_plus \
  --overwrite
```

Run only reporting on existing results:

```bash
.venv/bin/python scripts/reporting/02_run_reporting_pipeline.py \
  --summary data/benchmark_evaluation/results/qwen_vl_plus_summary.json \
  --errors data/benchmark_evaluation/results/qwen_vl_plus_error_cases.jsonl \
  --model-key qwen_vl_plus \
  --overwrite
```

---

## Current Limitations

- Small demos such as 5 or 20 samples prove the pipeline works, but they are not stable enough for strong model-performance conclusions.
- Some source metadata can still be missing; the pipeline normalizes common missing fields but cannot infer everything perfectly.
- Full dynamic retrieval depends on Zvec index availability and DashScope embedding API access.
- Model inference and LLM Judge depend on API balance, provider availability, and image path correctness.
- `V_i` is currently based on previously computed multi-model evaluation value; refreshing it for new data remains expensive.
- The skill bundle intentionally excludes the runtime data bundle, so full end-to-end runs require a separate data archive.
- This is a research workflow, not yet a production web platform with queues, user management, or monitoring.

---

## Repository Layout

```text
configs/model_evaluation/      model provider configuration
scripts/experiments/           offline retrieval ablation and optional E5 encoding
scripts/kag/                   build, score and compare historical memory
scripts/api/                   HTTP interface for Dify and Coze
scripts/evalagent/             requirement parsing and query building
scripts/reranking/             Zvec retrieval, R_i/V_i fusion, reranking, benchmark build
scripts/judging/               judging input, auto judge, LLM judge, standards
scripts/benchmark_evaluation/  model-evaluation pipeline and summary
scripts/reporting/             diagnostic report pipeline
scripts/pipeline/              recommended unified EvalAgent entrypoint
docs/                          architecture and evaluation-standard docs
data/evaluation_runs/          isolated pipeline run outputs
```

This repository is intended for academic research and experimental development. Follow the original licenses and usage conditions of the underlying datasets, models, and software.
