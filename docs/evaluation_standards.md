# EvalAgent Dataset-Specific Evaluation Standards

## Relationship Between Recommendation and Evaluation

EvalAgent has three related but separate responsibilities:

- The recommendation system selects benchmark samples according to the user requirement.
- Dataset-specific evaluation standards decide whether each model answer is correct.
- The diagnostic report explains model strengths and weaknesses across ability dimensions.

In other words, retrieval and reranking choose what to test, while dataset standards decide how each selected item should be judged. EvalAgent ability dimensions are used for diagnosis and do not replace public benchmark metrics.

## Academic-5 Metric Mapping

| Dataset | Evaluation Standard | Metric Name | Source | Fallback |
|---|---|---|---|---|
| ScienceQA | scienceqa_multiple_choice_accuracy | multiple_choice_exact_match | public_benchmark_common_metric | LLM Judge |
| ChartQA | chartqa_relaxed_accuracy | relaxed_numeric_or_text_accuracy | public_benchmark_common_metric | LLM Judge |
| PlotQA | plotqa_numeric_or_text_accuracy | numeric_tolerance_or_text_match | public_benchmark_common_metric | LLM Judge |
| MathVista | mathvista_answer_extraction_accuracy | answer_extraction_normalized_accuracy | public_benchmark_common_metric | LLM Judge |
| QCalEval | qcaleval_custom_scientific_rubric | custom_scientific_plot_rubric | custom_evalagent_rubric | LLM Judge |

## Judging Principles

Public or common benchmark metrics are used to produce `correct` and `incorrect` labels whenever the answer type can be judged automatically.

EvalAgent ability dimensions such as `trend_analysis`, `data_extraction`, `scientific_reasoning`, and `visual_reasoning` are diagnostic dimensions. They help explain model behavior, but they are not substitutes for dataset metrics.

For datasets without a single public metric that covers the current sample type, EvalAgent uses a custom rubric. QCalEval currently uses a scientific plot rubric focused on trend analysis, parameter extraction, experiment status, fit assessment, and scientific reasoning.

Open-ended, ambiguous, or unresolved cases fall back to LLM Judge. The LLM Judge prompt includes the dataset-specific standard so that the final decision is traceable.

## Output Fields

Judge outputs include these traceability fields:

- `evaluation_standard`
- `metric_name`
- `metric_source`
- `numeric_tolerance`
- `diagnostic_dimensions`

Summary and diagnostic reports aggregate:

- `evaluation_standard_distribution`
- `metric_name_distribution`
- `metric_source_distribution`
