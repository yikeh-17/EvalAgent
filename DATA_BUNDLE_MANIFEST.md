# EvalAgent Data Bundle Manifest

This skill package intentionally excludes large runtime data, generated runs, caches, logs, images, and API keys.

To run the full EvalAgent pipeline, provide the data bundle separately:

```text
data/raw/
data/processed/ or equivalent unified sample pool
data/zvec/ or equivalent Zvec index files
data/evaluation_value/full_2500_evaluation_value.jsonl
data/kag/
```

Generated outputs should be written outside the skill package, normally under:

```text
data/evaluation_runs/<run_id>/
```
