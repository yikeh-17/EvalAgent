# Held-out error discovery

Can an agent find as many previously hidden errors with 50 questions as a fixed ranking finds with 100?

**The agent fell short in all 20 folds.** It found 28.30 errors in 50 questions on average, or 59.5% of the fixed ranking's mean count of 47.55. Matching that mean in 50 questions would require a 95.1% error rate. In four folds the fixed method found more than 50 errors.

The strongest result at 50 came from the diagnosis preset. It found 5.95 more errors than embedding similarity and 3.55 more than the original weights. Adding feedback to that preset changed the mean by −0.30 errors. The experiment supports using historical weakness estimates for this request. It gives little evidence that updating them after every batch saves questions.

## Findings

Each cell counts errors in the first *k* selected questions, averaged across folds. An error is a valid incorrect judgment for `qwen_vl_plus`. Each selection represents a distinct source group. The last column shows the sample standard deviation of the 20 fold counts at 50. Folds share data across repeats, so this spread is descriptive.

| Method | 20 | 30 | 40 | 50 | 100 | SD at 50 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 7.91 | 11.81 | 15.75 | 19.66 | 39.38 | 1.38 |
| Embedding only | 9.40 | 13.80 | 18.50 | 22.65 | 43.65 | 2.72 |
| Fixed original | 11.10 | 15.35 | 19.90 | 25.05 | 47.55 | 2.70 |
| General | 10.95 | 15.55 | 19.85 | 24.80 | 47.00 | 2.78 |
| Diagnosis | 12.85 | 18.85 | **24.25** | **28.60** | 47.50 | 1.85 |
| Exploration | 11.80 | 16.55 | 21.20 | 26.40 | 47.40 | 2.28 |
| Validation-selected preset | 12.00 | 17.50 | 22.20 | 27.05 | 47.75 | 2.46 |
| Adaptive diagnosis | 12.85 | 18.40 | 23.00 | 28.30 | **48.35** | 1.98 |

Random results average 100 draws per fold, using seeds 0 through 99. A draw samples groups uniformly without replacement and then one item uniformly per group. The average within-fold sample SD was 2.99 errors at 50 and 3.18 at 100.

- **Equal budget.** At 50, adaptive diagnosis beat the original weights in 15 folds, tied in four and lost in one. Against static diagnosis, it won six, tied six and lost eight. Both diagnosis methods started with exactly the same 20 questions.
- **Time to match.** We continued each adaptive run to 100 and compared counts at completed batch boundaries. Three runs first matched or exceeded their fold's fixed-100 count at 90, eleven at 100 and six never did. The policy never saw this threshold. Equal counts can include different failures.
- **Relevance trade-off.** Of 50 questions, embedding similarity averaged 33.35 exact matches to the requested task tags. The original weights averaged 24.55, diagnosis 13.65 and adaptive diagnosis 16.75. For a narrowly scoped evaluation, a task coverage constraint is worth testing before adopting the higher error yield.

## What was hidden

The [historical retrieval ablation](retrieval_ablation.md) measured recovery of known failures from a deduplicated history. Its 41% used per-item memory. This study uses a single archived run from `full_2500_evaluation_value.jsonl` with 202 incorrect target judgments among the same 500 candidates. The two metrics have different labels and selection rules.

1. Freeze the [Zvec scores](../reports/ablation/zvec_scores.json) for one request about quantum experiment plots, trend analysis, parameter extraction and scientific reasoning. The shortlist includes 466 QCalEval, 28 ScienceQA, five MathVista and one ChartQA items.
2. Link items sharing a dataset and original source ID, identical image bytes (SHA-256), or identical normalized question text. Compute connected components so indirect matches stay together. The 500 paths contain 240 distinct images and yield 223 groups. Semantic paraphrases with different images and identifiers can still cross folds.
3. Split groups into two halves using seeds 0 through 9. Pair similarly sized groups, break size ties by seeded hash, and place the larger group in the smaller half. Swap train and test for each seed. Each test fold has 111 or 112 groups and 248 or 252 questions. All methods use the same test pool and at most one question per group.
4. Fit memory exclusively on the training half. Withhold every test item's target and auxiliary judgments, measured evaluation value, and global KAG profiles from scoring. The selector receives similarity and metadata. Source identifiers support grouping and deterministic tie breaking. The existing embedding index can include dataset-authored reasoning context, so this protocol isolates model judgments while retaining the original retrieval representation.
5. Freeze static rankings before scoring. The adaptive evaluator reveals only the target error flags for an already selected batch. It updates session memory, excludes used groups, and reranks after 20, then every 10 questions. It resets memory between folds. The reported benchmark disables early stopping.

This is a retrospective simulation of discovery on one shortlist. It cannot establish generalization across requests, model versions or collections. The repeated splits reuse the same judgments. Rankings intentionally share one group constraint so the weight comparison isolates scoring changes from the older diversity reranker.

## How the weights work

| Policy | Semantic similarity R | Estimated value V | Estimated risk K |
|---|---:|---:|---:|
| `fixed` | 0.65 | 0.20 | 0.15 |
| `general` | 0.60 | 0.30 | 0.10 |
| `diagnosis` | 0.40 | 0.20 | 0.40 |
| `exploration` | 0.45 | 0.45 | 0.10 |

Each score is the weighted sum of the three columns. The held-out runner estimates V and K for the candidate's dataset, task, difficulty, experiment family, task–difficulty pair and individual abilities. It averages the tag estimates.

- **V** estimates training disagreement. For each training question, let *p* be the fraction of four models judged correct. The value is `4 × p × (1 − p)`. The models are Qwen VL Plus, Qwen VL Flash, GLM Vision and Kimi Vision.
- **K** estimates how often the target model fails. Both tag means use eight observations at the corresponding global training mean as a prior. During adaptation, K combines four observations at the fitted tag risk with all revealed outcomes for that tag. These smoothing choices are fixed heuristics.
- **Validation** performs a second grouped split inside the training fold. It selects the preset finding the most validation errors at 50, breaks ties in table order and refits memory on the full training fold. It chose fixed eight times, diagnosis eight, exploration three and general once.
- **Auto** uses simple English and Chinese keyword rules. Exploration takes priority over diagnosis, with general as fallback. The existing `run_evalagent_pipeline.py` also accepts `--weight-policy auto` and the four explicit presets. Its default remains unchanged. With KAG enabled, numeric overrides are normalized and recorded in the run manifest. That production pipeline uses global memory and measured values. Use the separate held-out runner for discovery comparisons.

## Run the agent

Python 3.11+ and the standard library suffice for the published experiment. Choose a new output directory for each agent run. The default replay uses diagnosis weights and the frozen request.

```bash
python -m scripts.experiments.held_out --output /tmp/discovery.json
python -m scripts.pipeline.run_adaptive --seed 0 --fold 0 --budget 50 --first 20 --step 10 \
  --output-dir data/evaluation_runs/discovery_50
python -m unittest discover -s tests -v
```

The first fold finds 13, 6, 6 and 4 new errors across four rounds. Inspect `report.md` for task risks and `trace.json` for each selection, its pre-feedback scores and its judgment. Set `--patience 2` to stop after two consecutive batches with no new errors. Set `--weight-policy validated` to choose a preset using training data before adaptation.

### Optional live evaluation

Live mode can incur API charges. Install the [runtime dependencies and data bundle](../README.md#recommended-demo-entrypoint) and export `DASHSCOPE_API_KEY`. With a new requirement the runner retrieves 500 candidates from Zvec and routes the request to a weight preset. Without a requirement it keeps the frozen shortlist. The explicit budget flag controls the maximum number of target questions.

```bash
python -m scripts.pipeline.run_adaptive --live --budget 50 --weight-policy auto \
  --requirement "Diagnose weaknesses in quantum experiment plot interpretation." \
  --output-dir data/evaluation_runs/live_diagnosis
```

Each locked batch goes through the existing model runner, automatic judge and LLM judge for unresolved predictions. The runner disables prediction caching, keeps round artifacts and stops on incomplete or invalid feedback. Live outcomes can vary. The published results used archived judgments throughout.

## Audit the data

The [results](../reports/discovery/results.json) include input hashes, per-fold metrics, validation decisions, paired comparisons and the first fold's complete rankings and adaptive trace. The [image manifest](../reports/discovery/images.json) and [correctness flags](../reports/discovery/outcomes.json) can be regenerated from the original [release](https://github.com/yikeh-17/EvalAgent/releases/tag/v2026.07.31). The builder verifies the archive hash and reads the required files without extracting them.

```bash
python -m scripts.experiments.discovery_data /path/to/data.tar.gz --output /tmp/discovery_inputs
cmp /tmp/discovery_inputs/images.json reports/discovery/images.json
cmp /tmp/discovery_inputs/outcomes.json reports/discovery/outcomes.json
```
