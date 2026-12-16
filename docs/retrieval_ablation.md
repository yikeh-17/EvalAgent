# EvalAgent retrieval ablation study

**EvalAgent recovered 41 known errors in 100 selections, compared with 24 for embedding similarity alone.** The full method found 17 more historical errors while matching five fewer task tags. This result measures how well the system finds previously observed failures on one query. The [held-out discovery study](held_out_discovery.md) separately measures how many previously hidden errors the agent finds.

[Selected IDs and random seeds](../reports/ablation/zvec.json) · [Frozen candidate scores](../reports/ablation/zvec_scores.json) · [Replay instructions](#reproduce-the-results-offline)

## Main experiment

We repeated the competition experiment using the original request. Its English translation is “Evaluate the interpretation of quantum experiment plots, focusing on trend analysis, parameter extraction and scientific reasoning. Budget 100 examples.”

The original parser and query builder generated the retrieval text. One call to `qwen3-vl-embedding` produced a 1,024-dimensional query vector. Zvec 0.9.0 retrieved 500 candidates from the 2,500 multimodal examples in the [Academic-5 release](https://github.com/yikeh-17/EvalAgent/releases/tag/v2026.07.31). Every method selected 100 distinct sample IDs from those same 500 candidates for the same target model, `qwen_vl_plus`.

**Historical-Error Hit Rate@100** is the fraction of the 100 selected IDs whose historical profile lists `qwen_vl_plus` in `known_error_models`. A task or ability match means that the item has at least one of the requested tags in that category.

| Selection method | Historical-Error Hit Rate@100 | Task matches | Ability matches |
|---|---:|---:|---:|
| Random sampling, 100 seeds | 33.02% ± 3.81% | — | — |
| Embedding similarity only | 24.0% | 60 | 91 |
| Embedding + diversity reranking | 24.0% | 59 | 89 |
| Relevance + evaluation value + reranking, KAG disabled | 28.0% | 58 | 94 |
| Full EvalAgent with historical memory | **41.0%** | 55 | 93 |

The shortlist contained 167 historical errors out of 500 candidates (33.4%). The random baseline samples from this shortlist. Its uncertainty is the sample standard deviation across seeds. The study did not aggregate task and ability matches for random draws.

### Which examples changed?

- **Compared with similarity alone**, EvalAgent increased historical error hits by 17 percentage points. Similarity alone selected 100 QCalEval examples. EvalAgent selected 95 from QCalEval, including 38 known errors. Its other three known errors came from ScienceQA. Task matches fell from 60 to 55 and ability matches rose from 91 to 93.
- **Compared with the KAG-disabled method**, the full method kept 87 items. All 13 additions were historical errors. All 13 displaced items had previously received correct answers. Enabling memory also changes the weight on semantic relevance, so this comparison measures the combined effect of those changes.

The result matches the [historical competition report](evalagent_kag_full_effect_validation.md). Its 28% baseline already included evaluation value and reranking. Running the original scoring and reranking scripts independently on the new candidates reproduced both ordered lists of 100 IDs. The release omitted the original run directories, so we cannot verify whether every ID matches the July run.

### Interpretation

The memory score can use a target model's past errors directly. The evaluation value also incorporates that model's past performance. This makes the metric useful for building regression tests. To evaluate discovery of previously unseen failures, withhold the target outcomes from every ranking feature before selection. This replay did not call the target model or the judge. The 100 random seeds quantify sampling variation within this query only.

## Supplementary experiments

Both experiments use the same historical snapshot as the main study. Within each column, the candidate pool, query, embedding scores, target model and selection budget stay fixed. Compare methods within a column because the query, encoder and pool differ across columns.

| Selection method | Academic-5, 2,500 E5 text embeddings | Pilot, 250 Qwen3-VL multimodal embeddings |
|---|---:|---:|
| Random sampling | 35.35% ± 4.43% | 36.38% ± 3.71% |
| Embedding similarity only | 31.0% | **39.0%** |
| Embedding + diversity reranking | 31.0% | 28.0% |
| Relevance + evaluation value + reranking, KAG disabled | 43.0% | 35.0% |
| Full EvalAgent | **55.0%** | 38.0% |

### Full text pool

The [full-pool run](../reports/ablation/full.json) used the competition request and all 500 items from each of five datasets. The pool contained 892 historical errors. The [multilingual E5 encoder](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78) encoded the query and each item's `text_for_embedding` with the respective prefixes `query: ` and `passage: `. Encoding used a 512-token limit, masked mean pooling, L2 normalization and cosine similarity.

EvalAgent recovered 24 more errors than similarity alone. Task matches rose from 29 to 31 and ability matches fell from 67 to 61. QCalEval error hits fell from 28 to 27, so other datasets accounted for the overall gain. Relative to the KAG-disabled configuration, EvalAgent kept 86 examples, gained 13 known errors and dropped one.

### Multimodal pilot

The [pilot run](../reports/ablation/pilot.json) reused 250 cached Qwen3-VL cosine scores, 50 per dataset, with 91 known errors. The original request targeted trend analysis, parameter extraction and experiment status. It specified 50 examples. We preserved that wording to match the cached scores and set the selection budget to 100 for every method.

Similarity alone recovered one more known error than EvalAgent. Its 100 selections contained 84 distinct normalized question texts. Seventeen PlotQA items shared a prompt across different images, and all 17 were known errors. EvalAgent retained one of them and covered 100 distinct prompts. With identical diversity reranking, EvalAgent recovered ten more errors than the semantic baseline. Repeated prompts can still refer to different visual evidence.

## Selection rules

1. **Random sampling** sorts the pool by sample ID and draws without replacement using Python's `random.Random` with seeds 0 through 99. We report the mean and sample standard deviation across the 100 draws.
2. **Embedding similarity only** sorts by decreasing semantic relevance `R_i` and breaks ties by ascending sample ID. Both this method and random sampling allow repeated question text across distinct sample IDs.
3. **Embedding + diversity reranking** passes `R_i` directly to the greedy reranker. This and the following two methods use the same prompt deduplication and coverage bonuses in ranked mode.
4. **KAG disabled** uses `0.80 R_i + 0.20 V_i`. The evaluation value `V_i = 4p(1 − p)` is highest when half of the four models answer correctly.
5. **Full EvalAgent** uses the competition weights `0.65 R_i + 0.20 V_i + 0.15 K_i`. The [memory score](evalagent_kag_system_usage.md) combines historical value, model weaknesses, judge reliability, requirement matching and metadata quality.

## Reproduce the results offline

Run these commands from the repository root with Python 3.11 or later. Replay uses only the standard library and requires no API key. The first command reproduces the main experiment.

```bash
python -m scripts.experiments.retrieval_ablation
python -m scripts.experiments.retrieval_ablation --scores reports/ablation/e5_scores.json
python -m scripts.experiments.retrieval_ablation --pilot
python -m unittest discover -s tests -v
```

Use `--output path.json` to save selected IDs, dataset distributions, seeds, hit counts and input checksums. Replay rejects duplicate IDs, missing history, mixed queries or encoders, invalid budgets and incomplete selections.

### Rebuild the historical snapshot

Download the [runtime archive](https://github.com/yikeh-17/EvalAgent/releases/download/v2026.07.31/evalagent_data_bundle_2026-07-31.tar.gz). Its SHA-256 digest is `2c8432d5c7a2d1644f7e7c117ca793fb763a86800a2c9a7797b053dd072ef290`.

After extraction, append `--release-data /path/to/data --history /tmp/history.json` to a replay command. The builder joins deduplicated KAG judgments to the full 2,500-item evaluation values by sample ID. Keep a copy of the [frozen history](../reports/ablation/history.json) because later evaluations can change the profiles.

### Recompute E5 text scores

Download `tokenizer.json` and `onnx/model.onnx` from the pinned encoder revision above. Place both files in the same directory. The [score file](../reports/ablation/e5_scores.json) includes checksums for the corpus and model. Different hardware can produce small floating-point differences.

```bash
python -m pip install numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.21.4
python -m scripts.experiments.embed_e5 --model-dir /path/to/model --output /tmp/e5.json
python -m scripts.experiments.retrieval_ablation --scores /tmp/e5.json
```

### Retrieve fresh candidates with Qwen3-VL and Zvec

Install the live dependencies, extract the runtime release at the repository root and set `DASHSCOPE_API_KEY`. The command reads the exact original request from the frozen data. Translating the input would change the query embedding. The pipeline requests an embedding and saves the 500 candidates without running inference or judging. If you already have the run directory, skip directly to the replay command.

```bash
requirement=$(python -c 'import json; print(json.load(open("reports/ablation/zvec_scores.json"))["query_profile"]["model_description"])')
python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id quantum_ablation --benchmark-size 100 --candidate-k 500 \
  --requirement "$requirement" \
  --candidate-source zvec --benchmark-selection-mode ranked --use-kag-scoring
python -m scripts.experiments.retrieval_ablation \
  --zvec-run data/evaluation_runs/quantum_ablation --output /tmp/zvec_rerun.json
```
