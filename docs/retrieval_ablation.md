# EvalAgent 检索消融实验

在同样的 100 道题预算下，向量相似度衡量题目和需求有多接近。EvalAgent 还考虑目标模型过去错过哪些题、不同模型在哪些题上意见不一致，以及已选题目的覆盖情况。这些信号能否带来更多历史错题，取决于候选池和检索方式。

Historical-Error Hit Rate@100 等于入选的 100 个不同样本 ID 中，历史画像的 `known_error_models` 包含 `qwen_vl_plus` 的数量除以 100。任务和能力匹配分别统计命中至少一个目标标签的题数。

## 主实验 · 按比赛配置复测

**完整方案在 Top-100 中找回 41 道已知错题，纯向量检索找回 24 道。** 本次重新生成查询向量和候选列表，结果与[比赛记录](evalagent_kag_full_effect_validation.md)中的 41.0% 一致。历史记录里的 28.0% 对应关闭 KAG 的融合重排方案。

查询为「我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算100条。」使用原需求解析器和查询构造器，调用一次 `qwen3-vl-embedding` 生成 1,024 维查询向量。Zvec 0.9.0 从 [v2026.07.31](https://github.com/yikeh-17/EvalAgent/releases/tag/v2026.07.31) 发布的 2,500 条图文索引中召回 500 条。所有方法从同一份[候选分数](../reports/ablation/zvec_scores.json)中选 100 条。随机组衡量的是召回池内的随机选择。

| 选题方法 | Historical-Error Hit Rate@100 | 匹配目标任务 | 匹配目标能力 |
|---|---:|---:|---:|
| Random Sampling，100 个种子 | 33.02% ± 3.81% | — | — |
| Embedding Similarity-only | 24.0% | 60 | 91 |
| 仅语义分数 + 去重和多样性重排 | 24.0% | 59 | 89 |
| 语义 + 评测价值 + 重排，关闭 KAG | 28.0% | 58 | 94 |
| Full EvalAgent | **41.0%** | 55 | 93 |

候选中有 167 道历史错题，占 33.4%。纯向量组的 100 道题全部来自 QCalEval。完整方案选出 95 道 QCalEval，命中其中 38 道历史错题，另外 3 道历史错题来自 ScienceQA。相对纯向量，完整方案多命中 17 道历史错题，目标任务精确匹配减少 5 道，目标能力匹配增加 2 道。

与关闭 KAG 相比，完整方案保留 87 道题，换入的 13 道全部是历史错题，换出的 13 道都曾答对。比赛原脚本单独运行后，两组的 100 个 ID 及排序均与重放一致。[逐项结果和随机种子](../reports/ablation/zvec.json)可供核对。两组语义权重也有变化，不能把全部增量归因于单个记忆特征。

本次复核的是历史错题找回率。排序使用了同一份历史信息，无法从这项实验推断模型遇到新题时会错多少。未重新运行目标模型和裁判。原运行目录未随数据包发布，无法确认每道题都与当时相同。

## 补充实验 · 候选池与向量模型的影响

下表两列与主实验使用同一份 [v2026.07.31](https://github.com/yikeh-17/EvalAgent/releases/tag/v2026.07.31) 历史快照，每列内部固定候选池、查询、向量分数、目标模型和预算。两列的向量模型、查询和数据规模不同，只在列内比较。

| 选择方法 | Academic-5 全量 2,500 条 · E5 文本向量 | Pilot 250 条 · Qwen3-VL 图文向量 |
|---|---:|---:|
| Random Sampling | 35.35% ± 4.43% | 36.38% ± 3.71% |
| Embedding Similarity-only | 31.0% | 39.0% |
| 仅语义分数 + 去重和多样性重排 | 31.0% | 28.0% |
| 语义 + 评测价值 + 重排，关闭 KAG | 43.0% | 35.0% |
| Full EvalAgent | **55.0%** | 38.0% |

- **全量实验**中，完整方案比纯向量多命中 24 道历史错题。与关闭 KAG 相比，完整方案保留 86 道题，换入 14 道，其中 13 道是历史错题，换出的 14 道只有 1 道是历史错题。净增 12 道。两个配置的语义权重也有变化。
- **需求匹配的代价**是全量 Top-100 中命中至少一个目标能力标签的样本从 67 降到 61，匹配目标任务的样本从 29 增到 31。量子实验数据集 QCalEval 的历史错题从 28 道变为 27 道。总体增量来自其他数据集，不能据此声称量子任务诊断能力提高了 24 个百分点。
- **Pilot 反例**中，纯向量多命中 1 道，但 100 道题只有 84 种规范化题干。17 道 PlotQA 使用相同题干、不同图片，全部属于历史错题。完整方案保留 1 道，覆盖 100 种题干。给语义基线加上相同的重排后，完整方案多命中 10 道。相同题干并不代表图片相同。
- **解释范围**限于找回已知错题。KAG 可以直接读取目标模型的历史错误，评测价值也包含该模型的历史结果。这里没有重新运行模型或评估未见题泛化。100 个随机种子只反映抽样波动，无法估计跨查询的稳定性。

## 实验设置

全量文本实验沿用比赛需求「我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算100条。」用原解析器生成查询，以 [multilingual-e5-small](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78) 编码查询和各题的 `text_for_embedding`。查询和题目分别带 `query: ` 和 `passage: ` 前缀，最多 512 tokens，掩码平均池化后 L2 归一化，取余弦相似度。五个数据集各 500 条，全池 892 道历史错题。

Pilot 直接读取仓库保存的 250 条 `qwen3-vl-embedding` 余弦分数。原查询关注趋势分析、参数提取和实验状态判断，文本内写有 50 条预算。保留原文本以匹配缓存，选题时统一指定 100 条。每个数据集各 50 条，全池 91 道历史错题。

1. 随机组按 sample_id 排序，用 Python random.Random 分别以 0 至 99 为种子无放回抽样。展示均值 ± 样本标准差，分母为 99。
2. 纯向量组按 R_i 降序，平分按 sample_id 升序。此组和随机组均保留不同图片的相同题干。
3. 语义重排对照将 R_i 直接交给比赛版贪心重排器。后两组使用相同的题干去重和覆盖奖励，均采用 ranked 模式。
4. 关闭 KAG 时使用 0.80 R_i + 0.20 V_i。V_i = 4p(1−p)，p 为四个模型的通过率。
5. 完整方案使用比赛权重 0.65 R_i + 0.20 V_i + 0.15 K_i。K_i 融合历史价值、模型弱点、判题可靠性、需求匹配及元数据完整性。所有结果均使用比赛默认权重。

## 离线复现

在仓库根目录用 Python 3.11+ 执行。重放只依赖标准库。

```bash
python -m scripts.experiments.retrieval_ablation
python -m scripts.experiments.retrieval_ablation --scores reports/ablation/e5_scores.json
python -m scripts.experiments.retrieval_ablation --pilot
python -m unittest discover -s tests -v
```

[全量结果](../reports/ablation/full.json)和 [Pilot 结果](../reports/ablation/pilot.json)记录各方法的样本 ID、数据集分布、随机种子、逐次命中数及输入校验值。用 `--output path.json` 保存新结果。运行时拒绝重复 ID、缺失历史、混用查询或向量模型、预算不足和无法选满的情况。

### 从发布包重建历史快照

下载 [数据包](https://github.com/yikeh-17/EvalAgent/releases/download/v2026.07.31/evalagent_data_bundle_2026-07-31.tar.gz)，SHA-256 为 `2c8432d5c7a2d1644f7e7c117ca793fb763a86800a2c9a7797b053dd072ef290`。解压后用 `--release-data /path/to/data --history /tmp/history.json` 重建[数值快照](../reports/ablation/history.json)。历史标签按 KAG 的去重记录取值，V_i 来自 full_2500 评测价值文件。两者通过样本 ID 对齐。判题历史会随运行更新，复现时请保留发布时快照。

### 重新编码全量文本

从上面的模型版本下载 tokenizer.json 和 onnx/model.onnx 到同一目录。模型和语料校验值在[分数文件](../reports/ablation/e5_scores.json)中。不同硬件可能有微小浮点误差。

```bash
python -m pip install numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.21.4
python -m scripts.experiments.embed_e5 --model-dir /path/to/model --output /tmp/e5.json
python -m scripts.experiments.retrieval_ablation --scores /tmp/e5.json
```

### 用原版 Qwen3-VL 和 Zvec 复核比赛配置

准备好发布包、依赖和 DASHSCOPE_API_KEY 后，执行一次查询向量请求并冻结召回的 500 条候选。已有运行目录可直接执行第二条命令。随机组也在同一份 500 条候选内抽取，结果与全库随机抽样分别报告。此流程不调用目标模型或裁判。

```bash
python scripts/pipeline/run_evalagent_pipeline.py \
  --run-id quantum_ablation --benchmark-size 100 --candidate-k 500 \
  --requirement "我想评测量子实验图理解，重点关注趋势分析、参数提取和科学推理，预算100条。" \
  --candidate-source zvec --benchmark-selection-mode ranked --use-kag-scoring
python -m scripts.experiments.retrieval_ablation \
  --zvec-run data/evaluation_runs/quantum_ablation --output /tmp/zvec_rerun.json
```
