<div align="center">

# RankGround

### Efficient High-Resolution GUI Grounding via Lightweight Reranker-Guided Crop Selection

**ACM Multimedia 2026**

[![Paper](https://img.shields.io/badge/ACM%20MM%202026-Paper-b31b1b.svg)](https://doi.org/10.1145/3767308.3836574)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

Liyang Fan<sup>1,2,3</sup>, Xinping Bi<sup>3</sup>, Yitai Li<sup>3</sup>, Shuaimin Li<sup>3*</sup>, Hui Li<sup>4</sup>, Min Yang<sup>2,3*</sup>

<sup>1</sup>Shenzhen University &nbsp;·&nbsp; <sup>2</sup>Shenzhen University of Advanced Technology &nbsp;·&nbsp; <sup>3</sup>SIAT, Chinese Academy of Sciences &nbsp;·&nbsp; <sup>4</sup>Xiamen University &nbsp;·&nbsp; <sup>*</sup>Corresponding authors

[Overview](#overview) · [Main Results](#main-results) · [Installation](#installation) · [Quick Start](#quick-start) · [CLI Reference](#cli-reference) · [Citation](#citation)

</div>

---

## Overview

High-resolution GUI grounding models face a sharp accuracy–efficiency trade-off: single-pass full-screen inference loses small UI targets during resizing, while multi-crop strategies run an expensive Vision-Language Model (VLM) repeatedly over multiple candidate regions.

**RankGround** decouples region selection from coordinate prediction:

1. **Overlap Tiling**: Partition the screenshot into overlapping candidate crops (default 2×2 grid with 50% overlap → 9 crops, achieving **99.75% Oracle coverage** on ScreenSpot-Pro).
2. **Lightweight Reranking**: Score all candidate crops in a single batched pass (~145 ms) using **GroundRanker** (`Qwen3-VL-Reranker-2B` + LoRA, or zero-shot with the pretrained `Qwen/Qwen3-VL-Reranker-2B`).
3. **Single-Pass Grounding**: Send only the top-1 crop (2× upsampled) to a GUI-specialist VLM (`#VLM = 1`) and map the predicted coordinate back to the original screen coordinates.

<div align="center">
  <img src="docs/assets/rankground-overview.png" alt="RankGround pipeline overview: overlap tiling, crop ranking with GroundRanker, single-pass VLM grounding, and two-stage curriculum training" width="100%" />
</div>

---

## Main Results

### ScreenSpot-Pro (8B and 2B Scales)

RankGround outperforms Direct inference, two-call ZoomIn, and three-call MVP across all six backbone-scale configurations while using only **one grounding VLM call** (`#VLM = 1`).

- **Out-of-distribution generalization**: GroundRanker (trained only on ViSurf) reaches **78.70% Hit@1** and **49.00% Acc** on UI-Vision with `Qwen3-VL-2B` (vs. 18.88% Direct), and outperforms ZoomIn across ScreenSpot-V2 (`95.36%`, +1.18), MMBench-GUI-L2 (`89.84%`, +4.00), OSWorld-G (`78.04%`, +5.49), OSWorld-G-Refined (`84.71%`, +4.12), and VenusBench-GD (`89.62%`, +4.08) with `UI-Venus-1.5-8B`.

---

## Installation

Create a Python 3.10+ environment on a Linux CUDA host and install the extras needed for your workflow:

```bash
python -m venv .venv
source .venv/bin/activate

# Inference (vLLM + Qwen3-VL / MAI-UI / UI-Venus)
python -m pip install -e ".[inference]"

# Training (PEFT + Accelerate)
python -m pip install -e ".[training]"

# Both inference and training
python -m pip install -e ".[all]"
```

> [!NOTE]
> Reranker inference relies on a CUDA-compatible PyTorch + vLLM installation with multimodal `LLM.score` and `Qwen3VLForSequenceClassification` pooling support.

---

## Quick Start

### 1. End-to-End Inference

Run two-stage RankGround inference directly using the pretrained `Qwen/Qwen3-VL-Reranker-2B` (no fine-tuning required) or your merged GroundRanker checkpoint:

```bash
rankground infer \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --reranker-model /path/to/Qwen3-VL-Reranker-2B \
  --vlm-model /path/to/Qwen3-VL-8B-Instruct \
  --vlm-protocol qwen \
  --reranker-gpu 0 --vlm-gpu 0 \
  --reranker-output results/sspro/coverage.json \
  --output results/sspro/grounding.json
```

All model arguments accept either local checkpoint directories or Hugging Face model IDs.

### 2. Stage-1 Crop Ranking & Coverage Evaluation

Evaluate candidate crop strategies (`overlap`, `uniform`, `sliding`, `hierarchical`, `adaptive`) and prompt templates (`gui_exact`, `gui`, `default`) independently of Stage 2:

```bash
rankground rank \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --reranker-model /path/to/Qwen3-VL-Reranker-2B \
  --method overlap --grid 2x2 --template gui_exact \
  --output results/stage1/coverage.json --gpu 0
```

### 3. Train GroundRanker & Merge LoRA Adapter

GroundRanker uses a two-stage LoRA curriculum (Stage 1 Pointwise BCE → Stage 2 Listwise Softmax CE), then merges the adapter into a standalone checkpoint for vLLM:

```bash
# Stage 1: Pointwise binary cross-entropy
rankground train \
  --train-files /path/to/train_pointwise.jsonl \
  --val-files /path/to/val_pointwise.jsonl \
  --output-dir checkpoints/stage1_pointwise \
  --gpu 0

# Stage 2: Listwise contrastive refinement (DDP on 4 GPUs)
torchrun --nproc_per_node=4 -m rankground train \
  --listwise \
  --resume-from checkpoints/stage1_pointwise/epoch_1 \
  --train-files /path/to/train_listwise.jsonl \
  --val-files /path/to/val_pointwise.jsonl \
  --output-dir checkpoints/stage2_listwise

# Merge LoRA adapter into a standalone checkpoint
rankground merge \
  --base-model /path/to/Qwen3-VL-Reranker-2B \
  --lora-path checkpoints/stage2_listwise/epoch_1 \
  --output-path checkpoints/groundranker-merged
```

### 4. Run Ablation Suites

Preview or run controlled comparisons with isolated output directories:

```bash
rankground ablate \
  --variants baseline direct uniform no-upsample \
  --output-dir results/ablation-01 --dry-run -- \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --reranker-model /path/to/Qwen3-VL-Reranker-2B \
  --vlm-model /path/to/Qwen3-VL-8B-Instruct \
  --vlm-protocol qwen --reranker-gpu 0 --vlm-gpu 0
```

---

## CLI Reference

| Command | Description |
| --- | --- |
| `rankground infer` | Two-stage grounding pipeline (`--stage all`), Stage 2 reuse (`vlm`), or full-image baseline (`direct`) |
| `rankground rank` | Stage-1 crop generation, reranker scoring, coverage metrics, and annotated full-image ablations |
| `rankground train` | Pointwise, listwise, and optional pairwise LoRA fine-tuning (single-GPU or `torchrun` DDP) |
| `rankground merge` | Merge a trained LoRA adapter into a standalone vLLM-compatible checkpoint |
| `rankground ablate` | Launch named end-to-end ablation sweeps with isolated output paths |

You can invoke every subcommand via either `rankground <command>` or `python -m rankground <command>`. Both `--hyphen-flags` and `--underscore_flags` are supported across all subcommands. Append `--help` to any command for full option details.

### Supported Datasets & Protocols

- **Datasets (`--dataset`)**: `sspro` (ScreenSpot-Pro), `ssprov2` (ScreenSpot-v2 parquet), `uivision` (UI-Vision), `htmlground` (ScreenSpot-style HTMLGround JSON)
- **Grounding Backbones (`--vlm-protocol`)**:
  - `qwen`: `Qwen/Qwen3-VL-8B-Instruct`
  - `mai`: `Tongyi-MAI/MAI-UI-8B`
  - `ui_venus`: `inclusionAI/UI-Venus-1.5-8B`

---

## Project Structure

```text
rankground/
├── __init__.py          # Package version
├── __main__.py          # Unified CLI entrypoint (lazy runtime imports)
├── arguments.py         # Dual hyphen/underscore CLI flag support
├── paths.py             # Packaged prompt resource directory
├── inference/
│   ├── pipeline.py      # Two-stage inference & benchmark evaluation
│   ├── reranker.py      # vLLM reranker scoring & crop strategies
│   ├── crops.py         # Overlap, uniform, and sliding-window tiling
│   └── coverage.py      # Oracle & Hit@k coverage metrics
├── training/
│   ├── options.py       # Training CLI arguments (torch-free)
│   ├── data.py          # Pointwise, pairwise, and listwise datasets/collators
│   ├── trainer.py       # Two-stage LoRA training & DDP loop
│   └── merge.py         # LoRA adapter merging
├── experiments/
│   ├── sweep.py         # Controlled ablation suite runner
│   └── annotated.py     # Highlighted/masked full-image ablations
└── prompts/             # Reranker Jinja chat templates
docs/
├── inference.md         # Detailed inference & reuse guide
├── training.md          # Data schemas, DDP training & merging
└── ablations.md         # Crop strategies & ablation recipes
tests/                   # CPU unit & CLI regression tests
```

### Running CPU Tests

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m ruff check .
```

---

## Documentation

- [Inference Guide](docs/inference.md) — dataset paths, backbone protocols, Stage-2 reuse, and prompt templates
- [Training Guide](docs/training.md) — JSONL schemas, pointwise-to-listwise curriculum, DDP, and adapter merging
- [Ablations Guide](docs/ablations.md) — ablation suites, crop-partitioning strategies, and annotated-image experiments

---

## Acknowledgements

RankGround builds upon and evaluates with the following open-source models, benchmarks, and frameworks:

- **Models**: [Qwen3-VL-Reranker](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), [MAI-UI](https://huggingface.co/Tongyi-MAI/MAI-UI-8B), [UI-Venus-1.5](https://huggingface.co/inclusionAI/UI-Venus-1.5-8B)
- **Benchmarks**: [ScreenSpot-Pro](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding), [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) ([parquet adaptation](https://huggingface.co/datasets/HongxinLi/ScreenSpot_v2)), [UI-Vision](https://github.com/uivision/UI-Vision)
- **Frameworks**: [vLLM](https://github.com/vllm-project/vllm), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [Accelerate](https://github.com/huggingface/accelerate)

---

## Citation

If you find RankGround useful in your research, please cite our ACM Multimedia 2026 paper (also available in [CITATION.bib](CITATION.bib) and [CITATION.cff](CITATION.cff)):

```bibtex
@inproceedings{10.1145/3767308.3836574,
  author    = {Fan, Liyang and Bi, Xinping and Li, Yitai and Li, Shuaimin and Li, Hui and Yang, Min},
  title     = {RankGround: Efficient High-Resolution GUI Grounding via Lightweight Reranker-Guided Crop Selection},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  pages     = {1753--1762},
  numpages  = {10},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  isbn      = {9798400722134},
  doi       = {10.1145/3767308.3836574},
  url       = {https://doi.org/10.1145/3767308.3836574},
  location  = {Rio de Janeiro, Brazil},
  series    = {MM '26}
}
```

## License

This repository is released under the [Apache License 2.0](LICENSE).
