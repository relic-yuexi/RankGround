# Inference Guide

RankGround separates GUI grounding into two stages:

1. **Stage 1 (Crop Ranking)**: Partition each screenshot into candidate crops and score them with the multimodal reranker (`rankground rank`).
2. **Stage 2 (Coordinate Grounding)**: Pass the top-1 crop (upsampled by default) to a GUI-specialist VLM and map the predicted coordinate back to the original screenshot (`rankground infer`).

You can run with either the pretrained `Qwen/Qwen3-VL-Reranker-2B` zero-shot or a LoRA-merged **GroundRanker** checkpoint. Note that vLLM requires a **merged standalone checkpoint**, not an unmerged LoRA adapter directory (see [Training Guide](training.md#merge-before-inference)).

---

## Supported Datasets

| `--dataset` | Benchmark | Required path flags |
| --- | --- | --- |
| `sspro` | ScreenSpot-Pro | `--annotation-dir`, `--image-dir` |
| `ssprov2` | ScreenSpot-v2 (parquet) | `--data-dir` (optional `--img-cache-dir`) |
| `uivision` | UI-Vision | `--annotation-dir` (`.../annotations/element_grounding`), `--image-dir` |
| `htmlground` | HTMLGround (ScreenSpot format) | `--annotation-dir`, `--image-dir` |

Use `--task` (for `sspro`) or `--subtask` (for `uivision`) to evaluate specific subsets instead of `all`.

---

## Grounding Backbones & Protocols

Match `--vlm-protocol` to the target VLM architecture so prompts and coordinate parsers align:

| `--vlm-protocol` | Default Hugging Face model ID | Coordinate convention |
| --- | --- | --- |
| `qwen` | `Qwen/Qwen3-VL-8B-Instruct` | `(x, y)` normalized to `[0, 1000]` |
| `mai` | `Tongyi-MAI/MAI-UI-8B` | `<grounding_think>` + JSON `[x, y]` in `[0, 999]` |
| `ui_venus` | `inclusionAI/UI-Venus-1.5-8B` | `[x, y]` normalized to `[0, 1000]` |
| `generic` | *(must pass `--vlm-model`)* | Model-agnostic PIL input (no `qwen_vl_utils`); parses `(x, y)` / `[x, y]` in `[0, 1000]` or `[0, 1]` |

Supply local directories to `--reranker-model` and `--vlm-model` to reuse cached weights offline.

To plug in a custom grounding VLM without editing `pipeline.py`, subclass `rankground.inference.protocols.GroundingProtocol` (implementing `build_messages` and `parse_output`, and optionally overriding `engine_kwargs` / `extract_images`) and either register it via `register_protocol(...)` or pass `--vlm-protocol my_package.my_module:MyProtocol` on the CLI.

---

## Execution Modes

### Full Two-Stage Pipeline (`--stage all`, default)

```bash
rankground infer \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --reranker-model /path/to/groundranker-merged \
  --vlm-model /path/to/Qwen3-VL-8B-Instruct \
  --vlm-protocol qwen \
  --reranker-gpu 0 --vlm-gpu 0 \
  --reranker-output results/sspro/coverage.json \
  --output results/sspro/grounding.json
```

### Stage 1 Only (Crop Scoring & Coverage)

Run Stage 1 independently to measure `Oracle` coverage and `Hit@k` across crop strategies or templates:

```bash
rankground rank \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --reranker-model /path/to/Qwen3-VL-Reranker-2B \
  --method overlap --grid 2x2 --template gui_exact \
  --output results/stage1/coverage.json --gpu 0
```

For ScreenSpot-Pro `overlap 2x2`, Stage 1 writes:

```text
results/stage1/
├── coverage.json                        # Coverage summary & per-sample details
├── coverage_overlap_2x2_reranker.json   # Raw reranker score dictionary
└── coverage_overlap_2x2_prepared.json   # Generated crop paths & bounding boxes
```

#### Prompt Templates (`--template` / `--reranker-template`)

| Shorthand | Template file | Description |
| --- | --- | --- |
| `gui_exact` | `rankground/prompts/qwen3_vl_reranker_gui_exact.jinja` | Default GUI containment prompt |
| `gui` | `rankground/prompts/qwen3_vl_reranker_gui.jinja` | GUI containment prompt with newline before `<Query>` |
| `default` | `rankground/prompts/qwen3_vl_reranker.jinja` | Generic Qwen3-VL-Reranker prompt |

You may also pass any custom `.jinja` file path directly.

### Stage 2 Only (Reuse Saved Crops & Scores)

When testing multiple grounding VLMs or upsampling settings against the same Stage-1 ranking, reuse `--reranker-json` and `--prepared-json`:

```bash
rankground infer \
  --stage vlm \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --reranker-json results/stage1/coverage_overlap_2x2_reranker.json \
  --prepared-json results/stage1/coverage_overlap_2x2_prepared.json \
  --vlm-model /path/to/UI-Venus-1.5-8B \
  --vlm-protocol ui_venus \
  --output results/sspro/uivenus_grounding.json
```

### Full-Image Baseline (`--stage direct`)

Pass `--stage direct` to evaluate the VLM directly on the uncropped full screenshot without reranker crop selection.

---

## Output Organization & Reuse Tips

- **Use distinct output paths per configuration**: `rankground infer` automatically reuses existing `--reranker-json` and `--prepared-json` files unless `--force-reranker` is passed. Always give each dataset, reranker checkpoint, grid, and template combination its own output path (or use `rankground ablate` to isolate paths automatically).
- **Keep temporary crops while reusing Stage 1**: Generated crops are stored in a temporary directory referenced by absolute paths in `*_prepared.json`. If temporary crops are cleaned up, `rankground infer --stage vlm` falls back to re-cropping from the original image, or you can re-run Stage 1 with a fresh output path.
- **Check logs and sample counts**: Output JSON reports include `loaded_samples`, `prepared_samples`, `skipped_samples`, and wall-clock/inference throughput metrics under `"runtime"`.
