# Training Guide

GroundRanker adapts `Qwen/Qwen3-VL-Reranker-2B` with LoRA on the language attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and, by default, on the vision encoder's fused attention projections (`visual.blocks.*.attn.qkv` / `attn.proj`). Vision LoRA uses `learning_rate × vision_lr_ratio` (default `0.1`); pass `--no-vision-lora` to train language LoRA only. The startup log reports how many language and vision modules were targeted.

Install the training extras first:

```bash
python -m pip install -e ".[training]"
```

Training defaults to FlashAttention-2 and automatically falls back to PyTorch SDPA if FlashAttention is unavailable (or pass `--no-flash-attn`). Structured metrics are saved locally to `<output_dir>/training_log.jsonl`.

---

## Two-Stage Curriculum (Paper Setup)

GroundRanker is trained in two stages:

1. **Stage 1 (Pointwise BCE)**: Learn coarse target-containment scoring from independent `(crop, instruction, label)` triples.
2. **Stage 2 (Listwise Softmax CE)**: Resume from Stage 1 and contrast one positive crop against negative crops in the same group (`--listwise --resume-from ...`).

### Data Formats (JSONL)

Relative image paths are resolved relative to the JSONL file's parent directory across all modes.

- **Pointwise (default)**:
  ```json
  {"image_path": "crops/sample_0_r0c0.jpg", "instruction": "Click Submit", "label": 1}
  ```
  (`image` is also accepted as an alias for `image_path`.)

- **Listwise (`--listwise`)**:
  ```json
  {
    "pos_image_path": "crops/sample_0_pos.jpg",
    "neg_image_paths": ["crops/sample_0_n0.jpg", "crops/sample_0_n1.jpg"],
    "instruction": "Click Submit"
  }
  ```
  Optional `neg_instructions` (a list with exactly one entry per `neg_image_paths` item) gives each negative its own instruction; otherwise `instruction` is shared. Records with mismatched lengths or no negatives are rejected at startup.

- **Pairwise BPR (`--pairwise`, optional ablation)**:
  ```json
  {
    "pos_image_path": "crops/sample_0_pos.jpg",
    "neg_image_path": "crops/sample_0_neg.jpg",
    "instruction": "Click Submit"
  }
  ```
  Optional `pos_instruction` / `neg_instruction` fields allow paired samples with distinct instructions. **Icon mode**: give one shared `image_path` plus `pos_instruction` / `neg_instruction` (same image, different instructions); `image_path` is used for whichever side lacks its own `*_image_path`.

Images that fail to load are replaced by a grey placeholder; each process logs the first few failing paths and a running count to stderr, so check the log if you see these warnings.

---

## Running Training

### Stage 1: Pointwise Training (Single GPU)

```bash
rankground train \
  --model-path /path/to/Qwen3-VL-Reranker-2B \
  --train-files /path/to/train_pointwise.jsonl \
  --val-files /path/to/val_pointwise.jsonl \
  --output-dir checkpoints/stage1_pointwise \
  --num-epochs 1 \
  --gpu 0
```

Use `--train-weights` to upsample (`> 1.0`), downsample (`< 1.0`), or drop (`0`) individual `--train-files` when mixing them. Negative weights are rejected.

### Stage 2: Listwise Refinement (Multi-GPU DDP)

Use `torchrun` and omit `--gpu` for distributed training, initializing from the Stage-1 LoRA checkpoint:

```bash
torchrun --nproc_per_node=4 -m rankground train \
  --listwise \
  --model-path /path/to/Qwen3-VL-Reranker-2B \
  --resume-from checkpoints/stage1_pointwise/epoch_1 \
  --train-files /path/to/train_listwise.jsonl \
  --val-files /path/to/val_pointwise.jsonl \
  --output-dir checkpoints/stage2_listwise \
  --num-epochs 1
```

> [!NOTE]
> `--resume-from` loads existing LoRA adapter weights for continued training or Stage 1 → Stage 2 curriculum transfer; it does not restore optimizer or LR-scheduler state. LoRA hyperparameters (rank, alpha, dropout, target modules including vision) come from the adapter's own config, so `--lora-r`, `--lora-alpha`, `--lora-dropout`, and `--[no-]vision-lora` are ignored when resuming; `--vision-lr-ratio` still applies.

### Optional Pairwise Mode

Pass `--pairwise` (mutually exclusive with `--listwise`) to train with BPR loss plus weighted pointwise CE (`--ce-weight`, default `1.0`). You can also mix extra pointwise files via `--pointwise-files` and `--pointwise-weights` (these are ignored, with a warning, outside `--pairwise`).

Consult `rankground train --help` for LoRA hyperparameter options.

### Validation, Early Stopping, and `best/`

- `--val-files`: pointwise validation set; binary accuracy, AUROC, and pairwise accuracy are logged at every epoch end and every `--val-every` optimizer steps (`0` = epoch end only).
- `--sspro-val-jsonl`: optional ScreenSpot-Pro crop-selection validation, run at every epoch end. The file must exist (checked at startup).
- `--early-stopping-patience N`: stop when the moving average (`--early-stopping-window`) of step-level val AUROC fails to improve for `N` consecutive checks. Requires `--val-every > 0` and `--val-files`; NaN AUROC values (a val set lacking positives or negatives) are skipped.

`best/` always tracks one metric, chosen in this order:

| Configuration | `best/` selected by | Evaluated |
| --- | --- | --- |
| `--sspro-val-jsonl` given | SSPRO top-1 | every epoch end (and once when early stopping fires) |
| early stopping on, no SSPRO | smoothed val AUROC | every `--val-every` steps |
| otherwise, `--val-files` given | val AUROC | every epoch end |
| no validation data | not written | — |

Early stopping always decides *when to stop* from smoothed val AUROC, independent of the `best/` metric. When it fires mid-epoch, that partial epoch gets no `epoch_*` checkpoint. The selected metric is printed at startup.

Gradient accumulation: a final, shorter accumulation window in an epoch is averaged over its actual number of micro-batches. `--grad-accum` and `--early-stopping-window` must be at least 1.

---

## Merge Before Inference

`rankground train` saves **LoRA adapter checkpoints** (`epoch_*`, `best/`, `step_*`). Merge the adapter with the base reranker before running vLLM inference:

```bash
rankground merge \
  --base-model /path/to/Qwen3-VL-Reranker-2B \
  --lora-path checkpoints/stage2_listwise/epoch_1 \
  --output-path checkpoints/groundranker-merged
```

The merge runs on CPU and requires `--output-path` to be a new directory. Pass `checkpoints/groundranker-merged` as `--reranker-model` to `rankground infer` or `rankground rank`.
