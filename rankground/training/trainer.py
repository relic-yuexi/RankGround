"""
LoRA fine-tuning for GroundRanker (Qwen3-VL-Reranker).

Training objectives
-------------------
1. Pointwise BCE (default, Stage 1):
   Each sample is an independent (instruction, image, label) triple with
   label in {0, 1}. Loss is cross-entropy over [no_logit, yes_logit] at the
   last token position (after </think>\n\n).

2. Listwise Softmax CE (--listwise, Stage 2):
   Each sample is a group of 1 positive and N negative crops; optimizes the
   contrastive score margin (yes - no) across the candidate set.

3. Pairwise BPR (--pairwise, optional):
   Optimizes pairwise BPR margin plus optional pointwise CE (--ce-weight).

Data format (JSONL, one sample per line)
-----------------------------------------
  Pointwise: {"image_path": "crop.png", "instruction": "Click the button", "label": 1}
  Pairwise:  {"pos_image_path": "pos.png", "neg_image_path": "neg.png", "instruction": "..."}
  Listwise:  {"pos_image_path": "pos.png", "neg_image_paths": ["n1.png", ...], "instruction": "..."}

  Relative image paths are resolved relative to the JSONL file's directory.
  The field "image" is also accepted as an alias for "image_path" in pointwise mode.

LoRA targets: language attention projections q_proj, k_proj, v_proj, o_proj.
With vision LoRA (enabled by default, --no-vision-lora to disable) the fused
vision-attention projections visual.blocks.*.attn.qkv / attn.proj are also
targeted and trained with a separate (lower) learning rate.
--resume-from reuses the adapter's own LoRA config (r, alpha, targets).

Checkpoint selection (best/)
----------------------------
  * --sspro-val-jsonl given: best/ = highest ScreenSpot-Pro top-1 at epoch ends.
  * else, early stopping on: best/ = highest smoothed val AUROC at step checks.
  * else: best/ = highest val AUROC at epoch ends (requires --val-files).
Early stopping (--early-stopping-patience, needs --val-every > 0) always tracks
smoothed val AUROC to decide when to stop.

Usage
-----
  # Stage 1: Pointwise BCE on single GPU
  rankground train \
      --train-files /path/train_pointwise.jsonl \
      --val-files /path/val_pointwise.jsonl \
      --output-dir checkpoints/stage1_pointwise \
      --gpu 0

  # Stage 2: Listwise refinement with DDP, resuming from Stage 1 adapter
  torchrun --nproc_per_node=4 -m rankground train \
      --listwise \
      --resume-from checkpoints/stage1_pointwise/epoch_1 \
      --train-files /path/train_listwise.jsonl \
      --val-files /path/val_pointwise.jsonl \
      --output-dir checkpoints/stage2_listwise
"""

from .data import SYSTEM_MSG, INSTRUCT_STR, THINK_SUFFIX
from .data import (
    load_image_or_placeholder,
    load_jsonl,
    load_pairwise_jsonl,
    weighted_mix,
    PointwiseDataset,
    PairwiseDataset,
    PointwiseCollator,
    PairwiseCollator,
    ListwiseDataset,
    ListwiseCollator,
)
from .options import build_parser, validate_args

import argparse
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from contextlib import nullcontext
from typing import Any, Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from tqdm import tqdm


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_distributed(args: argparse.Namespace) -> torch.device:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    if distributed:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        if not dist.is_initialized():
            import datetime

            dist.init_process_group(
                backend="nccl",
                timeout=datetime.timedelta(hours=2),
            )
    else:
        device = torch.device(
            f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
        )

    args.local_rank = local_rank
    args.rank = rank
    args.world_size = world_size
    args.distributed = distributed
    args.is_main = rank == 0
    return device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier(args: argparse.Namespace) -> None:
    if getattr(args, "distributed", False):
        dist.barrier()


def cpu_barrier(args: argparse.Namespace) -> None:
    """Fallback to regular barrier (cpu_barrier with device_ids=[] unsupported on NCCL)."""
    barrier(args)


def log(args: argparse.Namespace, msg: str) -> None:
    if getattr(args, "is_main", True):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def log_event(args: argparse.Namespace, event: str, **kwargs) -> None:
    """Write a structured JSON log line to output_dir/training_log.jsonl."""
    if not getattr(args, "is_main", True):
        return
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "event": event,
        **kwargs,
    }
    log_path = os.path.join(args.output_dir, "training_log.jsonl")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def all_reduce_sum(
    value: float, device: torch.device, args: argparse.Namespace
) -> float:
    t = torch.tensor(float(value), device=device)
    if getattr(args, "distributed", False):
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DDP) else model


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def compute_listwise_loss(
    binary_logits: torch.Tensor,
    group_sizes: List[int],
    device: torch.device,
) -> Tuple[torch.Tensor, int]:
    """Listwise softmax CE: for each group, pos should have highest score.

    binary_logits: (sum(group_sizes), 2)
    group_sizes: [1+N1, 1+N2, ...] where first element in each group is pos.
    Returns (loss, n_correct) where n_correct counts groups whose positive has
    the highest score (ties count as correct).
    """
    scores = binary_logits[:, 1] - binary_logits[:, 0]  # yes - no as score

    loss = torch.tensor(0.0, device=device)
    correct = 0
    offset = 0

    for gs in group_sizes:
        group_scores = scores[offset : offset + gs]  # [pos_score, neg1, neg2, ...]
        # Softmax CE: target = 0 (first element is positive)
        log_probs = F.log_softmax(group_scores, dim=0)
        loss = loss - log_probs[0]
        # Accuracy: is pos the highest?
        if group_scores[0] == group_scores.max():
            correct += 1
        offset += gs

    loss = loss / len(group_sizes)
    return loss, correct


def compute_pairwise_loss(
    binary_logits: torch.Tensor,
    pair_batch_size: int,
    device: torch.device,
    ce_weight: float = 1.0,
) -> Tuple[torch.Tensor, int]:
    """BPR pairwise loss + pointwise CE loss.

    binary_logits: (2*B, 2) where even rows=pos, odd rows=neg.
    Returns (loss, n_correct) where n_correct counts pairs with pos > neg.
    """
    # yes_logit - no_logit as the score
    scores = binary_logits[:, 1] - binary_logits[:, 0]  # (2*B,)
    pos_scores = scores[0::2]  # (B,)
    neg_scores = scores[1::2]  # (B,)

    # BPR loss
    diff = pos_scores - neg_scores
    bpr_loss = -F.logsigmoid(diff).mean()

    # Pointwise CE loss: pos→1, neg→0
    labels = torch.zeros(binary_logits.shape[0], dtype=torch.long, device=device)
    labels[0::2] = 1  # pos = yes
    ce_loss = F.cross_entropy(binary_logits, labels)

    loss = bpr_loss + ce_weight * ce_loss
    n_correct = int((diff > 0).sum().item())
    return loss, n_correct


# ---------------------------------------------------------------------------
# Forward pass + loss
# ---------------------------------------------------------------------------
def get_binary_logits(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    no_id: int,
    yes_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Forward pass → binary [no_logit, yes_logit] for each sample. (B, 2)"""
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)

    kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if "pixel_values" in batch:
        kwargs["pixel_values"] = batch["pixel_values"].to(
            device, dtype=torch.bfloat16, non_blocking=True
        )
    if "image_grid_thw" in batch:
        kwargs["image_grid_thw"] = batch["image_grid_thw"].to(device, non_blocking=True)

    ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with ctx:
        outputs = model(**kwargs)

    # Logits at the last valid (non-pad) token position (works for both left and right padding)
    positions = torch.arange(attention_mask.shape[1], device=device).unsqueeze(0)
    last_idx = (positions * attention_mask.long()).argmax(dim=1)  # (B,)
    batch_range = torch.arange(input_ids.shape[0], device=device)
    last_logits = outputs.logits[batch_range, last_idx, :]  # (B, vocab)

    return torch.stack([last_logits[:, no_id], last_logits[:, yes_id]], dim=1)  # (B, 2)


def compute_loss(
    binary_logits: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    return F.cross_entropy(binary_logits, labels.to(device))


# ---------------------------------------------------------------------------
# AUROC (no sklearn dependency)
# ---------------------------------------------------------------------------
def _auc(labels: List[int], scores: List[float]) -> float:
    paired = sorted(zip(scores, labels, strict=True), key=lambda x: x[0], reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tp = fp = prev_tp = prev_fp = 0
    auc = 0.0
    prev_score = None
    for score, label in paired:
        if score != prev_score and prev_score is not None:
            auc += (fp - prev_fp) * (tp + prev_tp) / 2.0
            prev_tp, prev_fp = tp, fp
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score
    auc += (fp - prev_fp) * (tp + prev_tp) / 2.0
    return auc / (n_pos * n_neg)


# ---------------------------------------------------------------------------
# ScreenSpot-Pro top-1 validation
# ---------------------------------------------------------------------------
class SsproCropDataset(Dataset):
    """One sample = one screenshot with 9 pre-cut crops (val_sspro.jsonl)."""

    def __init__(self, jsonl_path: str) -> None:
        self.samples: List[Dict] = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        images = [load_image_or_placeholder(p) for p in s["crop_paths"]]
        return {
            "sample_id": s["sample_id"],
            "instruction": s["instruction"],
            "images": images,  # list of 9 PIL images
            "crop_bboxes": s["crop_bboxes"],
            "gt_bbox": s["gt_bbox"],
            "ui_type": s.get("ui_type", ""),
        }


def run_sspro_val(
    model: torch.nn.Module,
    jsonl_path: str,
    processor: Any,
    no_id: int,
    yes_id: int,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
    infer_batch: int = 32,
) -> float:
    """Score 9 crops per screenshot; top-1 must fully contain GT bbox.

    All crops across all samples are batched together for fast inference.
    Returns top-1 hit rate. The file's existence is checked at startup
    (validate_args); a missing file here is an error, not a silent 0.0.
    """
    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"--sspro-val-jsonl file not found: {jsonl_path}")

    model.eval()
    ds = SsproCropDataset(jsonl_path)
    by_ui: Dict[str, List[int]] = defaultdict(list)

    # ── Step 1: flatten all crops into (text, image, sample_idx, crop_idx) ──
    all_texts: List[str] = []
    all_images: List[Any] = []
    sample_meta: List[tuple] = []  # (sample_idx, crop_idx)
    samples: List[dict] = []

    log(args, f"SSPRO val E{epoch}: building crop list...")
    for s_idx, item in enumerate(ds):
        samples.append(item)
        instr = item["instruction"]
        imgs = item["images"]
        for c_idx, img in enumerate(imgs):
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"<Instruct>: {INSTRUCT_STR}"
                                f"<Query>:{instr}\n"
                                f"<Document>:"
                            ),
                        },
                        {"type": "image", "image": img},
                    ],
                },
            ]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            text += THINK_SUFFIX
            all_texts.append(text)
            all_images.append(img)
            sample_meta.append((s_idx, c_idx))

    # ── Step 2: batch inference ───────────────────────────────────────────────
    all_scores: List[float] = [0.0] * len(all_texts)
    n_crops = len(all_texts)
    log(
        args,
        f"SSPRO val E{epoch}: scoring {n_crops} crops in batches of {infer_batch}...",
    )

    with torch.no_grad():
        for i in tqdm(
            range(0, n_crops, infer_batch),
            desc=f"SSPRO val E{epoch}",
            disable=not args.is_main,
        ):
            b_texts = all_texts[i : i + infer_batch]
            b_images = all_images[i : i + infer_batch]
            inputs = processor(
                text=b_texts,
                images=b_images,
                padding=True,
                return_tensors="pt",
            )
            batch = {
                "input_ids": inputs.input_ids,
                "attention_mask": inputs.attention_mask,
            }
            if hasattr(inputs, "pixel_values") and inputs.pixel_values is not None:
                batch["pixel_values"] = inputs.pixel_values
            if hasattr(inputs, "image_grid_thw") and inputs.image_grid_thw is not None:
                batch["image_grid_thw"] = inputs.image_grid_thw

            bin_logits = get_binary_logits(model, batch, no_id, yes_id, device)
            probs = torch.softmax(bin_logits.float(), dim=1)[:, 1].cpu().tolist()
            for j, p in enumerate(probs):
                all_scores[i + j] = p

    # ── Step 3: regroup by sample and compute top-1 hit ──────────────────────
    per_sample_scores: Dict[int, List[float]] = defaultdict(list)
    for flat_idx, (s_idx, _c_idx) in enumerate(sample_meta):
        per_sample_scores[s_idx].append(all_scores[flat_idx])

    hits = total = 0
    for s_idx, item in enumerate(samples):
        scores = per_sample_scores[s_idx]
        if not scores:
            continue
        bboxes = item["crop_bboxes"]
        gt = item["gt_bbox"]
        top1_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
        cx1, cy1, cx2, cy2 = bboxes[top1_idx]
        gx1, gy1, gx2, gy2 = gt
        hit = int(cx1 <= gx1 and cy1 <= gy1 and cx2 >= gx2 and cy2 >= gy2)
        hits += hit
        total += 1
        by_ui[item["ui_type"]].append(hit)

    top1_rate = hits / max(total, 1)
    log(args, f"Epoch {epoch} — SSPRO top-1: {top1_rate * 100:.2f}%  ({hits}/{total})")

    if args.is_main and by_ui:
        for uit in sorted(by_ui, key=lambda x: -len(by_ui[x])):
            v = by_ui[uit]
            log(args, f"  {uit:<15} {sum(v) / len(v) * 100:.2f}%  (n={len(v)})")

    log_event(
        args,
        "sspro_val",
        epoch=epoch,
        top1=round(top1_rate, 4),
        hits=hits,
        total=total,
        by_ui={k: round(sum(v) / len(v), 4) for k, v in by_ui.items()},
    )
    return top1_rate


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def run_val(
    model: torch.nn.Module,
    val_loader: DataLoader,
    no_id: int,
    yes_id: int,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
    step: int,
) -> Tuple[float, float, float]:
    """Evaluate binary accuracy, AUROC, and pairwise accuracy.

    Only rank-0 runs inference and computes metrics; other ranks return
    (0, 0, 0) immediately, so callers must only use the returned values on
    rank 0 and must call a barrier afterwards. ``epoch``/``step`` are the
    current epoch and optimizer step, used for logging.
    """
    if not args.is_main:
        return 0.0, 0.0, 0.0

    model.eval()

    all_labels: List[int] = []
    all_scores: List[float] = []
    all_instrs: List[str] = []
    v_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Val E{epoch} S{step}"):
            binary_logits = get_binary_logits(model, batch, no_id, yes_id, device)
            labels = batch["labels"]
            loss = compute_loss(binary_logits, labels, device)
            v_loss += float(loss.item())
            n_batches += 1
            probs = torch.softmax(binary_logits.float(), dim=1)[:, 1]
            for i in range(len(labels)):
                all_labels.append(int(labels[i].item()))
                all_scores.append(float(probs[i].item()))
                all_instrs.append(batch["instructions"][i])

    avg_loss = v_loss / max(n_batches, 1)
    # Pairwise accuracy: pos vs neg crops that share the same instruction
    by_instr: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    for instr, s, lab in zip(all_instrs, all_scores, all_labels, strict=True):
        by_instr[instr].append((s, lab))
    pw_c = pw_t = 0
    for group in by_instr.values():
        pos = [s for s, lab in group if lab == 1]
        neg = [s for s, lab in group if lab == 0]
        if not pos or not neg:
            continue
        for ps in pos:
            for ns in neg:
                pw_t += 1
                pw_c += int(ps > ns)
    pairwise_acc = pw_c / max(pw_t, 1)

    n = len(all_labels)
    n_pos = sum(all_labels)
    n_neg = n - n_pos

    preds = [1 if s >= 0.5 else 0 for s in all_scores]
    acc = sum(p == lab for p, lab in zip(preds, all_labels, strict=True)) / max(n, 1)
    tp = sum(1 for p, lab in zip(preds, all_labels, strict=True) if p == 1 and lab == 1)
    tn = sum(1 for p, lab in zip(preds, all_labels, strict=True) if p == 0 and lab == 0)
    tpr = tp / max(n_pos, 1)
    tnr = tn / max(n_neg, 1)
    bal_acc = (tpr + tnr) / 2
    auroc = _auc(all_labels, all_scores)

    log(
        args,
        f"Epoch {epoch} step {step} — val loss: {avg_loss:.4f}  "
        f"acc: {acc * 100:.2f}%  bal_acc: {bal_acc * 100:.2f}%  "
        f"AUROC: {auroc * 100:.2f}%  "
        f"pairwise: {pairwise_acc * 100:.2f}% (pairs={pw_t})  "
        f"n={n}",
    )
    log_event(
        args,
        "val",
        epoch=epoch,
        step=step,
        loss=round(avg_loss, 4),
        acc=round(acc, 4),
        bal_acc=round(bal_acc, 4),
        auroc=round(auroc, 4),
        pairwise_acc=round(pairwise_acc, 4),
        n=n,
    )
    return acc, pairwise_acc, auroc


# ---------------------------------------------------------------------------
# Model & optimizer
# ---------------------------------------------------------------------------
def load_model_and_processor(
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[torch.nn.Module, Any]:
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    processor = Qwen3VLProcessor.from_pretrained(
        args.model_path,
        max_pixels=args.max_pixels,
        min_pixels=4095,
    )
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "right"

    attn_impl = "flash_attention_2" if args.flash_attn else "sdpa"
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
        )
    except Exception as e:
        log(args, f"flash_attention_2 unavailable ({e}), falling back to sdpa")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )

    # Resume from existing LoRA checkpoint
    resume_from = getattr(args, "resume_from", None)
    if resume_from:
        log(args, f"Resuming LoRA from {resume_from}")
        log(
            args,
            "  LoRA hyperparameters (r, alpha, dropout, target modules incl. vision) "
            "come from the adapter config in --resume-from; --lora-r/--lora-alpha/"
            "--lora-dropout/--[no-]vision-lora are ignored. --vision-lr-ratio still "
            "applies to any vision LoRA parameters in the adapter.",
        )
        model = PeftModel.from_pretrained(model, resume_from, is_trainable=True)
        if args.is_main:
            model.print_trainable_parameters()
        model.config.use_cache = False
        if args.gradient_checkpointing:
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.to(device)
        return model, processor

    # LoRA targets: language attention projections (q, k, v, o). Qwen3-VL's
    # vision blocks use fused attention projections (visual.blocks.N.attn.qkv /
    # attn.proj) instead, so those are matched explicitly when vision LoRA is
    # on. The regex is anchored to the vision blocks' attention so the patch
    # merger / deepstack mergers and MLPs are not touched.
    lang_targets = {"q_proj", "k_proj", "v_proj", "o_proj"}
    vision_attn_re = re.compile(r"(^|\.)visual\.blocks\.\d+\.attn\.(qkv|proj)$")
    lang_modules = set()
    vision_modules = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "visual" in name:
            if args.include_vision_lora and (
                vision_attn_re.search(name) or name.rsplit(".", 1)[-1] in lang_targets
            ):
                vision_modules.add(name)
        elif name.rsplit(".", 1)[-1] in lang_targets:
            lang_modules.add(name)
    target_modules = sorted(lang_modules | vision_modules)
    if not lang_modules:
        raise RuntimeError("No language LoRA target modules found.")
    if args.include_vision_lora and not vision_modules:
        raise RuntimeError(
            "Vision LoRA requested but no vision attention modules matched "
            "(expected visual.blocks.*.attn.qkv / attn.proj); pass --no-vision-lora "
            "to train language LoRA only."
        )

    log(
        args,
        f"LoRA: r={args.lora_r} alpha={args.lora_alpha}  "
        f"{len(target_modules)} modules (language={len(lang_modules)}, "
        f"vision={len(vision_modules)})  "
        f"vision={'on  lr×' + str(args.vision_lr_ratio) if args.include_vision_lora else 'off'}",
    )

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=args.lora_dropout,
            task_type="CAUSAL_LM",
        ),
    )
    if args.is_main:
        model.print_trainable_parameters()

    model.config.use_cache = False

    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    model.to(device)
    return model, processor


def build_optimizer(
    model: torch.nn.Module,
    args: argparse.Namespace,
) -> torch.optim.Optimizer:
    """Two parameter groups: language LoRA (full LR) + vision LoRA (×ratio)."""
    vision_params: List = []
    lang_params: List = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "visual" in name:
            vision_params.append(p)
        else:
            lang_params.append(p)

    param_groups = []
    if lang_params:
        param_groups.append({"params": lang_params, "lr": args.learning_rate})
    if vision_params:
        vlr = args.learning_rate * args.vision_lr_ratio
        param_groups.append({"params": vision_params, "lr": vlr})
        log(args, f"Lang  LoRA: {len(lang_params)} params  lr={args.learning_rate:.2e}")
        log(args, f"Vision LoRA: {len(vision_params)} params  lr={vlr:.2e}")

    if not param_groups:
        raise RuntimeError("No trainable parameters found.")

    try:
        if torch.cuda.is_available():
            return torch.optim.AdamW(
                param_groups, weight_decay=args.weight_decay, fused=True
            )
    except TypeError:
        pass
    return torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace, device: torch.device) -> None:
    # ── Data ────────────────────────────────────────────────────────────────
    pairwise_mode = getattr(args, "pairwise", False)
    listwise_mode = getattr(args, "listwise", False)

    if listwise_mode:
        # Listwise mode: load groups with full weighted_mix (supports upsampling & downsampling)
        train_groups = weighted_mix(
            args.train_files,
            args.train_weights,
            args.seed,
            loader=load_pairwise_jsonl,
        )
        log(args, f"Train: {len(train_groups)} listwise groups")
        train_entries = train_groups
        # Build (and validate) the dataset before the slow model load
        listwise_ds = ListwiseDataset(train_groups)

    elif pairwise_mode:
        # Pairwise mode: load pairs with full weighted_mix (supports upsampling & downsampling)
        train_pairs = weighted_mix(
            args.train_files,
            args.train_weights,
            args.seed,
            loader=load_pairwise_jsonl,
        )
        log(args, f"Train: {len(train_pairs)} pairwise samples")
        train_entries = train_pairs  # for counting
        pairwise_ds = PairwiseDataset(train_pairs)  # validates records early

        # Optional extra pointwise data (e.g. icon)
        pw_entries: List[Dict] = []
        if args.pointwise_files:
            pw_entries = weighted_mix(
                args.pointwise_files,
                args.pointwise_weights,
                args.seed,
                files_flag="--pointwise-files",
                weights_flag="--pointwise-weights",
            )
            log(args, f"Train (pointwise extra): {len(pw_entries)} samples")
    else:
        train_entries = weighted_mix(args.train_files, args.train_weights, args.seed)
        n_pos = sum(1 for e in train_entries if int(e["label"]) == 1)
        n_neg = len(train_entries) - n_pos
        log(
            args,
            f"Train: {len(train_entries)} samples  "
            f"pos={n_pos}  neg={n_neg}  ratio={n_pos / max(n_neg, 1):.2f}",
        )

    val_entries: List[Dict] = []
    for vf in args.val_files:
        val_entries.extend(load_jsonl(vf))
    if args.val_max_samples > 0 and len(val_entries) > args.val_max_samples:
        val_entries = random.Random(args.seed).sample(val_entries, args.val_max_samples)
    log(args, f"Val:   {len(val_entries)} samples")

    # ── Model ────────────────────────────────────────────────────────────────
    log(args, f"Loading model from {args.model_path} ...")
    model, processor = load_model_and_processor(args, device)

    # ── Datasets & loaders ───────────────────────────────────────────────────
    pw_loader = None
    if listwise_mode:
        train_ds = listwise_ds
        train_collator = ListwiseCollator(processor)
    elif pairwise_mode:
        train_ds = pairwise_ds
        train_collator = PairwiseCollator(processor)
        # Extra pointwise loader for icon data
        if pw_entries:
            pw_ds = PointwiseDataset(pw_entries)
            pw_sampler = (
                DistributedSampler(pw_ds, shuffle=True, seed=args.seed)
                if args.distributed
                else None
            )
            pw_loader = DataLoader(
                pw_ds,
                batch_size=args.batch_size
                * 2,  # 2x because pairwise has 2 images per sample
                sampler=pw_sampler,
                shuffle=(pw_sampler is None),
                collate_fn=PointwiseCollator(processor),
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                drop_last=False,
                persistent_workers=(args.num_workers > 0),
                prefetch_factor=2 if args.num_workers > 0 else None,
            )
    else:
        train_ds = PointwiseDataset(train_entries)
        train_collator = PointwiseCollator(processor)
    val_ds = PointwiseDataset(val_entries)

    train_sampler = (
        DistributedSampler(train_ds, shuffle=True, seed=args.seed)
        if args.distributed
        else None
    )
    # val runs only on rank-0 with full dataset
    val_sampler = None

    # Disable HuggingFace tokenizer parallelism inside DataLoader workers
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    val_collator = PointwiseCollator(processor)
    pin = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=train_collator,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=False,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        sampler=val_sampler,
        shuffle=False,
        collate_fn=val_collator,
        num_workers=0,
        pin_memory=pin,
    )

    # ── DDP ─────────────────────────────────────────────────────────────────
    if args.distributed:
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )

    # ── Token IDs ────────────────────────────────────────────────────────────
    no_id = processor.tokenizer.encode("no", add_special_tokens=False)[0]
    yes_id = processor.tokenizer.encode("yes", add_special_tokens=False)[0]
    log(args, f"Token IDs: no={no_id}, yes={yes_id}")

    # ── Optimizer + scheduler ────────────────────────────────────────────────
    optimizer = build_optimizer(model, args)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = updates_per_epoch * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    from transformers import get_cosine_schedule_with_warmup

    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if torch.cuda.is_available() and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ── Output dir ───────────────────────────────────────────────────────────
    if args.is_main:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2)
        log_event(
            args,
            "config",
            train_files=args.train_files,
            train_weights=args.train_weights,
            val_files=args.val_files,
            sspro_val_jsonl=args.sspro_val_jsonl,
            model_path=args.model_path,
            output_dir=args.output_dir,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            learning_rate=args.learning_rate,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            val_every=args.val_every,
            updates_per_epoch=updates_per_epoch,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            n_train=len(train_entries),
            n_val=len(val_entries),
        )
        log(
            args,
            f"Output dir: {args.output_dir}  "
            f"epochs={args.num_epochs}  updates/epoch={updates_per_epoch}  "
            f"warmup={warmup_steps}",
        )

    # ── Checkpoint selection (see module docstring / docs/training.md) ──────
    # best/ always tracks a single "primary" metric:
    #   1. --sspro_val_jsonl given   → SSPRO top-1, evaluated at epoch ends
    #   2. else early stopping on    → smoothed val AUROC at step-level checks
    #   3. else                      → val AUROC at epoch ends
    # Early stopping always uses smoothed val AUROC (its own tracker) to decide
    # when to stop; it only writes best/ in case 2.
    use_sspro = bool(args.sspro_val_jsonl)
    es_enabled = args.early_stopping_patience > 0
    es_owns_best = es_enabled and not use_sspro
    if use_sspro:
        primary_name = "SSPRO top-1"
    elif es_owns_best:
        primary_name = f"smoothed val AUROC (window={args.early_stopping_window})"
    elif val_entries:
        primary_name = "val AUROC"
    else:
        primary_name = "none (no validation data; best/ is not written)"
    log(args, f"best/ checkpoint selection metric: {primary_name}")

    best_val_metric = -1.0  # best value of the primary metric
    best_es_smoothed = -math.inf  # early-stopping tracker (smoothed AUROC)
    global_step = 0
    patience_counter = 0
    early_stopped = False
    auroc_history: List[float] = []
    es_window = args.early_stopping_window
    n_train_batches = len(train_loader)

    def save_best(metric: float, desc: str) -> None:
        nonlocal best_val_metric
        best_val_metric = metric
        best_dir = os.path.join(args.output_dir, "best")
        unwrap(model).save_pretrained(best_dir)
        processor.save_pretrained(best_dir)
        log(args, f"★ New best {desc}: {metric:.4f} → {best_dir}")

    # ── Epoch loop ───────────────────────────────────────────────────────────
    for epoch in range(1, args.num_epochs + 1):
        if train_sampler:
            train_sampler.set_epoch(epoch - 1)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss = ep_correct = ep_total = steps_run = 0

        # Set up pointwise iterator for interleaving
        pw_iter = None
        if pairwise_mode and pw_loader is not None:
            if hasattr(pw_loader, "sampler") and hasattr(
                pw_loader.sampler, "set_epoch"
            ):
                pw_loader.sampler.set_epoch(epoch - 1)
            pw_iter = iter(pw_loader)

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.num_epochs}",
            disable=not args.is_main,
        )
        for step, batch in enumerate(pbar):
            # Gradient-accumulation window containing this micro-step. The last
            # window of an epoch may be shorter than grad_accum; scale by its
            # actual size so every optimizer step averages over its micro-steps.
            window_start = (step // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, n_train_batches - window_start)
            is_update_step = step - window_start + 1 == window_size
            # Skip DDP gradient all-reduce on non-final micro-steps
            sync_ctx = (
                model.no_sync()
                if isinstance(model, DDP) and not is_update_step
                else nullcontext()
            )

            with sync_ctx:
                binary_logits = get_binary_logits(model, batch, no_id, yes_id, device)

                if listwise_mode:
                    group_sizes = batch["_group_sizes"]
                    n_groups = batch["_n_groups"]
                    loss, n_correct = compute_listwise_loss(
                        binary_logits,
                        group_sizes,
                        device,
                    )
                    ep_correct += n_correct
                    ep_total += n_groups
                elif pairwise_mode:
                    pair_bs = batch["_pair_batch_size"]
                    loss, n_correct = compute_pairwise_loss(
                        binary_logits,
                        pair_bs,
                        device,
                        ce_weight=args.ce_weight,
                    )
                    ep_correct += n_correct
                    ep_total += pair_bs

                    # Interleave pointwise batch (e.g. icon data)
                    if pw_iter is not None:
                        try:
                            pw_batch = next(pw_iter)
                        except StopIteration:
                            pw_iter = iter(pw_loader)
                            pw_batch = next(pw_iter)
                        pw_logits = get_binary_logits(
                            model, pw_batch, no_id, yes_id, device
                        )
                        pw_labels = pw_batch["labels"].to(device)
                        pw_loss = compute_loss(pw_logits, pw_labels, device)
                        loss = loss + pw_loss
                else:
                    labels = batch["labels"].to(device)
                    loss = compute_loss(binary_logits, labels, device)
                    with torch.no_grad():
                        preds = binary_logits.argmax(dim=1)
                        ep_correct += int((preds == labels).sum().item())
                        ep_total += labels.shape[0]

                (loss / window_size).backward()

            ep_loss += float(loss.item())
            steps_run += 1

            if is_update_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                # ── Save checkpoint first ────────────────────────────────────
                if (
                    args.is_main
                    and args.save_steps > 0
                    and global_step % args.save_steps == 0
                ):
                    ckpt_path = os.path.join(args.output_dir, f"step_{global_step}")
                    unwrap(model).save_pretrained(ckpt_path)
                    processor.save_pretrained(ckpt_path)
                    log(args, f"[step {global_step}] checkpoint → {ckpt_path}")

                # ── Inline val every N optimizer steps ───────────────────────
                if (
                    args.val_every > 0
                    and global_step % args.val_every == 0
                    and val_entries
                ):
                    # Only rank 0 evaluates (run_val returns zeros elsewhere);
                    # other ranks wait at the barrier below.
                    vacc, vpair, vauc = run_val(
                        model,
                        val_loader,
                        no_id,
                        yes_id,
                        device,
                        args,
                        epoch,
                        global_step,
                    )
                    log_event(
                        args,
                        "val_step",
                        epoch=epoch,
                        step=global_step,
                        acc=round(vacc, 4),
                        pairwise_acc=round(vpair, 4),
                        auroc=round(vauc, 4),
                    )

                    # ── Early stopping on smoothed val AUROC (rank 0) ─────
                    if es_enabled and args.is_main:
                        if math.isnan(vauc):
                            log(
                                args,
                                "  AUROC is NaN (val set lacks positives or "
                                "negatives); skipping this early-stopping check",
                            )
                        else:
                            auroc_history.append(vauc)
                            recent = auroc_history[-es_window:]
                            smoothed = sum(recent) / len(recent)
                            log(args, f"  AUROC smoothed({es_window}): {smoothed:.4f}")

                            if smoothed > best_es_smoothed:
                                best_es_smoothed = smoothed
                                patience_counter = 0
                                if es_owns_best:
                                    save_best(smoothed, "smoothed val AUROC")
                            else:
                                patience_counter += 1
                                log(
                                    args,
                                    f"  No improvement ({patience_counter}/{args.early_stopping_patience})",
                                )
                                if patience_counter >= args.early_stopping_patience:
                                    log(
                                        args,
                                        f"Early stopping at step {global_step} "
                                        f"(best smoothed AUROC: {best_es_smoothed:.4f})",
                                    )
                                    log_event(
                                        args,
                                        "early_stop",
                                        epoch=epoch,
                                        step=global_step,
                                        best_smoothed_auroc=round(best_es_smoothed, 4),
                                    )
                                    early_stopped = True

                    # Restore train mode and free val memory
                    model.train()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    # Broadcast early_stopped to all ranks
                    if es_enabled and getattr(args, "distributed", False):
                        es_tensor = torch.tensor(int(early_stopped), device=device)
                        dist.broadcast(es_tensor, src=0)
                        early_stopped = bool(es_tensor.item())

                    cpu_barrier(args)

                    if early_stopped:
                        break

            pbar.set_postfix(
                {
                    "loss": f"{ep_loss / steps_run:.4f}",
                    "acc": f"{ep_correct / max(ep_total, 1):.3f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                }
            )

        g_loss = all_reduce_sum(ep_loss, device, args)
        g_batches = all_reduce_sum(steps_run, device, args)
        g_correct = all_reduce_sum(ep_correct, device, args)
        g_total = all_reduce_sum(ep_total, device, args)
        train_loss = g_loss / max(g_batches, 1)
        train_acc = g_correct / max(g_total, 1)
        log(
            args,
            f"Epoch {epoch} — train loss: {train_loss:.4f}  "
            f"acc: {train_acc * 100:.2f}%",
        )
        log_event(
            args,
            "train_epoch",
            epoch=epoch,
            step=global_step,
            loss=round(train_loss, 4),
            acc=round(train_acc, 4),
        )

        if early_stopped:
            log(
                args,
                f"Epoch {epoch} interrupted by early stopping at step {global_step}; "
                "skipping epoch-end binary val and epoch checkpoint.",
            )

        # ── Epoch-end validation ────────────────────────────────────────────
        # val_metric is the primary metric candidate for best/ (rank 0 only).
        val_metric = float("nan")
        if val_entries and not early_stopped:
            _acc, _pairwise_acc, auroc = run_val(
                model, val_loader, no_id, yes_id, device, args, epoch, global_step
            )
            if not use_sspro and not es_owns_best:
                val_metric = auroc
            model.train()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            cpu_barrier(args)

        # ── SSPRO top-1 validation (every epoch, also after early stop) ─────
        if use_sspro:
            if args.is_main:
                val_metric = run_sspro_val(
                    model,
                    args.sspro_val_jsonl,
                    processor,
                    no_id,
                    yes_id,
                    device,
                    args,
                    epoch,
                )
            model.train()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            cpu_barrier(args)

        # ── Save ────────────────────────────────────────────────────────────
        barrier(args)
        if args.is_main:
            if not early_stopped:
                epoch_dir = os.path.join(args.output_dir, f"epoch_{epoch}")
                unwrap(model).save_pretrained(epoch_dir)
                processor.save_pretrained(epoch_dir)
                log(args, f"Saved → {epoch_dir}")

            if not math.isnan(val_metric) and val_metric > best_val_metric:
                save_best(val_metric, primary_name)
        barrier(args)

        if early_stopped:
            break

    log(args, f"\nDone. Best {primary_name}: {best_val_metric:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        arg_warnings = validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    device = init_distributed(args)
    for msg in arg_warnings:
        log(args, f"WARNING: {msg}")
    set_seed(args.seed + args.rank)

    try:
        train(args, device)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
