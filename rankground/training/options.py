"""Training CLI; importing this module does not load PyTorch."""

import argparse
from pathlib import Path
from typing import List

from rankground.arguments import ArgumentParser

DEFAULT_MODEL_PATH = "Qwen/Qwen3-VL-Reranker-2B"
DEFAULT_OUTPUT_DIR = str(Path.cwd() / "checkpoints/reranker")


def build_parser() -> argparse.ArgumentParser:
    p = ArgumentParser(
        prog="rankground train",
        description="Fine-tune Qwen3-VL-Reranker with LoRA (pointwise, pairwise, or listwise).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    data_group = p.add_argument_group("Data")
    data_group.add_argument(
        "--train_files",
        nargs="+",
        required=True,
        help="JSONL file(s) for training",
    )
    data_group.add_argument(
        "--val_files",
        nargs="+",
        default=[],
        help="JSONL file(s) for validation (optional)",
    )
    data_group.add_argument(
        "--train_weights",
        nargs="+",
        type=float,
        default=None,
        help="Per-file sampling weights (same order as --train-files). "
        ">1 = upsample, <1 = downsample, 1 = keep all (default), 0 = drop file.",
    )
    data_group.add_argument(
        "--pointwise_files",
        nargs="*",
        default=None,
        help="Extra pointwise JSONL files interleaved with pairwise batches",
    )
    data_group.add_argument(
        "--pointwise_weights",
        nargs="*",
        type=float,
        default=None,
        help="Sampling weights for --pointwise-files",
    )
    data_group.add_argument(
        "--max_pixels",
        type=int,
        default=1310720,
        help="Maximum image pixel budget passed to the processor (default: 1310720)",
    )

    model_group = p.add_argument_group("Model & Checkpoints")
    model_group.add_argument(
        "--model_path",
        default=DEFAULT_MODEL_PATH,
        help="Base reranker path or Hugging Face ID (default: Qwen/Qwen3-VL-Reranker-2B)",
    )
    model_group.add_argument(
        "--output_dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where LoRA checkpoints and logs are saved",
    )
    model_group.add_argument(
        "--resume_from",
        default=None,
        help="Path to an existing LoRA checkpoint (e.g., Stage 1 adapter for Stage 2)",
    )
    model_group.add_argument(
        "--save_steps",
        type=int,
        default=0,
        help="Save checkpoint every N optimizer steps (0 = epoch only)",
    )

    objective_group = p.add_argument_group("Training Objective")
    objective_mode = objective_group.add_mutually_exclusive_group()
    objective_mode.add_argument(
        "--pairwise",
        action="store_true",
        default=False,
        help="Use pairwise BPR loss instead of pointwise CE",
    )
    objective_mode.add_argument(
        "--listwise",
        action="store_true",
        default=False,
        help="Use listwise softmax CE loss (1 pos + N neg per group)",
    )
    objective_group.add_argument(
        "--ce_weight",
        type=float,
        default=1.0,
        help="Weight of pointwise CE loss in pairwise mode (total = BPR + ce_weight * CE)",
    )

    batch_group = p.add_argument_group("Batching & Schedule")
    batch_group.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Per-GPU micro-batch size for training (default: 8)",
    )
    batch_group.add_argument(
        "--val_batch_size",
        type=int,
        default=16,
        help="Batch size for validation (default: 16)",
    )
    batch_group.add_argument(
        "--grad_accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4)",
    )
    batch_group.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)",
    )
    batch_group.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader worker processes (default: 4)",
    )

    lora_group = p.add_argument_group("LoRA")
    lora_group.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank (default: 16)",
    )
    lora_group.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA scaling alpha (default: 32)",
    )
    lora_group.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout probability (default: 0.05)",
    )
    lora_group.add_argument(
        "--include_vision_lora",
        action="store_true",
        default=True,
        help="Include vision encoder in LoRA (default: on)",
    )
    lora_group.add_argument(
        "--no_vision_lora",
        dest="include_vision_lora",
        action="store_false",
        help="Freeze vision encoder (language LoRA only)",
    )
    lora_group.add_argument(
        "--vision_lr_ratio",
        type=float,
        default=0.1,
        help="Vision LoRA LR = learning_rate x vision_lr_ratio (default: 0.1)",
    )

    optim_group = p.add_argument_group("Optimizer")
    optim_group.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Base learning rate for language LoRA parameters (default: 1e-4)",
    )
    optim_group.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="AdamW weight decay (default: 0.01)",
    )
    optim_group.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm (default: 1.0)",
    )
    optim_group.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.05,
        help="Linear warmup fraction of total optimizer steps (default: 0.05)",
    )

    val_hw_group = p.add_argument_group("Validation & Hardware")
    val_hw_group.add_argument(
        "--val_every",
        type=int,
        default=0,
        help="Run binary val every N optimizer steps (0 = disabled)",
    )
    val_hw_group.add_argument(
        "--val_max_samples",
        type=int,
        default=0,
        help="If >0, randomly sample this many val samples (faster val)",
    )
    val_hw_group.add_argument(
        "--early_stopping_patience",
        type=int,
        default=0,
        help="Stop if smoothed val AUROC doesn't improve for N step-level val "
        "checks (0 = disabled). Requires --val-every > 0 and --val-files. Without "
        "--sspro-val-jsonl, best/ then tracks the smoothed val AUROC.",
    )
    val_hw_group.add_argument(
        "--early_stopping_window",
        type=int,
        default=3,
        help="Window size for smoothing val AUROC (moving average, default: 3)",
    )
    val_hw_group.add_argument(
        "--sspro_val_jsonl",
        default="",
        help="Optional ScreenSpot-Pro overlap 2x2 validation JSONL (must exist); when "
        "set, its top-1 hit rate (evaluated at each epoch end) selects best/.",
    )
    val_hw_group.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="CUDA device index for single-GPU runs (default: 0)",
    )
    val_hw_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    val_hw_group.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        default=True,
        help="Enable gradient checkpointing (default: on)",
    )
    val_hw_group.add_argument(
        "--no_gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        help="Disable gradient checkpointing",
    )
    val_hw_group.add_argument(
        "--flash_attn",
        action="store_true",
        default=True,
        help="Use FlashAttention-2 when available (default: on)",
    )
    val_hw_group.add_argument(
        "--no_flash_attn",
        dest="flash_attn",
        action="store_false",
        help="Disable FlashAttention-2 and use SDPA",
    )
    val_hw_group.add_argument(
        "--tf32",
        action="store_true",
        default=True,
        help="Enable TF32 matrix multiplications on Ampere+ GPUs (default: on)",
    )
    val_hw_group.add_argument(
        "--no_tf32",
        dest="tf32",
        action="store_false",
        help="Disable TF32 matrix multiplications",
    )

    return p


def validate_args(args: argparse.Namespace) -> List[str]:
    """Check cross-argument constraints before any model or data is loaded.

    Raises ``ValueError`` for invalid combinations and returns a list of
    non-fatal warning messages.
    """
    warnings: List[str] = []
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.early_stopping_window < 1:
        raise ValueError("--early-stopping-window must be >= 1")
    if args.early_stopping_patience < 0:
        raise ValueError("--early-stopping-patience must be >= 0")
    if args.early_stopping_patience > 0:
        if args.val_every <= 0:
            raise ValueError(
                "--early-stopping-patience requires --val-every > 0 (early stopping "
                "is evaluated on step-level validation checks; with --val-every 0 it "
                "would never trigger)"
            )
        if not args.val_files:
            raise ValueError("--early-stopping-patience requires --val-files")
    if args.sspro_val_jsonl and not Path(args.sspro_val_jsonl).is_file():
        raise ValueError(f"--sspro-val-jsonl file not found: {args.sspro_val_jsonl}")
    if args.pointwise_files and not args.pairwise:
        warnings.append(
            "--pointwise-files is only used with --pairwise; ignoring it in this mode"
        )
    if args.pointwise_weights and not args.pointwise_files:
        warnings.append("--pointwise-weights given without --pointwise-files; ignored")
    return warnings
