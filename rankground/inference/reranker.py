"""
Unified reranker runner for the RankGround pipeline.

Methods
-------
  overlap      NxN grid + 50% overlap  (default; 2×2 → 9 crops)
  uniform      NxN grid without overlap (2×2 → 4 crops)
  sliding      Fixed pixel-size sliding window
  hierarchical Two-level hierarchy: L1 overlap → top-k L1 → L2 overlap
  adaptive     Margin-triggered child refinement with score fusion

Datasets : sspro | ssprov2 | uivision | htmlground

Templates
---------
  default      qwen3_vl_reranker.jinja          (generic Instruct)
  gui          qwen3_vl_reranker_gui.jinja       (GUI Instruct, newline before Query)
  gui_exact    qwen3_vl_reranker_gui_exact.jinja (GUI Instruct, no newline – default)
  <path>       any explicit path to a .jinja file

Usage
-----
  # Standard overlap 2×2 (default)
  rankground rank --dataset sspro --annotation-dir /path/to/annotations \
      --image-dir /path/to/images --output results/run.json --gpu 0

  # Different template
  rankground rank --dataset sspro --annotation-dir /path/to/annotations \
      --image-dir /path/to/images --template default --output results/run.json --gpu 0

  # Sliding window presets: 1080p 720p 1080sq 720sq 540sq 480sq 360p 360sq
  rankground rank --dataset sspro --annotation-dir /path/to/annotations \
      --image-dir /path/to/images --method sliding --preset 1080sq \
      --output results/sliding.json --gpu 0

  # Custom sliding window
  rankground rank --dataset sspro --annotation-dir /path/to/annotations \
      --image-dir /path/to/images --method sliding --window-size 1920x1080 \
      --step-ratio 0.5 --edge-mode include --output results/sliding.json --gpu 0

  # Two-level hierarchical
  rankground rank --dataset sspro --annotation-dir /path/to/annotations \
      --image-dir /path/to/images --method hierarchical --grid 2x2 --top-k 3 \
      --output results/hier.json --gpu 0

  # Adaptive (ablation grid)
  rankground rank --dataset sspro --annotation-dir /path/to/annotations \
      --image-dir /path/to/images --method adaptive \
      --tau-list 0.02 0.05 0.08 0.10 --alpha-list 0.3 0.5 0.7 \
      --child-grids 2x2 3x3 --output results/adaptive.json --gpu 0

  # Adaptive (single config)
  rankground rank --dataset sspro --annotation-dir /path/to/annotations \
      --image-dir /path/to/images --method adaptive --tau 0.05 --alpha 0.5 \
      --output results/adaptive.json --gpu 0


Internal subprocess mode (--stage score):
  Called by this runner itself for vLLM inference. Not intended for direct use.
"""

from .crops import (
    split_grid,
    build_prepared_grid,
    build_prepared_sliding,
    missing_crop_paths,
    open_crop,
    parse_size,
)
from .coverage import (
    covers,
    compute_coverage_metrics,
    build_rich_output,
    _print_rich_summary,
)

import argparse
import json
import os
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Repo layout
# ---------------------------------------------------------------------------
from rankground.paths import PROMPT_DIR
from rankground.arguments import ArgumentParser

REPO_DIR = Path.cwd()
PYTHON_BIN = sys.executable

# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
TEMPLATES: Dict[str, str] = {
    "default": str(PROMPT_DIR / "qwen3_vl_reranker.jinja"),
    "gui": str(PROMPT_DIR / "qwen3_vl_reranker_gui.jinja"),
    "gui_exact": str(PROMPT_DIR / "qwen3_vl_reranker_gui_exact.jinja"),
}
DEFAULT_TEMPLATE = "gui_exact"

# Score recorded for crops the reranker failed to score. Reranker scores are
# probabilities in [0, 1], so this always ranks below any real score while
# staying JSON-serialisable (unlike float("-inf")).
FAILED_SCORE = -1.0
# Abort the scoring stage if more than this fraction of all crops fail.
MAX_FAILED_SCORE_FRACTION = 0.5


def resolve_template(arg: str) -> str:
    if arg in TEMPLATES:
        return TEMPLATES[arg]
    if os.path.exists(arg):
        return arg
    raise ValueError(
        f"Unknown template {arg!r}. "
        f"Use one of {list(TEMPLATES)} or a full path to a .jinja file."
    )


# ---------------------------------------------------------------------------
# Dataset defaults
# ---------------------------------------------------------------------------
DEFAULT_RERANKER_MODEL = "Qwen/Qwen3-VL-Reranker-2B"

# Dataset paths — override with CLI flags (--annotation-dir, --image-dir, etc.)
DEFAULT_SSPRO_ANNOTATION_DIR = ""  # e.g. /path/to/ScreenSpot-Pro/annotations
DEFAULT_SSPRO_IMAGE_DIR = ""  # e.g. /path/to/ScreenSpot-Pro/images
DEFAULT_SSPROV2_DATA_DIR = ""  # e.g. /path/to/ScreenSpot_v2/data
DEFAULT_UIVISION_ANNOTATION_DIR = (
    ""  # e.g. /path/to/ui-vision/annotations/element_grounding
)
DEFAULT_UIVISION_IMAGE_DIR = ""  # e.g. /path/to/ui-vision/images
DEFAULT_HTMLGROUND_ANNOTATION_DIR = ""
DEFAULT_HTMLGROUND_IMAGE_DIR = ""

UIVISION_SUBTASKS = ["element_grounding_basic", "element_grounding_functional"]

# ---------------------------------------------------------------------------
# Sliding-window presets (width × height in pixels)
# ---------------------------------------------------------------------------
WINDOW_PRESETS: Dict[str, Tuple[int, int]] = {
    "1080p": (1920, 1080),
    "720p": (1280, 720),
    "1080sq": (1080, 1080),
    "720sq": (720, 720),
    "540sq": (540, 540),
    "480sq": (480, 480),
    "360p": (640, 360),
    "360sq": (360, 360),
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_sspro_samples(
    annotation_dir: str, image_dir: str, task: str = "all"
) -> List[Dict]:
    if task == "all":
        files = sorted(
            f
            for f in os.listdir(annotation_dir)
            if f.endswith(".json") and f != "all_merged.json"
        )
    else:
        files = [f"{t.strip()}.json" for t in task.split(",")]
    samples: List[Dict] = []
    for filename in sorted(files):
        path = os.path.join(annotation_dir, filename)
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping")
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        samples.extend(data if isinstance(data, list) else [data])
    samples = [
        s
        for s in samples
        if s.get("gt_type", "positive") == "positive" and s.get("bbox")
    ]
    for s in samples:
        s["img_path"] = os.path.join(image_dir, s["img_filename"])
    print(f"Loaded {len(samples)} positive samples from {len(files)} task file(s)")
    return samples


def load_ssprov2_samples(data_dir: str, img_cache_dir: str) -> List[Dict]:
    import pandas as pd  # noqa: PLC0415

    parquet_files = sorted(
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith(".parquet")
    )
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
    print(f"Loaded {len(df)} rows from {len(parquet_files)} parquet file(s)")
    os.makedirs(img_cache_dir, exist_ok=True)
    samples: List[Dict] = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting images"):
        filename = str(row["file_name"])
        img_path = os.path.join(img_cache_dir, filename)
        need_extract = not os.path.exists(img_path)
        if not need_extract:
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception:
                need_extract = True
        if need_extract:
            img = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB")
            img.save(img_path, quality=95)
            width, height = img.size
        bbox = row["bbox"]
        bbox_abs = [
            float(bbox[0]) * width,
            float(bbox[1]) * height,
            float(bbox[2]) * width,
            float(bbox[3]) * height,
        ]
        samples.append(
            {
                "id": f"sspv2_{idx}",
                "img_path": img_path,
                "img_size": [width, height],
                "instruction": str(row["instruction"]),
                "bbox": bbox_abs,
                "ui_type": str(row["data_type"]),
                "platform": str(row["data_source"]),
                "gt_type": "positive",
            }
        )
    return samples


def load_uivision_samples(
    annotation_dir: str, image_dir: str, subtask: str = "all"
) -> List[Dict]:
    names = (
        UIVISION_SUBTASKS
        if subtask == "all"
        else [n.strip() for n in subtask.split(",")]
    )
    samples: List[Dict] = []
    for name in names:
        path = os.path.join(annotation_dir, f"{name}.json")
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping")
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for idx, sample in enumerate(data):
            sample["subtask"] = name
            sample["id"] = sample.get("id") or f"{name}_{idx}"
            sample["img_filename"] = sample.get("img_filename") or sample.get(
                "image_path", ""
            )
            sample["img_size"] = sample.get("img_size") or sample.get(
                "image_size", [1, 1]
            )
            sample["instruction"] = sample.get("instruction") or sample.get(
                "prompt_to_evaluate", ""
            )
            sample["ui_type"] = sample.get("ui_type") or sample.get(
                "element_type", "icon"
            )
            sample["img_path"] = os.path.join(image_dir, sample["img_filename"])
            sample["gt_type"] = "positive"
        samples.extend(data)
    print(f"Loaded {len(samples)} samples")
    return samples


def load_htmlground_samples(annotation_dir: str, image_dir: str) -> List[Dict]:
    merged_path = os.path.join(annotation_dir, "all_merged.json")
    with open(merged_path, encoding="utf-8") as f:
        data = json.load(f)
    samples = data if isinstance(data, list) else [data]
    for s in samples:
        s["gt_type"] = "positive"
        s["img_path"] = os.path.join(image_dir, s["img_filename"])
    print(f"Loaded {len(samples)} samples from {merged_path}")
    return samples


def load_samples(args: argparse.Namespace) -> List[Dict]:
    if args.dataset == "sspro":
        return load_sspro_samples(args.annotation_dir, args.image_dir, args.task)
    if args.dataset == "ssprov2":
        return load_ssprov2_samples(args.data_dir, args.img_cache_dir)
    if args.dataset == "htmlground":
        return load_htmlground_samples(args.annotation_dir, args.image_dir)
    return load_uivision_samples(args.annotation_dir, args.image_dir, args.subtask)


# ---------------------------------------------------------------------------
# Image splitting — grid-based (overlap / uniform)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Coverage metrics
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# vLLM scoring subprocess
# ---------------------------------------------------------------------------


def run_score_subprocess(
    prepared_json: str,
    scores_json: str,
    gpu: str,
    model: str,
    template_path: str,
    batch_size: int,
) -> None:
    cmd = [
        PYTHON_BIN,
        "-m",
        "rankground",
        "rank",
        "--stage",
        "score",
        "--gpu",
        gpu,
        "--reranker-model",
        model,
        "--template",
        template_path,
        "--batch-size",
        str(batch_size),
        "--prepared-json",
        prepared_json,
        "--scores-json",
        scores_json,
    ]
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def stage_score(args: argparse.Namespace) -> None:
    """vLLM pooling subprocess entry: prepared.json → scores.json"""
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu.split(",")[0]
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    from vllm import LLM, EngineArgs  # noqa: PLC0415

    with open(args.prepared_json, encoding="utf-8") as f:
        prepared: List[Dict] = json.load(f)
    missing = missing_crop_paths(prepared)
    if missing:
        print(
            f"WARNING: {len(missing)} crop file(s) referenced by {args.prepared_json} "
            f"are missing (e.g. {missing[0]})"
        )

    print(f"Reranker: {args.reranker_model}  GPU: {os.environ['CUDA_VISIBLE_DEVICES']}")
    engine_args = EngineArgs(
        model=args.reranker_model,
        runner="pooling",
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=0.90,
        max_model_len=32768,
        allowed_local_media_path="/",
        hf_overrides={
            "architectures": ["Qwen3VLForSequenceClassification"],
            "classifier_from_token": ["no", "yes"],
            "is_original_qwen3_reranker": True,
        },
    )
    llm = LLM(**vars(engine_args))
    template_str = Path(args.template).read_text(encoding="utf-8")

    results: Dict[str, Any] = {}
    n_crops_total = 0
    n_failed_total = 0
    for entry in tqdm(prepared, desc="Scoring"):
        sid = entry["sample_id"]
        subs = entry["sub_images"]
        if not subs:
            results[sid] = {"scores": [], "all_bboxes": []}
            continue
        docs = [
            {
                "content": [
                    {"type": "image_url", "image_url": {"url": f"file://{s['path']}"}}
                ]
            }
            for s in subs
        ]
        scores: List[float] = []
        failed: List[int] = []
        for i in range(0, len(docs), args.batch_size):
            batch = docs[i : i + args.batch_size]
            try:
                out = llm.score(entry["instruction"], batch, chat_template=template_str)
                scores.extend(o.outputs.score for o in out)
            except Exception as exc:
                print(f"Warn batch {i} sid={sid}: {exc}")
                for j, d in enumerate(batch):
                    try:
                        scores.append(
                            llm.score(
                                entry["instruction"], [d], chat_template=template_str
                            )[0].outputs.score
                        )
                    except Exception as inner_exc:
                        print(f"Warn crop {i + j} sid={sid}: {inner_exc}")
                        scores.append(FAILED_SCORE)
                        failed.append(i + j)
        n_crops_total += len(subs)
        n_failed_total += len(failed)
        failed_set = set(failed)
        valid = [k for k in range(len(scores)) if k not in failed_set]
        top1_idx = max(valid, key=scores.__getitem__) if valid else 0
        results[sid] = {
            "scores": scores,
            "all_bboxes": [s["bbox"] for s in subs],
            "top1_idx": top1_idx,
            "top1_bbox": subs[top1_idx]["bbox"] if subs else [],
            "top1_path": subs[top1_idx]["path"] if subs else "",
        }
        if failed:
            results[sid]["failed_indices"] = failed

    if n_failed_total:
        frac = n_failed_total / max(n_crops_total, 1)
        print(
            f"WARNING: {n_failed_total}/{n_crops_total} crops ({frac:.1%}) failed to "
            f"score and were assigned {FAILED_SCORE}"
        )
        if frac > MAX_FAILED_SCORE_FRACTION:
            raise RuntimeError(
                f"Reranker scoring failed for {frac:.1%} of crops "
                f"(> {MAX_FAILED_SCORE_FRACTION:.0%}); not writing {args.scores_json}. "
                "Check that the crop files referenced by the prepared JSON exist."
            )

    os.makedirs(
        os.path.dirname(os.path.abspath(args.scores_json)) or ".", exist_ok=True
    )
    with open(args.scores_json, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"Scores → {args.scores_json}")


# ---------------------------------------------------------------------------
# Annotated VLM grounding stage (--stage annotated)
# Replaces: run_annotated.py / eval_sspro_reranker_annotated*.py
# ---------------------------------------------------------------------------


def resolve_output_paths(
    output: str,
    dataset: str,
    strategy: str,
    grid: str,
    explicit_reranker_json: str,
    explicit_prepared_json: str,
) -> Tuple[str, str]:
    """Derive cache paths from *output*; each explicit path wins independently.

    The strategy/grid tag is included for every dataset so that changing the
    crop configuration never silently reuses another configuration's cache.
    """
    del dataset  # naming is dataset-independent; kept for API compatibility
    base = output.removesuffix(".json")
    tag = f"_{strategy}_{grid}"
    return (
        explicit_reranker_json or f"{base}{tag}_reranker.json",
        explicit_prepared_json or f"{base}{tag}_prepared.json",
    )


def check_l1_consistency(
    l1_prepared: List[Dict], l1_scores: Dict[str, Any]
) -> List[str]:
    """Return problems between L1 prepared crops and L1 scores (ids, lengths)."""
    prep_map = {str(e["sample_id"]): e for e in l1_prepared}
    problems: List[str] = []
    for sid, entry in l1_scores.items():
        if sid not in prep_map:
            problems.append(f"{sid}: in scores but not in prepared")
            continue
        n_sc = len(entry.get("scores") or [])
        n_sub = len(prep_map[sid]["sub_images"])
        if n_sc != n_sub:
            problems.append(f"{sid}: {n_sc} scores vs {n_sub} crops")
    return problems


def load_or_build_l1(
    args: argparse.Namespace,
    samples: List[Dict],
    tmp_dir: str,
    base_rows: int,
    base_cols: int,
    template_path: str,
    l1_prep_path: str,
    l1_scores_path: str,
) -> Tuple[List[Dict], Dict[str, Any]]:
    """Shared L1 stage for hierarchical/adaptive, validating reused inputs."""
    reuse_prep = bool(args.l1_prepared) and os.path.exists(args.l1_prepared)
    reuse_scores = bool(args.l1_scores) and os.path.exists(args.l1_scores)

    l1_prepared = None
    if reuse_prep:
        with open(args.l1_prepared, encoding="utf-8") as f:
            cached = json.load(f)
        missing = missing_crop_paths(cached)
        if missing and not reuse_scores:
            print(
                f"[L1] {args.l1_prepared} references {len(missing)} missing crop "
                "file(s); rebuilding L1 crops before scoring."
            )
        else:
            print(f"[L1] Reusing prepared: {args.l1_prepared}")
            if missing:
                print(
                    f"[L1] {len(missing)} crop file(s) missing; they will be "
                    "re-cropped from the source images when needed."
                )
            l1_prepared = cached
            l1_prep_path = args.l1_prepared
    if l1_prepared is None:
        l1_prepared = build_prepared_grid(
            samples, tmp_dir, base_rows, base_cols, "overlap", args.num_workers
        )
        with open(l1_prep_path, "w", encoding="utf-8") as f:
            json.dump(l1_prepared, f)
        print(f"[L1] Prepared → {l1_prep_path}  ({len(l1_prepared)} samples)")

    if reuse_scores:
        print(f"[L1] Reusing scores: {args.l1_scores}")
        with open(args.l1_scores, encoding="utf-8") as f:
            l1_scores = json.load(f)
    else:
        run_score_subprocess(
            l1_prep_path,
            l1_scores_path,
            args.gpu,
            args.reranker_model,
            template_path,
            args.batch_size,
        )
        with open(l1_scores_path, encoding="utf-8") as f:
            l1_scores = json.load(f)

    problems = check_l1_consistency(l1_prepared, l1_scores)
    if problems:
        detail = "; ".join(problems[:5]) + (" ..." if len(problems) > 5 else "")
        if reuse_scores:
            raise ValueError(
                f"--l1-scores {args.l1_scores} is inconsistent with L1 prepared "
                f"{l1_prep_path} ({len(problems)} problem(s)): {detail}"
            )
        print(
            f"[L1] WARNING: {len(problems)} sample(s) have inconsistent scores "
            f"and will be skipped: {detail}"
        )
    n_unscored = len({str(e["sample_id"]) for e in l1_prepared} - set(l1_scores))
    if n_unscored:
        print(f"[L1] WARNING: {n_unscored} prepared sample(s) have no L1 scores")
    return l1_prepared, l1_scores


# ---------------------------------------------------------------------------
# Method orchestrators
# ---------------------------------------------------------------------------


def run_basic(
    args: argparse.Namespace,
    samples: List[Dict],
    samples_map: Dict[str, Dict],
    reranker_json: str,
    prepared_json: str,
) -> None:
    """overlap / uniform grid — primary output consumed by VLM stage."""
    base_rows, base_cols = map(int, args.grid.split("x"))
    template_path = resolve_template(args.template)

    prepared = None
    if os.path.exists(prepared_json):
        if getattr(args, "force_prepare", False):
            print(f"--force-prepare: rebuilding crops for {prepared_json}")
        else:
            with open(prepared_json, encoding="utf-8") as f:
                cached = json.load(f)
            missing = missing_crop_paths(cached)
            if missing:
                print(
                    f"Prepared {prepared_json} references {len(missing)} missing "
                    f"crop file(s) (e.g. {missing[0]}); rebuilding crops."
                )
            else:
                print(f"Reusing existing prepared: {prepared_json}")
                prepared = cached
    if prepared is None:
        tmp_dir = tempfile.mkdtemp(prefix="rankground_reranker_")
        print(
            f"Tmp: {tmp_dir}  Strategy: {args.method}  Grid: {args.grid}"
            f"  Template: {args.template}  GPU: {args.gpu}"
        )
        prepared = build_prepared_grid(
            samples, tmp_dir, base_rows, base_cols, args.method, args.num_workers
        )
        os.makedirs(
            os.path.dirname(os.path.abspath(prepared_json)) or ".", exist_ok=True
        )
        with open(prepared_json, "w", encoding="utf-8") as f:
            json.dump(prepared, f)
        print(f"Prepared → {prepared_json}  ({len(prepared)} samples)")

    run_score_subprocess(
        prepared_json,
        reranker_json,
        args.gpu,
        args.reranker_model,
        template_path,
        args.batch_size,
    )

    with open(reranker_json, encoding="utf-8") as f:
        scores = json.load(f)

    print(f"\n{'=' * 60}")
    print(
        f"  Reranker Coverage — {args.dataset}  {args.method}_{args.grid}  [{args.template}]"
    )
    print(f"{'=' * 60}")

    cfg = {
        "dataset": args.dataset,
        "method": args.method,
        "grid": args.grid,
        "reranker_model": args.reranker_model,
        "template": args.template,
    }
    rich = build_rich_output(prepared, scores, samples_map, cfg)
    _print_rich_summary(rich)

    out_path = args.output
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rich, f, indent=2)
        print(f"\nResults  → {out_path}")
    print(f"Reranker → {reranker_json}\nPrepared → {prepared_json}")


def run_sliding(
    args: argparse.Namespace, samples: List[Dict], samples_map: Dict[str, Dict]
) -> None:
    """Fixed pixel-size sliding window."""
    template_path = resolve_template(args.template)

    # Resolve window size
    if args.preset:
        if args.preset not in WINDOW_PRESETS:
            raise ValueError(
                f"Unknown preset {args.preset!r}. Choose from {list(WINDOW_PRESETS)}"
            )
        win_w, win_h = WINDOW_PRESETS[args.preset]
        window_tag = args.preset
    elif args.window_size:
        win_w, win_h = parse_size(args.window_size, "--window-size")
        window_tag = f"{win_w}x{win_h}"
    else:
        raise ValueError("sliding method requires --preset or --window-size")

    # Resolve step
    if args.step_size:
        step_w, step_h = parse_size(args.step_size, "--step-size")
    else:
        step_w = max(1, int(win_w * args.step_ratio))
        step_h = max(1, int(win_h * args.step_ratio))

    base = args.output.removesuffix(".json")
    tag = f"_{args.dataset}_sliding_{window_tag}_e{args.edge_mode[0]}"
    report_json = f"{base}{tag}.json"
    os.makedirs(os.path.dirname(os.path.abspath(report_json)) or ".", exist_ok=True)

    tmp_dir = tempfile.mkdtemp(prefix="rankground_sliding_")
    print(
        f"Sliding  win={win_w}×{win_h}  step={step_w}×{step_h}"
        f"  edge={args.edge_mode}  template={args.template}"
    )

    prepared = build_prepared_sliding(
        samples, tmp_dir, win_w, win_h, step_w, step_h, args.edge_mode, args.num_workers
    )
    prepared_json = report_json.removesuffix(".json") + "_prepared.json"
    scores_json = report_json.removesuffix(".json") + "_reranker.json"
    with open(prepared_json, "w", encoding="utf-8") as f:
        json.dump(prepared, f)

    run_score_subprocess(
        prepared_json,
        scores_json,
        args.gpu,
        args.reranker_model,
        template_path,
        args.batch_size,
    )

    with open(scores_json, encoding="utf-8") as f:
        scores = json.load(f)

    print(f"\n{'=' * 60}\n  Sliding Coverage — {window_tag}\n{'=' * 60}")

    cfg = {
        "dataset": args.dataset,
        "method": "sliding",
        "preset": args.preset,
        "window_size": [win_w, win_h],
        "step_size": [step_w, step_h],
        "edge_mode": args.edge_mode,
        "reranker_model": args.reranker_model,
        "template": args.template,
    }
    rich = build_rich_output(prepared, scores, samples_map, cfg)
    _print_rich_summary(rich)

    os.makedirs(os.path.dirname(os.path.abspath(report_json)) or ".", exist_ok=True)
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(rich, f, indent=2)
    print(f"Results → {report_json}")


def run_hierarchical(
    args: argparse.Namespace, samples: List[Dict], samples_map: Dict[str, Dict]
) -> None:
    """Two-level hierarchy: L1 grid → top-k L1 crops → L2 grid."""
    base_rows, base_cols = map(int, args.grid.split("x"))
    template_path = resolve_template(args.template)

    base = args.output.removesuffix(".json")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    l1_prep_path = f"{base}_l1_prepared.json"
    l1_scores_path = f"{base}_l1_reranker.json"
    l2_prep_path = f"{base}_l2_prepared.json"
    l2_scores_path = f"{base}_l2_reranker.json"

    tmp_dir = tempfile.mkdtemp(prefix="rankground_hier_")
    print(
        f"Hierarchical  grid={args.grid}  top_k={args.top_k}  template={args.template}"
    )

    # ── L1 ───────────────────────────────────────────────────────────────────
    l1_prepared, l1_scores = load_or_build_l1(
        args,
        samples,
        tmp_dir,
        base_rows,
        base_cols,
        template_path,
        l1_prep_path,
        l1_scores_path,
    )

    l1_metrics = compute_coverage_metrics(
        l1_prepared, l1_scores, samples_map, label="L1"
    )

    # ── L2: split top-k L1 crops ──────────────────────────────────────────────
    l1_prep_map = {e["sample_id"]: e for e in l1_prepared}
    l2_prepared: List[Dict] = []
    for sid, l1_sc in tqdm(l1_scores.items(), desc="L2 splitting"):
        if sid not in l1_prep_map:
            continue
        l1_entry = l1_prep_map[sid]
        sc = l1_sc["scores"]
        if len(sc) != len(l1_entry["sub_images"]):
            continue  # reported by check_l1_consistency
        k_act = min(args.top_k, len(sc))
        top_idxs = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[:k_act]
        l2_subs: List[Dict] = []
        for rank, l1_idx in enumerate(top_idxs):
            l1_sub = l1_entry["sub_images"][l1_idx]
            ox, oy = l1_sub["bbox"][0], l1_sub["bbox"][1]
            try:
                img = open_crop(l1_sub, l1_entry["img_path"])
                subs = split_grid(
                    img,
                    tmp_dir,
                    f"{sid}_l2_L{l1_idx}",
                    base_rows,
                    base_cols,
                    "overlap",
                    ox,
                    oy,
                )
                img.close()
            except Exception as exc:
                print(f"[L2] Error {sid} l1_idx={l1_idx}: {exc}")
                continue
            base_idx = len(l2_subs)
            for offset, s in enumerate(subs):
                s["idx"] = base_idx + offset
                s["l1_rank"] = rank
            l2_subs.extend(subs)
        if l2_subs:
            l2_prepared.append(
                {
                    "sample_id": sid,
                    "img_path": l1_entry["img_path"],
                    "sub_images": l2_subs,
                    "instruction": l1_entry["instruction"],
                }
            )
    with open(l2_prep_path, "w", encoding="utf-8") as f:
        json.dump(l2_prepared, f)

    run_score_subprocess(
        l2_prep_path,
        l2_scores_path,
        args.gpu,
        args.reranker_model,
        template_path,
        args.batch_size,
    )
    with open(l2_scores_path, encoding="utf-8") as f:
        l2_scores = json.load(f)

    l2_metrics = compute_coverage_metrics(
        l2_prepared, l2_scores, samples_map, label="L2"
    )

    report = {
        "config": {
            "dataset": args.dataset,
            "method": "hierarchical",
            "grid": args.grid,
            "top_k": args.top_k,
            "template": args.template,
            "reranker_model": args.reranker_model,
        },
        "l1_metrics": {k: v for k, v in l1_metrics.items() if k != "label"},
        "l2_metrics": {k: v for k, v in l2_metrics.items() if k != "label"},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Report → {args.output}")


def run_adaptive(
    args: argparse.Namespace, samples: List[Dict], samples_map: Dict[str, Dict]
) -> None:
    """Margin-triggered child refinement with score fusion (ablation grid)."""
    base_rows, base_cols = map(int, args.grid.split("x"))
    template_path = resolve_template(args.template)
    base = args.output.removesuffix(".json")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="rankground_adaptive_")
    print(f"Adaptive  grid={args.grid}  template={args.template}")

    # ── L1 ───────────────────────────────────────────────────────────────────
    l1_prepared, l1_scores = load_or_build_l1(
        args,
        samples,
        tmp_dir,
        base_rows,
        base_cols,
        template_path,
        f"{base}_l1_prepared.json",
        f"{base}_l1_reranker.json",
    )

    baseline_l1 = compute_coverage_metrics(
        l1_prepared, l1_scores, samples_map, label="L1 baseline"
    )
    l1_prep_map = {e["sample_id"]: e for e in l1_prepared}

    # ── Child split & score per child_grid ────────────────────────────────────
    child_data: Dict[str, Tuple[List[Dict], Dict]] = {}
    for cg in args.child_grids:
        cr, cc = map(int, cg.split("x"))
        child_prep: List[Dict] = []
        for sid, l1_sc in l1_scores.items():
            if sid not in l1_prep_map:
                continue
            sc = l1_sc["scores"]
            if not sc or len(sc) != len(l1_prep_map[sid]["sub_images"]):
                continue
            sorted_idxs = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
            top1_idx = sorted_idxs[0]
            top2_score = sc[sorted_idxs[1]] if len(sorted_idxs) > 1 else sc[top1_idx]
            parent_sub = l1_prep_map[sid]["sub_images"][top1_idx]
            ox, oy = parent_sub["bbox"][0], parent_sub["bbox"][1]
            try:
                img = open_crop(parent_sub, l1_prep_map[sid]["img_path"])
                children = split_grid(
                    img,
                    tmp_dir,
                    f"{sid}_child_{cg}_L{top1_idx}",
                    cr,
                    cc,
                    "overlap",
                    ox,
                    oy,
                )
                img.close()
            except Exception as exc:
                print(f"[child {cg}] Error {sid}: {exc}")
                continue
            child_prep.append(
                {
                    "sample_id": sid,
                    "img_path": l1_prep_map[sid]["img_path"],
                    "instruction": l1_prep_map[sid]["instruction"],
                    "parent_idx": top1_idx,
                    "parent_score": sc[top1_idx],
                    "margin": sc[top1_idx] - top2_score,
                    "parent_bbox": parent_sub["bbox"],
                    "sub_images": children,
                }
            )
        child_prep_path = f"{base}_child_prepared_{cg}.json"
        child_scores_path = f"{base}_child_reranker_{cg}.json"
        with open(child_prep_path, "w", encoding="utf-8") as f:
            json.dump(child_prep, f)
        run_score_subprocess(
            child_prep_path,
            child_scores_path,
            args.gpu,
            args.reranker_model,
            template_path,
            args.batch_size,
        )
        with open(child_scores_path, encoding="utf-8") as f:
            child_scores = json.load(f)
        child_data[cg] = (child_prep, child_scores)
        print(f"[child {cg}] {len(child_prep)} samples prepared & scored")

    # ── Ablation: τ × α × child_grid ─────────────────────────────────────────
    ablation: List[Dict] = []
    for cg, (child_prep, child_scores) in child_data.items():
        child_map = {e["sample_id"]: e for e in child_prep}
        for tau in args.tau_list:
            for alpha in args.alpha_list:
                n_total = n_hit = n_trig = n_trig_hit = 0
                for sid, l1_sc in l1_scores.items():
                    if sid not in samples_map or sid not in l1_prep_map:
                        continue
                    gt_bbox = samples_map[sid].get("bbox")
                    if not gt_bbox:
                        continue
                    sc = l1_sc["scores"]
                    if not sc or len(sc) != len(l1_prep_map[sid]["sub_images"]):
                        continue
                    si = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
                    top1_sc = sc[si[0]]
                    top2_sc = sc[si[1]] if len(si) > 1 else top1_sc
                    margin = top1_sc - top2_sc
                    pbbox = l1_prep_map[sid]["sub_images"][si[0]]["bbox"]
                    n_total += 1
                    if margin >= tau:
                        hit = covers(gt_bbox, pbbox)
                    else:
                        n_trig += 1
                        if sid in child_map and sid in child_scores:
                            ce = child_map[sid]
                            cs = child_scores[sid]["scores"]
                            cands = [{"bbox": pbbox, "score": top1_sc}]
                            for ci, csub in enumerate(ce["sub_images"]):
                                if ci < len(cs):
                                    fused = alpha * top1_sc + (1 - alpha) * cs[ci]
                                    cands.append({"bbox": csub["bbox"], "score": fused})
                            best = max(cands, key=lambda x: x["score"])
                            hit = covers(gt_bbox, best["bbox"])
                        else:
                            hit = covers(gt_bbox, pbbox)
                        if hit:
                            n_trig_hit += 1
                    if hit:
                        n_hit += 1
                res = {
                    "child_grid": cg,
                    "tau": tau,
                    "alpha": alpha,
                    "hit_rate": n_hit / n_total if n_total else 0,
                    "trigger_rate": n_trig / n_total if n_total else 0,
                    "triggered_hit_rate": n_trig_hit / n_trig if n_trig else None,
                    "n_total": n_total,
                    "n_hit": n_hit,
                    "n_triggered": n_trig,
                }
                ablation.append(res)
                bl_hr = baseline_l1["topk_coverage"]["top1"]["hit_rate"] or 0
                delta = (res["hit_rate"] - bl_hr) * 100
                print(
                    f"  cg={cg} τ={tau:.2f} α={alpha:.1f} "
                    f"hit={res['hit_rate'] * 100:.2f}%  trig={res['trigger_rate'] * 100:.1f}%  "
                    f"Δ={delta:+.2f}pp"
                )

    # Print best
    best = max(ablation, key=lambda x: x["hit_rate"])
    bl_hr = (baseline_l1["topk_coverage"]["top1"]["hit_rate"] or 0) * 100
    print(
        f"\nBest: cg={best['child_grid']} τ={best['tau']} α={best['alpha']}"
        f"  HR={best['hit_rate'] * 100:.2f}%  (L1 baseline={bl_hr:.2f}%)"
    )

    report = {
        "config": {
            "dataset": args.dataset,
            "method": "adaptive",
            "l1_grid": args.grid,
            "template": args.template,
            "reranker_model": args.reranker_model,
            "child_grids": args.child_grids,
            "tau_list": args.tau_list,
            "alpha_list": args.alpha_list,
        },
        "l1_baseline": {k: v for k, v in baseline_l1.items() if k != "label"},
        "ablation": ablation,
        "best": best,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Report → {args.output}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def validate_dataset_args(args: argparse.Namespace) -> None:
    if args.dataset == "ssprov2":
        if not args.data_dir or not os.path.isdir(args.data_dir):
            sys.exit(
                "Error: --data-dir must point to an existing directory for "
                f"--dataset ssprov2 (got {args.data_dir!r})."
            )
        return
    if not args.annotation_dir or not os.path.isdir(args.annotation_dir):
        sys.exit(
            "Error: --annotation-dir must point to an existing directory for "
            f"--dataset {args.dataset} (got {args.annotation_dir!r})."
        )
    if not args.image_dir or not os.path.isdir(args.image_dir):
        sys.exit(
            "Error: --image-dir must point to an existing directory for "
            f"--dataset {args.dataset} (got {args.image_dir!r})."
        )


def parse_args() -> argparse.Namespace:
    p = ArgumentParser(
        prog="rankground rank",
        description="Score candidate crops with the reranker and report coverage.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    general = p.add_argument_group("General")
    general.add_argument(
        "--stage",
        choices=["auto", "score", "annotated"],
        default="auto",
        help="auto: split + score; score: internal vLLM subprocess; "
        "annotated: annotated-image VLM grounding (sspro only)",
    )

    dataset = p.add_argument_group("Dataset")
    dataset.add_argument(
        "--dataset",
        choices=["sspro", "ssprov2", "uivision", "htmlground"],
        default="sspro",
        help="Target evaluation benchmark (default: sspro)",
    )
    dataset.add_argument(
        "--annotation-dir",
        dest="annotation_dir",
        default="",
        help="Directory containing benchmark JSON annotations (sspro, uivision, htmlground)",
    )
    dataset.add_argument(
        "--image-dir",
        dest="image_dir",
        default="",
        help="Directory containing benchmark screenshots (sspro, uivision, htmlground)",
    )
    dataset.add_argument(
        "--data-dir",
        dest="data_dir",
        default="",
        help="Directory containing ScreenSpot-v2 parquet files (ssprov2)",
    )
    dataset.add_argument(
        "--img-cache-dir",
        dest="img_cache_dir",
        default="",
        help="Cache directory for extracted ScreenSpot-v2 images (optional)",
    )
    dataset.add_argument(
        "--task",
        default="all",
        help="Comma-separated ScreenSpot-Pro task filter, or 'all'",
    )
    dataset.add_argument(
        "--subtask",
        default="all",
        help="Comma-separated UI-Vision subtask filter, or 'all'",
    )

    strategy = p.add_argument_group("Crop Strategy")
    strategy.add_argument(
        "--method",
        choices=["overlap", "uniform", "sliding", "hierarchical", "adaptive"],
        default="overlap",
        help="Candidate crop generation strategy (default: overlap)",
    )
    strategy.add_argument(
        "--grid",
        default="2x2",
        help="Base ROWSxCOLS grid for grid/hierarchical/adaptive methods (default: 2x2)",
    )

    sliding = p.add_argument_group("Sliding Window")
    sliding.add_argument(
        "--preset",
        default="",
        help="Window preset: 1080p, 720p, 1080sq, 720sq, 540sq, 480sq, 360p, 360sq",
    )
    sliding.add_argument(
        "--window-size",
        dest="window_size",
        default="",
        help="Explicit window WxH in pixels, e.g. 1920x1080",
    )
    sliding.add_argument(
        "--step-ratio",
        dest="step_ratio",
        type=float,
        default=0.5,
        help="Step as a fraction of window size (default: 0.5)",
    )
    sliding.add_argument(
        "--step-size",
        dest="step_size",
        default="",
        help="Explicit step WxH in pixels, e.g. 540x540",
    )
    sliding.add_argument(
        "--edge-mode",
        dest="edge_mode",
        choices=["include", "skip"],
        default="include",
        help="How sliding windows handle image boundaries (default: include)",
    )

    hier = p.add_argument_group("Hierarchical & Adaptive")
    hier.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=3,
        help="Top-k L1 crops to expand at L2 (hierarchical)",
    )
    hier.add_argument(
        "--l1-prepared",
        dest="l1_prepared",
        default="",
        help="Reuse existing L1 prepared JSON (skip L1 splitting)",
    )
    hier.add_argument(
        "--l1-scores",
        dest="l1_scores",
        default="",
        help="Reuse existing L1 scores JSON (skip L1 reranker)",
    )
    hier.add_argument(
        "--tau",
        type=float,
        default=0.05,
        help="Single margin threshold for adaptive refinement (default: 0.05)",
    )
    hier.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Single score fusion weight for adaptive refinement (default: 0.5)",
    )
    hier.add_argument(
        "--child-grid",
        dest="child_grid",
        default="2x2",
        help="Child grid for adaptive refinement (single config, default: 2x2)",
    )
    hier.add_argument(
        "--tau-list",
        dest="tau_list",
        nargs="+",
        type=float,
        default=None,
        help="Ablation tau values (overrides --tau)",
    )
    hier.add_argument(
        "--alpha-list",
        dest="alpha_list",
        nargs="+",
        type=float,
        default=None,
        help="Ablation alpha values (overrides --alpha)",
    )
    hier.add_argument(
        "--child-grids",
        dest="child_grids",
        nargs="+",
        default=None,
        help="Ablation child grids (overrides --child-grid)",
    )

    model_group = p.add_argument_group("Reranker Model")
    model_group.add_argument(
        "--template",
        default=DEFAULT_TEMPLATE,
        help="Template shorthand (default/gui/gui_exact) or path to a .jinja file",
    )
    model_group.add_argument(
        "--reranker-model",
        dest="reranker_model",
        default=DEFAULT_RERANKER_MODEL,
        help="Reranker checkpoint path or Hugging Face ID",
    )
    model_group.add_argument(
        "--gpu",
        default="0",
        help="CUDA device ID for the scoring subprocess (default: 0)",
    )
    model_group.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=16,
        help="Batch size for reranker crop scoring (default: 16)",
    )
    model_group.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        default=0,
        help="Multiprocessing workers for image splitting (0 = auto)",
    )

    output_group = p.add_argument_group("Output")
    output_group.add_argument(
        "--output",
        default="",
        help="Base output JSON path; derived sub-paths are placed alongside it",
    )
    output_group.add_argument(
        "--reranker-json",
        dest="reranker_json",
        default="",
        help="Explicit reranker scores path (overrides --output derivation)",
    )
    output_group.add_argument(
        "--prepared-json",
        dest="prepared_json",
        default="",
        help="Explicit prepared crops path (overrides --output derivation)",
    )
    output_group.add_argument(
        "--force-prepare",
        dest="force_prepare",
        action="store_true",
        help="Rebuild crops even if the prepared JSON already exists",
    )
    output_group.add_argument(
        "--scores-json",
        dest="scores_json",
        default="",
        help="Internal score JSON path used by --stage score",
    )

    annot_group = p.add_argument_group("Annotated Ablation (--stage annotated)")
    annot_group.add_argument(
        "--annot-mode",
        dest="annot_mode",
        choices=["boxes", "boxes_clean", "mask"],
        default="boxes_clean",
        help="boxes: coloured boxes + pixel coords; "
        "boxes_clean: coloured boxes only (default); "
        "mask: hide non-top-k regions",
    )
    annot_group.add_argument(
        "--annot-mask-mode",
        dest="annot_mask_mode",
        choices=["white", "black", "dim", "none"],
        default="white",
        help="Background fill for --annot-mode mask (default: white)",
    )
    annot_group.add_argument(
        "--annot-dim-factor",
        dest="annot_dim_factor",
        type=float,
        default=0.5,
        help="Brightness factor for 'dim' mask mode (default: 0.5)",
    )
    annot_group.add_argument(
        "--annot-top-k",
        dest="annot_top_k",
        type=int,
        default=3,
        help="Number of top reranker regions to annotate (default: 3)",
    )
    annot_group.add_argument(
        "--vlm-model",
        dest="vlm_model",
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="VLM model path or Hugging Face ID for --stage annotated",
    )
    annot_group.add_argument(
        "--vlm-gpu",
        dest="vlm_gpu",
        default="",
        help="GPU(s) for VLM in annotated stage (default: same as --gpu)",
    )
    annot_group.add_argument(
        "--vlm-batch-size",
        dest="vlm_batch_size",
        type=int,
        default=15,
        help="Batch size for VLM generation in annotated stage (default: 15)",
    )
    annot_group.add_argument(
        "--annot-output",
        dest="annot_output",
        default="",
        help="Output path for annotated stage results",
    )

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    # ── Score subprocess entry point ─────────────────────────────────────────
    if args.stage == "score":
        stage_score(args)
        return

    # ── Annotated VLM grounding stage ─────────────────────────────────────────
    if args.stage == "annotated":
        # Resolve vlm_gpu default
        if not args.vlm_gpu:
            args.vlm_gpu = args.gpu
        # Resolve dataset defaults for annotation_dir / image_dir
        if args.dataset == "sspro":
            if not args.annotation_dir:
                args.annotation_dir = DEFAULT_SSPRO_ANNOTATION_DIR
            if not args.image_dir:
                args.image_dir = DEFAULT_SSPRO_IMAGE_DIR
        elif args.dataset == "htmlground":
            if not args.annotation_dir:
                args.annotation_dir = DEFAULT_HTMLGROUND_ANNOTATION_DIR
            if not args.image_dir:
                args.image_dir = DEFAULT_HTMLGROUND_IMAGE_DIR
        if args.dataset in {"sspro", "htmlground"}:
            validate_dataset_args(args)
        from rankground.experiments.annotated import stage_annotated

        stage_annotated(args)
        return

    # ── Validate output args ─────────────────────────────────────────────────
    need_output = args.method in {"overlap", "uniform"} and not (
        args.reranker_json and args.prepared_json
    )
    if args.method not in {"overlap", "uniform"}:
        need_output = True  # sliding / hierarchical / adaptive always need --output

    if need_output and not args.output:
        print(
            "Error: --output is required (or provide --reranker-json + --prepared-json)"
        )
        sys.exit(1)

    if args.method == "sliding":
        try:
            if args.window_size:
                parse_size(args.window_size, "--window-size")
            if args.step_size:
                parse_size(args.step_size, "--step-size")
        except ValueError as exc:
            sys.exit(f"Error: {exc}")
        if not args.step_size and args.step_ratio <= 0:
            sys.exit("Error: --step-ratio must be positive")

    # ── Resolve adaptive ablation lists ──────────────────────────────────────
    if args.method == "adaptive":
        if args.tau_list is None:
            args.tau_list = [args.tau]
        if args.alpha_list is None:
            args.alpha_list = [args.alpha]
        if args.child_grids is None:
            args.child_grids = [args.child_grid]

    # ── Dataset defaults ─────────────────────────────────────────────────────
    if args.dataset == "sspro":
        if not args.annotation_dir:
            args.annotation_dir = DEFAULT_SSPRO_ANNOTATION_DIR
        if not args.image_dir:
            args.image_dir = DEFAULT_SSPRO_IMAGE_DIR
    elif args.dataset == "ssprov2":
        if not args.data_dir:
            args.data_dir = DEFAULT_SSPROV2_DATA_DIR
        if not args.img_cache_dir:
            base = args.output.removesuffix(".json") if args.output else "cache/ssprov2"
            args.img_cache_dir = f"{base}_imgs"
    elif args.dataset == "htmlground":
        if not args.annotation_dir:
            args.annotation_dir = DEFAULT_HTMLGROUND_ANNOTATION_DIR
        if not args.image_dir:
            args.image_dir = DEFAULT_HTMLGROUND_IMAGE_DIR
    else:
        if not args.annotation_dir:
            args.annotation_dir = DEFAULT_UIVISION_ANNOTATION_DIR
        if not args.image_dir:
            args.image_dir = DEFAULT_UIVISION_IMAGE_DIR

    validate_dataset_args(args)

    # ── Load samples ─────────────────────────────────────────────────────────
    samples = load_samples(args)
    samples_map = {str(s["id"]): s for s in samples}

    # ── Dispatch ─────────────────────────────────────────────────────────────
    if args.method in {"overlap", "uniform"}:
        reranker_json, prepared_json = resolve_output_paths(
            args.output,
            args.dataset,
            args.method,
            args.grid,
            args.reranker_json,
            args.prepared_json,
        )
        os.makedirs(
            os.path.dirname(os.path.abspath(reranker_json)) or ".", exist_ok=True
        )

        run_basic(args, samples, samples_map, reranker_json, prepared_json)

    elif args.method == "sliding":
        run_sliding(args, samples, samples_map)

    elif args.method == "hierarchical":
        run_hierarchical(args, samples, samples_map)

    elif args.method == "adaptive":
        run_adaptive(args, samples, samples_map)


if __name__ == "__main__":
    main()
